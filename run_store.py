"""Atomic attempt records, portable exclusive ownership, and warm-start checkpoints."""

from contextlib import contextmanager
from datetime import datetime, timezone
from errno import EACCES, EAGAIN, EDEADLK
import json
import os
from pathlib import Path
import re
import socket
from time import time
from uuid import uuid4

from experiment_plan import checksum, read_json


PARAMETER_COUNT = 297605
TERMINAL = {"success", "budget_limited", "line_search_failure", "failed", "blocked"}
REQUIRED = {"resolved_config.json", "history.json", "diagnostics.json", "termination.json",
            "environment.json", "usage.json", "run.log"}
USABLE = {"success", "budget_limited"}


class BusyRun(RuntimeError):
    pass


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    try:
        with pending.open("xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, data):
    encoded = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic(path, lambda stream: stream.write(encoded))


def write_parameters(path, theta):
    import numpy as np

    vector = np.asarray(theta)
    if vector.dtype != np.float64 or vector.shape != (PARAMETER_COUNT,) or not np.isfinite(vector).all():
        raise ValueError("Expected exactly 297605 finite float64 parameters")
    _atomic(path, lambda stream: np.save(stream, vector, allow_pickle=False))


def read_parameters(path):
    import numpy as np

    vector = np.load(path, allow_pickle=False)
    if (not isinstance(vector, np.ndarray) or vector.shape != (PARAMETER_COUNT,)
            or vector.dtype != np.float64 or not np.isfinite(vector).all()):
        if hasattr(vector, "close"):
            vector.close()
        raise ValueError("Invalid saved float64 parameter vector")
    return vector


def new_name(prefix):
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{prefix}-{now}-{uuid4().hex}"


@contextmanager
def _try_ownership(path):
    """The OS releases the lock on process exit, even after an interruption."""
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock()
        except OSError as error:
            if error.errno in (EACCES, EAGAIN, EDEADLK) or getattr(error, "winerror", None) == 33:
                raise BusyRun(f"Configuration is owned by another worker: {path.parent.name}") from error
            raise
        yield


def process_sample(state):
    import psutil

    if state.get("hostname") != socket.gethostname() or type(state.get("pid")) is not int:
        return None
    try:
        process = psutil.Process(state["pid"])
        if abs(process.create_time() - state["process_created"]) > 0.01:
            return None
        cpu = process.cpu_times()
        return {"pid": process.pid, "rss_bytes": process.memory_info().rss,
                "cpu_seconds": cpu.user + cpu.system}
    except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
        return None


class RunStore:
    def __init__(self, output_root):
        self.output_root = Path(output_root)

    def configuration_path(self, identity):
        if not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None:
            raise ValueError("Invalid configuration identity")
        return self.output_root / "runs" / identity

    @contextmanager
    def own(self, identity):
        folder = self.configuration_path(identity)
        folder.mkdir(parents=True, exist_ok=True)
        with _try_ownership(folder / ".ownership"):
            yield

    def attempts(self, identity):
        return [self.inspect(path, identity) for path in sorted(self.configuration_path(identity).glob("attempt-*"))]

    def inspect(self, attempt, identity):
        result = {"attempt": attempt.name, "path": attempt, "status": "incomplete", "valid_terminal": False}
        try:
            commit = attempt / "completion.json"
            if commit.is_file():
                marker = read_json(commit)
                expected = marker["artifacts"]
                status = marker["status"]
                if (marker["configuration_identity"] != identity or status not in TERMINAL
                        or not REQUIRED <= expected.keys()
                        or status in USABLE and not {"model.npy", "validation.json"} <= expected.keys()):
                    raise ValueError("Invalid run commit marker")
                for name, digest in expected.items():
                    if Path(name).name != name or checksum(attempt / name) != digest:
                        raise ValueError(f"Corrupted run artifact: {name}")
                resolved = read_json(attempt / "resolved_config.json")
                if resolved["job"]["configuration_identity"] != identity:
                    raise ValueError("Resolved configuration identity differs")
                return {**result, "status": status, "valid_terminal": True,
                        "warm_start": resolved.get("warm_start"), "worker": None,
                        "latest": read_json(attempt / "state.json").get("latest"),
                        "elapsed_seconds": read_json(attempt / "usage.json").get("elapsed_seconds"),
                        "termination": read_json(attempt / "termination.json"),
                        "validation": read_json(attempt / "validation.json") if status in USABLE else None}
            state_path = attempt / "state.json"
            if state_path.is_file():
                state = read_json(state_path)
                if state["configuration_identity"] != identity:
                    raise ValueError("Run state has the wrong configuration identity")
                live = process_sample(state)
                remote = state.get("hostname") != socket.gethostname()
                result.update(status="running" if live else "remote_or_interrupted" if remote else "interrupted", worker=live,
                              elapsed_seconds=max(0, time() - state["started_at_epoch"]), latest=state.get("latest"))
            return result
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            return {**result, "status": "corrupted", "error": str(error)}

    def disposition(self, identity, *, retry=False, warm_start=False):
        attempts = self.attempts(identity)
        if any(item["status"] == "running" for item in attempts):
            return "busy"
        if not warm_start and any(item["status"] == "success" and not item["warm_start"] for item in attempts):
            return "skip_completed"
        if not retry and any(item["status"] == "budget_limited" and not item["warm_start"] for item in attempts):
            return "skip_completed"
        if attempts and not retry:
            return "retry_required"
        return "run"

    def begin(self, job, warm_start=None):
        import psutil

        attempt = self.configuration_path(job["configuration_identity"]) / new_name("attempt")
        attempt.mkdir()
        state = {"status": "running", "configuration_identity": job["configuration_identity"], "pid": os.getpid(),
                 "hostname": socket.gethostname(), "process_created": psutil.Process().create_time(),
                 "started_at_epoch": time(), "latest": None}
        write_json(attempt / "resolved_config.json", {"job": job, "warm_start": warm_start})
        write_json(attempt / "state.json", state)
        return attempt, state

    def commit(self, attempt, job, status):
        if status not in TERMINAL:
            raise ValueError("Invalid terminal run status")
        names = REQUIRED | ({"model.npy", "validation.json"} if status in USABLE else set())
        marker = {"configuration_identity": job["configuration_identity"], "status": status,
                  "artifacts": {name: checksum(attempt / name) for name in sorted(names)}}
        write_json(attempt / "completion.json", marker)


def save_checkpoint(attempt, identity, iteration, theta, objective):
    if type(iteration) is not int or iteration < 1:
        raise ValueError("Checkpoint iteration must be a positive accepted iteration")
    directory = attempt / "checkpoints" / f"iteration-{iteration:06d}"
    directory.mkdir(parents=True, exist_ok=False)
    vector = directory / "theta.npy"
    write_parameters(vector, theta)
    write_json(directory / "checkpoint.json", {"configuration_identity": identity, "iteration": iteration,
               "objective": objective, "parameters_sha256": checksum(vector), "state_kind": "parameters_only"})
    return directory


def load_checkpoint(directory, identity):
    directory = Path(directory)
    marker = read_json(directory / "checkpoint.json")
    vector = directory / "theta.npy"
    if (marker.get("configuration_identity") != identity or marker.get("state_kind") != "parameters_only"
            or type(marker.get("iteration")) is not int or marker["iteration"] <= 0
            or marker.get("parameters_sha256") != checksum(vector)):
        raise ValueError("Checkpoint identity, iteration or parameter checksum differs")
    return read_parameters(vector), marker
