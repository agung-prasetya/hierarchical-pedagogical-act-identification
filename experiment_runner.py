"""Portable experiment planning, guarded workers, monitoring, and model selection."""

import argparse
from dataclasses import dataclass
import json
from itertools import product
from math import floor, isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep, time

from experiment_plan import (ENCODERS, FINAL_SELECTIONS, PROJECT, SEEDS, STAGES, VALUES, build_plan, check_job, checksum,
                             make_job, read_json, verified_inputs)
from run_store import BusyRun, RunStore, USABLE, new_name, write_json


PROFILES = {"local": (1, 2), "conservative": (4, 4), "balanced": (6, 4), "alternative": (8, 3)}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
MIB = 1024 ** 2


def thread_environment(threads):
    return {**{key: str(threads) for key in THREAD_VARIABLES}, "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE",
            "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "PYTHONUTF8": "1"}


def _control(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _cgroup_file(name, controller=None):
    root = Path("/sys/fs/cgroup")
    for line in _control("/proc/self/cgroup").splitlines():
        _, _, relative = line.partition(":")
        controllers, sep, group = relative.partition(":")
        if sep and ((controller is None and not controllers) or controller in controllers.split(",")):
            candidate = (root if controller is None else root / controller) / group.lstrip("/") / name
            value = _control(candidate)
            if value:
                return value
    return _control((root if controller is None else root / controller) / name)


def available_cpu():
    import psutil

    try:
        result = float(len(psutil.Process().cpu_affinity()))
    except (AttributeError, NotImplementedError, psutil.Error):
        result = float(os.cpu_count() or 1)
    quota = _cgroup_file("cpu.max").split()
    if len(quota) == 2 and all(value.isdigit() for value in quota) and int(quota[1]) > 0:
        result = min(result, int(quota[0]) / int(quota[1]))
    old, period = (_cgroup_file(name, "cpu") for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us"))
    if old.isdigit() and period.isdigit() and int(old) > 0 and int(period) > 0:
        result = min(result, int(old) / int(period))
    return result


def available_ram():
    import psutil

    observed = psutil.virtual_memory().available
    pairs = ((_cgroup_file("memory.max"), _cgroup_file("memory.current")),
             (_cgroup_file("memory.limit_in_bytes", "memory"), _cgroup_file("memory.usage_in_bytes", "memory")))
    for limit, used in pairs:
        if limit.isdigit() and used.isdigit():
            observed = min(observed, max(0, int(limit) - int(used)))
    return observed


@dataclass(frozen=True, slots=True)
class Resources:
    profile: str
    workers: int
    threads: int
    cpu_budget: float
    reserve_mib: int = 768
    worker_memory_mib: int = 512
    max_worker_rss_mib: int = 2048

    def __post_init__(self):
        if self.profile not in PROFILES or any(type(v) is not int or v < 1 for v in (
            self.workers, self.threads, self.reserve_mib, self.worker_memory_mib, self.max_worker_rss_mib,
        )):
            raise ValueError("Worker counts, threads and memory limits must be positive integers")
        if (type(self.cpu_budget) not in (int, float) or not isfinite(self.cpu_budget)
                or self.workers * self.threads > floor(self.cpu_budget)):
            raise ValueError("Workers times threads exceed the effective CPU allocation")
        if self.profile == "local" and (self.workers != 1 or self.threads > 2):
            raise ValueError("Local execution requires one worker and at most two threads")
        if self.worker_memory_mib > self.max_worker_rss_mib:
            raise ValueError("Worker memory estimate cannot exceed the RSS stop threshold")


def resources_from_args(args):
    workers, threads = PROFILES[args.profile]
    detected = available_cpu()
    if args.cpu_budget is not None and (not isfinite(args.cpu_budget) or args.cpu_budget <= 0):
        raise ValueError("CPU allocation must be finite and positive")
    cpu = min(detected, args.cpu_budget) if args.cpu_budget is not None else detected
    result = Resources(args.profile, workers if args.workers is None else args.workers,
                       threads if args.threads is None else args.threads, cpu, args.reserve_mib,
                       args.worker_memory_mib, args.max_worker_rss_mib)
    if sys.platform == "win32" and (result.workers != 1 or result.threads > 2):
        raise ValueError("The Windows development host is limited to one worker and two threads")
    return result


def _worker_sample(pid):
    import psutil

    try:
        root = psutil.Process(pid)
        workers = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0, 0.0
    rss, seconds = 0, 0.0
    for worker in workers:
        try:
            rss += worker.memory_info().rss
            times = worker.cpu_times()
            seconds += times.user + times.system
        except psutil.NoSuchProcess:
            pass
    return rss, seconds


def _terminate(process):
    import psutil

    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def schedule(commands, resources, directory):
    """Execute independent subprocesses with real CPU/RAM limits and persistent logs."""
    commands = list(commands)
    if not commands:
        return {"status": "passed", "tasks": [], "peak_concurrent_workers": 0}
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    pending, active, finished = list(enumerate(commands)), {}, []
    peak_workers, peak_total, min_ram, pressure = 0, 0, available_ram(), None
    reserve = resources.reserve_mib * MIB
    with (directory / "scheduler.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        def event(kind, **data):
            log.write(json.dumps({"event": kind, "timestamp_epoch": time(), **data}) + "\n")

        try:
            while pending or active:
                available = available_ram()
                min_ram = min(min_ram, available)
                samples = {idx: _worker_sample(entry[0].pid) for idx, entry in active.items()}
                peak_total = max(peak_total, sum(rss for rss, _ in samples.values()))
                if available < reserve or any(rss > resources.max_worker_rss_mib * MIB for rss, _ in samples.values()):
                    pressure = "RAM reserve or worker RSS limit reached"
                    event("resource_stop", available_ram_bytes=available, rss_by_task={i: v[0] for i, v in samples.items()})
                    break
                for idx, (process, stream, began) in list(active.items()):
                    rss, cpu = samples[idx]
                    event("sample", task=idx, pid=process.pid, rss_bytes=rss, cpu_seconds=cpu)
                    if process.poll() is not None:
                        stream.close()
                        item = {"task": idx, "exit_code": process.returncode, "duration_seconds": perf_counter() - began}
                        finished.append(item)
                        event("finished", **item)
                        del active[idx]
                capacity = int(max(0, available - reserve) / (resources.worker_memory_mib * MIB))
                launch_count = min(resources.workers - len(active), capacity, len(pending))
                if not active and pending and launch_count == 0:
                    pressure = "Available RAM cannot accommodate one estimated worker plus reserve"
                    event("resource_stop", available_ram_bytes=available)
                    break
                for _ in range(launch_count):
                    idx, command = pending.pop(0)
                    stream = (directory / f"worker-{idx:04d}.log").open("xb")
                    try:
                        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                                   env={**os.environ, **thread_environment(resources.threads)})
                    except BaseException:
                        stream.close()
                        raise
                    active[idx] = (process, stream, perf_counter())
                    event("launched", task=idx, pid=process.pid, command=command)
                peak_workers = max(peak_workers, len(active))
                if active:
                    sleep(0.10)
        finally:
            for idx, (process, stream, began) in active.items():
                _terminate(process)
                stream.close()
                event("interrupted", task=idx, duration_seconds=perf_counter() - began)
    result = {"status": "resource_blocked" if pressure else ("failed" if any(item["exit_code"] for item in finished) else "passed"),
              "resource_limitation": pressure, "tasks": finished, "pending": len(pending),
              "peak_concurrent_workers": peak_workers, "peak_sampled_worker_rss_bytes": peak_total,
              "minimum_available_ram_bytes": min_ram, "elapsed_seconds": perf_counter() - started,
              "directory": str(directory)}
    write_json(directory / "scheduler_summary.json", result)
    return result


def validate_plan(plan, inputs):
    sizes = {"baseline": 1, "single": 1, "beta": 3, "gamma": 3, "lambda": 3, "encoder": 2,
             "repetitions": 3, "grid": 54}
    kind, jobs = plan["kind"], plan["jobs"]
    if (kind not in sizes or len(jobs) != sizes[kind] or [job["order"] for job in jobs] != list(range(len(jobs)))
            or len({job["configuration_identity"] for job in jobs}) != len(jobs)
            or plan["policy"] != ("proposed" if kind == "grid" else "approved_design")):
        raise ValueError("Invalid plan size, configuration order or approval policy")
    checked = [check_job(job, inputs) for job in jobs]
    configurations = [job["configuration"] for job in checked]
    if kind != "single" and (any(job["smoke_size"] is not None for job in checked)
                             or kind != "repetitions" and any(config["seed"] != 42 for config in configurations)):
        raise ValueError("Study search plans require full batches and selection seed 42")
    if kind == "grid" and {tuple(config[key] for key in ("encoder", *VALUES)) for config in configurations} != set(
            product(ENCODERS, *VALUES.values())):
        raise ValueError("Plan does not contain the exact proposed full grid")
    axis = "seed" if kind == "repetitions" else kind
    axes = {**VALUES, "encoder": ENCODERS, "seed": SEEDS}
    if axis in axes:
        reference = configurations[0]
        if ([config[axis] for config in configurations] != list(axes[axis])
                or any({**config, axis: reference[axis]} != reference for config in configurations)):
            raise ValueError("Plan must vary only its approved axis, in predetermined order")
    return {**plan, "jobs": checked}


def usable_attempt(attempts, *, expected_attempt=None):
    usable = [row for row in attempts if row["status"] in USABLE and row["warm_start"] is None
              and (expected_attempt is None or row["attempt"] == expected_attempt)]
    return next((row for row in usable if row["status"] == "success"), usable[0] if usable else None)


def select_plan(plan, store):
    from evaluation import select_validation_configuration

    if plan["kind"] == "repetitions" or any(job["smoke_size"] is not None for job in plan["jobs"]):
        raise ValueError("Smoke and final seed repetitions are excluded from configuration selection")
    eligible, outcomes = [], []
    for job in plan["jobs"]:
        attempts = store.attempts(job["configuration_identity"])
        winner = usable_attempt(attempts)
        if not winner and (not attempts or not attempts[-1]["valid_terminal"]):
            raise ValueError("Complete or explicitly resolve pending, interrupted and corrupted runs before selection")
        outcomes.append({"configuration_identity": job["configuration_identity"], "attempts": [
            {"attempt": row["attempt"], "status": row["status"], "warm_start": row.get("warm_start")}
            for row in attempts], "eligible": winner is not None})
        if winner:
            eligible.append({"job": job, "order": job["order"], "attempt": winner["attempt"], "validation": winner["validation"],
                             "validation_sha256": checksum(winner["path"] / "validation.json"),
                             "optimizer_termination": winner["status"]})
    report = {"kind": plan["kind"], "selection_source": "validation_only", "outcomes": outcomes,
              "status": "selected" if eligible else "no_eligible_run"}
    if eligible:
        selected = select_validation_configuration(eligible)
        report.update(winner=selected["job"], attempt=selected["attempt"], validation_sha256=selected["validation_sha256"],
                      optimizer_termination=selected["optimizer_termination"])
    return report


def check_selection(selection, inputs, store):
    if selection.get("status") != "selected" or selection.get("selection_source") != "validation_only":
        raise ValueError("A completed validation-only selection is required")
    job = check_job(selection["winner"], inputs)
    row = usable_attempt(store.attempts(job["configuration_identity"]), expected_attempt=selection["attempt"])
    if (row is None or row["status"] != selection["optimizer_termination"]
            or checksum(row["path"] / "validation.json") != selection["validation_sha256"]):
        raise ValueError("Selection validation provenance differs")
    return job


def finalize_selection(selection, inputs, store, seed):
    if selection.get("kind") not in FINAL_SELECTIONS:
        raise ValueError("Finalization requires the completed encoder stage or the separately approved grid")
    winner = check_selection(selection, inputs, store)
    config = {**winner["configuration"], "seed": winner["configuration"]["seed"] if seed is None else seed}
    job = make_job(config, inputs, order=winner["order"])
    selected_attempt = selection["attempt"] if config["seed"] == winner["configuration"]["seed"] else None
    row = usable_attempt(store.attempts(job["configuration_identity"]), expected_attempt=selected_attempt)
    if row is None:
        raise ValueError("The selected configuration at this seed needs a usable uninterrupted run")
    return {"status": "finalized", "selection_source": "validation_only", "selection_kind": selection["kind"],
            "job": job, "attempt": row["attempt"], "optimizer_termination": row["status"],
            "model_sha256": checksum(row["path"] / "model.npy"),
            "validation_sha256": checksum(row["path"] / "validation.json")}


def monitor(plan, store):
    counts = {name: 0 for name in ("pending", "running", "completed", "failed", "budget_limited")}
    rows = []
    for job in plan["jobs"]:
        identity = job["configuration_identity"]
        attempts = store.attempts(identity)
        completed = usable_attempt(attempts)
        row = completed or (attempts[-1] if attempts else {"status": "pending"})
        state = row["status"]
        category = "completed" if state == "success" else state if state in counts else "failed"
        counts[category] += 1
        rows.append({"identity": identity, **{name: row[name] for name in
                    ("attempt", "status", "worker", "elapsed_seconds", "latest", "termination", "validation", "error")
                    if name in row}})
    return {"total": len(rows), **counts, "configurations": rows}


def _save_once(path, value):
    if path.exists():
        if read_json(path) != value:
            raise FileExistsError(f"Refusing to overwrite a different record: {path}")
    else:
        write_json(path, value)


def _task_commands(project, output, directory, tickets):
    directory.mkdir(parents=True, exist_ok=False)
    commands = []
    for i, ticket in enumerate(tickets):
        path = directory / f"ticket-{i:04d}.json"
        write_json(path, ticket)
        commands.append([sys.executable, "-B", str(project / "experiment_runner.py"), "--project", str(project),
                         "--output-root", str(output), "_worker", "--ticket", str(path)])
    return commands


def _worker(project, output, ticket):
    threads = ticket.get("threads")
    if type(threads) is not int or threads < 1 or any(os.environ.get(k) != v for k, v in thread_environment(threads).items()):
        raise ValueError("Worker must be launched with its approved thread environment")
    if ticket["kind"] == "benchmark":
        import numpy as np
        rng = np.random.default_rng(42)
        left, right = (rng.normal(size=(192, 192)) for _ in range(2))
        out = np.empty_like(left)
        start = perf_counter()
        for _ in range(ticket["iterations"]):
            np.matmul(left, right, out=out)
        return {"status": "success", "iterations": ticket["iterations"], "seconds": perf_counter() - start}
    from experiment_worker import test_worker, train_worker

    if ticket["kind"] == "train":
        try:
            return train_worker(project, output, ticket)
        except BusyRun as error:
            return {"status": "busy", "message": str(error)}
    if ticket["kind"] == "test":
        return test_worker(project, output, ticket)
    raise ValueError("Unknown worker kind")


def _resource_arguments(parser):
    parser.add_argument("--profile", choices=PROFILES, default="local")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--cpu-budget", type=float)
    parser.add_argument("--reserve-mib", type=int, default=768)
    parser.add_argument("--worker-memory-mib", type=int, default=512)
    parser.add_argument("--max-worker-rss-mib", type=int, default=2048)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output-root", type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("preflight")
    commands.add_parser("environment")
    plan = commands.add_parser("plan")
    plan.add_argument("--kind", choices=(*STAGES, "grid", "repetitions"), required=True)
    plan.add_argument("--from-selection", type=Path)
    plan.add_argument("--save", type=Path)
    train = commands.add_parser("train")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path)
    source.add_argument("--config", type=Path)
    train.add_argument("--authorize-training", action="store_true")
    train.add_argument("--authorize-grid", action="store_true")
    train.add_argument("--smoke-size", type=int)
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--retry", action="store_true")
    train.add_argument("--warm-start", type=Path)
    train.add_argument("--checkpoint-every", type=int, default=5)
    _resource_arguments(train)
    select = commands.add_parser("select")
    select.add_argument("--plan", required=True, type=Path)
    select.add_argument("--save", required=True, type=Path)
    finalize = commands.add_parser("finalize")
    finalize.add_argument("--selection", required=True, type=Path)
    finalize.add_argument("--seed", type=int, choices=SEEDS)
    finalize.add_argument("--save", required=True, type=Path)
    test = commands.add_parser("test")
    test.add_argument("--finalized", required=True, type=Path)
    test.add_argument("--authorize-test", action="store_true")
    _resource_arguments(test)
    review = commands.add_parser("monitor")
    review.add_argument("--plan", required=True, type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--authorize-benchmark", action="store_true")
    benchmark.add_argument("--tasks", type=int, default=24)
    benchmark.add_argument("--iterations", type=int, default=512)
    _resource_arguments(benchmark)
    worker = commands.add_parser("_worker")
    worker.add_argument("--ticket", required=True, type=Path)
    return parser.parse_args()


def execute(args):
    project = args.project.resolve()
    output = (args.output_root or project / "outputs").resolve()
    store = RunStore(output)
    if args.mode == "_worker":
        return _worker(project, output, read_json(args.ticket))
    if args.mode == "environment":
        os.environ.update(thread_environment(2))
        from experiment_worker import software_environment
        import numpy
        import scipy.linalg
        numpy.ones((2, 2)) @ numpy.ones((2, 2))
        return software_environment()
    inputs = verified_inputs(project)
    if args.mode == "preflight":
        return {"status": "passed", "integrity": inputs, "effective_cpu": available_cpu(),
                "available_ram_bytes": available_ram(), "profiles": PROFILES}
    if args.mode == "plan":
        previous = read_json(args.from_selection) if args.from_selection else None
        if previous:
            check_selection(previous, inputs, store)
        result = build_plan(project, inputs, args.kind, previous=previous)
        if args.save:
            _save_once(args.save, result)
        return result
    if args.mode == "monitor":
        return monitor(validate_plan(read_json(args.plan), inputs), store)
    if args.mode == "select":
        os.environ.update(thread_environment(2))
        result = select_plan(validate_plan(read_json(args.plan), inputs), store)
        _save_once(args.save, result)
        return result
    if args.mode == "finalize":
        result = finalize_selection(read_json(args.selection), inputs, store, args.seed)
        _save_once(args.save, result)
        return result

    resources = resources_from_args(args)
    if args.mode == "train":
        plan = ({"kind": "single", "policy": "approved_design",
                 "jobs": [make_job(read_json(args.config), inputs, smoke_size=args.smoke_size)]}
                if args.config else validate_plan(read_json(args.plan), inputs))
        if args.smoke_size is not None and not args.config:
            raise ValueError("Use a single configuration for a bounded smoke run")
        if args.checkpoint_every < 1 or (args.warm_start and (not args.config or not args.retry)):
            raise ValueError("Checkpoint interval must be positive. A warm restart requires one config and explicit retry")
        actions = [{"identity": job["configuration_identity"], "action": store.disposition(
            job["configuration_identity"], retry=args.retry, warm_start=args.warm_start is not None)} for job in plan["jobs"]]
        if args.dry_run:
            return {"status": "dry_run", "training_executed": False, "plan_kind": plan["kind"],
                    "workers": resources.workers, "threads": resources.threads, "jobs": actions}
        if not args.authorize_training or (plan["policy"] == "proposed" and not args.authorize_grid):
            raise ValueError("Explicit training authorization is required. Proposed grid also requires --authorize-grid")
        tickets = [{"kind": "train", "job": job, "authorize_training": True, "retry": args.retry,
                    "warm_start": str(args.warm_start.resolve()) if args.warm_start else None,
                    "checkpoint_every": args.checkpoint_every, "threads": resources.threads}
                   for job, action in zip(plan["jobs"], actions) if action["action"] == "run"]
        if not tickets:
            return {"status": "no_new_attempts", "jobs": actions}
    elif args.mode == "test":
        if not args.authorize_test or resources.workers != 1:
            raise ValueError("Final test evaluation requires explicit authorization and one worker")
        final = read_json(args.finalized)
        if (final.get("status") != "finalized" or final.get("selection_source") != "validation_only"
                or final.get("selection_kind") not in FINAL_SELECTIONS):
            raise ValueError("A finalized configuration is required")
        check_job(final["job"], inputs)
        tickets = [{"kind": "test", "finalized": final, "authorize_test": True, "threads": resources.threads}]
    elif args.mode == "benchmark":
        if not args.authorize_benchmark or not 1 <= args.tasks <= 64 or not 1 <= args.iterations <= 4096:
            raise ValueError("Worker benchmarking requires separate authorization and bounded synthetic workloads")
        tickets = [{"kind": "benchmark", "iterations": args.iterations, "threads": resources.threads}
                   for _ in range(args.tasks)]
    else:
        raise ValueError("Unknown runner mode")
    directory = output / "schedulers" / new_name(args.mode)
    commands = _task_commands(project, output, directory, tickets)
    result = schedule(commands, resources, directory)
    if args.mode == "benchmark" and result["elapsed_seconds"]:
        result["tasks_per_second"] = len([task for task in result["tasks"] if not task["exit_code"]]) / result["elapsed_seconds"]
        write_json(directory / "benchmark_summary.json", result)
    return result


def main():
    try:
        result = execute(_arguments())
    except (OSError, TypeError, ValueError, KeyError) as error:
        print(f"Runner: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result.get("status") in {"failed", "blocked", "resource_blocked", "line_search_failure", "no_eligible_run"})


if __name__ == "__main__":
    raise SystemExit(main())
