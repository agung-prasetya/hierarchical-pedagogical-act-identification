"""Worker-side fitting, checkpointing, and isolated final evaluation."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

from experiment_plan import FINAL_SELECTIONS, OPTIMIZER, SPLIT, cache_directory, check_job, checksum, read_json, verified_inputs
from run_store import (USABLE, RunStore, load_checkpoint, new_name, read_parameters, save_checkpoint,
                       write_json, write_parameters)


@dataclass(frozen=True, slots=True)
class CachedExample:
    record: object
    cache: object

    @property
    def clauses(self):
        return self.record.clauses

    @property
    def gold(self):
        return self.record.gold_tree

    @property
    def embeddings(self):
        return self.cache.for_utterance(self.record.utterance_id)


def load_examples(project, job, partitions):
    from clause_embeddings import ENCODERS, ClauseIndex, load_cache
    from preprocessing import preprocess_records
    from validate_dataset import read_jsonl

    source = (project / "dataset_with_tree.jsonl").read_bytes()
    records, _ = preprocess_records(read_jsonl(source), require_d1=True)
    by_id = {item.utterance_id: item for item in records}
    index = ClauseIndex.from_clauses({item.utterance_id: item.clauses for item in records})
    manifest = read_json(project / SPLIT)["partitions"]
    if set(by_id) != {entry for ids in manifest.values() for entry in ids}:
        raise ValueError("Dataset differs from the split manifest")
    encoder = next(item for item in ENCODERS if item.identifier == job["configuration"]["encoder"])
    if encoder.revision != job["encoder_revision"]:
        raise ValueError("Pinned embedding encoder revision differs")
    cache = load_cache(cache_directory(project, encoder.identifier), encoder, job["dataset_sha256"], index,
                       memory_map=True)
    limit = job["smoke_size"]
    return tuple(tuple(CachedExample(by_id[key], cache) for key in manifest[split][:limit]) for split in partitions)


def software_environment():
    from threadpoolctl import threadpool_info

    return {"python": platform.python_version(), "os": platform.platform(), "architecture": platform.machine(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib",
                                                         "threadpoolctl", "narwhals", "psutil")},
            "threadpools": threadpool_info()}


def resource_usage(started, threads):
    import psutil

    process = psutil.Process()
    cpu = process.cpu_times()
    memory = process.memory_info()
    if sys.platform == "win32":
        peak = getattr(memory, "peak_wset", memory.rss)
    else:
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return {"elapsed_seconds": perf_counter() - started, "rss_bytes": memory.rss,
            "peak_rss_bytes": peak, "cpu_seconds": cpu.user + cpu.system, "threads_per_worker": threads}


def train_worker(project, output_root, ticket):
    from evaluation import evaluate
    from recursive_model import Parameters, RecursiveModel
    from structured_training import OPTIONS, StructuredObjective, TrainingConfig, fit

    if ticket.get("authorize_training") is not True:
        raise ValueError("Explicit training authorization is required")
    inputs = verified_inputs(project)
    job = check_job(ticket["job"], inputs)
    if {**OPTIONS, "method": "L-BFGS-B", "jac": True, "bounds": None} != OPTIMIZER:
        raise ValueError("The installed optimizer interface differs from O1")
    store = RunStore(output_root)
    identity = job["configuration_identity"]
    with store.own(identity):
        warm = ticket.get("warm_start")
        disposition = store.disposition(identity, retry=ticket["retry"], warm_start=warm is not None)
        if disposition != "run":
            return {"status": disposition, "identity": identity}
        initial = None
        warm_record = None
        if warm is not None:
            if not ticket["retry"]:
                raise ValueError("A warm restart requires an explicit retry")
            initial, marker = load_checkpoint(Path(warm), identity)
            warm_record = {"source": str(warm), "iteration": marker["iteration"],
                           "parameters_sha256": marker["parameters_sha256"], "kind": "parameters_only_warm_restart"}
        attempt, state = store.begin(job, warm_record)
        started = perf_counter()
        history, evaluations = [], []
        status = "failed"
        termination = {"status": status, "message": "Run did not reach optimizer termination", "optimizer_status": None}
        environment = {"python": platform.python_version(), "os": platform.platform()}
        try:
            with (attempt / "run.log").open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                try:
                    with (attempt / "progress.jsonl").open("x", encoding="utf-8", buffering=1) as progress:
                        def publish(kind, row):
                            progress.write(json.dumps({"kind": kind, **row}, allow_nan=False) + "\n")
                            progress.flush()
                            state["latest"] = {"kind": kind, **row}
                            write_json(attempt / "state.json", state)

                        def on_evaluation(row):
                            evaluations.append(dict(row))
                            publish("evaluation", row)

                        def on_iteration(row, theta):
                            history.append(dict(row))
                            publish("accepted_iteration", row)
                            if row["iteration"] % ticket["checkpoint_every"] == 0:
                                save_checkpoint(attempt, identity, row["iteration"], theta, row["objective"])

                        train, validation = load_examples(project, job, ("train", "validation"))
                        environment = software_environment()
                        if any(pool["num_threads"] > ticket["threads"] for pool in environment["threadpools"]):
                            raise ValueError("Numerical backend exceeded configured worker thread limit")
                        config = job["configuration"]
                        training = TrainingConfig(beta=config["beta"], gamma=config["gamma"],
                                                  regularization=config["lambda"], seed=config["seed"], encoder=config["encoder"])
                        result = fit(StructuredObjective(train, training), gradient_check_passed=True, initial=initial,
                                     on_evaluation=on_evaluation, on_iteration=on_iteration)
                        termination = {"status": result.status, "message": result.message,
                                       "optimizer_status": result.optimizer_status,
                                       "optimizer_duration_seconds": result.duration_seconds,
                                       "objective_evaluations": len(result.evaluations),
                                       "accepted_iterations": len(result.accepted_iterations)}
                        if result.status in ("success", "budget_limited"):
                            validation_report = evaluate(RecursiveModel(Parameters.from_flat(result.theta), training.gamma), validation)
                            write_parameters(attempt / "model.npy", result.theta)
                            write_json(attempt / "validation.json", validation_report)
                        status = result.status
                except Exception as error:
                    status = "failed"
                    termination = {**termination, "status": status, "message": str(error),
                                   "objective_evaluations": len(evaluations), "accepted_iterations": len(history)}
                    traceback.print_exc(file=log)
        finally:
            write_json(attempt / "history.json", history)
            write_json(attempt / "diagnostics.json", evaluations)
            write_json(attempt / "termination.json", termination)
            write_json(attempt / "environment.json", environment)
            write_json(attempt / "usage.json", resource_usage(started, ticket["threads"]))
        store.commit(attempt, job, status)
        return {"status": status, "identity": identity, "attempt": attempt.name}


def finalized_model(output_root, final, inputs, *, authorize_test):
    if (authorize_test is not True or final.get("status") != "finalized"
            or final.get("selection_source") != "validation_only" or final.get("selection_kind") not in FINAL_SELECTIONS):
        raise ValueError("Explicit test authorization and a finalized validation selection are required")
    job = check_job(final["job"], inputs)
    if job["smoke_size"] is not None:
        raise ValueError("Smoke results cannot authorize final test evaluation")
    attempt_name = final["attempt"]
    if Path(attempt_name).name != attempt_name or not attempt_name.startswith("attempt-"):
        raise ValueError("Invalid finalized attempt path")
    store = RunStore(output_root)
    attempt = store.configuration_path(job["configuration_identity"]) / attempt_name
    run = store.inspect(attempt, job["configuration_identity"])
    if (run["status"] not in USABLE or run["status"] != final.get("optimizer_termination") or run.get("warm_start") is not None
            or final["model_sha256"] != checksum(attempt / "model.npy")
            or final["validation_sha256"] != checksum(attempt / "validation.json")):
        raise ValueError("Finalized model or validation provenance is invalid")
    return job, attempt


def test_worker(project, output_root, ticket):
    from evaluation import evaluate
    from recursive_model import Parameters, RecursiveModel

    inputs = verified_inputs(project)
    job, attempt = finalized_model(output_root, ticket["finalized"], inputs, authorize_test=ticket["authorize_test"])
    started = perf_counter()
    destination = output_root / "test_evaluations" / job["configuration_identity"] / new_name("evaluation")
    destination.mkdir(parents=True)
    write_json(destination / "finalized.json", ticket["finalized"])
    try:
        (test,) = load_examples(project, job, ("test",))
        model = RecursiveModel(Parameters.from_flat(read_parameters(attempt / "model.npy")), job["configuration"]["gamma"])
        write_json(destination / "test_metrics.json", evaluate(model, test))
        result = {"status": "success", "partition": "test", "configuration_identity": job["configuration_identity"]}
    except Exception as error:
        result = {"status": "failed", "partition": "test", "error": str(error)}
    write_json(destination / "usage.json", resource_usage(started, ticket["threads"]))
    write_json(destination / "status.json", result)
    return result
