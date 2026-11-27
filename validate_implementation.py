"""Run local validation sequentially with CPU thread and memory limits."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter

PROJECT = Path(__file__).resolve().parent
REPORTS = PROJECT / "outputs" / "implementation_validation"
MIB = 1024 ** 2
MIN_AVAILABLE = 768 * MIB
MAX_WORKER_RSS = 2048 * MIB
THREADS = {name: "2" for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
                                  "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                  "VECLIB_MAXIMUM_THREADS")}
ENVIRONMENT = {**THREADS, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
               "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "PYTHONUTF8": "1"}
TARGETS = {
    "3.4": ("test_decoding.py", "test_recursive_model.py"),
    "3.5": ("test_structured_training.py", "test_recursive_model.py", "test_decoding.py"),
    "3.6": ("test_evaluation.py", "test_decoding.py"),
    "3.7": ("test_core_integration.py", None),
}


def integrity_check():
    import numpy as np
    from threadpoolctl import threadpool_info
    from build_embedding_cache import run
    from preprocessing import preprocess_records, split_utterances
    from validate_dataset import read_jsonl

    np.ones((2, 2)) @ np.ones((2, 2))
    assert all(pool["num_threads"] <= 2 for pool in threadpool_info()), threadpool_info()
    paths = [PROJECT / name for name in (
        "dataset_with_tree.jsonl", "SPECIFICATION.md", "teacher_intent_experiment.py", "requirements.txt",
        "embedding_models.csv", "hyperparameter_search.csv", "outputs/preprocessing/split_manifest.json",
        "manuscript/draft-paper-en-v4.docx",
    )]
    paths.extend(path for path in (PROJECT / "cache" / "embeddings").rglob("*") if path.is_file())
    paths.extend(path for path in (PROJECT.parent / "experiment11").rglob("*") if path.is_file())
    hashes = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            hashes[os.path.relpath(path, PROJECT).replace(os.sep, "/")] = file_digest(stream, "sha256").hexdigest()
    prior = json.loads((PROJECT / "outputs/recursive_model_validation/phase_3_3_report.json").read_text(encoding="utf-8"))
    phase1 = json.loads((PROJECT / "outputs/preprocessing/validation_report.json").read_text(encoding="utf-8"))
    phase2 = json.loads((PROJECT / "outputs/embedding_validation/cache_reload_validation.json").read_text(encoding="utf-8"))
    assert prior["status"] == phase1["status"] == phase2["status"] == "passed"
    assert prior["unit_tests"]["passed"] == 38 and not prior["unit_tests"]["failures"]
    assert phase1["discrepancies"] == [] and phase1["gold_g1_violations"] == []
    cache_report = run(PROJECT, PROJECT / "cache" / "embeddings", verify_only=True)
    assert cache_report["status"] == "passed" and "sentence_transformers" not in sys.modules
    source = (PROJECT / "dataset_with_tree.jsonl").read_bytes()
    utterances, _ = preprocess_records(read_jsonl(source), require_d1=True)
    parts, checks = split_utterances(utterances)
    manifest = json.loads((PROJECT / "outputs/preprocessing/split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["partitions"] == {name: [item.utterance_id for item in rows] for name, rows in parts.items()}
    counts = {"utterances": len(utterances), "single_clause": sum(len(item.clauses) == 1 for item in utterances),
              "leaf_nodes": sum(len(item.clauses) for item in utterances)}
    counts["multi_clause"] = counts["utterances"] - counts["single_clause"]
    counts["internal_nodes"] = counts["leaf_nodes"] - counts["utterances"]
    counts["total_nodes"] = counts["leaf_nodes"] + counts["internal_nodes"]
    assert all(value == phase1["counts"][name] for name, value in counts.items())
    print("VALIDATION_RESULT " + json.dumps({"integrity_sha256": hashes, "counts": counts,
          "split_sizes": {name: len(rows) for name, rows in parts.items()},
          "zero_normalized_text_overlap": not any(checks["normalized_text_overlap_counts"].values()),
          "cache_count": len(cache_report["encoders"]), "threadpools": threadpool_info()}))


def _stop_tree(process):
    import psutil

    try:
        tree = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        tree = []
    for child in reversed(tree):
        if child.is_running():
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
    if process.poll() is None:
        process.kill()
    process.wait()


def monitored(args):
    import psutil

    command = [sys.executable, "-B", *args]
    started = perf_counter()
    initial = psutil.virtual_memory()
    minimum, peak, pressure = initial.available, 0, None
    output, code = "", None
    if minimum < MIN_AVAILABLE:
        pressure = "Available memory below local safety threshold before process startup"
    else:
        with TemporaryFile(dir=REPORTS) as log:
            process = subprocess.Popen(command, cwd=PROJECT, env={**os.environ, **ENVIRONMENT},
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    minimum = min(minimum, psutil.virtual_memory().available)
                    try:
                        root = psutil.Process(process.pid)
                        rss = 0
                        for worker in [root, *root.children(recursive=True)]:
                            try:
                                rss += worker.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                        peak = max(peak, rss)
                    except psutil.NoSuchProcess:
                        pass
                    if minimum < MIN_AVAILABLE or peak > MAX_WORKER_RSS:
                        pressure = "Available RAM or worker-tree RSS crossed the local safety threshold"
                        _stop_tree(process)
                        break
                    try:
                        process.wait(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    _stop_tree(process)
            code = process.returncode
            log.seek(0)
            output = log.read().decode("utf-8", errors="replace")
    results = [json.loads(line.partition(" ")[2]) for line in output.splitlines()
               if line.startswith("VALIDATION_RESULT ")]
    for line in output.splitlines():
        print("Integrity baseline and cache hashes recorded." if line.startswith('VALIDATION_RESULT {"integrity_sha256"') else line)
    tests = re.search(r"^Ran (\d+) tests? in", output, re.MULTILINE)
    return {"command": subprocess.list2cmdline(command), "exit_code": code,
            "status": "resource_blocked" if pressure else ("passed" if code == 0 else "failed"),
            "resource_limitation": pressure, "duration_seconds": perf_counter() - started,
            "total_ram_bytes": initial.total, "min_available_ram_bytes": minimum,
            "peak_sampled_worker_tree_rss_bytes": peak,
            "tests_run": int(tests[1]) if tests else None, "results": results, "output": output}


def _write_report(name, report):
    destination = REPORTS / f"{name}.json"
    attempts = 1
    while destination.exists():
        destination = REPORTS / f"{name}_retry_{attempts}.json"
        attempts += 1
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def _completed_reports(prefix):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(REPORTS.glob(prefix + "*.json"))]


def _verify_protected_files():
    check = monitored(["validate_implementation.py", "check-data"])
    if check["status"] != "passed":
        return check
    baseline = next((item for item in _completed_reports("preflight") if item["status"] == "passed"), None)
    if baseline is None:
        check.update(status="failed", integrity_discrepancies=["No passing preflight integrity baseline"])
        return check
    before = baseline["commands"][0]["results"][0]["integrity_sha256"]
    after = check["results"][0]["integrity_sha256"]
    changes = [key for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)]
    endpoint = "teacher_intent_experiment.py"
    check["authorized_entry_point_change"] = endpoint in changes
    protected = [key for key in changes if key != endpoint]
    check["protected_hashes_unchanged"] = not protected
    check["protected_files_compared"] = len((before.keys() | after.keys()) - {endpoint})
    if protected:
        check.update(status="failed", integrity_discrepancies=protected)
    return check


def _consolidated(final):
    stages = {phase: next(item for item in reversed(_completed_reports("phase_" + phase.replace(".", "_")))
                          if item["status"] == "passed") for phase in ("3.4", "3.5", "3.6")}
    stages["3.7"] = final
    full_suite = next((item for item in final["commands"]
                       if item.get("full_suite") and item["status"] == "passed"), None)
    accepted = final["status"] == "passed" and full_suite is not None
    commands = [item for report in stages.values() for item in report["commands"]]
    protection = next((item for item in final["commands"] if "protected_hashes_unchanged" in item), {})
    preflights = _completed_reports("preflight")
    return {
        "status": final["status"], "ready_for_phase_3_8": accepted,
        "files_created": ["decoding.py", "structured_training.py", "evaluation.py", "core_pipeline.py",
                          "validate_implementation.py", "tests/test_decoding.py", "tests/test_structured_training.py",
                          "tests/test_evaluation.py", "tests/test_core_integration.py",
                          "outputs/implementation_validation/"],
        "files_modified": ["recursive_model.py", "teacher_intent_experiment.py", "README.md"],
        "phase_implementation": {
            "3.4": "G1 standard and loss-augmented greedy decoding, L1 signatures and loss",
            "3.5": "Full-batch T1 surrogate and analytical gradient, diagnostic O1 SciPy interface",
            "3.6": "Section 6 structure, oracle and joint evaluation, and deterministic validation-only ranking",
            "3.7": "Cache-backed entry point, small exact reference and integrated gradient/immutability checks",
        },
        "compliance_matrix": {
            "D1": ["validated preprocessing gate", "source JSONL SHA-256 invariant"],
            "G1": ["shared admissibility in both decoders", "punctuation-block and exact-structure tests"],
            "L1": ["scoped recursive signatures", "leaf, root, ancestor and alternate-bracketing fixtures"],
            "S1/S2": ["canonical all-node scores", "independent parent increment and argmax tests"],
            "T1": ["all five augmented labels per candidate", "nonnegative approximate hinge and branch-stable derivatives"],
            "E1": ["pinned persistent caches, hashed and reused", "encoder-free standard executable probe"],
            "O1": ["float64 and default 384-dimensional parameters", "optimizer configuration spy and non-finite failure tests"],
            "Section 6": ["hand-computed all-level metrics", "validation order isolated from test metrics"],
        },
        "phase_validation_duration_seconds": {phase: report["duration_seconds"] for phase, report in stages.items()},
        "phase_commands": {phase: [item["command"] for item in report["commands"]] for phase, report in stages.items()},
        "runner_commands": [f"python -B validate_implementation.py {phase}"
                            for phase in ("preflight", "preflight", *stages)],
        "unit_and_regression_tests": {phase: [{"command": item["command"], "tests_run": item["tests_run"],
                                                "status": item["status"]}
                                               for item in report["commands"] if item["tests_run"] is not None]
                                       for phase, report in stages.items()},
        "complete_suite_tests_passed": full_suite["tests_run"] if full_suite else None,
        "gradient_verification": [item for item in full_suite["results"]
                                  if "gradient" in item or "integrated_gradient" in item] if full_suite else [],
        "exact_enumeration_and_gaps": [item["enumeration"] for item in full_suite["results"]
                                       if "enumeration" in item] if full_suite else [],
        "cache_backed_pipeline_probes": [item["core_pipeline"] for item in full_suite["results"]
                                        if "core_pipeline" in item] if full_suite else [],
        "data_and_cache_integrity": {"protected_hashes_unchanged": protection.get("protected_hashes_unchanged"),
                                     "protected_files_compared": protection.get("protected_files_compared"),
                                     "integrity_discrepancies": protection.get("integrity_discrepancies", []),
                                     "details": protection.get("results", [])},
        "resource_controls": {"environment": ENVIRONMENT, "memory_sample_interval_seconds": 0.1,
                              "worker_rss_limit_bytes": MAX_WORKER_RSS, "min_available_threshold_bytes": MIN_AVAILABLE,
                              "peak_worker_tree_rss_bytes": max(item["peak_sampled_worker_tree_rss_bytes"] for item in commands),
                              "minimum_available_bytes_during_phase_validation": min(item["min_available_ram_bytes"] for item in commands),
                              "resource_limitations": [item for item in [*commands, *(r for p in preflights for r in p["commands"])]
                                                       if item["resource_limitation"]]},
        "mathematical_or_implementation_blockers": [item["command"] for item in commands
                                                     if item["status"] == "failed" and "integrity_discrepancies" not in item],
        "optimization_executed": False, "full_dataset_training_executed": False,
        "hyperparameter_selection_executed": False, "final_test_evaluation_executed": False,
        "validation_scope": "The optimizer interface was checked with a solver spy. End-to-end probes used two training-partition utterances and did not fit parameters.",
        "interpretation": "Greedy augmented scores can fall below exact maxima. Gradient checks verify the selected surrogate on stable branches.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "check-data", *TARGETS))
    args = parser.parse_args()
    if args.phase == "check-data":
        integrity_check()
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.phase == "3.7":
        for prefix in ("phase_3_4", "phase_3_5", "phase_3_6"):
            if not any(item["status"] == "passed" for item in _completed_reports(prefix)):
                parser.error(f"Passing validation report required for {prefix}")
    phases = []
    if args.phase == "preflight":
        phases.append(monitored(["validate_implementation.py", "check-data"]))
    for pattern in TARGETS.get(args.phase, ()):
        if any(item["status"] != "passed" for item in phases):
            break
        cmd = ["-m", "unittest", "discover", "-s", "tests", "-v"]
        if pattern is not None:
            cmd += ["-p", pattern]
        phases.append({**monitored(cmd), "full_suite": pattern is None})
    if args.phase == "3.7" and all(item["status"] == "passed" for item in phases):
        phases.append(_verify_protected_files())
    status = next((item["status"] for item in phases if item["status"] != "passed"), "passed")
    report = {"phase": args.phase, "status": status, "cpu_environment": ENVIRONMENT,
              "minimum_available_ram_bytes_threshold": MIN_AVAILABLE, "maximum_worker_rss_bytes_threshold": MAX_WORKER_RSS,
              "duration_seconds": sum(item["duration_seconds"] for item in phases), "commands": phases}
    destination = _write_report("preflight" if args.phase == "preflight" else f"phase_{args.phase.replace('.', '_')}", report)
    print(f"{args.phase}: {status}; report {destination}")
    if args.phase == "3.7":
        print(f"Consolidated: {_write_report('consolidated_report', _consolidated(report))}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
