"""Score all seven frozen submission methods on the authorized test partition."""

import argparse
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import evaluate_submission as submission
from comparison_variants import ablation_metrics, b3_tree
from evaluation import Evaluation, NA
from experiment_plan import check_job, checksum, fingerprint, read_json, verified_inputs
from experiment_worker import software_environment
from run_store import load_checkpoint, write_json
from summarize_comparisons import FIELDS, csv_file, metric

OUT = submission.OUT
METHODS = ("B1", "B2", "B3", "P1", "A1", "A2", "C1")
AUTHORIZED_ITERATIONS = {"P1": 30, "A1": 25, "A2": 20, "C1": 35}
RESULT = OUT / "final_test_results.json"


def verify(path, digest):
    if checksum(path) != digest:
        raise ValueError(f"Frozen checksum differs for {path}")
    return path


def checkpoint(record, identity):
    path = OUT / record["parameters_path"]
    expected = record.get("parameters_sha256") or record["checkpoint"]["parameters_sha256"]
    verify(path, expected)
    theta, marker = load_checkpoint(path.parent, identity)
    if marker["iteration"] != record["iteration"] or marker["parameters_sha256"] != expected:
        raise ValueError(f"Frozen checkpoint marker differs for {path}")
    if "checkpoint" in record and marker != record["checkpoint"]:
        raise ValueError(f"Frozen checkpoint metadata differs for {path}")
    return theta


def verified_selection():
    inputs = verified_inputs(submission.PROJECT)
    freeze_path = OUT / "comparative_freeze.json"
    freeze_digest = checksum(freeze_path)
    freeze = read_json(freeze_path)
    methods = freeze["methods"]
    if (freeze["status"], freeze["partition"], set(methods)) != ("complete", "validation", set(METHODS)):
        raise ValueError("Expected the complete seven-method validation freeze")
    for method, iteration in AUTHORIZED_ITERATIONS.items():
        if methods[method]["iteration"] != iteration:
            raise ValueError(f"Freeze differs from the authorized checkpoint for {method}")
    verify(OUT / "experimental_deviations.md", freeze["protocol_sha256"])

    original = read_json(verify(OUT / "frozen_selection.json", freeze["original_freeze_sha256"]))
    verify(OUT / "evaluate_submission.py", original["evaluation_script_sha256"])
    old_validation = read_json(OUT / "validation_results.json")
    if (old_validation["freeze_sha256"] != freeze["original_freeze_sha256"]
            or old_validation["selected_iteration"] != methods["P1"]["iteration"]):
        raise ValueError("Original validation history differs from the freeze")
    if any(methods[key] != original[key] for key in ("P1", "B1", "B2")):
        raise ValueError("Original three methods differ from the comparative freeze")

    p1_job = check_job(original["job"], inputs)
    jobs = {key: p1_job for key in ("P1", "B1", "B2")}
    thetas = {"P1": checkpoint(methods["P1"], p1_job["configuration_identity"])}
    b2 = methods["B2"]
    if b2["labels"] != list(submission.LABELS):
        raise ValueError("B2 label order differs")
    with np.load(verify(OUT / b2["weights_path"], b2["sha256"]), allow_pickle=False) as weights:
        b2_weights = (weights["coefficients"], weights["intercept"])
    if tuple(array.shape for array in b2_weights) != ((5, 384), (5,)) or not all(
        np.isfinite(array).all() for array in b2_weights
    ):
        raise ValueError("Malformed B2 weights")

    attempt = submission.PROJECT / old_validation["failed_attempt_path"]
    completion = read_json(attempt / "completion.json")
    if completion["configuration_identity"] != p1_job["configuration_identity"]:
        raise ValueError("P1 historical attempt identity differs")
    for name in ("resolved_config.json", "termination.json"):
        verify(attempt / name, completion["artifacts"][name])
    if read_json(attempt / "resolved_config.json")["job"] != p1_job:
        raise ValueError("P1 historical configuration differs")
    termination = {"P1": read_json(attempt / "termination.json"),
                   "B1": {"status": "no_optimizer"},
                   "B2": {"status": "success", "iterations": b2["iterations"][0]}}

    environment = software_environment()
    if environment["packages"] != original["environment"]["packages"]:
        raise ValueError("Software versions differ from the original freeze")

    for method in ("B3", "A1", "A2", "C1"):
        record = methods[method]
        directory = OUT / "comparisons" / method
        config = read_json(verify(directory / "configuration.json", record["configuration_sha256"]))
        validation = read_json(verify(directory / "results.json", record["validation_results_sha256"]))
        job = check_job(config["job"], inputs)
        if (config["method"] != method or config["identity"] != fingerprint({"method": method, "job": job})
                or config["environment"]["packages"] != environment["packages"]):
            raise ValueError(f"Frozen configuration or environment differs for {method}")
        for name, digest in config["code_sha256"].items():
            verify(OUT / name, digest)
        selected = validation["selected"]
        if (record["iteration"] != selected["iteration"]
                or OUT / record["parameters_path"] != directory / selected["parameters_path"]):
            raise ValueError(f"Validation selection differs from the freeze for {method}")
        if method == "B3":
            if record["parameters_sha256"] != selected["parameters_sha256"]:
                raise ValueError("B3 validation weights differ from the freeze")
            b3_path = verify(OUT / record["parameters_path"], record["parameters_sha256"])
            b3_settings = validation["estimator_settings"]
        else:
            if record["parameters_sha256"] != selected["checkpoint"]["parameters_sha256"]:
                raise ValueError(f"Validation parameters differ from the freeze for {method}")
            thetas[method] = checkpoint(record, config["identity"])
        jobs[method] = job
        termination[method] = read_json(directory / "termination.json")

    if inputs["partition_sizes"]["test"] != 357:
        raise ValueError("Expected the full original test partition of 357 utterances")
    provenance = {
        "comparative_freeze_sha256": freeze_digest,
        "original_freeze_sha256": freeze["original_freeze_sha256"],
        "protocol_sha256": freeze["protocol_sha256"],
        "evaluator_sha256": checksum(__file__),
        "input_fingerprints": inputs,
        "environment": environment,
        "frozen_models": methods,
    }
    return jobs, thetas, b2_weights, b3_path, b3_settings, termination, provenance


def b3_metrics(batch, x, y, path, settings):
    models = []
    with np.load(path, allow_pickle=False) as array:
        for prefix, classes, columns in (("parser", 2, 768), ("classifier", 5, 384)):
            model = LogisticRegression(**settings)
            model.coef_ = array[f"{prefix}_coefficients"]
            model.intercept_ = array[f"{prefix}_intercept"]
            model.classes_ = array[f"{prefix}_classes"]
            model.n_features_in_ = columns
            rows = 1 if classes == 2 else classes
            if (model.coef_.shape != (rows, columns) or model.intercept_.shape != (rows,)
                    or model.classes_.tolist() != list(range(classes))
                    or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
                raise ValueError(f"Malformed B3 {prefix} weights")
            models.append(model)
    parser, classifier = models
    accumulator = Evaluation()
    for example in batch:
        tree, oracle = b3_tree(example, parser, classifier)
        accumulator.add(example.gold, tree, oracle)
    results = accumulator.report()
    results["leaf"] = submission.leaf_metrics(y, classifier.predict(x), len(batch))
    if results["leaf"]["macro_f1"] != results["oracle"]["leaf_macro_f1"]:
        raise ValueError("B3 leaf evaluation differs from oracle leaves")
    return results


def evaluate():
    jobs, thetas, b2_weights, b3_path, b3_settings, termination, provenance = verified_selection()
    (l6,) = submission.examples(jobs["P1"], "test")
    (l12,) = submission.examples(jobs["C1"], "test")
    x, y = submission.leaf_data(l6)
    x12, y12 = submission.leaf_data(l12)
    if len(l6) != 357 or len(l12) != 357 or not np.array_equal(y, y12):
        raise ValueError("Test coverage or leaf alignment differs between encoders")
    majority = provenance["frozen_models"]["B1"]["majority_label"]
    results = submission.baseline_metrics(submission.LABELS.index(majority), *b2_weights, l6, x, y)
    for record in results.values():
        record["oracle"] = record.pop("oracle_all_nodes")
    results["B3"] = b3_metrics(l6, x, y, b3_path, b3_settings)
    for method in AUTHORIZED_ITERATIONS:
        scorer = ablation_metrics if method == "A1" else submission.p1_metrics
        batch, features, labels = (l12, x12, y12) if method == "C1" else (l6, x, y)
        results[method] = scorer(thetas[method], jobs[method], batch, features, labels)
    if any(record["leaf"]["accuracy"]["denominator"] != len(y) or
           record["leaf"]["accuracy"]["eligible_utterances"] != 357 for record in results.values()):
        raise ValueError("A method did not score the complete test leaf split")

    return {"partition": "test", "selection_partition": "validation", "utterances": len(l6), "leaves": len(y),
            "prior_exposure": "Experiment 11 test results on this split were inspected before Experiment 12.",
            "jobs": jobs, "B3_estimator_settings": b3_settings, "optimizer_termination": termination,
            "methods": {method: results[method] for method in METHODS}, "provenance": provenance}


EXTRA_FIELDS = {
    **{f"structural_{scope}_{stat}": f"structure.{scope}.{stat}.value"
       for scope in ("including_root", "excluding_root") for stat in ("precision", "recall")},
    **{f"oracle_{scope}_macro_f1_{count}": f"oracle.{scope}macro_f1.{key}.value"
       for scope in ("", "leaf_", "internal_") for count, key in ((5, "five_labels"), (4, "four_acts"))},
    **{f"joint_{scope}_{stat}": f"joint.{scope}.{stat}.value"
       for scope in ("all_nodes", "non_null", "leaf_non_null", "internal_non_null")
       for stat in ("precision", "recall")},
}


def export_csv(data):
    comparison, per_class = [], []
    for method, results in data["methods"].items():
        checkpoint_iteration = data["provenance"]["frozen_models"][method].get("iteration")
        comparison.append({"method": method, "checkpoint_iteration": checkpoint_iteration or NA,
                           **{name: metric(results, path) for name, path in (FIELDS | EXTRA_FIELDS).items()}})
        for scope in ("leaf", "oracle", "joint"):
            for label in submission.LABELS:
                entry = metric(results, f"{scope}.per_class.{label}")
                if not isinstance(entry, dict):
                    entry = {}
                row = {"method": method, "scope": scope, "label": label,
                       "gold_support": entry.get("gold", NA), "predicted": entry.get("predicted", NA),
                       "tp": entry.get("tp", NA), "fp": entry.get("fp", NA), "fn": entry.get("fn", NA),
                       "eligible_utterances": metric(entry, "f1.eligible_utterances")}
                for key in ("precision", "recall", "f1"):
                    row[key] = metric(entry, f"{key}.value")
                    row[f"{key}_denominator"] = metric(entry, f"{key}.denominator")
                per_class.append(row)
    csv_file("final_test_comparison.csv", list(comparison[0]), comparison)
    csv_file("final_test_per_class.csv", list(per_class[0]), per_class)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-test", action="store_true", required=True)
    parser.parse_args()
    if RESULT.exists():
        parser.error("Final test results already exist")
    with threadpool_limits(limits=2):
        data = evaluate()
        write_json(RESULT, data)
        export_csv(data)
    print(f"Scored {len(data['methods'])} frozen methods on {data['utterances']} utterances and {data['leaves']} leaves.")
