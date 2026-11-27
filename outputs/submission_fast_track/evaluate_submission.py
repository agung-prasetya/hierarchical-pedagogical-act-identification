"""Evaluate recovered P1 checkpoints and fixed leaf baselines for experiment12."""

import argparse
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
sys.path.insert(0, str(PROJECT))

from evaluation import NA, _class_metrics, _macro_pair, _ratio, evaluate, select_validation_configuration
from experiment_plan import SPLIT, cache_directory, check_job, checksum, make_job, read_json, verified_inputs
from experiment_worker import software_environment
from preprocessing import CANONICAL_LABELS, preprocess_records, walk_nodes
from recursive_model import Parameters, RecursiveModel
from run_store import load_checkpoint, read_parameters, write_json
from structured_training import TrainingExample

ATTEMPT = "attempt-20261127T001532993501Z-0eaea0e9a41e43cf9bc877d47938e019"
ITERATIONS = (5, 10, 15, 20, 25, 30)
B2_SETTINGS = dict(C=1.0, l1_ratio=0.0, random_state=42, solver="lbfgs",
                   fit_intercept=True, class_weight=None, max_iter=100, tol=1e-4)
LABELS = CANONICAL_LABELS


def examples(job, *splits):
    manifest = read_json(PROJECT / SPLIT)["partitions"]
    selected = {key for split in splits for key in manifest[split]}
    records = []
    import json

    with (PROJECT / "dataset_with_tree.jsonl").open("rb") as source:
        for line in source:
            if not line.strip():
                continue
            match = re.match(rb'^\s*\{\s*"id"\s*:\s*(\d+)\s*,', line)
            if match is None:
                raise ValueError("Unexpected dataset row prefix")
            if int(match[1]) in selected:
                records.append(json.loads(line))
    prepared, _ = preprocess_records(records)
    by_id = {item.utterance_id: item for item in prepared}
    if by_id.keys() != selected:
        raise ValueError("Selected split coverage differs from the manifest")

    directory = cache_directory(PROJECT, job["configuration"]["encoder"])
    index = read_json(directory / "clause_index.json")
    rows_by_id = {item["utterance_id"]: item["rows"] for item in index["utterances"]}
    matrix = np.load(directory / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    texts = index["unique_texts"]
    if matrix.dtype != np.float64 or matrix.shape != (len(texts), 384):
        raise ValueError("Unexpected cache matrix shape or dtype")

    def example(key):
        item = by_id[key]
        rows = rows_by_id[key]
        if [texts[row] for row in rows] != [clause.text for clause in item.clauses]:
            raise ValueError(f"Cache clause alignment differs for utterance {key}")
        features = matrix[rows]
        if not np.isfinite(features).all() or not np.allclose(
            np.linalg.norm(features, axis=1), 1, atol=1e-6, rtol=0
        ):
            raise ValueError(f"Invalid cache vectors for utterance {key}")
        return TrainingExample(item.clauses, features, item.gold_tree)

    return tuple(tuple(example(key) for key in manifest[split]) for split in splits)


def leaf_data(batch):
    features = np.concatenate([item.embeddings for item in batch])
    labels = np.array([
        LABELS.index(node.label) for item in batch
        for node in sorted(walk_nodes(item.gold), key=lambda node: node.start) if not node.children
    ])
    if len(features) != len(labels):
        raise ValueError("Leaf feature and gold-label counts differ")
    return features, labels


def leaf_metrics(gold, predicted, utterances):
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(matrix, (gold, predicted), 1)
    return {
        "accuracy": _ratio(int(matrix.trace()), len(gold), utterances),
        "macro_f1": _macro_pair(matrix, utterances),
        "per_class": _class_metrics(matrix, utterances),
        "confusion_matrix": {"labels": list(LABELS), "counts": matrix.tolist()},
    }


def p1_metrics(theta, job, batch, x, y):
    model = RecursiveModel(Parameters.from_flat(theta), job["configuration"]["gamma"])
    metrics = evaluate(model, batch)
    predictions = [LABELS.index(model.predict_label(row)) for row in x]
    metrics["leaf"] = leaf_metrics(y, predictions, len(batch))
    if metrics["leaf"]["macro_f1"] != metrics["oracle"]["leaf_macro_f1"]:
        raise ValueError("Direct P1 leaf predictions disagree with the oracle leaf metric")
    non_null = metrics["joint"]["leaf_non_null"]
    confusion = np.asarray(metrics["leaf"]["confusion_matrix"]["counts"])
    if (non_null["tp"], non_null["predicted"], non_null["gold"]) != (
        int(confusion[:4, :4].trace()), int(confusion[:, :4].sum()), int(confusion[:4, :].sum())
    ):
        raise ValueError("Direct P1 leaf predictions disagree with standard decoding")
    return metrics


def baseline_metrics(majority, coefficients, intercept, batch, x, y):
    return {
        "B1": {"leaf": leaf_metrics(y, np.full(len(y), majority), len(batch)), "structure": NA,
               "oracle_all_nodes": NA, "joint": NA},
        "B2": {"leaf": leaf_metrics(y, np.argmax(x @ coefficients.T + intercept, axis=1), len(batch)),
               "structure": NA, "oracle_all_nodes": NA, "joint": NA},
    }


def validate(inputs):
    job = make_job(read_json(PROJECT / "configs/baseline.json"), inputs)
    identity = job["configuration_identity"]
    attempt = PROJECT / "outputs/runs" / identity / ATTEMPT
    check_job(read_json(attempt / "resolved_config.json")["job"], inputs)
    completion = read_json(attempt / "completion.json")
    termination = read_json(attempt / "termination.json")
    if (completion["configuration_identity"], completion["status"], termination["status"],
            termination["optimizer_status"]) != (identity, "line_search_failure", "line_search_failure", 2):
        raise ValueError("Unexpected completion or termination")
    for name, digest in completion["artifacts"].items():
        if checksum(attempt / name) != digest:
            raise ValueError(f"Failed attempt artifact has changed: {name}")
    history = read_json(attempt / "history.json")
    diagnostics = read_json(attempt / "diagnostics.json")
    if len(history) != termination["accepted_iterations"] or len(diagnostics) != termination["objective_evaluations"]:
        raise ValueError("Failed attempt history and termination counts differ")

    schedule = [
        {"iteration": iteration, "order": order}
        for order, iteration in enumerate(ITERATIONS)
    ]
    write_json(OUT / "checkpoint_order.json", schedule)
    train, validation = examples(job, "train", "validation")
    x_val, y_val = leaf_data(validation)
    candidates = []
    for slot in schedule:
        iteration = slot["iteration"]
        relative = Path("checkpoints") / f"iteration-{iteration:06d}"
        source = attempt / relative
        theta, marker = load_checkpoint(source, identity)
        accepted = history[iteration - 1]
        if marker["iteration"] != accepted["iteration"] or marker["iteration"] != iteration or (
            marker["objective"] != accepted["objective"]
        ):
            raise ValueError("Checkpoint metadata disagrees with the accepted-iteration history")
        recovered = OUT / relative
        recovered.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoint.json", "theta.npy"):
            shutil.copyfile(source / name, recovered / name)
            if checksum(recovered / name) != checksum(source / name):
                raise ValueError("Recovered copy differs from the historical artifact")
        metrics = p1_metrics(theta, job, validation, x_val, y_val)
        candidates.append({**slot, "checkpoint": marker, "accepted_history": accepted,
                           "parameters_path": (relative / "theta.npy").as_posix(), "validation": metrics})
        print(f"P1 iteration {iteration} evaluated", flush=True)

    selected = select_validation_configuration(candidates)
    x_train, y_train = leaf_data(train)
    counts = np.bincount(y_train, minlength=len(LABELS))
    if not counts.all():
        raise ValueError("Multinomial B2 requires all five labels in the training partition")
    majority = int(np.argmax(counts))
    classifier = LogisticRegression(**B2_SETTINGS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(x_train, y_train)
    if classifier.classes_.tolist() != list(range(len(LABELS))):
        raise ValueError("B2 coefficient rows differ from canonical label order")
    logits = x_val @ classifier.coef_.T + classifier.intercept_
    if not np.array_equal(classifier.predict(x_val), np.argmax(logits, axis=1)):
        raise ValueError("Frozen B2 linear prediction differs from sklearn")
    baselines = baseline_metrics(majority, classifier.coef_, classifier.intercept_, validation, x_val, y_val)
    weights = OUT / "B2_weights.npz"
    np.savez(weights, coefficients=classifier.coef_, intercept=classifier.intercept_)
    environment = software_environment()
    frozen = {
        "selection_partition": "validation",
        "job": job,
        "P1": {key: selected[key] for key in ("iteration", "parameters_path", "checkpoint")},
        "B1": {"majority_label": LABELS[majority], "tie_break": "canonical order",
               "training_leaf_counts": dict(zip(LABELS, counts.tolist()))},
        "B2": {"settings": B2_SETTINGS, "objective": "multinomial cross-entropy with L2", "labels": list(LABELS),
               "iterations": classifier.n_iter_.tolist(), "weights_path": weights.name, "sha256": checksum(weights)},
        "evaluation_script_sha256": checksum(__file__),
        "environment": environment,
    }
    write_json(OUT / "frozen_selection.json", frozen)
    write_json(OUT / "validation_results.json", {
        "partition": "validation",
        "training": {"utterances": len(train), "leaves": len(y_train)},
        "validation": {"utterances": len(validation), "leaves": len(y_val)},
        "failed_attempt_path": attempt.relative_to(PROJECT).as_posix(),
        "termination": termination,
        "last_accepted": history[-1],
        "last_evaluation": diagnostics[-1],
        "historical_state": read_json(attempt / "state.json")["status"],
        "terminal_model_available": (attempt / "model.npy").exists(),
        "candidates": candidates,
        "selected_iteration": selected["iteration"],
        "baseline_metrics": baselines,
        "freeze_sha256": checksum(OUT / "frozen_selection.json"),
    })


def final_test(inputs):
    target = OUT / "test_results.json"
    if target.exists():
        raise ValueError(f"Final results already exist at {target}")
    frozen = read_json(OUT / "frozen_selection.json")
    validation = read_json(OUT / "validation_results.json")
    if (checksum(OUT / "frozen_selection.json") != validation["freeze_sha256"]
            or checksum(__file__) != frozen["evaluation_script_sha256"]
            or software_environment()["packages"] != frozen["environment"]["packages"]):
        raise ValueError("Frozen protocol or software version has changed")
    job = check_job(frozen["job"], inputs)
    p1 = frozen["P1"]
    parameter_file = OUT / p1["parameters_path"]
    b2 = frozen["B2"]
    weights = OUT / b2["weights_path"]
    if checksum(parameter_file) != p1["checkpoint"]["parameters_sha256"] or checksum(weights) != b2["sha256"]:
        raise ValueError("Frozen model parameters have changed")
    theta = read_parameters(parameter_file)
    with np.load(weights, allow_pickle=False) as arrays:
        coefficients, intercept = arrays["coefficients"], arrays["intercept"]
    (batch,) = examples(job, "test")
    x, y = leaf_data(batch)
    baselines = baseline_metrics(LABELS.index(frozen["B1"]["majority_label"]), coefficients, intercept, batch, x, y)
    write_json(target, {
        "partition": "test", "utterances": len(batch), "leaves": len(y),
        "freeze_sha256": validation["freeze_sha256"], "selected_iteration": p1["iteration"],
        "models": {"P1": p1_metrics(theta, job, batch, x, y), **baselines},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("validation", "test"), required=True)
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args()
    if args.partition == "test" and not args.authorize_test:
        parser.error("Test evaluation requires explicit researcher authorization and --authorize-test")
    with threadpool_limits(limits=1):
        inputs = verified_inputs(PROJECT)
        if args.partition == "validation":
            validate(inputs)
        else:
            final_test(inputs)


if __name__ == "__main__":
    main()
