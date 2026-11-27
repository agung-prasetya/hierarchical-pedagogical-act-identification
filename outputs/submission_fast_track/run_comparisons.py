"""Train one comparison on the fixed training split and select on validation."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import evaluate_submission as submission
from evaluation import select_validation_configuration
from experiment_plan import checksum, fingerprint, make_job, read_json, verified_inputs
from experiment_worker import software_environment
from run_store import load_checkpoint, save_checkpoint, write_json
from structured_training import StructuredObjective, TrainingConfig, fit


def run(method, output):
    inputs = verified_inputs(submission.PROJECT)
    config = read_json(submission.PROJECT / "configs/baseline.json")
    if method == "C1":
        config["encoder"] = "sentence-transformers/all-MiniLM-L12-v2"
    job = make_job(config, inputs)
    identity = fingerprint({"method": method, "job": job})
    files = ("run_comparisons.py", "comparison_variants.py", "evaluate_submission.py")
    provenance = {name: checksum(submission.OUT / name) for name in files if (submission.OUT / name).exists()}
    write_json(output / "configuration.json", {"method": method, "job": job, "identity": identity,
               "code_sha256": provenance, "environment": software_environment()})
    train, validation = submission.examples(job, "train", "validation")
    x_val, y_val = submission.leaf_data(validation)

    if method == "B3":
        from comparison_variants import run_two_stage
        run_two_stage(train, validation, output)
        return

    settings = TrainingConfig(beta=config["beta"], gamma=config["gamma"],
                              regularization=config["lambda"], seed=config["seed"], encoder=config["encoder"])
    score = submission.p1_metrics
    if method == "C1":
        objective = StructuredObjective(train, settings)
    else:
        from comparison_variants import AblationObjective, ablation_metrics
        objective = AblationObjective(train, settings, method)
        if method == "A1":
            score = ablation_metrics

    from recursive_model import Parameters
    theta = Parameters.initialize(settings.seed).flatten()
    check = gradient_check(method, train[:12], settings, theta)
    write_json(output / "gradient_check.json", check)
    if not check["passed"]:
        raise ValueError("Local deterministic gradient check did not pass")

    with (output / "progress.jsonl").open("x", buffering=1) as progress:
        def iteration(row, parameters):
            progress.write(json.dumps({"kind": "accepted", **row}) + "\n")
            if row["iteration"] % 5 == 0:
                save_checkpoint(output, identity, row["iteration"], parameters, row["objective"])

        def evaluation(row):
            progress.write(json.dumps({"kind": "evaluation", **row}) + "\n")

        result = fit(objective, gradient_check_passed=True, initial=theta,
                     on_evaluation=evaluation, on_iteration=iteration)

    termination = {"status": result.status, "optimizer_status": result.optimizer_status,
                   "message": result.message, "iterations": len(result.accepted_iterations),
                   "evaluations": len(result.evaluations), "seconds": result.duration_seconds}
    write_json(output / "termination.json", termination)
    candidates = []
    for order, directory in enumerate(sorted((output / "checkpoints").glob("iteration-*"))):
        parameters, marker = load_checkpoint(directory, identity)
        metrics = score(parameters, job, validation, x_val, y_val)
        candidates.append({"order": order, "iteration": marker["iteration"], "checkpoint": marker,
                           "parameters_path": str(directory.relative_to(output) / "theta.npy"),
                           "validation": metrics})
    selected = select_validation_configuration(candidates) if candidates else None
    write_json(output / "results.json", {"candidates": candidates, "selected": selected,
                "validation_utterances": len(validation), "validation_leaves": len(y_val)})
    print(f"{method} {termination['status']} selected={selected['iteration'] if selected else None}", flush=True)


def gradient_check(method, train, settings, theta):
    if method == "C1":
        probe = StructuredObjective(train, settings)
    else:
        from comparison_variants import AblationObjective
        probe = AblationObjective(train, settings, method)
    base = probe.evaluate(theta, trace=True)
    repeated = probe.evaluate(theta, trace=True)
    deterministic = (base.diagnostics == repeated.diagnostics and base.branches == repeated.branches
                     and np.array_equal(base.gradient, repeated.gradient))
    step = 1e-5
    rng = np.random.default_rng(42)
    directions = [base.gradient / np.linalg.norm(base.gradient)]
    for _ in range(2):
        direction = rng.standard_normal(theta.shape)
        directions.append(direction / np.linalg.norm(direction))
    checks = []
    branch = lambda result: [(signature, margin > 0) for signature, margin, _ in result.branches]
    for direction in directions:
        plus = probe.evaluate(theta + step * direction, trace=True)
        minus = probe.evaluate(theta - step * direction, trace=True)
        stable = branch(plus) == branch(base) == branch(minus)
        finite = (plus.diagnostics.objective - minus.diagnostics.objective) / (2 * step)
        analytical = float(base.gradient @ direction)
        checks.append({"stable": stable, "finite_difference": finite, "analytical": analytical,
                       "absolute_error": abs(finite - analytical)})
    stable_checks = [row for row in checks if row["stable"]]
    return {"training_utterances": len(train), "step": step, "deterministic": deterministic, "directions": checks,
            "passed": deterministic and bool(stable_checks)
            and all(row["absolute_error"] < 2e-7 for row in stable_checks)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("A1", "A2", "B3", "C1"))
    args = parser.parse_args()
    output = submission.OUT / "comparisons" / args.method
    output.mkdir(parents=True, exist_ok=False)
    try:
        with threadpool_limits(limits=2):
            run(args.method, output)
    except Exception as error:
        write_json(output / "execution_error.json", {"type": type(error).__name__, "message": str(error)})
        raise
