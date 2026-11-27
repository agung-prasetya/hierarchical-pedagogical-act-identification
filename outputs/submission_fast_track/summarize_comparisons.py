"""Build validation-only comparison tables and freeze selected artifacts."""

import csv
from pathlib import Path

from evaluate_submission import OUT
from evaluation import select_validation_configuration
from experiment_plan import checksum, read_json
from run_store import write_json

METHODS = ("P1", "B1", "B2", "B3", "A1", "A2", "C1")
FACTORS = {
    "P1": "reference", "B1": "training leaf majority", "B2": "independent clause classifier",
    "B3": "separate parser and classifier", "A1": "no sentence-boundary constraints",
    "A2": "labeled-span loss", "C1": "all-MiniLM-L12-v2",
}
FIELDS = {
    "leaf_accuracy": "leaf.accuracy.value",
    "leaf_macro_f1_5": "leaf.macro_f1.five_labels.value",
    "leaf_macro_f1_4": "leaf.macro_f1.four_acts.value",
    "structural_f1": "structure.including_root.f1.value",
    "root_excluded_structural_f1": "structure.excluding_root.f1.value",
    "structural_exact_ge2": "structure.exact_n_ge_2.value",
    "structural_exact_ge3": "structure.exact_n_ge_3.value",
    "oracle_accuracy": "oracle.accuracy.value",
    "oracle_macro_f1_5": "oracle.macro_f1.five_labels.value",
    "joint_labeled_span_f1": "joint.all_nodes.f1.value",
    "joint_non_null_f1": "joint.non_null.f1.value",
    "leaf_non_null_f1": "joint.leaf_non_null.f1.value",
    "internal_non_null_f1": "joint.internal_non_null.f1.value",
    "strict_tree_exact_all": "joint.strict_all.value",
    "strict_tree_exact_ge2": "joint.strict_multi_clause.value",
}


def metric(values, path):
    for component in path.split("."):
        if not isinstance(values, dict):
            return "N/A"
        values = values.get(component)
    return "N/A" if values is None else values


def csv_file(name, fields, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_tables():
    original = read_json(OUT / "validation_results.json")
    freeze_path = OUT / "frozen_selection.json"
    freeze = read_json(freeze_path)
    if checksum(freeze_path) != original["freeze_sha256"]:
        raise ValueError("Original submission freeze checksum differs")
    p1 = select_validation_configuration(original["candidates"])
    records = {"P1": {"selected": p1, "candidates": original["candidates"]}}
    for method in ("B1", "B2"):
        records[method] = {"selected": {"validation": original["baseline_metrics"][method]}}
    termination = {
        "P1": {"joint": {**original["termination"], "iterations": original["termination"]["accepted_iterations"],
                         "evaluations": original["termination"]["objective_evaluations"]}},
        "B1": {"majority": {"status": "no_optimizer"}},
        "B2": {"leaf_classifier": {"status": "success", "iterations": freeze["B2"]["iterations"][0]}},
    }
    frozen = {"original_freeze_sha256": checksum(freeze_path), "partition": "validation",
              "selection": "all verified multiples of five accepted iterations, Section 6 ranking, earliest iteration on ties",
              "methods": {"P1": freeze["P1"], "B1": freeze["B1"], "B2": freeze["B2"]}}
    rows, termination_rows = [], []
    for method in METHODS:
        directory = OUT / "comparisons" / method
        if method not in records:
            results = directory / "results.json"
            ended = directory / "termination.json"
            error = directory / "execution_error.json"
            if results.exists():
                records[method] = read_json(results)
            if ended.exists():
                value = read_json(ended)
                termination[method] = value if method == "B3" else {"joint": value}
            elif error.exists():
                termination[method] = {"execution": {"status": "failed", **read_json(error)}}
        record = records.get(method, {})
        selected = record.get("selected")
        if selected:
            result_status = "completed"
            if method in ("B3", "A1", "A2", "C1"):
                path = directory / selected["parameters_path"]
                digest = selected.get("parameters_sha256") or selected["checkpoint"]["parameters_sha256"]
                if checksum(path) != digest:
                    raise ValueError(f"{method} selected model checksum differs")
                frozen["methods"][method] = {"iteration": selected.get("iteration"),
                    "parameters_path": path.relative_to(OUT).as_posix(), "parameters_sha256": digest,
                    "configuration_sha256": checksum(directory / "configuration.json"),
                    "validation_results_sha256": checksum(directory / "results.json")}
        elif method in records or (directory / "execution_error.json").exists():
            result_status = "unavailable"
        else:
            result_status = "pending"

        capped_candidates = [item for item in record.get("candidates", []) if item["iteration"] <= 30]
        capped = select_validation_configuration(capped_candidates) if capped_candidates else {}
        values = selected["validation"] if selected else {}
        rows.append({"method": method, "experimental_factor": FACTORS[method], "result_status": result_status,
                     "selected_iteration": selected.get("iteration") if selected else None,
                     "eligible_checkpoints": len(record["candidates"]) if "candidates" in record else "N/A",
                     **{key: metric(values, path) for key, path in FIELDS.items()},
                     "through_30_selected_iteration": capped.get("iteration"),
                     "through_30_joint_non_null_f1": metric(capped.get("validation", {}), FIELDS["joint_non_null_f1"]),
                     })
        statuses = termination.get(method, {"joint": {"status": "pending"}})
        for stage, status in statuses.items():
            termination_rows.append({"method": method, "stage": stage, "status": status["status"],
                "optimizer_status": status.get("optimizer_status"), "accepted_iterations": status.get("iterations"),
                "objective_evaluations": status.get("evaluations"), "seconds": status.get("seconds", status.get("optimizer_duration_seconds")),
                "message": status.get("message") or " ".join(status.get("warnings", []))})
    fields = list(rows[0])
    csv_file("comparative_results.csv", fields, rows)
    csv_file("ablation_results.csv", fields, [row for row in rows if row["method"] in ("P1", "A1", "A2")])
    csv_file("encoder_comparison.csv", fields, [row for row in rows if row["method"] in ("P1", "C1")])
    csv_file("optimizer_termination_summary.csv", list(termination_rows[0]), termination_rows)
    if all(row["result_status"] != "pending" for row in rows):
        frozen["status"] = "complete" if all(row["result_status"] == "completed" for row in rows) else "partial"
        frozen["protocol_sha256"] = checksum(OUT / "experimental_deviations.md")
        write_json(OUT / "comparative_freeze.json", frozen)


if __name__ == "__main__":
    write_tables()
