"""Generate the Phase 3.1 validation artifacts without importing the model."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import sklearn

from preprocessing import (
    CANONICAL_LABELS,
    DatasetValidationError,
    TEST_SEED,
    TEST_SIZE,
    VALIDATION_SEED,
    VALIDATION_SIZE,
    normalized_text,
    preprocess_records,
    split_utterances,
    walk_nodes,
)


PROJECT = Path(__file__).resolve().parent
SPEC_COUNTS = {
    "utterances": 1859, "single_clause": 765, "multi_clause": 1094,
    "leaf_nodes": 4029, "internal_nodes": 2170, "total_nodes": 6199,
    "non_null_internal_nodes": 969,
}
PHASE1_SPLITS = {
    "train": {"utterances": 1325, "groups": 1213, "single_clause": 566,
              "multi_clause": 759, "leaf_nodes": 2819, "internal_nodes": 1494, "total_nodes": 4313},
    "validation": {"utterances": 177, "groups": 174, "single_clause": 66,
                   "multi_clause": 111, "leaf_nodes": 398, "internal_nodes": 221, "total_nodes": 619},
    "test": {"utterances": 357, "groups": 347, "single_clause": 133,
             "multi_clause": 224, "leaf_nodes": 812, "internal_nodes": 455, "total_nodes": 1267},
}


def read_jsonl(content: bytes) -> list[dict]:
    try:
        source = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DatasetValidationError(f"Invalid UTF-8 in the dataset: {error}") from error
    records = []
    for line_number, line in enumerate(source.split("\n"), start=1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise DatasetValidationError(f"Invalid JSON at line {line_number}: {error.msg}") from error
    return records


def _summarize(utterances):
    leaf = dict.fromkeys(CANONICAL_LABELS, 0)
    internal = dict.fromkeys(CANONICAL_LABELS, 0)
    single = 0
    for utterance in utterances:
        single += len(utterance.clauses) == 1
        for node in walk_nodes(utterance.gold_tree):
            (internal if node.children else leaf)[node.label] += 1
    leaf_total, internal_total = sum(leaf.values()), sum(internal.values())
    counts = {
        "utterances": len(utterances), "single_clause": single, "multi_clause": len(utterances) - single,
        "leaf_nodes": leaf_total, "internal_nodes": internal_total, "total_nodes": leaf_total + internal_total,
        "non_null_internal_nodes": internal_total - internal["NULL"],
    }
    labels = {"leaf": leaf, "internal": internal,
              "all": {label: leaf[label] + internal[label] for label in CANONICAL_LABELS}}
    return counts, labels


def _reference_comparison(report):
    spec_actual = report["counts"]
    audit = report["annotations"]
    phase1_expected = {
        "partitions": PHASE1_SPLITS,
        "labels_before_d1": {
            "leaf": {"SE": 369, "TSS": 410, "TE": 313, "NM": 640, "NULL": 2296},
            "internal": {"SE": 277, "TSS": 359, "TE": 217, "NM": 116, "NULL": 1201},
        },
        "invalid_labels_before_d1": {"unknown": 0, "composite": 1},
        "normalized_text_overlap_counts": {"train_validation": 0, "train_test": 0, "validation_test": 0},
        "normalized_text_groups": 1734,
        "duplicate_normalized_text_groups": 36,
    }
    labels_before = {kind: report["labels_by_node_type"][kind].copy() for kind in ("leaf", "internal")}
    # D1 was outside the canonical vocabulary in Phase 1. Reverse its count, not the correction.
    for correction in audit["corrections"]:
        labels_before["leaf"][correction["corrected_label"]] -= 1
    phase1_actual = {
        "partitions": {name: {key: report["partitions"][name][key] for key in expected}
                       for name, expected in PHASE1_SPLITS.items()},
        "labels_before_d1": labels_before,
        "invalid_labels_before_d1": audit["before_correction"],
        "normalized_text_overlap_counts": report["split_checks"]["normalized_text_overlap_counts"],
        "normalized_text_groups": report["normalized_text_groups"],
        "duplicate_normalized_text_groups": report["duplicate_normalized_text_groups"],
    }
    comparisons = {}
    for name, expected, actual in (("specification_v1", SPEC_COUNTS, spec_actual),
                                   ("phase_1_audit", phase1_expected, phase1_actual)):
        comparisons[name] = {key: {"expected": value, "actual": actual[key],
                                    "matches": actual[key] == value}
                             for key, value in expected.items()}
    comparisons["prior_g1_check"] = {
        "violation_count": {"expected": 0, "actual": len(report["gold_g1_violations"]),
                            "matches": not report["gold_g1_violations"]},
    }
    return comparisons


def _validate_content(content, dataset_name):
    checksum = sha256(content).hexdigest()
    report = {"dataset": dataset_name, "dataset_sha256": checksum,
              "software_versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                                    "scikit_learn": sklearn.__version__}}
    try:
        utterances, annotations = preprocess_records(read_jsonl(content), require_d1=True)
        report["annotations"] = annotations
        partitions, checks = split_utterances(utterances)
    except DatasetValidationError as error:
        report.update(error.details)
        report.update(status="blocked", error=str(error))
        return report, None

    counts, labels = _summarize(utterances)
    groups = Counter(normalized_text(item.gold_tree.text) for item in utterances)
    report.update(status="passed", counts=counts, labels_by_node_type=labels,
                  sentence_block_distribution=dict(sorted(Counter(len(row.sentence_blocks) for row in utterances).items())),
                  gold_g1_violations=[], split_checks=checks, normalized_text_groups=len(groups),
                  duplicate_normalized_text_groups=sum(count > 1 for count in groups.values()))
    report["partitions"] = {}
    for name, rows in partitions.items():
        partition_counts, partition_labels = _summarize(rows)
        report["partitions"][name] = {**partition_counts,
                                      "groups": checks["normalized_text_group_counts"][name],
                                      "labels_by_node_type": partition_labels}
    report["reference_comparison"] = _reference_comparison(report)
    report["discrepancies"] = [f"{source}.{metric}" for source, results in report["reference_comparison"].items()
                               for metric, comparison in results.items() if not comparison["matches"]]

    manifest = {
        "dataset": dataset_name, "dataset_sha256": checksum, "input_order": "original JSONL order",
        "split_configuration": {
            "algorithm": "two-stage GroupShuffleSplit", "group_key": "lowercase stripped whitespace-normalized text",
            "test": {"test_size": TEST_SIZE, "random_state": TEST_SEED},
            "validation_from_remainder": {"test_size": VALIDATION_SIZE, "random_state": VALIDATION_SEED},
        },
        "historical_test_results_previously_inspected": True,
        "partitions": {name: [row.utterance_id for row in rows] for name, rows in partitions.items()},
    }
    return report, manifest


def run_preprocessing(dataset_path: Path, output_dir: Path) -> dict:
    """Publish one report directory, retaining all prior report directories."""
    if output_dir.exists():
        raise FileExistsError(f"Preprocessing output already exists: {output_dir}")
    report, manifest = _validate_content(dataset_path.read_bytes(), dataset_path.name)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {"validation_report.json": report,
                 "annotation_corrections.json": report.get("annotations", {}).get("corrections", [])}
    if manifest is not None:
        artifacts["split_manifest.json"] = manifest
    # Use a sibling staging directory so the published files inherit workspace access.
    staging = output_dir.parent / f".preprocessing-{uuid4().hex}"
    staging.mkdir()
    try:
        for name, result in artifacts.items():
            (staging / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
        (staging / "dataset.sha256").write_text(
            f"{report['dataset_sha256']}  {dataset_path.name}\n", encoding="utf-8",
        )
        staging.rename(output_dir)
    finally:
        if staging.exists():
            for name in (*artifacts, "dataset.sha256"):
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT / "dataset_with_tree.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs" / "preprocessing")
    args = parser.parse_args()
    try:
        report = run_preprocessing(args.dataset, args.output_dir)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    if report["status"] == "blocked":
        print(f"{report['error']}. See {args.output_dir / 'validation_report.json'}", file=sys.stderr)
        return 1
    print(f"Validated {report['counts']['utterances']} utterances. Reports: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
