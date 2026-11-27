from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from preprocessing import (
    CANONICAL_LABELS,
    D1_CLAUSE_TEXT,
    D1_NODE_ID,
    D1_ORIGINAL_LABEL,
    D1_UTTERANCE_ID,
    LEGACY_LABEL_MAP,
    DatasetValidationError,
    canonical_label,
    is_merge_admissible,
    normalized_text,
    preprocess_records,
    sentence_blocks,
    split_utterances,
    validate_tree,
    walk_nodes,
)
from validate_dataset import run_preprocessing


def leaf(node_id, text, label="unlabeled", **metadata):
    return {"id": node_id, "text": text, "label": label, "children": [], **metadata}


def parent(node_id, left, right, label="unlabeled"):
    return {"id": node_id, "text": left["text"] + right["text"], "label": label,
            "children": [left, right]}


def d1_utterance():
    return parent(D1_UTTERANCE_ID, leaf(1967, "Consider Sandy."),
                  leaf(D1_NODE_ID, " " + D1_CLAUSE_TEXT, D1_ORIGINAL_LABEL))


def incompatible_utterance(root_id):
    left = leaf(root_id + 1, "And")
    right = parent(root_id + 2, leaf(root_id + 3, " then."), leaf(root_id + 4, " What next?"))
    return parent(root_id, left, right)


class AnnotationTests(unittest.TestCase):
    def test_legacy_mapping_is_bijective_in_canonical_order(self):
        self.assertEqual(tuple(LEGACY_LABEL_MAP.values()), CANONICAL_LABELS)
        self.assertEqual(tuple(canonical_label(label) for label in LEGACY_LABEL_MAP), CANONICAL_LABELS)
        self.assertEqual(tuple(canonical_label(label) for label in CANONICAL_LABELS), CANONICAL_LABELS)

    def test_unknown_and_unauthorized_composite_labels_are_reported(self):
        records = [leaf(1, "Unknown.", "invented label"), leaf(2, "Composite.", D1_ORIGINAL_LABEL)]
        with self.assertRaisesRegex(DatasetValidationError, "unknown annotation label") as invalid:
            preprocess_records(records)
        audit = invalid.exception.details["annotations"]
        self.assertEqual(audit["before_correction"], {"unknown": 1, "composite": 1})
        self.assertEqual(audit["after_correction"], audit["before_correction"])
        self.assertEqual([row["node_id"] for row in audit["errors"]], [1, 2])
        self.assertIn("composite annotation label", audit["errors"][1]["reason"])

    def test_d1_changes_only_prepared_label_and_records_original_text(self):
        records = [d1_utterance()]
        before = deepcopy(records)
        (utterance,), audit = preprocess_records(records, require_d1=True)
        self.assertEqual(records, before)
        self.assertEqual(utterance.gold_tree.children[1].label, "NULL")
        self.assertEqual(utterance.clauses[1].text, " " + D1_CLAUSE_TEXT)
        self.assertEqual(audit["before_correction"], {"unknown": 0, "composite": 1})
        self.assertEqual(audit["after_correction"], {"unknown": 0, "composite": 0})
        self.assertEqual(audit["corrections"], [{
            "decision": "D1", "utterance_id": D1_UTTERANCE_ID, "node_id": D1_NODE_ID,
            "text": " " + D1_CLAUSE_TEXT, "original_label": D1_ORIGINAL_LABEL,
            "corrected_label": "NULL",
        }])

    def test_d1_requires_exact_original_label_leaf_text_and_ids(self):
        for field, value in (("text", "Different clause."), ("label", "Teacher-Exclusive"), ("id", 999),
                             ("children", [leaf(1980, "Half"), leaf(1981, " second half.")])):
            with self.subTest(field=field):
                record = d1_utterance()
                record["children"][1][field] = value
                with self.assertRaises(DatasetValidationError) as invalid:
                    preprocess_records([record], require_d1=True)
                errors = invalid.exception.details["annotations"]["errors"]
                self.assertTrue(any(issue["node_id"] == D1_NODE_ID and "D1" in issue["reason"]
                                    for issue in errors))
        record = d1_utterance()
        record["id"] = 1000
        with self.assertRaisesRegex(DatasetValidationError, "composite annotation label"):
            preprocess_records([record], require_d1=True)
        with self.assertRaisesRegex(DatasetValidationError, "D1 utterance missing"):
            preprocess_records([leaf(1, "Different utterance.")], require_d1=True)


class TreeTests(unittest.TestCase):
    def test_single_clause_is_leaf_and_root_and_retains_text(self):
        text = "MiXeD capitalization?!  "
        (item,), _ = preprocess_records([leaf(1, text, "Student-Exclusive")])
        self.assertEqual(item.gold_tree.span, (0, 1))
        self.assertEqual(item.gold_tree.children, ())
        self.assertEqual(item.gold_tree.label, "SE")
        self.assertEqual((item.clauses[0].position, item.clauses[0].text), (0, text))
        self.assertFalse(hasattr(item.clauses[0], "label"))
        self.assertFalse(hasattr(item.clauses[0], "children"))
        self.assertEqual(item.sentence_blocks, ((0, 1),))

    def test_order_spans_and_counts_with_repeated_clause_text(self):
        raw = parent(1, parent(2, leaf(3, "Echo"), leaf(4, "Echo")), leaf(5, " OK!"))
        (item,), _ = preprocess_records([raw])
        self.assertEqual([(c.position, c.text) for c in item.clauses], [(0, "Echo"), (1, "Echo"), (2, " OK!")])
        self.assertEqual(item.gold_tree.span, (0, 3))
        nodes = list(walk_nodes(item.gold_tree))
        self.assertEqual([node.span for node in nodes], [(0, 3), (0, 2), (0, 1), (1, 2), (2, 3)])
        self.assertEqual(sum(not node.children for node in nodes), 3)
        self.assertEqual(sum(bool(node.children) for node in nodes), 2)
        self.assertEqual(len(nodes), 5)

    def test_invalid_tree_shape_and_text_fail_validation(self):
        raw = parent(1, leaf(2, "The first"), leaf(3, " and second."))
        for children in ([raw["children"][0]], raw["children"] * 2, None):
            with self.subTest(children=children), self.assertRaisesRegex(DatasetValidationError, "zero or two children"):
                preprocess_records([{**raw, "children": children}])
        with self.assertRaisesRegex(DatasetValidationError, "does not reconstruct"):
            preprocess_records([{**raw, "text": "Another utterance."}])

    def test_invalid_spans_and_clause_order_fail_validation(self):
        raw = parent(1, leaf(2, "One"), parent(3, leaf(4, " two"), leaf(5, " three.")))
        (item,), _ = preprocess_records([raw])
        root = item.gold_tree
        left, right = root.children
        invalid = (replace(root, end=2), replace(root, children=(right, left)),
                   replace(root, children=(replace(left, end=2), right)),
                   replace(root, children=(left, replace(right, start=2))),
                   replace(root, label="SE | TSS"))
        for tree in invalid:
            with self.subTest(tree=tree), self.assertRaises(DatasetValidationError):
                validate_tree(tree, item.clauses)
        clauses = (item.clauses[1], item.clauses[0], item.clauses[2])
        with self.assertRaisesRegex(DatasetValidationError, "original clause"):
            validate_tree(root, clauses)


class G1Tests(unittest.TestCase):
    def test_sentence_blocks_use_terminal_punctuation_and_final_input(self):
        texts = ["First", " sentence. \t", "Second?", "Third!", "Last unpunctuated"]
        self.assertEqual(sentence_blocks(texts), ((0, 2), (2, 3), (3, 4), (4, 5)))
        self.assertEqual(sentence_blocks(["one", " sentence."]), ((0, 2),))
        self.assertEqual(sentence_blocks(["one"]), ((0, 1),))
        with self.assertRaises(DatasetValidationError):
            sentence_blocks([])

    def test_admissibility_within_and_across_complete_blocks(self):
        blocks = sentence_blocks(["A", " B.", " C", " D?", " E!"])
        for left, right in (((0, 1), (1, 2)), ((0, 2), (2, 4)), ((0, 4), (4, 5)),
                            ((0, 2), (2, 5))):
            with self.subTest(left=left, right=right):
                self.assertTrue(is_merge_admissible(left, right, blocks))
        for left, right in (((1, 2), (2, 4)), ((0, 2), (2, 3)), ((0, 1), (2, 4)),
                            ((2, 4), (0, 2)), ((-1, 2), (2, 4)), ((0, 2), (2, 6))):
            with self.subTest(left=left, right=right):
                self.assertFalse(is_merge_admissible(left, right, blocks))

    def test_gold_violations_are_all_reported_and_block_the_batch(self):
        records = [incompatible_utterance(10), d1_utterance(), incompatible_utterance(20)]
        before = deepcopy(records)
        with self.assertRaisesRegex(DatasetValidationError, "4 gold merges") as invalid:
            preprocess_records(records)
        self.assertEqual(records, before)
        violations = invalid.exception.details["gold_g1_violations"]
        self.assertEqual([(entry["utterance_id"], entry["node_id"]) for entry in violations],
                         [(10, 10), (10, 12), (20, 20), (20, 22)])
        self.assertEqual(violations[1], {"utterance_id": 10, "node_id": 12,
                                         "left_span": (1, 2), "right_span": (2, 3)})


class SplitTests(unittest.TestCase):
    def test_repeatable_original_order_and_no_normalized_text_leakage(self):
        records = [leaf(i, f"Question {i}?", dialogue_id="shared-dialogue") for i in range(30)]
        records.extend([leaf(40, "  QuESTION\t 1? ", metadata={"problem_id": "p1"}),
                        leaf(41, "question 1?")])
        utterances, _ = preprocess_records(records)
        first, checks = split_utterances(utterances)
        second, _ = split_utterances(utterances)
        self.assertEqual(first, second)
        by_id = {item.utterance_id: name for name, items in first.items() for item in items}
        self.assertEqual(set(by_id), {row["id"] for row in records})
        self.assertEqual(len(by_id), sum(map(len, first.values())))
        self.assertEqual(by_id[1], by_id[40])
        self.assertEqual(by_id[1], by_id[41])
        for items in first.values():
            ids = [item.utterance_id for item in items]
            self.assertEqual(ids, [row["id"] for row in records if row["id"] in ids])
        self.assertEqual(set(checks["normalized_text_overlap_counts"].values()), {0})
        self.assertTrue(checks["identical_membership_on_repeat"])
        self.assertTrue(checks["every_utterance_in_exactly_one_partition"])
        self.assertEqual(normalized_text(records[-2]["text"]), normalized_text(records[1]["text"]))
        self.assertIn("shared-dialogue", checks["dialogue_overlap"]["overlap"]["train_test"])
        self.assertEqual(checks["problem_overlap"]["status"], "partial")

    def test_insufficient_distinct_groups_are_rejected(self):
        utterances, _ = preprocess_records([leaf(1, "Same."), leaf(2, " SAME. ")])
        with self.assertRaisesRegex(DatasetValidationError, "Cannot produce the approved group split"):
            split_utterances(utterances)


class ArtifactTests(unittest.TestCase):
    def test_successful_artifacts_preserve_source_and_prevent_overwrite(self):
        records = [d1_utterance()] + [leaf(i, f"Item {i}.") for i in range(30)]
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            dataset, output = Path(folder) / "source.jsonl", Path(folder) / "preprocessing"
            source = ("\n".join(map(json.dumps, records)) + "\n").encode("utf-8")
            dataset.write_bytes(source)
            report = run_preprocessing(dataset, output)
            self.assertEqual(dataset.read_bytes(), source)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["discrepancies"])  # The synthetic corpus is not the reference corpus.
            self.assertEqual(report["split_checks"]["dialogue_overlap"]["status"], "unavailable")
            manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
            corrections = json.loads((output / "annotation_corrections.json").read_text(encoding="utf-8"))
            digest = sha256(source).hexdigest()
            self.assertEqual(manifest["dataset_sha256"], digest)
            self.assertEqual((output / "dataset.sha256").read_text().split()[0], digest)
            self.assertEqual(corrections[0]["decision"], "D1")
            self.assertEqual({i for values in manifest["partitions"].values() for i in values},
                             {row["id"] for row in records})
            with self.assertRaises(FileExistsError):
                run_preprocessing(dataset, output)

    def test_blocked_run_writes_violations_without_a_split_manifest(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            dataset, output = Path(folder) / "source.jsonl", Path(folder) / "preprocessing"
            records = [d1_utterance(), incompatible_utterance(10)]
            dataset.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            report = run_preprocessing(dataset, output)
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(len(report["gold_g1_violations"]), 2)
            self.assertTrue((output / "validation_report.json").is_file())
            self.assertFalse((output / "split_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
