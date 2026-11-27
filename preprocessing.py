"""Canonical annotations, ordered clause trees, and the historical group split."""

from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


CANONICAL_LABELS = ("SE", "TSS", "TE", "NM", "NULL")
LEGACY_LABEL_MAP = {
    "Student-Exclusive": "SE",
    "Student-Led with Teacher Support": "TSS",
    "Teacher-Exclusive": "TE",
    "Non-Mathematical-Thinking-Related": "NM",
    "unlabeled": "NULL",
}
D1_UTTERANCE_ID = 1966
D1_NODE_ID = 1969
D1_CLAUSE_TEXT = "Sandy will be 36 in two years time."
D1_ORIGINAL_LABEL = "Teacher-Exclusive | Non-Mathematical-Thinking-Related"
PARTITIONS = ("train", "validation", "test")
TEST_SIZE, TEST_SEED = 0.20, 42
VALIDATION_SIZE, VALIDATION_SEED = 0.125, 43
Span = tuple[int, int]


class DatasetValidationError(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details if details is not None else {}


@dataclass(frozen=True, slots=True)
class Clause:
    position: int
    text: str


@dataclass(frozen=True, slots=True)
class GoldNode:
    node_id: int
    text: str
    label: str
    start: int
    end: int
    children: tuple["GoldNode", ...] = ()

    @property
    def span(self) -> Span:
        return self.start, self.end


@dataclass(frozen=True, slots=True)
class PreparedUtterance:
    utterance_id: int
    clauses: tuple[Clause, ...]
    gold_tree: GoldNode
    sentence_blocks: tuple[Span, ...]
    dialogue_id: str | None = None
    problem_id: str | None = None


def canonical_label(label: str) -> str:
    if isinstance(label, str):
        if label in LEGACY_LABEL_MAP:
            return LEGACY_LABEL_MAP[label]
        if label in CANONICAL_LABELS:
            return label
    kind = "composite" if isinstance(label, str) and "|" in label else "unknown"
    raise DatasetValidationError(f"{kind} annotation label: {label!r}", {"kind": kind})


def _source_nodes(node, utterance_id):
    if not isinstance(node, dict) or type(node.get("id")) is not int:
        raise DatasetValidationError(f"Expected a node with an integer ID in utterance {utterance_id}")
    node_id = node["id"]
    if not isinstance(node.get("text"), str):
        raise DatasetValidationError(f"Expected text for utterance {utterance_id}, node {node_id}")
    children = node.get("children", [])
    if not isinstance(children, list) or len(children) not in (0, 2):
        raise DatasetValidationError(
            f"Expected zero or two children for utterance {utterance_id}, node {node_id}"
        )
    yield node
    for child in children:
        yield from _source_nodes(child, utterance_id)


def audit_annotations(records, *, require_d1: bool = False):
    """Resolve approved annotations without mutating the source records."""
    before = {"unknown": 0, "composite": 0}
    after = before.copy()
    corrections, errors = [], []
    labels_by_utterance = {}
    for record in records:
        utterance_id = record.get("id") if isinstance(record, dict) else None
        if type(utterance_id) is not int or utterance_id in labels_by_utterance:
            raise DatasetValidationError(f"Invalid or duplicate utterance ID: {utterance_id!r}")
        labels = {}
        labels_by_utterance[utterance_id] = labels
        saw_d1 = False
        for node in _source_nodes(record, utterance_id):
            node_id = node["id"]
            if node_id in labels:
                raise DatasetValidationError(f"Duplicate node {node_id} in utterance {utterance_id}")
            source_label = node.get("label")
            try:
                label = canonical_label(source_label)
            except DatasetValidationError as error:
                label = None
                issue = str(error)
                kind = error.details["kind"]
                before[kind] += 1
            if utterance_id == D1_UTTERANCE_ID and node_id == D1_NODE_ID:
                saw_d1 = True
                # The source includes a leading separator space. Retain it in the tree.
                if (node.get("children") or node["text"].strip() != D1_CLAUSE_TEXT
                        or source_label != D1_ORIGINAL_LABEL):
                    errors.append({
                        "utterance_id": utterance_id, "node_id": node_id,
                        "reason": "D1 requires the approved leaf text and exact original label",
                        "text": node["text"], "source_label": source_label,
                    })
                else:
                    label = "NULL"
                    corrections.append({
                        "decision": "D1", "utterance_id": utterance_id, "node_id": node_id,
                        "text": node["text"], "original_label": source_label,
                        "corrected_label": label,
                    })
            if label is None:
                after[kind] += 1
                errors.append({
                    "utterance_id": utterance_id, "node_id": node_id,
                    "source_label": source_label, "reason": issue,
                })
            labels[node_id] = label
        if utterance_id == D1_UTTERANCE_ID and not saw_d1:
            errors.append({"utterance_id": utterance_id, "node_id": D1_NODE_ID,
                           "reason": "D1 leaf missing from the approved utterance"})

    if require_d1 and D1_UTTERANCE_ID not in labels_by_utterance:
        errors.append({"utterance_id": D1_UTTERANCE_ID, "node_id": D1_NODE_ID,
                       "reason": "D1 utterance missing from the source dataset"})
    audit = {"before_correction": before, "after_correction": after,
             "corrections": corrections, "errors": errors}
    if errors:
        first = errors[0]
        raise DatasetValidationError(
            f"Annotation validation failed for utterance {first['utterance_id']}, "
            f"node {first['node_id']}: {first['reason']}", {"annotations": audit},
        )
    return labels_by_utterance, audit


def _build_tree(source, labels, clauses):
    node_id, text = source["id"], source["text"]
    children = tuple(_build_tree(child, labels, clauses) for child in source.get("children", []))
    if children:
        return GoldNode(node_id, text, labels[node_id], children[0].start, children[1].end, children)
    position = len(clauses)
    clauses.append(Clause(position, text))
    return GoldNode(node_id, text, labels[node_id], position, position + 1)


def validate_tree(root: GoldNode, clauses: Sequence[Clause]) -> None:
    """Validate an ordered full binary tree against an independent clause sequence."""
    size = len(clauses)
    if not size or root.span != (0, size):
        raise DatasetValidationError(f"Root {root.node_id} must cover [0, {size}) for a nonempty input")

    def check(node):
        if not (type(node.start) is int and type(node.end) is int
                and 0 <= node.start < node.end <= size):
            raise DatasetValidationError(f"Invalid clause span {node.span} at node {node.node_id}")
        if node.label not in CANONICAL_LABELS:
            raise DatasetValidationError(f"Expected one canonical label at node {node.node_id}")
        if not node.children:
            clause = clauses[node.start]
            if node.end != node.start + 1 or clause.position != node.start or clause.text != node.text:
                raise DatasetValidationError(f"Leaf {node.node_id} does not match its original clause")
            return node.text, 1, 0
        if len(node.children) != 2:
            raise DatasetValidationError(f"Expected two children at internal node {node.node_id}")
        left, right = node.children
        if (left.start != node.start or left.end != right.start or right.end != node.end
                or not node.start < left.end < node.end):
            raise DatasetValidationError(f"Child spans are not ordered, adjacent and covering node {node.node_id}")
        left_text, left_leaves, left_internal = check(left)
        right_text, right_leaves, right_internal = check(right)
        text = left_text + right_text
        if text != node.text:
            raise DatasetValidationError(f"Leaf text does not reconstruct node {node.node_id}")
        return text, left_leaves + right_leaves, left_internal + right_internal + 1

    _, leaves, internal = check(root)
    if (leaves, internal, leaves + internal) != (size, size - 1, 2 * size - 1):
        raise DatasetValidationError(f"Invalid full binary tree counts for root {root.node_id}")


def walk_nodes(root: GoldNode):
    yield root
    for child in root.children:
        yield from walk_nodes(child)


def sentence_blocks(clause_texts: Sequence[str]) -> tuple[Span, ...]:
    if not clause_texts:
        raise DatasetValidationError("G1 requires at least one clause")
    blocks = []
    start = 0
    for end, text in enumerate(clause_texts, start=1):
        if text.rstrip().endswith((".", "?", "!")):
            blocks.append((start, end))
            start = end
    if start < len(clause_texts):
        blocks.append((start, len(clause_texts)))
    return tuple(blocks)


def is_merge_admissible(left: Span, right: Span, blocks: Sequence[Span]) -> bool:
    """Use G1 blocks derived from the original clauses, in either decoding mode."""
    start, middle = left
    right_start, end = right
    if not blocks or not 0 <= start < middle == right_start < end <= blocks[-1][1]:
        return False
    if any(block_start <= start and end <= block_end for block_start, block_end in blocks):
        return True
    boundaries = {block_start for block_start, _ in blocks} | {blocks[-1][1]}
    return {start, middle, end} <= boundaries


def gold_g1_violations(utterance: PreparedUtterance) -> list[dict]:
    violations = []
    for node in walk_nodes(utterance.gold_tree):
        if node.children:
            left, right = node.children
            if not is_merge_admissible(left.span, right.span, utterance.sentence_blocks):
                violations.append({"utterance_id": utterance.utterance_id, "node_id": node.node_id,
                                   "left_span": left.span, "right_span": right.span})
    return violations


def _metadata_id(record, field):
    value = record.get(field)
    nested = record.get("metadata")
    if value is None and isinstance(nested, dict):
        value = nested.get(field)
    return str(value) if type(value) in (str, int) and str(value).strip() else None


def preprocess_records(records: Sequence[dict], *, require_d1: bool = False):
    """Return validated records and their annotation audit, or reject the whole batch."""
    if not records:
        raise DatasetValidationError("The dataset has no utterances")
    labels, audit = audit_annotations(records, require_d1=require_d1)
    utterances, violations = [], []
    for record in records:
        utterance_id = record["id"]
        clauses = []
        root = _build_tree(record, labels[utterance_id], clauses)
        validate_tree(root, clauses)
        blocks = sentence_blocks([clause.text for clause in clauses])
        utterance = PreparedUtterance(utterance_id, tuple(clauses), root, blocks,
                                      _metadata_id(record, "dialogue_id"),
                                      _metadata_id(record, "problem_id"))
        utterances.append(utterance)
        violations.extend(gold_g1_violations(utterance))
    if violations:
        raise DatasetValidationError(
            f"G1 compatibility failed for {len(violations)} gold merges",
            {"annotations": audit, "gold_g1_violations": violations},
        )
    return tuple(utterances), audit


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _split_indices(groups):
    # Preserve the legacy input order and two GroupShuffleSplit calls.
    indices = np.arange(len(groups))
    test_splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=TEST_SEED)
    remaining, test = next(test_splitter.split(indices, groups=groups))
    val_splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SIZE, random_state=VALIDATION_SEED)
    train_rel, val_rel = next(val_splitter.split(remaining, groups=np.asarray(groups)[remaining]))
    return tuple(tuple(indices) for indices in (remaining[train_rel], remaining[val_rel], test))


def _pairwise_overlap(values):
    train, validation, test = (set(values[name]) for name in PARTITIONS)
    return {"train_validation": sorted(train & validation), "train_test": sorted(train & test),
            "validation_test": sorted(validation & test)}


def _metadata_overlap(partitions, field):
    groups = {name: [getattr(row, field) for row in rows if getattr(row, field) is not None]
              for name, rows in partitions.items()}
    coverage = {name: len(values) for name, values in groups.items()}
    if not any(coverage.values()):
        return {"status": "unavailable", "utterances_with_metadata": coverage, "overlap": None}
    complete = all(coverage[name] == len(partitions[name]) for name in PARTITIONS)
    return {"status": "complete" if complete else "partial", "utterances_with_metadata": coverage,
            "overlap": _pairwise_overlap(groups)}


def split_utterances(utterances: Sequence[PreparedUtterance]):
    groups = [normalized_text(row.gold_tree.text) for row in utterances]
    try:
        indices = _split_indices(groups)
        repeated = _split_indices(groups)
    except ValueError as error:
        raise DatasetValidationError(f"Cannot produce the approved group split: {error}") from error
    if repeated != indices:
        raise DatasetValidationError("Group split did not reproduce identical membership")

    partitions = {name: tuple(utterances[i] for i in subset) for name, subset in zip(PARTITIONS, indices)}
    ids = [row.utterance_id for rows in partitions.values() for row in rows]
    if len(ids) != len(utterances) or set(ids) != {row.utterance_id for row in utterances} or len(set(ids)) != len(ids):
        raise DatasetValidationError("Every utterance must occur in exactly one partition")
    split_groups = {name: [groups[i] for i in subset] for name, subset in zip(PARTITIONS, indices)}
    overlap = _pairwise_overlap(split_groups)
    if any(overlap.values()):
        raise DatasetValidationError("Normalized text groups cross partitions", {"normalized_text_overlap": overlap})
    return partitions, {
        "normalized_text_overlap_counts": {pair: len(shared) for pair, shared in overlap.items()},
        "normalized_text_group_counts": {name: len(set(values)) for name, values in split_groups.items()},
        "identical_membership_on_repeat": True,
        "every_utterance_in_exactly_one_partition": True,
        "dialogue_overlap": _metadata_overlap(partitions, "dialogue_id"),
        "problem_overlap": _metadata_overlap(partitions, "problem_id"),
    }
