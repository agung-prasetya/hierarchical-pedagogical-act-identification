"""Section 6 metrics, streaming per utterance, and validation-only ranking."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from decoding import decode_standard, subtree_signatures
from preprocessing import CANONICAL_LABELS


NA = "N/A"


def _ratio(numerator, denominator, utterances):
    return {"value": numerator / denominator if denominator else NA, "numerator": numerator,
            "denominator": denominator, "eligible_utterances": utterances}


def _prf(tp, fp, fn, utterances):
    return {"tp": tp, "fp": fp, "fn": fn, "predicted": tp + fp, "gold": tp + fn,
            "precision": _ratio(tp, tp + fp, utterances), "recall": _ratio(tp, tp + fn, utterances),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn, utterances)}


@dataclass(slots=True)
class _Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    eligible: int = 0

    def add(self, predicted, gold):
        self.tp += len(predicted & gold)
        self.fp += len(predicted - gold)
        self.fn += len(gold - predicted)
        self.eligible += 1

    def metrics(self):
        return _prf(self.tp, self.fp, self.fn, self.eligible)


def _class_metrics(matrix, utterances):
    metrics = {}
    for i, label in enumerate(CANONICAL_LABELS):
        tp = int(matrix[i, i])
        support = int(matrix[i, :].sum())
        counts = _prf(tp, int(matrix[:, i].sum()) - tp, support - tp, utterances)
        metrics[label] = {**counts, "support": support}
    return metrics


def _macro(classes, count, utterances):
    scores = [classes[label]["f1"]["value"] for label in CANONICAL_LABELS[:count]]
    defined = [value for value in scores if value != NA]
    return {"value": sum(defined) / count if len(defined) == count else NA,
            "denominator": count, "defined_class_scores": len(defined), "eligible_utterances": utterances}


def _macro_pair(matrix, utterances):
    classes = _class_metrics(matrix, utterances)
    return {"five_labels": _macro(classes, 5, utterances), "four_acts": _macro(classes, 4, utterances),
            "eligible_nodes": int(matrix.sum())}


class Evaluation:
    """Accumulate oracle, structure and joint metrics from fixed predictions."""

    def __init__(self):
        self.internal_spans, self.non_root_spans = _Counts(), _Counts()
        self.exact = {key: [0, 0] for key in ("structure_n_ge_2", "structure_n_ge_3", "labeled_all", "labeled_multi")}
        self.joint = {key: _Counts() for key in ("all_nodes", "non_null", "leaf_non_null", "internal_non_null")}
        self.per_class = {label: _Counts() for label in CANONICAL_LABELS}
        self.leaf_confusion = np.zeros((5, 5), dtype=np.int64)
        self.internal_confusion = np.zeros((5, 5), dtype=np.int64)

    def _match(self, name, matches):
        self.exact[name][0] += int(matches)
        self.exact[name][1] += 1

    def add(self, gold, prediction, oracle_labels):
        if gold.start != 0 or gold.span != prediction.span:
            raise ValueError("Predicted and gold trees must cover the same utterance")
        pred_signatures, gold_signatures = subtree_signatures(prediction), subtree_signatures(gold)
        if oracle_labels.keys() != gold_signatures.keys() or any(label not in CANONICAL_LABELS for label in oracle_labels.values()):
            raise ValueError("Oracle predictions must give one canonical label for every gold node")
        n = gold.end
        predicted = {signature[:3] for signature in pred_signatures.values()}
        reference = {signature[:3] for signature in gold_signatures.values()}
        p_internal = {(start, end) for start, end, _ in predicted if end - start > 1}
        g_internal = {(start, end) for start, end, _ in reference if end - start > 1}
        if n >= 2:
            self.internal_spans.add(p_internal, g_internal)
            self._match("structure_n_ge_2", p_internal == g_internal)
        if n >= 3:
            self.non_root_spans.add(p_internal - {gold.span}, g_internal - {gold.span})
            self._match("structure_n_ge_3", p_internal == g_internal)

        for (start, end), label in oracle_labels.items():
            matrix = self.leaf_confusion if end - start == 1 else self.internal_confusion
            matrix[CANONICAL_LABELS.index(gold_signatures[start, end][2]), CANONICAL_LABELS.index(label)] += 1

        self.joint["all_nodes"].add(predicted, reference)
        p_acts = {item for item in predicted if item[2] != "NULL"}
        g_acts = {item for item in reference if item[2] != "NULL"}
        self.joint["non_null"].add(p_acts, g_acts)
        p_leaves = {item for item in p_acts if item[1] - item[0] == 1}
        g_leaves = {item for item in g_acts if item[1] - item[0] == 1}
        self.joint["leaf_non_null"].add(p_leaves, g_leaves)
        if n >= 2:
            self.joint["internal_non_null"].add(p_acts - p_leaves, g_acts - g_leaves)
        for label, counts in self.per_class.items():
            counts.add({item for item in predicted if item[2] == label}, {item for item in reference if item[2] == label})
        strict = pred_signatures[prediction.span] == gold_signatures[gold.span]
        self._match("labeled_all", strict)
        if n >= 2:
            self._match("labeled_multi", strict)

    def report(self):
        exact = {name: _ratio(count, total, total) for name, (count, total) in self.exact.items()}
        utterances = self.exact["labeled_all"][1]
        multi = self.exact["labeled_multi"][1]
        confusion = self.leaf_confusion + self.internal_confusion
        classes = _class_metrics(confusion, utterances)
        return {
            "structure": {"including_root": self.internal_spans.metrics(), "excluding_root": self.non_root_spans.metrics(),
                          "exact_n_ge_2": exact["structure_n_ge_2"], "exact_n_ge_3": exact["structure_n_ge_3"]},
            "oracle": {"accuracy": _ratio(int(confusion.trace()), int(confusion.sum()), utterances),
                       "per_class": classes, "macro_f1": _macro_pair(confusion, utterances),
                       "leaf_macro_f1": _macro_pair(self.leaf_confusion, utterances),
                       "internal_macro_f1": _macro_pair(self.internal_confusion, multi),
                       "confusion_matrix": {"labels": list(CANONICAL_LABELS), "counts": confusion.tolist(),
                                            "eligible_nodes": int(confusion.sum()), "eligible_utterances": utterances}},
            "joint": {**{name: counts.metrics() for name, counts in self.joint.items()},
                      "per_class": {name: counts.metrics() for name, counts in self.per_class.items()},
                      "strict_all": exact["labeled_all"], "strict_multi_clause": exact["labeled_multi"]},
        }


def evaluate(model, examples):
    evaluation = Evaluation()
    for example in examples:
        predicted = decode_standard(model, example.clauses, example.embeddings).tree
        oracle = {node.span: model.predict_label(h)
                  for node, h in model.iter_node_representations(example.gold, example.embeddings)}
        evaluation.add(example.gold, predicted, oracle)
    return evaluation.report()


def select_validation_configuration(records):
    """Select by Section 6 priorities, ignoring test results even if supplied."""
    def rank(value):
        if value == NA:
            return -1.0
        if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Validation metrics must be scores in [0, 1] or N/A")
        return value

    def key(record):
        validation = record["validation"]
        return (rank(validation["joint"]["non_null"]["f1"]["value"]),
                rank(validation["joint"]["internal_non_null"]["f1"]["value"]),
                rank(validation["structure"]["excluding_root"]["f1"]["value"]), -record["order"])

    items = tuple(records)
    orders = [item["order"] for item in items]
    if not items or any(type(order) is not int or order < 0 for order in orders) or len(set(orders)) != len(orders):
        raise ValueError("Expected a distinct predetermined order for each validation configuration")
    return max(items, key=key)
