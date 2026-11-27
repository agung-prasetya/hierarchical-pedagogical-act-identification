from copy import deepcopy
from dataclasses import replace
import unittest

from evaluation import Evaluation, NA, select_validation_configuration
from preprocessing import CANONICAL_LABELS, walk_nodes
from test_decoding import clauses_for, labeled_tree


def oracle_labels(tree):
    return {node.span: node.label for node in walk_nodes(tree)}


class EvaluationTests(unittest.TestCase):
    def test_perfect_all_metrics_where_defined(self):
        evaluation = Evaluation()
        clauses = clauses_for("One", " two", " three.")
        for label in CANONICAL_LABELS:
            gold = labeled_tree(clauses, ((0, 1), 2), label)
            evaluation.add(gold, gold, oracle_labels(gold))
        report = evaluation.report()
        for scope, spans in (("including_root", 10), ("excluding_root", 5)):
            metrics = report["structure"][scope]
            self.assertEqual(metrics["gold"], spans)
            for name in ("precision", "recall", "f1"):
                self.assertEqual(metrics[name]["value"], 1)
        for key in ("exact_n_ge_2", "exact_n_ge_3"):
            self.assertEqual(report["structure"][key]["denominator"], 5)
            self.assertEqual(report["structure"][key]["value"], 1)
        for scope, spans in (("all_nodes", 25), ("non_null", 20), ("leaf_non_null", 12), ("internal_non_null", 8)):
            metrics = report["joint"][scope]
            self.assertEqual(metrics["tp"], spans)
            self.assertEqual([metrics[key]["value"] for key in ("precision", "recall", "f1")], [1, 1, 1])
        for label in CANONICAL_LABELS:
            self.assertEqual(report["joint"]["per_class"][label]["f1"]["value"], 1)
            per_class = report["oracle"]["per_class"][label]
            self.assertEqual(per_class["support"], 5)
            self.assertEqual([per_class[key]["value"] for key in ("precision", "recall", "f1")], [1, 1, 1])
        oracle = report["oracle"]
        self.assertEqual(oracle["accuracy"]["value"], 1)
        for scope, nodes in (("macro_f1", 25), ("leaf_macro_f1", 15), ("internal_macro_f1", 10)):
            self.assertEqual(oracle[scope]["eligible_nodes"], nodes)
            self.assertEqual(oracle[scope]["five_labels"]["value"], 1)
            self.assertEqual(oracle[scope]["four_acts"]["value"], 1)
        self.assertEqual(oracle["confusion_matrix"]["labels"], list(CANONICAL_LABELS))
        self.assertEqual(oracle["confusion_matrix"]["counts"], [[5 * (i == j) for j in range(5)] for i in range(5)])
        self.assertEqual(report["joint"]["strict_all"]["value"], 1)
        self.assertEqual(report["joint"]["strict_multi_clause"]["value"], 1)

    def test_root_and_wrong_span_label_accounting_on_mixed_lengths(self):
        evaluation = Evaluation()
        clauses = clauses_for("One", " two", " three.")
        one, two = labeled_tree(clauses, 0), labeled_tree(clauses, (0, 1))
        three = labeled_tree(clauses, ((0, 1), 2))
        evaluation.add(one, one, oracle_labels(one))
        evaluation.add(two, replace(two, label="TE"), oracle_labels(two))
        wrong_shape = labeled_tree(clauses, (0, (1, 2)))
        evaluation.add(three, wrong_shape, oracle_labels(three))
        report = evaluation.report()
        structure, joint = report["structure"], report["joint"]
        self.assertEqual(structure["including_root"]["f1"]["value"], 2 / 3)
        self.assertEqual(structure["excluding_root"]["f1"]["value"], 0)
        self.assertEqual(structure["excluding_root"]["f1"]["eligible_utterances"], 1)
        self.assertEqual(structure["exact_n_ge_2"]["value"], 1 / 2)
        self.assertEqual(structure["exact_n_ge_3"]["value"], 0)
        self.assertEqual(joint["strict_all"]["value"], 1 / 3)
        self.assertEqual(joint["strict_multi_clause"]["value"], 0)
        prf = joint["all_nodes"]
        self.assertEqual((prf["tp"], prf["fp"], prf["fn"]), (7, 2, 2))
        self.assertEqual(prf["f1"]["value"], 7 / 9)
        self.assertEqual(joint["internal_non_null"]["f1"]["value"], 1 / 3)
        self.assertEqual(joint["leaf_non_null"]["f1"]["value"], 1)

    def test_null_errors_remain_in_oracle_four_act_average(self):
        evaluation = Evaluation()
        clauses = clauses_for("One", " two", " three.")
        tree = labeled_tree(clauses, ((0, 1), 2))
        left, right = tree.children
        left = replace(left, label="TE", children=(left.children[0], replace(left.children[1], label="TSS")))
        gold = replace(tree, label="NM", children=(left, replace(right, label="NULL")))
        predictions = oracle_labels(gold)
        predictions[0, 1] = "NULL"
        predictions[2, 3] = "SE"
        evaluation.add(gold, gold, predictions)
        oracle = evaluation.report()["oracle"]
        self.assertEqual(oracle["accuracy"]["value"], 3 / 5)
        self.assertEqual(oracle["macro_f1"]["five_labels"]["value"], 3 / 5)
        self.assertEqual(oracle["macro_f1"]["four_acts"]["value"], 3 / 4)
        self.assertEqual((oracle["per_class"]["SE"]["fp"], oracle["per_class"]["SE"]["fn"]), (1, 1))
        self.assertEqual(oracle["internal_macro_f1"]["four_acts"]["value"], NA)
        self.assertEqual(oracle["leaf_macro_f1"]["five_labels"]["value"], NA)
        self.assertEqual(oracle["confusion_matrix"]["counts"][4][0], 1)
        self.assertEqual(oracle["confusion_matrix"]["counts"][0][4], 1)

    def test_joint_null_filter_no_cross_utterance_matches_and_empty_metrics(self):
        evaluation = Evaluation()
        leaf = labeled_tree(clauses_for("One."), 0)
        null = replace(leaf, label="NULL")
        evaluation.add(leaf, null, oracle_labels(leaf))
        first = evaluation.report()
        self.assertEqual(first["joint"]["non_null"]["precision"]["value"], NA)
        self.assertEqual(first["joint"]["non_null"]["f1"]["value"], 0)
        evaluation.add(null, leaf, oracle_labels(null))
        report = evaluation.report()
        counts = report["joint"]["non_null"]
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"]), (0, 1, 1))
        self.assertEqual(report["joint"]["all_nodes"]["fp"], 2)
        self.assertEqual(report["joint"]["strict_multi_clause"]["value"], NA)
        self.assertEqual(report["joint"]["internal_non_null"]["f1"]["value"], NA)
        self.assertEqual(report["joint"]["per_class"]["TE"]["f1"]["value"], NA)
        self.assertEqual(report["oracle"]["leaf_macro_f1"]["four_acts"]["value"], NA)
        self.assertEqual(report["oracle"]["per_class"]["TE"]["support"], 0)
        self.assertEqual(report["structure"]["exact_n_ge_2"]["denominator"], 0)
        self.assertEqual(Evaluation().report()["oracle"]["accuracy"]["value"], NA)

    def test_changed_descendant_label_breaks_strict_match(self):
        evaluation = Evaluation()
        gold = labeled_tree(clauses_for("One", " two."), (0, 1))
        prediction = replace(gold, children=(replace(gold.children[0], label="NM"), gold.children[1]))
        evaluation.add(gold, prediction, oracle_labels(gold))
        result = evaluation.report()
        self.assertEqual(result["structure"]["exact_n_ge_2"]["value"], 1)
        self.assertEqual(result["structure"]["excluding_root"]["f1"]["value"], NA)
        self.assertEqual(result["joint"]["strict_multi_clause"]["value"], 0)


def record(order, joint, internal, structure):
    return {"order": order, "validation": {
        "joint": {"non_null": {"f1": {"value": joint}}, "internal_non_null": {"f1": {"value": internal}}},
        "structure": {"excluding_root": {"f1": {"value": structure}}},
    }}


class RankingTests(unittest.TestCase):
    def test_all_priorities_and_na(self):
        first = record(9, .8, .3, .4)
        for rival in (record(0, .7, .9, .9), record(0, .8, .2, .9), record(0, .8, .3, .3),
                      record(10, .8, .3, .4), record(1, NA, 1, 1)):
            with self.subTest(rival=rival):
                self.assertIs(select_validation_configuration((rival, first)), first)
        self.assertEqual(select_validation_configuration((record(3, NA, 0, 1), record(8, NA, 0.1, 0)))["order"], 8)
        self.assertEqual(select_validation_configuration((record(1, NA, 1, 1), record(2, 0, NA, NA)))["order"], 2)

    def test_test_metrics_never_select(self):
        trials = [record(1, .5, .4, .9), record(2, .9, .3, .3)]
        expected = select_validation_configuration(trials)["order"]
        altered = deepcopy(trials)
        altered[0]["test"] = altered[1]["validation"]
        altered[1]["test"] = altered[0]["validation"]
        self.assertEqual(select_validation_configuration(altered)["order"], expected)
        with self.assertRaises(KeyError):
            select_validation_configuration(({"order": 1, "test": altered[0]["test"]},))


if __name__ == "__main__":
    unittest.main()
