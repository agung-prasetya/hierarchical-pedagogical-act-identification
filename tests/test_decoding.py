from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

import decoding
from decoding import decode_loss_augmented, decode_standard, root_signature, structured_loss, subtree_signatures
from preprocessing import CANONICAL_LABELS, Clause, GoldNode, gold_g1_violations, PreparedUtterance, sentence_blocks, validate_tree
from recursive_model import PARAMETER_COUNT, Parameters, ParentScores, RecursiveModel


def clauses_for(*texts):
    return tuple(Clause(i, text) for i, text in enumerate(texts))


def labeled_tree(clauses, shape, label="SE"):
    next_id = len(clauses)

    def visit(part):
        nonlocal next_id
        if isinstance(part, int):
            return GoldNode(part, clauses[part].text, label, part, part + 1)
        left, right = map(visit, part)
        node = GoldNode(next_id, left.text + right.text, label, left.start, right.end, (left, right))
        next_id += 1
        return node

    return visit(shape)


class DecodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uniform = Parameters.from_flat(np.zeros(PARAMETER_COUNT))

    def test_standard_single_clause_and_leftmost_canonical_tie(self):
        model = RecursiveModel(self.uniform, 0.5)
        clauses = clauses_for("One", " two", " three.")
        embeddings = np.eye(384)[:3]
        leaf = decode_standard(model, clauses[:1], embeddings[:1])
        self.assertEqual(root_signature(leaf.tree), (0, 1, "SE"))
        result = decode_standard(model, clauses, embeddings)
        expected = labeled_tree(clauses, ((0, 1), 2))
        self.assertEqual(root_signature(result.tree), root_signature(expected))
        self.assertEqual(result.minimum_choice_gap, 0)
        validate_tree(result.tree, clauses)
        self.assertAlmostEqual(result.accumulated_score, model.score_tree(result.tree, embeddings).total)

    def test_g1_blocks_rule_out_candidate_and_incompatible_gold(self):
        model = RecursiveModel(self.uniform, 0.5)
        clauses = clauses_for("First.", " This", " follows!")
        embeddings = np.eye(384)[:3]
        valid = labeled_tree(clauses, (0, (1, 2)))
        invalid = labeled_tree(clauses, ((0, 1), 2))
        result = decode_standard(model, clauses, embeddings)
        self.assertEqual(root_signature(result.tree), root_signature(valid))
        with self.assertRaisesRegex(ValueError, "violates G1"):
            decode_loss_augmented(model, clauses, embeddings, invalid, 1.0)
        result = decode_loss_augmented(model, clauses, embeddings, valid, 1.0)
        record = PreparedUtterance(1, clauses, result.tree, sentence_blocks([c.text for c in clauses]))
        self.assertEqual(gold_g1_violations(record), [])
        validate_tree(result.tree, clauses)

    def test_augmented_checks_every_label_and_can_override_standard_parent(self):
        U = self.uniform.U.copy()
        U[0, 0] = 10.0
        model = RecursiveModel(replace(self.uniform, U=U, a=np.array([1, 0, 0, 0, 0.])), 0.5)
        clauses = clauses_for("A", " b.")
        embeddings = np.eye(384)[[0, 0]]
        gold = labeled_tree(clauses, (0, 1))
        original_choose, original_merge = decoding._choose, ParentScores.merge_score
        leaf_options, parent_labels = [], []

        def choose(options):
            if isinstance(options, list):
                leaf_options.append(tuple(option[1] for option in options))
            return original_choose(options)

        def score(parent, label):
            parent_labels.append(label)
            return original_merge(parent, label)

        with patch.object(decoding, "_choose", side_effect=choose), patch.object(ParentScores, "merge_score", score):
            augmented = decode_loss_augmented(model, clauses, embeddings, gold, 1.0)
        self.assertEqual(leaf_options, [CANONICAL_LABELS] * 2)
        self.assertEqual(tuple(parent_labels), CANONICAL_LABELS)
        self.assertEqual([node.label for node in augmented.tree.children], ["SE", "SE"])
        self.assertEqual(decode_standard(model, clauses, embeddings).tree.label, "SE")
        self.assertEqual(augmented.tree.label, "TSS")

    def test_beta_changes_single_clause_candidate_and_augmented_totals_match(self):
        model = RecursiveModel(replace(self.uniform, a=np.array([2., 1., 0., -1., -2.])), 0.5)
        clauses, embeddings = clauses_for("A", " b", " c."), np.eye(384)[:3]
        gold = labeled_tree(clauses, 0)
        self.assertEqual(decode_loss_augmented(model, clauses[:1], embeddings[:1], gold, 0.1).tree.label, "SE")
        self.assertEqual(decode_loss_augmented(model, clauses[:1], embeddings[:1], gold, 1).tree.label, "TSS")
        for shape, n in ((0, 1), (((0, 1), 2), 3)):
            gold = labeled_tree(clauses, shape)
            for beta in (0.1, 1.0, 2.0):
                result = decode_loss_augmented(model, clauses[:n], embeddings[:n], gold, beta)
                expected = model.score_tree(result.tree, embeddings[:n]).total + structured_loss(gold, result.tree, beta)
                self.assertAlmostEqual(result.accumulated_score, expected, delta=1e-12)


class LossTests(unittest.TestCase):
    def test_recursive_errors_and_bounds(self):
        clauses = clauses_for("same", "same", " End.")
        gold = labeled_tree(clauses, ((0, 1), 2))
        beta = 0.5
        self.assertEqual(structured_loss(gold, gold, beta), 0)
        leaf = labeled_tree(clauses, 0)
        self.assertEqual(structured_loss(leaf, replace(leaf, label="TE"), beta), beta)
        self.assertEqual(structured_loss(gold, replace(gold, label="NM"), beta), beta)
        self.assertEqual(structured_loss(gold, labeled_tree(clauses, (0, (1, 2))), beta), 2 * beta)
        left, right = gold.children
        wrong_leaf = replace(left.children[0], label="NULL")
        candidate = replace(gold, children=(replace(left, children=(wrong_leaf, left.children[1])), right))
        self.assertEqual(structured_loss(gold, candidate, beta), 3 * beta)
        maximum = structured_loss(gold, labeled_tree(clauses, ((0, 1), 2), "NM"), beta)
        self.assertEqual(maximum, beta * (2 * len(clauses) - 1))
        signatures = subtree_signatures(gold)
        self.assertEqual(signatures[0, 1], (0, 1, "SE"))
        self.assertNotEqual(signatures[0, 1], signatures[1, 2])
        for invalid in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "positive"):
                structured_loss(gold, gold, invalid)


if __name__ == "__main__":
    unittest.main()
