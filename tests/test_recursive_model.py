from dataclasses import replace
from math import atanh, exp, log, log1p, sqrt, tanh
import sys
import unittest

import numpy as np

from build_embedding_cache import PROJECT, validated_clause_inputs
from clause_embeddings import DIMENSION, DTYPE, ENCODERS, load_cache
from preprocessing import CANONICAL_LABELS, GoldNode, preprocess_records
from recursive_model import (
    DEFAULT_SEED,
    PARAMETER_COUNT,
    PARAMETER_SHAPES,
    ModelValidationError,
    Parameters,
    RecursiveModel,
    log_softmax,
)
from validate_dataset import read_jsonl


SCORE_ATOL = 1e-12
GAMMA = 0.5


def synthetic_fixture():
    W = np.zeros((DIMENSION, 2 * DIMENSION))
    W[0, 0] = atanh(0.5)
    W[0, DIMENSION + 1] = atanh(1 / 3)
    w = np.zeros(DIMENSION)
    w[0] = 2
    U = np.zeros((5, DIMENSION))
    U[0, 0] = log(2)
    params = Parameters(W, np.zeros(DIMENSION), w, U, np.zeros(5))
    left = GoldNode(1, "Left", "TE", 0, 1)
    right = GoldNode(2, " right.", "TSS", 1, 2)
    root = GoldNode(3, left.text + right.text, "NM", 0, 2, (left, right))
    leaf_embeddings = np.eye(DIMENSION, dtype=DTYPE)[:2]
    return RecursiveModel(params, GAMMA), root, leaf_embeddings


def hand_scores():
    # tanh(atanh(1/2) + atanh(1/3)) = (1/2 + 1/3) / (1 + 1/6) = 5/7.
    parent_first = 5 / 7
    root_logp = -log(4 + 2 ** parent_first)
    return {
        "single_leaf_TE": -GAMMA * log(6),
        "single_leaf_SE": GAMMA * (log(2) - log(6)),
        "two_clause_tree": 2 * parent_first + GAMMA * (-log(6) - log(5) + root_logp),
        "increment_with_NM": 2 * parent_first + GAMMA * root_logp,
        "increment_with_SE": 2 * parent_first + GAMMA * (parent_first * log(2) + root_logp),
    }


class ParameterTests(unittest.TestCase):
    def test_shapes_count_float64_and_zero_biases(self):
        params = Parameters.initialize()
        self.assertEqual(tuple(PARAMETER_SHAPES), (
            ("W", (384, 768)), ("b", (384,)), ("w", (384,)), ("U", (5, 384)), ("a", (5,)),
        ))
        self.assertEqual(PARAMETER_COUNT, 297605)
        for name, shape in PARAMETER_SHAPES:
            value = getattr(params, name)
            self.assertEqual(value.shape, shape)
            self.assertEqual(value.dtype, np.float64)
            self.assertFalse(value.flags.writeable)
        np.testing.assert_array_equal(params.b, 0.0)
        np.testing.assert_array_equal(params.a, 0.0)

    def test_seed_reproducibility_and_approved_initializers(self):
        self.assertEqual(DEFAULT_SEED, 42)
        params = Parameters.initialize()
        np.testing.assert_array_equal(params.flatten(), Parameters.initialize(seed=42).flatten())
        alt = Parameters.initialize(seed=123)
        np.testing.assert_array_equal(alt.flatten(), Parameters.initialize(seed=123).flatten())
        self.assertFalse(np.array_equal(params.flatten(), alt.flatten()))
        rng = np.random.default_rng(42)
        w_bound, u_bound = sqrt(6 / (768 + 384)), sqrt(6 / (384 + 5))
        np.testing.assert_array_equal(params.W, rng.uniform(-w_bound, w_bound, size=(384, 768)))
        np.testing.assert_array_equal(params.w, rng.normal(0.0, 0.01, size=384))
        np.testing.assert_array_equal(params.U, rng.uniform(-u_bound, u_bound, size=(5, 384)))

    def test_flatten_in_c_order_reconstructs_without_aliasing(self):
        vector = np.arange(PARAMETER_COUNT, dtype=np.float64)
        params = Parameters.from_flat(vector)
        flat = params.flatten()
        np.testing.assert_array_equal(flat, vector)
        self.assertEqual(params.W[1, 0], 768)
        self.assertEqual(params.b[0], 294912)
        self.assertEqual(params.w[0], 295296)
        self.assertEqual(params.U[0, 0], 295680)
        self.assertEqual(params.a[0], 297600)
        vector[0] = -1
        flat[1] = -1
        self.assertEqual(params.W[0, 0], 0)
        self.assertEqual(params.W[0, 1], 1)
        with self.assertRaisesRegex(ModelValidationError, "shape"):
            Parameters.from_flat(vector[:-1])

    def test_non_finite_parameters_are_rejected(self):
        params = Parameters.initialize()
        for name, shape in PARAMETER_SHAPES:
            with self.subTest(parameter=name), self.assertRaisesRegex(ModelValidationError, f"Non-finite parameter {name}"):
                replace(params, **{name: np.full(shape, np.nan)})
        flat = params.flatten()
        flat[0] = np.inf
        with self.assertRaisesRegex(ModelValidationError, "Non-finite flat parameters"):
            Parameters.from_flat(flat)


class CompositionTests(unittest.TestCase):
    def test_shape_left_right_order_and_no_internal_normalization(self):
        model, _, leaves = synthetic_fixture()
        parent = model.compose(leaves[0].astype(np.float32), leaves[1])
        self.assertEqual(parent.shape, (384,))
        self.assertEqual(parent.dtype, np.float64)
        self.assertAlmostEqual(parent[0], 5 / 7, delta=SCORE_ATOL)
        self.assertAlmostEqual(np.linalg.norm(parent), 5 / 7, delta=SCORE_ATOL)
        np.testing.assert_array_equal(model.compose(leaves[1], leaves[0]), 0.0)

    def test_shared_parameters_and_label_independent_representations(self):
        model, inner, leaves = synthetic_fixture()
        third = GoldNode(4, " Next?", "SE", 2, 3)
        root = GoldNode(5, inner.text + third.text, "TSS", 0, 3, (inner, third))
        full_leaves = np.vstack((leaves, leaves[1]))
        nodes = model.node_representations(root, full_leaves)
        self.assertEqual([node.node_id for node, _ in nodes], [1, 2, 3, 4, 5])
        self.assertAlmostEqual(nodes[2][1][0], 5 / 7, delta=SCORE_ATOL)
        outer_first = tanh((5 / 7) * atanh(0.5) + atanh(1 / 3))
        self.assertAlmostEqual(nodes[-1][1][0], outer_first, delta=SCORE_ATOL)
        relabeled_inner = replace(inner, label="NULL", children=(replace(inner.children[0], label="SE"), inner.children[1]))
        relabeled = replace(root, label="TE", children=(relabeled_inner, third))
        for (_, h), (_, relabeled_h) in zip(nodes, model.node_representations(relabeled, full_leaves)):
            np.testing.assert_array_equal(h, relabeled_h)
        score = model.score_tree(root, full_leaves)
        self.assertEqual((len(score.structural_terms), len(score.label_terms)), (2, 5))
        right_score = model.score_tree(third, full_leaves[2:])
        left_score = model.score_tree(inner, full_leaves[:2])
        parent = model.candidate_parent(nodes[2][1], nodes[3][1])
        self.assertAlmostEqual(score.total - left_score.total - right_score.total,
                               parent.merge_score(root.label), delta=SCORE_ATOL)

    def test_rejects_inconsistent_leaf_matrix_and_tree_spans(self):
        model, tree, leaves = synthetic_fixture()
        with self.assertRaisesRegex(ModelValidationError, "Leaf embeddings must have shape"):
            model.score_tree(tree, leaves[:, :-1])
        with self.assertRaisesRegex(ModelValidationError, "cover exactly"):
            model.score_tree(tree, leaves[:1])
        with self.assertRaisesRegex(ModelValidationError, "ordered and adjacent"):
            model.score_tree(replace(tree, children=tree.children[::-1]), leaves)


class ScoringTests(unittest.TestCase):
    def test_stable_log_softmax_and_probability_sum_for_extreme_logits(self):
        model, _, leaves = synthetic_fixture()
        logits = np.array([10000.0, 9999.0, -10000.0, -9999.0, 0.0])
        model = replace(model, parameters=replace(model.parameters, U=np.zeros((5, 384)), a=logits))
        reference = -log1p(exp(-1.0))
        scores = model.log_probabilities(leaves[0])
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(scores.dtype, np.float64)
        np.testing.assert_allclose(scores, log_softmax(logits + 1000.0), rtol=0, atol=SCORE_ATOL)
        self.assertAlmostEqual(scores[0], reference, delta=SCORE_ATOL)
        self.assertAlmostEqual(scores[2], -20000.0 + reference, delta=SCORE_ATOL)
        probabilities = model.probabilities(leaves[0])
        self.assertEqual(probabilities.dtype, np.float64)
        self.assertAlmostEqual(probabilities.sum(), 1.0, delta=SCORE_ATOL)

    def test_label_order_ties_and_explicit_label_scores(self):
        model, _, leaves = synthetic_fixture()
        self.assertEqual(CANONICAL_LABELS, ("SE", "TSS", "TE", "NM", "NULL"))
        self.assertEqual(model.predict_label(leaves[1]), "SE")
        tied = replace(model, parameters=replace(model.parameters, a=np.array([0, 0, 3, 3, 0])))
        self.assertEqual(tied.predict_label(leaves[1]), "TE")
        expected = np.array([log(2) - log(6)] + [-log(6)] * 4)
        np.testing.assert_allclose(model.log_probabilities(leaves[0]), expected, rtol=0, atol=SCORE_ATOL)
        for label, value in zip(CANONICAL_LABELS, expected):
            self.assertAlmostEqual(model.label_score(leaves[0], label), value, delta=SCORE_ATOL)
        with self.assertRaisesRegex(ModelValidationError, "canonical label"):
            model.label_score(leaves[0], "Teacher-Exclusive")

    def test_single_clause_is_counted_once_and_depends_on_annotated_label(self):
        model, tree, leaves = synthetic_fixture()
        leaf = tree.children[0]
        expected = hand_scores()
        score = model.score_tree(leaf, leaves[:1])
        self.assertEqual((len(score.structural_terms), len(score.label_terms)), (0, 1))
        self.assertAlmostEqual(score.total, expected["single_leaf_TE"], delta=SCORE_ATOL)
        changed = model.score_tree(replace(leaf, label="SE"), leaves[:1])
        self.assertAlmostEqual(changed.total, expected["single_leaf_SE"], delta=SCORE_ATOL)
        self.assertNotEqual(score.total, changed.total)

    def test_local_increment_and_global_gold_score_match_hand_calculation(self):
        model, tree, leaves = synthetic_fixture()
        expected = hand_scores()
        candidate = model.candidate_parent(*leaves)
        h = 5 / 7
        log_normalizer = log(4 + 2 ** h)
        np.testing.assert_allclose(candidate.log_probabilities, [h * log(2) - log_normalizer] + [-log_normalizer] * 4,
                                   rtol=0, atol=SCORE_ATOL)
        self.assertEqual(candidate.predict_label(), "SE")
        self.assertEqual(tree.label, "NM")
        self.assertAlmostEqual(candidate.merge_score("NM"), expected["increment_with_NM"], delta=SCORE_ATOL)
        self.assertAlmostEqual(candidate.merge_score("SE"), expected["increment_with_SE"], delta=SCORE_ATOL)
        score = model.score_tree(tree, leaves)
        self.assertEqual((len(score.structural_terms), len(score.label_terms)), (1, 3))
        self.assertAlmostEqual(score.total, expected["two_clause_tree"], delta=SCORE_ATOL)
        np.testing.assert_allclose(score.label_terms, [-log(6), -log(5), -log_normalizer], rtol=0, atol=SCORE_ATOL)
        child_total = sum(model.score_tree(child, leaves[child.start:child.end]).total for child in tree.children)
        self.assertAlmostEqual(score.total - child_total, candidate.merge_score("NM"), delta=SCORE_ATOL)
        self.assertAlmostEqual(model.score_tree(replace(tree, label="SE"), leaves).total - score.total,
                               GAMMA * h * log(2), delta=SCORE_ATOL)
        changed_leaf = replace(tree, children=(replace(tree.children[0], label="SE"), tree.children[1]))
        self.assertAlmostEqual(model.score_tree(changed_leaf, leaves).total - score.total,
                               GAMMA * log(2), delta=SCORE_ATOL)

    def test_rejects_invalid_gamma_non_finite_inputs_and_overflowed_scores(self):
        model, tree, leaves = synthetic_fixture()
        for gamma in (0.0, -1.0, np.inf, np.nan):
            with self.subTest(gamma=gamma), self.assertRaisesRegex(ModelValidationError, "gamma"):
                replace(model, gamma=gamma)
        with self.assertRaisesRegex(ModelValidationError, "Non-finite left representation"):
            model.compose(np.full(DIMENSION, np.nan), leaves[0])
        damaged = leaves.copy()
        damaged[0, 0] = np.inf
        with self.assertRaisesRegex(ModelValidationError, "Non-finite leaf embeddings"):
            model.score_tree(tree, damaged)
        with self.assertRaisesRegex(ModelValidationError, "Non-finite classification logits"):
            log_softmax([0, 0, 0, 0, np.nan])
        W = np.full((384, 768), 1e308)
        overflowing = replace(model, parameters=replace(model.parameters, W=W, w=np.full(DIMENSION, 1e308)))
        with self.assertRaisesRegex(ModelValidationError, "Non-finite parent pre-activation"):
            overflowing.compose(leaves[0] * 2, leaves[1])
        with self.assertRaisesRegex(ModelValidationError, "Non-finite structural score"):
            overflowing.structural_score(leaves[0] * 2)
        overflowing = replace(model, gamma=1.7e308)
        with self.assertRaisesRegex(ModelValidationError, "Non-finite model score"):
            overflowing.candidate_parent(*leaves).merge_score("NM")
        with self.assertRaisesRegex(ModelValidationError, "Non-finite model score"):
            overflowing.score_tree(tree, leaves)


class CacheIntegrationTests(unittest.TestCase):
    def test_both_persistent_caches_supply_leaf_rows_in_original_order(self):
        index, digest, _, _ = validated_clause_inputs(PROJECT)
        source = (PROJECT / "dataset_with_tree.jsonl").read_bytes()
        raw = next(record for record in read_jsonl(source) if record["id"] == 1966)
        (utterance,), _ = preprocess_records([raw], require_d1=True)
        model = RecursiveModel(Parameters.initialize(), GAMMA)
        root = PROJECT / "cache" / "embeddings"
        for config in ENCODERS:
            with self.subTest(encoder=config.identifier):
                cache = load_cache(root / config.directory_name, config, digest, index)
                self.assertEqual(cache.index.occurrences, 4029)
                rows = cache.index.utterance_rows[utterance.utterance_id]
                embeddings = cache.for_utterance(utterance.utterance_id)
                self.assertEqual(embeddings.dtype, np.float64)
                reps = model.node_representations(utterance.gold_tree, embeddings)
                leaves = [(node, h) for node, h in reps if not node.children]
                for position, (node, representation) in enumerate(leaves):
                    self.assertEqual(node.span, (position, position + 1))
                    self.assertEqual(cache.index.texts[rows[position]], utterance.clauses[position].text)
                    self.assertTrue(np.shares_memory(representation, embeddings))
                    np.testing.assert_array_equal(representation, cache.matrix[rows[position]])
                score = model.score_tree(utterance.gold_tree, embeddings)
                self.assertEqual(len(score.label_terms), 2 * len(rows) - 1)
                self.assertTrue(np.isfinite(score.total))
        self.assertNotIn("sentence_transformers", sys.modules)


if __name__ == "__main__":
    unittest.main()
