from dataclasses import replace
import json
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from recursive_model import Parameters, parameter_shapes
from structured_training import OPTIONS, StructuredObjective, TrainingConfig, TrainingExample, fit
from test_decoding import clauses_for, labeled_tree


STEP = 2e-6
ABS_TOL = 3e-7
REL_TOL = 5e-5


def active_fixture(dimension):
    rng = np.random.default_rng(38)
    clauses = clauses_for("If a value", " is doubled", " what changes?")
    raw = rng.normal(size=(3, dimension))
    embeddings = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    tree = labeled_tree(clauses, ((0, 1), 2), "TE")
    single = clauses_for("Which value?")
    source = (TrainingExample(clauses, embeddings, tree),
              TrainingExample(single, embeddings[:1], labeled_tree(single, 0, "NM")))
    return source, Parameters.initialize(dimension=dimension).flatten()


def inactive_fixture():
    clauses = clauses_for("One.")
    sample = TrainingExample(clauses, np.array([[1., 0.]]), labeled_tree(clauses, 0))
    params = Parameters(np.zeros((2, 4)), np.zeros(2), np.zeros(2), np.zeros((5, 2)),
                        np.array([3., 0., -1., -2., -3.]))
    return sample, params.flatten()


def gradient_check(objective, theta, coordinates, directions=()):
    """Check smooth local branches and return numerical errors for the validation report."""
    base = objective.evaluate(theta, trace=True)
    assert all(abs(margin) > 1e-4 and gap > 1e-5 for _, margin, gap in base.branches), base.branches
    expected_branches = tuple((tree, margin > 0) for tree, margin, _ in base.branches)
    pairs = []

    def check(plus, minus, analytic):
        forward, backward = (objective.evaluate(point, trace=True) for point in (plus, minus))
        for result in (forward, backward):
            assert tuple((tree, margin > 0) for tree, margin, _ in result.branches) == expected_branches
            assert all(abs(margin) > 1e-4 and gap > 1e-5 for _, margin, gap in result.branches)
        numeric = (forward.diagnostics.objective - backward.diagnostics.objective) / (2 * STEP)
        np.testing.assert_allclose(analytic, numeric, atol=ABS_TOL, rtol=REL_TOL)
        pairs.append((float(analytic), numeric))

    for index in coordinates:
        plus, minus = theta.copy(), theta.copy()
        plus[index] += STEP
        minus[index] -= STEP
        check(plus, minus, base.gradient[index])
    for direction in directions:
        check(theta + STEP * direction, theta - STEP * direction, base.gradient @ direction)
    analytic, numeric = np.array(pairs).T
    errors = np.abs(analytic - numeric)
    return {"dimension": objective.dimension, "coordinate_count": len(coordinates),
            "directional_count": len(directions), "step": STEP, "absolute_tolerance": ABS_TOL,
            "relative_tolerance": REL_TOL, "max_absolute_error": float(errors.max()),
            "relative_l2_error": float(np.linalg.norm(errors) / max(np.linalg.norm(analytic), np.linalg.norm(numeric))),
            "minimum_choice_gap": min(gap for _, _, gap in base.branches),
            "minimum_absolute_raw_hinge": min(abs(margin) for _, margin, _ in base.branches)}


def gradient_verification(dimension):
    examples, theta = active_fixture(dimension)
    objective = StructuredObjective(examples, dimension=dimension)
    if dimension < 10:
        return gradient_check(objective, theta, range(theta.size))
    indices, offset = [], 0
    for _, shape in parameter_shapes(dimension):
        size = prod(shape)
        indices.extend((offset, offset + size - 1))
        offset += size
    rng = np.random.default_rng(15)
    directions = tuple(vector / np.linalg.norm(vector) for vector in rng.normal(size=(2, theta.size)))
    return gradient_check(objective, theta, indices, directions)


class ObjectiveTests(unittest.TestCase):
    def test_small_full_block_gradient_and_l2(self):
        verification = gradient_verification(3)
        self.assertEqual(verification["coordinate_count"], 44)
        print("VALIDATION_RESULT " + json.dumps({"gradient": verification}))

    def test_production_coordinate_and_directional_gradient(self):
        verification = gradient_verification(384)
        self.assertEqual((verification["coordinate_count"], verification["directional_count"]), (10, 2))
        print("VALIDATION_RESULT " + json.dumps({"gradient": verification}))

    def test_inactive_hinge_only_l2_and_finite_value_checks(self):
        example, theta = inactive_fixture()
        config = TrainingConfig(beta=0.1, regularization=0.125)
        objective = StructuredObjective((example,), config, dimension=2)
        result = objective.evaluate(theta, trace=True)
        self.assertEqual(result.branches[0][1], 0.0)
        self.assertEqual(result.diagnostics.mean_hinge, 0.0)
        self.assertEqual(result.diagnostics.active_hinge_ratio, 0.0)
        self.assertEqual(result.diagnostics.objective, config.regularization / 2 * float(theta @ theta))
        np.testing.assert_array_equal(result.gradient, config.regularization * theta)
        theta[0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            objective.evaluate(theta)

    def test_single_clause_gradients_and_multi_example_aggregation(self):
        examples, theta = active_fixture(3)
        config = TrainingConfig(regularization=0.0)
        first, single = [StructuredObjective((item,), config, dimension=3).evaluate(theta) for item in examples]
        full = StructuredObjective(examples, config, dimension=3).evaluate(theta)
        self.assertGreater(single.diagnostics.mean_hinge, 0)
        blocks = Parameters.from_flat(single.gradient, dimension=3)
        for value in (blocks.W, blocks.b, blocks.w):
            np.testing.assert_array_equal(value, 0)
        self.assertTrue(np.any(blocks.U))
        self.assertTrue(np.any(blocks.a))
        first_blocks = Parameters.from_flat(first.gradient, dimension=3)
        self.assertTrue(np.any(first_blocks.W))
        self.assertTrue(np.any(first_blocks.b))
        self.assertAlmostEqual(full.diagnostics.mean_hinge, (first.diagnostics.mean_hinge + single.diagnostics.mean_hinge) / 2)
        np.testing.assert_allclose(full.gradient, (first.gradient + single.gradient) / 2, atol=1e-14)
        repeated = StructuredObjective(examples, config, dimension=3).evaluate(theta)
        np.testing.assert_array_equal(full.gradient, repeated.gradient)


class OptimizerInterfaceTests(unittest.TestCase):
    def test_exact_configuration_and_separate_counts(self):
        example, theta = inactive_fixture()
        objective = StructuredObjective((example,), TrainingConfig(beta=0.1), dimension=2)

        def spy(function, x0, **kwargs):
            self.assertEqual(kwargs["method"], "L-BFGS-B")
            self.assertIs(kwargs["jac"], True)
            self.assertIsNone(kwargs["bounds"])
            self.assertEqual(kwargs["options"], OPTIONS)
            self.assertEqual(x0.dtype, np.float64)
            function(x0)
            val, _ = function(x0)
            kwargs["callback"](SimpleNamespace(fun=val, x=x0))
            return SimpleNamespace(success=False, status=1, message="ITERATION LIMIT", x=x0)

        with patch("structured_training.minimize", side_effect=spy):
            result = fit(objective, initial=theta, gradient_check_passed=True)
        self.assertEqual(result.status, "budget_limited")
        self.assertEqual(len(result.evaluations), 2)
        self.assertEqual(len(result.accepted_iterations), 1)
        self.assertEqual(result.accepted_iterations[0]["evaluations_so_far"], 2)

    def test_invalid_config_failure_record_and_check_gate(self):
        for bad in ({"regularization": -1}, {"gamma": np.inf}, {"beta": 0}, {"seed": -1}, {"encoder": "legacy"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(TrainingConfig(), **bad)
        example, _ = inactive_fixture()
        objective = StructuredObjective((example,), dimension=2)
        with patch("structured_training.minimize") as solver:
            self.assertEqual(fit(objective, gradient_check_passed=False).status, "blocked")
            solver.assert_not_called()
        with patch.object(objective, "evaluate", side_effect=ValueError("Non-finite gradient")), patch(
            "structured_training.minimize", side_effect=lambda function, theta, **kwargs: function(theta)
        ):
            result = fit(objective, gradient_check_passed=True)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.evaluations, ({"evaluation": 1, "error": "Non-finite gradient"},))
        self.assertIsNone(result.theta)
        with patch("structured_training.minimize", side_effect=lambda function, theta, **kwargs:
                   SimpleNamespace(success=False, status=2, message="ABNORMAL", x=theta)):
            self.assertEqual(fit(objective, gradient_check_passed=True).status, "line_search_failure")


if __name__ == "__main__":
    unittest.main()
