import json
from itertools import product
import subprocess
import sys
import unittest

import numpy as np

from build_embedding_cache import PROJECT
from clause_embeddings import ENCODERS
from core_pipeline import verify_core
from decoding import decode_loss_augmented, decode_standard, structured_loss, subtree_signatures
from preprocessing import CANONICAL_LABELS, is_merge_admissible, sentence_blocks
from recursive_model import Parameters, RecursiveModel
from structured_training import StructuredObjective, TrainingConfig
from test_decoding import clauses_for, labeled_tree
from test_structured_training import active_fixture, gradient_check, inactive_fixture


EXACT_ATOL = 1e-12


def _g1_shapes(start, end, blocks):
    if end == start + 1:
        yield start
    for middle in range(start + 1, end):
        if is_merge_admissible((start, middle), (middle, end), blocks):
            for left in _g1_shapes(start, middle, blocks):
                for right in _g1_shapes(middle, end, blocks):
                    yield left, right


def exhaustive_reference(model, clauses, embeddings, gold, beta):
    """Enumerate every G1 structure and label assignment, reusing states per shape."""
    blocks = sentence_blocks([clause.text for clause in clauses])
    gold_signatures = set(subtree_signatures(gold).values())
    exact, exact_augmented = -float("inf"), -float("inf")
    structure_count, assignments = 0, 0
    for shape in _g1_shapes(0, len(clauses), blocks):
        tree = labeled_tree(clauses, shape)
        positions, terms, structural_score = {}, [], 0.0
        for node, h in model.iter_node_representations(tree, embeddings):
            positions[node.span] = len(terms)
            child_positions = tuple(positions[child.span] for child in node.children)
            terms.append((node.span, child_positions, model.log_probabilities(h).tolist()))
            if node.children:
                structural_score += model.structural_score(h)
        structure_count += 1
        for labels in product(range(len(CANONICAL_LABELS)), repeat=len(terms)):
            signatures, label_total, mismatches = [], 0.0, 0
            for label_id, (span, children, log_probs) in zip(labels, terms):
                signature = (*span, CANONICAL_LABELS[label_id], *(signatures[i] for i in children))
                signatures.append(signature)
                label_total += log_probs[label_id]
                mismatches += signature not in gold_signatures
            total = structural_score + model.gamma * label_total
            exact = max(exact, total)
            exact_augmented = max(exact_augmented, total + beta * mismatches)
            assignments += 1
    return structure_count, assignments, exact, exact_augmented


class IntegrationTests(unittest.TestCase):
    def test_normal_executable_and_both_cached_encoders(self):
        child = subprocess.run([sys.executable, "-B", "teacher_intent_experiment.py"], cwd=PROJECT,
                               text=True, encoding="utf-8", capture_output=True, timeout=60)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        row = next(line for line in child.stdout.splitlines() if line.startswith("VALIDATION_RESULT "))
        baseline = json.loads(row.partition(" ")[2])["core_pipeline"]
        for result in (baseline, verify_core(ENCODERS[1].identifier)):
            self.assertEqual(result["partition"], "train")
            self.assertEqual(result["evaluation_utterances"], 2)
            self.assertEqual(result["cache_rows"], 3579)
            self.assertEqual(result["gradient_parameters"], 297605)
            self.assertEqual(result["evaluation_levels"], ["joint", "oracle", "structure"])
            self.assertFalse(result["transformer_imported"])
            self.assertFalse(result["optimizer_invoked"])
            print("VALIDATION_RESULT " + json.dumps({"core_pipeline": result}))

    def test_exhaustive_g1_structures_and_all_canonical_label_assignments(self):
        # The best immediate leaf assignment can forgo a larger recursive margin at its parent.
        U = np.zeros((5, 2))
        U[0, 0] = 1.2
        model = RecursiveModel(Parameters(np.zeros((2, 4)), np.zeros(2), np.zeros(2), U,
                                          np.array([1., 0., -1., -2., -3.])), 0.5)
        cases = ((clauses_for("One."), 0, 1, 5),
                 (clauses_for("One", " two."), (0, 1), 1, 125),
                 (clauses_for("One", " two", " three."), ((0, 1), 2), 2, 6250),
                 (clauses_for("One.", " Two", " three."), (0, (1, 2)), 1, 3125))
        for index, (clauses, shape, expected_structures, expected_trees) in enumerate(cases):
            with self.subTest(case=index):
                embeddings = np.tile([1., 0.], (len(clauses), 1))
                gold = labeled_tree(clauses, shape)
                structures, trees, exact, exact_augmented = exhaustive_reference(model, clauses, embeddings, gold, 1.)
                self.assertEqual((structures, trees), (expected_structures, expected_trees))
                standard = decode_standard(model, clauses, embeddings)
                augmented = decode_loss_augmented(model, clauses, embeddings, gold, 1.)
                loss = structured_loss(gold, augmented.tree, 1.)
                score_standard = model.score_tree(standard.tree, embeddings).total
                score_augmented = model.score_tree(augmented.tree, embeddings).total + loss
                self.assertAlmostEqual(score_augmented, augmented.accumulated_score, delta=EXACT_ATOL)
                self.assertGreaterEqual(exact - score_standard, -EXACT_ATOL)
                self.assertGreaterEqual(exact_augmented - score_augmented, -EXACT_ATOL)
                if len(clauses) == 2:
                    self.assertAlmostEqual(exact_augmented - score_augmented, 0.4, delta=EXACT_ATOL)
                print("VALIDATION_RESULT " + json.dumps({"enumeration": {
                    "case": index, "clauses": len(clauses), "dimension": 2, "valid_structures": structures,
                    "labeled_trees": trees, "exact_global": exact, "greedy_global": score_standard,
                    "global_gap": max(0, exact - score_standard), "exact_augmented": exact_augmented,
                    "greedy_augmented": score_augmented, "augmented_gap": max(0, exact_augmented - score_augmented),
                    "absolute_tolerance": EXACT_ATOL,
                }}))

    def test_integrated_gradient_all_blocks_and_nonnegative_hinge(self):
        examples, theta = active_fixture(3)
        objective = StructuredObjective(examples, dimension=3)
        report = gradient_check(objective, theta, range(theta.size))
        self.assertEqual(report["coordinate_count"], theta.size)
        packed = Parameters.from_flat(theta, dimension=3).flatten()
        np.testing.assert_array_equal(theta, packed)
        active = objective.evaluate(packed)
        self.assertGreater(active.diagnostics.mean_hinge, 0)
        inactive, other = inactive_fixture()
        inactive_objective = StructuredObjective((inactive,), TrainingConfig(beta=.1), dimension=2)
        value = inactive_objective.evaluate(other)
        self.assertEqual(value.diagnostics.mean_hinge, 0)
        np.testing.assert_array_equal(value.gradient, inactive_objective.config.regularization * other)
        print("VALIDATION_RESULT " + json.dumps({"integrated_gradient": report}))


if __name__ == "__main__":
    unittest.main()
