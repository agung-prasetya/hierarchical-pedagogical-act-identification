"""Comparison-only training and inference variants for the submission."""

from dataclasses import asdict
from math import isfinite

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import warnings

from decoding import (_choose, decode_standard, root_signature, structured_loss, subtree_signatures)
from evaluation import Evaluation
from experiment_plan import checksum
from preprocessing import CANONICAL_LABELS, GoldNode, is_merge_admissible, sentence_blocks, walk_nodes
from recursive_model import Parameters, RecursiveModel
from run_store import write_json
from structured_training import Diagnostics, ObjectiveResult, StructuredObjective, _add_tree_gradient

from evaluate_submission import B2_SETTINGS, leaf_data, leaf_metrics


def ablation_decode(model, example, method, beta=None):
    clauses, embeddings = example.clauses, example.embeddings
    blocks = ((0, len(clauses)),) if method == "A1" else sentence_blocks([c.text for c in clauses])
    augmented = beta is not None
    span_only = method == "A2"
    gold = set()
    if augmented:
        gold = {signature[:3] if span_only else signature
                for signature in subtree_signatures(example.gold).values()}

    def adjustment(signature):
        return beta if augmented and signature not in gold else 0.0

    frontier = []
    accumulated, gap = 0.0, float("inf")
    for clause, vector in zip(clauses, embeddings):
        start = clause.position
        choices = []
        for label, logp in zip(CANONICAL_LABELS, model.log_probabilities(vector)):
            key = (start, start + 1, label)
            score = model.gamma * float(logp) + adjustment(key) if augmented else float(logp)
            choices.append((score, label, key))
        (score, label, key), local_gap = _choose(choices)
        accumulated += score if augmented else model.gamma * score
        gap = min(gap, local_gap)
        frontier.append((GoldNode(start, clause.text, label, start, start + 1), vector, key))

    def merges():
        for index, (left, right) in enumerate(zip(frontier, frontier[1:])):
            lnode, lvec, lkey = left
            rnode, rvec, rkey = right
            if not is_merge_admissible(lnode.span, rnode.span, blocks):
                continue
            parent = model.candidate_parent(lvec, rvec)
            labels = CANONICAL_LABELS if augmented else (parent.predict_label(),)
            for label in labels:
                key = (lnode.start, rnode.end, label)
                if augmented and not span_only:
                    key += (lkey, rkey)
                yield parent.merge_score(label) + adjustment(key), index, label, parent.representation, key

    node_id = len(frontier)
    while len(frontier) > 1:
        (score, index, label, vector, key), local_gap = _choose(merges())
        left, right = (item[0] for item in frontier[index:index + 2])
        parent = GoldNode(node_id, left.text + right.text, label, left.start, right.end, (left, right))
        frontier[index:index + 2] = [(parent, vector, key)]
        accumulated += score
        gap = min(gap, local_gap)
        node_id += 1
    return frontier[0][0], accumulated, gap


def span_loss(gold, prediction, beta):
    gold_keys = {(*node.span, node.label) for node in walk_nodes(gold)}
    prediction_keys = {(*node.span, node.label) for node in walk_nodes(prediction)}
    return beta * len(prediction_keys - gold_keys)


class AblationObjective(StructuredObjective):
    def __init__(self, examples, config, method):
        super().__init__(examples, config)
        self.method = method

    def evaluate(self, theta, *, trace=False):
        parameters = Parameters.from_flat(theta, dimension=self.dimension)
        model = RecursiveModel(parameters, self.config.gamma)
        blocks = {name: np.zeros(shape, dtype=np.float64) for name, shape in self.shapes}
        total, active, branches = 0.0, 0, []
        loss_fn = span_loss if self.method == "A2" else structured_loss
        for example in self.examples:
            prediction, augmented_score, gap = ablation_decode(model, example, self.method, self.config.beta)
            embeddings, gold = example.embeddings, example.gold
            loss = loss_fn(gold, prediction, self.config.beta)
            combined = model.score_tree(prediction, embeddings).total + loss
            if not np.isclose(combined, augmented_score, rtol=0, atol=1e-10):
                raise ValueError("Greedy and global loss-augmented scores disagree")
            violation = combined - model.score_tree(gold, embeddings).total
            if not isfinite(violation):
                raise ValueError("Non-finite raw margin violation")
            if trace:
                branches.append((root_signature(prediction), violation, gap))
            if violation > 0:
                active += 1
                total += violation
                _add_tree_gradient(model, prediction, embeddings, blocks, 1.0)
                _add_tree_gradient(model, gold, embeddings, blocks, -1.0)

        flat = parameters.flatten()
        n = len(self.examples)
        mean_hinge = total / n
        penalty = (self.config.regularization / 2) * float(flat @ flat)
        gradient = np.concatenate([blocks[name].ravel() for name, _ in self.shapes]) / n
        gradient += self.config.regularization * flat
        diagnostics = Diagnostics(mean_hinge + penalty, mean_hinge, penalty, float(np.linalg.norm(gradient)),
                                  float(flat @ flat) ** 0.5, active / n)
        if not np.isfinite(gradient).all() or not all(map(isfinite, asdict(diagnostics).values())):
            raise ValueError("Non-finite ablation objective or gradient")
        return ObjectiveResult(diagnostics, gradient, tuple(branches))


def ablation_metrics(theta, job, batch, x, y):
    model = RecursiveModel(Parameters.from_flat(theta), job["configuration"]["gamma"])
    accumulator = Evaluation()
    for example in batch:
        predicted, _, _ = ablation_decode(model, example, "A1")
        oracle = {node.span: model.predict_label(vector)
                  for node, vector in model.iter_node_representations(example.gold, example.embeddings)}
        accumulator.add(example.gold, predicted, oracle)
    metrics = accumulator.report()
    metrics["leaf"] = leaf_metrics(y, [CANONICAL_LABELS.index(model.predict_label(row)) for row in x], len(batch))
    if metrics["leaf"]["macro_f1"] != metrics["oracle"]["leaf_macro_f1"]:
        raise ValueError("A1 leaf macro-F1 mismatch")
    return metrics


def span_vector(embeddings, span):
    return embeddings[span[0]:span[1]].mean(axis=0)


def actions(frontier, embeddings, blocks):
    for index, (left, right) in enumerate(zip(frontier, frontier[1:])):
        if is_merge_admissible(left, right, blocks):
            features = np.concatenate((span_vector(embeddings, left), span_vector(embeddings, right)))
            yield index, (left, right), features


def parser_data(train):
    x, y = [], []
    for example in train:
        gold_pairs = {tuple(child.span for child in node.children)
                      for node in walk_nodes(example.gold) if node.children}
        nodes = [(i, i + 1) for i in range(len(example.clauses))]
        blocks = sentence_blocks([clause.text for clause in example.clauses])
        while len(nodes) > 1:
            gold_actions = []
            for index, (left, right), features in actions(nodes, example.embeddings, blocks):
                positive = (left, right) in gold_pairs
                x.append(features)
                y.append(int(positive))
                if positive:
                    gold_actions.append((index, left, right))
            index, left, right = gold_actions[0]
            nodes[index:index + 2] = [(left[0], right[1])]
    return np.asarray(x), np.asarray(y)


def node_data(train):
    x, y = [], []
    for example in train:
        for node in walk_nodes(example.gold):
            x.append(span_vector(example.embeddings, node.span))
            y.append(CANONICAL_LABELS.index(node.label))
    return np.asarray(x), np.asarray(y)


def b3_tree(example, parser, classifier):
    embeddings = example.embeddings

    def label(span):
        return CANONICAL_LABELS[int(classifier.predict(span_vector(embeddings, span)[None, :])[0])]

    nodes = [GoldNode(i, clause.text, label((i, i + 1)), i, i + 1)
             for i, clause in enumerate(example.clauses)]
    next_id = len(nodes)
    blocks = sentence_blocks([clause.text for clause in example.clauses])
    while len(nodes) > 1:
        candidates = list(actions([node.span for node in nodes], embeddings, blocks))
        scores = parser.decision_function(np.asarray([item[2] for item in candidates]))
        index = candidates[int(np.argmax(scores))][0]
        left, right = nodes[index:index + 2]
        parent = GoldNode(next_id, left.text + right.text, label((left.start, right.end)),
                          left.start, right.end, (left, right))
        nodes[index:index + 2] = [parent]
        next_id += 1
    oracle = {node.span: label(node.span) for node in walk_nodes(example.gold)}
    return nodes[0], oracle


def run_two_stage(train, validation, output):
    x_parse, y_parse = parser_data(train)
    x_nodes, y_nodes = node_data(train)
    estimators = {}
    termination = {}
    for stage, x, y in (("parser", x_parse, y_parse), ("node_classifier", x_nodes, y_nodes)):
        estimator = LogisticRegression(**B2_SETTINGS)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(x, y)
        convergence = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
        termination[stage] = {"status": "convergence_warning" if convergence else "success",
                              "iterations": int(estimator.n_iter_[0]), "examples": len(y),
                              "class_counts": np.bincount(y).tolist(), "warnings": convergence}
        estimators[stage] = estimator
    parser, classifier = estimators["parser"], estimators["node_classifier"]
    write_json(output / "termination.json", termination)
    if any(row["status"] != "success" for row in termination.values()):
        write_json(output / "results.json", {"selected": None})
        return
    weights = output / "weights.npz"
    np.savez(weights, parser_coefficients=parser.coef_, parser_intercept=parser.intercept_,
             parser_classes=parser.classes_, classifier_coefficients=classifier.coef_,
             classifier_intercept=classifier.intercept_, classifier_classes=classifier.classes_)
    accumulator = Evaluation()
    for example in validation:
        tree, oracle = b3_tree(example, parser, classifier)
        accumulator.add(example.gold, tree, oracle)
    x, y = leaf_data(validation)
    metrics = accumulator.report()
    metrics["leaf"] = leaf_metrics(y, classifier.predict(x), len(validation))
    if metrics["leaf"]["macro_f1"] != metrics["oracle"]["leaf_macro_f1"]:
        raise ValueError("B3 leaf macro-F1 mismatch")
    write_json(output / "results.json", {"selected": {"iteration": None, "validation": metrics,
               "parameters_path": weights.name, "parameters_sha256": checksum(weights)},
               "validation_utterances": len(validation), "validation_leaves": len(y),
               "estimator_settings": B2_SETTINGS})
    print("B3 parser and node classifier converged", flush=True)
