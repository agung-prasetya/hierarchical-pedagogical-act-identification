"""G1 greedy decoding and the position-anchored L1 structured loss."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from preprocessing import CANONICAL_LABELS, GoldNode, is_merge_admissible, sentence_blocks, validate_tree, walk_nodes


def subtree_signatures(root):
    signatures = {}

    def visit(node):
        if node.label not in CANONICAL_LABELS or node.start < 0 or node.start >= node.end:
            raise ValueError(f"Invalid labeled span {node.span}: {node.label!r}")
        signature = (*node.span, node.label)
        if node.children:
            left, right = node.children
            if not (node.start == left.start < left.end == right.start < right.end == node.end):
                raise ValueError("Subtree children must be ordered, adjacent, and cover their parent")
            signature += (visit(left), visit(right))
        elif node.end != node.start + 1:
            raise ValueError("A leaf must cover exactly one clause")
        signatures[node.span] = signature
        return signature

    visit(root)
    return signatures


def root_signature(root):
    return subtree_signatures(root)[root.span]


def positive_beta(beta):
    beta = float(beta)
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and strictly positive")
    return beta


def structured_loss(gold, candidate, beta):
    beta = positive_beta(beta)
    if gold.span != candidate.span:
        raise ValueError("The gold and candidate trees must cover the same clauses")
    reference = set(subtree_signatures(gold).values())
    score = beta * sum(signature not in reference for signature in subtree_signatures(candidate).values())
    if not isfinite(score):
        raise ValueError("Non-finite structured loss")
    return score


@dataclass(frozen=True, slots=True)
class DecodingResult:
    tree: GoldNode
    accumulated_score: float
    minimum_choice_gap: float


@dataclass(slots=True)
class _FrontierNode:
    node: GoldNode
    representation: np.ndarray
    signature: tuple | None


def _choose(options):
    best = None
    second = -float("inf")
    for option in options:
        score = option[0]
        if not isfinite(score):
            raise ValueError("Non-finite greedy candidate score")
        if best is None or score > best[0]:
            if best is not None:
                second = best[0]
            best = option
        else:
            second = max(second, score)
    if best is None:
        raise ValueError("No admissible G1 merge for a nonterminal frontier")
    return best, best[0] - second


def _decode(model, clauses, embeddings, blocks, gold_signatures=None, beta=0.0):
    matrix = np.asarray(embeddings)
    if (matrix.dtype != np.float64 or matrix.shape != (len(clauses), model.parameters.b.size)
            or any(clause.position != index for index, clause in enumerate(clauses))):
        raise ValueError("Expected ordered clause positions and one float64 embedding row per clause")

    def signature_and_margin(span, label, children=()):
        if gold_signatures is None:
            return None, 0.0
        signature = (*span, label, *children)
        return signature, beta if signature not in gold_signatures else 0.0

    frontier, score, gap = [], 0.0, float("inf")
    for clause, h in zip(clauses, matrix):
        start, end = clause.position, clause.position + 1
        log_probs = model.log_probabilities(h)
        choices = []
        for label, logp in zip(CANONICAL_LABELS, log_probs):
            signature, margin = signature_and_margin((start, end), label)
            ranked_score = float(logp) if gold_signatures is None else model.gamma * float(logp) + margin
            choices.append((ranked_score, label, signature))
        (increment, label, signature), choice_gap = _choose(choices)
        score += model.gamma * increment if gold_signatures is None else increment
        gap = min(gap, choice_gap)
        frontier.append(_FrontierNode(GoldNode(start, clause.text, label, start, end), h, signature))

    def merges():
        for index, (left, right) in enumerate(zip(frontier, frontier[1:])):
            if not is_merge_admissible(left.node.span, right.node.span, blocks):
                continue
            parent = model.candidate_parent(left.representation, right.representation)
            labels = (parent.predict_label(),) if gold_signatures is None else CANONICAL_LABELS
            for label in labels:
                signature, margin = signature_and_margin(
                    (left.node.start, right.node.end), label, (left.signature, right.signature),
                )
                yield parent.merge_score(label) + margin, index, label, parent.representation, signature

    next_id = len(frontier)
    while len(frontier) > 1:
        (increment, index, label, h, signature), choice_gap = _choose(merges())
        left, right = (item.node for item in frontier[index:index + 2])
        node = GoldNode(next_id, left.text + right.text, label, left.start, right.end, (left, right))
        frontier[index:index + 2] = [_FrontierNode(node, h, signature)]
        score += increment
        gap = min(gap, choice_gap)
        next_id += 1
    if not isfinite(score):
        raise ValueError("Non-finite accumulated greedy score")
    return DecodingResult(frontier[0].node, score, gap)


def decode_standard(model, clauses, embeddings):
    blocks = sentence_blocks([clause.text for clause in clauses])
    return _decode(model, clauses, embeddings, blocks)


def decode_loss_augmented(model, clauses, embeddings, gold, beta):
    beta = positive_beta(beta)
    blocks = sentence_blocks([clause.text for clause in clauses])
    validate_tree(gold, clauses)
    for node in walk_nodes(gold):
        if node.children and not is_merge_admissible(*(child.span for child in node.children), blocks):
            raise ValueError(f"Gold node {node.node_id} violates G1")
    return _decode(model, clauses, embeddings, blocks, set(subtree_signatures(gold).values()), beta)
