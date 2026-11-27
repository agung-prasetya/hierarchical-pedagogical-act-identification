"""Float64 recursive composition and S1/S2 scores for fixed, labeled trees."""

from dataclasses import dataclass
from math import prod, sqrt

import numpy as np

from clause_embeddings import DIMENSION, DTYPE
from preprocessing import CANONICAL_LABELS, GoldNode


LABEL_COUNT = len(CANONICAL_LABELS)


def parameter_shapes(dimension):
    if type(dimension) is not int or dimension < 1:
        raise ValueError("Representation dimension must be a positive integer")
    return (("W", (dimension, 2 * dimension)), ("b", (dimension,)), ("w", (dimension,)),
            ("U", (LABEL_COUNT, dimension)), ("a", (LABEL_COUNT,)))


PARAMETER_SHAPES = parameter_shapes(DIMENSION)
PARAMETER_COUNT = sum(prod(shape) for _, shape in PARAMETER_SHAPES)
DEFAULT_SEED = 42


class ModelValidationError(ValueError):
    pass


def _float64(value, name):
    if np.iscomplexobj(value):
        raise ModelValidationError(f"{name} must be real")
    return np.asarray(value, dtype=DTYPE)


def _finite(value, name):
    if not np.isfinite(value).all():
        raise ModelValidationError(f"Non-finite {name}")
    return value


def _checked_array(value, shape, name):
    array = _float64(value, name)
    if array.shape != shape:
        raise ModelValidationError(f"{name} must have shape {shape}, got {array.shape}")
    return _finite(array, name)


@dataclass(frozen=True, slots=True)
class Parameters:
    W: np.ndarray
    b: np.ndarray
    w: np.ndarray
    U: np.ndarray
    a: np.ndarray

    def __post_init__(self):
        b = _float64(self.b, "parameter b")
        if b.ndim != 1 or not b.size:
            raise ModelValidationError("parameter b must have a nonempty vector shape")
        for name, shape in parameter_shapes(b.size):
            array = _checked_array(getattr(self, name), shape, f"parameter {name}").copy(order="C")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def initialize(cls, seed: int = DEFAULT_SEED, *, dimension: int = DIMENSION):
        parameter_shapes(dimension)
        rng = np.random.default_rng(seed)

        def xavier_uniform(fan_out, fan_in):
            bound = sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-bound, bound, size=(fan_out, fan_in))

        return cls(xavier_uniform(dimension, 2 * dimension), np.zeros(dimension, dtype=DTYPE),
                   rng.normal(0.0, 0.01, size=dimension), xavier_uniform(LABEL_COUNT, dimension),
                   np.zeros(LABEL_COUNT, dtype=DTYPE))

    @property
    def dimension(self):
        return self.b.size

    def flatten(self):
        """Pack W, b, w, U, a in C order into an independent float64 vector."""
        return np.concatenate([getattr(self, name).ravel() for name, _ in parameter_shapes(self.dimension)])

    @classmethod
    def from_flat(cls, theta, *, dimension: int = DIMENSION):
        shapes = parameter_shapes(dimension)
        vector = _checked_array(theta, (sum(prod(shape) for _, shape in shapes),), "flat parameters")
        arrays = {}
        offset = 0
        for name, shape in shapes:
            end = offset + prod(shape)
            arrays[name] = vector[offset:end].reshape(shape)
            offset = end
        return cls(**arrays)


def log_softmax(logits):
    values = _checked_array(logits, (LABEL_COUNT,), "classification logits")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        shifted = values - np.max(values)
        log_probs = shifted - np.log(np.exp(shifted).sum())
    return _finite(log_probs, "label log-probabilities")


def _label_index(label):
    try:
        return CANONICAL_LABELS.index(label)
    except ValueError as error:
        raise ModelValidationError(f"Expected a canonical label, got {label!r}") from error


def _best_label(log_probs):
    # NumPy returns the first maximum, which is the canonical label order.
    return CANONICAL_LABELS[int(np.argmax(log_probs))]


def _combined_score(structural, label, gamma):
    return _finite(float(structural) + gamma * float(label), "model score")


@dataclass(frozen=True, slots=True)
class ParentScores:
    representation: np.ndarray
    log_probabilities: np.ndarray
    structural_score: float
    gamma: float

    def predict_label(self):
        return _best_label(self.log_probabilities)

    def merge_score(self, label: str):
        """Return the S2 score for the supplied label on this parent."""
        return _combined_score(self.structural_score, self.log_probabilities[_label_index(label)], self.gamma)


@dataclass(frozen=True, slots=True)
class TreeScore:
    structural_terms: tuple[float, ...]
    label_terms: tuple[float, ...]
    total: float


@dataclass(frozen=True, slots=True)
class RecursiveModel:
    parameters: Parameters
    gamma: float

    def __post_init__(self):
        gamma = float(self.gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ModelValidationError("gamma must be finite and strictly positive")
        object.__setattr__(self, "gamma", gamma)

    def compose(self, left, right):
        shape = (self.parameters.dimension,)
        left = _checked_array(left, shape, "left representation")
        right = _checked_array(right, shape, "right representation")
        with np.errstate(over="ignore", invalid="ignore"):
            activation = self.parameters.W @ np.concatenate((left, right)) + self.parameters.b
        return np.tanh(_finite(activation, "parent pre-activation"))

    def log_probabilities(self, representation):
        h = _checked_array(representation, (self.parameters.dimension,), "node representation")
        with np.errstate(over="ignore", invalid="ignore"):
            logits = self.parameters.U @ h + self.parameters.a
        return log_softmax(logits)

    def probabilities(self, representation):
        with np.errstate(under="ignore"):
            return np.exp(self.log_probabilities(representation))

    def predict_label(self, representation):
        return _best_label(self.log_probabilities(representation))

    def label_score(self, representation, label: str):
        return float(self.log_probabilities(representation)[_label_index(label)])

    def structural_score(self, representation):
        h = _checked_array(representation, (self.parameters.dimension,), "node representation")
        with np.errstate(over="ignore", invalid="ignore"):
            score = self.parameters.w @ h
        return float(_finite(score, "structural score"))

    def candidate_parent(self, left, right):
        """Score one pair's parent independently of search and G1 admissibility."""
        parent = self.compose(left, right)
        return ParentScores(parent, self.log_probabilities(parent), self.structural_score(parent), self.gamma)

    def iter_node_representations(self, root: GoldNode, leaf_embeddings):
        """Yield postorder representations, retaining only the active recursion path."""
        dimension = self.parameters.dimension
        leaves = _float64(leaf_embeddings, "leaf embeddings")
        if leaves.ndim != 2 or leaves.shape[1] != dimension or not len(leaves):
            raise ModelValidationError(f"Leaf embeddings must have shape (N, {dimension}) with N >= 1")
        _finite(leaves, "leaf embeddings")
        if root.start < 0 or root.end - root.start != len(leaves):
            raise ModelValidationError("Tree span must cover exactly the supplied leaf embeddings")

        def visit(node):
            if not (type(node.start) is int and type(node.end) is int
                    and root.start <= node.start < node.end <= root.end):
                raise ModelValidationError(f"Invalid span for node {node.node_id}")
            if not node.children:
                if node.end != node.start + 1:
                    raise ModelValidationError(f"Leaf {node.node_id} must cover one clause")
                h = leaves[node.start - root.start]
            else:
                if len(node.children) != 2:
                    raise ModelValidationError(f"Internal node {node.node_id} must have two children")
                left, right = node.children
                if not (node.start == left.start < left.end == right.start < right.end == node.end):
                    raise ModelValidationError(f"Children must be ordered and adjacent at node {node.node_id}")
                h_left = yield from visit(left)
                h_right = yield from visit(right)
                h = self.compose(h_left, h_right)
            yield node, h
            return h

        yield from visit(root)

    def node_representations(self, root: GoldNode, leaf_embeddings):
        """Collect representations for callers that explicitly need every node."""
        return tuple(self.iter_node_representations(root, leaf_embeddings))

    def score_tree(self, root: GoldNode, leaf_embeddings):
        """Compute S1 terms in postorder with each node's supplied canonical label."""
        structural, labels = [], []
        for node, h in self.iter_node_representations(root, leaf_embeddings):
            if node.children:
                structural.append(self.structural_score(h))
            labels.append(self.label_score(h, node.label))
        return TreeScore(tuple(structural), tuple(labels), _combined_score(sum(structural), sum(labels), self.gamma))
