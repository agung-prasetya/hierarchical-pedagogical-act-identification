"""T1 surrogate, analytical score gradients, and the O1 SciPy interface."""

from dataclasses import asdict, dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from clause_embeddings import DIMENSION, ENCODERS
from decoding import decode_loss_augmented, positive_beta, root_signature, structured_loss
from preprocessing import CANONICAL_LABELS, Clause, GoldNode
from recursive_model import Parameters, RecursiveModel, parameter_shapes


OPTIONS = {"maxiter": 100, "maxfun": 1000, "maxcor": 10, "maxls": 20, "ftol": 1e-6, "gtol": 1e-5}


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    beta: float = 1.0
    gamma: float = 0.5
    regularization: float = 0.0001
    seed: int = 42
    encoder: str = ENCODERS[0].identifier

    def __post_init__(self):
        for key in ("beta", "gamma", "regularization"):
            object.__setattr__(self, key, float(getattr(self, key)))
        positive_beta(self.beta)
        if not isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be finite and strictly positive")
        if not isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("L2 strength must be finite and nonnegative")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Initialization seed must be a nonnegative integer")
        if self.encoder not in {config.identifier for config in ENCODERS}:
            raise ValueError("Expected an approved E1 encoder")


@dataclass(frozen=True, slots=True)
class TrainingExample:
    clauses: tuple[Clause, ...]
    embeddings: np.ndarray
    gold: GoldNode


@dataclass(frozen=True, slots=True)
class Diagnostics:
    objective: float
    mean_hinge: float
    l2_penalty: float
    gradient_norm: float
    parameter_norm: float
    active_hinge_ratio: float


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    diagnostics: Diagnostics
    gradient: np.ndarray
    branches: tuple


def _add_tree_gradient(model, tree, embeddings, blocks, sign):
    """Accumulate a fixed-tree score derivative, recomputing child states per path."""
    theta = model.parameters
    offset = tree.start

    def representation(node):
        if not node.children:
            return embeddings[node.start - offset]
        left, right = node.children
        return model.compose(representation(left), representation(right))

    def backpropagate(node, h, incoming):
        with np.errstate(under="ignore"):
            label_adjoint = -sign * model.gamma * np.exp(model.log_probabilities(h))
        label_adjoint[CANONICAL_LABELS.index(node.label)] += sign * model.gamma
        blocks["U"] += np.outer(label_adjoint, h)
        blocks["a"] += label_adjoint
        if node.children:
            blocks["w"] += sign * h
            h_adjoint = incoming + theta.U.T @ label_adjoint + sign * theta.w
            activation_adjoint = h_adjoint * (1.0 - h * h)
            left, right = node.children
            left_h, right_h = representation(left), representation(right)
            blocks["W"] += np.outer(activation_adjoint, np.concatenate((left_h, right_h)))
            blocks["b"] += activation_adjoint
            child_adjoint = theta.W.T @ activation_adjoint
            backpropagate(left, left_h, child_adjoint[:theta.dimension])
            backpropagate(right, right_h, child_adjoint[theta.dimension:])

    backpropagate(tree, representation(tree), np.zeros(theta.dimension, dtype=np.float64))


class StructuredObjective:
    def __init__(self, examples, config=TrainingConfig(), *, dimension=DIMENSION):
        self.examples = tuple(examples)
        if not self.examples:
            raise ValueError("The full batch must contain at least one example")
        self.config = config
        self.shapes = parameter_shapes(dimension)
        self.dimension = dimension

    def evaluate(self, theta, *, trace=False):
        parameters = Parameters.from_flat(theta, dimension=self.dimension)
        model = RecursiveModel(parameters, self.config.gamma)
        blocks = {name: np.zeros(shape, dtype=np.float64) for name, shape in self.shapes}
        hinge_total, active, branches = 0.0, 0, []
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for example in self.examples:
                embeddings, gold = example.embeddings, example.gold
                prediction = decode_loss_augmented(model, example.clauses, embeddings, gold, self.config.beta)
                predicted_score = model.score_tree(prediction.tree, embeddings).total
                gold_score = model.score_tree(gold, embeddings).total
                loss = structured_loss(gold, prediction.tree, self.config.beta)
                violation = predicted_score + loss - gold_score
                if not isfinite(violation):
                    raise ValueError("Non-finite raw margin violation")
                if trace:
                    branches.append((root_signature(prediction.tree), violation, prediction.minimum_choice_gap))
                if violation > 0:
                    active += 1
                    hinge_total += violation
                    _add_tree_gradient(model, prediction.tree, embeddings, blocks, 1.0)
                    _add_tree_gradient(model, gold, embeddings, blocks, -1.0)
            flat = parameters.flatten()
            count = len(self.examples)
            mean_hinge = hinge_total / count
            squared_norm = float(flat @ flat)
            penalty = (self.config.regularization / 2) * squared_norm
            gradient = np.concatenate([blocks[name].ravel() for name, _ in self.shapes]) / count
            gradient += self.config.regularization * flat
            diagnostics = Diagnostics(mean_hinge + penalty, mean_hinge, penalty, float(np.linalg.norm(gradient)),
                                      squared_norm ** 0.5, active / count)
        if not np.isfinite(gradient).all() or not all(map(isfinite, asdict(diagnostics).values())):
            raise ValueError("Non-finite structured objective, gradient, or diagnostics")
        return ObjectiveResult(diagnostics, gradient, tuple(branches))


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    status: str
    optimizer_status: int | None
    message: str
    theta: np.ndarray | None
    duration_seconds: float
    evaluations: tuple[dict, ...]
    accepted_iterations: tuple[dict, ...]


def fit(objective: StructuredObjective, *, gradient_check_passed: bool, initial=None,
        on_evaluation=None, on_iteration=None):
    """Run the approved optimizer on a supplied batch after its gradient check passes."""
    started = perf_counter()
    evaluations, iterations = [], []

    def outcome(status, optimizer_status, message, theta=None):
        return TrainingOutcome(status, optimizer_status, message, theta, perf_counter() - started,
                               tuple(evaluations), tuple(iterations))

    if gradient_check_passed is not True:
        return outcome("blocked", None, "Gradient checking must pass before optimization")

    def evaluate(theta):
        index = len(evaluations) + 1
        try:
            result = objective.evaluate(theta)
        except (ValueError, FloatingPointError, OverflowError) as error:
            evaluations.append({"evaluation": index, "error": str(error)})
            if on_evaluation is not None:
                on_evaluation(evaluations[-1])
            raise
        evaluations.append({"evaluation": index, **asdict(result.diagnostics)})
        if on_evaluation is not None:
            on_evaluation(evaluations[-1])
        return result.diagnostics.objective, result.gradient

    def accepted(intermediate_result):
        iterations.append({"iteration": len(iterations) + 1, "evaluations_so_far": len(evaluations),
                           "objective": float(intermediate_result.fun)})
        if on_iteration is not None:
            on_iteration(iterations[-1], intermediate_result.x)

    try:
        theta = (Parameters.initialize(objective.config.seed, dimension=objective.dimension).flatten()
                 if initial is None else Parameters.from_flat(initial, dimension=objective.dimension).flatten())
        result = minimize(evaluate, theta, method="L-BFGS-B", jac=True, bounds=None, callback=accepted,
                          options=OPTIONS.copy())
        theta = Parameters.from_flat(result.x, dimension=objective.dimension).flatten()
    except (ValueError, FloatingPointError, OverflowError) as error:
        return outcome("failed", None, str(error))
    message = str(result.message)
    if result.success:
        status = "success"
    elif result.status == 1 or "LIMIT" in message.upper():
        status = "budget_limited"
    elif "ABNORMAL" in message.upper() or "LINE SEARCH" in message.upper():
        status = "line_search_failure"
    else:
        status = "failed"
    return outcome(status, int(result.status), message, theta)
