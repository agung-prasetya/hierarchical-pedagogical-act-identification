# Experiment 12 — Pedagogical Act Identification as Discriminative Parsing

Version: 1.0 (core proposed-model specification)

## 1. Authority and scope

- Workspace: `tutor_utterance/experiments/experiment12/`.
- Authoritative research specification: `manuscript/draft-paper-en-v4.docx`, Sections I–IV.A, especially III.A–III.E. These sections are locked by the researcher.
- Experiment 11 is preliminary evidence and a source of reusable engineering components, not the methodological authority. Do not modify `experiment11` or overwrite its outputs.
- This document distinguishes **REQUIRED** manuscript commitments from **PROPOSED** implementation choices, **RESOLVED** researcher decisions, and **OPEN** research decisions. Proposed choices are not approved merely because they appear here.
- If the manuscript and code conflict, report the discrepancy and align the implementation to the manuscript after resolving any ambiguity with the researcher. Do not revise the manuscript, silently substitute an objective, or add methods solely to improve metrics.
- Implementation and training require explicit researcher authorization under Section 9.

## 2. Pedagogical act categories (III.A) — REQUIRED

The construct is allocation of mathematical responsibility, adapted from Ellis et al.'s Teacher Moves for Supporting Student Reasoning (TMSSR) framework. The categories below are the study's operationalization, not the original TMSSR categories.

| Canonical label | Meaning | Legacy dataset label |
|---|---|---|
| SE | Student-Exclusive: the student is positioned to carry out mathematical activity without direct mathematical assistance from the teacher within the unit. | Student-Exclusive |
| TSS | Teacher-Supported Student: the student is positioned to carry out mathematical activity with teacher guidance or assistance. | Student-Led with Teacher Support |
| TE | Teacher-Exclusive: the teacher carries out mathematical activity; the student is primarily a recipient of information. | Teacher-Exclusive |
| NM | Non-Mathematical: a pedagogical act that does not directly involve mathematical activity. | Non-Mathematical-Thinking-Related |
| NULL | No target pedagogical act is independently realized at this node. | unlabeled |

There are four pedagogical act categories and five node labels. NULL is a valid structural label, not missing annotation. A NULL child may contribute to a non-NULL parent. Each node has exactly one label. The target is responsibility expressed by a linguistic unit, not the teacher's private intent or measured student behavior.

Use canonical labels in new code, predictions, tables, plots and reports. Preserve the class order SE, TSS, TE, NM, NULL. Map the five legacy labels one-to-one at ingestion without changing the source annotation file. Unknown or composite labels must be reported, not silently mapped to NULL or dropped.

## 3. Data and tree representation (III.B–III.C, IV.A) — REQUIRED

Input: an ordered sequence of presegmented clauses, represented by vectors:

```text
x = (c_1, c_2, ..., c_N), N >= 1
```

Output: a labeled ordered full binary tree over these same clauses. Leaves represent individual clauses; internal nodes represent compositions of adjacent units; the root covers the whole utterance. Every node, including leaves and root, has one canonical label. For N clauses, there are N leaves, N-1 internal nodes, and 2N-1 total nodes. A one-clause tree consists of one labeled leaf/root.

Use recursive bottom-up composition, preserving clause order. A node covers a contiguous interval of the input; its children must be adjacent and non-overlapping. Use half-open clause indices `[start,end)` as a proposed engineering convention. Do not infer a new clause segmentation or use gold internal structure or labels during prediction.

**RESOLVED G1 — Sentence-constrained greedy bottom-up parsing**

Use the researcher-approved admissibility rules for both standard decoding and loss-augmented decoding.

1. Merge only adjacent nodes.
2. Preserve the original clause order in every merge.
3. Derive sentence blocks from the ordered input clauses. A period, question mark, or exclamation mark at the end of a clause, ignoring trailing whitespace, closes the current block. The end of the input closes any remaining block.
4. Allow a merge of two adjacent nodes contained within the same sentence block.
5. Allow a cross-sentence merge only when each candidate node covers one or more complete consecutive sentence blocks.
6. Derive sentence boundaries solely from the input clauses. Determine admissibility from those boundaries and the candidate spans. Gold tree structure and node labels do not enter either operation.
7. The constraints must permit construction of a complete ordered full binary tree for every nonempty input. Adjacent merges can complete each block, and adjacent complete blocks or groups of blocks can then be merged to form the root.
8. Check every gold tree for compatibility using the same boundaries and admissibility rules. Report any violating merge with its utterance ID, node ID and child spans. Preserve annotations and keep the constraints in force when reporting violations.

Punctuation-based sentence segmentation is a heuristic. It approximates sentence boundaries and does not provide a complete grammatical analysis.

### Dataset and split

Source: `dataset_with_tree.jsonl`, a subset of MathDial re-annotated by two mathematics education lecturers. The manuscript reports Cohen's kappa = 0.78 for combined structure and label agreement; the exact calculation procedure is not available in the experiment files and must not be reconstructed from the final annotations alone.

Observed counts in the supplied source JSONL:

| Quantity | Count |
|---|---:|
| Utterances | 1859 |
| Single-clause utterances | 765 |
| Multi-clause utterances | 1094 |
| Leaf nodes | 4029 |
| Internal nodes | 2170 |
| Total nodes | 6199 |
| Non-NULL internal nodes | 969 |

Use the deterministic group-based random split at approximately 70:10:20 (train/validation/test). Group exact normalized utterance text after lowercasing, stripping, and normalizing whitespace. Preserve the existing two-stage GroupShuffleSplit procedure. Hold out test groups with test_size=0.20 and split seed 42, then hold out validation groups from the remainder with test_size=0.125 and derived seed 43. Record exact split IDs and dataset checksums, report counts by split, and verify zero normalized-text overlap. Audit dialogue- and problem-level overlap when metadata is available. Section 6 governs historical test-set disclosure and evaluation.

**RESOLVED D1 — Annotation correction**

The researcher approved the canonical label `NULL` for leaf node ID 1969 in utterance ID 1966. The clause text is "Sandy will be 36 in two years time." The original label is `Teacher-Exclusive | Non-Mathematical-Thinking-Related`. The clause provides contextual information for a subsequent mathematical activity without independently realizing a target pedagogical act.

Preserve `dataset_with_tree.jsonl` as the original annotation source. Apply the approved correction during the data preprocessing implementation stage and report the resulting label counts.

## 4. Structured prediction (III.D) — REQUIRED

Let T(x) denote the set of valid labeled ordered full binary trees over x, and L = {SE, TSS, TE, NM, NULL}. The ideal prediction is:

```text
f_theta(x) = argmax_{y_hat in T(x)} g(theta, x, y_hat)
```

The scoring function g measures compatibility between an input and a candidate labeled tree. For training pairs (x_i, y_i), i = 1,...,M, the desired margin is:

```text
g(theta, x_i, y_i) >= g(theta, x_i, y_hat) + Delta(y_i, y_hat)
```

for every candidate y_hat in T(x_i). The inequality is a learning target, not a guarantee that training will satisfy every constraint.

### Structured loss

```text
Delta(y_i, y_hat) = beta * sum_{v in V(y_hat)}
                            1[s(v, y_hat) not in S(y_i)]
beta > 0
```

V contains all candidate nodes; s denotes the labeled subtree rooted at v; S is the set of ground-truth labeled subtrees. The manuscript uses labeled subtree mismatches, not only internal-node span-label mismatches. The same beta must scale the loss in both the training objective and any loss-augmented search calculation. Do not introduce a second independently scaled margin without approval.

**RESOLVED L1 — Recursive labeled subtree matching**

Use position-anchored recursive signatures for the structured loss in Section III.D.

- The leaf signature is `(start, end, label)`.
- The internal signature is `(start, end, label, left_signature, right_signature)`.
- Two labeled subtrees match if and only if their complete signatures are identical, including their ordered children where applicable.

Compute the loss by counting each candidate node whose signature is absent from the set of gold subtree signatures. Include leaves, internal nodes, and the root. Count a single-clause leaf/root once. Multiply the count by the same positive `beta` in loss-augmented decoding and objective computation. Preserve the manuscript equation without length normalization or class-specific weighting. The training objective has no separate cross-entropy term.

A descendant label or structure mismatch propagates to ancestor subtree signatures. This makes the loss sensitive to hierarchical errors and utterance length. Labeled-span loss is reserved for the planned A2 ablation in Section 6. The primary training objective uses recursive labeled subtree matching.

### Training objective

```text
J(theta) = (1/M) * sum_i [
    max_{y_hat in T(x_i)} (g(theta, x_i, y_hat) + Delta(y_i, y_hat))
    - g(theta, x_i, y_i)
] + (lambda/2) * ||theta||_2^2
```

Learn theta by minimizing J. With exact maximization, the hinge term is nonnegative because the gold tree is a feasible candidate and Delta(y_i,y_i)=0. For training, use the approved T1 approximation and clip the candidate score difference at zero.

No separate cross-entropy, class-balanced loss, auxiliary objective, or unrelated regularizer is included in the locked formulation. Do not copy these additions from experiment11. Classification log-probabilities may be part of g; they are not a separate cross-entropy objective.

## 5. Recursive model and joint optimization (III.E)

**REQUIRED:** Shared recursive representations support both merging and classification. A composition function produces a parent representation from two adjacent nodes; a merging score ranks admissible pairs; a softmax function produces probabilities over all five labels. Jointly optimize the parameters of the composition, scoring and classification functions with the structured objective. Use L-BFGS with the appropriate gradient/subgradient computation. The manuscript does not specify all architectural formulas.

**RESOLVED S1 — Shared recursive model and global scoring**

For a leaf at clause `i`, use its clause embedding `c_i`. For an internal node, compose the ordered child representations with the same parameters `W` and `b` at every node. The classifier uses canonical label order `SE, TSS, TE, NM, NULL`. Compute label scores with numerically stable log-softmax.

```text
h_v = c_i                                  (leaf at clause i)
h_v = tanh(W [h_L; h_R] + b)                (internal node)
p(l | h_v) = softmax(U h_v + a)[l]
label_score(v) = log p(l_v | h_v)

g(theta, x, y) = sum_{v internal in y} w^T h_v
               + gamma * sum_{v in V(y)} log p(l_v | h_v)

theta = {W, b, w, U, a}
gamma > 0
```

Structural terms apply only to internal nodes. Label terms apply to every node, including leaves and the root. Gold scoring uses the annotated canonical label at each node, even when another label has the highest predicted probability.

Optimize `theta` jointly with the structured hinge objective and L2 regularization from Section 4. The objective has no auxiliary cross-entropy term. Keep `gamma` strictly positive and distinct from the regularization coefficient `lambda` and structured loss coefficient `beta`. O1 defines the initial value, candidate values, and search stage for `gamma`. Use the validation ranking in Section 6.

**RESOLVED E1 — Frozen Sentence Transformer clause embeddings**

Use `sentence-transformers/all-MiniLM-L6-v2` for the initial baseline and `sentence-transformers/all-MiniLM-L12-v2` as a comparative encoder. Both produce 384-dimensional embeddings. Keep all pretrained encoder parameters frozen, run the encoder in evaluation mode, and disable gradient computation during encoding. Comparative performance is an empirical question. Use validation for selection and reserve test results for final evaluation.

Encode each pre-segmented clause independently. Pass its original text, capitalization, and punctuation directly to the encoder. Apply no additional lowercasing, stemming, stopword removal, or punctuation removal. Independent clause encoding excludes previous dialogue turns and uses neither gold labels nor gold tree structure. Retain the original text for G1 sentence-boundary detection.

Detect nonfinite and zero-norm vectors before normalization. L2-normalize the clause embeddings and convert them to `float64` for recursive computation and optimization. Use the normalized vectors directly as leaf representations. Keep the composition dimension at 384 and use the S1 internal node representations without further normalization.

Cache frozen embeddings for reuse during L-BFGS optimization. Key each cache entry by encoder identifier, model revision, exact original clause text, and normalization configuration. Keep every clause occurrence at its original position even when identical texts share a cached vector. Record the encoder identifier, model revision, embedding dimension, software versions, and encoding configuration for each run.

### Greedy prediction — REQUIRED at the procedural level

Initialize one node per clause, assign labels, repeatedly evaluate admissible adjacent pairs, choose the highest-scoring merge, replace the pair by its parent, and continue until a single labeled tree remains. Resolve ties deterministically and report the rule. A greedy result is not guaranteed to maximize g globally.

**RESOLVED S2 — Local merging score for standard decoding**

Assign each leaf its highest-probability label. For each admissible adjacent pair under G1, compute the candidate parent representation `h_p` using S1 and choose its label `l_p` by argmax over all five label probabilities. Use the earliest canonical label in the event of a tie.

```text
m(h_L, h_R) = w^T h_p + gamma * log p(l_p | h_p)
```

Choose the admissible pair with the highest local merging score, taking the leftmost pair for equal scores. Replace it with its labeled parent while preserving the representations and labels of the previously constructed child nodes.

The local merging score is the incremental global score contributed by the new parent. It adds the parent's structural and label terms while the child subtree scores stay fixed. Greedy decoding can miss the global maximum of `g`. T1 governs label selection for loss-augmented decoding.

**RESOLVED T1 — Loss-augmented greedy training inference**

Use loss-augmented greedy bottom-up decoding to select training candidates. Use standard greedy decoding under S2 for end-to-end prediction during validation, testing, and inference. Standard decoding requires no gold tree structure or labels.

1. Use the same merge admissibility rules as G1. Derive the sentence boundaries exclusively from the input clauses.
2. For each leaf, evaluate all five canonical labels using `augmented_leaf_score = gamma * log p(label | h_leaf) + beta * subtree_mismatch`. Select the highest-scoring label, breaking ties by canonical label order.
3. For each admissible adjacent pair, compute the parent representation `h_p` using the shared S1 composition function. Evaluate all five parent labels using `augmented_merge_score = w^T h_p + gamma * log p(label | h_p) + beta * subtree_mismatch`.
4. In both formulas, `subtree_mismatch` is 1 if the completed subtree's recursive L1 signature is absent from the gold signature set and 0 otherwise. Build each candidate parent signature using the previously selected child signatures.
5. Jointly choose the pair and parent label with the highest augmented merging score. Evaluate the augmented scores before selecting a label. On equal scores, prefer the leftmost pair, then the earliest canonical label.
6. Preserve the selected child representations and labels as each pair is replaced by its parent. Continue until a complete ordered full binary tree remains. Greedy label and merge decisions are irreversible.

For each training example, score the selected candidate `y_hat_i` and the annotated gold tree `y_i` using S1, and compute the structured loss using L1.

```text
hinge_i = max(0, g(theta, x_i, y_hat_i) + Delta(y_i, y_hat_i)
                 - g(theta, x_i, y_i))
J_approx(theta) = (1/M) * sum_i hinge_i + (lambda/2) * ||theta||_2^2
```

Use the same `beta` and `gamma` in decoding and objective computation. Average over training examples and add the manuscript's L2 term. The objective adds no auxiliary cross-entropy, class-specific loss weights, or length normalization. O1 defines the initial hyperparameter values and staged search.

Loss-augmented greedy decoding approximates global loss-augmented maximization. Clipping at zero is equivalent to including the gold tree as a comparison candidate because its structured loss against itself is zero. A zero approximate hinge does not establish global margin satisfaction.

Compute gradients for the selected surrogate branch while holding the discrete tree and label choices fixed. On the positive hinge branch, differentiate the selected candidate score minus the gold score. On the inactive branch the hinge contributes zero gradient. Include the L2 gradient. Claims about inference and training are limited to this greedy approximation and surrogate objective, with no claim of exact global inference or globally optimal training.

**RESOLVED O1 — Full-batch joint optimization**

**Objective and gradient**

Optimize `theta = {W, b, w, U, a}` jointly with the approximate structured hinge objective and L2 regularization approved in T1. Use `float64` arithmetic. At every objective evaluation, recompute loss-augmented decoding for all training examples with the current parameters. Compute analytical gradients on the selected surrogate branch with the discrete decoding decisions held fixed.

For each strictly positive margin violation, take the predicted tree score gradient minus the gold tree score gradient. For a non-positive margin violation, the hinge gradient is zero. Average hinge losses and gradients over all training examples. Apply the L2 penalty and its gradient to all trainable parameters. Keep the encoder frozen and exclude it from gradient propagation. Use no auxiliary cross-entropy, class-specific weighting, or additional loss terms.

**Parameter initialization**

At the E1 composition dimension of 384 with five labels, the model has 297,605 trainable parameters. Use initialization seed 42 for the baseline and selection runs.

| Parameter | Shape | Initialization |
|---|---|---|
| `W` | `(384, 768)` | Xavier uniform |
| `b` | `(384,)` | Zeros |
| `w` | `(384,)` | Normal, mean 0 and standard deviation 0.01 |
| `U` | `(5, 384)` | Xavier uniform |
| `a` | `(5,)` | Zeros |

**Optimizer configuration**

Use `scipy.optimize.minimize` with the analytical Jacobian and no parameter bounds.

```text
method = "L-BFGS-B"
jac = True
bounds = None
maxiter = 100
maxfun = 1000
maxcor = 10
maxls = 20
ftol = 1e-6
gtol = 1e-5
```

Pass the stopping and memory settings as optimizer options. Each objective and gradient evaluation uses the full training batch.

**Staged hyperparameter selection**

The initial baseline uses `beta = 1.0`, `gamma = 0.5`, `lambda = 0.0001`, and `sentence-transformers/all-MiniLM-L6-v2`.

| Hyperparameter | Approved candidate values |
|---|---|
| `beta` | `0.5, 1.0, 2.0` |
| `gamma` | `0.25, 0.5, 1.0` |
| `lambda` | `0.00001, 0.0001, 0.001` |

1. Run the initial baseline.
2. Search `beta` while holding `gamma` and `lambda` at their baseline values.
3. Search `gamma` using the selected `beta` and baseline `lambda`.
4. Search `lambda` using the selected `beta` and `gamma`.
5. Compare the E1 L6-v2 and L12-v2 encoders using the same selected hyperparameters.

Reuse identical completed configurations when applicable. Select configurations exclusively on validation data. Apply the approved ranking in Section 6. Staged search does not guarantee the optimal hyperparameter combination.

**Reproducibility**

Use initialization seed 42 for preliminary experiments and hyperparameter selection. Repeat the selected configuration for initialization seeds 42, 123, and 2026. Preserve the same data split across runs with test-partition seed 42 and validation-partition seed 43. Report the mean and sample standard deviation across the three runs. Never select an initialization seed based on test performance.

**Optimization diagnostics**

Record the total objective, mean structured hinge loss, L2 penalty, gradient norm, parameter norm, and active hinge ratio (fraction of examples with strictly positive hinge). Record the accepted optimizer iteration count, objective function evaluation count, optimizer status and termination message, and training duration. Distinguish objective evaluations, including line-search evaluations, from accepted optimizer iterations.

**Failure handling**

- On successful termination, save and evaluate the model.
- When the iteration or function evaluation limit is reached, identify the trial as budget-limited.
- Flag abnormal line-search termination for investigation.
- Terminate the run and record a failure if the objective or any gradient value is non-finite.
- Block subsequent training when gradient checking fails.

Keep failed trials in the run record and report their outcomes. Do not silently alter optimizer settings or omit failed trials.

L-BFGS-B is applied to a potentially non-smooth and discontinuous approximate objective. Optimizer termination and decreasing objective values do not establish global optimality or exact margin satisfaction.

## 6. Evaluation protocol — RESOLVED

For the core model, use standard decoding under S2 and G1 to produce the predicted trees for Levels 1 and 3 from the pre-segmented input clauses. The decoder does not receive gold structures or labels. Compare predictions to the gold trees after decoding. Level 2 uses gold structure as an oracle for a separate classification evaluation.

### Level 1 — Structural evaluation

Represent an internal node by its unlabeled span `(start, end)`. Report:

- Micro internal-span precision, recall, and F1 including the root over utterances with at least two clauses.
- Micro internal-span precision, recall, and F1 after excluding the root over utterances with at least three clauses.
- Structural exact match, defined by equality of the predicted and gold internal-span sets, separately for utterances with at least two clauses and with at least three clauses.

### Level 2 — Oracle-structure classification

Compose representations on the gold tree using S1 and classify each node over all five labels. Gold labels are used only to score the predictions.

- Report node classification accuracy and per-class precision, recall, F1, and gold support.
- Report macro F1 over all five labels and macro F1 over `SE, TSS, TE, NM`.
- Report both macro averages separately for leaves and internal nodes.
- Report a five-class confusion matrix with gold labels on rows and predictions on columns in canonical order.

Compute all per-class counts from the full five-class predictions for the relevant node subset. For four-class macro F1, omit `NULL` only from the average. A `NULL` prediction for a gold act contributes a false negative for the act, and an act prediction on a gold `NULL` node contributes a false positive for the predicted act.

### Level 3 — End-to-end joint evaluation

Represent each labeled node by `(start, end, label)`. Compare predicted and gold span sets within each utterance.

- Report all-node labeled-span micro precision, recall, and F1 including `NULL`.
- Report all-node non-`NULL` labeled-span micro precision, recall, and F1. All-node non-`NULL` labeled-span micro F1 is the primary evaluation and selection metric.
- Report leaf non-`NULL` and internal non-`NULL` labeled-span micro F1 separately.
- Report all-node labeled-span precision, recall, and F1 for each of the five canonical classes.
- Report strict labeled-tree exact match for all utterances and separately for utterances with at least two clauses. Compare the complete recursive root signatures as defined in L1, including the single-clause leaf/root when eligible.

For each filtered span metric, apply the same node and label filters independently to the predicted and gold sets before matching. An unmatched predicted span contributes a false positive and an unmatched gold span contributes a false negative. A wrong label on the correct span is a false positive for the prediction and a false negative for the gold when both are in scope. Pool counts across utterances only after each utterance's matching. Identical spans from different utterances cannot match one another.

### Denominators and unavailable metrics

For all reported metrics, provide the denominator and eligible sample count. Report eligible utterance counts and, where applicable, the gold node support or predicted and gold span counts. For micro span metrics, sum utterance-level true positives (`TP`), false positives (`FP`), and false negatives (`FN`) before computing precision `TP / (TP + FP)`, recall `TP / (TP + FN)`, and F1 `2TP / (2TP + FP + FN)`. Use the same ratios with per-class counts for oracle and labeled-span class metrics. Accuracy divides correct nodes by eligible gold nodes. Exact match divides matching utterances by eligible utterances.

Report any metric with a zero denominator as `N/A`. A nonzero denominator with zero true positives yields zero. For macro F1, report the number of eligible labels and use the specified fixed class set. If any F1 in that set is undefined, report the macro F1 as `N/A`. Also report unsupported metrics as `N/A`.

### Validation-only model selection

Rank core model configurations by the following criteria in order, maximizing each metric on the validation split:

1. All-node non-`NULL` labeled-span micro F1.
2. Internal non-`NULL` labeled-span micro F1.
3. Root-excluded structural micro F1.
4. Earliest position in a predetermined configuration order recorded before selection.

Advance to the next criterion only on a tie. A defined score ranks ahead of `N/A`, and two `N/A` scores tie at that criterion. Keep test results out of configuration and seed selection. Comparative hyperparameter selection procedures still require separate approval.

### Comparative experiment roadmap

| ID | Planned experiment |
|---|---|
| B1 | Majority-class leaf baseline using training leaf label frequencies. |
| B2 | Independent clause classifier. |
| B3 | Two-stage parsing and classification. |
| P1 | Full proposed joint model with the resolved core decisions. |
| A1 | Ablate sentence-boundary constraints in the proposed model while retaining adjacency and clause order. Apply the ablation in both decoding modes. |
| A2 | Train the proposed model with labeled-span loss in place of recursive labeled-subtree loss. Retain the L1 recursive signature for strict exact-match evaluation. |
| C1 | Compare MiniLM-L6-v2 and MiniLM-L12-v2 with the same selected hyperparameters under O1. |

A1 and A2 are both planned. Compare B1 and B2 only on compatible leaf-level metrics. Report unsupported structural and joint metrics as `N/A`. Keep the encoders, representation dimensions, data splits, and optimization budgets comparable where applicable. The precise B2 and B3 training objectives and comparative tuning procedures require separate researcher approval before implementation.

**PROPOSED extension — Full grid search.** Evaluate the Cartesian product of the approved O1 candidates for `beta`, `gamma`, and `lambda` across both E1 encoders. This yields `3 * 3 * 3 * 2 = 54` distinct hyperparameter-and-encoder configurations before seed repetitions. The approved core search remains the staged O1 procedure. Execution of the full grid requires separate researcher approval.

### Split reuse and reproducibility

Reuse the approved two-stage group-based split from Section 3 with test-partition seed 42 and validation-partition seed 43. Use the same partitions across all experiments. Persist exact split IDs and dataset checksums, verify zero normalized-text overlap, and audit dialogue-level and problem-level overlap when metadata is available.

Historical test results from Experiment 11 have already been inspected. Reusing that split preserves comparability, while prior exposure limits the independence of the test evidence. Document this exposure and the test-set provenance in the final report. Evaluate the test split only after configurations and evaluation procedures are finalized, with validation alone used for selection.

Repeat final configurations with initialization seeds 42, 123, and 2026 on the same split. Report each run and the mean and sample standard deviation across all three runs. If an aggregate lacks three defined run values, report it as `N/A` with the number of available runs.

## 7. Validation and acceptance tests

Before training, implement tests after approval of the corresponding decisions:

- Legacy label mapping is bijective for the five known labels; the composite label triggers a clear validation report.
- Trees are ordered, contiguous and full binary; leaf text reconstructs the root text; counts and spans are valid; every node has one valid label.
- Group split is deterministic and normalized-text groups never cross subsets; persist split membership.
- Verify the approved E1 clause representations and embedding cache.
  - Both encoders produce 384-dimensional embeddings. Verify that leaf and internal representations have compatible dimensions and that recursive computation uses `float64` embeddings.
  - Verify that embeddings contain no NaN or infinite values. Include a zero-norm fixture and verify that it is explicitly detected before normalization. Verify that normalized nonzero vectors have unit L2 norm within a documented numerical tolerance.
  - Verify that encoder parameters remain unchanged throughout training and that encoding uses evaluation mode without gradient computation.
  - Verify numerical consistency across repeated encodings under identical configurations. Verify cached and uncached embeddings are equivalent. Define and record the numerical tolerances before performing these checks.
  - Verify that cache keys distinguish encoder identifiers, model revisions, original clause texts, and normalization configurations. Verify that cache reuse for duplicate text preserves distinct clause positions.
  - Verify that encoding the same clause text gives equivalent embeddings without gold structure or labels and that the encoder receives the original text verbatim. Verify that the original punctuation remains available to G1.
- Verify S1 composition dimensions and parameter sharing. Label probabilities sum to one across all five classes, and log-softmax remains numerically stable for large-magnitude logits.
- Verify S1 global scoring.
  - A tree over `N` clauses has exactly `N - 1` structural terms and `2N - 1` label terms.
  - A single-clause utterance has a label-dependent global score with zero structural terms.
  - Changing only a leaf label changes the global score when the corresponding label probabilities differ. Repeat for an internal label.
  - Gold scoring uses the annotated labels at all nodes. Include a fixture where a gold label differs from the predicted argmax.
- Verify S2 standard decoding.
  - The local merging score equals the increment in the global score when joining two child subtrees. Verify that their representations and labels stay fixed.
  - Every admissible merge considered complies with G1.
  - Equal local merging scores select the leftmost pair. Equal label scores select the earliest label in canonical order.
- Verify the approved L1 structured loss using hand-computed expectations.
  - Identical labeled trees yield loss `0`.
  - A single-clause utterance with an incorrect label yields loss `beta`.
  - A three-clause tree with only the root label incorrect yields loss `beta`.
  - Two bracketings of the same three-clause sentence with the same canonical label on every node yield loss `2 * beta`.
  - An incorrect leaf label with exactly two ancestors and otherwise identical trees yields loss `3 * beta`.
  - Verify that a changed non-root internal label affects the changed subtree and each ancestor when the remaining tree is identical.
  - For `N` clauses, verify that the loss is in `[0, beta * (2N - 1)]`, inclusive.
  - Leaves with identical clause text and labels at different positions have distinct signatures.
  - Verify that positive `beta` scales the same mismatch count consistently in loss-augmented decoding and objective computation.
- Verify G1 admissibility on the same candidate frontier in standard and loss-augmented decoding. Both decoders must terminate with an ordered full binary tree over the input clauses, and ties must be deterministic.
  - A single-clause utterance yields a labeled leaf/root with zero merges.
  - A multi-clause, single-sentence utterance permits adjacent within-block merges. Reject nonadjacent pairs and preserve clause order.
  - Multi-sentence fixtures verify that a terminal period, question mark, or exclamation mark closes a block, including with trailing whitespace, and that an unpunctuated final block ends at the last clause.
  - Reject a cross-sentence merge if either side covers only part of a sentence block, even if the other side covers complete blocks. Permit valid within-block merges that complete the partial block.
  - Permit adjacent complete sentence blocks to merge, including a case where a candidate already covers multiple complete consecutive blocks. Verify that the final root spans the whole input.
  - Verify that sentence boundary derivation and admissibility are independent of gold tree structures and node labels.
- Validate every gold tree against G1. Include a compatible fixture and an incompatible fixture in tests. Verify that violations report the utterance ID, node ID and child spans, with the original annotations and rules preserved.
- Verify the approved T1 decoder and approximate structured hinge.
  - Loss augmentation evaluates all five labels for each leaf and each admissible parent. Include a fixture in which the augmented winner differs from the standard argmax.
  - A single-clause utterance with an active hinge produces a classification-parameter gradient.
  - Changing `beta` can change the selected labeled candidate with the model and `gamma` fixed.
  - A descendant mismatch affects the recursive L1 mismatch cost at its ancestors.
  - The sum of the selected augmented leaf scores and incremental augmented merge scores equals the final global candidate score plus structured loss.
  - The hinge is nonnegative and equals the hinge computed by including the gold score as a comparison candidate.
  - Standard decoding runs with input clauses and model parameters alone, without gold annotations.
  - For synthetic trees with `N = 1, 2, 3`, enumerate all G1-valid labeled trees to obtain the exact maximum of `g + Delta`. Report the gap between this maximum and the greedy candidate's augmented score.
  - Verify analytic gradients against finite differences with unchanged candidate choices, away from score ties and hinge boundaries. Include the L2 gradient.
- Verify the approved O1 optimization.
  - Check each parameter shape, the total count of 297,605 trainable parameters, and reproducibility of the specified initialization with the same seed.
  - On synthetic examples with fixed decoding decisions, compare analytical gradients for `W`, `b`, `w`, `U`, and `a` with finite differences away from score ties and hinge boundaries.
  - Verify that the L2 objective term and its gradient agree and cover all trainable parameters.
  - Verify zero hinge gradient for inactive examples, including a zero margin violation. Verify nonzero classification gradients on a single-clause example with an active hinge.
  - Verify that the frozen encoder parameters remain unchanged and receive no gradients.
  - Verify explicit detection of non-finite objectives and gradients and that a failed gradient check blocks subsequent training.
- Verify each approved evaluation metric on synthetic trees and fixed prediction fixtures, including its eligible sample count and denominator.
  - Level 1: hand-compute micro unlabeled internal-span precision, recall, and F1 with and without the root. Check both structural exact-match rates (`N >= 2` and `N >= 3`). Include perfect structure, correct structure with wrong labels, and a correct root span with incorrect internal structure.
  - Level 2: hand-compute node accuracy, per-class precision, recall, F1 and support, and the five-class confusion matrix in canonical order. Check all-five-label and four-act macro F1 for all nodes, leaves, and internal nodes. Include errors from `NULL` to an act and from an act to `NULL` so they remain represented in the four-act averages.
  - Level 3: hand-compute all-node and non-`NULL` labeled-span micro precision, recall, and F1, leaf and internal non-`NULL` micro F1, and per-class labeled-span precision, recall, and F1. Check filtering on both gold and predicted sets. Include correct labels on incorrect spans and incorrect labels on correct spans, and verify their false-positive and false-negative counts.
  - Check strict labeled-tree exact match for all utterances and for multi-clause utterances. Use L1 recursive root-signature equality to distinguish perfect trees, different bracketings, and a descendant-label change with an unchanged root label and span.
  - Include single-clause and two-clause fixtures. A single-clause root counts as a leaf, and a two-clause tree has no internal spans after root exclusion.
  - Aggregate micro counts across utterances with unequal numbers of spans and repeated index tuples. Verify that spans never match across utterance boundaries.
  - Verify zero-denominator handling for empty span sets, absent classes, empty exact-match subsets, and unavailable macro averages. Check that defined zero scores remain zero and unsupported outputs are `N/A`.
  - Verify deterministic validation ranking across all four priorities, including exact ties and `N/A` values. Removing or altering test metrics must leave the selected configuration unchanged.
- Reproducible smoke test on a tiny training subset only after approval; no test-set tuning.

## 8. Outputs and reproducibility — PROPOSED

Keep all new files under experiment12. Retain the source dataset and original experiment11 separately. Use the existing Python filename until a rename is explicitly approved. Add `tests/` and an audit report. Retain the decision history in Section 10. Save run-specific outputs under `outputs/<run_id>/`:

- configuration and seed; encoder and software versions; code revision and dataset checksum;
- split IDs, label counts and data validation report;
- training history, optimizer status, validation selection record;
- metrics JSON, gold/predicted tree CSV or JSONL, per-class table and confusion matrix using canonical labels;
- model parameters, class order, and run notes identifying approximation and approved grammar rules.

Do not overwrite earlier runs or publish preliminary figures as final results.

## 9. Staged Codex workflow and approval gate

Phase 1 — Read-only audit: **COMPLETED.** The audit compared the preliminary implementation with the locked manuscript and identified the methodological gaps and research decisions.

Phase 2 — Research decision approval: **COMPLETED.** All nine core decisions, including the evaluation protocol, are resolved and recorded in Section 10.

Phase 3 — Implementation and unit tests: **READY FOR SEPARATE RESEARCHER AUTHORIZATION.** After authorization, implement one component at a time, show the diff and test results, and report deviations. Preserve the manuscript and experiment11.

Phase 4 — Smoke test, then baseline training: only after required tests pass and the researcher approves execution.

Phase 5 — Controlled comparisons, validation-based selection and final test evaluation: only after the aligned baseline is verified and the evaluation protocol is frozen.

**Current authorization: specification finalization only.** Implementation and training remain subject to the approval gates above.

## 10. Decision history

| Stage or decision | Status | Record |
|---|---|---|
| Version 0.1 | Audit completed | Read-only audit compared the preliminary implementation with the locked manuscript and identified the research decisions below. |
| D1 | RESOLVED | Approved the preprocessing correction to `NULL` for utterance 1966, node 1969, while preserving the source JSONL. |
| G1 | RESOLVED | Approved punctuation-based sentence blocks and the same admissibility in both decoding modes for the core model. |
| L1 | RESOLVED | Approved position-anchored recursive labeled-subtree loss. |
| S1 | RESOLVED | Approved shared recursive scoring with label contributions from all nodes. |
| S2 | RESOLVED | Approved deterministic standard greedy merging and label selection. |
| T1 | RESOLVED | Approved loss-augmented greedy training and the approximate structured hinge. |
| E1 | RESOLVED | Approved frozen 384-dimensional clause embeddings and the two encoder roles. |
| O1 | RESOLVED | Approved full-batch joint L-BFGS-B optimization, staged search, and reproducibility requirements. |
| Evaluation protocol | RESOLVED | Approved the three evaluation levels, validation ranking, shared split, and comparative roadmap. |
| Version 1.0 | Core specification approved | Completed Phases 1 and 2. Phase 3 is ready for separate researcher authorization. |

Separate researcher approval is required for the B2 and B3 training objectives, comparative tuning procedures, and execution of the proposed 54-configuration full grid. The roadmap records study designs without authorizing their implementation or execution.
