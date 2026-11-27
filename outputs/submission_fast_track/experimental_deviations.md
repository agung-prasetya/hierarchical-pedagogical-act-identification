# Comparative experiments and protocol deviations

## Implementation support

C1 was available through the existing P1 configuration and the verified MiniLM-L12-v2 cache. The experiment planner accepts both encoders. A1, A2, and B3 were specified in the roadmap and had no executable implementation in the experiment12 core. Their implementations are local to this submission directory. The original evaluator, optimizer, source files, run records, and fast-track freeze were preserved.

- **A1** removes sentence-block restrictions in both standard and loss-augmented greedy decoding. The decoder still uses adjacent nodes in clause order, with the same scoring, candidate order, tie behavior, recursive mismatch loss, and gold scoring as P1.
- **A2** retains G1 and uses the count of candidate `(start, end, label)` triples absent from the gold tree, multiplied by beta. Greedy loss augmentation uses those same triples for every local increment. Each candidate still has the same number of nodes as its gold tree, so counting missing candidate triples is the one-sided counterpart to symmetric difference. Training compares incremental and global augmented scores on every example. Standard inference and strict recursive exact match use the original implementation.
- **C1** uses the verified, frozen all-MiniLM-L12-v2 cache. P1, A1, A2, and B3 use all-MiniLM-L6-v2. Both encoders provide normalized, 384-dimensional float64 clause vectors. C1 uses the unmodified P1 model and training objective.

## B3 training and evaluation

1. Build supervised parser rows from the gold trees in the training split. Start with the clauses in order. At each frontier, enumerate every admissible adjacent G1 merge. Concatenate the mean clause embeddings of the left and right spans into a 768-dimensional row. Label a candidate positive if its two spans are the ordered children of a gold node, and negative otherwise. Advance the training frontier with the leftmost available gold merge. The resulting parser training set contains 2,288 rows, including 1,743 positives.
2. Fit a binary logistic regression to those rows. At inference, select the admissible merge with the highest decision score, breaking equal scores by leftmost position. Greedy decisions depend only on the parser and span embeddings. Training uses gold frontiers, so inference may encounter frontiers absent during training.
3. Independently fit a multinomial classifier to 4,313 gold nodes, including both leaves and internal nodes. For each node, average the clause embeddings over its span and use the gold node label as the target. At inference, label the parser's predicted spans. In the oracle evaluation, label the gold spans with the same classifier. No gold labels enter inference.
4. Both fits use scikit-learn L-BFGS with L2, C=1.0, an intercept, no class weighting, tolerance 1e-4, and a 100-iteration cap. The supplied random state is 42 and this solver is deterministic. The binary parser and multinomial classifier converged in 31 and 61 iterations. Each fit provides one final model. B3 uses a supervised linear span representation and cross-entropy objectives, so its score comparison evaluates the separate pipeline as a whole.

## Neural training and checkpoint policy

P1, A1, A2, and C1 use beta=1.0, gamma=0.5, lambda=0.0001, and initialization seed 42. Training uses the same full-batch L-BFGS-B interface and optimizer options as the original run. The new workers are capped at two BLAS threads. The original P1 is reused as recorded. The new neural workers ran a deterministic, branch-checked directional finite-difference check on the first 12 training utterances before fit. These checks cover sampled local directions.

For each neural run, valid saved checkpoints at multiples of five accepted iterations are eligible. Ignore line-search trials and any unscheduled terminal iterate for selection. If an optimizer stops abnormally, retain and report the failure and rank its intact eligible checkpoints under the same rules. A run without an eligible checkpoint has no predictive result. Rank on the complete validation split by joint non-NULL F1, internal non-NULL F1, root-excluded structural F1, then earliest accepted iteration. The CSV files also give a sensitivity comparison limited to checkpoints through iteration 30, the final checkpoint available for P1. This exposes differences in the selection opportunity when runs produce different numbers of checkpoints. Optimizer termination is reported separately.

The fast track uses the original immutable train, validation, and test assignment, with no test scoring. It fixes the specified factor values and uses a single initialization seed. The original staged hyperparameter and encoder selection procedure, the three-seed aggregate, and the suspended optimizer failure audit remain outside this execution. Validation scores were used in checkpoint selection and are subject to selection effects. Any subsequent held-out report must disclose the prior Experiment 11 exposure recorded by the specification. The existing three-method test command covers P1, B1, and B2. Expanded test evaluation requires the comparative artifacts and protocol to be frozen and separately authorized by the researcher.

## Verification and reproduction

Using the frozen P1 iteration-30 parameters on all 1,325 training utterances, the A1 decoder exactly matched the original standard and loss-augmented outputs on all 893 single-block utterances. Without sentence restrictions it changed the standard decoded tree on 141 multi-block utterances. The equivalent A2 standard decoder matched the original on all 1,325 utterances. For the A2 loss-augmented predictions, the global and incremental scores agreed on all 1,325 utterances and the labeled-span loss was strictly smaller than the recursive loss on 90 of those same trees. These checks exercise the intended factor changes. The historical P1 worker also used two BLAS threads.

Per-method configuration, validation metrics, gradient checks where applicable, progress, termination, and SHA-256-linked model artifacts are in `comparisons/<method>/`. The original P1, B1, and B2 results are in `validation_results.json`. Run a fresh comparison in an experiment12 copy with an empty per-method output location. The runner refuses to overwrite an existing run directory. For example, from experiment12:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv-core/bin/python -B outputs/submission_fast_track/run_comparisons.py A1
.venv-core/bin/python -B outputs/submission_fast_track/summarize_comparisons.py
```
