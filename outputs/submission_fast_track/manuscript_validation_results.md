# Experiment 12 submission validation results

P1 iteration **30** ranked first among the six recovered checkpoints with **0.2700** joint non-NULL labeled-span micro F1. B2 led all three leaf classification metrics. Validation covered all **177 utterances and 398 leaves**. Baseline training used all **1,325 training utterances and 2,819 training leaves**.

## Table I — Leaf-level classification performance

| Method | Accuracy | Macro-F1 (five labels) | Macro-F1 (four non-NULL acts) |
|---|---:|---:|---:|
| B1 — Training majority | 0.6080 | 0.1513 | 0.0000 |
| B2 — Multinomial logistic regression | 0.7161 | 0.5354 | 0.4659 |
| P1 — Recovered iteration 30 | 0.6683 | 0.3413 | 0.2296 |

Each method predicted one of the same five labels for each of the same 398 clause positions. Accuracy used 242, 285, and 266 correct predictions for B1, B2, and P1, respectively. The four-act macro average omitted NULL from the average and retained the errors involving it. P1 leaf representations are frozen clause embeddings in both standard and oracle decoding. The evaluation cross-checked the oracle leaf macro averages and the end-to-end non-NULL leaf counts against the independent clause predictions.

## Table II — Structural and joint prediction performance

| Metric | P1 | B1 | B2 | P1 denominator | P1 eligible utterances |
|---|---:|---:|---:|---:|---:|
| Structural F1 | 0.9005 | N/A | N/A | 442 | 111 |
| Root-excluded structural F1 | 0.8000 | N/A | N/A | 220 | 57 |
| Structural exact match, at least two clauses | 0.8198 | N/A | N/A | 111 | 111 |
| Structural exact match, at least three clauses | 0.6491 | N/A | N/A | 57 | 57 |
| Oracle classification accuracy | 0.5897 | N/A | N/A | 619 nodes | 177 |
| Oracle classification macro-F1 (five labels) | 0.3481 | N/A | N/A | 5 labels | 177 |
| Joint labeled-span F1 | 0.5703 | N/A | N/A | 1,238 | 177 |
| Joint non-NULL labeled-span F1 | 0.2700 | N/A | N/A | 400 | 177 |
| Leaf non-NULL F1 | 0.3333 | N/A | N/A | 210 | 177 |
| Internal non-NULL F1 | 0.2000 | N/A | N/A | 190 | 111 |
| Strict tree exact match, all utterances | 0.1017 | N/A | N/A | 177 | 177 |
| Strict tree exact match, at least two clauses | 0.0450 | N/A | N/A | 111 | 111 |

For micro F1, the denominator is the sum of predicted and gold spans. Standard greedy decoding produced the structural and joint predictions. Oracle predictions used the gold tree topology. B1 and B2 provided only independent leaf labels.

## Table III — P1 oracle-structure classification by label

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| SE | 0.3333 | 0.3036 | 0.3178 | 56 |
| TSS | 0.2000 | 0.0886 | 0.1228 | 79 |
| TE | 0.0000 | 0.0000 | 0.0000 | 59 |
| NM | 0.6327 | 0.5000 | 0.5586 | 62 |
| NULL | 0.6554 | 0.8540 | 0.7416 | 363 |

The machine-readable results include all specification metrics, per-class counts, confusion matrices, and denominators for each checkpoint and compatible baseline.

## Checkpoint recovery and ranking

| Accepted iteration | Joint non-NULL F1 | Internal non-NULL F1 | Root-excluded structural F1 |
|---|---:|---:|---:|
| 5 | 0.0852 | 0.1531 | 0.7818 |
| 10 | 0.1369 | 0.2556 | 0.7545 |
| 15 | 0.0273 | 0.0584 | 0.7909 |
| 20 | 0.2551 | 0.2204 | 0.7909 |
| 25 | 0.2500 | 0.1889 | 0.8000 |
| **30** | **0.2700** | **0.2000** | **0.8000** |

The three metric columns follow the specification's ranking order. The predetermined final tiebreak was ascending checkpoint iteration. Iteration 30 won on the first criterion.

The failed full-training attempt has configuration identity `b9206e8fd34d2668e3172d8957b593af96ea33ccc8b2cc86a0066edfbf4a87c3` and attempt ID `attempt-20261127T001532993501Z-0eaea0e9a41e43cf9bc877d47938e019`. Recovery verified the resolved configuration and input fingerprints, the completion manifest hashes, each checkpoint's identity and SHA-256, the shape and finiteness of its 297,605 float64 parameters, the accepted-iteration objective, and the recovered copies. Iteration 30 has parameter SHA-256 `b71ce2c07907357f1ddec92788e9467fe19b305abfc443a4be89ae4e3f17626a`.

L-BFGS-B ended with status 2, `line_search_failure`, and message `ABNORMAL:` after 34 accepted iterations and 97 objective evaluations. The last accepted point is recorded at iteration 34, evaluation 57, with objective 2.231489344440681. The last recorded evaluation, 97, was a line-search trial with objective 2.2314825958262094 and gradient norm 0.27421448043034635. The historical directory contains parameters through iteration 30 and no terminal model file. Its completion and termination records show failure while its state file still says `running`. The cause of the failure remains under investigation.

## Settings and methodological limits

- P1 used the original baseline settings. These were MiniLM-L6-v2, beta 1.0, gamma 0.5, lambda 0.0001, seed 42, and full-batch L-BFGS-B with analytical gradients, no bounds, maxiter 100, maxfun 1000, maxcor 10, maxls 20, ftol 1e-6, and gtol 1e-5.
- B1 predicts NULL, the label of 1,567 of 2,819 training leaves. B2 uses the same cached, L2-normalized 384-dimensional float64 MiniLM-L6-v2 vectors, multinomial cross-entropy, L2 regularization, C=1.0, seed 42, and scikit-learn's deterministic L-BFGS solver. B2 used an intercept, no class weighting or extra feature scaling, tolerance 1e-4, and a 100-iteration cap. It converged in 49 iterations. The solver does not use the seed for shuffling.
- The fast track substitutes selection among accepted checkpoints from a failed single-seed run for the planned completed-run workflow, staged tuning, and three-seed reporting. These data provide validation estimates for the selected checkpoint and fixed baselines. They cannot establish convergence, seed variability, or held-out performance. B3, encoder comparisons, and ablations were deferred. The optimization failure audit was suspended.
- All methods reuse the immutable split. The specification records prior exposure to Experiment 11 test results on this split, which limits the independence of any eventual test evidence. No test predictions or metrics were produced in this work. Validation decoded and scored only validation rows, and baseline fitting used only training rows. Whole-file checksums covered the original inputs.

## Reproduction and frozen test command

From the experiment12 directory, reproduce validation with one BLAS thread.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-core/bin/python -B outputs/submission_fast_track/evaluate_submission.py --partition validation
```

The freeze records the P1 checkpoint identity and hash, the fixed B1 label, the B2 fit settings and weights hash, the input fingerprints, and the evaluator hash. The following command scores only the frozen models and writes `test_results.json` in the submission directory. Run it only after explicit researcher authorization.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-core/bin/python -B outputs/submission_fast_track/evaluate_submission.py --partition test --authorize-test
```
