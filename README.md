# Pedagogical Act Identification in Teacher Utterances as Discriminative Parsing

Experiment 12 predicts pedagogical acts on pre-segmented teacher clauses and their compositions. The joint model recursively composes frozen clause embeddings and greedily builds a labeled binary tree. The study compares leaf baselines, a separate parser and classifier, two ablations, and an encoder substitution. See [the specification](SPECIFICATION.md) for the architecture, objectives, and metric definitions.

## Final test results

The seven frozen methods were scored on 357 utterances and 812 leaves. Neural checkpoint selection used validation only.

| Method | Checkpoint | Leaf accuracy | Leaf macro-F1 (5 labels) | Structural F1 | Joint non-NULL F1 |
|---|---:|---:|---:|---:|---:|
| B1 — Majority | — | 0.6010 | 0.1502 | N/A | N/A |
| B2 — Independent clause classifier | — | 0.6860 | 0.4753 | N/A | N/A |
| B3 — Separate parser and classifier | — | 0.6712 | 0.4847 | 0.8813 | 0.3351 |
| P1 — Joint MiniLM-L6-v2 | 30 | 0.6724 | 0.3721 | 0.8681 | 0.3206 |
| A1 — No sentence constraints | 25 | 0.6663 | 0.3687 | 0.7165 | 0.3429 |
| A2 — Labeled-span mismatch | 20 | 0.6466 | 0.2994 | 0.8681 | 0.2674 |
| C1 — Joint MiniLM-L12-v2 | 35 | 0.6712 | 0.3714 | 0.8527 | 0.3663 |

P1, A1, and C1 ended with L-BFGS-B line-search failures and were scored from accepted checkpoints. Experiment 11 results from the same test split had previously been inspected. These fixed-checkpoint single-seed comparisons are descriptive.

- [Final manuscript tables](outputs/submission_fast_track/manuscript_test_results.md), [comparison CSV](outputs/submission_fast_track/final_test_comparison.csv), and [per-class CSV](outputs/submission_fast_track/final_test_per_class.csv)
- [Full final test report](outputs/submission_fast_track/final_test_results.json) and [comparative validation results](outputs/submission_fast_track/comparative_results.csv)
- [Experimental settings](outputs/submission_fast_track/final_experimental_settings.md), [optimizer terminations](outputs/submission_fast_track/optimizer_termination_summary.csv), and [deviations and B3 procedure](outputs/submission_fast_track/experimental_deviations.md)
- [Artifact integrity record](provenance/INTEGRITY.md) and [dataset and model access](DATA_ACCESS.md)

## Installation

Use CPython 3.13 and the pinned numerical dependencies. The experiment used Linux x86-64.

```bash
python3.13 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -r requirements-core.txt
sha256sum -c PUBLICATION_SHA256SUMS
```

Run the following fixture-based tests without the controlled research inputs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=tests python -B -m unittest \
  test_preprocessing test_decoding test_evaluation test_structured_training \
  test_recursive_model.ParameterTests test_recursive_model.CompositionTests \
  test_recursive_model.ScoringTests test_experiment_runner.SchedulerTests
  test_experiment_runner.SchedulerTests
```

For the full suite, also install the optional encoder dependencies from `requirements-embedding-optional.txt`, restore the approved integrity inputs, and run `python -B -m unittest discover -s tests`.

## Reproduction

Restore the exact authorized inputs described in [DATA_ACCESS.md](DATA_ACCESS.md) in a separate working copy. The commands show the original reproduction entry points. The saved result files in this repository are the archival record.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B experiment_runner.py preflight

# Reproduce variant training only in an authorized scratch copy with fresh per-method output paths.
python -B outputs/submission_fast_track/run_comparisons.py A1
python -B outputs/submission_fast_track/run_comparisons.py A2
python -B outputs/submission_fast_track/run_comparisons.py C1
python -B outputs/submission_fast_track/run_comparisons.py B3

# Reproduce the original P1 training procedure only in an authorized scratch copy.
python -B experiment_runner.py train --config configs/baseline.json --authorize-training --checkpoint-every 5

# Score the originally recovered P1 checkpoints and fixed B1/B2 on validation.
python -B outputs/submission_fast_track/evaluate_submission.py --partition validation
python -B outputs/submission_fast_track/summarize_comparisons.py
```

To reproduce the final test report, use a separate authorized working copy populated with the **original** frozen manifest, model artifacts, and integrity inputs. Move the copied report out of that working copy so the evaluator's overwrite guard can succeed. Run the following only with test authorization.

```bash
python -B outputs/submission_fast_track/evaluate_comparative_test.py --authorize-test
```

Cite the manuscript using [CITATION.cff](CITATION.cff).
