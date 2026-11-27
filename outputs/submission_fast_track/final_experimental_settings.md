# Experiment 12 final experimental settings

The researcher authorized a single final evaluation of the seven validation-frozen methods. The authoritative manifest is `comparative_freeze.json`, SHA-256 `68c3e96d7ef0382ee220b78a7bbf30b0c864ea79998d86af4417dfd90d63441d`. The evaluator checked the original freeze, frozen configuration and validation artifacts, checkpoint metadata and parameter hashes, protocol hash, pinned encoder and cache identities, dataset and split hashes, and recorded source and numerical package versions. The exact fingerprints and installed versions are in `final_test_results.json`. The comparative evaluation used at most two BLAS threads and performed inference only.

## Data and selection

The original grouped split has 1,325 training, 177 validation, and 357 test utterances. Test contains 812 clause leaves and 1,267 total nodes. The original split uses test seed 42 and validation seed 43. Clause vectors are frozen, L2-normalized, 384-dimensional float64 embeddings. MiniLM-L6-v2 is used for all embedding-based methods except C1, which uses MiniLM-L12-v2. The full test split was scored for every method.

For the four joint neural models, selection considered intact checkpoints saved every five accepted iterations, including eligible checkpoints from failed runs. The frozen validation ranking maximized joint non-NULL labeled-span F1, internal non-NULL labeled-span F1, and root-excluded structural F1 in order, followed by earliest iteration for a tie. The test evaluator uses the frozen selections directly.

## Model settings

| Method | Settings and final artifact |
|---|---|
| B1 | Predicts NULL, the most frequent training leaf label (1,567 of 2,819). |
| B2 | Independent multinomial logistic regression with L2, C=1.0, intercept, no class weights, and seed 42. Frozen coefficients and intercept from the 49-iteration fit. |
| B3 | Separate binary merge classifier and multinomial node classifier. Parser candidates concatenate left and right mean span embeddings, with positives given by ordered gold siblings and training frontiers advanced by the leftmost gold merge. Greedy inference uses the highest-scoring admissible merge. The node classifier independently learns from mean embeddings of gold node spans and labels predicted spans at inference. Both classifiers use L2, C=1.0, intercept, no class weights, and seed 42. Frozen weights are used for both stages. |
| P1 | Original MiniLM-L6-v2 joint model with sentence constraints and recursive labeled-signature loss. Accepted checkpoint 30. |
| A1 | P1 with sentence-boundary constraints removed in standard and loss-augmented decoding. Accepted checkpoint 25. |
| A2 | P1 with candidate labeled-span mismatch loss and unchanged standard inference. Accepted checkpoint 20. |
| C1 | P1 with frozen MiniLM-L12-v2 clause embeddings. Accepted checkpoint 35. |

B2 and both B3 components used scikit-learn L-BFGS, tolerance 1e-4, and a 100-iteration cap. For P1, A1, A2, and C1, beta was 1.0, gamma was 0.5, lambda was 0.0001, and initialization seed was 42. The full-batch SciPy L-BFGS-B optimizer used an analytical Jacobian, no bounds, maxiter 100, maxfun 1000, maxcor 10, maxls 20, ftol 1e-6, and gtol 1e-5.

## Historical optimizer termination

| Method | Termination | Accepted iterations / solver iterations | Objective evaluations |
|---|---|---:|---:|
| B1 | No optimizer | N/A | N/A |
| B2 | Converged | 49 | N/A |
| B3 parser | Converged | 31 | N/A |
| B3 node classifier | Converged | 61 | N/A |
| P1 | Line-search failure, status 2, ABNORMAL | 34 | 97 |
| A1 | Line-search failure, status 2, ABNORMAL | 29 | 140 |
| A2 | Converged by relative objective reduction, status 0 | 24 | 100 |
| C1 | Line-search failure, status 2, ABNORMAL | 49 | 162 |

The checkpoint-based workflow substitutes a fixed single-seed comparison for the staged and multi-seed workflow in the specification. B1 and B2 support leaf metrics only. Experiment 11 results from this same test split were inspected before Experiment 12, which limits the independence of these test results. The historical artifacts, split, embeddings, model parameters, and frozen evaluator were preserved.

The authorized evaluation was executed from the experiment12 directory with the following command. The script refuses to overwrite the saved final JSON.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv-core/bin/python -B outputs/submission_fast_track/evaluate_comparative_test.py --authorize-test
```
