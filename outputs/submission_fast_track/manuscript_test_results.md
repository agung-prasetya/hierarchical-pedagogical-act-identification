# Experiment 12 final test results

All seven frozen methods were scored on the original test split of 357 utterances, 812 leaves, and 1,267 total nodes. B1 and B2 produce only leaf labels. N/A indicates an unsupported metric or a zero denominator. All figures are proportions.

## Table I — Leaf classification

| Method | Accuracy | Macro-F1 (5 labels) | Macro-F1 (4 non-NULL acts) |
| --- | ---: | ---: | ---: |
| B1 | 0.6010 | 0.1502 | 0.0000 |
| B2 | 0.6860 | 0.4753 | 0.3974 |
| B3 | 0.6712 | 0.4847 | 0.4141 |
| P1 | 0.6724 | 0.3721 | 0.2705 |
| A1 | 0.6663 | 0.3687 | 0.2677 |
| A2 | 0.6466 | 0.2994 | 0.1823 |
| C1 | 0.6712 | 0.3714 | 0.2697 |

## Table II — Structural prediction

| Method | Precision | Recall | Structural F1 | Root-excluded precision | Root-excluded recall | Root-excluded F1 | Exact match (≥2 clauses) | Exact match (≥3 clauses) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B3 | 0.8813 | 0.8813 | 0.8813 | 0.7662 | 0.7662 | 0.7662 | 0.8259 | 0.6667 |
| P1 | 0.8681 | 0.8681 | 0.8681 | 0.7403 | 0.7403 | 0.7403 | 0.8125 | 0.6410 |
| A1 | 0.7165 | 0.7165 | 0.7165 | 0.4416 | 0.4416 | 0.4416 | 0.6875 | 0.4017 |
| A2 | 0.8681 | 0.8681 | 0.8681 | 0.7403 | 0.7403 | 0.7403 | 0.8170 | 0.6496 |
| C1 | 0.8527 | 0.8527 | 0.8527 | 0.7100 | 0.7100 | 0.7100 | 0.7857 | 0.5897 |

Structure including the root covers 224 utterances with at least two clauses. Root-excluded structure covers 117 utterances with at least three clauses.

## Table III — Oracle-structure classification

| Method | Accuracy | All 5 labels | All 4 acts | Leaf 5 labels | Leaf 4 acts | Internal 5 labels | Internal 4 acts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B3 | 0.6204 | 0.3945 | 0.3088 | 0.4847 | 0.4141 | 0.1709 | 0.0416 |
| P1 | 0.6085 | 0.3784 | 0.2851 | 0.3721 | 0.2705 | 0.3068 | 0.2104 |
| A1 | 0.6290 | 0.4178 | 0.3334 | 0.3687 | 0.2677 | 0.3718 | 0.2856 |
| A2 | 0.6156 | 0.3390 | 0.2355 | 0.2994 | 0.1823 | 0.2941 | 0.1871 |
| C1 | 0.6148 | 0.4290 | 0.3494 | 0.3714 | 0.2697 | 0.3928 | 0.3233 |

Oracle classification uses the gold topology to predict node labels. Four-act macro-F1 omits NULL from the average and retains errors involving NULL.

### Oracle-structure classification by label

| Method | Label | Precision | Recall | F1 | Gold support |
| --- | ---: | ---: | ---: | ---: | ---: |
| B3 | SE | 0.5714 | 0.2769 | 0.3731 | 130 |
| B3 | TSS | 0.3478 | 0.1088 | 0.1658 | 147 |
| B3 | TE | 0.6667 | 0.1010 | 0.1754 | 99 |
| B3 | NM | 0.7561 | 0.3974 | 0.5210 | 156 |
| B3 | NULL | 0.6239 | 0.9007 | 0.7372 | 735 |
| P1 | SE | 0.4554 | 0.3923 | 0.4215 | 130 |
| P1 | TSS | 0.1839 | 0.1088 | 0.1368 | 147 |
| P1 | TE | 0.1667 | 0.0303 | 0.0513 | 99 |
| P1 | NM | 0.6635 | 0.4423 | 0.5308 | 156 |
| P1 | NULL | 0.6681 | 0.8599 | 0.7519 | 735 |
| A1 | SE | 0.4655 | 0.4154 | 0.4390 | 130 |
| A1 | TSS | 0.3647 | 0.2109 | 0.2672 | 147 |
| A1 | TE | 0.5556 | 0.0505 | 0.0926 | 99 |
| A1 | NM | 0.6765 | 0.4423 | 0.5349 | 156 |
| A1 | NULL | 0.6681 | 0.8680 | 0.7550 | 735 |
| A2 | SE | 0.3968 | 0.3846 | 0.3906 | 130 |
| A2 | TSS | 0.3667 | 0.0748 | 0.1243 | 147 |
| A2 | TE | 0.6667 | 0.0202 | 0.0392 | 99 |
| A2 | NM | 0.9500 | 0.2436 | 0.3878 | 156 |
| A2 | NULL | 0.6358 | 0.9238 | 0.7532 | 735 |
| C1 | SE | 0.5422 | 0.3462 | 0.4225 | 130 |
| C1 | TSS | 0.3294 | 0.1905 | 0.2414 | 147 |
| C1 | TE | 0.2812 | 0.1818 | 0.2209 | 99 |
| C1 | NM | 0.6106 | 0.4423 | 0.5130 | 156 |
| C1 | NULL | 0.6714 | 0.8422 | 0.7471 | 735 |

## Table IV — End-to-end joint prediction

| Method | All-node precision | All-node recall | All-node F1 | Non-NULL precision | Non-NULL recall | Joint non-NULL F1 | Leaf non-NULL F1 | Internal non-NULL F1 | Strict exact match (all) | Strict exact match (≥2 clauses) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| B3 | 0.5841 | 0.5841 | 0.5841 | 0.5962 | 0.2331 | 0.3351 | 0.4618 | 0.0524 | 0.1429 | 0.0089 |
| P1 | 0.5785 | 0.5785 | 0.5785 | 0.4195 | 0.2594 | 0.3206 | 0.4043 | 0.2244 | 0.1737 | 0.1071 |
| A1 | 0.5706 | 0.5706 | 0.5706 | 0.4735 | 0.2688 | 0.3429 | 0.4043 | 0.2637 | 0.2073 | 0.1518 |
| A2 | 0.5746 | 0.5746 | 0.5746 | 0.4876 | 0.1842 | 0.2674 | 0.2622 | 0.2733 | 0.1373 | 0.1027 |
| C1 | 0.5872 | 0.5872 | 0.5872 | 0.4640 | 0.3026 | 0.3663 | 0.3893 | 0.3426 | 0.2101 | 0.1607 |

Span scores pool utterance-level counts. Strict exact match compares recursive labeled-tree signatures.

## Table V — Ablation studies

| Method | Checkpoint | Structural F1 | Root-excluded F1 | Joint non-NULL F1 | Internal non-NULL F1 | Strict exact match (all) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 30 | 0.8681 | 0.7403 | 0.3206 | 0.2244 | 0.1737 |
| A1 | 25 | 0.7165 | 0.4416 | 0.3429 | 0.2637 | 0.2073 |
| A2 | 20 | 0.8681 | 0.7403 | 0.2674 | 0.2733 | 0.1373 |

A1 removes sentence-boundary constraints in both decoding modes. A2 changes the training mismatch unit to a labeled span and retains recursive signatures for strict exact match.

## Table VI — Encoder comparison

| Method | Checkpoint | Accuracy | Macro-F1 (5 labels) | Structural F1 | Joint non-NULL F1 | Internal non-NULL F1 | Strict exact match (all) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 30 | 0.6724 | 0.3721 | 0.8681 | 0.3206 | 0.2244 | 0.1737 |
| C1 | 35 | 0.6712 | 0.3714 | 0.8527 | 0.3663 | 0.3426 | 0.2101 |

P1 uses frozen MiniLM-L6-v2 embeddings. C1 uses frozen MiniLM-L12-v2 embeddings. Checkpoint selection used validation only.

## Reporting notes

P1, A1, and C1 were evaluated from accepted checkpoints recovered after L-BFGS-B line-search failures. A2 terminated successfully, and both B3 classifiers converged. These single-seed comparisons are descriptive. Experiment 11 results from this same test split had already been inspected, which limits the independence of the test evidence.

The full denominators, counts, and oracle confusion matrices are in [final_test_results.json](final_test_results.json). The complete leaf, oracle, and joint per-label metrics are in [final_test_per_class.csv](final_test_per_class.csv).
