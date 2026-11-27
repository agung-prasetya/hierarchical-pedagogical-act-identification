# Publication integrity record

The experiment directory was left intact. Historical files in this package were copied byte for byte. The original dataset, manuscript, environment, and caches are excluded. The original split manifest is included without utterance text. The requested source and specification retain the documented D1 correction example and its identifiers.

## Test evaluator checksum discrepancy

The final report records two different SHA-256 digests for the scoring and export versions of `evaluate_comparative_test.py`.

| Version | SHA-256 |
|---|---|
| Source used to score the authorized test split | `a6217571e7b96db4f8da9c0fa50367e91194bc72d3ea041c36acef136e121d4f` |
| Source used to export the corrected CSV | `75b8c3a0df172b05d6d1dc08c80db9fb15672fc30f5416d01dc6b9456013f2e1` |

The working evaluator is the corrected export version. Reversing its one CSV-column format change reproduces the exact scoring hash. The reconstructed bytes are included as [the scoring version](evaluate_comparative_test_scoring_version.py). The change removed an extra underscore from generated oracle macro-F1 headers. It left the model inputs, predictions, scores, and metric computation unchanged.

Both final CSVs were recreated byte for byte from the preserved final JSON without evaluating the test set. The publication validation comparison was checked against the original selected validation records, and the README headline table was checked against the final CSV. The frozen model arrays in the original directory matched their recorded checksums. The arrays are excluded from the publication package pending confirmation of redistribution rights.

## Citation and checks

The displayed title and four authors were verified against the visible title and byline of the authoritative manuscript. The manuscript checksum matched the final provenance record. The citation metadata omits publication details that could not be verified and excludes author email addresses. No software license was assigned.

The fixture-only command in the README passed 49 tests from the clean directory. The full suite requires the controlled integrity inputs and the optional encoder dependencies. The publication checks did not retrain any research model or generate test predictions.

Optimizer failures and experimental deviations are preserved in the final reports. The prior inspection of Experiment 11 results on this reused test split is disclosed in the final reports.
