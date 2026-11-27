# Controlled research inputs

Request authorized access from the research team through the GitHub repository owner. The original annotated corpus and the clause-embedding caches are distributed through an approved private channel if access is granted. The project has no public dataset download in this package.

For an authorized reproduction, request the following inputs and restore their original paths in a separate disposable working copy.

- `dataset_with_tree.jsonl` at the repository root. Expected SHA-256 is `049b098eae1dca57c62299a309f0357aeb65c66d1a72baa3f6cf2331f0387100`. Keep the original line order.
- The two exact cache directories under `cache/embeddings/` for all-MiniLM-L6-v2 and all-MiniLM-L12-v2. Each contains `embeddings.npy`, `clause_index.json`, and `metadata.json`. The clause index contains utterance text and is part of the restricted cache. File hashes and encoder revisions are recorded in the final results JSON.
- The original experiment integrity handoff, including `outputs/implementation_validation/`, the dataset validation report under `outputs/preprocessing/`, the verified manuscript at `manuscript/draft-paper-en-v4.docx`, and any additional original attempt files needed by the particular validation runner. The integrity gate checks these inputs byte for byte.
- The frozen `.npy` and `.npz` files at the paths listed in `outputs/submission_fast_track/comparative_freeze.json`. This package includes checkpoint records and hashes. It excludes parameter arrays pending confirmation of redistribution rights. For six-checkpoint validation reproduction, request all six P1 arrays and the complete original failed attempt.

The included split manifest gives the original partition IDs and has SHA-256 `97d5f6562b0b3e9258aba15a7e5f55a2938fc4ed2c4672c0f4f3fd674a6773c0`. The split has 1,325 training, 177 validation, and 357 test utterances. Restore the existing split. A newly generated split or cache does not substitute for the exact fingerprinted inputs. SHA-256 comparison instructions appear in [the README](README.md).
