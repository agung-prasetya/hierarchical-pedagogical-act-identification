"""Build both E1 caches or verify them offline, without importing the training script."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

from clause_embeddings import (
    CACHE_FILES,
    DIMENSION,
    ENCODERS,
    EQUIVALENCE_ATOL,
    EQUIVALENCE_RTOL,
    NORM_ATOL,
    ClauseIndex,
    EmbeddingError,
    SentenceTransformerEncoder,
    build_or_load_cache,
    load_cache,
    norm_statistics,
)
from preprocessing import PARTITIONS, preprocess_records
from validate_dataset import PROJECT, SPEC_COUNTS, read_jsonl


MODEL_FILES = (
    "config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
    "1_Pooling/config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.txt", "model.safetensors",
)


def validated_clause_inputs(project):
    phase1 = project / "outputs" / "preprocessing"
    dataset = (project / "dataset_with_tree.jsonl").read_bytes()
    digest = sha256(dataset).hexdigest()
    manifest_bytes = (phase1 / "split_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    validation = json.loads((phase1 / "validation_report.json").read_text(encoding="utf-8"))
    if (validation.get("status") != "passed" or validation.get("discrepancies") != []
            or validation.get("dataset_sha256") != digest or manifest.get("dataset_sha256") != digest
            or (phase1 / "dataset.sha256").read_text(encoding="utf-8").split()[0] != digest):
        raise EmbeddingError("Phase 3.1 artifacts do not validate the current dataset")

    utterances, _ = preprocess_records(read_jsonl(dataset), require_d1=True)
    index = ClauseIndex.from_clauses({item.utterance_id: item.clauses for item in utterances})
    partitions = manifest["partitions"]
    ids = [item for partition in PARTITIONS for item in partitions[partition]]
    if len(ids) != len(index.utterance_rows) or set(ids) != set(index.utterance_rows):
        raise EmbeddingError("Split manifest does not cover each validated utterance exactly once")
    counts = {name: sum(len(index.utterance_rows[item]) for item in partitions[name]) for name in PARTITIONS}
    if (index.occurrences != SPEC_COUNTS["leaf_nodes"]
            or any(counts[name] != validation["partitions"][name]["leaf_nodes"] for name in PARTITIONS)):
        raise EmbeddingError("Clause occurrence coverage differs from Phase 3.1")
    return index, digest, sha256(manifest_bytes).hexdigest(), counts


def pretrained_encoder(config):
    # Import the model stack only on a cache miss.
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from sentence_transformers import SentenceTransformer
    import torch

    cache_directory = PROJECT / ".venv" / "huggingface" / "hub"
    options = {"revision": config.revision, "token": False, "allow_patterns": MODEL_FILES, "max_workers": 1}
    snapshot = None
    for location in (cache_directory, None):
        try:
            cached = Path(snapshot_download(config.identifier, cache_dir=location, local_files_only=True, **options))
        except LocalEntryNotFoundError:
            continue
        if all((cached / name).is_file() for name in MODEL_FILES):
            snapshot = cached
            break
    if snapshot is None:
        snapshot = Path(snapshot_download(config.identifier, cache_dir=cache_directory, **options))
    if snapshot.name != config.revision or not all((snapshot / name).is_file() for name in MODEL_FILES):
        raise EmbeddingError(f"Incomplete snapshot for {config.identifier}@{config.revision}")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = SentenceTransformer(str(snapshot), local_files_only=True, trust_remote_code=False,
                                model_kwargs={"use_safetensors": True})
    return SentenceTransformerEncoder(model, torch, config)


def _summary(cache, directory, disposition):
    index, matrix, metadata = cache.index, cache.matrix, cache.metadata
    covered = 0
    for utterance_id, rows in index.utterance_rows.items():
        vectors = cache.for_utterance(utterance_id)
        if vectors.shape != (len(rows), DIMENSION):
            raise EmbeddingError(f"Incorrect lookup coverage for utterance {utterance_id}")
        covered += len(vectors)
    return {"status": disposition, "model_revision": metadata["model_revision"],
            "shape": list(matrix.shape), "dtype": matrix.dtype.name, "unique_clause_texts": len(index.texts),
            "clause_occurrences_verified": covered, "device": metadata["device"],
            "software_versions": metadata["software_versions"],
            "encoding_configuration": metadata["encoding_configuration"],
            "encoding_duration_seconds": metadata["encoding_duration_seconds"],
            "norms": norm_statistics(matrix, len(index.texts)), "truncation": metadata["truncation"],
            "cache_bytes": {name: (directory / name).stat().st_size for name in CACHE_FILES},
            "checksums_verified": True, "cache_key": metadata["cache_key"],
            "numerical_validation": metadata["validation"], "cache_directory": str(directory)}


def run(project, cache_root, *, verify_only=False, encoder_factory=pretrained_encoder):
    report = {"status": "passed", "mode": "verify_only" if verify_only else "build_or_reuse",
              "tolerances": {"rtol": EQUIVALENCE_RTOL, "atol": EQUIVALENCE_ATOL, "unit_norm_atol": NORM_ATOL},
              "encoders": {}}
    try:
        index, digest, manifest_digest, split_counts = validated_clause_inputs(project)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        report.update(status="blocked", error=f"{type(error).__name__}: {error}")
        return report
    report.update(dataset_sha256=digest, split_manifest_sha256=manifest_digest,
                  unique_clause_texts=len(index.texts), clause_occurrences=index.occurrences,
                  clause_occurrences_by_split=split_counts)
    for config in ENCODERS:
        directory = cache_root / config.directory_name
        try:
            if verify_only:
                cache = load_cache(directory, config, digest, index)
                disposition = "verified_without_encoder"
            else:
                cache, disposition = build_or_load_cache(directory, config, digest, index, encoder_factory)
            report["encoders"][config.identifier] = _summary(cache, directory, disposition)
            print(f"{config.identifier}: {disposition} {cache.matrix.shape} on {cache.metadata['device']}", flush=True)
        except Exception as error:
            report["status"] = "blocked"
            detail = f"{type(error).__name__}: {error}"
            report["encoders"][config.identifier] = {"status": "blocked", "model_revision": config.revision,
                                                    "error": detail}
            print(f"{config.identifier}: {detail}", file=sys.stderr, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Load caches without importing or invoking the encoder")
    parser.add_argument("--cache-root", type=Path, default=PROJECT / "cache" / "embeddings")
    args = parser.parse_args()
    report = run(PROJECT, args.cache_root, verify_only=args.verify_only)
    output_dir = PROJECT / "outputs" / "embedding_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    name = "cache_reload_validation.json" if args.verify_only else "embedding_validation.json"
    target = output_dir / name
    staging = output_dir / f".{name}.{uuid4().hex}"
    try:
        staging.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Report: {target}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
