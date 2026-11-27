"""Executable cache-backed integration probe for the specification-aligned core."""

import argparse
import json
from math import isclose
import sys

from build_embedding_cache import PROJECT, validated_clause_inputs
from clause_embeddings import ENCODERS, load_cache
from decoding import decode_loss_augmented, decode_standard, structured_loss
from evaluation import evaluate
from preprocessing import preprocess_records
from recursive_model import Parameters, RecursiveModel
from structured_training import StructuredObjective, TrainingConfig, TrainingExample
from validate_dataset import read_jsonl


def verify_core(encoder=ENCODERS[0].identifier):
    config = TrainingConfig(encoder=encoder)
    selected_encoder = next(item for item in ENCODERS if item.identifier == encoder)
    index, dataset_digest, split_digest, _ = validated_clause_inputs(PROJECT)
    cache = load_cache(PROJECT / "cache" / "embeddings" / selected_encoder.directory_name,
                       selected_encoder, dataset_digest, index)
    manifest = json.loads((PROJECT / "outputs/preprocessing/split_manifest.json").read_text(encoding="utf-8"))
    train_ids = manifest["partitions"]["train"]
    probe_ids = (next(item for item in train_ids if len(index.utterance_rows[item]) == 1),
                 next(item for item in train_ids if len(index.utterance_rows[item]) >= 3))
    records = [record for record in read_jsonl((PROJECT / "dataset_with_tree.jsonl").read_bytes())
               if record["id"] in probe_ids]
    prepared, _ = preprocess_records(records, require_d1=False)
    samples = tuple(TrainingExample(item.clauses, cache.for_utterance(item.utterance_id), item.gold_tree)
                    for item in prepared)
    parameters = Parameters.initialize(config.seed)
    theta = parameters.flatten()
    model = RecursiveModel(parameters, config.gamma)
    margins = []
    for sample in samples:
        standard = decode_standard(model, sample.clauses, sample.embeddings)
        augmented = decode_loss_augmented(model, sample.clauses, sample.embeddings, sample.gold, config.beta)
        standard_score = model.score_tree(standard.tree, sample.embeddings).total
        augmented_score = model.score_tree(augmented.tree, sample.embeddings).total
        gold_score = model.score_tree(sample.gold, sample.embeddings).total
        delta = structured_loss(sample.gold, augmented.tree, config.beta)
        if (not isclose(standard_score, standard.accumulated_score, rel_tol=0, abs_tol=1e-12)
                or not isclose(augmented_score + delta, augmented.accumulated_score, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Incremental and global scoring disagree in the core pipeline")
        margins.append(max(0, augmented_score + delta - gold_score))
    objective = StructuredObjective(samples, config).evaluate(theta)
    if not isclose(objective.diagnostics.mean_hinge, sum(margins) / len(samples), rel_tol=0, abs_tol=1e-12):
        raise ValueError("The full-batch surrogate disagrees with independently assembled hinges")
    metrics = evaluate(model, samples)
    return {"mode": "integration_probe", "partition": "train", "model_encoder": encoder,
            "utterance_ids": list(probe_ids), "dataset_sha256": dataset_digest, "split_manifest_sha256": split_digest,
            "cache_key": cache.metadata["cache_key"], "cache_rows": len(cache.matrix), "gradient_parameters": len(objective.gradient),
            "evaluation_levels": sorted(metrics), "evaluation_utterances": metrics["joint"]["strict_all"]["denominator"],
            "transformer_imported": "sentence_transformers" in sys.modules, "optimizer_invoked": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=[item.identifier for item in ENCODERS], default=ENCODERS[0].identifier)
    args = parser.parse_args()
    print("VALIDATION_RESULT " + json.dumps({"core_pipeline": verify_core(args.encoder)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
