from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from build_embedding_cache import validated_clause_inputs
from clause_embeddings import (
    DIMENSION,
    ENCODERS,
    EQUIVALENCE_ATOL,
    EQUIVALENCE_RTOL,
    NORM_ATOL,
    ClauseIndex,
    EmbeddingError,
    SentenceTransformerEncoder,
    assert_equivalent,
    build_or_load_cache,
    load_cache,
    normalize_embeddings,
)
from preprocessing import Clause
from validate_dataset import PROJECT


DATASET_SHA = sha256(b"fixture corpus").hexdigest()
CONFIG = replace(ENCODERS[0], max_tokens=4, batch_size=2)
ROOT = Path(__file__).resolve().parent


def raw_vectors(texts):
    return np.array([np.frombuffer(sha256(text.encode()).digest() * 12, dtype=np.uint8)
                     for text in texts], dtype=np.float32)


class FixtureEncoder:
    device = "cpu"
    software_versions = {"fixture": "1"}

    def __init__(self):
        self.calls = []

    def frozen_state(self):
        return "unchanged"

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return raw_vectors(texts), [len(text.split()) + 2 for text in texts]


class AdapterModel(torch.nn.Module):
    max_seq_length = CONFIG.max_tokens

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, DIMENSION)
        self.forwarded = []
        self.tokenized = []

    @property
    def device(self):
        return self.layer.weight.device

    def get_sentence_embedding_dimension(self):
        return DIMENSION

    def tokenizer(self, texts, **kwargs):
        self.tokenized.append((tuple(texts), kwargs, torch.is_grad_enabled()))
        return {"input_ids": [[1] * (len(text.split()) + 2) for text in texts]}

    def encode(self, texts, **kwargs):
        self.forwarded.append((tuple(texts), kwargs, self.training, torch.is_grad_enabled()))
        return self.layer(torch.ones((len(texts), 1))).numpy()


def fixture_index():
    return ClauseIndex.from_clauses({
        7: (Clause(0, "  Read This!\t"), Clause(1, "a very long clause?"), Clause(2, "  Read This!\t")),
        4: (Clause(0, "a very long clause?"), Clause(1, "read this!")),
    })


class EmbeddingTests(unittest.TestCase):
    def test_float64_dimension_and_unit_norm(self):
        matrix = normalize_embeddings(raw_vectors(["one", "two"]), 2)
        self.assertEqual(matrix.shape, (2, DIMENSION))
        self.assertEqual(matrix.dtype, np.float64)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=0, atol=NORM_ATOL)

    def test_rejects_wrong_shape_non_finite_and_zero_norm(self):
        cases = ((np.zeros((1, DIMENSION - 1)), "shape"), (np.zeros((1, DIMENSION)), "Zero-norm"),
                 (np.full((1, DIMENSION), np.nan), "Non-finite"),
                 (np.full((1, DIMENSION), np.inf), "Non-finite"))
        for matrix, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(EmbeddingError, message):
                normalize_embeddings(matrix, 1)

    def test_adapter_freezes_parameters_and_passes_exact_text(self):
        model = AdapterModel()
        original = tuple(param.detach().clone() for param in model.parameters())
        encoder = SentenceTransformerEncoder(model, torch, CONFIG)
        before = encoder.frozen_state()
        texts = (" A Question?   ", "\tSecond!\n")
        a, lengths = encoder.encode(texts)
        b, _ = encoder.encode(texts)
        self.assertEqual(lengths, [4, 3])
        self.assertEqual(model.forwarded[0][0], texts)
        self.assertEqual(model.forwarded[0][1]["prompt"], "")
        self.assertEqual(model.forwarded[0][1]["batch_size"], CONFIG.batch_size)
        self.assertEqual(model.forwarded[0][2:], (False, False))
        self.assertEqual(model.tokenized[0][0], texts)
        self.assertFalse(model.tokenized[0][2])
        for param, original_value in zip(model.parameters(), original):
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(param, original_value))
        self.assertEqual(encoder.frozen_state(), before)
        np.testing.assert_allclose(a, b, rtol=EQUIVALENCE_RTOL, atol=EQUIVALENCE_ATOL)

    def test_cached_equivalence_uses_defined_tolerances(self):
        fresh = normalize_embeddings(raw_vectors(["a"]), 1)
        close = fresh.copy()
        close[0, 0] += EQUIVALENCE_ATOL / 2
        self.assertLess(assert_equivalent(close, fresh), EQUIVALENCE_ATOL)
        close[0, 0] += 0.001
        with self.assertRaisesRegex(EmbeddingError, "outside the defined tolerance"):
            assert_equivalent(close, fresh)


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=ROOT)
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name) / "encoder"
        self.index = fixture_index()
        self.encoder = FixtureEncoder()

    def build(self):
        return build_or_load_cache(self.directory, CONFIG, DATASET_SHA, self.index, lambda _: self.encoder)

    def test_deterministic_exact_index_and_occurrence_positions(self):
        self.assertEqual(self.index, fixture_index())
        self.assertEqual(self.index.texts, ("  Read This!\t", "a very long clause?", "read this!"))
        self.assertEqual(self.index.utterance_rows, {7: (0, 1, 0), 4: (1, 2)})
        self.assertEqual(self.index.occurrences, 5)
        with self.assertRaisesRegex(EmbeddingError, "position"):
            ClauseIndex.from_clauses({1: (Clause(5, "Bad position."),)})

    def test_duplicate_cache_reuse_and_cached_uncached_equivalence(self):
        cached, status = self.build()
        self.assertEqual(status, "created")
        self.assertEqual(self.encoder.calls[0], self.index.texts)
        self.assertEqual(len(self.encoder.calls), 3)  # Corpus once, two independent synthetic probes.
        self.assertFalse(set(self.index.texts) & set(self.encoder.calls[1]))
        self.assertEqual(cached.metadata["truncation"]["rows"],
                         [{"row": 1, "tokens_before_truncation": 6, "tokens_kept": 4}])
        self.assertEqual(cached.metadata["truncation"]["truncated_occurrences"], 2)
        for utterance_id, rows in self.index.utterance_rows.items():
            fresh = normalize_embeddings(raw_vectors([self.index.texts[row] for row in rows]), len(rows))
            np.testing.assert_allclose(cached.for_utterance(utterance_id), fresh,
                                       rtol=EQUIVALENCE_RTOL, atol=EQUIVALENCE_ATOL)

        def must_not_load(_):
            self.fail("A valid persistent cache must bypass encoder invocation")

        reused, status = build_or_load_cache(self.directory, CONFIG, DATASET_SHA, self.index, must_not_load)
        self.assertEqual(status, "reused")
        np.testing.assert_array_equal(reused.for_utterance(7), cached.for_utterance(7))

    def test_loads_in_a_new_process_without_model_import(self):
        self.build()
        program = """
import sys
from dataclasses import replace
from pathlib import Path
from clause_embeddings import ENCODERS, load_cache
config = replace(ENCODERS[0], max_tokens=4, batch_size=2)
cache = load_cache(Path(sys.argv[1]), config, sys.argv[2])
assert 'sentence_transformers' not in sys.modules
assert cache.for_utterance(7).shape == (3, 384)
assert cache.index.utterance_rows[7] == (0, 1, 0)
"""
        run = subprocess.run([sys.executable, "-B", "-c", program, str(self.directory), DATASET_SHA],
                             cwd=PROJECT, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_rejects_changed_revision_configuration_dataset_and_text(self):
        original, _ = self.build()
        for config, key in ((replace(CONFIG, revision="0" * 40), "model_revision"),
                            (replace(CONFIG, batch_size=3), "encoding_configuration"),
                            (replace(CONFIG, max_tokens=8), "encoding_configuration")):
            with self.subTest(key=key), self.assertRaisesRegex(EmbeddingError, key):
                load_cache(self.directory, config, DATASET_SHA)
        with self.assertRaisesRegex(EmbeddingError, "dataset_sha256"):
            load_cache(self.directory, CONFIG, "a" * 64)
        changed = ClauseIndex.from_clauses({7: (Clause(0, "read this!"),)})
        with self.assertRaisesRegex(EmbeddingError, "occurrence index differs"):
            load_cache(self.directory, CONFIG, DATASET_SHA, changed)
        second, _ = build_or_load_cache(self.directory.with_name("other"), CONFIG, DATASET_SHA, changed,
                                        lambda _: self.encoder)
        self.assertNotEqual(original.metadata["cache_key"], second.metadata["cache_key"])

    def test_rejects_corrupted_matrix_index_or_metadata(self):
        self.build()
        for file, error in (("embeddings.npy", "matrix checksum"), ("clause_index.json", "clause_index_sha256"),
                            ("metadata.json", "Cannot load embedding cache")):
            path = self.directory / file
            before = path.read_bytes()
            path.write_bytes(before + b"corruption")
            with self.subTest(file=file), self.assertRaisesRegex(EmbeddingError, error):
                load_cache(self.directory, CONFIG, DATASET_SHA)
            path.write_bytes(before)


class DatasetCoverageTests(unittest.TestCase):
    def test_all_validated_clause_occurrences_and_exact_original_text(self):
        index, digest, _, counts = validated_clause_inputs(PROJECT)
        self.assertEqual(index.occurrences, 4029)
        self.assertEqual(counts, {"train": 2819, "validation": 398, "test": 812})
        source = (PROJECT / "dataset_with_tree.jsonl").read_bytes()
        self.assertEqual(sha256(source).hexdigest(), digest)

        def original_leaves(node):
            if not node["children"]:
                yield node["text"]
            for child in node["children"]:
                yield from original_leaves(child)

        records = [json.loads(line) for line in source.decode("utf-8").split("\n") if line.strip()]
        for record in records:
            texts = [index.texts[row] for row in index.utterance_rows[record["id"]]]
            self.assertEqual(texts, list(original_leaves(record)))


if __name__ == "__main__":
    unittest.main()
