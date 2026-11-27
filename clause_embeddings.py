"""Frozen E1 clause representations and self-validating persistent caches."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np

from preprocessing import Clause


DIMENSION = 384
DTYPE = np.dtype("float64")
NORM_ATOL = 1e-12
EQUIVALENCE_RTOL = 1e-5
EQUIVALENCE_ATOL = 1e-6
CACHE_FILES = ("embeddings.npy", "clause_index.json", "metadata.json")
NORMALIZATION = {"method": "l2", "axis": 1, "before_normalization_dtype": "float64"}


class EmbeddingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    identifier: str
    revision: str
    max_tokens: int
    batch_size: int = 64

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise EmbeddingError("Encoder revision must be an exact 40-character commit SHA")
        if self.max_tokens <= 0 or self.batch_size <= 0:
            raise EmbeddingError("Encoder max_tokens and batch_size must be positive")

    @property
    def directory_name(self):
        return self.identifier.rsplit("/", 1)[-1]

    def encoding_configuration(self):
        return {"backend": "sentence-transformers/torch", "device_policy": "auto_accelerator_or_cpu",
                "batch_size": self.batch_size, "max_tokens_with_special_tokens": self.max_tokens,
                "inference_dtype": "float32", "prompt": "", "text_input": "exact_independent_clause",
                "model_encode_normalize_embeddings": False, "truncation": "model_default"}


ENCODERS = (
    EncoderConfig("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 256),
    EncoderConfig("sentence-transformers/all-MiniLM-L12-v2", "a50ef00143b4d5391434df20ae11632588ac25be", 128),
)


@dataclass(frozen=True, slots=True)
class ClauseIndex:
    texts: tuple[str, ...]
    utterance_rows: dict[int, tuple[int, ...]]

    @classmethod
    def from_clauses(cls, utterances: Mapping[int, Sequence[Clause]]):
        by_text, rows_by_utterance = {}, {}
        for utterance_id, clauses in utterances.items():
            if type(utterance_id) is not int or not clauses:
                raise EmbeddingError(f"Invalid clause sequence for utterance {utterance_id!r}")
            rows = []
            for position, clause in enumerate(clauses):
                if clause.position != position or not isinstance(clause.text, str):
                    raise EmbeddingError(f"Invalid clause text or position in utterance {utterance_id}")
                rows.append(by_text.setdefault(clause.text, len(by_text)))
            rows_by_utterance[utterance_id] = tuple(rows)
        if not by_text:
            raise EmbeddingError("The clause index must contain at least one clause")
        return cls(tuple(by_text), rows_by_utterance)

    @property
    def occurrences(self):
        return sum(map(len, self.utterance_rows.values()))

    def payload(self):
        return {"unique_texts": self.texts,
                "utterances": [{"utterance_id": key, "rows": rows}
                               for key, rows in self.utterance_rows.items()]}

    @classmethod
    def read(cls, data):
        try:
            texts, utterances = data["unique_texts"], data["utterances"]
            if (not isinstance(texts, list) or not texts or any(not isinstance(text, str) for text in texts)
                    or len(set(texts)) != len(texts) or not isinstance(utterances, list)):
                raise ValueError("invalid unique texts or utterances")
            by_id = {}
            for entry in utterances:
                utterance_id, rows = entry["utterance_id"], entry["rows"]
                if type(utterance_id) is not int or utterance_id in by_id or not isinstance(rows, list) or not rows:
                    raise ValueError("invalid or duplicate utterance entry")
                if any(type(row) is not int or not 0 <= row < len(texts) for row in rows):
                    raise ValueError("embedding row outside the matrix")
                by_id[utterance_id] = tuple(rows)
            if tuple(dict.fromkeys(row for rows in by_id.values() for row in rows)) != tuple(range(len(texts))):
                raise ValueError("rows do not cover unique texts in first-occurrence order")
            return cls(tuple(texts), by_id)
        except (KeyError, TypeError, ValueError) as error:
            raise EmbeddingError(f"Invalid clause index: {error}") from error


def _norms(matrix, rows):
    if matrix.shape != (rows, DIMENSION):
        raise EmbeddingError(f"Expected an embedding matrix of shape {(rows, DIMENSION)}, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise EmbeddingError("Non-finite clause embedding")
    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all():
        raise EmbeddingError("Non-finite clause embedding norm")
    if np.any(norms == 0):
        raise EmbeddingError("Zero-norm clause embedding")
    return norms


def normalize_embeddings(raw, rows):
    matrix = np.asarray(raw, dtype=DTYPE)
    normalized = matrix / _norms(matrix, rows)[:, None]
    norm_statistics(normalized, rows)
    return normalized


def norm_statistics(matrix, rows):
    if matrix.dtype != DTYPE:
        raise EmbeddingError(f"Expected float64 embeddings, got {matrix.dtype}")
    norms = _norms(matrix, rows)
    error = float(np.max(np.abs(norms - 1.0)))
    if error > NORM_ATOL:
        raise EmbeddingError(f"Embeddings are not unit-normalized (maximum L2 deviation {error:g})")
    return {"min": float(norms.min()), "max": float(norms.max()), "mean": float(norms.mean()),
            "std": float(norms.std()), "max_abs_unit_deviation": error}


def assert_equivalent(cached, fresh):
    if cached.shape != fresh.shape or not np.allclose(cached, fresh, rtol=EQUIVALENCE_RTOL, atol=EQUIVALENCE_ATOL):
        raise EmbeddingError("Cached and uncached embeddings differ outside the defined tolerance")
    return float(np.max(np.abs(cached - fresh)))


@dataclass(frozen=True, slots=True)
class EmbeddingCache:
    index: ClauseIndex
    matrix: np.ndarray
    metadata: dict

    def for_utterance(self, utterance_id: int):
        """Return the original ordered, position-preserving float64 matrix."""
        return self.matrix[list(self.index.utterance_rows[utterance_id])]


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _identity(config, dataset_sha256, index_sha256):
    return {"schema_version": 1, "encoder_identifier": config.identifier, "model_revision": config.revision,
            "encoding_configuration": config.encoding_configuration(), "normalization": NORMALIZATION,
            "dataset_sha256": dataset_sha256, "clause_index_sha256": index_sha256,
            "embedding_dimension": DIMENSION, "dtype": DTYPE.name}


def _cache_key(identity):
    return sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_cache(directory: Path, config: EncoderConfig, dataset_sha256: str,
               expected_index: ClauseIndex | None = None, *, memory_map: bool = False) -> EmbeddingCache:
    """Validate the cache using only persisted artifacts and the requested identity."""
    try:
        metadata = json.loads((directory / "metadata.json").read_bytes().decode("utf-8"))
        if not isinstance(metadata, dict):
            raise EmbeddingError("Cache metadata must be a JSON object")
        index_bytes = (directory / "clause_index.json").read_bytes()
        identity = _identity(config, dataset_sha256, sha256(index_bytes).hexdigest())
        for key, value in identity.items():
            if metadata.get(key) != value:
                raise EmbeddingError(f"Cache mismatch in {key} at {directory}")
        if metadata.get("cache_key") != _cache_key(identity):
            raise EmbeddingError(f"Invalid cache identity at {directory}")
        index = ClauseIndex.read(json.loads(index_bytes.decode("utf-8")))
        if expected_index is not None and index.payload() != expected_index.payload():
            raise EmbeddingError(f"Clause text or occurrence index differs at {directory}")
        if (metadata.get("unique_clause_texts") != len(index.texts)
                or metadata.get("clause_occurrences") != index.occurrences):
            raise EmbeddingError(f"Cache index counts differ at {directory}")
        matrix_path = directory / "embeddings.npy"
        if _file_sha256(matrix_path) != metadata.get("embedding_matrix_sha256"):
            raise EmbeddingError(f"Embedding matrix checksum mismatch at {directory}")
        matrix = np.load(matrix_path, allow_pickle=False, mmap_mode="r" if memory_map else None)
        if not isinstance(matrix, np.ndarray):
            matrix.close()
            raise EmbeddingError(f"Expected a NumPy matrix at {directory}")
        if memory_map:
            if matrix.shape != (len(index.texts), DIMENSION) or matrix.dtype != DTYPE:
                raise EmbeddingError(f"Incorrect mapped cache shape or dtype at {directory}")
            for start in range(0, len(matrix), 256):
                block = matrix[start:start + 256]
                norm_statistics(block, len(block))
        else:
            norm_statistics(matrix, len(index.texts))
        if (not isinstance(metadata.get("device"), str) or not metadata["device"]
                or not isinstance(metadata.get("software_versions"), dict)
                or not isinstance(metadata.get("validation"), dict)
                or not isinstance(metadata.get("truncation"), dict)
                or not isinstance(metadata.get("encoding_duration_seconds"), (int, float))):
            raise EmbeddingError(f"Incomplete encoding metadata at {directory}")
        matrix.setflags(write=False)
        return EmbeddingCache(index, matrix, metadata)
    except EmbeddingError:
        raise
    except (OSError, ValueError, TypeError, EOFError) as error:
        raise EmbeddingError(f"Cannot load embedding cache at {directory}: {error}") from error


def _truncation_report(token_lengths, index, config):
    if len(token_lengths) != len(index.texts) or any(type(length) is not int or length <= 0 for length in token_lengths):
        raise EmbeddingError("Tokenizer lengths do not cover every unique clause")
    truncated = [{"row": row, "tokens_before_truncation": length, "tokens_kept": config.max_tokens}
                 for row, length in enumerate(token_lengths) if length > config.max_tokens]
    occurrence_counts = Counter(row for rows in index.utterance_rows.values() for row in rows)
    return {"max_input_tokens": max(token_lengths), "unique_truncated": len(truncated),
            "truncated_occurrences": sum(occurrence_counts[item["row"]] for item in truncated),
            "rows": truncated}


def build_or_load_cache(directory: Path, config: EncoderConfig, dataset_sha256: str,
                        index: ClauseIndex, encoder_factory):
    """Build once from exact unique texts, or reuse a verified cache before loading any model."""
    if directory.exists():
        return load_cache(directory, config, dataset_sha256, index), "reused"

    encoder = encoder_factory(config)
    before = encoder.frozen_state()
    started = perf_counter()
    raw, lengths = encoder.encode(index.texts)
    elapsed = perf_counter() - started
    matrix = normalize_embeddings(raw, len(index.texts))
    truncation = _truncation_report(lengths, index, config)
    # These two synthetic probes are deliberately outside the dataset cache build.
    probes = (" E1 reproducibility fixture, A! ", "Clause cache check?\t")
    if any(probe in index.texts for probe in probes):
        raise EmbeddingError("Reproducibility fixture overlaps the dataset")
    probe_a, _ = encoder.encode(probes)
    probe_b, _ = encoder.encode(probes)
    probe_difference = assert_equivalent(normalize_embeddings(probe_a, len(probes)),
                                         normalize_embeddings(probe_b, len(probes)))
    if encoder.frozen_state() != before:
        raise EmbeddingError("Encoder parameters changed during embedding generation")

    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent / f".embedding-{uuid4().hex}"
    staging.mkdir()
    try:
        index_bytes = _json_bytes(index.payload())
        identity = _identity(config, dataset_sha256, sha256(index_bytes).hexdigest())
        (staging / "clause_index.json").write_bytes(index_bytes)
        np.save(staging / "embeddings.npy", matrix, allow_pickle=False)
        matrix_difference = assert_equivalent(np.load(staging / "embeddings.npy", allow_pickle=False), matrix)
        metadata = {**identity, "cache_key": _cache_key(identity),
                    "embedding_matrix_sha256": _file_sha256(staging / "embeddings.npy"),
                    "unique_clause_texts": len(index.texts), "clause_occurrences": index.occurrences,
                    "device": encoder.device, "software_versions": encoder.software_versions,
                    "encoding_duration_seconds": elapsed, "truncation": truncation,
                    "validation": {"encoder_parameters_unchanged": True,
                                   "probe_repeat_max_abs_difference": probe_difference,
                                   "cached_uncached_max_abs_difference": matrix_difference,
                                   "equivalence_rtol": EQUIVALENCE_RTOL, "equivalence_atol": EQUIVALENCE_ATOL,
                                   "unit_norm_atol": NORM_ATOL}}
        (staging / "metadata.json").write_bytes(_json_bytes(metadata))
        validated = load_cache(staging, config, dataset_sha256, index)
        staging.rename(directory)
        return validated, "created"
    finally:
        if staging.exists():
            for name in CACHE_FILES:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()


class SentenceTransformerEncoder:
    """Adapter that sends only exact clause texts to a pinned pretrained model."""

    def __init__(self, model, torch, config):
        self.model, self.torch, self.config = model, torch, config
        self.model.float().requires_grad_(False).eval()
        embedding_dimension = getattr(model, "get_embedding_dimension", None)
        if embedding_dimension is None:
            embedding_dimension = model.get_sentence_embedding_dimension
        if embedding_dimension() != DIMENSION or model.max_seq_length != config.max_tokens:
            raise EmbeddingError("Model dimension or maximum token length differs from the pinned E1 configuration")
        self.device = str(self.model.device)

    @property
    def software_versions(self):
        result = {name: version(name) for name in ("numpy", "torch", "sentence-transformers", "transformers",
                                                   "tokenizers", "huggingface-hub", "safetensors")}
        result.update(python=sys.version.split()[0], cuda=self.torch.version.cuda,
                      cpu_threads=self.torch.get_num_threads())
        if self.device.startswith("cuda"):
            result["gpu_name"] = self.torch.cuda.get_device_name(self.model.device)
        return result

    def frozen_state(self):
        if any(module.training for module in self.model.modules()) or any(
                param.requires_grad or param.grad is not None for param in self.model.parameters()):
            raise EmbeddingError("Encoder must remain frozen and in evaluation mode")
        digest = sha256()
        for param in self.model.parameters():
            digest.update(param.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def encode(self, texts):
        exact_texts = list(texts)
        lengths = []
        with self.torch.inference_mode():
            for start in range(0, len(exact_texts), self.config.batch_size):
                batch = exact_texts[start:start + self.config.batch_size]
                tokens = self.model.tokenizer(batch, add_special_tokens=True, truncation=False, padding=False,
                                              verbose=False)
                lengths.extend(len(ids) for ids in tokens["input_ids"])
            matrix = self.model.encode(exact_texts, batch_size=self.config.batch_size, prompt="",
                                       convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        return matrix, lengths
