"""Portable configuration, integrity checks, and deterministic experiment plans."""

from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
ENCODERS = ("sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L12-v2")
OPTIMIZER = {"method": "L-BFGS-B", "jac": True, "bounds": None, "maxiter": 100, "maxfun": 1000,
             "maxcor": 10, "maxls": 20, "ftol": 1e-6, "gtol": 1e-5}
SEEDS = (42, 123, 2026)
VALUES = {"beta": (0.5, 1.0, 2.0), "gamma": (0.25, 0.5, 1.0), "lambda": (1e-5, 1e-4, 1e-3)}
STAGES = ("baseline", "beta", "gamma", "lambda", "encoder")
FINAL_SELECTIONS = {"encoder", "grid"}
SOURCE_FILES = ("experiment_plan.py", "run_store.py", "experiment_runner.py", "experiment_worker.py",
                "preprocessing.py", "validate_dataset.py", "build_embedding_cache.py", "clause_embeddings.py",
                "recursive_model.py", "decoding.py", "structured_training.py", "evaluation.py")
PREPROCESSING = Path("outputs/preprocessing")
VALIDATION = Path("outputs/implementation_validation")
SPLIT = PREPROCESSING / "split_manifest.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checksum(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def cache_directory(project, encoder):
    if encoder not in ENCODERS:
        raise ValueError("Expected an approved E1 encoder identifier")
    return project / "cache" / "embeddings" / encoder.rsplit("/", 1)[-1]


def verified_inputs(project):
    """Verify the approved Phase 3.7 handoff without importing the numerical stack."""
    resolution = read_json(project / VALIDATION / "phase_3_7_integrity_resolution.json")
    report = read_json(project / VALIDATION / "consolidated_report_resolved.json")
    if (resolution.get("status") != "passed" or report.get("ready_for_phase_3_8") is not True
            or report.get("complete_suite_tests_passed") != 59 or resolution.get("remaining_blockers") != []
            or report.get("mathematical_or_implementation_blockers") != []):
        raise ValueError("Phase 3.7 acceptance and integrity resolution are required")
    for name, expected in resolution["archived_reports_sha256"].items():
        if Path(name).name != name or checksum(project / VALIDATION / name) != expected:
            raise ValueError(f"Archived Phase 3.7 evidence differs: {name}")
    expected = resolution["integrity_sha256"]
    manuscript = resolution["researcher_confirmation"]
    if (manuscript["path"] != "manuscript/draft-paper-en-v4.docx"
            or manuscript["authoritative_sha256"] != expected[manuscript["path"]]
            or report["data_and_cache_integrity"]["authoritative_manuscript_sha256"] != expected[manuscript["path"]]):
        raise ValueError("Approved manuscript records disagree")
    required = ("SPECIFICATION.md", manuscript["path"], "dataset_with_tree.jsonl", SPLIT.as_posix())
    for name in required:
        if checksum(project / name) != expected[name]:
            raise ValueError(f"Protected input checksum differs: {name}")
    dataset_hash, split_hash = expected["dataset_with_tree.jsonl"], expected[SPLIT.as_posix()]
    manifest = read_json(project / SPLIT)
    validation = read_json(project / PREPROCESSING / "validation_report.json")
    if (manifest.get("dataset_sha256") != dataset_hash or validation.get("dataset_sha256") != dataset_hash
            or validation.get("status") != "passed" or validation.get("discrepancies") != []
            or (project / PREPROCESSING / "dataset.sha256").read_text(encoding="utf-8").split()[0] != dataset_hash):
        raise ValueError("Phase 3.1 validation does not match the approved dataset")
    partitions = manifest["partitions"]
    if set(partitions) != {"train", "validation", "test"} or not all(
            isinstance(rows, list) and rows and all(type(item) is int for item in rows) for rows in partitions.values()):
        raise ValueError("Invalid immutable partition manifest")
    ids = [item for rows in partitions.values() for item in rows]
    if len(ids) != len(set(ids)) or len(ids) != validation["counts"]["utterances"]:
        raise ValueError("Immutable split coverage is invalid")

    caches = {}
    for encoder in ENCODERS:
        directory = cache_directory(project, encoder)
        observed = {}
        for name in ("embeddings.npy", "clause_index.json", "metadata.json"):
            path = directory / name
            observed[name] = checksum(path)
            if observed[name] != expected[path.relative_to(project).as_posix()]:
                raise ValueError(f"Protected cache checksum differs: {path.name} for {encoder}")
        metadata = read_json(directory / "metadata.json")
        if (metadata["encoder_identifier"] != encoder or metadata["dataset_sha256"] != dataset_hash
                or metadata["embedding_matrix_sha256"] != observed["embeddings.npy"]
                or metadata["clause_index_sha256"] != observed["clause_index.json"]
                or metadata["dtype"] != "float64" or metadata["embedding_dimension"] != 384):
            raise ValueError(f"Cache metadata disagrees with protected inputs: {encoder}")
        caches[encoder] = {"revision": metadata["model_revision"], "cache_key": metadata["cache_key"],
                           "checksum": fingerprint(observed), "files_sha256": observed}
    code = {name: checksum(project / name) for name in SOURCE_FILES}
    return {"dataset_sha256": dataset_hash, "split_manifest_sha256": split_hash,
            "code_sha256": fingerprint(code), "code_files_sha256": code, "caches": caches,
            "partition_sizes": {name: len(rows) for name, rows in partitions.items()},
            "authoritative_manuscript_sha256": manuscript["authoritative_sha256"]}


def validate_config(value):
    if not isinstance(value, dict) or set(value) != {"model", "encoder", "beta", "gamma", "lambda", "seed", "optimizer"}:
        raise ValueError("Expected model, encoder, beta, gamma, lambda, seed and optimizer fields")
    if value["model"] != "P1" or value["encoder"] not in ENCODERS:
        raise ValueError("Only P1 and the approved E1 encoders are supported")
    if type(value["seed"]) is not int or value["seed"] not in SEEDS:
        raise ValueError("Expected initialization seed 42, 123 or 2026")
    if not isinstance(value["optimizer"], dict) or fingerprint(value["optimizer"]) != fingerprint(OPTIMIZER):
        raise ValueError("Optimizer settings must match O1 exactly")
    for key, values in VALUES.items():
        if type(value[key]) not in (int, float) or value[key] not in values:
            raise ValueError(f"Unapproved {key} value")
    return {**value, **{key: float(value[key]) for key in VALUES}, "optimizer": OPTIMIZER.copy()}


def make_job(config, inputs, *, order=0, smoke_size=None):
    config = validate_config(config)
    if type(order) is not int or order < 0:
        raise ValueError("Configuration order must be a nonnegative integer")
    if smoke_size is not None and (type(smoke_size) is not int or not 1 <= smoke_size <= 16):
        raise ValueError("Smoke size must be 1 to 16 utterances per train/validation partition")
    cache = inputs["caches"][config["encoder"]]
    identity = {"configuration": config, "smoke_size": smoke_size,
                "encoder_revision": cache["revision"], "embedding_cache_sha256": cache["checksum"],
                **{key: inputs[key] for key in ("dataset_sha256", "split_manifest_sha256", "code_sha256")}}
    return {**identity, "configuration_identity": fingerprint(identity), "order": order}


def check_job(job, inputs):
    expected = make_job(job["configuration"], inputs, order=job["order"], smoke_size=job["smoke_size"])
    if fingerprint(expected) != fingerprint(job):
        raise ValueError("Job identity, approved inputs or source fingerprint differ")
    return expected


def build_plan(project, inputs, kind, *, previous=None):
    configuration_dir = project / "configs"
    baseline = validate_config(read_json(configuration_dir / "baseline.json"))
    if baseline != {"model": "P1", "encoder": ENCODERS[0], "beta": 1.0, "gamma": 0.5,
                    "lambda": 1e-4, "seed": 42, "optimizer": OPTIMIZER}:
        raise ValueError("Baseline configuration differs from O1")
    staged = read_json(configuration_dir / "staged.json")
    if staged != {"stages": list(STAGES), "candidates": {key: list(values) for key, values in VALUES.items()},
                  "encoders": list(ENCODERS), "seed": 42}:
        raise ValueError("The staged search configuration differs from O1")
    if kind == "baseline":
        choices = [baseline]
    elif kind == "grid":
        grid = read_json(configuration_dir / "proposed_grid.json")
        if grid != {"policy": "proposed", "encoders": list(ENCODERS),
                    "candidates": {key: list(values) for key, values in VALUES.items()}, "seed": 42}:
            raise ValueError("The proposed grid differs from the approved candidate inventory")
        choices = [{**baseline, "encoder": encoder, "beta": beta, "gamma": gamma, "lambda": strength}
                   for encoder, beta, gamma, strength in product(grid["encoders"], *VALUES.values())]
    elif kind in (*STAGES[1:], "repetitions"):
        predecessor = "encoder" if kind == "repetitions" else STAGES[STAGES.index(kind) - 1]
        accepted = {predecessor, "grid"} if kind == "repetitions" else {predecessor}
        if previous is None or previous.get("kind") not in accepted:
            raise ValueError(f"A validated selection from stage {predecessor} is required")
        winner = check_job(previous["winner"], inputs)
        if winner["smoke_size"] is not None:
            raise ValueError("Smoke results are ineligible for study selection")
        config = winner["configuration"]
        if kind == "repetitions":
            repetitions = read_json(configuration_dir / "repetitions.json")
            if repetitions != {"initialization_seeds": list(SEEDS), "reuse_fixed_split": True}:
                raise ValueError("Final seed inventory differs from O1")
            choices = [{**config, "seed": seed} for seed in SEEDS]
        else:
            candidates = ENCODERS if kind == "encoder" else VALUES[kind]
            choices = [{**config, kind: candidate, "seed": 42} for candidate in candidates]
    else:
        raise ValueError(f"Unknown plan kind: {kind}")
    jobs = [make_job(config, inputs, order=order) for order, config in enumerate(choices)]
    if kind == "grid" and len({job["configuration_identity"] for job in jobs}) != 54:
        raise ValueError("The proposed grid must have exactly 54 distinct configurations")
    return {"kind": kind, "policy": "proposed" if kind == "grid" else "approved_design", "jobs": jobs}
