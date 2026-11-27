from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiment_plan import PROJECT, SEEDS, build_plan, checksum, make_job, read_json, validate_config, verified_inputs
from experiment_runner import (MIB, PROFILES, Resources, finalize_selection, monitor, schedule, select_plan,
                               thread_environment, validate_plan)
from experiment_worker import finalized_model, load_examples, train_worker
from run_store import (PARAMETER_COUNT, BusyRun, RunStore, _atomic, load_checkpoint, save_checkpoint,
                       write_json, write_parameters)


ROOT = Path(__file__).resolve().parent


def metrics(joint, internal, rootless):
    return {"joint": {"non_null": {"f1": {"value": joint}}, "internal_non_null": {"f1": {"value": internal}}},
            "structure": {"excluding_root": {"f1": {"value": rootless}}}}


def fixture_terminal(store, job, status, value=None, warm=None):
    with store.own(job["configuration_identity"]):
        attempt, _ = store.begin(job, warm)
        for name in ("history.json", "diagnostics.json", "environment.json", "usage.json"):
            write_json(attempt / name, {})
        (attempt / "run.log").write_text("Synthetic fixture\n", encoding="utf-8")
        write_json(attempt / "termination.json", {"status": status})
        if status in {"success", "budget_limited"}:
            write_parameters(attempt / "model.npy", np.zeros(PARAMETER_COUNT, dtype=np.float64))
            write_json(attempt / "validation.json", value or metrics(.5, .4, .6))
        store.commit(attempt, job, status)
        return attempt


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = verified_inputs(PROJECT)
        cls.baseline = read_json(PROJECT / "configs/baseline.json")

    def test_configuration_checks_and_fixed_grid(self):
        for update in ({"beta": 3.0}, {"gamma": np.nan}, {"seed": True}, {"model": "B2"},
                       {"optimizer": {**self.baseline["optimizer"], "maxiter": 2}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_config({**self.baseline, **update})
        plan = build_plan(PROJECT, self.inputs, "grid")
        self.assertEqual(plan, validate_plan(plan, self.inputs))
        self.assertEqual(plan["policy"], "proposed")
        self.assertEqual(len({row["configuration_identity"] for row in plan["jobs"]}), 54)
        self.assertEqual(set(Counter(row["configuration"]["seed"] for row in plan["jobs"]).values()), {54})
        with self.assertRaisesRegex(ValueError, "policy"):
            validate_plan({**plan, "policy": "approved_design"}, self.inputs)

    def test_identity_platform_neutral_and_sensitive_to_inputs(self):
        left = make_job(self.baseline, self.inputs)
        reordered = dict(reversed(list(self.baseline.items())))
        right = make_job(reordered, self.inputs, order=2)
        self.assertEqual(left["configuration_identity"], right["configuration_identity"])
        changed = {**self.inputs, "split_manifest_sha256": "a" * 64}
        self.assertNotEqual(left["configuration_identity"], make_job(self.baseline, changed)["configuration_identity"])
        self.assertNotEqual(left["configuration_identity"], make_job(self.baseline, self.inputs, smoke_size=2)["configuration_identity"])
        with TemporaryDirectory(dir=ROOT, prefix="portable root ") as temporary:
            folder = Path(temporary) / "outputs with spaces"
            path = RunStore(folder).configuration_path(left["configuration_identity"])
            self.assertEqual(path.parent.parent, folder)
            self.assertNotIn(str(PROJECT), json.dumps(left))

    def test_approved_axis_order_and_repetitions(self):
        job = make_job(self.baseline, self.inputs)
        for previous, kind, axis, expected in (("baseline", "beta", "beta", [.5, 1., 2.]),
                                             ("beta", "gamma", "gamma", [.25, .5, 1.]),
                                             ("gamma", "lambda", "lambda", [1e-5, 1e-4, 1e-3]),
                                             ("encoder", "repetitions", "seed", list(SEEDS))):
            plan = build_plan(PROJECT, self.inputs, kind, previous={"kind": previous, "winner": job})
            self.assertEqual([row["configuration"][axis] for row in plan["jobs"]], expected)
            self.assertEqual(validate_plan(plan, self.inputs), plan)

    def test_real_cache_reused_read_only_and_no_encoder_import(self):
        job = make_job(self.baseline, self.inputs, smoke_size=2)
        (examples,) = load_examples(PROJECT, job, ("train",))
        self.assertEqual(len(examples), 2)
        matrix = examples[0].cache.matrix
        self.assertIsInstance(matrix, np.memmap)
        self.assertEqual(matrix.mode, "r")
        self.assertFalse(matrix.flags.writeable)
        self.assertEqual(examples[0].embeddings.shape[-1], 384)
        self.assertNotIn("sentence_transformers", sys.modules)
        self.assertEqual(verified_inputs(PROJECT), self.inputs)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = verified_inputs(PROJECT)
        cls.config = read_json(PROJECT / "configs/baseline.json")
        cls.job = make_job(cls.config, cls.inputs)

    def setUp(self):
        temporary = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.store = RunStore(self.output)
        self.identity = self.job["configuration_identity"]

    def test_atomic_failure_preserves_previous_artifact(self):
        path = self.output / "artifact.json"
        write_json(path, {"status": "original"})

        def fail(stream):
            stream.write(b"partial")
            raise OSError("mock interruption")

        with self.assertRaisesRegex(OSError, "mock interruption"):
            _atomic(path, fail)
        self.assertEqual(read_json(path), {"status": "original"})
        self.assertEqual([item.name for item in self.output.iterdir()], ["artifact.json"])

    def test_duplicate_exclusion_attempt_isolation_and_retry(self):
        with self.store.own(self.identity):
            with self.assertRaises(BusyRun):
                with self.store.own(self.identity):
                    self.fail("Duplicate owner was allowed")
        first = fixture_terminal(self.store, self.job, "line_search_failure")
        self.assertEqual(self.store.disposition(self.identity), "retry_required")
        self.assertEqual(self.store.disposition(self.identity, retry=True), "run")
        original = checksum(first / "completion.json")
        second = fixture_terminal(self.store, self.job, "success")
        self.assertNotEqual(first, second)
        self.assertEqual(self.store.disposition(self.identity, retry=True), "skip_completed")
        self.assertEqual(checksum(first / "completion.json"), original)
        card = monitor({"jobs": [self.job]}, self.store)
        self.assertEqual((card["total"], card["completed"], card["pending"]), (1, 1, 0))
        (second / "validation.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.store.inspect(second, self.identity)["status"], "corrupted")
        self.assertEqual(self.store.disposition(self.identity), "retry_required")

    def test_checkpoint_compatibility_and_interruption_detection(self):
        with self.store.own(self.identity):
            attempt, state = self.store.begin(self.job)
        self.assertEqual(self.store.inspect(attempt, self.identity)["status"], "running")
        state["process_created"] -= 60
        write_json(attempt / "state.json", state)
        self.assertEqual(self.store.inspect(attempt, self.identity)["status"], "interrupted")
        vector = np.arange(PARAMETER_COUNT, dtype=np.float64)
        directory = save_checkpoint(attempt, self.identity, 5, vector, 0.2)
        recovered, marker = load_checkpoint(directory, self.identity)
        np.testing.assert_array_equal(vector, recovered)
        self.assertEqual(marker["state_kind"], "parameters_only")
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            load_checkpoint(directory, "f" * 64)
        (directory / "theta.npy").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            load_checkpoint(directory, self.identity)

    def test_validation_selection_and_final_test_authorization(self):
        fixture_terminal(self.store, self.job, "success", metrics(.7, .5, .3))
        other = build_plan(PROJECT, self.inputs, "encoder", previous={"kind": "lambda", "winner": self.job})["jobs"][1]
        fixture_terminal(self.store, other, "line_search_failure")
        rejected = select_plan({"kind": "encoder", "jobs": [self.job, other]}, self.store)
        self.assertFalse(rejected["outcomes"][1]["eligible"])
        winner = fixture_terminal(self.store, other, "budget_limited", metrics(.8, 1., 1.))
        self.assertEqual(self.store.disposition(other["configuration_identity"]), "skip_completed")
        self.assertEqual(self.store.disposition(other["configuration_identity"], retry=True), "run")
        write_json(winner / "test_metrics.json", metrics(0., 0., 0.))
        selected = select_plan({"kind": "encoder", "jobs": [self.job, other]}, self.store)
        self.assertEqual(selected["winner"], other)
        self.assertEqual(selected["optimizer_termination"], "budget_limited")
        with self.assertRaisesRegex(ValueError, "encoder stage"):
            finalize_selection({**selected, "kind": "gamma"}, self.inputs, self.store, None)
        final = finalize_selection(selected, self.inputs, self.store, None)
        self.assertEqual(final["optimizer_termination"], "budget_limited")
        with self.assertRaisesRegex(ValueError, "authorization"):
            finalized_model(self.output, final, self.inputs, authorize_test=False)
        self.assertEqual(finalized_model(self.output, final, self.inputs, authorize_test=True), (other, winner))
        with self.assertRaisesRegex(ValueError, "finalized"):
            finalized_model(self.output, {**final, "status": "draft"}, self.inputs, authorize_test=True)
        with self.assertRaisesRegex(ValueError, "finalized"):
            finalized_model(self.output, {**final, "selection_kind": "gamma"}, self.inputs, authorize_test=True)

    def test_mocked_optimizer_callbacks_persist_and_warm_restart_separates_attempts(self):
        job = make_job(self.config, self.inputs, smoke_size=1)
        vector = np.zeros(PARAMETER_COUNT, dtype=np.float64)
        ticket = {"job": job, "authorize_training": True, "retry": False,
                  "checkpoint_every": 1, "threads": 2, "warm_start": None}

        def mock_fit(objective, *, gradient_check_passed, initial, on_evaluation, on_iteration):
            self.assertTrue(gradient_check_passed)
            on_evaluation({"evaluation": 1, "objective": .75})
            on_iteration({"iteration": 1, "objective": .75}, vector)
            return SimpleNamespace(status="success", theta=vector, message="mock result", optimizer_status=0,
                                   duration_seconds=.01, evaluations=({},), accepted_iterations=({},))

        with patch("structured_training.fit", side_effect=mock_fit) as solver, patch(
                "experiment_worker.load_examples", return_value=((object(),), (object(),))), patch(
                "evaluation.evaluate", return_value=metrics(.7, .5, .3)):
            first = train_worker(PROJECT, self.output, ticket)
            self.assertEqual(first["status"], "success")
            self.assertEqual(train_worker(PROJECT, self.output, ticket)["status"], "skip_completed")
            root = self.store.configuration_path(job["configuration_identity"]) / first["attempt"]
            checkpoint = root / "checkpoints" / "iteration-000001"
            second = train_worker(PROJECT, self.output, {**ticket, "retry": True, "warm_start": str(checkpoint)})
            self.assertEqual(second["status"], "success")
            self.assertEqual(solver.call_count, 2)
        rows = self.store.attempts(job["configuration_identity"])
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["warm_start"])
        self.assertEqual(rows[1]["warm_start"]["kind"], "parameters_only_warm_restart")
        self.assertEqual(read_json(root / "diagnostics.json")[0]["objective"], .75)


class SchedulerTests(unittest.TestCase):
    def test_resources_validate_profiles_and_oversubscription(self):
        for profile, (workers, threads) in PROFILES.items():
            self.assertEqual(Resources(profile, workers, threads, 25.6).workers, workers)
        with self.assertRaisesRegex(ValueError, "CPU allocation"):
            Resources("balanced", 7, 4, 25.6)
        with self.assertRaisesRegex(ValueError, "Local"):
            Resources("local", 2, 2, 25.6)

    def test_sequential_spawn_inherits_thread_limits_and_persistent_logs(self):
        verify_env = ("import os; assert os.environ['OMP_NUM_THREADS']=='2'; "
                      "assert os.environ['OPENBLAS_NUM_THREADS']=='2'; "
                      "assert os.environ['CUDA_VISIBLE_DEVICES']==''; print('worker-complete')")
        with TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary) / "two tasks"
            items = [[sys.executable, "-B", "-c", verify_env]] * 2
            result = schedule(items, Resources("local", 1, 2, 2, worker_memory_mib=128), directory)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["peak_concurrent_workers"], 1)
            self.assertEqual(len(result["tasks"]), 2)
            self.assertIn("worker-complete", (directory / "worker-0001.log").read_text(encoding="utf-8"))

    def test_parallel_scheduler_capacity_on_mock_processes_only(self):
        class FakeProcess:
            issued = 0

            def __init__(self, *args, env, **kwargs):
                self.__class__.issued += 1
                self.pid = self.issued
                self.returncode = 0
                self.remaining = 2
                assert env == {**env, **thread_environment(2)}

            def poll(self):
                self.remaining -= 1
                return None if self.remaining else 0

        with TemporaryDirectory(dir=ROOT) as temporary, patch("experiment_runner.subprocess.Popen", FakeProcess), patch(
                "experiment_runner.available_ram", return_value=5000 * MIB), patch(
                "experiment_runner._worker_sample", return_value=(32 * MIB, .1)), patch("experiment_runner.sleep"):
            result = schedule([["mock"]] * 5, Resources("conservative", 2, 2, 4), Path(temporary) / "mock")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["peak_concurrent_workers"], 2)
        self.assertEqual(len(result["tasks"]), 5)

    def test_memory_gate_prevents_launch(self):
        with TemporaryDirectory(dir=ROOT) as temporary, patch(
                "experiment_runner.available_ram", return_value=300 * MIB), patch("experiment_runner.subprocess.Popen") as spawn:
            result = schedule([["never"]], Resources("local", 1, 2, 2), Path(temporary) / "mock")
        self.assertEqual(result["status"], "resource_blocked")
        spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
