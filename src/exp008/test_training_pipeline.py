"""Non-training safety tests for the EXP-008 training pipeline.

These tests do not call the authorized execution path, do not run inference,
and do not open the 600-image set.
"""

import ast
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.exp008.evidence import (
    assert_not_a_fabricated_run,
    assert_run_directory,
    fit_class_weight,
    refuse_held_out_paths,
    require_guard_pass,
    require_sha256,
    write_isolated_evidence_fixture,
)
from src.exp008.protocol import (
    KEEP_JSONL_SHA256,
    PARENT_SHA256,
    RUN_RELATIVE,
    TRAINING_EXECUTION_AUTHORIZED,
)
from src.exp008.registry import exp008_ready_to_register_as_trained
from src.exp008.train import _execute, run


class AuthorizationTests(unittest.TestCase):
    def test_unauthorized_calls_do_not_reach_execution(self):
        self.assertFalse(TRAINING_EXECUTION_AUTHORIZED)
        existed = Path(RUN_RELATIVE).exists()
        with patch("src.exp008.train._execute", side_effect=AssertionError("fit path reached")) as execute:
            for value in (False, None, "true", 1, True):
                with self.assertRaises(RuntimeError) as caught:
                    run(approve_training=value)
                self.assertIn("not authorized", str(caught.exception))
            self.assertEqual(execute.call_count, 0)
        self.assertEqual(Path(RUN_RELATIVE).exists(), existed)

    def test_fit_call_is_only_inside_execute(self):
        source = Path("src/exp008/train.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        fit_calls = [
            node
            for node in ast.walk(functions["_execute"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fit"
        ]
        self.assertEqual(len(fit_calls), 1)
        run_fit_calls = [
            node
            for node in ast.walk(functions["run"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fit"
        ]
        self.assertEqual(run_fit_calls, [])
        guard_line = min(
            node.lineno
            for node in ast.walk(functions["_execute"])
            if isinstance(node, ast.Name) and node.id == "require_guard_pass"
        )
        self.assertLess(guard_line, fit_calls[0].lineno)


class IntegrityTests(unittest.TestCase):
    def test_changed_hash_fails_closed(self):
        with self.assertRaises(ValueError):
            require_sha256("a" * 64, KEEP_JSONL_SHA256, "keep manifest")
        with self.assertRaises(ValueError):
            require_sha256("b" * 64, PARENT_SHA256, "parent checkpoint")

    def test_guard_failure_blocks(self):
        with self.assertRaises(RuntimeError):
            require_guard_pass({
                "status": "FAIL",
                "blocking_for_training": True,
                "failures": ["missing review decision"],
                "n_cleared": 0,
            })

    def test_weights_come_from_the_approved_manifest(self):
        from src.exp008.data import load_approved_lists

        lists = load_approved_lists()
        weights, audit = fit_class_weight(lists["train"])
        self.assertEqual(audit["trash_weight"]["weight_repr"], "9.81060606060606")
        self.assertEqual(weights[5], audit["trash_weight"]["weight"])
        self.assertFalse(audit["capped"])
        self.assertEqual(sum(audit["counts_by_class"].values()), 6475)

    def test_held_out_path_is_refused_without_opening_it(self):
        with self.assertRaises(ValueError):
            refuse_held_out_paths(["data/real_test_dataset/cardboard/example.jpg"])

    def test_existing_experiment_directories_are_protected(self):
        with self.assertRaises(RuntimeError):
            assert_run_directory("experiments/EXP-007-corrected/runs/seed_42")
        with self.assertRaises(RuntimeError):
            assert_not_a_fabricated_run("experiments/EXP-008-corrected/runs/seed_42")

    def test_registry_follows_completed_artifacts(self):
        ready = exp008_ready_to_register_as_trained()
        status_path = Path(RUN_RELATIVE) / "status.json"
        if not status_path.is_file():
            self.assertFalse(ready)
            return
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") == "completed":
            self.assertTrue(ready)
        else:
            self.assertFalse(ready)


class EvidenceTests(unittest.TestCase):
    def test_isolated_fixture_has_the_required_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            evaluation = write_isolated_evidence_fixture(Path(temporary) / "fixture")
            directory = Path(temporary) / "fixture"
            self.assertFalse((directory / "best.keras").exists())
            self.assertEqual(evaluation["macro_f1"], 1.0)
            self.assertEqual(len(evaluation["confusion_matrix"]), 6)
            self.assertTrue(evaluation["schema_fixture"])
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history["epochs"]), 1)
            self.assertEqual(
                set(history["epochs"][0]),
                {
                    "epoch_in_phase", "global_epoch", "loss", "accuracy",
                    "val_loss", "val_accuracy", "optimizer_steps_this_epoch",
                    "optimizer_steps_cumulative", "trashnet_presentations_cumulative",
                    "household_presentations_cumulative", "realwaste_presentations_cumulative",
                    "taco_presentations_cumulative",
                },
            )
            selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
            self.assertEqual(len(selection["sha256"]), 64)
            self.assertFalse(selection["training_executed"])
            with (directory / "val_predictions.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 501)
            for name in ("prob_cardboard", "prob_glass", "prob_metal", "prob_paper", "prob_plastic", "prob_trash"):
                self.assertIn(name, rows[0])
            integrity = json.loads((directory / "integrity_audit.json").read_text(encoding="utf-8"))
            self.assertFalse(integrity["held_out_600_used"])
            self.assertEqual(integrity["prediction_rows"], 501)
            self.assertEqual(integrity["parent_sha256"], PARENT_SHA256)


if __name__ == "__main__":
    unittest.main()
