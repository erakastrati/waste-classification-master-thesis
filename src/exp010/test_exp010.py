"""Non-computation tests for the EXP-010 protocol.

These tests do not average the saved 501-image tables, do not load a
checkpoint, and do not open the held-out 600-image set.
"""

import ast
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.corrected_baselines.evidence import PREDICTION_COLUMNS
from src.exp010.average import (
    assert_aligned_tables,
    comparison_record,
    equal_weight_average,
    reject_invalid_probabilities,
    require_prediction_columns,
)
from src.exp010.compute import _execute, run
from src.exp010.evidence import synthetic_member_tables, write_schema_fixture
from src.exp010.integrity import (
    assert_not_completed_artifact,
    refuse_held_out_paths,
    require_sha256,
)
from src.exp010.protocol import (
    COMPUTATION_EXECUTION_AUTHORIZED,
    EQUAL_WEIGHT_RATIONAL,
    MEMBERS,
    OUTPUT_RELATIVE,
)
from src.exp010.readiness import exp010_ready_to_register


class ProtocolTests(unittest.TestCase):
    def test_membership_weights_and_flag_are_fixed(self):
        self.assertEqual([member["role"] for member in MEMBERS], ["taco", "realwaste", "household"])
        self.assertEqual(MEMBERS[0]["checkpoint_sha256"], "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e")
        self.assertEqual(MEMBERS[1]["checkpoint_sha256"], "cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087")
        self.assertEqual(MEMBERS[2]["checkpoint_sha256"], "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90")
        self.assertEqual(MEMBERS[2]["predictions_sha256"], "b153fff5e1a322677e720b331877c53703b07459095720d49eac87f17f2618c4")
        self.assertTrue(MEMBERS[2]["reference"])
        self.assertFalse(any(member["reference"] for member in MEMBERS[:2]))
        self.assertEqual(EQUAL_WEIGHT_RATIONAL, "1/3")
        self.assertFalse(COMPUTATION_EXECUTION_AUTHORIZED)

    def test_equal_weight_average_and_argmax(self):
        stack = np.array([
            [[0.10, 0.70, 0.05, 0.05, 0.05, 0.05]],
            [[0.10, 0.60, 0.10, 0.10, 0.05, 0.05]],
            [[0.20, 0.50, 0.10, 0.10, 0.05, 0.05]],
        ], dtype=np.float64)
        averaged = equal_weight_average(stack)
        self.assertTrue(np.allclose(averaged, stack.mean(axis=0)))
        self.assertEqual(int(np.argmax(averaged, axis=1)[0]), 1)
        with self.assertRaises(ValueError):
            equal_weight_average(stack, weights=(0.5, 0.25, 0.25))
        with self.assertRaises(ValueError):
            equal_weight_average(stack[:2])

    def test_alignment_rejects_identity_label_and_probability_errors(self):
        _paths, _labels, tables = synthetic_member_tables()
        short = [rows[:2] for rows in tables]
        self.assertEqual(assert_aligned_tables(short).shape, (3, 2, 6))
        mismatched_path = [list(map(dict, rows[:2])) for rows in tables]
        mismatched_path[1][1]["path"] = "synthetic-fixture/cardboard/other.jpg"
        with self.assertRaises(ValueError):
            assert_aligned_tables(mismatched_path)
        mismatched_label = [list(map(dict, rows[:2])) for rows in tables]
        mismatched_label[2][0]["true_index"] = "1"
        mismatched_label[2][0]["true_class"] = "glass"
        with self.assertRaises(ValueError):
            assert_aligned_tables(mismatched_label)
        duplicated = [list(map(dict, rows[:2])) for rows in tables]
        for table in duplicated:
            table[1]["path"] = table[0]["path"]
        with self.assertRaises(ValueError):
            assert_aligned_tables(duplicated)
        with self.assertRaises(ValueError):
            require_prediction_columns(("prob_glass",) + PREDICTION_COLUMNS[1:])
        with self.assertRaises(ValueError):
            reject_invalid_probabilities(np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]))
        with self.assertRaises(ValueError):
            reject_invalid_probabilities(np.array([[np.nan, 0, 0, 0, 0, 1]]))
        with self.assertRaises(ValueError):
            reject_invalid_probabilities(np.array([[-0.2, 0.4, 0.2, 0.2, 0.2, 0.2]]))
        with self.assertRaises(ValueError):
            assert_aligned_tables([rows[:500] for rows in tables], [row["path"] for row in tables[0]], full_validation=True)

    def test_checkpoint_identity_and_held_out_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "member.bin"
            path.write_bytes(b"frozen-member")
            digest = hashlib.sha256(b"frozen-member").hexdigest()
            self.assertEqual(require_sha256(path, digest, "synthetic member"), digest)
            with self.assertRaises(ValueError):
                require_sha256(path, "a" * 64, "synthetic member")
        with self.assertRaises(ValueError):
            refuse_held_out_paths(["data/real_test_dataset/cardboard/example.jpg"])
        with self.assertRaises(ValueError):
            refuse_held_out_paths(["results/efficientnet_taco/efficientnet_taco.keras"])


class GateTests(unittest.TestCase):
    def test_completed_artifacts_are_protected(self):
        for relative in (
            "experiments/EXP-005-weighted/runs/seed_42",
            "experiments/EXP-007-corrected/runs/seed_42",
            "experiments/EXP-008-corrected/runs/seed_42",
            "experiments/EXP-009-corrected/validation_exp008_seed42",
            OUTPUT_RELATIVE,
            "experiments/EXP-011",
            "experiments/EXP-012",
        ):
            with self.assertRaises(RuntimeError):
                assert_not_completed_artifact(relative)

    def test_unauthorized_computation_does_not_average_the_saved_tables(self):
        existed = Path(OUTPUT_RELATIVE).exists()
        with patch("src.exp010.compute._execute", side_effect=AssertionError("computation reached")) as execute:
            with self.assertRaises(RuntimeError):
                run(approve_computation=True)
            self.assertEqual(execute.call_count, 0)
        with self.assertRaises(RuntimeError):
            _execute()
        self.assertEqual(Path(OUTPUT_RELATIVE).exists(), existed)
        source = "\n".join(path.read_text(encoding="utf-8") for path in Path("src/exp010").glob("*.py"))
        tree = ast.parse(source)
        blocked = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "load_model"})
                or (isinstance(node.func, ast.Name) and node.func.id == "load_model")
            )
        ]
        self.assertEqual(blocked, [])

    def test_schema_fixture_statistics_and_registry_stay_uncomputed(self):
        paths, labels, tables = synthetic_member_tables()
        reference = [dict(row) for row in tables[-1]]
        for row in reference[:6]:
            row["predicted_index"] = "1"
            row["predicted_class"] = "glass"
        probabilities = np.array(
            [[float(row[f"prob_{name}"]) for name in (
                "cardboard", "glass", "metal", "paper", "plastic", "trash"
            )] for row in tables[0]],
            dtype=np.float64,
        )
        _metrics, paired = comparison_record(labels, reference, probabilities)
        self.assertEqual(paired["reference_only_correct"], 0)
        self.assertEqual(paired["ensemble_only_correct"], 6)
        self.assertEqual(paired["mcnemar_exact_p"], 0.03125)
        with tempfile.TemporaryDirectory() as temporary:
            metrics, paired = write_schema_fixture(Path(temporary) / "fixture")
            directory = Path(temporary) / "fixture"
            self.assertFalse((directory / "best.keras").exists())
            self.assertEqual(metrics["macro_f1"], 1.0)
            self.assertEqual(metrics["accuracy"], 1.0)
            self.assertFalse(metrics["tta_applied"])
            self.assertIsNone(metrics["inference_class_weight"])
            self.assertEqual(paired["n"], 501)
            self.assertEqual(paired["mcnemar_exact_p"], 1.0)
            with (directory / "ensemble_predictions.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 501)
            self.assertEqual(tuple(rows[0].keys()), PREDICTION_COLUMNS)
        ready = exp010_ready_to_register()
        registry = json.loads(Path(
            "results/retraining_2026/audit/experiment_registry/registry.json"
        ).read_text(encoding="utf-8"))
        row = next(item for item in registry["experiments"] if item["experiment_id"] == "EXP-010")
        self.assertFalse(row["final_600_ready"])
        self.assertFalse(row.get("tta_applied", False))
        self.assertTrue(registry["comment_10_open"])
        self.assertTrue(registry["comment_24_open"])
        if ready:
            self.assertEqual(row["lineage_status"], "corrected_validation_only")
            self.assertTrue(row["corrected_validation_available"])
            self.assertFalse(row["checkpoint_written"])
            self.assertEqual(row["validation_correct"], 450)
            self.assertEqual(row["baseline_correct"], 448)
        else:
            self.assertEqual(row["lineage_status"], "not_started_for_corrected_lineage")
            self.assertFalse(row["corrected_validation_available"])
            self.assertFalse(Path(OUTPUT_RELATIVE).exists())


if __name__ == "__main__":
    unittest.main()
