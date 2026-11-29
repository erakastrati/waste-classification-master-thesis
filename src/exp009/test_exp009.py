"""Non-inference tests for the EXP-009 protocol.

These tests do not load the EXP-008 checkpoint, do not score the 501-image
manifest, and do not open the held-out 600-image set.
"""

import ast
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.exp009.agreement import assert_baseline_agreement, average_softmax
from src.exp009.evidence import synthetic_rows, write_schema_fixture
from src.exp009.infer import run
from src.exp009.integrity import assert_not_completed_artifact, refuse_held_out_paths, require_sha256
from src.exp009.protocol import (
    CROP_RATIOS,
    EXCLUDED_TRANSFORMS,
    INFERENCE_EXECUTION_AUTHORIZED,
    OUTPUT_RELATIVE,
    PARENT_CLASS_WEIGHTS,
    PROBABILITY_TOLERANCE,
    VIEW_NAMES,
)
from src.exp009.readiness import exp009_ready_to_register
from src.exp009.views import center_crop_box, geometric_view, prepared_views


class ProtocolTests(unittest.TestCase):
    def test_five_views_are_pre_specified(self):
        self.assertEqual(VIEW_NAMES, (
            "original",
            "horizontal_flip",
            "center_crop_0.85",
            "center_crop_0.70",
            "horizontal_flip_of_center_crop_0.85",
        ))
        self.assertEqual(CROP_RATIOS["center_crop_0.85"], 0.85)
        self.assertEqual(CROP_RATIOS["center_crop_0.70"], 0.70)
        self.assertEqual(CROP_RATIOS["horizontal_flip_of_center_crop_0.85"], 0.85)
        self.assertEqual(EXCLUDED_TRANSFORMS, (
            "rotation", "vertical_flip", "contrast", "zoom", "brightness", "translation",
        ))
        self.assertEqual(PARENT_CLASS_WEIGHTS["trash"], 9.81060606060606)
        self.assertFalse(INFERENCE_EXECUTION_AUTHORIZED)

    def test_integer_crop_matches_the_historical_formula(self):
        self.assertEqual(center_crop_box(100, 80, 0.85), (7, 6, 85, 68))
        self.assertEqual(center_crop_box(20, 20, 0.70), (3, 3, 14, 14))
        with self.assertRaises(ValueError):
            center_crop_box(20, 20, 0.50)

    def test_crop_happens_before_bilinear_resize(self):
        import tensorflow as tf

        image = np.zeros((20, 30, 3), dtype=np.uint8)
        image[:, :15] = 255
        cropped = geometric_view(image, "center_crop_0.70").numpy()
        self.assertEqual(cropped.shape, (14, 21, 3))
        flipped_crop = geometric_view(image, "horizontal_flip_of_center_crop_0.85").numpy()
        expected = tf.image.flip_left_right(geometric_view(image, "center_crop_0.85")).numpy()
        self.assertTrue(np.array_equal(flipped_crop, expected))
        resized = prepared_views(image)
        self.assertEqual(len(resized), 5)
        bilinear = tf.image.resize(cropped, (224, 224), method="bilinear").numpy()
        nearest = tf.image.resize(cropped, (224, 224), method="nearest").numpy()
        actual = resized[3].numpy()
        self.assertTrue(np.allclose(actual, bilinear))
        self.assertFalse(np.allclose(actual, nearest))
        with self.assertRaises(ValueError):
            geometric_view(image, "rotation")

    def test_softmax_average_is_equal_and_rejects_a_changed_view_count(self):
        views = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ], dtype=np.float64)
        mean = average_softmax(views)
        self.assertTrue(np.allclose(mean, views.mean(axis=0)))
        self.assertEqual(int(np.argmax(mean)), 0)
        with self.assertRaises(ValueError):
            average_softmax(views[:4])


class GateTests(unittest.TestCase):
    def _rows(self, probabilities):
        paths, labels, _original = synthetic_rows()
        probabilities = np.asarray(probabilities, dtype=np.float64)
        wrong = 0
        for index, label in enumerate(labels):
            if wrong == 53:
                break
            other = (label + 1) % 6
            probabilities[index] = 0
            probabilities[index, other] = 1
            wrong += 1
        rows = []
        for index, (path, label) in enumerate(zip(paths, labels)):
            guess = int(np.argmax(probabilities[index]))
            row = {
                "path": path,
                "true_index": str(label),
                "predicted_index": str(guess),
                "true_class": ["cardboard", "glass", "metal", "paper", "plastic", "trash"][label],
                "predicted_class": ["cardboard", "glass", "metal", "paper", "plastic", "trash"][guess],
            }
            for class_index, name in enumerate(("cardboard", "glass", "metal", "paper", "plastic", "trash")):
                row[f"prob_{name}"] = f"{probabilities[index, class_index]:.8f}"
            rows.append(row)
        return paths, labels, probabilities, rows

    def test_baseline_agreement_accepts_rounding_and_rejects_a_larger_gap(self):
        paths, labels, probabilities, rows = self._rows(synthetic_rows()[2])
        shifted = probabilities.copy()
        shifted[:, 0] += 1e-6
        shifted[:, 1] -= 1e-6
        report = assert_baseline_agreement(rows, shifted, paths, labels)
        self.assertLessEqual(report["max_abs_probability_difference"], PROBABILITY_TOLERANCE)
        self.assertFalse(report["baseline_replaced"])
        shifted[:, 0] += 2e-5
        with self.assertRaises(RuntimeError):
            assert_baseline_agreement(rows, shifted, paths, labels)
        with self.assertRaises(RuntimeError):
            assert_baseline_agreement(rows, probabilities, list(reversed(paths)), labels)

    def test_held_out_and_hash_failures_stop(self):
        with self.assertRaises(ValueError):
            refuse_held_out_paths(["data/real_test_dataset/cardboard/example.jpg"])
        with self.assertRaises(ValueError):
            require_sha256(Path("src/exp009/protocol.py"), "a" * 64, "protocol")

    def test_completed_artifacts_are_protected(self):
        with self.assertRaises(RuntimeError):
            assert_not_completed_artifact("experiments/EXP-008-corrected/runs/seed_42")
        with self.assertRaises(RuntimeError):
            assert_not_completed_artifact(OUTPUT_RELATIVE)

    def test_unauthorized_inference_does_not_reach_execution(self):
        existed = Path(OUTPUT_RELATIVE).exists()
        with patch("src.exp009.infer._execute", side_effect=AssertionError("inference reached")) as execute:
            with self.assertRaises(RuntimeError):
                run(approve_inference=True)
            self.assertEqual(execute.call_count, 0)
        self.assertEqual(Path(OUTPUT_RELATIVE).exists(), existed)
        source = Path("src/exp009/infer.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        fit_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit"
        ]
        self.assertEqual(fit_calls, [])
        self.assertIn("_execute", functions)

    def test_schema_fixture_and_registry_follow_saved_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics, paired = write_schema_fixture(Path(temporary) / "fixture")
            directory = Path(temporary) / "fixture"
            self.assertFalse((directory / "best.keras").exists())
            self.assertEqual(metrics["macro_f1"], 1.0)
            self.assertEqual(len(metrics["confusion_matrix"]), 6)
            self.assertEqual(paired["n"], 501)
            self.assertEqual(paired["mcnemar_exact_p"], 1.0)
            with (directory / "tta_predictions.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 501)
            for name in ("prob_cardboard", "prob_glass", "prob_metal", "prob_paper", "prob_plastic", "prob_trash"):
                self.assertIn(name, rows[0])
        ready = exp009_ready_to_register()
        registry = json.loads(Path(
            "results/retraining_2026/audit/experiment_registry/registry.json"
        ).read_text(encoding="utf-8"))
        row = next(item for item in registry["experiments"] if item["experiment_id"] == "EXP-009")
        self.assertFalse(row["final_600_ready"])
        if ready:
            self.assertEqual(row["lineage_status"], "corrected_validation_only")
            self.assertTrue(row["corrected_validation_available"])
            self.assertFalse(row["checkpoint_written"])
            self.assertEqual(row["validation_correct"], 443)
        else:
            self.assertEqual(row["lineage_status"], "not_started_for_corrected_lineage")
            self.assertFalse(row["corrected_validation_available"])


if __name__ == "__main__":
    unittest.main()
