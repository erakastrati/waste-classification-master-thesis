"""Non-photograph tests for the locked evaluation scorer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .catalog import CONFIGS, N_INFERENCE_CONFIGURATIONS, require_known_config
from .protocol import (
    FORBIDDEN_CHECKPOINT_SHA256,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_SCORING_AUTHORIZED,
    HISTORICAL_78_REOPEN_AUTHORIZED,
    OFFICIAL_TRAINED_FINAL_SHA256,
    TRAINING_AUTHORIZED,
)
from .safeguards import (
    path_is_held_out,
    protocol_violations,
    refuse_forbidden_checkpoint,
    refuse_held_out_unless_scoring_authorized,
    refuse_historical_78,
    verify_all_locked_checkpoints,
)
from .scorer import score_configuration, score_held_out
from .stats import (
    exact_two_sided_mcnemar_p,
    holm_adjusted,
    holm_family,
    mcnemar_from_correct,
    three_seed_mean_sd,
    wilson_interval,
)


class FakeModel:
    def __call__(self, batch, training=False):
        batch = np.asarray(batch, dtype=float)
        if batch.ndim == 3:
            batch = batch[None]
        mean = batch.reshape(len(batch), -1).mean(axis=1, keepdims=True)
        logits = np.tile(mean, (1, 6)) + np.arange(6)[None, :] * 0.05
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)


class SafeguardTests(unittest.TestCase):
    def test_scoring_and_training_gates(self):
        self.assertFalse(TRAINING_AUTHORIZED)
        self.assertFalse(HISTORICAL_78_REOPEN_AUTHORIZED)
        self.assertEqual(protocol_violations(), [])
        if HELD_OUT_SCORING_AUTHORIZED:
            self.assertTrue(HELD_OUT_600_AUTHORIZED)
        else:
            self.assertFalse(HELD_OUT_600_AUTHORIZED)
            with self.assertRaises(RuntimeError) as ctx:
                score_held_out("EXP-011")
            self.assertIn("not authorized", str(ctx.exception).lower())

    def test_catalog_has_twenty_one_configs(self):
        self.assertEqual(N_INFERENCE_CONFIGURATIONS, 21)
        self.assertEqual(len({item["id"] for item in CONFIGS}), 21)
        self.assertEqual(
            require_known_config("EXP-011")["sha256"],
            OFFICIAL_TRAINED_FINAL_SHA256,
        )
        self.assertTrue(require_known_config("EXP-011")["official_trained_final_model"])
        self.assertEqual(
            require_known_config("EXP-009")["display_name"],
            "EXP-008 + five-view TTA",
        )

    def test_historical_78_is_always_refused(self):
        with self.assertRaises(RuntimeError):
            refuse_historical_78("data/old_real_test_dataset/cardboard/x.jpg")
        with self.assertRaises(RuntimeError):
            refuse_historical_78("results/historical_78/paper/x.jpg")

    def test_held_out_path_is_refused_without_grant(self):
        self.assertTrue(path_is_held_out("data/real_test_dataset/trash/x.jpg"))
        if HELD_OUT_SCORING_AUTHORIZED:
            refuse_held_out_unless_scoring_authorized(
                "data/real_test_dataset/trash/x.jpg"
            )
        else:
            with self.assertRaises(RuntimeError):
                refuse_held_out_unless_scoring_authorized(
                    "data/real_test_dataset/trash/x.jpg"
                )

    def test_forbidden_checkpoints_are_rejected(self):
        for digest in FORBIDDEN_CHECKPOINT_SHA256:
            with self.subTest(digest=digest[:8]):
                with self.assertRaises(RuntimeError):
                    refuse_forbidden_checkpoint(digest)
        with self.assertRaises(RuntimeError):
            require_known_config("EXP-012")

    def test_locked_checkpoints_match_live_bytes(self):
        verify_all_locked_checkpoints()

    def test_unknown_config_is_rejected(self):
        with self.assertRaises(RuntimeError):
            score_configuration(
                "EXP-012",
                ["synthetic.png"],
                [0],
                model=FakeModel(),
            )


class StatsTests(unittest.TestCase):
    def test_wilson_and_mcnemar_self_checks(self):
        interval = wilson_interval(440, 600)
        self.assertGreater(interval["lower"], 0.6)
        self.assertLess(interval["upper"], 0.8)
        from fractions import Fraction

        self.assertEqual(exact_two_sided_mcnemar_p(1, 10), Fraction(22, 1024))
        self.assertEqual(exact_two_sided_mcnemar_p(0, 0), 1)
        adjusted = holm_adjusted([Fraction(1, 100), Fraction(4, 100), Fraction(3, 100)])
        self.assertEqual(adjusted, [Fraction(3, 100), Fraction(6, 100), Fraction(6, 100)])
        summary = three_seed_mean_sd([0.5, 0.6, 0.7])
        self.assertAlmostEqual(summary["mean"], 0.6)
        left = [True, True, False, False]
        right = [True, False, True, False]
        family = holm_family(
            [
                mcnemar_from_correct(left, right, "A", "B"),
                mcnemar_from_correct(left, left, "A", "A"),
            ]
        )
        self.assertEqual(len(family), 2)
        self.assertIn("holm_adjusted_p", family[0])


class SyntheticControlTests(unittest.TestCase):
    def test_synthetic_alignment_and_tta_without_held_out(self):
        from PIL import Image

        from .protocol import CLASS_NAMES, PROJECT_ROOT, SYNTHETIC_CONTROL_DIR

        root = SYNTHETIC_CONTROL_DIR
        if root.exists():
            for child in root.rglob("*"):
                if child.is_file():
                    child.unlink()
        paths = []
        labels = []
        for index, name in enumerate(CLASS_NAMES):
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            file_path = folder / f"{name}_synthetic.png"
            Image.fromarray(
                np.full((32, 32, 3), 20 * (index + 1), dtype=np.uint8)
            ).save(file_path)
            relative = file_path.relative_to(PROJECT_ROOT).as_posix()
            self.assertFalse("real_test_dataset" in relative)
            self.assertFalse("historical_78" in relative)
            paths.append(relative)
            labels.append(index)
        model = FakeModel()
        original, original_metrics = score_configuration(
            "EXP-008",
            paths,
            labels,
            output_dir=root / "out_original",
            model=model,
        )
        tta, tta_metrics = score_configuration(
            "EXP-009",
            paths,
            labels,
            output_dir=root / "out_tta",
            model=model,
        )
        self.assertEqual(original.shape, (6, 6))
        self.assertEqual(tta.shape, (6, 6))
        self.assertTrue(np.allclose(original.sum(axis=1), 1.0, atol=1e-6))
        table = (root / "out_original" / "EXP-008_predictions.csv").read_text()
        tta_table = (root / "out_tta" / "EXP-009_predictions.csv").read_text()
        orig_paths = [line.split(",")[1] for line in table.splitlines()[1:]]
        tta_paths = [line.split(",")[1] for line in tta_table.splitlines()[1:]]
        self.assertEqual(orig_paths, tta_paths)
        self.assertEqual(orig_paths, paths)
        self.assertEqual(original_metrics["n"], 6)
        paired = mcnemar_from_correct(
            list(original.argmax(axis=1) == np.asarray(labels)),
            list(tta.argmax(axis=1) == np.asarray(labels)),
            "EXP-008",
            "EXP-009",
        )
        self.assertEqual(paired["n"], 6)


def main():
    suite = unittest.TestSuite()
    loader = unittest.defaultTestLoader
    suite.addTests(loader.loadTestsFromTestCase(SafeguardTests))
    suite.addTests(loader.loadTestsFromTestCase(StatsTests))
    suite.addTests(loader.loadTestsFromTestCase(SyntheticControlTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
