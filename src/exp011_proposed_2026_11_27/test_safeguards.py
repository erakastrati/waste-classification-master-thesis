"""Non-training tests for EXP-011 contamination safeguards."""

from __future__ import annotations

import unittest
from pathlib import Path

from .protocol import (
    CONTAMINATED_CHECKPOINT_SHA256,
    CONTAMINATED_MANIFEST_SHA256,
    COUNTS,
    EXECUTION_AUTHORIZED,
    HELD_OUT_600_AUTHORIZED,
    MANIFEST,
    MANIFEST_FROZEN,
    MANIFEST_SHA256,
    PARENT_SHA256,
    SOURCE_COUNTS,
    TRAIN_N,
    TRAIN_STEPS,
    TRAINING_AUTHORIZED,
)
from .safeguards import (
    artifact_violations,
    assert_training_permitted,
    live_state,
    protocol_violations,
    training_blockers,
)

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PY = Path(__file__).with_name("train.py")


class SafeguardTests(unittest.TestCase):
    def test_live_protocol_is_retargeted_to_16538(self):
        self.assertEqual(TRAIN_N, 16538)
        self.assertEqual(TRAIN_STEPS, 517)
        self.assertEqual(SOURCE_COUNTS["Garbage v2"], 5213)
        self.assertEqual(COUNTS["glass"], 2615)
        self.assertEqual(
            MANIFEST_SHA256,
            "bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437",
        )
        self.assertNotEqual(MANIFEST_SHA256, CONTAMINATED_MANIFEST_SHA256)
        self.assertEqual(
            PARENT_SHA256,
            "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4",
        )
        self.assertTrue("16538" in str(MANIFEST))
        self.assertTrue(MANIFEST_FROZEN)
        self.assertFalse(HELD_OUT_600_AUTHORIZED)
        self.assertEqual(EXECUTION_AUTHORIZED, TRAINING_AUTHORIZED)

    def test_live_protocol_rejects_16578_identity(self):
        text = " ".join(protocol_violations())
        self.assertNotIn("invalid 16,578", text)
        self.assertNotIn("contaminated 5,253", text)

    def test_live_training_authorization_matches_execution_grant(self):
        violations = protocol_violations()
        self.assertFalse(any("not frozen" in item for item in violations))
        self.assertFalse(HELD_OUT_600_AUTHORIZED)
        if EXECUTION_AUTHORIZED:
            self.assertTrue(TRAINING_AUTHORIZED)
            self.assertEqual(violations, [])
            assert_training_permitted()
        else:
            self.assertFalse(TRAINING_AUTHORIZED)
            self.assertTrue(any("execution is not authorized" in item for item in violations))
            self.assertTrue(any("training is not authorized" in item for item in violations))
            with self.assertRaises(RuntimeError) as ctx:
                assert_training_permitted()
            message = str(ctx.exception)
            self.assertNotIn("not frozen", message)
            self.assertIn("not authorized", message)

    def test_injected_16578_membership_is_rejected(self):
        state = live_state()
        state.update(
            {
                "train_n": 16578,
                "train_steps": 519,
                "manifest_sha256": CONTAMINATED_MANIFEST_SHA256,
                "manifest_path": str(
                    ROOT
                    / "results/retraining_2026/manifests/"
                    "exp011_proposed_2026_11_27/training_manifest.csv"
                ),
                "source_counts": {**state["source_counts"], "Garbage v2": 5253},
                "counts": {**state["counts"], "glass": 2646, "metal": 2223, "paper": 2421},
                "manifest_frozen": True,
                "execution_authorized": True,
                "training_authorized": True,
            }
        )
        violations = protocol_violations(state)
        joined = " | ".join(violations)
        self.assertIn("16578", joined)
        self.assertIn("16,578", joined)
        self.assertIn("5,253", joined)

    def test_injected_contaminated_checkpoint_parent_is_rejected(self):
        state = live_state()
        state.update(
            {
                "parent_sha256": CONTAMINATED_CHECKPOINT_SHA256,
                "manifest_frozen": True,
                "execution_authorized": True,
                "training_authorized": True,
            }
        )
        violations = protocol_violations(state)
        self.assertTrue(any("655af589" in item or "contaminated" in item.lower() for item in violations))

    def test_injected_exp007_parent_is_rejected(self):
        state = live_state()
        state.update(
            {
                "parent_sha256": (
                    "e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513"
                ),
                "manifest_frozen": True,
                "execution_authorized": True,
                "training_authorized": True,
            }
        )
        violations = protocol_violations(state)
        self.assertTrue(any("EXP-007" in item for item in violations))

    def test_injected_wrong_manifest_hash_is_rejected(self):
        state = live_state()
        state.update(
            {
                "manifest_sha256": "0" * 64,
                "manifest_frozen": True,
                "execution_authorized": True,
                "training_authorized": True,
            }
        )
        violations = protocol_violations(state)
        self.assertTrue(any("not the approved 16,538" in item for item in violations))

    def test_held_out_authorization_is_rejected(self):
        state = live_state()
        state.update(
            {
                "held_out_600_authorized": True,
                "manifest_frozen": True,
                "execution_authorized": True,
                "training_authorized": True,
            }
        )
        violations = protocol_violations(state)
        self.assertTrue(any("held-out 600" in item for item in violations))

    def test_artifact_safeguards_pass_without_authorizing_training(self):
        failures = artifact_violations()
        self.assertEqual(failures, [])
        blockers = training_blockers()
        self.assertFalse(any("not frozen" in item for item in blockers))
        self.assertFalse(any("held-out 600 access gate is open" in item for item in blockers))
        if EXECUTION_AUTHORIZED:
            self.assertEqual(blockers, [])
        else:
            self.assertTrue(blockers)

    def test_train_py_source_keeps_required_guards_and_evidence(self):
        text = TRAIN_PY.read_text(encoding="utf-8")
        for needle in (
            "assert_training_permitted",
            "CONTAMINATED_MANIFEST_SHA256",
            "CONTAMINATED_CHECKPOINT_SHA256",
            "FORBIDDEN_PARENT_SHA256",
            "HELD_OUT_600_AUTHORIZED",
            "MANIFEST_FROZEN",
            "run_config.json",
            "environment.json",
            "history.json",
            "learning_curves.png",
            "class_weight.json",
            "selection.json",
            "val_predictions.csv",
            "evaluation.json",
            "status.json",
            "duration_seconds",
            "val_accuracy",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SafeguardTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
