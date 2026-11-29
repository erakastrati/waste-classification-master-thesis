"""Pipeline, authorization, and surrogate-safety tests. Never opens the 600."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .execute import execute, future_execution_command, require_authorization
from .pipeline import load_held_out_queries, run_pipeline
from .protocol import (
    EXECUTE_HELD_OUT_GLOB,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ROOT,
    PROJECT_ROOT,
    REMEDIATION_POLICY,
    SURROGATE_DIR,
)
from .retrieve import COVERAGE_CONTRACT


class AuthorizationAndSafetyTests(unittest.TestCase):
    def test_flags_remain_disabled(self):
        self.assertIs(HELD_OUT_600_AUTHORIZED, False)
        self.assertIs(EXECUTE_HELD_OUT_GLOB, False)

    def test_execute_refuses(self):
        with self.assertRaises(RuntimeError) as ctx:
            execute()
        self.assertIn("not authorized", str(ctx.exception))
        self.assertIn(HELD_OUT_ROOT, str(ctx.exception))

    def test_load_held_out_queries_refuses_before_glob(self):
        with self.assertRaises(RuntimeError) as ctx:
            load_held_out_queries()
        self.assertIn("not authorized", str(ctx.exception))

    def test_require_authorization_false_even_if_record_exists(self):
        fake = {"authorized": True, "integrity_only": True, "classifier_evaluation": False}
        with mock.patch(
            "src.data_audit.heldout_600_integrity_audit_2026_11_27.execute.AUTHORIZATION_RECORD"
        ) as record:
            record.is_file.return_value = True
            record.read_text.return_value = json.dumps(fake)
            with self.assertRaises(RuntimeError) as ctx:
                require_authorization()
            self.assertIn("not authorized", str(ctx.exception))

    def test_pipeline_rejects_held_out_query_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            with self.assertRaises(RuntimeError) as ctx:
                run_pipeline(
                    [{"path": f"{HELD_OUT_ROOT}/cardboard/x.jpg", "dataset": "query", "class_name": "cardboard"}],
                    [{"path": "data/trashNet-dataset/paper/paper1.jpg", "dataset": "TrashNet_train", "class_name": "paper"}],
                    output,
                    allow_held_out=False,
                )
            self.assertIn("held-out", str(ctx.exception).lower())

    def test_pipeline_rejects_allow_held_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                run_pipeline([], [], Path(tmp) / "out", allow_held_out=True)

    def test_surrogate_dir_is_not_held_out(self):
        self.assertNotIn(HELD_OUT_ROOT, SURROGATE_DIR.as_posix())
        self.assertNotEqual(SURROGATE_DIR.resolve(), (PROJECT_ROOT / HELD_OUT_ROOT).resolve())

    def test_coverage_is_not_hash_exclusive_or_same_class_only(self):
        self.assertIn("not same-class-only", COVERAGE_CONTRACT["sift_vs_other_galleries"])
        self.assertIn("exhaustive", COVERAGE_CONTRACT["sift_vs_taco_crops_and_sources"])
        self.assertIn("candidate-based", COVERAGE_CONTRACT["sift_vs_other_galleries"])

    def test_remediation_policy_preserved(self):
        self.assertTrue(REMEDIATION_POLICY["do_not_automatically_remove_test_images"])
        self.assertTrue(REMEDIATION_POLICY["do_not_automatically_retrain"])
        self.assertTrue(REMEDIATION_POLICY["do_not_select_checkpoints_from_held_out"])
        self.assertIn("training_pixels", REMEDIATION_POLICY["overlap_kinds"])
        self.assertIn("validation_pixels", REMEDIATION_POLICY["overlap_kinds"])
        self.assertIn("source_only", REMEDIATION_POLICY["overlap_kinds"])
        self.assertIn("inherited_training_pixels", REMEDIATION_POLICY["overlap_kinds"])
        self.assertIn("EXP-009", REMEDIATION_POLICY["inference_only_also_affected"])
        self.assertIn("EXP-010", REMEDIATION_POLICY["inference_only_also_affected"])
        self.assertIn("python -m src.data_audit.heldout_600_integrity_audit_2026_11_27.execute", future_execution_command())


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AuthorizationAndSafetyTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
