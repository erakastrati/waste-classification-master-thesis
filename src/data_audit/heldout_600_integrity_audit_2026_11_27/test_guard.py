"""Guard tests. These must not open the held-out 600-image set."""

import unittest

from . import audit
from .execute import execute
from .protocol import (
    FORBIDDEN_OUTPUTS,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ROOT,
    OUTPUT_DIR,
    READINESS_DIR,
    REMEDIATION_POLICY,
    TACO_INCLUDED,
)


class HeldOutGuardTests(unittest.TestCase):
    def test_authorization_is_false(self):
        self.assertIs(HELD_OUT_600_AUTHORIZED, False)

    def test_run_refuses(self):
        with self.assertRaises(RuntimeError) as ctx:
            audit.run()
        self.assertIn("not authorized", str(ctx.exception))
        self.assertIn(HELD_OUT_ROOT, str(ctx.exception))

    def test_output_does_not_overwrite_historical_audits(self):
        text = OUTPUT_DIR.as_posix()
        for path in FORBIDDEN_OUTPUTS:
            self.assertNotIn(path, text)

    def test_remediation_names_experiment_dependencies(self):
        mapping = REMEDIATION_POLICY["if_confirmed_in"]
        self.assertIn("EXP-005", mapping["TACO"])
        self.assertIn("EXP-011", mapping["Garbage_v2"])
        self.assertIn("EXP-001", mapping["TrashNet"])
        self.assertTrue(REMEDIATION_POLICY["strong_sift_is_not_confirmation"])
        self.assertIn(
            "use the 600-image set for checkpoint selection",
            REMEDIATION_POLICY["do_not"],
        )

    def test_planned_inventory_does_not_require_held_out(self):
        plan = audit.planned_inventory()
        self.assertEqual(plan["taco_crops"], 3652)
        self.assertEqual(plan["taco_pixel_relation"]["unchanged"], 3191)
        self.assertEqual(plan["taco_pixel_relation"]["modified"], 376)
        self.assertEqual(plan["taco_pixel_relation"]["newly_eligible"], 85)
        self.assertFalse(plan["methods"]["hash_gated_retrieval_exclusive"])
        self.assertFalse(plan["methods"]["classifier_evaluation"])
        self.assertFalse(plan["held_out_authorized"])
        self.assertTrue(TACO_INCLUDED.is_file())

    def test_execute_refuses_without_authorization(self):
        with self.assertRaises(RuntimeError) as ctx:
            execute()
        self.assertIn("not authorized", str(ctx.exception))

    def test_readiness_output_is_isolated(self):
        text = READINESS_DIR.as_posix()
        for path in FORBIDDEN_OUTPUTS:
            self.assertNotIn(path, text)
        self.assertNotEqual(READINESS_DIR, OUTPUT_DIR)

    def test_remediation_distinguishes_source_only(self):
        self.assertIn("training_pixels", REMEDIATION_POLICY["overlap_kinds"])
        self.assertIn("source_only", REMEDIATION_POLICY["overlap_kinds"])
        self.assertTrue(REMEDIATION_POLICY["do_not_automatically_remove_test_images"])
        self.assertIn("EXP-009", REMEDIATION_POLICY["if_confirmed_in"]["TACO"])
        self.assertIn("EXP-010", REMEDIATION_POLICY["inference_only_also_affected"])
        self.assertNotIn("EXP-009", REMEDIATION_POLICY["if_confirmed_in"]["Garbage_v2"])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HeldOutGuardTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
