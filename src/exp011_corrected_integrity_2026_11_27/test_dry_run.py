"""Decoder dry-run tests using the intended EXP-011 decoder. No model.fit."""

import unittest

from .dry_run import run_dry_run
from .membership import load_contaminated_rows, propose_rows
from .protocol import WEBP_PATHS
from .registers import load_registers


class DryRunTests(unittest.TestCase):
    def test_pinned_webp_and_sample_jpeg_decode(self):
        registers = load_registers()
        proposed = propose_rows(load_contaminated_rows(), registers)
        by_path = {row["relative_path"]: row for row in proposed["rows"]}
        subset = [by_path[path] for path in WEBP_PATHS]
        jpeg = next(
            row for row in proposed["rows"]
            if row["source"] == "TrashNet" and row["class_name"] == "cardboard"
        )
        subset.append(jpeg)
        val = registers["splits"]["val"][:2]
        result = run_dry_run(subset, val)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["training_decoded"], 3)
        self.assertEqual(result["validation_decoded"], 2)
        self.assertEqual(set(result["webp_decoded"]), set(WEBP_PATHS))
        self.assertFalse(result["model_fit_called"])
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["held_out_600_accessed"])
        self.assertEqual(len(result["first_epoch_order_sha256"]), 64)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DryRunTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
