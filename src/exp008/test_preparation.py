"""Negative and positive checks for the EXP-008 preparation.

These tests do not train, do not screen the full image collection, and do not
open the 600-image set.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.exp008.evidence import write_schema_fixture
from src.exp008.household import SAME_CLASS_REASON, class_weight_audit, decide_group
from src.exp008.near_duplicates import adjudicate, parse_review_records
from src.exp008.protocol import (
    DECISIONS_PATH,
    EXPECTED_COMBINED_COUNTS,
    MEASUREMENTS_PATH,
    TRAINING_AUTHORIZED,
    assert_training_not_authorized,
)


def _member(path, label, digest="a" * 64):
    return {
        "path": path,
        "original_label": label,
        "file_sha256": digest,
        "pixel_sha256": "b" * 64,
    }


class PolicyTests(unittest.TestCase):
    def test_same_class_keeps_lexicographic_minimum(self):
        members = [
            _member("data/comment10_corrected/household/cardboard/b.png", "cardboard"),
            _member("data/comment10_corrected/household/cardboard/a.png", "cardboard"),
        ]
        kept, excluded = decide_group(members)
        self.assertEqual(kept[0]["path"].endswith("/a.png"), True)
        self.assertEqual(excluded[0]["exclusion_reason"], SAME_CLASS_REASON)
        self.assertIsNone(excluded[0]["corrected_label"])

    def test_unknown_cross_class_group_fails(self):
        members = [
            _member("data/comment10_corrected/household/glass/one.png", "glass"),
            _member("data/comment10_corrected/household/plastic/two.png", "plastic"),
        ]
        with self.assertRaises(ValueError):
            decide_group(members)

    def test_mixed_composite_excludes_both(self):
        members = [
            _member("data/comment10_corrected/household/metal/aluminum_soda_cans__Image_250.png", "metal"),
            _member("data/comment10_corrected/household/plastic/plastic_soda_bottles__Image_68.png", "plastic"),
        ]
        kept, excluded = decide_group(members)
        self.assertEqual(kept, [])
        self.assertEqual(len(excluded), 2)
        self.assertEqual(
            {row["exclusion_reason"] for row in excluded},
            {"cross_class_ambiguous_mixed_object_composite"},
        )

    def test_trash_weight_is_not_capped_and_rejects_a_changed_count(self):
        audit = class_weight_audit(dict(EXPECTED_COMBINED_COUNTS))
        self.assertFalse(audit["capped"])
        self.assertFalse(audit["unweighted_arm"])
        self.assertEqual(audit["trash_weight"]["count"], 110)
        changed = dict(EXPECTED_COMBINED_COUNTS)
        changed["trash"] = 111
        with self.assertRaises(ValueError):
            class_weight_audit(changed)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
        self.measurements = json.loads(MEASUREMENTS_PATH.read_text(encoding="utf-8"))
        self.review = {"by_paths": parse_review_records(self.decisions, self.measurements)}
        saved = next(iter(self.review["by_paths"].values()))
        self.pair = {
            "household": saved["household"],
            "validation": saved["validation"],
            "phash_distance": saved["phash"],
            "dhash_distance": saved["dhash"],
            "zncc_32": saved["zncc"],
            "verdict": "review",
            "household_file_sha256": saved["household_file_sha256"],
            "household_pixel_sha256": saved["household_pixel_sha256"],
            "validation_file_sha256": saved["validation_file_sha256"],
            "validation_pixel_sha256": saved["validation_pixel_sha256"],
        }

    def _report(self, unresolved):
        return {
            "transforms": "identity only",
            "held_out_600_used": False,
            "path_overlaps": [],
            "file_sha256_overlaps": [],
            "pixel_sha256_overlaps": [],
            "unresolved": unresolved,
        }

    def test_four_saved_decisions_clear_only_themselves(self):
        unresolved = []
        for saved in self.review["by_paths"].values():
            unresolved.append({
                "household": saved["household"],
                "validation": saved["validation"],
                "phash_distance": saved["phash"],
                "dhash_distance": saved["dhash"],
                "zncc_32": saved["zncc"],
                "verdict": "review",
                "household_file_sha256": saved["household_file_sha256"],
                "household_pixel_sha256": saved["household_pixel_sha256"],
                "validation_file_sha256": saved["validation_file_sha256"],
                "validation_pixel_sha256": saved["validation_pixel_sha256"],
            })
        decision = adjudicate(self._report(unresolved), self.review)
        self.assertEqual(decision["status"], "PASS")
        self.assertEqual(decision["n_cleared"], 4)

    def test_changed_file_hash_fails(self):
        pair = dict(self.pair)
        pair["household_file_sha256"] = "c" * 64
        decision = adjudicate(self._report([pair]), self.review)
        self.assertEqual(decision["status"], "FAIL")

    def test_extra_review_pair_is_not_whitelisted(self):
        extra = dict(self.pair)
        extra["household"] = "data/comment10_corrected/household/metal/new.png"
        decision = adjudicate(self._report([extra]), self.review)
        self.assertEqual(decision["status"], "FAIL")

    def test_confirmed_duplicate_fails(self):
        pair = dict(self.pair)
        pair["verdict"] = "confirmed"
        decision = adjudicate(self._report([pair]), self.review)
        self.assertEqual(decision["status"], "FAIL")

    def test_images_removed_fails_closed(self):
        payload = json.loads(json.dumps(self.decisions))
        payload["decisions"][0]["images_removed"] = True
        with self.assertRaises(ValueError):
            parse_review_records(payload, self.measurements)


class EvidenceTests(unittest.TestCase):
    def test_schema_fixture_stays_outside_the_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            names = write_schema_fixture(Path(temporary) / "schema")
        self.assertIn("val_predictions.csv", names)
        self.assertIn("integrity_audit.json", names)
        with self.assertRaises(RuntimeError):
            write_schema_fixture(Path("experiments/EXP-008-corrected/runs/seed_42"))

    def test_training_call_is_blocked(self):
        self.assertFalse(TRAINING_AUTHORIZED)
        with self.assertRaises(RuntimeError):
            assert_training_not_authorized()


if __name__ == "__main__":
    unittest.main()
