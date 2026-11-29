"""Regression tests for the isolated EXP-011 verifier.

These tests do not train, freeze a manifest, or open the held-out 600-image set.
"""

import unittest

from .membership import derive_exclusions, load_contaminated_rows, propose_rows
from .protocol import (
    CONTAMINATED_CHECKPOINT_SHA256,
    CONTAMINATED_MANIFEST_SHA256,
    PARENT_SHA256,
    PROJECT_ROOT,
    WEBP_PATHS,
)
from .registers import load_registers, strong_garbage_train_candidates
from .verifier import crossing_confirmed_pairs, verify, verify_contaminated_manifest


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registers = load_registers()
        cls.contaminated = load_contaminated_rows()
        cls.proposal = propose_rows(cls.contaminated, cls.registers)

    def test_contaminated_manifest_is_rejected(self):
        result = verify_contaminated_manifest()
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(
            any("Contaminated 16,578-image manifest" in item for item in result["failures"])
        )
        self.assertGreaterEqual(len(result["leak_garbage_paths"]), 9)

    def test_each_of_nine_validation_leaks_is_detected(self):
        rows = self.contaminated
        leaks = crossing_confirmed_pairs(
            {row["relative_path"] for row in rows},
            self.registers,
        )
        same_source = [
            rec["garbage_path"]
            for rec in self.registers["same_source_11"]
            if rec["approved_validation_path"] in self.registers["val_set"]
            and rec["garbage_path"] in {row["relative_path"] for row in rows}
        ]
        self.assertEqual(len(same_source), 9)
        detected = {item["garbage_path"] for item in leaks}
        for path in same_source:
            with self.subTest(path=path):
                self.assertIn(path, detected)
                subset = [
                    row for row in rows
                    if row["source"] == "TrashNet" or row["relative_path"] == path
                ]
                result = verify(
                    subset,
                    manifest_sha256="subset-not-contaminated",
                    parent_sha256=PARENT_SHA256,
                )
                self.assertEqual(result["status"], "FAIL")
                self.assertIn(path, result["leak_garbage_paths"])
                self.assertEqual(result["leak_garbage_paths"], [path])

    def test_contaminated_checkpoint_is_rejected_as_parent(self):
        proposed = self.proposal["rows"]
        result = verify(
            proposed,
            manifest_sha256="proposed-not-frozen",
            parent_sha256=CONTAMINATED_CHECKPOINT_SHA256,
        )
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(
            any("checkpoint" in item.lower() for item in result["failures"])
        )

    def test_preserved_authorization_hash_is_the_contaminated_original(self):
        from .protocol import AUTHORIZATION_DIR
        from .registers import sha256_file
        from .protocol import CONTAMINATED_AUTHORIZATION_SHA256

        preserved = AUTHORIZATION_DIR / "authorization_contaminated_16578_preserved.json"
        live = AUTHORIZATION_DIR / "authorization.json"
        self.assertEqual(sha256_file(preserved), CONTAMINATED_AUTHORIZATION_SHA256)
        payload = __import__("json").loads(live.read_text())
        self.assertIs(payload["authorized"], False)
        self.assertIs(payload["revoked"], True)

    def test_proposed_membership_drops_confirmed_copies_only(self):
        proposed = self.proposal
        self.assertFalse(proposed["frozen"])
        drop = set(proposed["exclusions"]["drop_from_contaminated_exp011"])
        remaining = {row["relative_path"] for row in proposed["rows"]}
        self.assertFalse(drop & remaining)
        leaks = crossing_confirmed_pairs(remaining, self.registers)
        self.assertEqual(leaks, [])
        self.assertEqual(proposed["training_images"], len(proposed["rows"]))
        self.assertEqual(
            proposed["source_counts"]["TrashNet"],
            2016,
        )
        self.assertEqual(proposed["source_counts"]["TACO"], 3652)
        self.assertEqual(proposed["source_counts"]["Household"], 5657)
        self.assertIn("Garbage v2", proposed["source_counts"])
        self.assertEqual(proposed["validation_images"], 492)
        self.assertEqual(len(proposed["retained_visual_pair_trashnet"]), 25)
        for path in WEBP_PATHS:
            self.assertIn(path, remaining)

    def test_class_weights_are_dynamic(self):
        proposed = self.proposal
        n = proposed["training_images"]
        for name, count in proposed["class_counts"].items():
            expected = n / (6 * count)
            self.assertEqual(proposed["class_weights"][name], expected)

    def test_exclusion_counts_are_derived_not_hardcoded(self):
        contaminated_paths = {row["relative_path"] for row in self.contaminated}
        derived = derive_exclusions(self.registers, contaminated_paths)
        self.assertEqual(len(derived["exact_garbage_copies_of_frozen_val"]), 432)
        self.assertEqual(len(derived["confirmed_same_source_of_frozen_val"]), 11)
        self.assertEqual(len(derived["union_val_side"]), 443)
        self.assertEqual(len(derived["confirmed_garbage_copies_of_frozen_train"]), 6)
        self.assertEqual(
            len(derived["confirmed_visual_garbage_copies_of_frozen_train"]), 25
        )
        self.assertEqual(len(derived["union_train_side_confirmed"]), 31)
        self.assertNotEqual(len(derived["union_val_side"]), 434)
        self.assertEqual(len(derived["val_leaks_in_contaminated"]), 9)
        self.assertEqual(len(derived["sha_train_side_in_contaminated"]), 6)
        self.assertEqual(len(derived["visual_train_side_in_contaminated"]), 25)
        excluded = derived["excluded_from_contaminated_manifest"]
        self.assertEqual(len(excluded), 40)
        self.assertEqual(len(set(excluded)), 40)
        self.assertEqual(len(self.contaminated) - 40, self.proposal["training_images"])

    def test_strong_sift_is_not_auto_confirmed(self):
        remaining = {row["relative_path"] for row in self.proposal["rows"]}
        unresolved = self.proposal["unresolved_strong_garbage_train_candidates"]
        self.assertEqual(unresolved, [])
        visual = self.registers["train_side_visual_confirmed"]
        self.assertEqual(len(visual), 25)
        for rec in visual:
            self.assertEqual(rec["verdict"], "CONFIRMED_SAME_PHOTOGRAPH")
            self.assertEqual(rec["confirmation_basis"], "author_visual_review")
            self.assertNotIn(rec["garbage_path"], remaining)
            self.assertIn(rec["trashnet_path"], remaining)
        contaminated_paths = {row["relative_path"] for row in self.contaminated}
        raw_candidates = strong_garbage_train_candidates(contaminated_paths)
        self.assertGreater(len(raw_candidates), 0)
        for item in raw_candidates:
            self.assertEqual(item["verdict"], "UNRESOLVED_CANDIDATE")

    def test_proposed_rows_do_not_use_contaminated_hash(self):
        result = verify(
            self.proposal["rows"],
            manifest_sha256="proposed-not-frozen",
            parent_sha256=PARENT_SHA256,
        )
        self.assertNotEqual(result.get("status"), None)
        self.assertFalse(
            any(CONTAMINATED_MANIFEST_SHA256 in item for item in result["failures"])
        )
        self.assertEqual(result["train_val_photograph_leaks"], [])
        self.assertEqual(result["remaining_confirmed_train_side_copies"], [])
        self.assertEqual(result["file_sha_overlap"], 0)
        self.assertEqual(result["pixel_sha_overlap"], 0)
        self.assertEqual(result["unresolved_strong_garbage_train_candidates"], 0)
        self.assertEqual(result["status"], "PASS")
        self.assertFalse(result["manifest_frozen"])
        self.assertFalse(result["training_authorized"])
        self.assertTrue(result["training_side_redundancy_not_train_validation_leakage"])
        self.assertTrue(result["candidate_based_not_exhaustive_uniqueness"])

    def test_reintroducing_a_visual_copy_fails(self):
        extra = next(
            row for row in self.contaminated
            if row["relative_path"].endswith("metal/metal_872.jpg")
        )
        rows = list(self.proposal["rows"]) + [extra]
        result = verify(
            rows,
            manifest_sha256="proposed-not-frozen",
            parent_sha256=PARENT_SHA256,
        )
        self.assertEqual(result["status"], "FAIL")
        self.assertIn(extra["relative_path"], result["remaining_train_side_garbage_paths"])

    def test_source_files_are_physically_preserved(self):
        for rec in self.registers["train_side_visual_confirmed"]:
            garbage = PROJECT_ROOT / rec["garbage_path"]
            trashnet = PROJECT_ROOT / rec["trashnet_path"]
            self.assertTrue(garbage.is_file(), rec["garbage_path"])
            self.assertTrue(trashnet.is_file(), rec["trashnet_path"])
        remaining = {row["relative_path"] for row in self.proposal["rows"]}
        self.assertIn("data/trashNet-dataset/metal/metal122.jpg", remaining)
        self.assertIn("data/trashNet-dataset/paper/paper101.jpg", remaining)
        self.assertNotIn("data/garbage-v2/original/metal/metal_872.jpg", remaining)
        self.assertNotIn("data/garbage-v2/original/paper/paper_1279.jpg", remaining)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VerifierTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
