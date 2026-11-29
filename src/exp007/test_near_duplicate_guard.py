"""Isolated tests for the EXP-007 near-duplicate guard.

These tests build their cases in memory. They do not modify datasets,
review evidence, checkpoints, or the 600-image held-out set, and they do
not call the live image screen.
"""

import copy
import json

from src.exp007.near_duplicates import (
    adjudicate,
    approved_manifests_match,
    load_saved_review,
    parse_review_records,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
HASH_D = "d" * 64


def _pair(realwaste, validation, dhash=8, phash=20, zncc=0.80, verdict="review"):
    return {
        "realwaste": realwaste,
        "validation": validation,
        "phash_distance": phash,
        "dhash_distance": dhash,
        "zncc_32": zncc,
        "verdict": verdict,
        "realwaste_file_sha256": HASH_A,
        "realwaste_pixel_sha256": HASH_B,
        "validation_file_sha256": HASH_C,
        "validation_pixel_sha256": HASH_D,
    }


def _review_row(realwaste, validation, dhash=8, phash=20, zncc=0.80, decision="REJECTED_DIFFERENT_IMAGE"):
    return {
        "pair_id": 1,
        "realwaste": realwaste,
        "validation": validation,
        "decision": decision,
        "dhash": dhash,
        "phash": phash,
        "zncc": zncc,
    }


def _report(pairs):
    return {
        "transforms": "identity only",
        "hash_threshold": 10,
        "confirm_zncc": 0.90,
        "review_zncc": 0.75,
        "held_out_600_used": False,
        "status": "UNVERIFIED",
        "n_unresolved": len(pairs),
        "unresolved": pairs,
        "path_overlaps": [],
        "file_sha256_overlaps": [],
        "pixel_sha256_overlaps": [],
    }


def _saved(*rows):
    return {"by_paths": {(row["realwaste"], row["validation"]): row for row in rows}}


def _expect_block(name, report, review, manifest_ok=True):
    result = adjudicate(report, review, manifest_ok)
    ok = result["blocking_for_training"] is True and result["status"] == "FAIL" and result["n_cleared"] == 0
    return ok, result["failures"]


def main():
    outcomes = []
    realwaste = "data/comment10_corrected/realwaste/cardboard/example.jpg"
    validation = "data/trashNet-dataset/paper/paper1.jpg"
    base_pair = _pair(realwaste, validation)
    base_row = _review_row(realwaste, validation)
    base_report = _report([base_pair])
    base_review = _saved(base_row)

    cleared = adjudicate(base_report, base_review, True)
    outcomes.append((
        "positive synthetic rejected pair",
        cleared["status"] == "PASS" and cleared["n_cleared"] == 1 and cleared["blocking_for_training"] is False,
        cleared["failures"],
    ))

    confirmed = _report([_pair(realwaste, validation, zncc=0.95, verdict="confirmed")])
    ok, detail = _expect_block("confirmed", confirmed, base_review)
    outcomes.append(("1. confirmed duplicate", ok, detail))

    unresolved_row = _review_row(realwaste, validation, decision="UNRESOLVED")
    ok, detail = _expect_block("unresolved", base_report, _saved(unresolved_row))
    outcomes.append(("2. unresolved candidate", ok, detail))

    ok, detail = _expect_block("missing", base_report, _saved())
    outcomes.append(("3. missing review decision", ok, detail))

    extra = _pair(
        "data/comment10_corrected/realwaste/metal/new.jpg",
        "data/trashNet-dataset/glass/glass1.jpg",
    )
    ok, detail = _expect_block("new", _report([base_pair, extra]), base_review)
    outcomes.append(("4. new unreviewed candidate", ok, detail))

    changed_train = _report([_pair(realwaste, validation, dhash=9)])
    ok, detail = _expect_block("changed train", changed_train, base_review)
    outcomes.append(("5. changed training image", ok, detail))

    changed_val = _report([_pair(realwaste, validation, phash=21)])
    ok, detail = _expect_block("changed val", changed_val, base_review)
    outcomes.append(("6. changed validation image", ok, detail))

    ok, detail = _expect_block("manifest", base_report, base_review, manifest_ok=False)
    outcomes.append(("7. changed manifest", ok, detail))

    malformed = False
    try:
        parse_review_records({"summary": {}, "decisions": [{}, {}]}, {"n_pairs": 1, "pairs": []})
    except ValueError:
        malformed = True
    outcomes.append(("8. malformed review record", malformed, "ValueError" if malformed else "accepted"))

    conflict = copy.deepcopy(base_review)
    conflict["by_paths"][(realwaste, validation)]["decision"] = "CONFIRMED_DUPLICATE"
    ok, detail = _expect_block("conflict", base_report, conflict)
    outcomes.append(("8b. contradictory stored decision", ok, detail))

    overlapped = _report([base_pair])
    overlapped["path_overlaps"] = [{"realwaste": realwaste, "validation": realwaste}]
    ok, detail = _expect_block("path", overlapped, base_review)
    outcomes.append(("9. path overlap", ok, detail))

    file_overlap = _report([base_pair])
    file_overlap["file_sha256_overlaps"] = [{"realwaste": realwaste, "validation": validation}]
    ok, detail = _expect_block("file", file_overlap, base_review)
    outcomes.append(("10. SHA-256 file overlap", ok, detail))

    pixel_overlap = _report([base_pair])
    pixel_overlap["pixel_sha256_overlaps"] = [{"realwaste": realwaste, "validation": validation}]
    ok, detail = _expect_block("pixel", pixel_overlap, base_review)
    outcomes.append(("11. decoded-pixel overlap", ok, detail))

    wrong = _report([_pair(realwaste, "data/trashNet-dataset/paper/paper2.jpg")])
    ok, detail = _expect_block("wrong pair", wrong, base_review)
    outcomes.append(("12. decision for the wrong image pair", ok, detail))

    saved = load_saved_review()
    rows = list(saved["by_paths"].values())
    live_pairs = [
        _pair(row["realwaste"], row["validation"], row["dhash"], row["phash"], row["zncc"])
        for row in rows
    ]
    recognized = adjudicate(_report(live_pairs), saved, True)
    outcomes.append((
        "saved 247 decisions recognized individually",
        (
            len(rows) == 247
            and all(row["decision"] == "REJECTED_DIFFERENT_IMAGE" for row in rows)
            and recognized["status"] == "PASS"
            and recognized["n_cleared"] == 247
            and recognized["n_confirmed"] == 0
        ),
        recognized["failures"][:3],
    ))

    mutated_validation = ["data/trashNet-dataset/paper/missing.jpg"]
    outcomes.append((
        "approved manifest rejects a substituted validation list",
        approved_manifests_match(
            ["data/comment10_corrected/realwaste/cardboard/missing.jpg"],
            mutated_validation,
        ) is False,
        "manifest comparison",
    ))

    failed = [name for name, passed, _detail in outcomes if not passed]
    for name, passed, detail in outcomes:
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}", flush=True)
    print(json.dumps({"failed": failed, "n": len(outcomes)}), flush=True)
    return not failed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
