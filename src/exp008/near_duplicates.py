"""Household-versus-validation screen for EXP-008.

The four stored decisions are the only review-band clearances. Every other
candidate remains subject to the numeric rule, and a new review-band pair
fails closed. This module does not open the 600-image set.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.exp008.identity import canonical_image_path, decoded_pixel_sha256, sha256_file
from src.exp008.protocol import (
    DECISIONS_PATH,
    DECISIONS_SHA256,
    MEASUREMENTS_PATH,
    MEASUREMENTS_SHA256,
    NEAR_DUPLICATE_CONFIRM_ZNCC,
    NEAR_DUPLICATE_HASH_T,
    NEAR_DUPLICATE_REVIEW_ZNCC,
    PROJECT_ROOT,
    SCREEN_LIMIT,
    VAL_TXT_SHA256,
)

POP8 = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
ZNCC_MATCH_TOLERANCE = 1e-5
IDENTITY_BINDING = (
    "A review-band pair is cleared only when its canonical paths, file "
    "SHA-256 values, decoded-pixel SHA-256 values, dHash, pHash, and 32x32 "
    "ZNCC match one stored REJECTED_DIFFERENT_IMAGE decision. A count of four "
    "is not clearance. Hash candidates below the review correlation are not "
    "whitelisted."
)

APPROVED_PAIRS = (
    {
        "pair_id": "HH-VAL-001",
        "household": "data/comment10_corrected/household/metal/aluminum_food_cans__Image_145.png",
        "validation": "data/trashNet-dataset/metal/metal2.jpg",
        "dhash": 8,
        "phash": 12,
        "zncc_6dp": 0.815520,
        "observation": "studio silver food can versus a crushed gold can lid",
    },
    {
        "pair_id": "HH-VAL-002",
        "household": "data/comment10_corrected/household/metal/aluminum_food_cans__Image_165.png",
        "validation": "data/trashNet-dataset/metal/metal2.jpg",
        "dhash": 10,
        "phash": 14,
        "zncc_6dp": 0.778981,
        "observation": "studio food can with a gold pull-tab versus the same crushed lid",
    },
    {
        "pair_id": "HH-VAL-003",
        "household": "data/comment10_corrected/household/metal/aluminum_soda_cans__Image_181.png",
        "validation": "data/trashNet-dataset/metal/metal2.jpg",
        "dhash": 8,
        "phash": 16,
        "zncc_6dp": 0.756508,
        "observation": "studio soda-can top versus the same crushed lid",
    },
    {
        "pair_id": "HH-VAL-004",
        "household": "data/comment10_corrected/household/cardboard/cardboard_packaging__Image_62.png",
        "validation": "data/trashNet-dataset/plastic/plastic256.jpg",
        "dhash": 8,
        "phash": 20,
        "zncc_6dp": 0.750076,
        "observation": "open cardboard cartons versus a green bottle cap",
    },
)


def _pack(bits):
    return np.packbits(bits.astype(np.uint8)).view(">u8")[0].astype(np.uint64)


def phash_dhash_thumb(gray):
    from scipy.fft import dctn

    g32 = gray.resize((32, 32), Image.LANCZOS, reducing_gap=2.0)
    arr = np.asarray(g32, dtype=np.float64)
    low = dctn(arr, norm="ortho")[:8, :8].flatten()
    phash = _pack(low > np.median(low[1:]))
    g98 = np.asarray(gray.resize((9, 8), Image.LANCZOS, reducing_gap=2.0), dtype=np.float64)
    dhash = _pack((g98[:, 1:] > g98[:, :-1]).flatten())
    return np.uint64(phash), np.uint64(dhash), np.asarray(g32, dtype=np.uint8).flatten()


def image_features(relative):
    path = PROJECT_ROOT / canonical_image_path(relative)
    file_sha = sha256_file(path)
    pixel_sha, _shape = decoded_pixel_sha256(path)
    with Image.open(path) as image:
        image.load()
        gray = image.convert("L")
    phash, dhash, thumb = phash_dhash_thumb(gray)
    return {
        "path": canonical_image_path(relative),
        "file_sha256": file_sha,
        "pixel_sha256": pixel_sha,
        "phash": phash,
        "dhash": dhash,
        "thumb": thumb,
    }


def _hamming(left, right):
    xor = np.bitwise_xor(left[:, None], right[None, :])
    xor = np.ascontiguousarray(xor)
    return POP8[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1, dtype=np.int16)


def _znorm(thumbs):
    values = thumbs.astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms


def _verdict(phash_distance, dhash_distance, zncc):
    smallest = min(int(phash_distance), int(dhash_distance))
    if smallest <= NEAR_DUPLICATE_HASH_T and float(zncc) >= NEAR_DUPLICATE_CONFIRM_ZNCC:
        return "confirmed"
    if smallest <= NEAR_DUPLICATE_HASH_T and float(zncc) >= NEAR_DUPLICATE_REVIEW_ZNCC:
        return "review"
    return "rejected"


def measure_approved_pairs():
    """Recompute the four reviewed pairs and stop if they no longer match."""
    rows = []
    for spec in APPROVED_PAIRS:
        household = image_features(spec["household"])
        validation = image_features(spec["validation"])
        phash = int(bin(int(household["phash"] ^ validation["phash"])).count("1"))
        dhash = int(bin(int(household["dhash"] ^ validation["dhash"])).count("1"))
        left = household["thumb"].astype(np.float64)
        right = validation["thumb"].astype(np.float64)
        left -= left.mean()
        right -= right.mean()
        zncc = float((left @ right) / (np.linalg.norm(left) * np.linalg.norm(right)))
        if dhash != spec["dhash"] or phash != spec["phash"]:
            raise ValueError(
                f"{spec['pair_id']} distances are dHash {dhash} pHash {phash}"
            )
        if abs(zncc - spec["zncc_6dp"]) > 1e-5:
            raise ValueError(f"{spec['pair_id']} ZNCC is {zncc}")
        if _verdict(phash, dhash, zncc) != "review":
            raise ValueError(f"{spec['pair_id']} is no longer in the review band")
        rows.append({
            "pair_id": spec["pair_id"],
            "household": household["path"],
            "validation": validation["path"],
            "household_file_sha256": household["file_sha256"],
            "household_pixel_sha256": household["pixel_sha256"],
            "validation_file_sha256": validation["file_sha256"],
            "validation_pixel_sha256": validation["pixel_sha256"],
            "dhash": dhash,
            "phash": phash,
            "zncc_32": zncc,
            "decision": "REJECTED_DIFFERENT_IMAGE",
            "images_removed": False,
            "observation": spec["observation"],
        })
    if len({row["pair_id"] for row in rows}) != 4:
        raise ValueError("The four review pairs are not unique")
    return rows


def review_payloads(rows):
    decisions = {
        "summary": {
            "n_pairs": 4,
            "REJECTED_DIFFERENT_IMAGE": 4,
            "CONFIRMED_DUPLICATE": 0,
            "UNRESOLVED": 0,
            "whitelist_scope": "these four pairs only",
        },
        "screen_limit": SCREEN_LIMIT,
        "transforms": "identity only",
        "hash_threshold": NEAR_DUPLICATE_HASH_T,
        "confirm_zncc": NEAR_DUPLICATE_CONFIRM_ZNCC,
        "review_zncc": NEAR_DUPLICATE_REVIEW_ZNCC,
        "decisions": [
            {
                "pair_id": row["pair_id"],
                "household": row["household"],
                "validation": row["validation"],
                "decision": row["decision"],
                "images_removed": False,
                "review_provenance": "visual comparison during the authorized EXP-008 preparation",
            }
            for row in rows
        ],
    }
    measurements = {
        "n_pairs": 4,
        "identity_binding": IDENTITY_BINDING,
        "transforms": "identity only",
        "pairs": [
            {
                "pair_id": row["pair_id"],
                "household": row["household"],
                "validation": row["validation"],
                "household_file_sha256": row["household_file_sha256"],
                "household_pixel_sha256": row["household_pixel_sha256"],
                "validation_file_sha256": row["validation_file_sha256"],
                "validation_pixel_sha256": row["validation_pixel_sha256"],
                "screen_dhash_distance": row["dhash"],
                "screen_phash_distance": row["phash"],
                "screen_zncc_32": row["zncc_32"],
                "observation": row["observation"],
            }
            for row in rows
        ],
    }
    return decisions, measurements


def write_review_files(rows):
    if DECISIONS_PATH.exists() or MEASUREMENTS_PATH.exists():
        raise FileExistsError("Refusing to overwrite EXP-008 review evidence")
    decisions, measurements = review_payloads(rows)
    DECISIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for path, payload in ((DECISIONS_PATH, decisions), (MEASUREMENTS_PATH, measurements)):
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
    return {
        "decisions_sha256": sha256_file(DECISIONS_PATH),
        "measurements_sha256": sha256_file(MEASUREMENTS_PATH),
    }


def parse_review_records(decisions_payload, measurements_payload):
    if not isinstance(decisions_payload, dict) or not isinstance(measurements_payload, dict):
        raise ValueError("Review evidence is not a JSON object")
    summary = decisions_payload.get("summary")
    decisions = decisions_payload.get("decisions")
    measurements = measurements_payload.get("pairs")
    if not isinstance(summary, dict) or not isinstance(decisions, list) or not isinstance(measurements, list):
        raise ValueError("Review evidence is missing decisions or measurements")
    if summary.get("n_pairs") != 4 or len(decisions) != 4 or len(measurements) != 4:
        raise ValueError("Review evidence is not the four approved pairs")
    if summary.get("whitelist_scope") != "these four pairs only":
        raise ValueError("Review evidence widens the whitelist")
    if summary.get("CONFIRMED_DUPLICATE") != 0 or summary.get("UNRESOLVED") != 0:
        raise ValueError("Review summary reports a confirmed or unresolved pair")
    by_id = {}
    for measurement in measurements:
        pair_id = measurement.get("pair_id")
        if pair_id in by_id:
            raise ValueError(f"Repeated measurement id {pair_id}")
        by_id[pair_id] = measurement
    by_paths = {}
    for decision in decisions:
        measurement = by_id.get(decision.get("pair_id"))
        if measurement is None:
            raise ValueError(f"Pair {decision.get('pair_id')} has no measurement")
        household = canonical_image_path(decision["household"])
        validation = canonical_image_path(decision["validation"])
        if household != canonical_image_path(measurement["household"]) or validation != canonical_image_path(measurement["validation"]):
            raise ValueError(f"Decision and measurement paths differ for {decision.get('pair_id')}")
        key = (household, validation)
        if key in by_paths:
            raise ValueError(f"Two decisions exist for {household}")
        if decision.get("decision") != "REJECTED_DIFFERENT_IMAGE":
            raise ValueError(f"Pair {decision.get('pair_id')} is not a rejection")
        if decision.get("images_removed") is not False:
            raise ValueError(f"Pair {decision.get('pair_id')} does not keep both images")
        identities = (
            measurement.get("household_file_sha256"),
            measurement.get("household_pixel_sha256"),
            measurement.get("validation_file_sha256"),
            measurement.get("validation_pixel_sha256"),
        )
        if any(not isinstance(value, str) or len(value) != 64 for value in identities):
            raise ValueError(f"Pair {decision.get('pair_id')} is missing a SHA-256 identity")
        by_paths[key] = {
            "pair_id": decision["pair_id"],
            "household": household,
            "validation": validation,
            "decision": "REJECTED_DIFFERENT_IMAGE",
            "dhash": int(measurement["screen_dhash_distance"]),
            "phash": int(measurement["screen_phash_distance"]),
            "zncc": float(measurement["screen_zncc_32"]),
            "household_file_sha256": identities[0],
            "household_pixel_sha256": identities[1],
            "validation_file_sha256": identities[2],
            "validation_pixel_sha256": identities[3],
        }
    if summary.get("REJECTED_DIFFERENT_IMAGE") != len(by_paths):
        raise ValueError("Rejection count does not match the unique pairs")
    return by_paths


def load_saved_review():
    if not DECISIONS_PATH.is_file() or not MEASUREMENTS_PATH.is_file():
        raise ValueError("Saved Household review evidence is missing")
    decisions_sha = sha256_file(DECISIONS_PATH)
    measurements_sha = sha256_file(MEASUREMENTS_PATH)
    if DECISIONS_SHA256 and decisions_sha != DECISIONS_SHA256:
        raise ValueError("Household decision file hash changed")
    if MEASUREMENTS_SHA256 and measurements_sha != MEASUREMENTS_SHA256:
        raise ValueError("Household measurement file hash changed")
    payload = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    measurements = json.loads(MEASUREMENTS_PATH.read_text(encoding="utf-8"))
    if payload.get("screen_limit") != SCREEN_LIMIT:
        raise ValueError("Review file does not record the screen limit")
    return {
        "by_paths": parse_review_records(payload, measurements),
        "decisions_sha256": decisions_sha,
        "measurements_sha256": measurements_sha,
    }


def screen(household_paths, validation_paths):
    """Identity-only screen. Returns candidates; it does not clear them."""
    from src.retraining.protocol import VAL_MANIFEST

    if sha256_file(VAL_MANIFEST) != VAL_TXT_SHA256:
        raise ValueError("Validation manifest hash changed")
    household = [image_features(path) for path in household_paths]
    validation = [image_features(path) for path in validation_paths]
    household_paths = [row["path"] for row in household]
    validation_paths = [row["path"] for row in validation]
    path_overlap = sorted(set(household_paths) & set(validation_paths))
    household_files = {}
    household_pixels = {}
    for row in household:
        household_files.setdefault(row["file_sha256"], row["path"])
        household_pixels.setdefault(row["pixel_sha256"], row["path"])
    file_overlap = []
    pixel_overlap = []
    for row in validation:
        if row["file_sha256"] in household_files:
            file_overlap.append({"household": household_files[row["file_sha256"]], "validation": row["path"]})
        if row["pixel_sha256"] in household_pixels:
            pixel_overlap.append({"household": household_pixels[row["pixel_sha256"]], "validation": row["path"]})
    ph = _hamming(
        np.array([row["phash"] for row in household], dtype=np.uint64),
        np.array([row["phash"] for row in validation], dtype=np.uint64),
    )
    dh = _hamming(
        np.array([row["dhash"] for row in household], dtype=np.uint64),
        np.array([row["dhash"] for row in validation], dtype=np.uint64),
    )
    smallest = np.minimum(ph, dh)
    candidate_index = np.argwhere(smallest <= NEAR_DUPLICATE_HASH_T)
    household_thumb = _znorm(np.stack([row["thumb"] for row in household]))
    validation_thumb = _znorm(np.stack([row["thumb"] for row in validation]))
    candidates = []
    for i, j in candidate_index:
        zncc = float(household_thumb[i] @ validation_thumb[j])
        verdict = _verdict(int(ph[i, j]), int(dh[i, j]), zncc)
        candidates.append({
            "household": household[i]["path"],
            "validation": validation[j]["path"],
            "phash_distance": int(ph[i, j]),
            "dhash_distance": int(dh[i, j]),
            "zncc_32": zncc,
            "verdict": verdict,
            "household_file_sha256": household[i]["file_sha256"],
            "household_pixel_sha256": household[i]["pixel_sha256"],
            "validation_file_sha256": validation[j]["file_sha256"],
            "validation_pixel_sha256": validation[j]["pixel_sha256"],
        })
    unresolved = [pair for pair in candidates if pair["verdict"] in {"confirmed", "review"}]
    return {
        "transforms": "identity only",
        "hash_threshold": NEAR_DUPLICATE_HASH_T,
        "confirm_zncc": NEAR_DUPLICATE_CONFIRM_ZNCC,
        "review_zncc": NEAR_DUPLICATE_REVIEW_ZNCC,
        "held_out_600_used": False,
        "screen_limit": SCREEN_LIMIT,
        "n_household": len(household),
        "n_validation": len(validation),
        "minimum_phash": int(ph.min()) if ph.size else None,
        "minimum_dhash": int(dh.min()) if dh.size else None,
        "n_candidates": len(candidates),
        "n_unresolved": len(unresolved),
        "n_resolved_hash_collisions": sum(pair["verdict"] == "rejected" for pair in candidates),
        "path_overlaps": path_overlap,
        "file_sha256_overlaps": file_overlap,
        "pixel_sha256_overlaps": pixel_overlap,
        "summary": {
            "confirmed": sum(pair["verdict"] == "confirmed" for pair in candidates),
            "review": sum(pair["verdict"] == "review" for pair in candidates),
        },
        "unresolved": unresolved,
    }


def adjudicate(report, review):
    failures = []
    if report.get("transforms") != "identity only":
        failures.append("screen transform is not identity only")
    if report.get("held_out_600_used") is not False:
        failures.append("screen reports held-out use")
    if report.get("path_overlaps"):
        failures.append(f"{len(report['path_overlaps'])} path overlaps")
    if report.get("file_sha256_overlaps"):
        failures.append(f"{len(report['file_sha256_overlaps'])} file-hash overlaps")
    if report.get("pixel_sha256_overlaps"):
        failures.append(f"{len(report['pixel_sha256_overlaps'])} decoded-pixel overlaps")
    by_paths = review["by_paths"]
    confirmed = []
    review_band = []
    for pair in report.get("unresolved") or []:
        if pair.get("verdict") == "confirmed":
            confirmed.append(pair)
        elif pair.get("verdict") == "review":
            review_band.append(pair)
        else:
            failures.append("unexpected unresolved verdict")
    if confirmed:
        failures.append(f"{len(confirmed)} confirmed duplicates")
    live_keys = []
    matches = []
    for pair in review_band:
        key = (canonical_image_path(pair["household"]), canonical_image_path(pair["validation"]))
        live_keys.append(key)
        saved = by_paths.get(key)
        if saved is None:
            failures.append(f"missing review decision for {key[0]}")
            continue
        identities = (
            pair.get("household_file_sha256"),
            pair.get("household_pixel_sha256"),
            pair.get("validation_file_sha256"),
            pair.get("validation_pixel_sha256"),
        )
        stored = (
            saved["household_file_sha256"],
            saved["household_pixel_sha256"],
            saved["validation_file_sha256"],
            saved["validation_pixel_sha256"],
        )
        if identities != stored:
            failures.append(f"image identity changed for {key[0]}")
            continue
        if int(pair["dhash_distance"]) != saved["dhash"] or int(pair["phash_distance"]) != saved["phash"]:
            failures.append(f"perceptual distances changed for {key[0]}")
            continue
        if abs(float(pair["zncc_32"]) - saved["zncc"]) > ZNCC_MATCH_TOLERANCE:
            failures.append(f"correlation changed for {key[0]}")
            continue
        matches.append(saved["pair_id"])
    if len(live_keys) != len(set(live_keys)):
        failures.append("the live screen repeated a review-band pair")
    if set(live_keys) != set(by_paths):
        failures.append("live review-band pairs do not equal the four stored decisions")
    blocking = bool(failures)
    return {
        "status": "FAIL" if blocking else "PASS",
        "blocking_for_training": blocking,
        "failures": failures,
        "n_cleared": 0 if blocking else len(matches),
        "n_saved_decisions": len(by_paths),
        "matches": [] if blocking else matches,
        "identity_binding": IDENTITY_BINDING,
        "screen_limit": SCREEN_LIMIT,
    }


def training_guard(household_paths, validation_paths):
    report = screen(household_paths, validation_paths)
    try:
        review = load_saved_review()
        decision = adjudicate(report, review)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        review = None
        decision = {
            "status": "FAIL",
            "blocking_for_training": True,
            "failures": [f"review evidence is unusable: {exc}"],
            "n_cleared": 0,
            "n_saved_decisions": None,
            "matches": [],
            "identity_binding": IDENTITY_BINDING,
            "screen_limit": SCREEN_LIMIT,
        }
    decision["screen"] = {
        "n_candidates": report["n_candidates"],
        "n_unresolved": report["n_unresolved"],
        "n_resolved_hash_collisions": report["n_resolved_hash_collisions"],
        "minimum_dhash": report["minimum_dhash"],
        "minimum_phash": report["minimum_phash"],
        "summary": report["summary"],
        "path_overlaps": report["path_overlaps"],
        "file_sha256_overlaps": report["file_sha256_overlaps"],
        "pixel_sha256_overlaps": report["pixel_sha256_overlaps"],
    }
    if review is not None:
        decision["decisions_sha256"] = review["decisions_sha256"]
        decision["measurements_sha256"] = review["measurements_sha256"]
    return decision


def assert_no_blocking_near_duplicates(household_paths, validation_paths):
    decision = training_guard(household_paths, validation_paths)
    if decision["blocking_for_training"] or decision["status"] != "PASS":
        reason = "; ".join(decision["failures"]) or decision["status"]
        raise RuntimeError(f"Household near-duplicate guard is blocking: {reason}")
    return decision
