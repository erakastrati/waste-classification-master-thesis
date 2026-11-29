"""Perceptual comparison of corrected RealWaste with the validation manifest.

The screen uses the pHash, dHash, and 32x32 ZNCC definitions from
src/data_audit/check_duplicates.py. It opens only the corrected RealWaste
images and the approved validation images. It does not open
data/real_test_dataset and it does not decide that a similar photograph is
acceptable training data.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

from src.exp007.protocol import (
    NEAR_DUPLICATE_CONFIRM_ZNCC,
    NEAR_DUPLICATE_HASH_T,
    NEAR_DUPLICATE_REVIEW_ZNCC,
    PROJECT_ROOT,
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/EXP-007_realwaste_validation_near_duplicates"
)
POP8 = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _pack(bits):
    return np.packbits(bits.astype(np.uint8)).view(">u8")[0].astype(np.uint64)


def phash_dhash_thumb(gray):
    """Match check_duplicates.phash_dhash_thumb for one untransformed image."""
    g32 = gray.resize((32, 32), Image.LANCZOS, reducing_gap=2.0)
    arr = np.asarray(g32, dtype=np.float64)
    low = dctn(arr, norm="ortho")[:8, :8].flatten()
    median = np.median(low[1:])
    phash = _pack(low > median)
    g98 = np.asarray(gray.resize((9, 8), Image.LANCZOS, reducing_gap=2.0), dtype=np.float64)
    dhash = _pack((g98[:, 1:] > g98[:, :-1]).flatten())
    return phash, dhash, np.asarray(g32, dtype=np.uint8).flatten()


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
    smallest = min(phash_distance, dhash_distance)
    if smallest <= NEAR_DUPLICATE_HASH_T and zncc >= NEAR_DUPLICATE_CONFIRM_ZNCC:
        return "confirmed"
    if zncc >= NEAR_DUPLICATE_REVIEW_ZNCC:
        return "review"
    return "rejected"


def _features(relative):
    if "real_test_dataset" in relative:
        raise ValueError(f"Refusing to open a held-out path: {relative}")
    path = PROJECT_ROOT / relative
    data = path.read_bytes()
    file_sha = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    pixel_sha = hashlib.sha256(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()
    phash, dhash, thumb = phash_dhash_thumb(rgb.convert("L"))
    return file_sha, pixel_sha, np.uint64(phash), np.uint64(dhash), thumb, list(pixels.shape)


def _pair_record(
    realwaste_path,
    validation_path,
    phash_distance,
    dhash_distance,
    zncc,
    realwaste_file_sha256,
    realwaste_pixel_sha256,
    validation_file_sha256,
    validation_pixel_sha256,
):
    return {
        "realwaste": realwaste_path,
        "validation": validation_path,
        "realwaste_class": Path(realwaste_path).parent.name,
        "validation_class": Path(validation_path).parent.name,
        "phash_distance": int(phash_distance),
        "dhash_distance": int(dhash_distance),
        "zncc_32": float(zncc),
        "verdict": _verdict(int(phash_distance), int(dhash_distance), float(zncc)),
        "realwaste_file_sha256": realwaste_file_sha256,
        "realwaste_pixel_sha256": realwaste_pixel_sha256,
        "validation_file_sha256": validation_file_sha256,
        "validation_pixel_sha256": validation_pixel_sha256,
    }


def _contact_sheet(pairs):
    if not pairs:
        return None
    thumb_w, thumb_h = 180, 180
    label_h = 36
    canvas = Image.new("RGB", (thumb_w * 2 + 8, (thumb_h + label_h) * len(pairs)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, pair in enumerate(pairs):
        top = row * (thumb_h + label_h)
        for column, key in enumerate(("realwaste", "validation")):
            with Image.open(PROJECT_ROOT / pair[key]) as image:
                image = image.convert("RGB")
                image.thumbnail((thumb_w, thumb_h))
                tile = Image.new("RGB", (thumb_w, thumb_h), "white")
                tile.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
            canvas.paste(tile, (column * (thumb_w + 8), top))
        left_name = Path(pair["realwaste"]).name
        right_name = Path(pair["validation"]).name
        draw.text(
            (4, top + thumb_h + 2),
            (
                f"{pair['realwaste_class']} {left_name[:28]} | "
                f"{pair['validation_class']} {right_name[:22]}"
            ),
            fill="black",
        )
        draw.text(
            (4, top + thumb_h + 16),
            (
                f"dHash {pair['dhash_distance']}  pHash {pair['phash_distance']}  "
                f"ZNCC {pair['zncc_32']:.4f}  {pair['verdict']}"
            ),
            fill="black",
        )
    destination = AUDIT_DIR / "contact_sheet.png"
    canvas.save(destination)
    return destination.relative_to(PROJECT_ROOT).as_posix()


def screen(realwaste_paths, validation_paths, write=False):
    """Compare every corrected RealWaste image with every validation image."""
    if any("real_test_dataset" in path for path in realwaste_paths + validation_paths):
        raise ValueError("The near-duplicate screen received a held-out path")
    def _load_all(paths, label):
        rows = []
        for index, path in enumerate(paths, start=1):
            rows.append(_features(path))
            if index % 500 == 0 or index == len(paths):
                print(f"hashed {label} {index}/{len(paths)}", flush=True)
        return rows

    realwaste = _load_all(realwaste_paths, "realwaste")
    validation = _load_all(validation_paths, "validation")
    if int(_hamming(np.array([realwaste[0][2]]), np.array([realwaste[0][2]]))[0, 0]) != 0:
        raise RuntimeError("Hamming distance of a hash with itself is not zero")

    path_overlap = [
        {"realwaste": path, "validation": path}
        for path in validation_paths
        if path in set(realwaste_paths)
    ]
    file_overlap = []
    pixel_overlap = []
    validation_files = {}
    validation_pixels = {}
    for path, row in zip(validation_paths, validation):
        validation_files.setdefault(row[0], path)
        validation_pixels.setdefault(row[1], path)
    for path, row in zip(realwaste_paths, realwaste):
        file_match = validation_files.get(row[0])
        pixel_match = validation_pixels.get(row[1])
        if file_match is not None:
            file_overlap.append({"realwaste": path, "validation": file_match})
        if pixel_match is not None:
            pixel_overlap.append({"realwaste": path, "validation": pixel_match})

    realwaste_phash = np.array([row[2] for row in realwaste], dtype=np.uint64)
    realwaste_dhash = np.array([row[3] for row in realwaste], dtype=np.uint64)
    validation_phash = np.array([row[2] for row in validation], dtype=np.uint64)
    validation_dhash = np.array([row[3] for row in validation], dtype=np.uint64)
    phash_distance = _hamming(realwaste_phash, validation_phash)
    dhash_distance = _hamming(realwaste_dhash, validation_dhash)
    smallest = np.minimum(phash_distance, dhash_distance)
    candidate_index = np.argwhere(smallest <= NEAR_DUPLICATE_HASH_T)

    nearest_flat = np.argpartition(smallest.ravel(), 5)[:5]
    nearest_index = np.column_stack(np.unravel_index(nearest_flat, smallest.shape))
    selected = {(int(i), int(j)) for i, j in candidate_index}
    selected.update((int(i), int(j)) for i, j in nearest_index)

    realwaste_thumb = _znorm(np.stack([row[4] for row in realwaste]))
    validation_thumb = _znorm(np.stack([row[4] for row in validation]))
    pairs = []
    for i, j in sorted(selected):
        zncc = float(realwaste_thumb[i] @ validation_thumb[j])
        pairs.append(_pair_record(
            realwaste_paths[i],
            validation_paths[j],
            phash_distance[i, j],
            dhash_distance[i, j],
            zncc,
            realwaste[i][0],
            realwaste[i][1],
            validation[j][0],
            validation[j][1],
        ))
    candidates = [
        pair for pair in pairs
        if min(pair["phash_distance"], pair["dhash_distance"]) <= NEAR_DUPLICATE_HASH_T
    ]
    unresolved = [pair for pair in candidates if pair["verdict"] in {"confirmed", "review"}]
    resolved = [pair for pair in candidates if pair["verdict"] == "rejected"]
    ranked = sorted(
        candidates,
        key=lambda pair: (-pair["zncc_32"], pair["dhash_distance"], pair["phash_distance"]),
    )
    nearest = sorted(
        pairs,
        key=lambda pair: (
            min(pair["phash_distance"], pair["dhash_distance"]),
            pair["dhash_distance"],
        ),
    )[:5]
    blocking = bool(path_overlap or file_overlap or pixel_overlap or unresolved)
    if path_overlap or file_overlap or pixel_overlap or any(
        pair["verdict"] == "confirmed" for pair in candidates
    ):
        status = "FAIL"
    elif unresolved:
        status = "UNVERIFIED"
    else:
        status = "PASS"
    report = {
        "comparison": "corrected RealWaste versus trashnet_seed42_dedup/val.txt",
        "held_out_600_used": False,
        "transforms": "identity only",
        "hash_threshold": NEAR_DUPLICATE_HASH_T,
        "confirm_zncc": NEAR_DUPLICATE_CONFIRM_ZNCC,
        "review_zncc": NEAR_DUPLICATE_REVIEW_ZNCC,
        "zncc_definition": (
            "zero-mean normalised correlation of the 32x32 grayscale thumbnail "
            "produced with the check_duplicates pHash resize"
        ),
        "n_realwaste": len(realwaste_paths),
        "n_validation": len(validation_paths),
        "minimum_phash": int(phash_distance.min()),
        "minimum_dhash": int(dhash_distance.min()),
        "n_candidates": len(candidates),
        "n_unresolved": len(unresolved),
        "n_resolved_hash_collisions": len(resolved),
        "path_overlaps": path_overlap,
        "file_sha256_overlaps": file_overlap,
        "pixel_sha256_overlaps": pixel_overlap,
        "summary": {
            "confirmed": sum(pair["verdict"] == "confirmed" for pair in candidates),
            "review": sum(pair["verdict"] == "review" for pair in candidates),
            "rejected_candidates": len(resolved),
            "same_class_review": sum(
                pair["realwaste_class"] == pair["validation_class"] for pair in unresolved
            ),
            "cross_class_review": sum(
                pair["realwaste_class"] != pair["validation_class"] for pair in unresolved
            ),
            "dhash_at_most_6": sum(pair["dhash_distance"] <= 6 for pair in candidates),
            "max_zncc": max((pair["zncc_32"] for pair in candidates), default=None),
            "confirmation_rule": (
                "min(pHash, dHash) <= 10 and 32x32 ZNCC >= 0.90"
            ),
        },
        "strongest_pairs": ranked[:15],
        "unresolved": unresolved,
        "resolved_hash_collisions": resolved,
        "nearest_pairs": nearest,
        "blocking_for_training": blocking,
        "status": status,
        "contact_sheet": None,
    }
    if write:
        relative = AUDIT_DIR.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        if relative != (
            "results/retraining_2026/audit/EXP-007_realwaste_validation_near_duplicates"
        ):
            raise RuntimeError(f"Refusing to write the near-duplicate audit to {relative}")
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        report["contact_sheet"] = _contact_sheet(ranked[:8])
        destination = AUDIT_DIR / "report.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    return report


REVIEW_DIR = AUDIT_DIR / "review"
DECISIONS_PATH = REVIEW_DIR / "pair_decisions.json"
MEASUREMENTS_PATH = REVIEW_DIR / "measurements.json"
ZNCC_MATCH_TOLERANCE = 1e-5
IDENTITY_BINDING = (
    "A review-band pair is cleared only when its canonical paths match one "
    "saved decision, that decision is REJECTED_DIFFERENT_IMAGE, and the live "
    "identity dHash, pHash, and 32x32 ZNCC match the stored screen measurements. "
    "The original review files do not contain file SHA-256 values. The live "
    "screen computes the current file and decoded-pixel SHA-256 values and "
    "records them. Those current hashes are not treated as hashes that were "
    "stored at review time. A count of 247 is not a clearance."
)


def canonical_image_path(path):
    text = str(path).replace("\\", "/").strip()
    if text.startswith("./"):
        text = text[2:]
    parts = text.split("/")
    if not text or text.startswith("/") or ".." in parts or any(part == "" for part in parts):
        raise ValueError(f"Refusing a non-canonical image path: {path}")
    if "real_test_dataset" in text:
        raise ValueError(f"Refusing a held-out path: {path}")
    return text


def _sha256_bytes(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_review_records(decisions_payload, measurements_payload):
    """Validate the saved review. Any ambiguity fails closed."""
    if not isinstance(decisions_payload, dict) or not isinstance(measurements_payload, dict):
        raise ValueError("Review evidence is not a JSON object")
    summary = decisions_payload.get("summary")
    decisions = decisions_payload.get("decisions")
    measurements = measurements_payload.get("pairs")
    if not isinstance(summary, dict) or not isinstance(decisions, list) or not isinstance(measurements, list):
        raise ValueError("Review evidence is missing decisions or measurements")
    if summary.get("n_pairs") != len(decisions) or measurements_payload.get("n_pairs") != len(measurements):
        raise ValueError("Review summary counts do not match the decision lists")
    if len(decisions) != len(measurements):
        raise ValueError("Decision and measurement lists have different lengths")
    if summary.get("CONFIRMED_DUPLICATE") not in (0, None) and summary.get("CONFIRMED_DUPLICATE") != 0:
        raise ValueError("Review summary reports a confirmed duplicate")
    measurements_by_id = {}
    for measurement in measurements:
        if not isinstance(measurement, dict):
            raise ValueError("A measurement row is not an object")
        pair_id = measurement.get("pair_id")
        if pair_id in measurements_by_id:
            raise ValueError(f"Measurement pair id is repeated: {pair_id}")
        measurements_by_id[pair_id] = measurement
    by_paths = {}
    seen_ids = set()
    for decision in decisions:
        if not isinstance(decision, dict):
            raise ValueError("A decision row is not an object")
        measurement = measurements_by_id.get(decision.get("pair_id"))
        if measurement is None:
            raise ValueError(f"Pair {decision.get('pair_id')} has no measurement")
        pair_id = decision.get("pair_id")
        if pair_id != measurement.get("pair_id") or pair_id in seen_ids:
            raise ValueError(f"Review pair id is missing or repeated: {pair_id}")
        seen_ids.add(pair_id)
        realwaste = canonical_image_path(decision["realwaste"])
        validation = canonical_image_path(decision["validation"])
        if realwaste != canonical_image_path(measurement["realwaste"]) or validation != canonical_image_path(measurement["validation"]):
            raise ValueError(f"Decision and measurement paths differ for pair {pair_id}")
        key = (realwaste, validation)
        if key in by_paths:
            raise ValueError(f"Review contains two decisions for {realwaste} and {validation}")
        label = decision.get("decision")
        if label not in {"REJECTED_DIFFERENT_IMAGE", "CONFIRMED_DUPLICATE", "UNRESOLVED"}:
            raise ValueError(f"Pair {pair_id} has an unknown decision")
        if decision.get("images_removed") is not False:
            raise ValueError(f"Pair {pair_id} does not state that both images were kept")
        by_paths[key] = {
            "pair_id": pair_id,
            "realwaste": realwaste,
            "validation": validation,
            "decision": label,
            "dhash": int(measurement["screen_dhash_distance"]),
            "phash": int(measurement["screen_phash_distance"]),
            "zncc": float(measurement["screen_zncc_32"]),
        }
    if summary.get("n_pairs") != len(by_paths):
        raise ValueError("Review summary does not match the unique path pairs")
    if summary.get("REJECTED_DIFFERENT_IMAGE") != sum(
        row["decision"] == "REJECTED_DIFFERENT_IMAGE" for row in by_paths.values()
    ):
        raise ValueError("Review summary does not match the stored rejection count")
    if summary.get("UNRESOLVED") != sum(row["decision"] == "UNRESOLVED" for row in by_paths.values()):
        raise ValueError("Review summary does not match the stored unresolved count")
    return by_paths


def load_saved_review():
    if not DECISIONS_PATH.is_file() or not MEASUREMENTS_PATH.is_file():
        raise ValueError("Saved RealWaste review evidence is missing")
    decisions_payload = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    measurements_payload = json.loads(MEASUREMENTS_PATH.read_text(encoding="utf-8"))
    return {
        "by_paths": parse_review_records(decisions_payload, measurements_payload),
        "decisions_sha256": _sha256_bytes(DECISIONS_PATH),
        "measurements_sha256": _sha256_bytes(MEASUREMENTS_PATH),
        "decisions_path": DECISIONS_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "measurements_path": MEASUREMENTS_PATH.relative_to(PROJECT_ROOT).as_posix(),
    }


def approved_manifests_match(realwaste_paths, validation_paths):
    """Require the pinned validation manifest and RealWaste path list."""
    from src.exp007.protocol import REALWASTE_PATH_LIST_SHA256, VAL_TXT_SHA256
    from src.retraining.protocol import VAL_MANIFEST

    if not VAL_MANIFEST.is_file():
        return False
    if _sha256_bytes(VAL_MANIFEST) != VAL_TXT_SHA256:
        return False
    manifest_paths = [
        canonical_image_path(line)
        for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    try:
        current_validation = [canonical_image_path(path) for path in validation_paths]
        current_realwaste = [canonical_image_path(path) for path in realwaste_paths]
    except ValueError:
        return False
    if current_validation != manifest_paths:
        return False
    listing = hashlib.sha256(("\n".join(current_realwaste) + "\n").encode("utf-8")).hexdigest()
    return listing == REALWASTE_PATH_LIST_SHA256


def _screen_configuration_ok(report):
    return (
        report.get("transforms") == "identity only"
        and report.get("hash_threshold") == NEAR_DUPLICATE_HASH_T
        and float(report.get("confirm_zncc")) == float(NEAR_DUPLICATE_CONFIRM_ZNCC)
        and float(report.get("review_zncc")) == float(NEAR_DUPLICATE_REVIEW_ZNCC)
        and report.get("held_out_600_used") is False
    )


def adjudicate(report, review, manifest_ok):
    """Apply saved decisions to one live screen. Fail closed."""
    failures = []
    if manifest_ok is not True:
        failures.append("manifests do not match the approved files")
    if not _screen_configuration_ok(report):
        failures.append("live screen configuration does not match the review configuration")
    path_overlaps = list(report.get("path_overlaps") or [])
    file_overlaps = list(report.get("file_sha256_overlaps") or [])
    pixel_overlaps = list(report.get("pixel_sha256_overlaps") or [])
    if path_overlaps:
        failures.append(f"{len(path_overlaps)} path overlaps")
    if file_overlaps:
        failures.append(f"{len(file_overlaps)} file-hash overlaps")
    if pixel_overlaps:
        failures.append(f"{len(pixel_overlaps)} decoded-pixel overlaps")

    by_paths = review["by_paths"] if isinstance(review, dict) and "by_paths" in review else review
    candidates = list(report.get("unresolved") or [])
    confirmed = [pair for pair in candidates if pair.get("verdict") == "confirmed"]
    review_band = [pair for pair in candidates if pair.get("verdict") == "review"]
    other = [pair for pair in candidates if pair.get("verdict") not in {"confirmed", "review"}]
    if confirmed:
        failures.append(f"{len(confirmed)} confirmed duplicates")
    if other:
        failures.append(f"{len(other)} candidates have an unexpected verdict")

    matches = []
    live_keys = []
    for pair in review_band:
        try:
            key = (canonical_image_path(pair["realwaste"]), canonical_image_path(pair["validation"]))
        except (KeyError, ValueError) as exc:
            failures.append(str(exc))
            continue
        live_keys.append(key)
        saved = by_paths.get(key)
        identities = (
            pair.get("realwaste_file_sha256"),
            pair.get("realwaste_pixel_sha256"),
            pair.get("validation_file_sha256"),
            pair.get("validation_pixel_sha256"),
        )
        if any(not isinstance(value, str) or len(value) != 64 for value in identities):
            failures.append(f"missing current file identity for {key[0]} and {key[1]}")
            continue
        if saved is None:
            failures.append(f"missing review decision for {key[0]} and {key[1]}")
            continue
        if saved["decision"] != "REJECTED_DIFFERENT_IMAGE":
            failures.append(
                f"{key[0]} and {key[1]} are stored as {saved['decision']}"
            )
            continue
        if int(pair["dhash_distance"]) != saved["dhash"] or int(pair["phash_distance"]) != saved["phash"]:
            failures.append(f"perceptual distances changed for {key[0]} and {key[1]}")
            continue
        if abs(float(pair["zncc_32"]) - saved["zncc"]) > ZNCC_MATCH_TOLERANCE:
            failures.append(f"correlation changed for {key[0]} and {key[1]}")
            continue
        matches.append({
            "pair_id": saved["pair_id"],
            "realwaste": key[0],
            "validation": key[1],
            "decision": saved["decision"],
            "dhash_distance": saved["dhash"],
            "phash_distance": saved["phash"],
            "zncc_32": saved["zncc"],
            "realwaste_file_sha256": identities[0],
            "realwaste_pixel_sha256": identities[1],
            "validation_file_sha256": identities[2],
            "validation_pixel_sha256": identities[3],
            "identity_source": "live screen of the current files",
        })
    if len(live_keys) != len(set(live_keys)):
        failures.append("the live screen repeated a review-band pair")
    saved_keys = set(by_paths)
    if set(live_keys) != saved_keys:
        failures.append(
            f"live review-band pairs {len(set(live_keys))} do not equal "
            f"saved decisions {len(saved_keys)}"
        )
    blocking = bool(failures or confirmed or path_overlaps or file_overlaps or pixel_overlaps)
    return {
        "status": "FAIL" if blocking else "PASS",
        "blocking_for_training": blocking,
        "failures": failures,
        "n_live_review_band": len(review_band),
        "n_confirmed": len(confirmed),
        "n_cleared": len(matches) if not blocking else 0,
        "n_saved_decisions": len(saved_keys),
        "matches": matches if not blocking else [],
        "identity_binding": IDENTITY_BINDING,
        "review_file_sha256_was_stored": False,
        "raw_screen_status": report.get("status"),
        "raw_unresolved": report.get("n_unresolved"),
    }


def training_guard(realwaste_paths, validation_paths):
    """Run the live screen and apply the saved review. This does not train."""
    report = screen(realwaste_paths, validation_paths, write=False)
    try:
        review = load_saved_review()
        manifest_ok = approved_manifests_match(realwaste_paths, validation_paths)
        decision = adjudicate(report, review, manifest_ok)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        decision = {
            "status": "FAIL",
            "blocking_for_training": True,
            "failures": [f"review evidence is unusable: {exc}"],
            "n_live_review_band": report.get("n_unresolved"),
            "n_confirmed": report.get("summary", {}).get("confirmed"),
            "n_cleared": 0,
            "n_saved_decisions": None,
            "matches": [],
            "identity_binding": IDENTITY_BINDING,
            "review_file_sha256_was_stored": False,
            "raw_screen_status": report.get("status"),
            "raw_unresolved": report.get("n_unresolved"),
        }
        review = None
    decision["screen"] = {
        "n_candidates": report["n_candidates"],
        "n_unresolved": report["n_unresolved"],
        "n_resolved_hash_collisions": report["n_resolved_hash_collisions"],
        "minimum_dhash": report["minimum_dhash"],
        "minimum_phash": report["minimum_phash"],
        "path_overlaps": report["path_overlaps"],
        "file_sha256_overlaps": report["file_sha256_overlaps"],
        "pixel_sha256_overlaps": report["pixel_sha256_overlaps"],
        "summary": report["summary"],
    }
    if review is not None:
        decision["decisions_sha256"] = review["decisions_sha256"]
        decision["measurements_sha256"] = review["measurements_sha256"]
    return decision


def assert_no_blocking_near_duplicates(realwaste_paths, validation_paths):
    decision = training_guard(realwaste_paths, validation_paths)
    if decision["blocking_for_training"] or decision["status"] != "PASS":
        reason = "; ".join(decision["failures"]) or decision["status"]
        raise RuntimeError(f"RealWaste near-duplicate guard is blocking: {reason}")
    return decision
