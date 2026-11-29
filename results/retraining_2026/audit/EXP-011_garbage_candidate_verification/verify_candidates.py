"""Verify the 40 unresolved Garbage v2 nearest-neighbor candidates.

The numeric rules are the published constants in src/data_audit/check_duplicates.py.
They are applied after measurement and are not revised from the results.
This script does not change images, manifests, or the 5,238-file folder,
and it does not open data/real_test_dataset.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.data_audit.check_duplicates import (
    CONFIRM_HASH_T,
    CONFIRM_ZNCC,
    HASH_T,
    REVIEW_ZNCC,
    SIFT_STRONG,
    SIFT_WEAK,
    TRANSFORMS,
    gray_for_sift,
    inliers,
    phash_dhash_thumb,
    sift_from_gray,
    znorm,
)
from src.retraining.protocol import PROJECT_ROOT, TRAIN_MANIFEST, VAL_MANIFEST

AUDIT = Path(__file__).resolve().parent
PAIRS_JSON = AUDIT / "pair_measurements.json"
REPORT_MD = AUDIT / "verification_report.md"
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
KNOWN_SAME_SOURCE = {
    "data/garbage-v2/original/glass/glass_1516.jpg": "data/trashNet-dataset/glass/glass130.jpg",
    "data/garbage-v2/original/glass/glass_1658.jpg": "data/trashNet-dataset/glass/glass146.jpg",
    "data/garbage-v2/original/glass/glass_456.jpg": "data/trashNet-dataset/glass/glass172.jpg",
    "data/garbage-v2/original/glass/glass_203.jpg": "data/trashNet-dataset/glass/glass359.jpg",
    "data/garbage-v2/original/glass/glass_1657.jpg": "data/trashNet-dataset/glass/glass490.jpg",
    "data/garbage-v2/original/glass/glass_1334.jpg": "data/trashNet-dataset/glass/glass50.jpg",
    "data/garbage-v2/original/glass/glass_1180.jpg": "data/trashNet-dataset/glass/glass500.jpg",
    "data/garbage-v2/original/glass/glass_1372.jpg": "data/trashNet-dataset/glass/glass87.jpg",
    "data/garbage-v2/original/paper/paper_518.jpg": "data/trashNet-dataset/paper/paper180.jpg",
    "data/garbage-v2/original/paper/paper_706.jpg": "data/trashNet-dataset/paper/paper185.jpg",
    "data/garbage-v2/original/paper/paper_583.jpg": "data/trashNet-dataset/paper/paper214.jpg",
}
CLASS_CONFLICT = (
    "data/trashNet-dataset/glass/glass389.jpg",
    "data/garbage-v2/original/plastic/plastic_155.jpg",
)
EXPECTED_CORRECTED = {
    "cardboard": 1024,
    "glass": 1367,
    "metal": 532,
    "paper": 767,
    "plastic": 1146,
    "trash": 402,
}
# Published near-identical tier: min(pHash, dHash) <= 4 and ZNCC >= 0.98.
# Confirmation also requires the published strong SIFT count, because a
# SIFT-only match was not accepted as a duplicate without further review.
NEAR_IDENTICAL_HASH = 4
NEAR_IDENTICAL_ZNCC = 0.98


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(relative):
    if "real_test_dataset" in str(relative):
        raise RuntimeError(f"Refusing a held-out path: {relative}")


def inventory(folder):
    paths = []
    for path in Path(folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            refuse(relative)
            paths.append(relative)
    return sorted(paths)


def inventory_sha(paths):
    return hashlib.sha256(("\n".join(paths) + "\n").encode("utf-8")).hexdigest()


def bilinear_dhash(image):
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def popcount(values):
    count = np.zeros(values.shape, dtype=np.uint8)
    working = np.array(values, dtype=np.uint64, copy=True)
    for _ in range(64):
        count += (working & np.uint64(1)).astype(np.uint8)
        working >>= np.uint64(1)
    return count


def orientations(image):
    gray = image.convert("L")
    named = [("identity", gray)]
    for transform in TRANSFORMS:
        if transform is None:
            continue
        named.append((str(transform).split(".")[-1], gray.transpose(transform)))
    return named


def zncc_from_thumbs(left, right):
    return float(znorm(left.reshape(1, -1))[0] @ znorm(right.reshape(1, -1))[0])


def alignment_details(left_image, right_image):
    """Lanczos resize used by the 11-pair record. It is a measurement, not a new rule."""
    resized = right_image.convert("RGB").resize(left_image.size, Image.Resampling.LANCZOS)
    left = np.asarray(left_image.convert("L"), dtype=np.float64)
    right = np.asarray(resized.convert("L"), dtype=np.float64)
    left_z = left - left.mean()
    right_z = right - right.mean()
    denom = float(np.linalg.norm(left_z) * np.linalg.norm(right_z))
    zncc = float((left_z * right_z).sum() / denom) if denom else 0.0
    return {
        "method": "lanczos_resize_garbage_to_validation",
        "mean_abs": float(np.mean(np.abs(left - right))),
        "zncc_gray": zncc,
    }


def sift_details(left_gray, right_gray):
    points_left, desc_left = sift_from_gray(left_gray)
    points_right, desc_right = sift_from_gray(right_gray)
    count = int(inliers(points_left, desc_left, points_right, desc_right))
    return {
        "keypoints_validation": int(len(points_left)),
        "keypoints_garbage": int(len(points_right)),
        "ransac_inliers": count,
        "strong_threshold": SIFT_STRONG,
        "weak_threshold": SIFT_WEAK,
    }


def decision(byte_identical, phash, dhash, zncc, sift, measured):
    if not measured:
        return "UNRESOLVED_REQUIRES_MANUAL_REVIEW"
    if byte_identical or (
        min(phash, dhash) <= NEAR_IDENTICAL_HASH
        and zncc >= NEAR_IDENTICAL_ZNCC
        and sift >= SIFT_STRONG
    ):
        return "CONFIRMED_SAME_SOURCE"
    if zncc < REVIEW_ZNCC and sift < SIFT_WEAK:
        return "REJECTED_DIFFERENT_IMAGE"
    return "UNRESOLVED_REQUIRES_MANUAL_REVIEW"


def measure_pair(validation_path, garbage_path, selection_dhash):
    refuse(validation_path)
    refuse(garbage_path)
    with Image.open(PROJECT_ROOT / validation_path) as image:
        image.load()
        validation = image.convert("RGB")
    with Image.open(PROJECT_ROOT / garbage_path) as image:
        image.load()
        garbage = image.convert("RGB")
    validation_hash = phash_dhash_thumb(validation.convert("L"))
    best = None
    for name, oriented in orientations(garbage):
        phash, dhash, thumb = phash_dhash_thumb(oriented)
        score = zncc_from_thumbs(validation_hash[2], thumb)
        if best is None or score > best["zncc_32"]:
            best = {
                "orientation": name,
                "phash_distance": int(bin(int(np.uint64(validation_hash[0]) ^ np.uint64(phash))).count("1")),
                "dhash_distance": int(bin(int(np.uint64(validation_hash[1]) ^ np.uint64(dhash))).count("1")),
                "zncc_32": float(score),
                "oriented": oriented,
            }
    aligned = alignment_details(validation, best["oriented"].convert("RGB"))
    sift = sift_details(gray_for_sift(validation), gray_for_sift(best["oriented"]))
    status = decision(
        False,
        best["phash_distance"],
        best["dhash_distance"],
        best["zncc_32"],
        sift["ransac_inliers"],
        True,
    )
    return {
        "validation_image": validation_path,
        "validation_class": validation_path.split("/")[2],
        "garbage_image": garbage_path,
        "garbage_class": garbage_path.split("/")[3],
        "validation_sha256": sha256_file(PROJECT_ROOT / validation_path),
        "garbage_sha256": sha256_file(PROJECT_ROOT / garbage_path),
        "same_sha256": False,
        "selection_bilinear_dhash": int(selection_dhash),
        "best_orientation": best["orientation"],
        "phash_distance": best["phash_distance"],
        "dhash_distance": best["dhash_distance"],
        "zncc_32": best["zncc_32"],
        "aligned_resize": aligned,
        "sift": sift,
        "validation_size": list(validation.size),
        "garbage_size": list(garbage.size),
        "decision": status,
        "published_screen_verdict": (
            "confirmed"
            if min(best["phash_distance"], best["dhash_distance"]) <= CONFIRM_HASH_T
            and best["zncc_32"] >= CONFIRM_ZNCC
            else "review"
            if best["zncc_32"] >= REVIEW_ZNCC
            else "rejected"
        ),
    }


def main():
    if PAIRS_JSON.exists() or REPORT_MD.exists():
        raise SystemExit("Refusing to overwrite an existing EXP-011 candidate verification")
    train_sha = sha256_file(TRAIN_MANIFEST)
    val_sha = sha256_file(VAL_MANIFEST)
    if train_sha != TRAIN_SHA or val_sha != VAL_SHA:
        raise SystemExit("TrashNet manifest SHA-256 changed")
    validation_paths = [line.strip() for line in VAL_MANIFEST.read_text().splitlines() if line.strip()]
    training_paths = [line.strip() for line in TRAIN_MANIFEST.read_text().splitlines() if line.strip()]
    if len(validation_paths) != 501 or len(training_paths) != 2016 or set(validation_paths) & set(training_paths):
        raise SystemExit("Corrected TrashNet split is no longer 2016/501 with overlap 0")
    garbage_paths = inventory(PROJECT_ROOT / "data/garbage-v2/original")
    if len(garbage_paths) != 12259:
        raise SystemExit(f"Garbage original inventory is {len(garbage_paths)}")
    corrected_paths = inventory(PROJECT_ROOT / "data/comment10_corrected/garbage_v2")
    corrected_counts = Counter(path.split("/")[-2] for path in corrected_paths)
    if dict(corrected_counts) != EXPECTED_CORRECTED or len(corrected_paths) != 5238:
        raise SystemExit(f"Provisional Garbage folder is {dict(corrected_counts)}")
    historical = sha256_file(
        PROJECT_ROOT / "results/retraining_2026/audit/comment10_implementation/validation_near_copies/pair_metrics.json"
    )
    historical_report = sha256_file(
        PROJECT_ROOT / "results/retraining_2026/audit/comment10_implementation/validation_near_copies/verification_report.md"
    )

    file_index = defaultdict(list)
    garbage_dhash = np.empty(len(garbage_paths), dtype=np.uint64)
    for index, relative in enumerate(garbage_paths):
        file_index[sha256_file(PROJECT_ROOT / relative)].append(relative)
        with Image.open(PROJECT_ROOT / relative) as image:
            garbage_dhash[index] = bilinear_dhash(image.convert("RGB"))
    exact_validation = set()
    exact_training = Counter()
    conflict = []
    for relative in validation_paths + training_paths:
        matches = file_index.get(sha256_file(PROJECT_ROOT / relative), [])
        if relative in validation_paths and matches:
            exact_validation.add(relative)
        if relative in training_paths:
            exact_training[relative] += len(matches)
            for match in matches:
                if match.split("/")[3] != relative.split("/")[2]:
                    conflict.append((relative, match))
    if len(exact_validation) != 438 or sum(exact_training.values()) != 1776 or conflict != [CLASS_CONFLICT]:
        raise SystemExit(
            f"Exclusion records changed: val {len(exact_validation)}, "
            f"train {sum(exact_training.values())}, conflicts {conflict}"
        )
    corrected_hashes = {sha256_file(PROJECT_ROOT / relative) for relative in corrected_paths}
    if any(sha256_file(PROJECT_ROOT / relative) in corrected_hashes for relative in validation_paths + training_paths):
        raise SystemExit("The 5,238-file folder contains an exact manifest copy")
    for garbage_path in KNOWN_SAME_SOURCE:
        if any(path.endswith(Path(garbage_path).name) and path.split("/")[-2] == garbage_path.split("/")[3] for path in corrected_paths):
            raise SystemExit(f"A confirmed same-source file is in the provisional folder: {garbage_path}")

    selected = []
    extra_counts = []
    for relative in validation_paths:
        if relative in exact_validation:
            continue
        with Image.open(PROJECT_ROOT / relative) as image:
            image.load()
            views = [bilinear_dhash(oriented.convert("RGB")) for _, oriented in orientations(image)]
        distances = np.minimum.reduce([popcount(garbage_dhash ^ np.uint64(view)) for view in views])
        order = np.argsort(distances, kind="stable")
        best = int(distances[order[0]])
        if not 3 <= best <= 8:
            continue
        within_candidate = int(np.sum(distances <= HASH_T))
        top = []
        for position in order[:5]:
            distance = int(distances[position])
            if distance <= HASH_T:
                top.append((distance, garbage_paths[int(position)]))
        selected.append({
            "validation_image": relative,
            "nearest_distance": best,
            "nearest_garbage": garbage_paths[int(order[0])],
            "candidates_at_or_below_12": within_candidate,
            "top": top,
        })
        extra_counts.append(within_candidate)
    if len(selected) != 40:
        raise SystemExit(f"The unresolved nearest-neighbor set has {len(selected)} images, not 40")

    rows = []
    for item in selected:
        for distance, garbage_path in item["top"]:
            measured = measure_pair(item["validation_image"], garbage_path, distance)
            measured["role"] = "nearest" if garbage_path == item["nearest_garbage"] else "additional_within_hash_threshold"
            measured["candidates_at_or_below_12"] = item["candidates_at_or_below_12"]
            rows.append(measured)
            print(measured["decision"], measured["validation_class"], distance, measured["zncc_32"], measured["sift"]["ransac_inliers"], flush=True)

    nearest_rows = [row for row in rows if row["role"] == "nearest"]
    counts = Counter(row["decision"] for row in nearest_rows)
    additional_confirmed = [
        row for row in rows
        if row["role"] != "nearest" and row["decision"] == "CONFIRMED_SAME_SOURCE"
    ]
    payload = {
        "method": {
            "selection": "Eight validation orientations, bilinear 9x8 dHash, nearest untransformed Garbage file, distance 3 through 8, excluding 438 exact SHA-256 copies",
            "zncc": "32x32 Lanczos thumbnail, best of eight Garbage orientations, zero-mean normalized correlation",
            "sift": "Published SIFT_create 400 features, Lowe ratio 0.75, one match per target keypoint, RANSAC similarity, 3 px, scale 0.15 to 6",
            "confirm_rule": "byte-identical, or min(pHash, dHash) <= 4 and 32x32 ZNCC >= 0.98 and SIFT inliers >= 15",
            "reject_rule": "32x32 ZNCC < 0.75 and SIFT inliers < 8",
            "otherwise": "UNRESOLVED_REQUIRES_MANUAL_REVIEW",
            "thresholds_are_pre_published": True,
            "thresholds_revised_after_results": False,
        },
        "inputs": {
            "train_manifest_sha256": train_sha,
            "validation_manifest_sha256": val_sha,
            "garbage_original_inventory_sha256": inventory_sha(garbage_paths),
            "garbage_original_files": len(garbage_paths),
            "provisional_garbage_inventory_sha256": inventory_sha(corrected_paths),
            "provisional_garbage_files": len(corrected_paths),
            "historical_pair_metrics_sha256": historical,
            "historical_verification_report_sha256": historical_report,
            "exact_validation_copies": 438,
            "exact_training_copies": 1776,
            "confirmed_same_source_pairs": 11,
            "class_conflict": {"training": CLASS_CONFLICT[0], "garbage": CLASS_CONFLICT[1]},
            "exclusion_sets_overlap": False,
        },
        "nearest_decision_counts": dict(counts),
        "newly_confirmed_nearest": counts["CONFIRMED_SAME_SOURCE"],
        "additional_confirmed_matches": len(additional_confirmed),
        "candidate_generation": {
            "nearest_only_is_sufficient": all(item["candidates_at_or_below_12"] == 1 for item in selected),
            "validation_images_with_another_file_at_dhash_12_or_below": sum(1 for item in selected if item["candidates_at_or_below_12"] > 1),
            "max_files_at_dhash_12_or_below": max(extra_counts),
            "additional_pairs_measured": sum(1 for row in rows if row["role"] != "nearest"),
            "full_embedding_or_exhaustive_sift_completed": False,
        },
        "pairs": rows,
    }
    PAIRS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# EXP-011 verification of 40 Garbage v2 candidates",
        "",
        "No source image, manifest, or provisional file was modified. The 600-image set was not opened.",
        "",
        f"Nearest decisions: {dict(counts)}.",
        f"Newly confirmed nearest duplicates: {counts['CONFIRMED_SAME_SOURCE']}.",
        f"Additional confirmed matches beyond the nearest file: {len(additional_confirmed)}.",
        "",
        "A nearest-file review does not finish the leakage audit. "
        f"{payload['candidate_generation']['validation_images_with_another_file_at_dhash_12_or_below']} "
        "of these validation images have at least one other Garbage file at bilinear dHash 12 or below. "
        "Embedding search and exhaustive SIFT were not run.",
        "",
        "| Validation | Class | Garbage | Class | dHash | ZNCC 32 | SIFT inliers | Decision |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in nearest_rows:
        lines.append(
            f"| `{Path(row['validation_image']).name}` | {row['validation_class']} | "
            f"`{Path(row['garbage_image']).name}` | {row['garbage_class']} | "
            f"{row['selection_bilinear_dhash']} | {row['zncc_32']:.4f} | "
            f"{row['sift']['ransac_inliers']} | {row['decision']} |"
        )
    lines.extend([
        "",
        "The provisional folder remains 5,238 files and still contains no exact copy of either corrected manifest.",
        "The 449 confirmed validation exclusions and 1,776 training duplicates do not overlap.",
        "No new exclusion is added by this review.",
        "",
    ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", counts)


if __name__ == "__main__":
    main()
