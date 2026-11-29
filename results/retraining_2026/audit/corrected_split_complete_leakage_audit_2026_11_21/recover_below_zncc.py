"""Recover close-hash and crop candidates dropped by the 0.75 ZNCC gate.

Read-only. Does not open data/real_test_dataset and does not modify
manifests, images, checkpoints, or the stored eight-orientation file.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data_audit.check_duplicates import (
    TRANSFORMS,
    gray_for_sift,
    inliers,
    phash_dhash_thumb,
    sift_from_gray,
    znorm,
)
from src.exp008.identity import sha256_file
from src.retraining.protocol import PROJECT_ROOT

AUDIT = Path(__file__).resolve().parent
TRAIN = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt"
VAL = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(path)


def popcount(values):
    count = np.zeros(values.shape, dtype=np.uint16)
    working = np.array(values, dtype=np.uint64, copy=True)
    for _ in range(64):
        count += (working & np.uint64(1)).astype(np.uint16)
        working >>= np.uint64(1)
    return count


def open_gray(path):
    refuse(path)
    with Image.open(PROJECT_ROOT / path) as image:
        image.load()
        return image.convert("L")


def eight(gray):
    phash, dhash, thumb = [], [], []
    for transform in TRANSFORMS:
        current = gray if transform is None else gray.transpose(transform)
        ph, dh, th = phash_dhash_thumb(current)
        phash.append(ph)
        dhash.append(dh)
        thumb.append(th)
    return np.array(phash, dtype=np.uint64), np.array(dhash, dtype=np.uint64), np.stack(thumb)


def crops(gray):
    width, height = gray.size
    boxes = {
        "center80": (int(width * 0.10), int(height * 0.10), int(width * 0.90), int(height * 0.90)),
        "center60": (int(width * 0.20), int(height * 0.20), int(width * 0.80), int(height * 0.80)),
        "left": (0, 0, width // 2, height),
        "right": (width // 2, 0, width, height),
        "top": (0, 0, width, height // 2),
        "bottom": (0, height // 2, width, height),
    }
    named = {}
    for name, box in boxes.items():
        ph, dh, th = phash_dhash_thumb(gray.crop(box))
        named[name] = (np.uint64(ph), np.uint64(dh), th)
    return named


def sift_pair(val_path, train_path, orientation_index):
    validation = open_gray(val_path)
    training = open_gray(train_path)
    transform = TRANSFORMS[orientation_index]
    candidate = training if transform is None else training.transpose(transform)
    left_pts, left_desc = sift_from_gray(np.asarray(validation))
    right_pts, right_desc = sift_from_gray(np.asarray(candidate))
    return {
        "orientation_index": int(orientation_index),
        "sift_inliers": int(inliers(left_pts, left_desc, right_pts, right_desc)),
        "keypoints_validation": int(len(left_pts)),
        "keypoints_training": int(len(right_pts)),
    }


def main():
    train = [line.strip() for line in TRAIN.read_text().splitlines() if line.strip()]
    validation = [line.strip() for line in VAL.read_text().splitlines() if line.strip()]
    for path in train + validation:
        refuse(path)
    print("hash train", flush=True)
    train_ph, train_dh, train_th = [], [], []
    train_gray = []
    for index, path in enumerate(train):
        gray = open_gray(path)
        train_gray.append(gray)
        ph, dh, th = eight(gray)
        train_ph.append(ph)
        train_dh.append(dh)
        train_th.append(th)
        if index % 400 == 0:
            print(" train", index, flush=True)
    train_ph = np.stack(train_ph)
    train_dh = np.stack(train_dh)
    train_th = znorm(np.stack(train_th).astype(np.float32))
    recovered = []
    crop_hits = []
    print("scan validation", flush=True)
    for val_index, path in enumerate(validation):
        gray = open_gray(path)
        ph, dh, th = eight(gray)
        val_ph = np.uint64(ph[0])
        val_dh = np.uint64(dh[0])
        val_th = znorm(th[0].astype(np.float32).reshape(1, -1))[0]
        ph_dist = popcount(train_ph ^ val_ph)
        dh_dist = popcount(train_dh ^ val_dh)
        min_hash = np.minimum(ph_dist, dh_dist)
        hash_mask = (ph_dist <= 12) | (dh_dist <= 12)
        close = np.nonzero((min_hash <= 8).any(1))[0]
        for train_index in close:
            orientations = np.nonzero(hash_mask[train_index])[0]
            if len(orientations) == 0:
                orientations = np.array([int(np.argmin(min_hash[train_index]))])
            scores = train_th[train_index, orientations] @ val_th
            best_local = int(np.argmax(scores))
            orientation = int(orientations[best_local])
            zncc = float(scores[best_local])
            nearest = int(min_hash[train_index].min())
            if zncc < 0.75 and nearest <= 8:
                recovered.append({
                    "training_image": train[train_index],
                    "validation_image": path,
                    "best_orientation_index": orientation,
                    "phash_distance": int(ph_dist[train_index, orientation]),
                    "dhash_distance": int(dh_dist[train_index, orientation]),
                    "min_hash_any_orientation": nearest,
                    "zncc_32": zncc,
                })
        for crop_name, (cph, cdh, cth) in crops(gray).items():
            cth_n = znorm(cth.astype(np.float32).reshape(1, -1))[0]
            cph_dist = popcount(train_ph ^ np.uint64(cph))
            cdh_dist = popcount(train_dh ^ np.uint64(cdh))
            cmin = np.minimum(cph_dist, cdh_dist)
            hits = np.nonzero((cmin <= 6).any(1))[0]
            for train_index in hits:
                orientation = int(np.argmin(cmin[train_index]))
                zncc = float(train_th[train_index, orientation] @ cth_n)
                if zncc < 0.90:
                    continue
                crop_hits.append({
                    "training_image": train[train_index],
                    "validation_image": path,
                    "crop": crop_name,
                    "orientation_index": orientation,
                    "min_hash": int(cmin[train_index, orientation]),
                    "crop_zncc": zncc,
                })
        if val_index % 100 == 0:
            print(" val", val_index, "recovered", len(recovered), "crops", len(crop_hits), flush=True)
    print("SIFT recovered", len(recovered), flush=True)
    recovered.sort(key=lambda row: (row["min_hash_any_orientation"], -row["zncc_32"]))
    # Full-image SIFT is the decision evidence. Limit the expensive pass to the
    # closest dropped pairs: minimum hash <= 6, or hash <= 8 with ZNCC >= 0.60.
    selected = [
        row for row in recovered
        if row["min_hash_any_orientation"] <= 6 or row["zncc_32"] >= 0.60
    ]
    print("selected", len(selected), "of", len(recovered), flush=True)
    for index, row in enumerate(selected):
        row["sift"] = sift_pair(row["validation_image"], row["training_image"], row["best_orientation_index"])
        if index % 25 == 0:
            print(" sift", index, Path(row["training_image"]).name, Path(row["validation_image"]).name,
                  row["sift"]["sift_inliers"], f"{row['zncc_32']:.3f}", flush=True)
    # SIFT crop hits only when the full-image pair was not already selected.
    selected_keys = {(row["training_image"], row["validation_image"]) for row in selected}
    crop_unique = []
    seen = set()
    for row in sorted(crop_hits, key=lambda item: -item["crop_zncc"]):
        key = (row["training_image"], row["validation_image"], row["crop"])
        pair_key = (row["training_image"], row["validation_image"])
        if key in seen or pair_key in selected_keys:
            continue
        seen.add(key)
        crop_unique.append(row)
    print("crop unique", len(crop_unique), flush=True)
    crop_selected = [row for row in crop_unique if row["min_hash"] <= 4 or row["crop_zncc"] >= 0.95]
    print("crop selected", len(crop_selected), flush=True)
    for index, row in enumerate(crop_selected):
        row["sift"] = sift_pair(row["validation_image"], row["training_image"], row["orientation_index"])
        if index % 25 == 0:
            print(" crop-sift", index, row["crop"], Path(row["training_image"]).name,
                  Path(row["validation_image"]).name, row["sift"]["sift_inliers"], flush=True)
    payload = {
        "inputs": {
            "train_manifest_sha256": sha256_file(TRAIN),
            "validation_manifest_sha256": sha256_file(VAL),
            "train_files": len(train),
            "validation_files": len(validation),
        },
        "recovered_below_0.75_minhash_le_8": len(recovered),
        "sifted_recovered": len(selected),
        "sift_ge_8": [
            row for row in selected if row["sift"]["sift_inliers"] >= 8
        ],
        "crop_hash_hits": len(crop_hits),
        "crop_unique_candidates": len(crop_unique),
        "crop_unique_sifted": len(crop_selected),
        "crop_sift_ge_8": [
            row for row in crop_selected if row.get("sift", {}).get("sift_inliers", 0) >= 8
        ],
        "closest_recovered_preview": selected[:40],
    }
    (AUDIT / "below_zncc_recovery.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", payload["recovered_below_0.75_minhash_le_8"], "ge8", len(payload["sift_ge_8"]),
          "crop_ge8", len(payload["crop_sift_ge_8"]))


if __name__ == "__main__":
    main()
