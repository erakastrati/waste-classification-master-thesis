"""Eight-orientation screen of the corrected 2016 x 501 TrashNet boundary.

Read-only. Does not modify manifests or images and does not open
data/real_test_dataset.
"""

import hashlib
import json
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
from src.exp008.identity import decoded_pixel_sha256, sha256_file
from src.retraining.protocol import PROJECT_ROOT

AUDIT = Path(__file__).resolve().parent
TRAIN = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt"
VAL = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
PRIOR = PROJECT_ROOT / "results/retraining_2026/audit/corrected_split_cross_split_review_2026_11_21/pair_register.json"
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
ORIENTATION_NAMES = ["identity"] + [str(item).split(".")[-1] for item in TRANSFORMS if item is not None]


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(path)


def read_list(path):
    rows = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    for row in rows:
        refuse(row)
    return rows


def popcount(values):
    count = np.zeros(values.shape, dtype=np.uint16)
    working = np.array(values, dtype=np.uint64, copy=True)
    for _ in range(64):
        count += (working & np.uint64(1)).astype(np.uint16)
        working >>= np.uint64(1)
    return count


def eight(path):
    refuse(path)
    with Image.open(PROJECT_ROOT / path) as image:
        image.load()
        gray = image.convert("L")
    phash, dhash, thumb = [], [], []
    current = gray
    ph, dh, th = phash_dhash_thumb(current)
    phash.append(ph)
    dhash.append(dh)
    thumb.append(th)
    for transform in TRANSFORMS:
        if transform is None:
            continue
        ph, dh, th = phash_dhash_thumb(gray.transpose(transform))
        phash.append(ph)
        dhash.append(dh)
        thumb.append(th)
    return np.array(phash, dtype=np.uint64), np.array(dhash, dtype=np.uint64), np.stack(thumb)


def sift_count(val_path, train_path, orientation_index):
    with Image.open(PROJECT_ROOT / val_path) as image:
        image.load()
        validation = image.convert("RGB")
    with Image.open(PROJECT_ROOT / train_path) as image:
        image.load()
        training = image.convert("RGB")
    if orientation_index:
        training = training.transpose(TRANSFORMS[orientation_index])
    left_pts, left_desc = sift_from_gray(gray_for_sift(validation))
    right_pts, right_desc = sift_from_gray(gray_for_sift(training))
    return {
        "keypoints_validation": int(len(left_pts)),
        "keypoints_training": int(len(right_pts)),
        "ransac_inliers": int(inliers(left_pts, left_desc, right_pts, right_desc)),
    }


def main():
    candidates_path = AUDIT / "candidates.json"
    if candidates_path.exists():
        raise SystemExit("refusing to overwrite candidates.json")
    train_sha = sha256_file(TRAIN)
    val_sha = sha256_file(VAL)
    prior_sha = sha256_file(PRIOR)
    if (train_sha, val_sha) != (TRAIN_SHA, VAL_SHA):
        raise SystemExit("manifest hash changed")
    train = read_list(TRAIN)
    validation = read_list(VAL)
    if len(train) != 2016 or len(validation) != 501 or set(train) & set(validation):
        raise SystemExit("split changed")
    print("hashing train", flush=True)
    train_ph, train_dh, train_th = [], [], []
    for index, path in enumerate(train):
        ph, dh, th = eight(path)
        train_ph.append(ph)
        train_dh.append(dh)
        train_th.append(th)
        if index % 400 == 0:
            print(" train", index, flush=True)
    train_ph = np.stack(train_ph)
    train_dh = np.stack(train_dh)
    train_th = znorm(np.stack(train_th).astype(np.float32))
    print("hashing validation", flush=True)
    rows = []
    hash_hits = 0
    review_hits = 0
    for val_index, path in enumerate(validation):
        ph, dh, th = eight(path)
        # Validation stays in its original orientation. All eight dihedral
        # transforms are applied to each training image, which covers every
        # relative orientation in the dihedral group.
        val_ph = np.uint64(ph[0])
        val_dh = np.uint64(dh[0])
        val_th = znorm(th[0].astype(np.float32).reshape(1, -1))[0]
        ph_dist = popcount(train_ph ^ val_ph)
        dh_dist = popcount(train_dh ^ val_dh)
        mask = (ph_dist <= HASH_T) | (dh_dist <= HASH_T)
        hit_rows = np.nonzero(mask.any(1))[0]
        hash_hits += int(len(hit_rows))
        for train_index in hit_rows:
            orientations = np.nonzero(mask[train_index])[0]
            scores = train_th[train_index, orientations] @ val_th
            best_local = int(np.argmax(scores))
            orientation = int(orientations[best_local])
            zncc = float(scores[best_local])
            record = {
                "training_image": train[train_index],
                "validation_image": path,
                "training_class": train[train_index].split("/")[2],
                "validation_class": path.split("/")[2],
                "best_orientation": ORIENTATION_NAMES[orientation],
                "best_orientation_index": orientation,
                "phash_distance": int(ph_dist[train_index, orientation]),
                "dhash_distance": int(dh_dist[train_index, orientation]),
                "zncc_32": zncc,
                "orientations_within_hash_12": int(mask[train_index].sum()),
            }
            if zncc >= REVIEW_ZNCC:
                review_hits += 1
                rows.append(record)
        if val_index % 100 == 0:
            print(" val", val_index, "review", review_hits, "hash", hash_hits, flush=True)
    print("SIFT", len(rows), flush=True)
    for index, row in enumerate(rows):
        row["sift"] = sift_count(row["validation_image"], row["training_image"], row["best_orientation_index"])
        file_train = sha256_file(PROJECT_ROOT / row["training_image"])
        file_val = sha256_file(PROJECT_ROOT / row["validation_image"])
        pixel_train, shape_train = decoded_pixel_sha256(PROJECT_ROOT / row["training_image"])
        pixel_val, shape_val = decoded_pixel_sha256(PROJECT_ROOT / row["validation_image"])
        row["training_sha256"] = file_train
        row["validation_sha256"] = file_val
        row["training_pixel_sha256"] = pixel_train
        row["validation_pixel_sha256"] = pixel_val
        row["same_file_sha256"] = file_train == file_val
        row["same_pixel_sha256"] = pixel_train == pixel_val
        row["training_shape"] = list(shape_train)
        row["validation_shape"] = list(shape_val)
        if index % 25 == 0:
            print(" sift", index, Path(row["training_image"]).name, Path(row["validation_image"]).name, f"{row['zncc_32']:.3f}", row["sift"]["ransac_inliers"], flush=True)
    payload = {
        "inputs": {
            "train_manifest_sha256": train_sha,
            "validation_manifest_sha256": val_sha,
            "prior_pair_register_sha256": prior_sha,
            "train_files": 2016,
            "validation_files": 501,
        },
        "method": {
            "orientations": ORIENTATION_NAMES,
            "orientation_coverage": "All eight dihedral transforms of each training image against the original validation orientation",
            "candidate_rule": "Any orientation with pHash <= 12 or dHash <= 12",
            "retained_for_measurement": "Candidate pairs with best passing-orientation 32x32 ZNCC >= 0.75",
            "hash_only_pairs_not_given_sift": "Candidates whose best ZNCC is below 0.75",
            "nearest_neighbor_cutoff": False,
            "HASH_T": HASH_T,
            "CONFIRM_HASH_T": CONFIRM_HASH_T,
            "CONFIRM_ZNCC": CONFIRM_ZNCC,
            "REVIEW_ZNCC": REVIEW_ZNCC,
            "SIFT_STRONG": SIFT_STRONG,
            "SIFT_WEAK": SIFT_WEAK,
        },
        "coverage": {
            "hash_candidate_pairs": hash_hits,
            "zncc_review_pairs": review_hits,
            "hash_only_below_review_zncc": hash_hits - review_hits,
        },
        "pairs": rows,
    }
    candidates_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", hash_hits, review_hits)


if __name__ == "__main__":
    main()
