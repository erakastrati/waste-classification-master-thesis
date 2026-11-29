"""Read-only measurement of the 45 corrected-split crossings.

The numeric rule is the published rule in src/data_audit/check_duplicates.py.
It is not revised after the measurements. This script does not modify
manifests, images, checkpoints, or prediction files, and it does not open
data/real_test_dataset.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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
from src.retraining.protocol import PROJECT_ROOT

AUDIT = Path(__file__).resolve().parent
CANDIDATES = PROJECT_ROOT / "results/duplicate_check/supplementary_trashnet_candidates.csv"
TRAIN = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt"
VAL = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
KNOWN = {
    ("data/trashNet-dataset/paper/paper68.jpg", "data/trashNet-dataset/paper/paper74.jpg"),
    ("data/trashNet-dataset/paper/paper474.jpg", "data/trashNet-dataset/paper/paper89.jpg"),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(f"refusing held-out path {path}")


def read_list(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def same_historical_side(left, right):
    return left.split("+")[0] == right.split("+")[0] and left.split("+")[0] in {"train", "val"}


def zncc_thumbs(left, right):
    return float(znorm(left.reshape(1, -1))[0] @ znorm(right.reshape(1, -1))[0])


def popcount(value):
    return int(bin(int(np.uint64(value))).count("1"))


def orientations(image):
    gray = image.convert("L")
    named = [("identity", gray)]
    for transform in TRANSFORMS:
        if transform is None:
            continue
        named.append((str(transform).split(".")[-1], gray.transpose(transform)))
    return named


def measure(train_path, val_path):
    refuse(train_path)
    refuse(val_path)
    with Image.open(PROJECT_ROOT / train_path) as image:
        image.load()
        train = image.convert("RGB")
    with Image.open(PROJECT_ROOT / val_path) as image:
        image.load()
        validation = image.convert("RGB")
    train_hash = phash_dhash_thumb(train.convert("L"))
    val_hash = phash_dhash_thumb(validation.convert("L"))
    identity_phash = popcount(np.uint64(train_hash[0]) ^ np.uint64(val_hash[0]))
    identity_dhash = popcount(np.uint64(train_hash[1]) ^ np.uint64(val_hash[1]))
    identity_zncc = zncc_thumbs(train_hash[2], val_hash[2])
    best = None
    for name, oriented in orientations(train):
        phash, dhash, thumb = phash_dhash_thumb(oriented)
        score = zncc_thumbs(val_hash[2], thumb)
        if best is None or score > best["zncc_32"]:
            best = {
                "orientation": name,
                "phash_distance": popcount(np.uint64(val_hash[0]) ^ np.uint64(phash)),
                "dhash_distance": popcount(np.uint64(val_hash[1]) ^ np.uint64(dhash)),
                "zncc_32": float(score),
                "image": oriented,
            }
    sift_identity = sift_pair(validation, train)
    sift_best = sift_pair(validation, best["image"])
    return {
        "identity_phash_distance": identity_phash,
        "identity_dhash_distance": identity_dhash,
        "identity_zncc_32": identity_zncc,
        "best_orientation": best["orientation"],
        "best_phash_distance": best["phash_distance"],
        "best_dhash_distance": best["dhash_distance"],
        "best_zncc_32": best["zncc_32"],
        "sift_identity": sift_identity,
        "sift_best_orientation": sift_best,
        "train_size": list(train.size),
        "validation_size": list(validation.size),
    }


def sift_pair(validation, train_view):
    points_val, desc_val = sift_from_gray(gray_for_sift(validation))
    points_train, desc_train = sift_from_gray(gray_for_sift(train_view.convert("RGB") if hasattr(train_view, "convert") else train_view))
    return {
        "keypoints_validation": int(len(points_val)),
        "keypoints_training": int(len(points_train)),
        "ransac_inliers": int(inliers(points_val, desc_val, points_train, desc_train)),
        "strong_threshold": SIFT_STRONG,
        "weak_threshold": SIFT_WEAK,
    }


def automatic_decision(measurement):
    phash = min(measurement["identity_phash_distance"], measurement["best_phash_distance"])
    dhash = min(measurement["identity_dhash_distance"], measurement["best_dhash_distance"])
    zncc = max(measurement["identity_zncc_32"], measurement["best_zncc_32"])
    sift = max(measurement["sift_identity"]["ransac_inliers"], measurement["sift_best_orientation"]["ransac_inliers"])
    if min(phash, dhash) <= 4 and zncc >= 0.98 and sift >= SIFT_STRONG:
        return "NUMERIC_NEAR_IDENTICAL"
    if zncc < REVIEW_ZNCC and sift < SIFT_WEAK:
        return "NUMERIC_REJECTED"
    return "NUMERIC_UNRESOLVED"


def features(path):
    refuse(path)
    with Image.open(PROJECT_ROOT / path) as image:
        image.load()
        gray = image.convert("L")
    views = []
    for name, oriented in orientations(gray):
        phash, dhash, thumb = phash_dhash_thumb(oriented)
        views.append((name, phash, dhash, thumb))
    return views


def main():
    out = AUDIT / "pair_register.json"
    if out.exists():
        raise SystemExit("refusing to overwrite the pair register")
    train_sha = sha256_file(TRAIN)
    val_sha = sha256_file(VAL)
    candidate_sha = sha256_file(CANDIDATES)
    if train_sha != TRAIN_SHA or val_sha != VAL_SHA:
        raise SystemExit("corrected manifest hash changed")
    train = read_list(TRAIN)
    validation = read_list(VAL)
    if len(train) != 2016 or len(validation) != 501 or set(train) & set(validation):
        raise SystemExit("corrected split is no longer 2016/501 with overlap 0")
    train_set, val_set = set(train), set(validation)

    selected = []
    with CANDIDATES.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["compared_with"] != "trashnet" or row["verdict"] != "confirmed":
                continue
            if not same_historical_side(row["trashnet_split"], row["matched_split"]):
                continue
            sides = []
            for path in (row["trashnet_image"], row["matched_image"]):
                refuse(path)
                if path in train_set:
                    sides.append("train")
                elif path in val_set:
                    sides.append("val")
                else:
                    sides.append("omitted")
            if set(sides) != {"train", "val"}:
                continue
            if sides[0] == "train":
                train_path, val_path = row["trashnet_image"], row["matched_image"]
            else:
                train_path, val_path = row["matched_image"], row["trashnet_image"]
            selected.append({
                "training_image": train_path,
                "validation_image": val_path,
                "training_class": train_path.split("/")[2],
                "validation_class": val_path.split("/")[2],
                "historical_split_a": row["trashnet_split"],
                "historical_split_b": row["matched_split"],
                "historical_phash_distance": int(row["phash_dist"]),
                "historical_dhash_distance": int(row["dhash_dist"]),
                "historical_zncc": float(row["zncc"]),
                "historical_verdict": row["verdict"],
            })
    if len(selected) != 45:
        raise SystemExit(f"expected 45 crossings, found {len(selected)}")

    for index, row in enumerate(selected, start=1):
        measured = measure(row["training_image"], row["validation_image"])
        row.update(measured)
        row["training_sha256"] = sha256_file(PROJECT_ROOT / row["training_image"])
        row["validation_sha256"] = sha256_file(PROJECT_ROOT / row["validation_image"])
        row["same_sha256"] = row["training_sha256"] == row["validation_sha256"]
        row["automatic_rule"] = automatic_decision(measured)
        row["previously_confirmed_same_photograph"] = (
            (row["validation_image"], row["training_image"]) in KNOWN
            or (row["training_image"], row["validation_image"]) in KNOWN
        )
        print(
            index,
            row["automatic_rule"],
            Path(row["training_image"]).name,
            Path(row["validation_image"]).name,
            f"z={row['identity_zncc_32']:.4f}",
            f"sift={row['sift_identity']['ransac_inliers']}",
            flush=True,
        )

    # Coverage: identity-orientation screen of the corrected boundary.
    print("coverage identity hashes", flush=True)
    train_feat = [features(path)[0] for path in train]
    val_feat = [features(path) for path in validation]
    identity_hits = []
    dihedral_hits = []
    train_ph = np.array([item[1] for item in train_feat], dtype=np.uint64)
    train_dh = np.array([item[2] for item in train_feat], dtype=np.uint64)
    train_th = znorm(np.stack([item[3] for item in train_feat]))
    for val_index, views in enumerate(val_feat):
        identity = views[0]
        ph = popcount_array(train_ph ^ np.uint64(identity[1]))
        dh = popcount_array(train_dh ^ np.uint64(identity[2]))
        for train_index in np.nonzero((ph <= HASH_T) | (dh <= HASH_T))[0]:
            score = float(train_th[train_index] @ znorm(identity[3].reshape(1, -1))[0])
            if score < REVIEW_ZNCC and min(int(ph[train_index]), int(dh[train_index])) > CONFIRM_HASH_T:
                continue
            identity_hits.append({
                "validation_image": validation[val_index],
                "training_image": train[train_index],
                "phash_distance": int(ph[train_index]),
                "dhash_distance": int(dh[train_index]),
                "zncc_32": score,
                "verdict": (
                    "confirmed"
                    if min(int(ph[train_index]), int(dh[train_index])) <= CONFIRM_HASH_T and score >= CONFIRM_ZNCC
                    else "review"
                    if score >= REVIEW_ZNCC
                    else "rejected"
                ),
            })
        best_distance = None
        best_name = None
        best_train = None
        for name, phash, dhash, _thumb in views:
            distance = popcount_array(train_dh ^ np.uint64(dhash))
            position = int(distance.argmin())
            if best_distance is None or int(distance[position]) < best_distance:
                best_distance = int(distance[position])
                best_name = name
                best_train = train[position]
        if best_distance <= 8:
            dihedral_hits.append({
                "validation_image": validation[val_index],
                "training_image": best_train,
                "orientation": best_name,
                "dhash_distance": best_distance,
            })

    selected_keys = {(row["training_image"], row["validation_image"]) for row in selected}
    new_confirmed = [
        hit for hit in identity_hits
        if hit["verdict"] == "confirmed" and (hit["training_image"], hit["validation_image"]) not in selected_keys
    ]
    payload = {
        "inputs": {
            "train_manifest_sha256": train_sha,
            "validation_manifest_sha256": val_sha,
            "candidate_table_sha256": candidate_sha,
            "train_files": 2016,
            "validation_files": 501,
            "thresholds": {
                "HASH_T": HASH_T,
                "CONFIRM_HASH_T": CONFIRM_HASH_T,
                "CONFIRM_ZNCC": CONFIRM_ZNCC,
                "REVIEW_ZNCC": REVIEW_ZNCC,
                "SIFT_STRONG": SIFT_STRONG,
                "SIFT_WEAK": SIFT_WEAK,
            },
        },
        "pairs": selected,
        "coverage": {
            "identity_candidate_or_review_pairs": len(identity_hits),
            "identity_automatic_confirmed_pairs": sum(hit["verdict"] == "confirmed" for hit in identity_hits),
            "identity_confirmed_outside_the_45": len(new_confirmed),
            "identity_confirmed_outside_the_45_pairs": new_confirmed,
            "validation_images_with_dihedral_dhash_at_most_8": len(dihedral_hits),
            "dihedral_nearest": dihedral_hits,
        },
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", len(selected), "outside", len(new_confirmed), "dihedral", len(dihedral_hits))


def popcount_array(values):
    count = np.zeros(values.shape, dtype=np.uint16)
    working = np.array(values, dtype=np.uint64, copy=True)
    for _ in range(64):
        count += (working & np.uint64(1)).astype(np.uint16)
        working >>= np.uint64(1)
    return count


if __name__ == "__main__":
    main()
