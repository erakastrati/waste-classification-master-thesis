"""Complementary SIFT retrieval and the inverse off-center crop search.

Read-only. No neural embedding, no manifest edits, no real_test_dataset.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.data_audit.check_duplicates import (
    gray_for_sift,
    inliers,
    phash_dhash_thumb,
    sift_from_gray,
    znorm,
)
from src.retraining.protocol import PROJECT_ROOT

OUT = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/train.txt"
VAL_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/val.txt"
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"
VOTE_MIN = 6
TOP_PER_QUERY = 5


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(path)


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def popcount(values):
    count = np.zeros(values.shape, dtype=np.uint16)
    working = np.array(values, dtype=np.uint64, copy=True)
    for _ in range(64):
        count += (working & np.uint64(1)).astype(np.uint16)
        working >>= np.uint64(1)
    return count


def open_gray(rel):
    refuse(rel)
    with Image.open(PROJECT_ROOT / rel) as image:
        image.load()
        return image.convert("L")


def crop_boxes(width, height):
    boxes = []
    for scale in (0.55, 0.70):
        cw, ch = max(16, int(width * scale)), max(16, int(height * scale))
        origins = {
            "tl": (0, 0),
            "tr": (width - cw, 0),
            "bl": (0, height - ch),
            "br": (width - cw, height - ch),
            "c": ((width - cw) // 2, (height - ch) // 2),
        }
        for name, (x, y) in origins.items():
            boxes.append((f"s{int(scale * 100)}_{name}", (x, y, x + cw, y + ch)))
    return boxes


def feats(gray):
    return sift_from_gray(np.asarray(gray))


def geometric(left_pts, left_desc, right_pts, right_desc):
    return int(inliers(left_pts, left_desc, right_pts, right_desc))


def main():
    import cv2

    if sha256_file(TRAIN_PATH) != TRAIN_SHA or sha256_file(VAL_PATH) != VAL_SHA:
        raise SystemExit("provisional manifest hash changed; refusing to continue")
    train = [line.strip() for line in TRAIN_PATH.read_text().splitlines() if line.strip()]
    validation = [line.strip() for line in VAL_PATH.read_text().splitlines() if line.strip()]
    for path in train + validation:
        refuse(path)

    print("extract validation", flush=True)
    val_ph, val_dh, val_th = [], [], []
    val_pts, val_desc = [], []
    val_low = []
    for index, path in enumerate(validation):
        gray = open_gray(path)
        ph, dh, th = phash_dhash_thumb(gray)
        pts, desc = feats(gray)
        val_ph.append(np.uint64(ph))
        val_dh.append(np.uint64(dh))
        val_th.append(th)
        val_pts.append(pts)
        val_desc.append(desc)
        if len(desc) < 10:
            val_low.append({"validation_image": path, "keypoints": int(len(desc))})
        if index % 100 == 0:
            print(" val", index, flush=True)
    val_ph = np.array(val_ph, np.uint64)
    val_dh = np.array(val_dh, np.uint64)
    val_th = znorm(np.stack(val_th).astype(np.float32))

    print("extract training and build index", flush=True)
    train_pts = []
    train_desc = []
    train_flip_pts = []
    train_flip_desc = []
    pieces = []
    owners = []
    variants = []
    inverse_hits = []
    for index, path in enumerate(train):
        gray = open_gray(path)
        pts, desc = feats(gray)
        flipped = gray.transpose(Image.FLIP_LEFT_RIGHT)
        fpts, fdesc = feats(flipped)
        train_pts.append(pts)
        train_desc.append(desc)
        train_flip_pts.append(fpts)
        train_flip_desc.append(fdesc)
        for variant, descriptors in (("identity", desc), ("flip_left_right", fdesc)):
            if len(descriptors) == 0:
                continue
            pieces.append(descriptors.astype(np.float32))
            owners.append(np.full(len(descriptors), index, np.int32))
            variants.append(np.full(len(descriptors), 0 if variant == "identity" else 1, np.uint8))
        for crop_name, box in crop_boxes(*gray.size):
            cph, cdh, cth = phash_dhash_thumb(gray.crop(box))
            cmin = np.minimum(popcount(val_ph ^ np.uint64(cph)), popcount(val_dh ^ np.uint64(cdh)))
            hits = np.nonzero(cmin <= 6)[0]
            if len(hits) == 0:
                continue
            cth_n = znorm(np.asarray(cth, np.float32).reshape(1, -1))[0]
            for val_index in hits:
                nearest = int(cmin[val_index])
                zncc = float(val_th[val_index] @ cth_n)
                if zncc < 0.90 and nearest > 4:
                    continue
                inverse_hits.append({
                    "training_image": path,
                    "validation_image": validation[val_index],
                    "crop": crop_name,
                    "side": "training_crop_vs_validation",
                    "min_hash": nearest,
                    "crop_zncc": zncc,
                    "train_index": index,
                    "val_index": int(val_index),
                })
        if index % 200 == 0:
            print(" train", index, "inverse", len(inverse_hits), flush=True)

    big = np.vstack(pieces)
    owner = np.concatenate(owners)
    variant = np.concatenate(variants)
    print("index", big.shape, "inverse_raw", len(inverse_hits), flush=True)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
    flann.add([big])
    flann.train()

    reviewed = []
    queries = 0
    skipped_low = 0
    print("query", flush=True)
    for val_index, path in enumerate(validation):
        desc = val_desc[val_index]
        if len(desc) < 10:
            skipped_low += 1
            continue
        matches = flann.knnMatch(desc.astype(np.float32), k=2)
        queries += 1
        votes = defaultdict(int)
        for pair in matches:
            if len(pair) < 2 or pair[0].distance >= 0.75 * pair[1].distance:
                continue
            key = (int(owner[pair[0].trainIdx]), int(variant[pair[0].trainIdx]))
            votes[key] += 1
        ranked = sorted(votes.items(), key=lambda item: -item[1])[:TOP_PER_QUERY]
        for (train_index, which), vote in ranked:
            if vote < VOTE_MIN:
                continue
            if which == 0:
                right_pts, right_desc = train_pts[train_index], train_desc[train_index]
                geometry_side = "training_identity"
            else:
                right_pts, right_desc = train_flip_pts[train_index], train_flip_desc[train_index]
                geometry_side = "training_flip_left_right"
            sift = geometric(val_pts[val_index], desc, right_pts, right_desc)
            reviewed.append({
                "training_image": train[train_index],
                "validation_image": path,
                "retrieval": geometry_side,
                "ratio_votes": int(vote),
                "sift": sift,
                "keypoints_validation": int(len(desc)),
                "keypoints_training": int(len(right_desc)),
            })
        if val_index % 50 == 0:
            print(" query", val_index, "reviewed", len(reviewed), flush=True)

    print("SIFT inverse", len(inverse_hits), flush=True)
    inverse_done = []
    seen = set()
    for row in sorted(inverse_hits, key=lambda item: (-item["crop_zncc"], item["min_hash"])):
        key = (row["training_image"], row["validation_image"], row["crop"])
        if key in seen:
            continue
        seen.add(key)
        gray = open_gray(row["training_image"])
        box = dict(crop_boxes(*gray.size))[row["crop"]]
        cpts, cdesc = feats(gray.crop(box))
        sift = geometric(cpts, cdesc, val_pts[row["val_index"]], val_desc[row["val_index"]])
        row = {k: v for k, v in row.items() if k not in ("train_index", "val_index")}
        row["sift_crop_region"] = sift
        row["keypoints_crop"] = int(len(cdesc))
        row["keypoints_validation"] = int(len(val_desc[validation.index(row["validation_image"])]))
        inverse_done.append(row)

    payload = {
        "method": "SIFT descriptor voting against training identity and horizontal flip, then published RANSAC inliers",
        "vote_minimum": VOTE_MIN,
        "top_per_validation_image": TOP_PER_QUERY,
        "index_descriptors": int(big.shape[0]),
        "validation_queries": queries,
        "validation_below_10_keypoints": val_low,
        "pairs_geometrically_checked": len(reviewed),
        "sift_ge_8": [row for row in reviewed if row["sift"] >= 8],
        "sift_1_to_7": [row for row in reviewed if 0 < row["sift"] < 8],
        "max_sift": max((row["sift"] for row in reviewed), default=None),
        "inverse_crop_unique": len(inverse_done),
        "inverse_sift_ge_8": [row for row in inverse_done if row["sift_crop_region"] >= 8],
        "inverse_sift_1_to_7": [row for row in inverse_done if 0 < row["sift_crop_region"] < 8],
        "inverse_max_sift": max((row["sift_crop_region"] for row in inverse_done), default=None),
        "inverse_top_zncc": inverse_done[:25],
        "retrieval_top_votes": sorted(reviewed, key=lambda row: (-row["ratio_votes"], -row["sift"]))[:30],
    }
    (OUT / "retrieval_and_inverse_crops.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE retrieval", len(reviewed), "ge8", len(payload["sift_ge_8"]),
          "inverse", len(inverse_done), "inverse_ge8", len(payload["inverse_sift_ge_8"]))


if __name__ == "__main__":
    main()
