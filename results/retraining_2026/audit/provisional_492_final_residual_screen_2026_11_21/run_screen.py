"""Final residual screen of the provisional 2016 x 492 boundary.

Read-only. Does not modify manifests or images and does not open
data/real_test_dataset. Does not run a neural embedding.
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
from src.retraining.protocol import PROJECT_ROOT

OUT = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/train.txt"
VAL_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/val.txt"
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"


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


def eight(gray):
    phash, dhash, thumb = [], [], []
    for transform in TRANSFORMS:
        current = gray if transform is None else gray.transpose(transform)
        ph, dh, th = phash_dhash_thumb(current)
        phash.append(ph)
        dhash.append(dh)
        thumb.append(th)
    return np.array(phash, np.uint64), np.array(dhash, np.uint64), np.stack(thumb)


def sift_pair(val_rel, train_rel, orientation):
    validation = open_gray(val_rel)
    training = open_gray(train_rel)
    transform = TRANSFORMS[orientation]
    candidate = training if transform is None else training.transpose(transform)
    left_pts, left_desc = sift_from_gray(np.asarray(validation))
    right_pts, right_desc = sift_from_gray(np.asarray(candidate))
    return {
        "sift": int(inliers(left_pts, left_desc, right_pts, right_desc)),
        "keypoints_validation": int(len(left_pts)),
        "keypoints_training": int(len(right_pts)),
    }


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


def main():
    if sha256_file(TRAIN_PATH) != TRAIN_SHA or sha256_file(VAL_PATH) != VAL_SHA:
        raise SystemExit("provisional manifest hash changed; refusing to continue")
    train = [line.strip() for line in TRAIN_PATH.read_text().splitlines() if line.strip()]
    validation = [line.strip() for line in VAL_PATH.read_text().splitlines() if line.strip()]
    for path in train + validation:
        refuse(path)
    if len(train) != 2016 or len(validation) != 492 or set(train) & set(validation):
        raise SystemExit("split counts changed")
    print("hash train", flush=True)
    train_ph, train_dh, train_th = [], [], []
    for index, path in enumerate(train):
        ph, dh, th = eight(open_gray(path))
        train_ph.append(ph)
        train_dh.append(dh)
        train_th.append(th)
        if index % 500 == 0:
            print(" train", index, flush=True)
    train_ph = np.stack(train_ph)
    train_dh = np.stack(train_dh)
    train_th = znorm(np.stack(train_th).astype(np.float32))
    residual = []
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
        mask = (ph_dist <= 12) | (dh_dist <= 12)
        close = np.nonzero((min_hash <= 8).any(1))[0]
        for train_index in close:
            orientations = np.nonzero(mask[train_index])[0]
            if len(orientations) == 0:
                orientations = np.array([int(np.argmin(min_hash[train_index]))])
            scores = train_th[train_index, orientations] @ val_th
            best_local = int(np.argmax(scores))
            orientation = int(orientations[best_local])
            zncc = float(scores[best_local])
            nearest = int(min_hash[train_index].min())
            if nearest == 8 and zncc < 0.50:
                residual.append({
                    "training_image": train[train_index],
                    "validation_image": path,
                    "orientation_index": orientation,
                    "min_hash": nearest,
                    "phash": int(ph_dist[train_index, orientation]),
                    "dhash": int(dh_dist[train_index, orientation]),
                    "zncc": zncc,
                })
        for crop_name, box in crop_boxes(*gray.size):
            cph, cdh, cth = phash_dhash_thumb(gray.crop(box))
            cth_n = znorm(np.asarray(cth, np.float32).reshape(1, -1))[0]
            cmin = np.minimum(popcount(train_ph ^ np.uint64(cph)), popcount(train_dh ^ np.uint64(cdh)))
            hits = np.nonzero((cmin <= 6).any(1))[0]
            for train_index in hits:
                orientation = int(np.argmin(cmin[train_index]))
                if int(cmin[train_index, orientation]) > 6:
                    continue
                zncc = float(train_th[train_index, orientation] @ cth_n)
                if zncc < 0.85 and int(cmin[train_index, orientation]) > 4:
                    continue
                crop_hits.append({
                    "training_image": train[train_index],
                    "validation_image": path,
                    "crop": crop_name,
                    "side": "validation_crop_vs_training",
                    "orientation_index": orientation,
                    "min_hash": int(cmin[train_index, orientation]),
                    "crop_zncc": zncc,
                })
        if val_index % 100 == 0:
            print(" val", val_index, "residual", len(residual), "crops", len(crop_hits), flush=True)
    print("SIFT residual", len(residual), flush=True)
    for index, row in enumerate(residual):
        row.update(sift_pair(row["validation_image"], row["training_image"], row["orientation_index"]))
        if index % 25 == 0:
            print(" residual", index, row["sift"], f"{row['zncc']:.3f}", Path(row["training_image"]).name, flush=True)
    seen = set()
    crops = []
    for row in sorted(crop_hits, key=lambda item: (-item["crop_zncc"], item["min_hash"])):
        key = (row["training_image"], row["validation_image"], row["crop"])
        if key in seen:
            continue
        seen.add(key)
        crops.append(row)
    print("SIFT crops", len(crops), flush=True)
    for index, row in enumerate(crops):
        row.update(sift_pair(row["validation_image"], row["training_image"], row["orientation_index"]))
        if index % 20 == 0:
            print(" crop", index, row["crop"], row["sift"], f"{row['crop_zncc']:.3f}", flush=True)
    payload = {
        "manifests_unchanged": True,
        "train_sha256": TRAIN_SHA,
        "validation_sha256": VAL_SHA,
        "residual_hash8_zncc_below_0.50": len(residual),
        "residual_sift_ge_8": [row for row in residual if row["sift"] >= 8],
        "residual_sift_1_to_7": [row for row in residual if 0 < row["sift"] < 8],
        "residual_sift_0_low_keypoints": [
            row for row in residual
            if row["sift"] == 0 and (row["keypoints_validation"] < 10 or row["keypoints_training"] < 10)
        ],
        "residual_max_sift": max((row["sift"] for row in residual), default=None),
        "crop_candidate_rows": len(crop_hits),
        "crop_unique_sifted": len(crops),
        "crop_sift_ge_8": [row for row in crops if row["sift"] >= 8],
        "crop_sift_1_to_7": [row for row in crops if 0 < row["sift"] < 8],
        "crop_max_sift": max((row["sift"] for row in crops), default=None),
        "residual_top_zncc": sorted(residual, key=lambda row: -row["zncc"])[:20],
    }
    (OUT / "residual_and_crops.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", payload["residual_hash8_zncc_below_0.50"], "max", payload["residual_max_sift"],
          "crop_ge8", len(payload["crop_sift_ge_8"]), "low_kp", len(payload["residual_sift_0_low_keypoints"]))


if __name__ == "__main__":
    main()
