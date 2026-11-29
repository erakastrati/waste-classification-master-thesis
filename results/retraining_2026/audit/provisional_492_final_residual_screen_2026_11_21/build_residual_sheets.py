"""Save every hash-8 / ZNCC<0.50 pair and contact sheets. Read-only."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data_audit.check_duplicates import (
    TRANSFORMS,
    inliers,
    phash_dhash_thumb,
    sift_from_gray,
    znorm,
)
from src.retraining.protocol import PROJECT_ROOT

OUT = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/train.txt"
VAL_PATH = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_provisional_492/val.txt"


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
    train = [line.strip() for line in TRAIN_PATH.read_text().splitlines() if line.strip()]
    validation = [line.strip() for line in VAL_PATH.read_text().splitlines() if line.strip()]
    print("hash train", flush=True)
    train_ph, train_dh, train_th, train_gray = [], [], [], []
    for index, path in enumerate(train):
        gray = open_gray(path)
        ph, dh, th = eight(gray)
        train_ph.append(ph)
        train_dh.append(dh)
        train_th.append(th)
        train_gray.append(gray)
        if index % 500 == 0:
            print(" train", index, flush=True)
    train_ph = np.stack(train_ph)
    train_dh = np.stack(train_dh)
    train_th = znorm(np.stack(train_th).astype(np.float32))
    residual = []
    strong_crops = []
    for val_index, path in enumerate(validation):
        gray = open_gray(path)
        ph, dh, th = eight(gray)
        val_th = znorm(th[0].astype(np.float32).reshape(1, -1))[0]
        ph_dist = popcount(train_ph ^ np.uint64(ph[0]))
        dh_dist = popcount(train_dh ^ np.uint64(dh[0]))
        min_hash = np.minimum(ph_dist, dh_dist)
        close = np.nonzero((min_hash <= 8).any(1))[0]
        for train_index in close:
            orientation = int(np.argmin(min_hash[train_index]))
            nearest = int(min_hash[train_index, orientation])
            zncc = float(train_th[train_index, orientation] @ val_th)
            if nearest == 8 and zncc < 0.50:
                left_pts, left_desc = sift_from_gray(np.asarray(gray))
                transform = TRANSFORMS[orientation]
                candidate = train_gray[train_index]
                if transform is not None:
                    candidate = candidate.transpose(transform)
                right_pts, right_desc = sift_from_gray(np.asarray(candidate))
                residual.append({
                    "training_image": train[train_index],
                    "validation_image": path,
                    "orientation_index": orientation,
                    "min_hash": nearest,
                    "zncc": zncc,
                    "sift": int(inliers(left_pts, left_desc, right_pts, right_desc)),
                    "keypoints_validation": int(len(left_pts)),
                    "keypoints_training": int(len(right_pts)),
                })
        for crop_name, box in crop_boxes(*gray.size):
            cph, cdh, cth = phash_dhash_thumb(gray.crop(box))
            cth_n = znorm(np.asarray(cth, np.float32).reshape(1, -1))[0]
            cmin = np.minimum(popcount(train_ph ^ np.uint64(cph)), popcount(train_dh ^ np.uint64(cdh)))
            hits = np.nonzero((cmin <= 4).any(1))[0]
            for train_index in hits:
                orientation = int(np.argmin(cmin[train_index]))
                zncc = float(train_th[train_index, orientation] @ cth_n)
                if int(cmin[train_index, orientation]) <= 3 or zncc >= 0.93:
                    strong_crops.append({
                        "training_image": train[train_index],
                        "validation_image": path,
                        "crop": crop_name,
                        "box": list(box),
                        "orientation_index": orientation,
                        "min_hash": int(cmin[train_index, orientation]),
                        "crop_zncc": zncc,
                        "train_index": int(train_index),
                    })
        if val_index % 100 == 0:
            print(" val", val_index, "residual", len(residual), "strong", len(strong_crops), flush=True)
    print("crop-region SIFT", len(strong_crops), flush=True)
    kept = []
    seen = set()
    for row in sorted(strong_crops, key=lambda item: (-item["crop_zncc"], item["min_hash"]))[:80]:
        key = (row["training_image"], row["validation_image"], row["crop"])
        if key in seen:
            continue
        seen.add(key)
        gray = open_gray(row["validation_image"])
        crop = gray.crop(tuple(row["box"]))
        cpts, cdesc = sift_from_gray(np.asarray(crop))
        transform = TRANSFORMS[row["orientation_index"]]
        candidate = train_gray[row["train_index"]]
        if transform is not None:
            candidate = candidate.transpose(transform)
        rpts, rdesc = sift_from_gray(np.asarray(candidate))
        row["sift_crop_region"] = int(inliers(cpts, cdesc, rpts, rdesc))
        row["keypoints_crop"] = int(len(cpts))
        row.pop("train_index")
        kept.append(row)
    (OUT / "residual_124.json").write_text(json.dumps(residual, indent=2) + "\n")
    (OUT / "strong_crop_region_sift.json").write_text(json.dumps(kept, indent=2) + "\n")
    print("sheets", len(residual), "crop_region_ge8", sum(r["sift_crop_region"] >= 8 for r in kept), flush=True)
    make_sheets(residual)


def make_sheets(rows):
    thumb = 220
    rows = sorted(rows, key=lambda row: (-row["sift"], -row["zncc"]))
    per_page = 12
    for page, start in enumerate(range(0, len(rows), per_page), start=1):
        chunk = rows[start:start + per_page]
        cell_h = thumb + 36
        canvas = Image.new("RGB", (thumb * 2 + 24, cell_h * len(chunk) + 8), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(chunk):
            y = 8 + index * cell_h
            train = Image.open(PROJECT_ROOT / row["training_image"]).convert("RGB")
            val = Image.open(PROJECT_ROOT / row["validation_image"]).convert("RGB")
            transform = TRANSFORMS[row["orientation_index"]]
            if transform is not None:
                train = train.transpose(transform)
            train.thumbnail((thumb, thumb))
            val.thumbnail((thumb, thumb))
            canvas.paste(train, (4, y + 18))
            canvas.paste(val, (thumb + 16, y + 18))
            draw.text((4, y), f"T {Path(row['training_image']).name} | V {Path(row['validation_image']).name}  z={row['zncc']:.3f} sift={row['sift']} kp={row['keypoints_validation']}/{row['keypoints_training']}", fill=(230, 230, 230))
        canvas.save(OUT / f"residual_page_{page:02d}.png")
        print("page", page, canvas.size, flush=True)


if __name__ == "__main__":
    main()
