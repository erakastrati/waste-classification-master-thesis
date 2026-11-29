"""Build review sheets for the completed TrashNet boundary audit.

Read-only on datasets, manifests, checkpoints, and prior audit files.
Writes only inside this directory. Does not open data/real_test_dataset.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data_audit.check_duplicates import TRANSFORMS, gray_for_sift, inliers, sift_from_gray
from src.retraining.protocol import PROJECT_ROOT

AUDIT = Path(__file__).resolve().parent
CANDIDATES = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/corrected_split_eight_orientation_2026_11_21/candidates.json"
)
SHEETS = AUDIT / "contact_sheets"


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(path)


def load_rgb(rel):
    refuse(rel)
    with Image.open(PROJECT_ROOT / rel) as image:
        image.load()
        return image.convert("RGB")


def orient(image, index):
    if index:
        return image.transpose(TRANSFORMS[index])
    return image


def fit(image, width, height):
    copy = image.copy()
    copy.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (32, 32, 32))
    canvas.paste(copy, ((width - copy.width) // 2, (height - copy.height) // 2))
    return canvas


def font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sheet_pairs(pairs, prefix):
    width, height, label_h = 420, 320, 78
    pages = []
    for start in range(0, len(pairs), 4):
        chunk = pairs[start : start + 4]
        page = Image.new("RGB", (width * 2 + 24, (height + label_h) * len(chunk) + 16), (18, 18, 18))
        draw = ImageDraw.Draw(page)
        text = font(16)
        for row, record in enumerate(chunk):
            validation = load_rgb(record["validation_image"])
            training = orient(load_rgb(record["training_image"]), record["best_orientation_index"])
            y = 8 + row * (height + label_h)
            page.paste(fit(validation, width, height), (8, y))
            page.paste(fit(training, width, height), (width + 16, y))
            sift = record["sift"]["ransac_inliers"]
            caption = (
                f"VAL {Path(record['validation_image']).name}  |  "
                f"TRAIN {Path(record['training_image']).name}  {record['best_orientation']}\n"
                f"pHash {record['phash_distance']}  dHash {record['dhash_distance']}  "
                f"ZNCC {record['zncc_32']:.4f}  SIFT {sift}  "
                f"kp {record['sift']['keypoints_validation']}/{record['sift']['keypoints_training']}"
            )
            draw.multiline_text((8, y + height + 4), caption, fill=(240, 240, 240), font=text, spacing=4)
        out = SHEETS / f"{prefix}_{start // 4 + 1:02d}.png"
        page.save(out)
        pages.append(str(out.relative_to(PROJECT_ROOT)))
    return pages


def grid(paths, name, columns=4):
    cell_w, cell_h, label_h = 280, 220, 36
    rows = (len(paths) + columns - 1) // columns
    page = Image.new("RGB", (columns * cell_w + 16, rows * (cell_h + label_h) + 16), (18, 18, 18))
    draw = ImageDraw.Draw(page)
    text = font(15)
    for index, (rel, side) in enumerate(paths):
        image = load_rgb(rel)
        x = 8 + (index % columns) * cell_w
        y = 8 + (index // columns) * (cell_h + label_h)
        page.paste(fit(image, cell_w - 8, cell_h), (x, y))
        draw.text((x, y + cell_h + 2), f"{side} {Path(rel).name}", fill=(240, 240, 240), font=text)
    out = SHEETS / name
    page.save(out)
    return str(out.relative_to(PROJECT_ROOT))


def measure_pair(val_rel, train_rel):
    validation = load_rgb(val_rel)
    training = load_rgb(train_rel)
    best = None
    for index, transform in enumerate(TRANSFORMS):
        candidate = training if transform is None else training.transpose(transform)
        left_pts, left_desc = sift_from_gray(np.asarray(validation.convert("L")))
        right_pts, right_desc = sift_from_gray(np.asarray(candidate.convert("L")))
        count = int(inliers(left_pts, left_desc, right_pts, right_desc))
        record = {
            "orientation_index": index,
            "orientation": "identity" if transform is None else str(transform).split(".")[-1],
            "sift_inliers": count,
            "keypoints_validation": int(len(left_pts)),
            "keypoints_training": int(len(right_pts)),
            "validation_size": list(validation.size),
            "training_size": list(candidate.size),
        }
        if best is None or count > best["sift_inliers"]:
            best = record
    return best


def main():
    payload = json.loads(CANDIDATES.read_text())
    pairs = payload["pairs"]
    strong = [row for row in pairs if row["sift"]["ransac_inliers"] >= 8]
    strong.sort(key=lambda row: -row["sift"]["ransac_inliers"])
    glass_names = {
        "glass2.jpg", "glass3.jpg", "glass4.jpg", "glass5.jpg", "glass12.jpg", "glass13.jpg",
        "glass14.jpg", "glass15.jpg", "glass16.jpg", "glass180.jpg", "glass183.jpg",
        "glass187.jpg", "glass188.jpg", "glass191.jpg", "glass196.jpg",
    }
    glass_pairs = []
    seen = set()
    for row in pairs:
        names = {Path(row["training_image"]).name, Path(row["validation_image"]).name}
        if names <= glass_names and min(row["phash_distance"], row["dhash_distance"]) <= 10 and row["zncc_32"] >= 0.88:
            key = tuple(sorted(names))
            if key not in seen:
                seen.add(key)
                glass_pairs.append(row)
    glass_pairs.sort(key=lambda row: -row["zncc_32"])
    pages = {
        "sift_ge_8": sheet_pairs(strong, "sift_ge8"),
        "glass_close": sheet_pairs(glass_pairs, "glass_close"),
    }
    membership = {}
    for row in pairs:
        membership[row["training_image"]] = "TRAIN"
        membership[row["validation_image"]] = "VAL"
    glass_paths = []
    for rel, side in sorted(membership.items(), key=lambda item: Path(item[0]).name):
        if Path(rel).name in glass_names:
            glass_paths.append((rel, side))
    # The grid above only includes images that appeared in some stored pair.
    # Force the named cluster even if a file had no stored partner.
    present = {path for path, _ in glass_paths}
    train = (PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt").read_text().splitlines()
    val = (PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt").read_text().splitlines()
    for rel in train:
        if Path(rel).name in glass_names and rel not in present:
            glass_paths.append((rel, "TRAIN"))
            present.add(rel)
    for rel in val:
        if Path(rel).name in glass_names and rel not in present:
            glass_paths.append((rel, "VAL"))
            present.add(rel)
    glass_paths.sort(key=lambda item: Path(item[0]).name)
    pages["glass_grid"] = grid(glass_paths, "glass_cluster_grid.png", columns=5)
    trash = measure_pair(
        "data/trashNet-dataset/trash/trash130.jpg",
        "data/trashNet-dataset/trash/trash131.jpg",
    )
    trash_sheet = sheet_pairs(
        [
            {
                "validation_image": "data/trashNet-dataset/trash/trash130.jpg",
                "training_image": "data/trashNet-dataset/trash/trash131.jpg",
                "best_orientation_index": trash["orientation_index"],
                "best_orientation": trash["orientation"],
                "phash_distance": -1,
                "dhash_distance": -1,
                "zncc_32": float("nan"),
                "sift": {
                    "ransac_inliers": trash["sift_inliers"],
                    "keypoints_validation": trash["keypoints_validation"],
                    "keypoints_training": trash["keypoints_training"],
                },
            }
        ],
        "trash130_trash131",
    )
    summary = {
        "sift_ge_8_count": len(strong),
        "glass_close_count": len(glass_pairs),
        "glass_close_pairs": [
            {
                "training": Path(row["training_image"]).name,
                "validation": Path(row["validation_image"]).name,
                "orientation": row["best_orientation"],
                "phash": row["phash_distance"],
                "dhash": row["dhash_distance"],
                "zncc": round(row["zncc_32"], 4),
                "sift": row["sift"]["ransac_inliers"],
            }
            for row in glass_pairs
        ],
        "trash130_vs_trash131_best_orientation": trash,
        "pages": pages,
        "trash_sheet": trash_sheet,
    }
    (AUDIT / "review_sheet_index.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
