"""Review measurements for the 247 EXP-007 near-duplicate pairs.

Reads the saved screen. Opens only those RealWaste and validation files.
Does not open data/real_test_dataset. Does not change datasets or checkpoints.
A low feature-match count is recorded and is not a decision that the images differ.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from src.data_audit.check_duplicates import (  # noqa: E402
    TRANSFORMS,
    gray_for_sift,
    inliers,
    sift_from_gray,
)
from src.exp007.near_duplicates import phash_dhash_thumb  # noqa: E402

AUDIT = Path(__file__).resolve().parent
REVIEW = AUDIT / "review"
SHEETS = REVIEW / "sheets"


def hamming(left, right):
    return bin(int(np.uint64(left) ^ np.uint64(right))).count("1")


def zncc(left_thumb, right_thumb):
    left = left_thumb.astype(np.float32)
    right = right_thumb.astype(np.float32)
    left -= left.mean()
    right -= right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(left @ right / denom)


def orb_match(left_gray, right_gray):
    import cv2

    orb = cv2.ORB_create(nfeatures=500)
    keypoints_left, desc_left = orb.detectAndCompute(left_gray, None)
    keypoints_right, desc_right = orb.detectAndCompute(right_gray, None)
    if desc_left is None or desc_right is None or len(desc_left) < 2 or len(desc_right) < 2:
        return {"good_matches": 0, "ransac_inliers": 0, "usable": False}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(desc_left, desc_right, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 6:
        return {"good_matches": len(good), "ransac_inliers": 0, "usable": False}
    source = np.float32([keypoints_left[match.queryIdx].pt for match in good])
    destination = np.float32([keypoints_right[match.trainIdx].pt for match in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        source, destination, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=2000, confidence=0.995,
    )
    if matrix is None or mask is None:
        return {"good_matches": len(good), "ransac_inliers": 0, "usable": True}
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not (0.15 < scale < 6.0):
        return {"good_matches": len(good), "ransac_inliers": 0, "usable": True, "scale_rejected": scale}
    kept = mask.ravel().astype(bool)
    unique = len(np.unique(np.round(source[kept]).astype(int), axis=0))
    return {"good_matches": len(good), "ransac_inliers": int(unique), "usable": True, "scale": scale}


def open_gray(relative):
    if "real_test_dataset" in relative:
        raise RuntimeError(f"Refusing held-out path {relative}")
    with Image.open(ROOT / relative) as image:
        image.load()
        return image.convert("L")


def main():
    report = json.loads((AUDIT / "report.json").read_text(encoding="utf-8"))
    pairs = report["unresolved"]
    if len(pairs) != 247:
        raise SystemExit(f"Expected 247 review pairs, found {len(pairs)}")
    SHEETS.mkdir(parents=True, exist_ok=True)
    cache = {}

    def features(relative):
        if relative not in cache:
            gray = open_gray(relative)
            points, descriptors = sift_from_gray(gray_for_sift(str(ROOT / relative)))
            mirrored = np.ascontiguousarray(np.asarray(gray)[:, ::-1])
            mirror_points, mirror_descriptors = sift_from_gray(mirrored)
            variants = []
            for transform in TRANSFORMS:
                transformed = gray if transform is None else gray.transpose(transform)
                phash, dhash, thumb = phash_dhash_thumb(transformed)
                variants.append((int(phash), int(dhash), thumb))
            cache[relative] = {
                "gray": np.asarray(gray),
                "sift": (points, descriptors),
                "sift_mirror": (mirror_points, mirror_descriptors),
                "variants": variants,
            }
        return cache[relative]

    rows = []
    for index, pair in enumerate(pairs, start=1):
        left = features(pair["realwaste"])
        right = features(pair["validation"])
        base_phash, base_dhash, base_thumb = right["variants"][0]
        best = None
        for transform_index, (phash, dhash, thumb) in enumerate(left["variants"]):
            measured = {
                "transform_index": transform_index,
                "phash_distance": hamming(phash, base_phash),
                "dhash_distance": hamming(dhash, base_dhash),
                "zncc_32": zncc(thumb, base_thumb),
            }
            rank = (
                measured["zncc_32"],
                -min(measured["phash_distance"], measured["dhash_distance"]),
            )
            if best is None or rank > best[0]:
                best = (rank, measured)
        sift_identity = inliers(*left["sift"], *right["sift"])
        sift_mirror = inliers(*left["sift_mirror"], *right["sift"])
        orb = orb_match(left["gray"], right["gray"])
        row = {
            "pair_id": index,
            "realwaste": pair["realwaste"],
            "validation": pair["validation"],
            "realwaste_class": pair["realwaste_class"],
            "validation_class": pair["validation_class"],
            "same_class": pair["realwaste_class"] == pair["validation_class"],
            "screen_phash_distance": pair["phash_distance"],
            "screen_dhash_distance": pair["dhash_distance"],
            "screen_zncc_32": pair["zncc_32"],
            "best_transform": best[1],
            "sift_inliers_identity": int(sift_identity),
            "sift_inliers_mirrored_realwaste": int(sift_mirror),
            "orb": orb,
        }
        rows.append(row)
        if index % 25 == 0 or index == len(pairs):
            print(f"measured {index}/{len(pairs)}", flush=True)

    (REVIEW / "measurements.json").write_text(
        json.dumps({"n_pairs": len(rows), "pairs": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_sheets(rows)
    priority = [
        row for row in rows
        if row["sift_inliers_identity"] >= 8
        or row["sift_inliers_mirrored_realwaste"] >= 8
        or row["orb"]["ransac_inliers"] >= 8
        or row["best_transform"]["zncc_32"] >= 0.90
        or (
            min(row["best_transform"]["phash_distance"], row["best_transform"]["dhash_distance"]) <= 6
            and row["best_transform"]["zncc_32"] >= 0.85
        )
    ]
    print(json.dumps({
        "measured": len(rows),
        "same_class": sum(row["same_class"] for row in rows),
        "priority": len(priority),
        "max_sift": max(row["sift_inliers_identity"] for row in rows),
        "max_sift_mirror": max(row["sift_inliers_mirrored_realwaste"] for row in rows),
        "max_orb": max(row["orb"]["ransac_inliers"] for row in rows),
        "max_transform_zncc": max(row["best_transform"]["zncc_32"] for row in rows),
    }), flush=True)


def write_sheets(rows):
    ordered = sorted(rows, key=lambda row: (not row["same_class"], -row["screen_zncc_32"], row["pair_id"]))
    thumb = 280
    label = 52
    per_page = 4
    for page, start in enumerate(range(0, len(ordered), per_page), start=1):
        chunk = ordered[start:start + per_page]
        canvas = Image.new("RGB", (thumb * 2 + 16, (thumb + label) * len(chunk)), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for row_index, row in enumerate(chunk):
            top = row_index * (thumb + label)
            for column, key in enumerate(("realwaste", "validation")):
                with Image.open(ROOT / row[key]) as image:
                    image = image.convert("RGB")
                    image.thumbnail((thumb, thumb))
                    tile = Image.new("RGB", (thumb, thumb), "white")
                    tile.paste(image, ((thumb - image.width) // 2, (thumb - image.height) // 2))
                canvas.paste(tile, (column * (thumb + 16), top))
            draw.text(
                (4, top + thumb + 2),
                (
                    f"#{row['pair_id']} {row['realwaste_class']} vs {row['validation_class']} "
                    f"z={row['screen_zncc_32']:.3f} d={row['screen_dhash_distance']} "
                    f"p={row['screen_phash_distance']} sift={row['sift_inliers_identity']}/"
                    f"{row['sift_inliers_mirrored_realwaste']} "
                    f"tz={row['best_transform']['zncc_32']:.3f}"
                ),
                fill="black",
                font=font,
            )
            draw.text(
                (4, top + thumb + 18),
                Path(row["realwaste"]).name[:42] + " | " + Path(row["validation"]).name[:28],
                fill="black",
                font=font,
            )
        group = "same" if chunk[0]["same_class"] and all(item["same_class"] for item in chunk) else "mixed"
        canvas.save(SHEETS / f"page_{page:02d}_{group}.png")
    print(f"sheets {page}", flush=True)


if __name__ == "__main__":
    main()
