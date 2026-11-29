"""Geometric comparison of frozen validation images with TACO source photographs.

Every validation image is queried against SIFT descriptors from all 1,483
TACO sources, at the original orientation and a horizontal flip. This does
not use the perceptual-hash gate. It does not open the held-out 600-image
set or edit a manifest.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)
OUT = ROOT / (
    "results/retraining_2026/audit/"
    "taco_source_validation_geometry_2026_11_26"
)
SIFT_NFEAT = 400
SIFT_MAX_DIM = 512
LOWE = 0.75
MIN_VOTES = 6
STRONG = 15
WEAK = 8
FLANN_TREES = 5
FLANN_CHECKS = 128


def guard(path: Path) -> None:
    if "real_test_dataset" in path.as_posix():
        raise SystemExit(f"Refusing held-out path: {path}")


def gray(path: Path, apply_exif: bool) -> np.ndarray:
    import cv2
    guard(path)
    with Image.open(path) as image:
        image.load()
        current = ImageOps.exif_transpose(image) if apply_exif else image
        array = np.asarray(current.convert("L"))
    scale = SIFT_MAX_DIM / max(array.shape)
    if scale < 1:
        array = cv2.resize(
            array,
            (max(1, int(array.shape[1] * scale)), max(1, int(array.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return array


def describe(array: np.ndarray):
    import cv2
    cv2.setNumThreads(1)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=SIFT_NFEAT).detectAndCompute(array, None)
    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    points = np.float32([point.pt for point in keypoints])
    return points, descriptors.astype(np.float32)


def inliers(points_query, desc_query, points_source, desc_source) -> int:
    import cv2
    if len(desc_query) < 10 or len(desc_source) < 10:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_query, desc_source, k=2)
    best = {}
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < LOWE * pair[1].distance:
            chosen = pair[0]
            if chosen.trainIdx not in best or chosen.distance < best[chosen.trainIdx].distance:
                best[chosen.trainIdx] = chosen
    good = list(best.values())
    if len(good) < MIN_VOTES:
        return 0
    src = points_query[[item.queryIdx for item in good]]
    dst = points_source[[item.trainIdx for item in good]]
    matrix, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995,
    )
    if matrix is None or mask is None:
        return 0
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not (0.15 < scale < 6.0):
        return 0
    keep = mask.ravel().astype(bool)
    return int(len(np.unique(np.round(src[keep]).astype(int), axis=0)))


def main() -> None:
    import cv2
    if OUT.exists():
        raise SystemExit(f"Output already exists: {OUT}")
    OUT.mkdir(parents=True)
    inventory = list(csv.DictReader((AUDIT / "inventory.csv").open(encoding="utf-8")))
    sources = [row for row in inventory if row["role"] == "source"]
    validation = [row for row in inventory if row["role"] == "val"]
    if len(sources) != 1483 or len(validation) != 492:
        raise SystemExit(f"Unexpected counts: {len(sources)} sources, {len(validation)} validation")
    views = []
    blocks = []
    for index, row in enumerate(sources):
        array = gray(ROOT / row["path"], True)
        for flip, view in enumerate((array, np.ascontiguousarray(array[:, ::-1]))):
            points, descriptors = describe(view)
            views.append({
                "source_index": index,
                "path": row["path"],
                "image_id": row["image_id"],
                "flip": flip,
                "points": points,
                "descriptors": descriptors,
            })
            if len(descriptors):
                blocks.append(descriptors)
        if (index + 1) % 200 == 0:
            print(f"sources {index + 1}/{len(sources)}", flush=True)
    stacked = np.vstack(blocks)
    index_params = dict(algorithm=1, trees=FLANN_TREES)
    search_params = dict(checks=FLANN_CHECKS)
    matcher = cv2.FlannBasedMatcher(index_params, search_params)
    matcher.add([stacked])
    matcher.train()
    offsets = []
    cursor = 0
    for view in views:
        count = len(view["descriptors"])
        offsets.append((cursor, cursor + count))
        cursor += count
    owner = np.empty(cursor, dtype=np.int32)
    for view_index, (start, stop) in enumerate(offsets):
        owner[start:stop] = view_index
    rows = []
    low_keypoints = []
    for val_index, row in enumerate(validation):
        points, descriptors = describe(gray(ROOT / row["path"], False))
        if len(descriptors) < 10:
            low_keypoints.append(row["path"])
            continue
        matches = matcher.knnMatch(descriptors, k=2)
        votes = {}
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < LOWE * pair[1].distance:
                view_index = int(owner[pair[0].trainIdx])
                votes[view_index] = votes.get(view_index, 0) + 1
        for view_index, vote_count in votes.items():
            if vote_count < MIN_VOTES:
                continue
            view = views[view_index]
            count = inliers(points, descriptors, view["points"], view["descriptors"])
            if count >= STRONG:
                geometry = "strong"
            elif count >= WEAK:
                geometry = "weak"
            else:
                geometry = "none"
            rows.append({
                "validation_path": row["path"],
                "source_path": view["path"],
                "source_image_id": view["image_id"],
                "source_flip": view["flip"],
                "votes": vote_count,
                "sift_inliers": count,
                "geometry": geometry,
            })
        if (val_index + 1) % 50 == 0:
            print(f"validation {val_index + 1}/{len(validation)} candidates {len(rows)}", flush=True)
    with (OUT / "geometric_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [
            "validation_path", "source_path", "source_image_id", "source_flip",
            "votes", "sift_inliers", "geometry",
        ])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "started_note": "completed",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "validation_images": 492,
        "taco_sources": 1483,
        "source_views": "identity and horizontal flip, after EXIF display orientation",
        "sift_features": SIFT_NFEAT,
        "max_dimension": SIFT_MAX_DIM,
        "lowe_ratio": LOWE,
        "flann": {"algorithm": "kd-tree", "trees": FLANN_TREES, "checks": FLANN_CHECKS},
        "minimum_votes_for_ransac": MIN_VOTES,
        "strong_inliers": STRONG,
        "weak_inliers": WEAK,
        "ransac": "similarity, 3 px, scale 0.15 to 6",
        "low_keypoint_validation_images": low_keypoints,
        "candidates": len(rows),
        "strong": sum(row["geometry"] == "strong" for row in rows),
        "weak": sum(row["geometry"] == "weak" for row in rows),
        "limitations": [
            "FLANN checks=128 is an approximate nearest-neighbour search, not exact all-pairs distance.",
            "Only the horizontal flip is indexed explicitly. Other rotations rely on SIFT orientation assignment.",
            "A shared region smaller than the 400-feature cap can still be missed.",
            "All-pairs brute-force matching of 492 by 1,483 images was not run because it is not practical at this size.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("candidates", "strong", "weak", "low_keypoint_validation_images")}, indent=2))


if __name__ == "__main__":
    main()
