"""Region-level comparison of five low-texture validation images with TACO sources.

SIFT produced too few keypoints on these five frozen validation images. This
search uses normalized cross-correlation of the whole frame and multi-scale
template matching. It does not open the 600-image set or edit a manifest.
A low score is not proof that the photographs are independent.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)
OUT = ROOT / (
    "results/retraining_2026/audit/"
    "low_texture_validation_ncc_2026_11_26"
)
QUERIES = (
    "data/trashNet-dataset/cardboard/cardboard110.jpg",
    "data/trashNet-dataset/paper/paper294.jpg",
    "data/trashNet-dataset/plastic/plastic2.jpg",
    "data/trashNet-dataset/plastic/plastic59.jpg",
    "data/trashNet-dataset/plastic/plastic150.jpg",
)
SOURCE_MAX = 192
GLOBAL_SIDE = 48
SCALES = (0.30, 0.45, 0.60, 0.75, 0.90)
REVIEW_TEMPLATE = 0.72
REVIEW_GLOBAL = 0.75
STRONG_TEMPLATE = 0.85
STRONG_GLOBAL = 0.90


def guard(path: str) -> None:
    if "real_test_dataset" in path:
        raise SystemExit(f"Refusing held-out path: {path}")


def gray(path: str, apply_exif: bool) -> np.ndarray:
    guard(path)
    with Image.open(ROOT / path) as image:
        image.load()
        current = ImageOps.exif_transpose(image) if apply_exif else image
        return np.asarray(current.convert("L"))


def limit(array: np.ndarray, max_side: int) -> np.ndarray:
    scale = max_side / max(array.shape)
    if scale >= 1:
        return array
    return cv2.resize(
        array,
        (max(8, int(array.shape[1] * scale)), max(8, int(array.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def orientations(array: np.ndarray):
    names = (
        "identity",
        "rot90",
        "rot180",
        "rot270",
        "flip_lr",
        "flip_tb",
        "transpose",
        "transverse",
    )
    views = (
        array,
        np.rot90(array, 1),
        np.rot90(array, 2),
        np.rot90(array, 3),
        np.ascontiguousarray(array[:, ::-1]),
        np.ascontiguousarray(array[::-1, :]),
        np.ascontiguousarray(array.T),
        np.ascontiguousarray(np.rot90(array, 2).T),
    )
    return tuple(zip(names, views))


def zncc(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float32).ravel()
    b = right.astype(np.float32).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def template_peak(source: np.ndarray, query: np.ndarray) -> float:
    peak = -1.0
    for scale in SCALES:
        width = max(8, int(round(source.shape[1] * scale)))
        height = max(8, int(round(source.shape[0] * scale)))
        query_ratio = query.shape[1] / max(query.shape[0], 1)
        if width / max(height, 1) > query_ratio:
            width = max(8, int(round(height * query_ratio)))
        else:
            height = max(8, int(round(width / max(query_ratio, 1e-6))))
        if height >= source.shape[0] or width >= source.shape[1]:
            continue
        if height < 8 or width < 8:
            continue
        templ = cv2.resize(query, (width, height), interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(source, templ, cv2.TM_CCOEFF_NORMED)
        peak = max(peak, float(score.max()))
    return peak


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Output already exists: {OUT}")
    OUT.mkdir(parents=True)
    inventory = list(csv.DictReader((AUDIT / "inventory.csv").open(encoding="utf-8")))
    sources = [row for row in inventory if row["role"] == "source"]
    if len(sources) != 1483:
        raise SystemExit(f"Expected 1483 sources, found {len(sources)}")
    prepared = []
    for index, row in enumerate(sources):
        array = limit(gray(row["path"], True), SOURCE_MAX)
        small = cv2.resize(array, (GLOBAL_SIDE, GLOBAL_SIDE), interpolation=cv2.INTER_AREA)
        prepared.append((row["path"], row["image_id"], array, small))
        if (index + 1) % 400 == 0:
            print(f"sources {index + 1}", flush=True)
    rows = []
    summaries = []
    for query_path in QUERIES:
        original = gray(query_path, False)
        std = float(original.astype(np.float32).std())
        best = {
            "validation_path": query_path,
            "query_std": round(std, 4),
            "best_global_zncc": -1.0,
            "best_template_ncc": -1.0,
            "best_reverse_template_ncc": -1.0,
        }
        for name, view in orientations(original):
            small_query = cv2.resize(view, (GLOBAL_SIDE, GLOBAL_SIDE), interpolation=cv2.INTER_AREA)
            for source_path, image_id, source, source_small in prepared:
                global_score = zncc(small_query, source_small)
                forward = template_peak(source, view)
                reverse = template_peak(limit(view, SOURCE_MAX), source)
                if global_score > best["best_global_zncc"]:
                    best["best_global_zncc"] = global_score
                    best["best_global_source"] = source_path
                    best["best_global_image_id"] = image_id
                    best["best_global_orientation"] = name
                if forward > best["best_template_ncc"]:
                    best["best_template_ncc"] = forward
                    best["best_template_source"] = source_path
                    best["best_template_image_id"] = image_id
                    best["best_template_orientation"] = name
                if reverse > best["best_reverse_template_ncc"]:
                    best["best_reverse_template_ncc"] = reverse
                    best["best_reverse_source"] = source_path
                    best["best_reverse_image_id"] = image_id
                    best["best_reverse_orientation"] = name
                if (
                    global_score >= REVIEW_GLOBAL
                    or forward >= REVIEW_TEMPLATE
                    or reverse >= REVIEW_TEMPLATE
                ):
                    rows.append({
                        "validation_path": query_path,
                        "source_path": source_path,
                        "source_image_id": image_id,
                        "orientation": name,
                        "global_zncc_48": round(global_score, 6),
                        "template_ncc": round(forward, 6),
                        "reverse_template_ncc": round(reverse, 6),
                        "band": (
                            "strong"
                            if global_score >= STRONG_GLOBAL or forward >= STRONG_TEMPLATE or reverse >= STRONG_TEMPLATE
                            else "review"
                        ),
                    })
        summaries.append({key: (round(value, 6) if isinstance(value, float) else value) for key, value in best.items()})
        print(query_path, summaries[-1]["best_template_ncc"], summaries[-1]["best_global_zncc"], flush=True)
    with (OUT / "review_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "validation_path", "source_path", "source_image_id", "orientation",
            "global_zncc_48", "template_ncc", "reverse_template_ncc", "band",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "validation_images": list(QUERIES),
        "taco_sources": 1483,
        "source_preparation": "EXIF display orientation, grayscale, longest side 192",
        "orientations": 8,
        "scales": list(SCALES),
        "global_zncc": "both frames resized to 48x48",
        "template": "TM_CCOEFF_NORMED, query inside source and source inside query",
        "review_template": REVIEW_TEMPLATE,
        "review_global": REVIEW_GLOBAL,
        "strong_template": STRONG_TEMPLATE,
        "strong_global": STRONG_GLOBAL,
        "review_pairs": len(rows),
        "strong_pairs": sum(row["band"] == "strong" for row in rows),
        "per_image": summaries,
        "not_proof_of_independence": True,
        "false_negative_risks": [
            "A crop smaller than 30 percent of the source frame is below the smallest scale.",
            "Perspective and non-uniform warps are not modeled.",
            "Downsampling to 192 pixels can hide a faint shared detail.",
            "A nearly uniform image can correlate with other uniform regions without being the same photograph.",
            "A score below the review threshold is absence of evidence at this resolution, not proof of independence.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("NCC_DONE", len(rows), summary["strong_pairs"])


if __name__ == "__main__":
    main()
