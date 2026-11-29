"""Synthetic controls on permitted non-held-out images only."""

from __future__ import annotations

import io
import random

from PIL import Image, ImageEnhance

from .detect import compare_images, open_rgb
from .protocol import PROJECT_ROOT, SIFT_STRONG, SIFT_WEAK
from .universe import build_universe

VARIANTS = (
    "identity_jpeg85",
    "resize50_jpeg30",
    "center_crop80",
    "center_crop60_resized",
    "hflip",
    "rotate90",
    "brightness_contrast",
    "squash224_jpeg85",
)


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def make_variants(image: Image.Image) -> dict[str, Image.Image]:
    width, height = image.size
    crop80 = (
        int(width * 0.10),
        int(height * 0.10),
        int(width * 0.90),
        int(height * 0.90),
    )
    crop60 = (
        int(width * 0.20),
        int(height * 0.20),
        int(width * 0.80),
        int(height * 0.80),
    )
    bright = ImageEnhance.Color(
        ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(1.3)).enhance(0.8)
    ).enhance(1.2)
    return {
        "identity_jpeg85": jpeg(image, 85),
        "resize50_jpeg30": jpeg(
            image.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.BILINEAR),
            30,
        ),
        "center_crop80": image.crop(crop80),
        "center_crop60_resized": image.crop(crop60).resize((width, height), Image.Resampling.BILINEAR),
        "hflip": image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "rotate90": image.transpose(Image.Transpose.ROTATE_90),
        "brightness_contrast": bright,
        "squash224_jpeg85": jpeg(image.resize((224, 224), Image.Resampling.BILINEAR), 85),
    }


def _pick(members: list[dict], dataset: str, count: int, rng: random.Random) -> list[dict]:
    pool = [row for row in members if row["dataset"] == dataset]
    if len(pool) < count:
        raise RuntimeError(f"Not enough {dataset} images for controls")
    return rng.sample(pool, count)


def select_control_images(universe: dict | None = None, seed: int = 20261127) -> dict:
    universe = universe or build_universe()
    members = universe["members"]
    rng = random.Random(seed)
    probes = (
        _pick(members, "TrashNet_train", 6, rng)
        + _pick(members, "TACO_crops", 4, rng)
        + _pick(members, "Household", 3, rng)
        + _pick(members, "Garbage_v2", 3, rng)
        + _pick(members, "RealWaste", 2, rng)
    )
    used = {row["path"] for row in probes}
    distractors = [
        row for row in members
        if row["path"] not in used and row["dataset"] != "TACO_exif_sources"
    ]
    distractors = rng.sample(distractors, 80)
    sources = [row for row in members if row["dataset"] == "TACO_exif_sources"]
    crop_with_parent = [
        row for row in members
        if row["dataset"] == "TACO_crops" and row["path"] not in used
    ]
    crop_probes = rng.sample(crop_with_parent, 6)
    return {
        "probes": probes,
        "distractors": distractors,
        "crop_probes": crop_probes,
        "taco_sources": sources,
        "seed": seed,
    }


def run_positive_controls(selection: dict | None = None) -> dict:
    selection = selection or select_control_images()
    by_variant = {name: {"n": 0, "found_by_hash": 0, "found_by_sift": 0, "found_by_crop": 0,
                         "found_without_hash_gate": 0, "found_by_any": 0, "missed": []}
                  for name in VARIANTS}
    details = []
    for probe in selection["probes"]:
        original = open_rgb(PROJECT_ROOT / probe["path"], probe["apply_exif"])
        variants = make_variants(original)
        for name, image in variants.items():
            hit = compare_images(image, original)
            stats = by_variant[name]
            stats["n"] += 1
            stats["found_by_hash"] += int(hit["found_by_hash"])
            stats["found_by_sift"] += int(hit["found_by_sift"])
            stats["found_by_crop"] += int(hit["found_by_crop"])
            stats["found_without_hash_gate"] += int(hit["found_without_hash_gate"])
            stats["found_by_any"] += int(hit["found_by_any"])
            if not hit["found_by_any"]:
                stats["missed"].append(probe["path"])
            details.append({
                "probe": probe["path"],
                "dataset": probe["dataset"],
                "variant": name,
                "true_pair": {k: hit[k] for k in (
                    "min_hash", "zncc", "hash_band", "sift_inliers", "sift_band",
                    "crop_ncc", "found_by_hash", "found_by_sift", "found_by_crop",
                    "found_without_hash_gate", "found_by_any", "low_texture",
                )},
            })
    overall_n = sum(item["n"] for item in by_variant.values())
    overall_found = sum(item["found_by_any"] for item in by_variant.values())
    return {
        "n_probes": len(selection["probes"]),
        "n_variants": len(VARIANTS),
        "n_positive_pairs": overall_n,
        "found_by_any": overall_found,
        "missed": overall_n - overall_found,
        "by_variant": by_variant,
        "hash_gate_alone_misses_crops": {
            "center_crop80_hash": by_variant["center_crop80"]["found_by_hash"],
            "center_crop80_no_hash_gate": by_variant["center_crop80"]["found_without_hash_gate"],
            "center_crop60_hash": by_variant["center_crop60_resized"]["found_by_hash"],
            "center_crop60_no_hash_gate": by_variant["center_crop60_resized"]["found_without_hash_gate"],
        },
        "details": details,
    }


def run_crop_source_controls(selection: dict | None = None) -> dict:
    from .universe import read_csv
    from .protocol import TACO_CROP_MANIFEST, TACO_INCLUDED

    selection = selection or select_control_images()
    included = {row["source_path"]: row for row in read_csv(TACO_INCLUDED)}
    crops = read_csv(TACO_CROP_MANIFEST)
    by_review = {row["review_id"]: row for row in crops}
    results = []
    hits = 0
    for crop in selection["crop_probes"]:
        meta = included.get(crop["path"])
        if meta is None:
            continue
        parent = by_review[meta["review_id"]]["source_path"]
        crop_im = open_rgb(PROJECT_ROOT / crop["path"], False)
        parent_im = open_rgb(PROJECT_ROOT / parent, True)
        others = [row for row in selection["taco_sources"] if row["path"] != parent][:12]
        true = compare_images(crop_im, parent_im)
        false_max = 0
        for other in others:
            other_im = open_rgb(PROJECT_ROOT / other["path"], True)
            score = compare_images(crop_im, other_im)["sift_inliers"]
            false_max = max(false_max, score)
        found = true["found_by_any"]
        hits += int(found)
        results.append({
            "crop": crop["path"],
            "source": parent,
            "sift_inliers": true["sift_inliers"],
            "crop_ncc": true["crop_ncc"],
            "found_by_hash": true["found_by_hash"],
            "found_without_hash_gate": true["found_without_hash_gate"],
            "found": found,
            "max_unrelated_source_inliers": false_max,
        })
    return {
        "n": len(results),
        "found": hits,
        "missed": len(results) - hits,
        "rows": results,
    }


def run_negative_controls(n_pairs: int = 400, seed: int = 20261127) -> dict:
    universe = build_universe()
    members = [
        row for row in universe["members"]
        if row["dataset"] in {"TrashNet_train", "TACO_crops", "Household", "Garbage_v2", "RealWaste"}
    ]
    rng = random.Random(seed)
    scores = []
    hash_fp = 0
    sift_weak = 0
    sift_strong = 0
    crop_fp = 0
    attempts = 0
    while len(scores) < n_pairs and attempts < n_pairs * 20:
        attempts += 1
        left, right = rng.sample(members, 2)
        if left["path"] == right["path"]:
            continue
        if left["class_name"] == right["class_name"] and left["dataset"] == right["dataset"]:
            continue
        a = open_rgb(PROJECT_ROOT / left["path"], False)
        b = open_rgb(PROJECT_ROOT / right["path"], False)
        result = compare_images(a, b)
        scores.append(result["sift_inliers"])
        hash_fp += int(result["hash_band"] == "confirm_screen")
        sift_weak += int(result["sift_inliers"] >= SIFT_WEAK)
        sift_strong += int(result["sift_inliers"] >= SIFT_STRONG)
        crop_fp += int(result["crop_hit"] and result["sift_inliers"] < SIFT_WEAK)
    scores.sort()
    if not scores:
        raise RuntimeError("Negative control produced no pairs")
    def pct(p):
        return scores[min(len(scores) - 1, int(round((p / 100) * (len(scores) - 1))))]
    return {
        "n_pairs_requested": n_pairs,
        "n_pairs": len(scores),
        "sift_mean": float(sum(scores) / len(scores)),
        "sift_p95": pct(95),
        "sift_p99": pct(99),
        "sift_max": max(scores),
        "n_ge_weak": sift_weak,
        "n_ge_strong": sift_strong,
        "hash_confirm_screen_false_positives": hash_fp,
        "crop_ncc_false_positives_without_sift": crop_fp,
    }


def run_all_controls() -> dict:
    selection = select_control_images()
    positive = run_positive_controls(selection)
    crop_source = run_crop_source_controls(selection)
    negative = run_negative_controls()
    return {
        "held_out_600_accessed": False,
        "classifier_loaded": False,
        "positive": positive,
        "crop_source": crop_source,
        "negative": negative,
        "hash_gated_retrieval_exclusive": False,
        "control_probe_count": len(selection["probes"]),
    }
