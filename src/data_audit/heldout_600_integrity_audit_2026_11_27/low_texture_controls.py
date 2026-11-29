"""Independent low-texture and EXIF controls on permitted images only.

Thresholds are not fitted to paper281.jpg. That file is one probe among others.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from PIL import Image

from .controls import make_variants
from .detect import compare_images, gray_for_sift, open_rgb, pixel_sha256, sift_describe
from .io_util import atomic_write_json, refuse_held_out
from .protocol import (
    HELD_OUT_MARKERS,
    INDEPENDENT_CONTROLS_DIR,
    PROJECT_ROOT,
)
from .universe import build_universe


KNOWN_READINESS_MISS = "data/trashNet-dataset/paper/paper281.jpg"


def _assert_permitted(path: str) -> None:
    refuse_held_out(PROJECT_ROOT / path)
    text = path.lower()
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Held-out marker in control path: {path}")


def _keypoints(path: str) -> int:
    rgb = open_rgb(PROJECT_ROOT / path, False)
    gray = gray_for_sift(rgb)
    _, _, nfeat = sift_describe(gray)
    return int(nfeat)


def select_low_texture_probes(members: list[dict], seed: int = 20261128) -> list[dict]:
    rng = random.Random(seed)
    pool = [
        row for row in members
        if row["dataset"] == "TrashNet_train"
        and row["class_name"] in {"paper", "cardboard", "plastic"}
    ]
    rng.shuffle(pool)
    selected = []
    seen = set()
    if any(row["path"] == KNOWN_READINESS_MISS for row in pool):
        known = next(row for row in pool if row["path"] == KNOWN_READINESS_MISS)
        selected.append(known)
        seen.add(known["path"])
    for row in pool:
        if row["path"] in seen:
            continue
        nfeat = _keypoints(row["path"])
        if nfeat < 20:
            selected.append({**row, "measured_keypoints": nfeat})
            seen.add(row["path"])
        if len(selected) >= 8:
            break
    if len(selected) < 6:
        for row in pool:
            if row["path"] in seen:
                continue
            selected.append({**row, "measured_keypoints": _keypoints(row["path"])})
            if len(selected) >= 8:
                break
    for row in selected:
        _assert_permitted(row["path"])
    return selected


def select_negative_partners(members: list[dict], probes: list[dict], seed: int = 20261128) -> list[dict]:
    rng = random.Random(seed)
    used = {row["path"] for row in probes}
    pool = [
        row for row in members
        if row["path"] not in used
        and row["dataset"] in {"TrashNet_train", "Garbage_v2", "Household"}
    ]
    partners = rng.sample(pool, 8)
    for row in partners:
        _assert_permitted(row["path"])
    return partners


def run_low_texture_positives(probes: list[dict]) -> dict:
    variants = ("identity_jpeg85", "center_crop80", "center_crop60_resized", "resize50_jpeg30", "hflip")
    by_variant = {name: {"n": 0, "found_by_any": 0, "found_low_texture": 0, "found_by_sift": 0, "missed": []}
                  for name in variants}
    details = []
    for probe in probes:
        original = open_rgb(PROJECT_ROOT / probe["path"], False)
        made = make_variants(original)
        for name in variants:
            hit = compare_images(made[name], original)
            stats = by_variant[name]
            stats["n"] += 1
            stats["found_by_any"] += int(hit["found_by_any"])
            stats["found_low_texture"] += int(hit["found_low_texture"])
            stats["found_by_sift"] += int(hit["found_by_sift"])
            if not hit["found_by_any"]:
                stats["missed"].append(probe["path"])
            details.append({
                "probe": probe["path"],
                "class_name": probe["class_name"],
                "variant": name,
                "is_paper281": probe["path"] == KNOWN_READINESS_MISS,
                "min_hash": hit["min_hash"],
                "zncc": hit["zncc"],
                "sift_inliers": hit["sift_inliers"],
                "crop_ncc": hit["crop_ncc"],
                "global48": hit["global48"],
                "keypoints": hit["query_keypoints"],
                "found_low_texture": hit["found_low_texture"],
                "found_by_any": hit["found_by_any"],
            })
    return {"by_variant": by_variant, "details": details}


def _negative_summary(scores: list[dict]) -> dict:
    return {
        "n_pairs": len(scores),
        "found_by_any": sum(int(row["found_by_any"]) for row in scores),
        "sift_weak_or_strong": sum(int(row["sift_band"] in {"weak", "strong"}) for row in scores),
        "sift_max": max((row["sift_inliers"] for row in scores), default=0),
        "crop_ncc_max": max((row["crop_ncc"] for row in scores), default=0.0),
        "found_low_texture_review_cue": sum(int(row["found_low_texture"]) for row in scores),
        "crop_geom_cue": sum(int(row["crop_geom"]) for row in scores),
        "hash_confirm_screen": sum(int(row["hash_band"] == "confirm_screen") for row in scores),
        "note": (
            "found_by_any includes low-texture NCC review cues. Those pairs are exported "
            "for visual review and are not treated as confirmed identity."
        ),
    }


def run_low_texture_negatives(probes: list[dict], partners: list[dict]) -> dict:
    crop_scores = []
    identity_scores = []
    for probe in probes:
        a = open_rgb(PROJECT_ROOT / probe["path"], False)
        crop = make_variants(a)["center_crop60_resized"]
        for partner in partners:
            if partner["path"] == probe["path"]:
                continue
            b = open_rgb(PROJECT_ROOT / partner["path"], False)
            crop_scores.append(compare_images(crop, b))
            identity_scores.append(compare_images(a, b))
    return {
        "crop60_versus_unrelated": _negative_summary(crop_scores),
        "identity_versus_unrelated": _negative_summary(identity_scores),
    }


def run_exif_orientation_controls(members: list[dict], n: int = 80, seed: int = 20261128) -> dict:
    rng = random.Random(seed)
    sources = [row for row in members if row["dataset"] == "TACO_exif_sources"]
    sample = rng.sample(sources, min(n, len(sources)))
    changed = 0
    tagged = 0
    rows = []
    for row in sample:
        _assert_permitted(row["path"])
        with Image.open(PROJECT_ROOT / row["path"]) as image:
            orientation = int(image.getexif().get(274, 1) or 1)
        raw = open_rgb(PROJECT_ROOT / row["path"], False)
        display = open_rgb(PROJECT_ROOT / row["path"], True)
        raw_sha = pixel_sha256(raw)
        display_sha = pixel_sha256(display)
        differs = raw_sha != display_sha
        changed += int(differs)
        tagged += int(orientation not in (0, 1))
        rows.append({
            "path": row["path"],
            "exif_orientation": orientation,
            "raw_size": list(raw.size),
            "display_size": list(display.size),
            "pixel_sha_differs": differs,
        })
    train_like = rng.sample(
        [row for row in members if row["dataset"] in {"TrashNet_train", "Garbage_v2", "Household"}],
        8,
    )
    train_rows = []
    for row in train_like:
        _assert_permitted(row["path"])
        raw = open_rgb(PROJECT_ROOT / row["path"], False)
        display = open_rgb(PROJECT_ROOT / row["path"], True)
        train_rows.append({
            "path": row["path"],
            "dataset": row["dataset"],
            "pixel_sha_differs": pixel_sha256(raw) != pixel_sha256(display),
        })
    return {
        "policy": {
            "training_and_historical_hashes": "raw pixels, no EXIF transpose",
            "taco_sources": "ImageOps.exif_transpose for crop geometry",
            "dihedral_hashes": "8 orientations on raw pixels",
        },
        "taco_sources_sampled": len(sample),
        "taco_sources_exif_orientation_not_1": tagged,
        "taco_sources_display_differs_from_raw": changed,
        "training_files_sampled": len(train_rows),
        "training_files_display_differs_from_raw": sum(int(row["pixel_sha_differs"]) for row in train_rows),
        "taco_rows": rows,
        "training_rows": train_rows,
    }


def run_independent_controls() -> dict:
    universe = build_universe()
    members = universe["members"]
    probes = select_low_texture_probes(members)
    partners = select_negative_partners(members, probes)
    positives = run_low_texture_positives(probes)
    negatives = run_low_texture_negatives(probes, partners)
    exif = run_exif_orientation_controls(members)
    paper281 = [
        row for row in positives["details"]
        if row["is_paper281"] and row["variant"] == "center_crop60_resized"
    ]
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "held_out_accessed": False,
        "classifier_loaded": False,
        "seed": 20261128,
        "thresholds_fitted_only_to_paper281": False,
        "probes": [row["path"] for row in probes],
        "paper281_included_as_one_probe": any(row["path"] == KNOWN_READINESS_MISS for row in probes),
        "paper281_center_crop60_resized": paper281[0] if paper281 else None,
        "positives": {
            name: {k: v for k, v in stats.items() if k != "missed"} | {"missed": stats["missed"]}
            for name, stats in positives["by_variant"].items()
        },
        "positive_details": positives["details"],
        "negatives": negatives,
        "exif": {k: v for k, v in exif.items() if k not in {"taco_rows", "training_rows"}},
        "exif_taco_changed_fraction": (
            exif["taco_sources_display_differs_from_raw"] / max(exif["taco_sources_sampled"], 1)
        ),
    }
    INDEPENDENT_CONTROLS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(INDEPENDENT_CONTROLS_DIR / "independent_controls.json", payload)
    atomic_write_json(INDEPENDENT_CONTROLS_DIR / "exif_rows.json", {
        "taco_rows": exif["taco_rows"],
        "training_rows": exif["training_rows"],
    })
    return payload


def main() -> None:
    import json
    print(json.dumps(run_independent_controls(), indent=2, default=str))


if __name__ == "__main__":
    main()
