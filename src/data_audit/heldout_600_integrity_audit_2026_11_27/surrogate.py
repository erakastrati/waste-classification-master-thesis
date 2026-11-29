"""End-to-end surrogate audit on permitted images only. Never resolves to the 600."""

from __future__ import annotations

import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

from .controls import make_variants
from .detect import gray_for_sift, hamming_vs_gallery, open_rgb, sift_describe, zncc_vs_gallery
from .features import extract_one
from .io_util import atomic_write_json, refuse_held_out, rss_mb
from .pipeline import run_pipeline
from .protocol import (
    HELD_OUT_MARKERS,
    HELD_OUT_ROOT,
    PROJECT_ROOT,
    SURROGATE_DIR,
    TACO_CROP_MANIFEST,
    TACO_INCLUDED,
    WORKERS,
)
from .universe import build_universe, read_csv


def _member(path: str, dataset: str, class_name: str, apply_exif: bool = False, layer: str = "training_pixels") -> dict:
    refuse_held_out(PROJECT_ROOT / path)
    text = path.lower()
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Surrogate path leaked held-out marker: {path}")
    if HELD_OUT_ROOT in path:
        raise RuntimeError("Surrogate resolved to the held-out directory")
    return {
        "path": path,
        "dataset": dataset,
        "class_name": class_name,
        "apply_exif": apply_exif,
        "layer": layer,
        "file_sha256": None,
    }


def _dedupe(rows: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for row in rows:
        key = (row["path"], row["class_name"], row["dataset"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def build_surrogate(seed: int = 20261127) -> dict:
    universe = build_universe()
    members = universe["members"]
    rng = random.Random(seed)
    by_ds = {}
    for row in members:
        by_ds.setdefault(row["dataset"], []).append(row)
    trash = rng.sample(by_ds["TrashNet_train"], 8)
    household = rng.sample(by_ds["Household"], 4)
    garbage = rng.sample(by_ds["Garbage_v2"], 4)
    realwaste = rng.sample(by_ds["RealWaste"], 3)
    taco_crops = rng.sample(by_ds["TACO_crops"], 4)
    used_paths = {row["path"] for row in trash + household + garbage + realwaste + taco_crops}
    distractors = rng.sample(
        [row for row in members if row["dataset"] != "TACO_exif_sources" and row["path"] not in used_paths],
        8,
    )
    included = {row["source_path"]: row for row in read_csv(TACO_INCLUDED)}
    crops_meta = {row["review_id"]: row for row in read_csv(TACO_CROP_MANIFEST)}
    taco_pairs = []
    for crop in taco_crops:
        meta = included[crop["path"]]
        parent = crops_meta[meta["review_id"]]["source_path"]
        taco_pairs.append((crop, parent))

    gallery = []
    for row in trash + household + garbage + realwaste + distractors:
        gallery.append(_member(row["path"], row["dataset"], row["class_name"], False, row["layer"]))
    for crop, parent in taco_pairs:
        gallery.append(_member(crop["path"], "TACO_crops", crop["class_name"], False))
        gallery.append(_member(parent, "TACO_exif_sources", "", True, "source_only"))
    cross_src = trash[0]
    wrong_class = "plastic" if cross_src["class_name"] != "plastic" else "glass"
    gallery.append(_member(cross_src["path"], "TrashNet_train", wrong_class, False))

    query_dir = SURROGATE_DIR / "synthetic_queries"
    if query_dir.exists():
        shutil.rmtree(query_dir)
    query_dir.mkdir(parents=True, exist_ok=True)

    queries = []
    expected = []

    def add_query(path: str, dataset: str, class_name: str, kind: str, partner: str) -> None:
        queries.append(_member(path, dataset, class_name, False, "query"))
        expected.append({"query": path, "partner": partner, "kind": kind})

    add_query(trash[1]["path"], "TrashNet_train", trash[1]["class_name"], "exact", trash[1]["path"])
    add_query(cross_src["path"], "TrashNet_train", cross_src["class_name"], "cross_class", cross_src["path"])

    variants_needed = [
        (trash[2], "resize50_jpeg30", "resized"),
        (trash[3], "hflip", "hflip"),
        (trash[4], "rotate90", "rotate90"),
        (trash[5], "center_crop80", "crop80"),
        (household[0], "center_crop60_resized", "crop60"),
        (garbage[0], "brightness_contrast", "reencode"),
        (realwaste[0], "squash224_jpeg85", "resized"),
    ]
    for source, variant, kind in variants_needed:
        rgb = open_rgb(PROJECT_ROOT / source["path"], False)
        image = make_variants(rgb)[variant]
        out = query_dir / f"{kind}_{Path(source['path']).stem}.jpg"
        image.save(out, quality=85)
        rel = out.relative_to(PROJECT_ROOT).as_posix()
        add_query(rel, source["dataset"], source["class_name"], kind, source["path"])

    low_pool = [row for row in by_ds["TrashNet_train"] if row["class_name"] in {"paper", "cardboard", "plastic"}]
    rng.shuffle(low_pool)
    low_hits = []
    for row in low_pool[:40]:
        rgb = open_rgb(PROJECT_ROOT / row["path"], False)
        gray = gray_for_sift(rgb)
        _, _, nfeat = sift_describe(gray)
        if nfeat < 12:
            low_hits.append(row)
        if len(low_hits) == 2:
            break
    if len(low_hits) < 2:
        low_hits = low_pool[:2]
    for index, source in enumerate(low_hits):
        rgb = open_rgb(PROJECT_ROOT / source["path"], False)
        image = make_variants(rgb)["center_crop60_resized"]
        out = query_dir / f"lowtex_{index}_{Path(source['path']).stem}.jpg"
        image.save(out, quality=85)
        rel = out.relative_to(PROJECT_ROOT).as_posix()
        add_query(rel, source["dataset"], source["class_name"], "low_texture_crop60", source["path"])
        gallery.append(_member(source["path"], source["dataset"], source["class_name"], False))

    gallery_paths = {row["path"] for row in gallery}
    unrelated_pool = [row for row in by_ds["Garbage_v2"] if row["path"] not in gallery_paths]
    unrelated = rng.sample(unrelated_pool, 3)
    for row in unrelated:
        add_query(row["path"], "Garbage_v2", row["class_name"], "unrelated", "")

    for crop, parent in taco_pairs[:2]:
        add_query(crop["path"], "TACO_crops", crop["class_name"], "taco_crop_to_source", parent)

    unique_gallery = _dedupe(gallery)
    for row in queries + unique_gallery:
        _member(row["path"], row["dataset"], row.get("class_name") or "", bool(row.get("apply_exif")), row.get("layer") or "")

    if SURROGATE_DIR.resolve() == (PROJECT_ROOT / HELD_OUT_ROOT).resolve():
        raise RuntimeError("Surrogate output directory equals the held-out directory")

    return {
        "queries": queries,
        "gallery": unique_gallery,
        "expected": expected,
        "low_texture_sources": [row["path"] for row in low_hits],
    }


def benchmark_throughput(gallery_rows: list[dict], n: int = 12) -> dict:
    sample = gallery_rows[:n]
    t0 = time.time()
    extracted = [extract_one(row["path"], bool(row.get("apply_exif"))) for row in sample]
    extract_s = time.time() - t0
    phash = np.stack([row["phash"] for row in extracted])
    thumbs = np.stack([row["thumbs"] for row in extracted])
    t2 = time.time()
    pairs = 0
    from .detect import sift_inliers
    for i in range(min(6, len(extracted))):
        for j in range(min(6, len(extracted))):
            sift_inliers(
                extracted[i]["points"], extracted[i]["desc"],
                extracted[j]["points"], extracted[j]["desc"],
            )
            pairs += 1
    sift_s = time.time() - t2
    extract_per_s = len(extracted) / max(extract_s, 1e-6)
    sift_per_s = pairs / max(sift_s, 1e-6)
    n_gallery = 22100
    n_query = 600
    taco_n = 3652 + 1483
    extract_images = n_query + n_gallery
    extract_hours = extract_images / max(extract_per_s * min(WORKERS, 4) * 0.7, 1e-6) / 3600
    repeat = max(1, 2000 // len(extracted))
    ph_big = np.repeat(phash, repeat, axis=0)[:2000]
    th_big = np.repeat(thumbs, repeat, axis=0)[:2000]
    t1b = time.time()
    hamming_vs_gallery(ph_big[0], ph_big)
    zncc_vs_gallery(th_big[0, 0], th_big)
    hash_one_query_s = time.time() - t1b
    hash_per_s = len(ph_big) / max(hash_one_query_s, 1e-6)
    hash_hours = (n_query * n_gallery) / max(hash_per_s, 1) / 3600
    taco_hours = (n_query * taco_n) / max(sift_per_s * min(WORKERS, 4) * 0.7, 1e-6) / 3600
    other_candidate_pairs = n_query * (MEAN_DESC_TOPK_SAFE + 200)
    other_hours = other_candidate_pairs / max(sift_per_s * min(WORKERS, 4) * 0.7, 1e-6) / 3600
    return {
        "n_extracted": len(extracted),
        "rss_mb": rss_mb(),
        "extract_images_per_s_serial": extract_per_s,
        "vectorized_hash_zncc_pairs_per_s": hash_per_s,
        "sift_pairs_per_s_serial": sift_per_s,
        "workers": min(WORKERS, 4),
        "estimated_hours": {
            "extract_600_plus_22100_4_workers": round(extract_hours, 2),
            "exhaustive_hash_zncc_600x22100": round(hash_hours, 3),
            "exhaustive_taco_sift_4_workers": round(taco_hours, 2),
            "candidate_sift_mean_desc_topk_plus_hash_union": round(other_hours, 2),
            "total_pipeline": round(extract_hours + hash_hours + taco_hours + other_hours, 2),
        },
        "note": (
            "Estimates from measured surrogate throughput, not assumed constants. "
            "TACO SIFT is exhaustive; remaining geometry is candidate-based."
        ),
    }


MEAN_DESC_TOPK_SAFE = 50


def expected_hits(expected: list[dict], report_dir: Path) -> dict:
    with (report_dir / "adjudication.csv").open(newline="", encoding="utf-8") as handle:
        adjudication = list(csv.DictReader(handle))
    found = []
    missed = []
    for item in expected:
        if item["kind"] == "unrelated":
            continue
        partner = item["partner"]
        query = item["query"]
        hit = [
            row for row in adjudication
            if row["query_path"] == query and row["gallery_path"] == partner
        ]
        if hit:
            found.append({
                **item,
                "sift_band": hit[0].get("sift_band"),
                "overlap_kind": hit[0].get("overlap_kind"),
                "cross_class": hit[0].get("cross_class"),
            })
        else:
            missed.append(item)
    unrelated_fp = [
        row for row in adjudication
        if any(item["query"] == row["query_path"] and item["kind"] == "unrelated" for item in expected)
        and row.get("sift_band") == "strong"
    ]
    return {
        "expected_positive": len([i for i in expected if i["kind"] != "unrelated"]),
        "found": len(found),
        "missed": missed,
        "unrelated_strong_sift_fp": len(unrelated_fp),
        "found_rows": found,
    }


def run_surrogate() -> dict:
    if SURROGATE_DIR.exists():
        shutil.rmtree(SURROGATE_DIR)
    SURROGATE_DIR.mkdir(parents=True)
    built = build_surrogate()
    bench = benchmark_throughput(built["gallery"], n=min(12, len(built["gallery"])))
    atomic_write_json(SURROGATE_DIR / "benchmarks.json", bench)
    run_pipeline(built["queries"], built["gallery"], SURROGATE_DIR, allow_held_out=False, resume=True)
    status = json.loads((SURROGATE_DIR / "stage_status.json").read_text())
    status["completed"] = [s for s in status["completed"] if s not in {"export", "report"}]
    (SURROGATE_DIR / "stage_status.json").write_text(json.dumps(status, indent=2) + "\n")
    (SURROGATE_DIR / "report.json").unlink(missing_ok=True)
    (SURROGATE_DIR / "report.md").unlink(missing_ok=True)
    run_pipeline(built["queries"], built["gallery"], SURROGATE_DIR, allow_held_out=False, resume=True)
    hits = expected_hits(built["expected"], SURROGATE_DIR)
    adjudication = (SURROGATE_DIR / "adjudication.csv").read_text()
    pending = adjudication.count("CONFIRMED_SAME_PHOTOGRAPH|DIFFERENT_PHOTOGRAPHS|UNCERTAIN")
    payload = {
        "held_out_root_used": False,
        "held_out_markers_in_queries": False,
        "output_dir": SURROGATE_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "n_queries": len(built["queries"]),
        "n_gallery": len(built["gallery"]),
        "resume_replayed_export_report": True,
        "progress_present": (SURROGATE_DIR / "progress.json").is_file(),
        "adjudication_present": (SURROGATE_DIR / "adjudication.csv").is_file(),
        "review_sheets_present": (SURROGATE_DIR / "review_sheets").is_dir(),
        "report_present": (SURROGATE_DIR / "report.json").is_file(),
        "report_md_present": (SURROGATE_DIR / "report.md").is_file(),
        "verdict_placeholders": pending,
        "low_texture_sources": built["low_texture_sources"],
        "hits": hits,
        "benchmarks": bench,
        "rss_mb": rss_mb(),
    }
    atomic_write_json(SURROGATE_DIR / "surrogate_summary.json", payload)
    return payload


def main() -> None:
    print(json.dumps(run_surrogate(), indent=2, default=str))


if __name__ == "__main__":
    main()
