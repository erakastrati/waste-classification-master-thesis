"""Resumable query-versus-gallery integrity pipeline. Held-out loading is gated."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .coverage import bind_universe
from .detect import multi_scale_ncc, open_rgb
from .features import extract_members, load_extracted
from .io_util import (
    assert_isolated_output,
    atomic_write_json,
    atomic_write_text,
    load_status,
    mark_complete,
    refuse_held_out,
    rss_mb,
    write_progress,
)
from .protocol import (
    EXECUTE_HELD_OUT_GLOB,
    FORBIDDEN_OUTPUTS,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ALWAYS_REFUSE,
    HELD_OUT_ROOT,
    MIN_CROP_CLAIM,
    PROJECT_ROOT,
    REMEDIATION_POLICY,
    REVIEW_GLOBAL,
    REVIEW_TEMPLATE,
    SIX_CLASSES,
    STAGES,
    STRONG_TEMPLATE,
    held_out_access_permitted,
)
from .retrieve import (
    COVERAGE_CONTRACT,
    exact_matches,
    geometry_pairs,
    perceptual_candidates,
)
from .universe import fill_missing_file_hashes


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _font(size: int):
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def guard_query_rows(rows: list[dict], allow_held_out: bool) -> None:
    if not allow_held_out:
        for row in rows:
            refuse_held_out(PROJECT_ROOT / row["path"])
        return
    from .execute import require_authorization

    require_authorization()
    if not held_out_access_permitted():
        raise RuntimeError("Held-out query access is not permitted")
    for row in rows:
        text = str(row["path"]).replace("\\", "/").lower()
        for marker in HELD_OUT_ALWAYS_REFUSE:
            if marker in text:
                raise RuntimeError(f"Refusing non-authorized held-out marker: {row['path']}")
        if HELD_OUT_ROOT not in text:
            raise RuntimeError(f"Authorized query is not under {HELD_OUT_ROOT}: {row['path']}")


def _resolve_class_dir(root: Path, class_name: str) -> Path:
    for prefix in ("", "✅"):
        candidate = root / f"{prefix}{class_name}"
        if candidate.is_dir():
            return candidate
    raise RuntimeError(f"No held-out class directory for {class_name} under {root}")


def load_held_out_queries() -> list[dict]:
    """List the 600 integrity-audit queries. Requires authorization and glob flag."""
    from .execute import require_authorization

    require_authorization()
    if EXECUTE_HELD_OUT_GLOB is not True or not held_out_access_permitted():
        raise RuntimeError(
            "Held-out globbing remains disabled. "
            f"Do not open {HELD_OUT_ROOT}."
        )
    root = PROJECT_ROOT / HELD_OUT_ROOT
    if not root.is_dir():
        raise RuntimeError(f"Held-out directory is missing: {root}")
    rows = []
    by_class = {}
    for class_name in SIX_CLASSES:
        class_dir = _resolve_class_dir(root, class_name)
        files = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        by_class[class_name] = len(files)
        if len(files) != 100:
            raise RuntimeError(
                f"Held-out class {class_name} has {len(files)} images, expected 100"
            )
        for path in files:
            rows.append({
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "dataset": "held_out_600",
                "class_name": class_name,
                "apply_exif": False,
                "layer": "held_out_query",
                "file_sha256": None,
            })
    if len(rows) != 600:
        raise RuntimeError(f"Held-out query count is {len(rows)}, expected 600")
    for row in rows:
        for marker in HELD_OUT_ALWAYS_REFUSE:
            if marker in row["path"]:
                raise RuntimeError(f"Held-out listing included a forbidden marker: {row['path']}")
    return rows


def bind_stage(gallery_rows: list[dict], output_dir: Path) -> dict:
    fill_missing_file_hashes(gallery_rows)
    coverage = bind_universe(gallery_rows)
    payload = {
        "method": coverage["method"],
        "bound": coverage["bound"],
        "unbound": coverage["unbound"],
        "by_dataset": coverage["by_dataset"],
        "methodological_gap": coverage["methodological_gap"],
        "exif_policy": {
            "training_decoder": "tf.image.decode_image / PIL pixels as stored (no EXIF transpose)",
            "historical_hashes": "raw pixels, no EXIF transpose",
            "taco_sources": "ImageOps.exif_transpose for crop geometry",
            "queries": "raw features versus training galleries; display features versus TACO sources",
            "dihedral_hashes": "8 orientations on raw pixels cover EXIF-like 90-degree rotations",
        },
    }
    atomic_write_json(output_dir / "bind.json", payload)
    return payload


def _letterbox(image: Image.Image, size: int = 360) -> Image.Image:
    image = image.convert("RGB")
    scale = min(size / image.width, size / image.height)
    fitted = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (size, size), (248, 248, 248))
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return canvas


def export_review_sheets(rows: list[dict], output_dir: Path, limit: int = 2000) -> list[str]:
    sheet_dir = output_dir / "review_sheets"
    sheet_dir.mkdir(exist_ok=True)
    written = []
    font = _font(16)
    for index, row in enumerate(rows[:limit]):
        left = open_rgb(
            PROJECT_ROOT / row["query_path"],
            False,
            allow_authorized_real_test=HELD_OUT_ROOT in row["query_path"],
        )
        apply = row.get("gallery_dataset") == "TACO_exif_sources"
        right = open_rgb(PROJECT_ROOT / row["gallery_path"], apply)
        panel = Image.new("RGB", (360 * 2 + 24, 360 + 88), (255, 255, 255))
        panel.paste(_letterbox(left), (8, 8))
        panel.paste(_letterbox(right), (376, 8))
        draw = ImageDraw.Draw(panel)
        caption = (
            f"{row.get('pair_id', index)}  {Path(row['query_path']).name}  vs  "
            f"{Path(row['gallery_path']).name}  {row.get('overlap_kind')}  "
            f"SIFT {row.get('sift_inliers')}  hash {row.get('min_hash')}  "
            f"ZNCC {row.get('zncc')}  verdict PENDING"
        )
        draw.text((8, 376), caption[:140], fill=(20, 20, 20), font=font)
        path = sheet_dir / f"{row.get('pair_id', f'P{index:03d}')}.jpg"
        panel.save(path, quality=90)
        written.append(path.relative_to(PROJECT_ROOT).as_posix())
    return written


def stage_export(queries: dict, gallery: dict, exact: list, perceptual: list, geometry: list, output_dir: Path) -> dict:
    by_pair = {}
    for row in exact:
        key = (row["query_index"], row["gallery_index"])
        item = dict(row)
        item["pair_id"] = f"Q{row['query_index']:03d}_G{row['gallery_index']:03d}"
        item["verdict"] = ""
        item["allowed_verdicts"] = "CONFIRMED_SAME_PHOTOGRAPH|DIFFERENT_PHOTOGRAPHS|UNCERTAIN"
        item["reviewer"] = ""
        by_pair[key] = item
    for row in geometry:
        key = (row["query_index"], row["gallery_index"])
        item = by_pair.get(key, {
            "query_index": row["query_index"],
            "gallery_index": row["gallery_index"],
            "query_path": row["query_path"],
            "gallery_path": row["gallery_path"],
            "query_class": row["query_class"],
            "gallery_class": row["gallery_class"],
            "gallery_dataset": row["gallery_dataset"],
            "overlap_kind": row["overlap_kind"],
            "cross_class": row["cross_class"],
        })
        item.update({k: row.get(k) for k in (
            "sift_inliers", "sift_band", "low_texture", "exhaustive_taco",
            "from_hash_or_zncc_or_mean_desc", "min_hash", "zncc", "reasons",
            "crop_ncc", "taco_crop_rescue", "global48",
        )})
        item["pair_id"] = f"Q{row['query_index']:03d}_G{row['gallery_index']:03d}"
        item["verdict"] = item.get("verdict", "")
        item["allowed_verdicts"] = "CONFIRMED_SAME_PHOTOGRAPH|DIFFERENT_PHOTOGRAPHS|UNCERTAIN"
        item["reviewer"] = ""
        needs_ncc = (
            row.get("sift_band") in {"strong", "weak"}
            or row.get("low_texture")
            or row.get("taco_crop_rescue")
            or str(row.get("exhaustive_taco")).lower() == "true"
        )
        if needs_ncc:
            q = open_rgb(
                PROJECT_ROOT / row["query_path"],
                False,
                allow_authorized_real_test=HELD_OUT_ROOT in str(row["query_path"]),
            )
            g = open_rgb(
                PROJECT_ROOT / row["gallery_path"],
                row.get("gallery_dataset") == "TACO_exif_sources",
            )
            ncc = multi_scale_ncc(q, g)
            item["crop_ncc"] = ncc["template"]
            item["global48"] = ncc["global48"]
            item["crop_cue"] = ncc["template"] >= MIN_CROP_CLAIM
            item["crop_geom"] = ncc["template"] >= STRONG_TEMPLATE
            item["low_texture_review"] = bool(row.get("low_texture")) and (
                ncc["global48"] >= REVIEW_GLOBAL or ncc["template"] >= REVIEW_TEMPLATE
            )
        by_pair[key] = item
    rows = sorted(by_pair.values(), key=lambda r: (r["query_index"], r["gallery_index"]))
    for row in rows:
        if row.get("reason") == "file_sha256" or row.get("reason") == "pixel_sha_raw":
            row["needs_visual"] = False
            row["auto_note"] = "exact identity; still listed; not a classifier score"
        else:
            row["needs_visual"] = True
    fields = [
        "pair_id", "query_path", "gallery_path", "query_class", "gallery_class",
        "gallery_dataset", "overlap_kind", "cross_class", "reason", "reasons",
        "min_hash", "zncc", "sift_inliers", "sift_band", "low_texture",
        "crop_ncc", "global48", "crop_cue", "crop_geom", "low_texture_review",
        "taco_crop_rescue", "exhaustive_taco", "needs_visual", "verdict", "allowed_verdicts",
        "reviewer", "notes",
    ]
    _write_csv(output_dir / "adjudication.csv", rows, fields)
    _write_csv(output_dir / "candidates.csv", rows, fields)
    review_rows = [row for row in rows if row.get("needs_visual")]
    sheets = export_review_sheets(review_rows, output_dir)
    atomic_write_json(output_dir / "export_summary.json", {
        "candidate_rows": len(rows),
        "visual_review_rows": len(review_rows),
        "review_sheets": sheets,
        "verdicts_pending": len(review_rows),
    })
    return {"candidate_rows": len(rows), "visual_review_rows": len(review_rows), "sheets": sheets}


def _markdown_report(report: dict) -> str:
    coverage = report["coverage_contract"]
    lines = [
        "# Held-out integrity audit report",
        "",
        f"- Created: {report['created_at']}",
        f"- Held-out authorized: {report['held_out_600_authorized']}",
        f"- Classifier evaluation: {report['classifier_evaluation']}",
        f"- Manifest frozen: {report['manifest_frozen']}",
        f"- Exact identity hits: {report['exact_hits']}",
        f"- Perceptual union pairs: {report['perceptual_stats'].get('union_pairs')}",
        f"- Geometry verified pairs: {report['geometry_stats'].get('verified_pairs')}",
        f"- SIFT strong: {report['geometry_stats'].get('strong')}",
        f"- SIFT weak: {report['geometry_stats'].get('weak')}",
        f"- Visual review rows: {report['export'].get('visual_review_rows')}",
        "",
        "## Coverage",
    ]
    for key, value in coverage.items():
        lines.append(f"- **{key}**: {value}")
    lines.extend([
        "",
        "## Remediation",
        "Training-pixel, validation-pixel, source-only, and inherited RealWaste overlap are distinguished.",
        "EXP-009 and EXP-010 inherit parent exposures. Strong SIFT is not confirmation.",
        "The audit does not delete test images, retrain, or select checkpoints.",
        "",
        "## Adjudication",
        report["adjudication"],
    ])
    return "\n".join(lines) + "\n"


def stage_report(output_dir: Path, bind: dict, exact: list, perc_stats: dict, geom_stats: dict, export: dict, benchmarks: dict) -> dict:
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "held_out_600_authorized": HELD_OUT_600_AUTHORIZED,
        "classifier_evaluation": False,
        "accuracy_f1_confidence_rankings": False,
        "manifest_frozen": False,
        "forbidden_overwrite": list(FORBIDDEN_OUTPUTS),
        "coverage_contract": COVERAGE_CONTRACT,
        "bind": bind,
        "exact_hits": len(exact),
        "perceptual_stats": perc_stats,
        "geometry_stats": geom_stats,
        "export": {k: export[k] for k in export if k != "sheets"},
        "remediation_policy": REMEDIATION_POLICY,
        "adjudication": "All non-exact candidates have empty verdicts for the thesis author.",
        "benchmarks": benchmarks,
        "rss_mb": rss_mb(),
        "findings": summarize_findings(output_dir),
    }
    atomic_write_json(output_dir / "report.json", report)
    atomic_write_text(output_dir / "report.md", _markdown_report(report))
    return report


def summarize_findings(output_dir: Path) -> dict:
    def _rows(name: str) -> list[dict]:
        path = output_dir / name
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    exact = _rows("exact_matches.csv")
    adjudication = _rows("adjudication.csv")
    geometry = _rows("geometry_hits.csv")

    def truthy(row, key):
        value = str(row.get(key) or "").lower()
        return value in {"true", "1", "yes"}

    exact_identities = [
        row for row in exact
        if row.get("reason") in {"file_sha256", "pixel_sha_raw", "pixel_sha_display"}
    ]
    visual = [row for row in adjudication if str(row.get("needs_visual")).lower() == "true"]
    transformed = [
        row for row in visual
        if row.get("sift_band") in {"strong", "weak"}
        or str(row.get("reasons") or "").find("hash_le12") >= 0
    ]
    return {
        "exact_identity_rows": len(exact_identities),
        "exact_by_overlap_kind": _count(exact_identities, "overlap_kind"),
        "exact_cross_class": sum(1 for row in exact_identities if truthy(row, "cross_class")),
        "visual_review_rows": len(visual),
        "sift_strong_candidates": sum(1 for row in geometry if row.get("sift_band") == "strong"),
        "sift_weak_candidates": sum(1 for row in geometry if row.get("sift_band") == "weak"),
        "transformed_copy_candidates": len(transformed),
        "cross_class_candidates": sum(1 for row in visual if truthy(row, "cross_class")),
        "low_texture_candidates": sum(1 for row in visual if truthy(row, "low_texture") or truthy(row, "low_texture_review")),
        "taco_source_only_candidates": sum(1 for row in visual if row.get("overlap_kind") == "source_only"),
        "validation_pixel_candidates": sum(1 for row in visual if row.get("overlap_kind") == "validation_pixels"),
        "inherited_training_pixel_candidates": sum(1 for row in visual if row.get("overlap_kind") == "inherited_training_pixels"),
        "training_pixel_candidates": sum(1 for row in visual if row.get("overlap_kind") == "training_pixels"),
        "auto_confirmed": 0,
        "confirmation_rule": "Exact file or pixel SHA-256 is identity. All other candidates remain PENDING visual adjudication.",
    }


def _count(rows: list[dict], key: str) -> dict:
    out = {}
    for row in rows:
        out[row.get(key) or "unknown"] = out.get(row.get(key) or "unknown", 0) + 1
    return out


def run_pipeline(
    query_rows: list[dict],
    gallery_rows: list[dict],
    output_dir: Path,
    *,
    allow_held_out: bool = False,
    resume: bool = True,
) -> dict:
    if allow_held_out:
        from .execute import require_authorization

        require_authorization()
        if not held_out_access_permitted():
            raise RuntimeError("Held-out execution is not permitted")
    assert_isolated_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_query_rows(query_rows, allow_held_out=allow_held_out)
    for row in gallery_rows:
        text = str(row.get("path") or "").replace("\\", "/").lower()
        if HELD_OUT_ROOT in text or any(marker in text for marker in HELD_OUT_ALWAYS_REFUSE):
            raise RuntimeError(f"Gallery path leaked held-out marker: {row.get('path')}")
        refuse_held_out(PROJECT_ROOT / row["path"])
    status = load_status(output_dir) if resume else {"completed": []}
    completed = set(status.get("completed") or [])
    atomic_write_json(output_dir / "queries.json", query_rows)
    atomic_write_json(output_dir / "gallery_index.json", [
        {k: row.get(k) for k in ("path", "dataset", "class_name", "layer", "apply_exif")}
        for row in gallery_rows
    ])
    atomic_write_json(output_dir / "memory.json", {"rss_mb_start": rss_mb()})

    if "bind" not in completed:
        write_progress(output_dir, "bind", 0, 1)
        bind = bind_stage(gallery_rows, output_dir)
        mark_complete(output_dir, "bind")
    else:
        bind = json.loads((output_dir / "bind.json").read_text())

    if "extract_gallery" not in completed:
        extract_members(gallery_rows, output_dir, "gallery")
        mark_complete(output_dir, "extract_gallery", {"gallery_n": len(gallery_rows)})
    gallery = load_extracted(output_dir, "gallery")

    if "extract_queries" not in completed:
        extract_members(query_rows, output_dir, "queries")
        mark_complete(output_dir, "extract_queries", {"query_n": len(query_rows)})
    queries = load_extracted(output_dir, "queries")

    if "exact" not in completed:
        exact = exact_matches(queries, gallery)
        _write_csv(
            output_dir / "exact_matches.csv",
            exact,
            ["query_index", "gallery_index", "query_path", "gallery_path", "query_class",
             "gallery_class", "gallery_dataset", "overlap_kind", "cross_class", "reason", "band"],
        )
        mark_complete(output_dir, "exact", {"exact_hits": len(exact)})
    else:
        with (output_dir / "exact_matches.csv").open(newline="", encoding="utf-8") as handle:
            exact = list(csv.DictReader(handle))
            for row in exact:
                row["query_index"] = int(row["query_index"])
                row["gallery_index"] = int(row["gallery_index"])
                row["cross_class"] = row["cross_class"] == "True"

    if "perceptual" not in completed:
        perceptual, perc_stats = perceptual_candidates(
            queries,
            gallery,
            progress=lambda done, total: write_progress(output_dir, "perceptual", done, total),
        )
        _write_csv(
            output_dir / "perceptual_candidates.csv",
            perceptual,
            ["query_index", "gallery_index", "query_path", "gallery_path", "query_class",
             "gallery_class", "gallery_dataset", "overlap_kind", "cross_class", "min_hash",
             "zncc", "mean_desc_cosine", "reasons", "same_class_filter"],
        )
        atomic_write_json(output_dir / "perceptual_stats.json", perc_stats)
        mark_complete(output_dir, "perceptual")
    else:
        with (output_dir / "perceptual_candidates.csv").open(newline="", encoding="utf-8") as handle:
            perceptual = list(csv.DictReader(handle))
            for row in perceptual:
                row["query_index"] = int(row["query_index"])
                row["gallery_index"] = int(row["gallery_index"])
        perc_stats = json.loads((output_dir / "perceptual_stats.json").read_text())

    if "geometry" not in completed:
        geometry, geom_stats = geometry_pairs(
            queries,
            gallery,
            perceptual,
            progress=lambda done, total: write_progress(output_dir, "geometry", done, total),
        )
        _write_csv(
            output_dir / "geometry_hits.csv",
            geometry,
            ["query_index", "gallery_index", "query_path", "gallery_path", "query_class",
             "gallery_class", "gallery_dataset", "overlap_kind", "cross_class",
             "exhaustive_taco", "from_hash_or_zncc_or_mean_desc", "min_hash", "zncc",
             "reasons", "sift_inliers", "sift_band", "query_keypoints", "gallery_keypoints",
             "low_texture", "crop_ncc", "taco_crop_rescue"],
        )
        atomic_write_json(output_dir / "geometry_stats.json", geom_stats)
        mark_complete(output_dir, "geometry")
    else:
        with (output_dir / "geometry_hits.csv").open(newline="", encoding="utf-8") as handle:
            geometry = list(csv.DictReader(handle))
            for row in geometry:
                row["query_index"] = int(row["query_index"])
                row["gallery_index"] = int(row["gallery_index"])
        geom_stats = json.loads((output_dir / "geometry_stats.json").read_text())

    if "export" not in completed:
        export = stage_export(queries, gallery, exact, perceptual, geometry, output_dir)
        mark_complete(output_dir, "export")
    else:
        export = json.loads((output_dir / "export_summary.json").read_text())

    benchmarks = json.loads((output_dir / "benchmarks.json").read_text()) if (output_dir / "benchmarks.json").is_file() else {}
    if "report" not in completed:
        report = stage_report(output_dir, bind, exact, perc_stats, geom_stats, export, benchmarks)
        mark_complete(output_dir, "report", {"stages": list(STAGES)})
    else:
        report = json.loads((output_dir / "report.json").read_text())
    write_progress(output_dir, "report", 1, 1, {"complete": True})
    return report
