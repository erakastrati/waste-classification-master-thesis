"""Manifest-bound Path B contact-sheet export.

Does not reopen HELD_OUT_600_AUTHORIZED or EXECUTE_HELD_OUT_GLOB.
Does not score a classifier or adjudicate pairs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .protocol import (
    EXECUTE_HELD_OUT_GLOB,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ALWAYS_REFUSE,
    HELD_OUT_ROOT,
    OUTPUT_DIR,
    PROJECT_ROOT,
    held_out_access_permitted,
)

MANIFEST = OUTPUT_DIR / "path_b_123_review_manifest.csv"
AUTH = OUTPUT_DIR / "path_b_sheet_export_authorization.json"
AUTH_AS_GRANTED = OUTPUT_DIR / "path_b_sheet_export_authorization_as_granted.json"
COMPLETE = OUTPUT_DIR / "path_b_sheet_export_complete.json"
CLOSED = OUTPUT_DIR / "path_b_sheet_export_closed.json"
SHEET_ROOT = OUTPUT_DIR / "path_b_123_review_sheets"
EXISTING_DIR = OUTPUT_DIR / "review_sheets"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    return path.as_posix().replace("\\", "/")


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


def require_full_audit_gate_closed() -> None:
    if HELD_OUT_600_AUTHORIZED is not False or EXECUTE_HELD_OUT_GLOB is not False:
        raise RuntimeError("Full held-out audit gate must remain closed")
    if held_out_access_permitted() is True:
        raise RuntimeError("Full held-out access is still permitted; refusing Path B export")
    if "tensorflow" in sys.modules or "keras" in sys.modules:
        raise RuntimeError("Classifier libraries are loaded; aborting sheet export")


def require_narrow_authorization(manifest_sha: str) -> dict:
    if not AUTH.is_file():
        raise RuntimeError("Path B sheet-export authorization record is missing")
    payload = json.loads(AUTH.read_text(encoding="utf-8"))
    if payload.get("authorized") is not True:
        raise RuntimeError("Path B sheet export is not authorized")
    if payload.get("integrity_only") is not True:
        raise RuntimeError("Path B authorization is not integrity-only")
    if payload.get("classifier_evaluation") is True or payload.get("accuracy_or_f1") is True:
        raise RuntimeError("Classifier evaluation is forbidden")
    if payload.get("gate_closed") is True:
        raise RuntimeError("Path B sheet-export authorization is closed")
    if payload.get("full_audit_gate_reopened") is True:
        raise RuntimeError("Authorization must not reopen the full audit gate")
    if payload.get("manifest_sha256") != manifest_sha:
        raise RuntimeError("Authorization manifest SHA-256 does not match the verified Path B CSV")
    scope = payload.get("permitted_scope") or ""
    if "path_b_123_review_manifest.csv" not in scope:
        raise RuntimeError("Authorization scope does not name the Path B manifest")
    return payload


def load_manifest() -> list[dict]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["pair_id"] for row in rows]
    if len(rows) != 123 or len(set(ids)) != 123:
        raise RuntimeError(f"Path B manifest must contain 123 unique pair IDs, found {len(rows)}/{len(set(ids))}")
    if any((row.get("verdict") or "").strip() for row in rows):
        raise RuntimeError("Path B manifest must not contain pre-filled verdicts")
    return rows


def build_allowlists(rows: list[dict]) -> tuple[set[str], set[str]]:
    queries = set()
    galleries = set()
    for row in rows:
        query = _rel(Path(row["query_path"]))
        gallery = _rel(Path(row["gallery_path"]))
        if HELD_OUT_ROOT not in query:
            raise RuntimeError(f"Query path is not held-out: {query}")
        if any(marker in query.lower() for marker in HELD_OUT_ALWAYS_REFUSE):
            raise RuntimeError(f"Refusing held-out marker in query: {query}")
        if HELD_OUT_ROOT in gallery.lower() or any(
            marker in gallery.lower() for marker in HELD_OUT_ALWAYS_REFUSE
        ):
            raise RuntimeError(f"Gallery path leaked a held-out marker: {gallery}")
        queries.add(query)
        galleries.add(gallery)
    return queries, galleries


def open_allowlisted(rel: str, allowlist: set[str], *, held_out: bool, accessed: set[str]) -> Image.Image:
    rel = _rel(Path(rel))
    if rel not in allowlist:
        raise RuntimeError(f"Path is not on the Path B allowlist: {rel}")
    text = rel.lower()
    if any(marker in text for marker in HELD_OUT_ALWAYS_REFUSE):
        raise RuntimeError(f"Refusing held-out path: {rel}")
    if held_out:
        if HELD_OUT_ROOT not in text:
            raise RuntimeError(f"Expected a held-out query path: {rel}")
    elif HELD_OUT_ROOT in text:
        raise RuntimeError(f"Gallery path must not be held-out: {rel}")
    path = PROJECT_ROOT / rel
    if not path.is_file():
        raise RuntimeError(f"Allowlisted photograph is missing: {rel}")
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"Resolved path escaped the project: {resolved}") from exc
    if held_out:
        accessed.add(rel)
    with Image.open(path) as image:
        image.load()
        display = ImageOps.exif_transpose(image)
        return display.convert("RGB")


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


def render_sheet(query: Image.Image, gallery: Image.Image, row: dict) -> Image.Image:
    panel = Image.new("RGB", (744, 488), (255, 255, 255))
    panel.paste(_letterbox(query), (8, 8))
    panel.paste(_letterbox(gallery), (376, 8))
    draw = ImageDraw.Draw(panel)
    title = _font(18)
    body = _font(14)
    pair_id = row["pair_id"]
    draw.text((8, 376), pair_id, fill=(10, 10, 10), font=title)
    draw.text(
        (8, 400),
        f"{Path(row['query_path']).name}  vs  {Path(row['gallery_path']).name}",
        fill=(20, 20, 20),
        font=body,
    )
    draw.text(
        (8, 422),
        f"{row.get('gallery_dataset') or ''}  |  {row.get('overlap_kind') or ''}  |  "
        f"{row.get('query_class') or ''} vs {row.get('gallery_class') or ''}  |  PENDING",
        fill=(20, 20, 20),
        font=body,
    )
    draw.text(
        (8, 444),
        f"batch {row.get('review_batch')}  {row.get('selection_roles')}  "
        f"not a statistical sample",
        fill=(80, 80, 80),
        font=body,
    )
    return panel


def sheet_is_readable(path: Path, pair_id: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    if path.stem != pair_id:
        return False, f"filename stem {path.stem} != {pair_id}"
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:
        return False, f"unreadable: {exc}"
    if width < 500 or height < 300:
        return False, f"too small {width}x{height}"
    return True, f"{width}x{height}"


def write_authorization(manifest_sha: str) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "authorized": True,
        "integrity_only": True,
        "classifier_evaluation": False,
        "accuracy_or_f1": False,
        "training": False,
        "exp011_freeze": False,
        "checkpoint_selection": False,
        "dataset_modification": False,
        "delete_or_replace_held_out_images": False,
        "full_audit_gate_reopened": False,
        "HELD_OUT_600_AUTHORIZED": False,
        "EXECUTE_HELD_OUT_GLOB": False,
        "author": "thesis author",
        "authorized_at": now,
        "request_path": "results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/path_b_sheet_export_authorization_request.json",
        "permitted_scope": (
            "Integrity-only decode of the query files named in path_b_123_review_manifest.csv "
            "(at most 108 unique query photographs) and the corresponding gallery files, "
            "solely to write contact sheets under "
            "results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/path_b_123_review_sheets/. "
            "Reuse six existing readable sheets. Generate only missing sheets. "
            "No glob of the full 600 beyond those query paths. No detector rerun. "
            "No scoring. No adjudication. Full-audit flags remain False."
        ),
        "manifest_path": "results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/path_b_123_review_manifest.csv",
        "manifest_sha256": manifest_sha,
        "max_query_photographs": 108,
        "max_pairs": 123,
        "expected_generated": 117,
        "expected_reused": 6,
        "gate_closed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUTH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    AUTH_AS_GRANTED.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def export() -> dict:
    require_full_audit_gate_closed()
    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    if not MANIFEST.is_file():
        raise RuntimeError("Path B manifest is missing")
    manifest_sha = _sha256(MANIFEST)
    auth = require_narrow_authorization(manifest_sha)
    rows = load_manifest()
    query_allow, gallery_allow = build_allowlists(rows)
    if len(query_allow) > 108:
        raise RuntimeError(f"Allowlist has {len(query_allow)} queries; cap is 108")
    for rel in sorted(query_allow | gallery_allow):
        if not (PROJECT_ROOT / rel).is_file():
            raise RuntimeError(f"Allowlisted photograph missing before any open: {rel}")

    accessed: set[str] = set()
    failures: list[dict] = []
    reused = []
    generated = []
    SHEET_ROOT.mkdir(parents=True, exist_ok=True)
    for batch in [f"B{i:02d}" for i in range(1, 9)]:
        (SHEET_ROOT / batch).mkdir(exist_ok=True)

    for row in rows:
        pair_id = row["pair_id"]
        batch = row["review_batch"]
        dest = SHEET_ROOT / batch / f"{pair_id}.jpg"
        existing_rel = (row.get("existing_contact_sheet") or "").strip()
        if existing_rel:
            src = PROJECT_ROOT / existing_rel
            ok, detail = sheet_is_readable(src, pair_id)
            if not ok:
                failures.append({"pair_id": pair_id, "stage": "reuse", "detail": detail})
                continue
            shutil.copy2(src, dest)
            copied_ok, copied_detail = sheet_is_readable(dest, pair_id)
            if not copied_ok:
                failures.append({"pair_id": pair_id, "stage": "reuse_copy", "detail": copied_detail})
                continue
            reused.append({
                "pair_id": pair_id,
                "batch": batch,
                "source": existing_rel,
                "dest": dest.relative_to(PROJECT_ROOT).as_posix(),
                "readability": copied_detail,
            })
            continue
        try:
            query = open_allowlisted(row["query_path"], query_allow, held_out=True, accessed=accessed)
            gallery = open_allowlisted(
                row["gallery_path"], gallery_allow, held_out=False, accessed=accessed
            )
            panel = render_sheet(query, gallery, row)
            tmp = dest.with_suffix(".writing.jpg")
            panel.save(tmp, quality=90)
            tmp.replace(dest)
            ok, detail = sheet_is_readable(dest, pair_id)
            if not ok:
                failures.append({"pair_id": pair_id, "stage": "generate", "detail": detail})
                continue
            generated.append({
                "pair_id": pair_id,
                "batch": batch,
                "dest": dest.relative_to(PROJECT_ROOT).as_posix(),
                "readability": detail,
            })
        except Exception as exc:
            failures.append({"pair_id": pair_id, "stage": "generate", "detail": str(exc)})

    produced = []
    for batch_dir in sorted(SHEET_ROOT.glob("B*")):
        if not batch_dir.is_dir():
            continue
        for path in sorted(batch_dir.glob("*.jpg")):
            if path.name.endswith(".writing.jpg"):
                continue
            produced.append(path.stem)

    missing = sorted(set(row["pair_id"] for row in rows) - set(produced))
    extras = sorted(set(produced) - set(row["pair_id"] for row in rows))
    duplicates = [pid for pid, n in {p: produced.count(p) for p in produced}.items() if n != 1]
    batch_counts = {}
    for batch in [f"B{i:02d}" for i in range(1, 9)]:
        batch_counts[batch] = len(list((SHEET_ROOT / batch).glob("Q*.jpg")))

    elapsed = time.time() - started
    complete = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started_at,
        "elapsed_seconds": elapsed,
        "authorization_sha256_as_granted": _sha256(AUTH_AS_GRANTED),
        "manifest_sha256": manifest_sha,
        "full_audit_gate": {
            "HELD_OUT_600_AUTHORIZED": False,
            "EXECUTE_HELD_OUT_GLOB": False,
            "held_out_access_permitted": False,
        },
        "allowlist": {
            "unique_query_paths": len(query_allow),
            "unique_gallery_paths": len(gallery_allow),
            "pairs": 123,
        },
        "unique_held_out_photographs_accessed": len(accessed),
        "accessed_query_paths": sorted(accessed),
        "reused_sheets": len(reused),
        "generated_sheets": len(generated),
        "failures": failures,
        "missing_pair_ids": missing,
        "extra_pair_ids": extras,
        "duplicate_pair_ids": duplicates,
        "batch_counts": batch_counts,
        "batch_directories": [
            f"results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/path_b_123_review_sheets/{name}"
            for name in [f"B{i:02d}" for i in range(1, 9)]
        ],
        "classifier_evaluation": False,
        "auto_adjudication": False,
        "not_a_statistical_sample": True,
        "original_photographs_modified": False,
        "author": auth.get("author"),
        "reused": reused,
        "generated": generated,
    }
    COMPLETE.write_text(json.dumps(complete, indent=2) + "\n", encoding="utf-8")
    if failures or missing or extras or duplicates:
        raise RuntimeError(
            "Path B sheet export incomplete: "
            f"failures={len(failures)} missing={missing} extras={extras} duplicates={duplicates}"
        )
    if len(reused) != 6 or len(generated) != 117:
        raise RuntimeError(f"Expected 6 reused and 117 generated, got {len(reused)}/{len(generated)}")
    if batch_counts != {f"B{i:02d}": (16 if i < 8 else 11) for i in range(1, 9)}:
        raise RuntimeError(f"Unexpected batch counts: {batch_counts}")
    return complete


def close_authorization(complete: dict) -> dict:
    payload = json.loads(AUTH.read_text(encoding="utf-8"))
    closed_at = datetime.now(timezone.utc).isoformat()
    payload["gate_closed"] = True
    payload["closed_at"] = closed_at
    payload["closed_reason"] = (
        "Path B 123-sheet export completed. Narrow allowlist access is closed. "
        "Full-audit flags remain False. Verdicts remain pending for the thesis author."
    )
    payload["complete_path"] = COMPLETE.relative_to(PROJECT_ROOT).as_posix()
    AUTH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    record = {
        "gate_closed": True,
        "closed_at": closed_at,
        "authorization_as_granted_sha256": _sha256(AUTH_AS_GRANTED),
        "authorization_live_sha256": _sha256(AUTH),
        "complete_sha256": _sha256(COMPLETE),
        "manifest_sha256": complete["manifest_sha256"],
        "HELD_OUT_600_AUTHORIZED": False,
        "EXECUTE_HELD_OUT_GLOB": False,
        "held_out_access_permitted": held_out_access_permitted(),
        "reused_sheets": complete["reused_sheets"],
        "generated_sheets": complete["generated_sheets"],
        "unique_held_out_photographs_accessed": complete["unique_held_out_photographs_accessed"],
        "elapsed_seconds": complete["elapsed_seconds"],
    }
    CLOSED.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    require_full_audit_gate_closed()
    if json.loads(AUTH.read_text(encoding="utf-8")).get("gate_closed") is not True:
        raise RuntimeError("Failed to close Path B authorization")
    return record


def main() -> None:
    require_full_audit_gate_closed()
    manifest_sha = _sha256(MANIFEST)
    write_authorization(manifest_sha)
    require_narrow_authorization(manifest_sha)
    complete = export()
    closed = close_authorization(complete)
    print(json.dumps({
        "reused": complete["reused_sheets"],
        "generated": complete["generated_sheets"],
        "accessed_queries": complete["unique_held_out_photographs_accessed"],
        "elapsed_seconds": complete["elapsed_seconds"],
        "gate_closed": closed["gate_closed"],
        "full_audit_flags": False,
        "batch_counts": complete["batch_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
