"""Build pending visual-review sheets for 25 training-side SIFT candidates.

Does not exclude files, freeze manifests, train, or open the held-out 600-image set.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
HELD_OUT = ("real_test_dataset", "historical_78", "old_real_test_dataset")
PANEL = 520
LABEL_H = 92
MARGIN = 16
HEADER = 88
PER_SHEET = 5
BACKGROUND = (248, 248, 248)
PANEL_BG = (255, 255, 255)

import sys

sys.path.insert(0, str(ROOT))

from src.exp011_corrected_integrity_2026_11_27.membership import (
    load_contaminated_rows,
    propose_rows,
)
from src.exp011_corrected_integrity_2026_11_27.registers import load_registers
from src.exp011_corrected_integrity_2026_11_27.protocol import LEAKAGE_AUDIT


def guard(path: Path) -> None:
    text = path.as_posix().lower()
    for marker in HELD_OUT:
        if marker in text:
            raise RuntimeError(f"Refusing held-out path: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        candidate = Path(path)
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def open_display(relative: str) -> tuple[Image.Image, tuple[int, int], str]:
    path = ROOT / relative
    guard(path)
    with Image.open(path) as raw:
        raw_size = raw.size
        fmt = raw.format or ""
        oriented = ImageOps.exif_transpose(raw).convert("RGB")
        image = oriented.copy()
    return image, raw_size, fmt


def letterbox(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    size = (
        max(1, int(round(image.width * scale))),
        max(1, int(round(image.height * scale))),
    )
    fitted = image.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), PANEL_BG)
    canvas.paste(
        fitted,
        ((width - fitted.width) // 2, (height - fitted.height) // 2),
    )
    return canvas


def aligned_difference(garbage: Image.Image, trashnet: Image.Image) -> Image.Image:
    resized = garbage.resize(trashnet.size, Image.Resampling.LANCZOS)
    delta = np.abs(
        np.asarray(resized, dtype=np.float32) - np.asarray(trashnet, dtype=np.float32)
    )
    gain = np.clip(delta * 4.0, 0, 255).astype(np.uint8)
    return Image.fromarray(gain, "RGB")


def load_sift_lookup() -> dict[tuple[str, str], dict]:
    lookup = {}
    with (LEAKAGE_AUDIT / "sift_results.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            datasets = {row["left_dataset"], row["right_dataset"]}
            if datasets != {"garbage_v2", "trashnet_train"}:
                continue
            if row["left_dataset"] == "garbage_v2":
                garbage, partner = row["left_path"], row["right_path"]
            else:
                garbage, partner = row["right_path"], row["left_path"]
            lookup[(garbage, partner)] = row
    return lookup


def collect_pairs() -> list[dict]:
    proposal = propose_rows(load_contaminated_rows(), load_registers())
    unresolved = proposal["unresolved_strong_garbage_train_candidates"]
    by_garbage = {item["garbage_path"]: item for item in unresolved}
    required = [
        "data/garbage-v2/original/metal/metal_872.jpg",
        "data/garbage-v2/original/paper/paper_1279.jpg",
    ]
    glass = sorted(
        path for path in by_garbage
        if "/glass/" in path
    )
    ordered_paths = required + glass
    if len(ordered_paths) != 25:
        raise RuntimeError(f"Expected 25 ordered paths, got {len(ordered_paths)}")
    if len(set(ordered_paths)) != 25:
        raise RuntimeError("Garbage filenames are not unique")
    missing = [path for path in required if path not in by_garbage]
    if missing:
        raise RuntimeError(f"Required metal/paper pairs missing: {missing}")
    if len(glass) != 23:
        raise RuntimeError(f"Expected 23 glass candidates, got {len(glass)}")

    lookup = load_sift_lookup()
    pairs = []
    for index, garbage in enumerate(ordered_paths, start=1):
        item = by_garbage[garbage]
        partner = item["training_path"]
        sift = lookup[(garbage, partner)]
        pattern = (
            "same_size"
            if garbage.endswith("metal_872.jpg") or garbage.endswith("paper_1279.jpg")
            else "resize_640_vs_512"
        )
        pairs.append({
            "pair_id": f"T{index:02d}",
            "garbage_path": garbage,
            "trashnet_path": partner,
            "garbage_filename": Path(garbage).name,
            "trashnet_filename": Path(partner).name,
            "min_hash": int(sift["min_hash"]),
            "phash": int(sift["phash"]),
            "dhash": int(sift["dhash"]),
            "zncc": float(sift["zncc"]),
            "zncc_orient": int(sift["zncc_orient"]),
            "sift_inliers": int(sift["sift_inliers"]),
            "band": sift["band"],
            "geometry": sift["geometry"],
            "pattern": pattern,
            "verdict": "",
            "reviewer": "",
            "notes": "",
        })
    return pairs


def render_pair(pair: dict) -> tuple[Image.Image, dict]:
    garbage, g_raw, g_fmt = open_display(pair["garbage_path"])
    trashnet, t_raw, t_fmt = open_display(pair["trashnet_path"])
    display_g = garbage.size
    display_t = trashnet.size
    aligned = aligned_difference(garbage, trashnet)
    meta = {
        **pair,
        "garbage_raw_width": g_raw[0],
        "garbage_raw_height": g_raw[1],
        "garbage_display_width": display_g[0],
        "garbage_display_height": display_g[1],
        "garbage_format": g_fmt,
        "trashnet_raw_width": t_raw[0],
        "trashnet_raw_height": t_raw[1],
        "trashnet_display_width": display_t[0],
        "trashnet_display_height": display_t[1],
        "trashnet_format": t_fmt,
        "allowed_verdicts": "CONFIRMED_SAME_PHOTOGRAPH|DIFFERENT_PHOTOGRAPHS|UNCERTAIN",
    }
    left = letterbox(garbage, PANEL, PANEL)
    right = letterbox(trashnet, PANEL, PANEL)
    third = letterbox(aligned, PANEL, PANEL)
    row = Image.new("RGB", (PANEL * 3 + MARGIN * 4, PANEL + LABEL_H), BACKGROUND)
    row.paste(left, (MARGIN, 0))
    row.paste(right, (MARGIN * 2 + PANEL, 0))
    row.paste(third, (MARGIN * 3 + PANEL * 2, 0))
    draw = ImageDraw.Draw(row)
    title = font(20)
    body = font(16)
    caption = (
        f"{pair['pair_id']}  Garbage {pair['garbage_filename']}  "
        f"{display_g[0]}x{display_g[1]}  |  "
        f"TrashNet {pair['trashnet_filename']}  {display_t[0]}x{display_t[1]}"
    )
    metrics = (
        f"Hamming min {pair['min_hash']}  pHash {pair['phash']}  "
        f"dHash {pair['dhash']}  ZNCC {pair['zncc']:.6f}  "
        f"SIFT inliers {pair['sift_inliers']}  "
        f"Left/center: native aspect, letterboxed.  "
        f"Right: |G resized to TrashNet size − TrashNet| x4"
    )
    draw.text((MARGIN, PANEL + 8), caption, fill=(20, 20, 20), font=title)
    draw.text((MARGIN, PANEL + 40), metrics, fill=(40, 40, 40), font=body)
    draw.text(
        (MARGIN, PANEL + 64),
        "Do not stretch. Verdict pending. Allowed: "
        "CONFIRMED_SAME_PHOTOGRAPH / DIFFERENT_PHOTOGRAPHS / UNCERTAIN",
        fill=(70, 70, 70),
        font=body,
    )
    return row, meta


def write_sheets(pairs: list[dict]) -> list[str]:
    sheets_dir = OUT / "contact_sheets"
    pairs_dir = OUT / "pairs"
    sheets_dir.mkdir(exist_ok=True)
    pairs_dir.mkdir(exist_ok=True)
    width = PANEL * 3 + MARGIN * 4
    written = []
    body = font(22)
    small = font(16)
    for start in range(0, len(pairs), PER_SHEET):
        chunk = pairs[start:start + PER_SHEET]
        height = HEADER + (PANEL + LABEL_H + MARGIN) * len(chunk) + MARGIN
        sheet = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(sheet)
        page = start // PER_SHEET + 1
        draw.text(
            (MARGIN, 18),
            (
                f"EXP-011 training-side SIFT review  sheet {page}/5  "
                f"pairs {chunk[0]['pair_id']}–{chunk[-1]['pair_id']}  "
                "verdicts pending"
            ),
            fill=(10, 10, 10),
            font=body,
        )
        draw.text(
            (MARGIN, 50),
            "Each row: Garbage (left) | TrashNet train (center) | aligned residual (right). "
            "Original aspect preserved in left/center. No files excluded.",
            fill=(50, 50, 50),
            font=small,
        )
        y = HEADER
        for pair in chunk:
            row, meta = render_pair(pair)
            pair.update(meta)
            sheet.paste(row, (0, y))
            row.save(pairs_dir / f"{pair['pair_id']}.jpg", quality=93, subsampling=0)
            y += PANEL + LABEL_H + MARGIN
        path = sheets_dir / f"sheet_{page:02d}.jpg"
        sheet.save(path, quality=93, subsampling=0)
        written.append(path.relative_to(ROOT).as_posix())
    return written


def main() -> None:
    if OUT.exists() is False:
        OUT.mkdir(parents=True)
    pairs = collect_pairs()
    garbage = [pair["garbage_path"] for pair in pairs]
    if len(set(garbage)) != 25:
        raise RuntimeError("The 25 pairs are not 25 unique Garbage files")
    sheets = write_sheets(pairs)
    fields = [
        "pair_id",
        "garbage_path",
        "trashnet_path",
        "garbage_filename",
        "trashnet_filename",
        "garbage_raw_width",
        "garbage_raw_height",
        "garbage_display_width",
        "garbage_display_height",
        "trashnet_raw_width",
        "trashnet_raw_height",
        "trashnet_display_width",
        "trashnet_display_height",
        "min_hash",
        "phash",
        "dhash",
        "zncc",
        "zncc_orient",
        "sift_inliers",
        "band",
        "geometry",
        "pattern",
        "verdict",
        "allowed_verdicts",
        "reviewer",
        "notes",
        "contact_sheet",
        "pair_image",
    ]
    for index, pair in enumerate(pairs):
        pair["contact_sheet"] = sheets[index // PER_SHEET]
        pair["pair_image"] = f"pairs/{pair['pair_id']}.jpg"
        pair["allowed_verdicts"] = (
            "CONFIRMED_SAME_PHOTOGRAPH|DIFFERENT_PHOTOGRAPHS|UNCERTAIN"
        )
        pair["verdict"] = ""
    csv_path = OUT / "review.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)
    summary = {
        "unique_garbage_files": 25,
        "unique_pairs": 25,
        "glass_resize_pattern": 23,
        "metal_pairs": 1,
        "paper_pairs": 1,
        "verdicts_pending": 25,
        "held_out_600_accessed": False,
        "exclusions_applied": False,
        "manifest_frozen": False,
        "contact_sheets": sheets,
        "review_csv": csv_path.relative_to(ROOT).as_posix(),
        "review_csv_sha256": sha256_file(csv_path),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
