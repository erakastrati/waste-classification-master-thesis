"""
Isolated TACO cropper. Display-coordinate correction only.

This file does not replace src/data/prepare_taco.py and does not write to
data/taco-prepared/. It writes a candidate dataset under
results/retraining_2026/candidate_datasets/.

Coordinate convention, verified 2026-11-26:
COCO boxes and polygons are in the EXIF display frame. The JSON width and
height are that display size. prepare_taco.py crops the raw pixel buffer
and never reads the orientation tag.

This cropper applies a valid EXIF orientation to the image first, then
uses the original COCO box numbers on that image. It does not transform
the box a second time.

Orientation handling:
- Missing tag, 0, and 1: no geometric change. The raw buffer is already
  the display frame. Orientation 0 is not a valid EXIF orientation; the
  audit found eight such images and their display size matches the raw
  buffer, so they are left unrotated.
- 2, 3, 4, 5, 6, 7, 8: ImageOps.exif_transpose, then the original box.
  Orientation 3 is a 180-degree turn. Orientations 5, 6, 7, and 8 swap
  the axes. Orientations 6 and 8 are the swapped-axis images in this
  collection. Orientations 2, 4, 5, and 7 are implemented and are not
  present in the current annotations.
- Any other value: the run stops before writing crops.

After orientation, the image size must equal the COCO width and height.
A mismatch stops the run before any crop is written.

Rounding, the 48-pixel minimum, the category map, and JPEG quality 90
are the historical settings. The category map is read from prepare_taco.py
without executing that module. File names carry the annotation id because
the historical sequential names are not stable identifiers. That is a
traceability change, not a change to the pixels.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ANNOTATIONS = ROOT / "data/taco-dataset/data/annotations.json"
IMAGES = ROOT / "data/taco-dataset/data"
HISTORICAL_SOURCE = ROOT / "src/data/prepare_taco.py"
HISTORICAL_PREPARED = ROOT / "data/taco-prepared"
OUTPUT = (
    ROOT
    / "results/retraining_2026/candidate_datasets"
    / "taco_display_coordinates_2026_11_26"
)
MIN_SIZE = 48
JPEG_QUALITY = 90
IDENTITY_ORIENTATIONS = {None, 0, 1}
GEOMETRIC_ORIENTATIONS = {2, 3, 4, 5, 6, 7, 8}


def category_map() -> dict[str, str]:
    module = ast.parse(HISTORICAL_SOURCE.read_text())
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CATEGORY_MAP":
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, dict):
                        raise SystemExit("CATEGORY_MAP is not a dictionary.")
                    return value
    raise SystemExit("CATEGORY_MAP was not found in prepare_taco.py.")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int]:
    return max(0, x), max(0, y), min(width, x + w), min(height, y + h)


def crop_box(image: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image | None:
    x1, y1, x2, y2 = clip(x, y, w, h, image.width, image.height)
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))


def display_image(handle: Image.Image) -> tuple[Image.Image, object, str]:
    orientation = handle.getexif().get(274)
    if orientation in IDENTITY_ORIENTATIONS:
        reason = "missing" if orientation is None else f"identity_{orientation}"
        return handle.convert("RGB"), orientation, reason
    if orientation in GEOMETRIC_ORIENTATIONS:
        return ImageOps.exif_transpose(handle).convert("RGB"), orientation, "exif_transpose_then_original_bbox"
    raise SystemExit(f"Invalid EXIF orientation {orientation!r}. No crops were written.")


def rgb_digest(image: Image.Image) -> str:
    return sha256_bytes(image.size[0].to_bytes(4, "big") + image.size[1].to_bytes(4, "big") + image.tobytes())


def preflight(data: dict) -> list[dict]:
    rows = []
    for info in data["images"]:
        path = IMAGES / info["file_name"]
        if not path.is_file():
            raise SystemExit(f"Missing TACO image {info['file_name']}. No crops were written.")
        with Image.open(path) as handle:
            raw_w, raw_h = handle.size
            shown, orientation, policy = display_image(handle)
        match = (shown.width, shown.height) == (info["width"], info["height"])
        rows.append({
            "image_id": info["id"],
            "file_name": info["file_name"],
            "json_w": info["width"],
            "json_h": info["height"],
            "raw_w": raw_w,
            "raw_h": raw_h,
            "oriented_w": shown.width,
            "oriented_h": shown.height,
            "exif_orientation": "" if orientation is None else orientation,
            "orientation_policy": policy,
            "dimension_match": int(match),
        })
        if not match:
            raise SystemExit(
                "Oriented size does not match COCO metadata for "
                f"image {info['id']} ({info['file_name']}): "
                f"oriented {shown.size}, JSON {(info['width'], info['height'])}. "
                "No crops were written."
            )
    return rows


def generate() -> None:
    started = datetime.now(timezone.utc).isoformat()
    mapping = category_map()
    data = json.loads(ANNOTATIONS.read_text())
    print("Preflight: orientation and COCO dimensions...")
    image_rows = preflight(data)
    by_image = {row["image_id"]: row for row in image_rows}
    print(f"Preflight passed for {len(image_rows)} images.")

    crops_root = OUTPUT / "crops"
    for name in ("cardboard", "glass", "metal", "paper", "plastic", "trash"):
        (crops_root / name).mkdir(parents=True, exist_ok=True)

    names = {item["id"]: item["name"] for item in data["categories"]}
    grouped = defaultdict(list)
    for ann in data["annotations"]:
        grouped[ann["image_id"]].append(ann)

    manifest = []
    unmapped = Counter()
    below_minimum = 0
    for index, info in enumerate(data["images"]):
        if index % 100 == 0:
            print(f"  images {index}/{len(data['images'])}, crops {len(manifest)}")
        path = IMAGES / info["file_name"]
        meta = by_image[info["id"]]
        with Image.open(path) as handle:
            raw = handle.convert("RGB")
            shown, orientation, policy = display_image(handle)
        if (shown.width, shown.height) != (info["width"], info["height"]):
            raise SystemExit(f"Dimension check failed on the second read of image {info['id']}.")
        for ann in grouped[info["id"]]:
            category = names.get(ann["category_id"], "")
            target = mapping.get(category)
            if target is None:
                unmapped[category] += 1
                continue
            x, y, w, h = (int(value) for value in ann["bbox"])
            if w < MIN_SIZE or h < MIN_SIZE:
                below_minimum += 1
                continue
            historical = crop_box(raw, x, y, w, h)
            corrected = crop_box(shown, x, y, w, h)
            review_id = f"taco-i{info['id']:04d}-a{ann['id']:06d}"
            if corrected is None:
                relation = "unexpectedly_missing"
                relative = None
                digest = ""
                jpeg_hash = ""
            else:
                relative = crops_root / target / f"{ann['id']:06d}__i{info['id']:04d}.jpg"
                corrected.save(relative, "JPEG", quality=JPEG_QUALITY)
                digest = rgb_digest(corrected)
                jpeg_hash = sha256_file(relative)
                if historical is None:
                    relation = "newly_eligible"
                elif historical.size == corrected.size and historical.tobytes() == corrected.tobytes():
                    relation = "unchanged"
                else:
                    relation = "modified"
            hx1, hy1, hx2, hy2 = clip(x, y, w, h, raw.width, raw.height)
            cx1, cy1, cx2, cy2 = clip(x, y, w, h, shown.width, shown.height)
            manifest.append({
                "review_id": review_id,
                "image_id": info["id"],
                "annotation_id": ann["id"],
                "source_path": str(path.relative_to(ROOT)),
                "category": category,
                "mapped_class": target,
                "exif_orientation": meta["exif_orientation"],
                "orientation_policy": policy,
                "json_w": info["width"],
                "json_h": info["height"],
                "raw_w": raw.width,
                "raw_h": raw.height,
                "oriented_w": shown.width,
                "oriented_h": shown.height,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "historical_clipped": int(hx2 <= hx1 or hy2 <= hy1 or hx1 != x or hy1 != y or hx2 != x + w or hy2 != y + h),
                "corrected_clipped": int(cx2 <= cx1 or cy2 <= cy1 or cx1 != x or cy1 != y or cx2 != x + w or cy2 != y + h),
                "historical_width": 0 if historical is None else historical.width,
                "historical_height": 0 if historical is None else historical.height,
                "corrected_width": 0 if corrected is None else corrected.width,
                "corrected_height": 0 if corrected is None else corrected.height,
                "pixel_relation": relation,
                "rgb_sha256": digest,
                "jpeg_sha256": jpeg_hash,
                "output_path": "" if relative is None else str(relative.relative_to(ROOT)),
            })

    fieldnames = list(manifest[0].keys())
    with (OUTPUT / "crop_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)
    with (OUTPUT / "image_census.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(image_rows)

    relations = Counter(row["pixel_relation"] for row in manifest)
    classes = Counter(row["mapped_class"] for row in manifest if row["pixel_relation"] != "unexpectedly_missing")
    by_class_relation = Counter((row["mapped_class"], row["pixel_relation"]) for row in manifest)
    summary = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "source_images": len(image_rows),
        "annotations": len(data["annotations"]),
        "below_minimum": below_minimum,
        "unmapped": dict(unmapped),
        "candidate_crops": sum(classes.values()),
        "pixel_relation": dict(relations),
        "class_counts": dict(classes),
        "class_relation": {f"{a}|{b}": count for (a, b), count in sorted(by_class_relation.items())},
        "historical_prepared_jpg": sum(1 for path in HISTORICAL_PREPARED.rglob("*.jpg")),
        "jpeg_quality": JPEG_QUALITY,
        "minimum_size": MIN_SIZE,
        "bbox_rounding": "int truncation toward zero, matching prepare_taco.py",
        "output": str(OUTPUT.relative_to(ROOT)),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        generate()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
