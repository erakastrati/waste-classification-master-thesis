"""Build Alternative D visual-review sheets.

Reads TACO provenance and the frozen TrashNet training manifest.
Writes only inside this directory. Does not modify datasets, manifests,
checkpoints, or labels.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
PROVENANCE = (
    ROOT
    / "results/retraining_2026/audit/comment10_implementation/provenance.jsonl"
)
TRAIN_MANIFEST = (
    ROOT
    / "results/retraining_2026/manifests"
    / "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)

HISTORICAL = {
    "Cigarette": "trash",
    "Food waste": "trash",
    "Battery": "trash",
    "Shoe": "trash",
    "Plastic film": "plastic",
    "Other plastic wrapper": "plastic",
    "Crisp packet": "plastic",
    "Single-use carrier bag": "plastic",
    "Garbage bag": "plastic",
    "Polypropylene bag": "plastic",
    "Paper bag": "cardboard",
    "Styrofoam piece": "plastic",
    "Foam food container": "plastic",
    "Foam cup": "plastic",
    "Disposable plastic cup": "plastic",
    "Other plastic cup": "plastic",
    "Paper cup": "paper",
    "Glass cup": "glass",
    "Tissues": "paper",
    "Squeezable tube": "plastic",
    "Aluminium foil": "metal",
    "Disposable food container": "plastic",
    "Other plastic": "plastic",
    "Unlabeled litter": "trash",
    "Drink carton": "cardboard",
    "Aluminium blister pack": "metal",
    "Carded blister pack": "plastic",
    "Rope & strings": "trash",
}

# Foil is listed once, under the 627 unassigned group.
GROUPS = [
    ("01_scope_confirmation", ["Cigarette", "Food waste", "Battery", "Shoe"]),
    (
        "02_film_wrappers_bags",
        [
            "Plastic film",
            "Other plastic wrapper",
            "Crisp packet",
            "Single-use carrier bag",
            "Garbage bag",
            "Polypropylene bag",
            "Paper bag",
        ],
    ),
    (
        "03_foam_cups_tissues_tubes",
        [
            "Styrofoam piece",
            "Foam food container",
            "Foam cup",
            "Disposable plastic cup",
            "Other plastic cup",
            "Paper cup",
            "Glass cup",
            "Tissues",
            "Squeezable tube",
        ],
    ),
    (
        "04_unassigned_627",
        [
            "Aluminium foil",
            "Disposable food container",
            "Other plastic",
            "Unlabeled litter",
        ],
    ),
    (
        "05_other_ambiguous",
        [
            "Drink carton",
            "Aluminium blister pack",
            "Carded blister pack",
            "Rope & strings",
        ],
    ),
]

FRAMEWORK = {
    "01_scope_confirmation": "proposed_scope_exclusion",
    "02_film_wrappers_bags": "needs_visual_review",
    "03_foam_cups_tissues_tubes": "needs_visual_review",
    "04_unassigned_627": "needs_visual_review",
    "05_other_ambiguous": "needs_visual_review",
}

COLS = 5
ROWS = 4
THUMB = 168
LABEL_H = 46
MARGIN = 12
HEADER = 42
PAGE_SIZE = COLS * ROWS


def font(size):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rows():
    wanted = {category: group for group, categories in GROUPS for category in categories}
    rows = []
    for line in PROVENANCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("dataset") != "taco":
            continue
        category = item["original_category"]
        if category not in wanted:
            continue
        if HISTORICAL[category] is None:
            raise ValueError(category)
        target = item["final_target"]
        implemented = target if target else "excluded"
        bbox = [int(value) for value in item["bbox"]]
        if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"Bad bbox for annotation {item['annotation_id']}")
        rows.append({
            "group": wanted[category],
            "framework_slot": FRAMEWORK[wanted[category]],
            "image_id": int(item["image_id"]),
            "annotation_id": int(item["annotation_id"]),
            "source_path": item["source_path"],
            "source_filename": item["source_filename"],
            "bbox": bbox,
            "original_category": category,
            "historical_mapping": HISTORICAL[category],
            "implemented_mapping": implemented,
            "implemented_rule": item["mapping_rule"],
            "exclusion_reason": item["exclusion_reason"] or "",
        })
    rows.sort(key=lambda row: (
        row["group"],
        row["original_category"],
        row["image_id"],
        row["annotation_id"],
        row["source_path"],
    ))
    identities = [
        (row["image_id"], row["annotation_id"], row["source_path"]) for row in rows
    ]
    if len(identities) != len(set(identities)):
        raise ValueError("A source photograph and annotation ID collided")
    review_ids = []
    for row in rows:
        review_id = f"taco-i{row['image_id']:04d}-a{row['annotation_id']:06d}"
        row["review_id"] = review_id
        review_ids.append(review_id)
    if len(review_ids) != len(set(review_ids)):
        raise ValueError("Review IDs are not unique")
    return rows


def crop_image(source, bbox):
    with Image.open(ROOT / source) as handle:
        image = handle.convert("RGB")
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(x1, image.width - 1))
        y1 = max(0, min(y1, image.height - 1))
        x2 = max(x1 + 1, min(x2, image.width))
        y2 = max(y1 + 1, min(y2, image.height))
        crop = image.crop((x1, y1, x2, y2))
        crop.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
        return crop


def draw_pages(rows):
    title_font = font(18)
    label_font = font(11)
    small_font = font(10)
    sheet_dir = OUT / "taco_contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    index = []
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source_path"]].append(row)
    # Open each source photograph once.
    opened = {}
    for source, group_rows in by_source.items():
        with Image.open(ROOT / source) as handle:
            image = handle.convert("RGB")
            for row in group_rows:
                x1, y1, x2, y2 = row["bbox"]
                x1 = max(0, min(x1, image.width - 1))
                y1 = max(0, min(y1, image.height - 1))
                x2 = max(x1 + 1, min(x2, image.width))
                y2 = max(y1 + 1, min(y2, image.height))
                crop = image.crop((x1, y1, x2, y2))
                crop.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
                opened[(row["image_id"], row["annotation_id"], row["source_path"])] = crop

    cursor = 0
    page = 0
    while cursor < len(rows):
        chunk = rows[cursor:cursor + PAGE_SIZE]
        width = MARGIN * 2 + COLS * (THUMB + 8)
        height = HEADER + MARGIN + ROWS * (THUMB + LABEL_H + 8)
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        first = chunk[0]["original_category"]
        last = chunk[-1]["original_category"]
        heading = first if first == last else f"{first} to {last}"
        draw.text(
            (MARGIN, 10),
            f"{heading}  |  crops {cursor + 1}-{cursor + len(chunk)} of {len(rows)}",
            fill="black",
            font=title_font,
        )
        page += 1
        name = f"taco_{page:03d}_{first.replace(' ', '_').replace('&', 'and')}.png"
        path = sheet_dir / name
        for position, row in enumerate(chunk):
            col = position % COLS
            line = position // COLS
            x = MARGIN + col * (THUMB + 8)
            y = HEADER + line * (THUMB + LABEL_H + 8)
            crop = opened[(row["image_id"], row["annotation_id"], row["source_path"])]
            canvas.paste(crop, (x, y + (THUMB - crop.height) // 2))
            draw.rectangle((x, y, x + THUMB - 1, y + THUMB - 1), outline="#888888")
            draw.text((x, y + THUMB + 2), row["review_id"], fill="black", font=label_font)
            draw.text(
                (x, y + THUMB + 16),
                row["original_category"][:28],
                fill="#333333",
                font=small_font,
            )
            draw.text(
                (x, y + THUMB + 30),
                f"H:{row['historical_mapping']} I:{row['implemented_mapping']}",
                fill="#333333",
                font=small_font,
            )
            row["sheet_file"] = f"taco_contact_sheets/{name}"
            row["sheet_row"] = line + 1
            row["sheet_col"] = col + 1
        canvas.save(path, format="PNG")
        index.append({
            "sheet_file": f"taco_contact_sheets/{name}",
            "category_or_range": heading,
            "first_crop": cursor + 1,
            "last_crop": cursor + len(chunk),
            "n_crops": len(chunk),
        })
        cursor += len(chunk)
    return index


def trashnet_sheets():
    paths = [
        line.strip()
        for line in TRAIN_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_class = defaultdict(list)
    for relative in paths:
        by_class[Path(relative).parent.name].append(relative)
    for name in by_class:
        by_class[name].sort()
    selected = []
    for class_name in ("cardboard", "glass", "metal", "paper", "plastic"):
        items = by_class[class_name]
        if len(items) < 20:
            raise ValueError(f"{class_name} has {len(items)} training images")
        picks = []
        used = set()
        for index in range(20):
            position = round(index * (len(items) - 1) / 19)
            while position in used:
                position += 1
            used.add(position)
            picks.append(items[position])
        for relative in picks:
            selected.append((class_name, "even_sample_20_of_frozen_training", relative))
    for relative in by_class["trash"]:
        selected.append(("trash", "all_frozen_training_trash", relative))

    title_font = font(18)
    label_font = font(12)
    sheet_dir = OUT / "trashnet_train_contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    index = []
    template = []
    cursor = 0
    page = 0
    while cursor < len(selected):
        chunk = selected[cursor:cursor + PAGE_SIZE]
        width = MARGIN * 2 + COLS * (THUMB + 8)
        height = HEADER + MARGIN + ROWS * (THUMB + 36)
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        classes = sorted({item[0] for item in chunk})
        heading = classes[0] if len(classes) == 1 else ", ".join(classes)
        draw.text(
            (MARGIN, 10),
            f"Frozen TrashNet training  |  {heading}  |  {cursor + 1}-{cursor + len(chunk)}",
            fill="black",
            font=title_font,
        )
        page += 1
        name = f"trashnet_train_{page:03d}_{heading.replace(', ', '_')}.png"
        for position, (class_name, rule, relative) in enumerate(chunk):
            col = position % COLS
            line = position // COLS
            x = MARGIN + col * (THUMB + 8)
            y = HEADER + line * (THUMB + 36)
            with Image.open(ROOT / relative) as handle:
                image = handle.convert("RGB")
                image.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y))
            draw.rectangle((x, y, x + THUMB - 1, y + THUMB - 1), outline="#888888")
            draw.text((x, y + THUMB + 2), Path(relative).name, fill="black", font=label_font)
            draw.text((x, y + THUMB + 18), f"label:{class_name}", fill="#333333", font=label_font)
            template.append({
                "review_id": f"trashnet-train-{Path(relative).stem}",
                "split": "frozen_train_2016",
                "sampling_rule": rule,
                "path": relative,
                "original_label": class_name,
                "sheet_file": f"trashnet_train_contact_sheets/{name}",
                "sheet_row": line + 1,
                "sheet_col": col + 1,
                "verdict": "",
                "notes": "",
            })
        path = sheet_dir / name
        canvas.save(path, format="PNG")
        index.append({
            "sheet_file": f"trashnet_train_contact_sheets/{name}",
            "category_or_range": heading,
            "first_crop": cursor + 1,
            "last_crop": cursor + len(chunk),
            "n_crops": len(chunk),
        })
        cursor += len(chunk)
    return index, template, {name: len(items) for name, items in by_class.items()}


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_rows()
    counts = defaultdict(int)
    for row in rows:
        counts[row["original_category"]] += 1
    expected = {
        "Cigarette": 139, "Food waste": 7, "Battery": 2, "Shoe": 7,
        "Plastic film": 438, "Other plastic wrapper": 239, "Crisp packet": 39,
        "Single-use carrier bag": 55, "Garbage bag": 30, "Polypropylene bag": 3,
        "Paper bag": 26, "Styrofoam piece": 100, "Foam food container": 15,
        "Foam cup": 13, "Disposable plastic cup": 102, "Other plastic cup": 2,
        "Paper cup": 64, "Glass cup": 6, "Tissues": 38, "Squeezable tube": 7,
        "Aluminium foil": 59, "Disposable food container": 37, "Other plastic": 198,
        "Unlabeled litter": 333, "Drink carton": 42, "Aluminium blister pack": 6,
        "Carded blister pack": 1, "Rope & strings": 27,
    }
    if dict(counts) != expected:
        raise SystemExit(f"Category counts {dict(counts)} != {expected}")
    if sum(expected.values()) != len(rows):
        raise SystemExit("Row total does not match the category sum")
    taco_index = draw_pages(rows)
    trash_index, trash_template, train_counts = trashnet_sheets()
    template = []
    for row in rows:
        template.append({
            "review_id": row["review_id"],
            "image_id": row["image_id"],
            "annotation_id": row["annotation_id"],
            "source_path": row["source_path"],
            "source_filename": row["source_filename"],
            "bbox_x1": row["bbox"][0],
            "bbox_y1": row["bbox"][1],
            "bbox_x2": row["bbox"][2],
            "bbox_y2": row["bbox"][3],
            "original_category": row["original_category"],
            "historical_mapping": row["historical_mapping"],
            "implemented_mapping": row["implemented_mapping"],
            "implemented_rule": row["implemented_rule"],
            "exclusion_reason": row["exclusion_reason"],
            "framework_slot": row["framework_slot"],
            "sheet_file": row["sheet_file"],
            "sheet_row": row["sheet_row"],
            "sheet_col": row["sheet_col"],
            "verdict": "",
            "notes": "",
        })
    write_csv(
        OUT / "taco_review_template.csv",
        template,
        list(template[0].keys()),
    )
    write_csv(
        OUT / "trashnet_train_review_template.csv",
        trash_template,
        list(trash_template[0].keys()),
    )
    write_csv(
        OUT / "sheet_index.csv",
        taco_index + trash_index,
        ["sheet_file", "category_or_range", "first_crop", "last_crop", "n_crops"],
    )
    summary = {
        "taco_review_rows": len(rows),
        "taco_category_counts": dict(counts),
        "taco_sheets": len(taco_index),
        "trashnet_train_counts": train_counts,
        "trashnet_sheet_rows": len(trash_template),
        "trashnet_sheets": len(trash_index),
        "verdicts_recorded": 0,
        "datasets_modified": False,
        "annotation_id_collision": {
            "raw_annotations_json": {
                "309": "image 93 was below 48 pixels and is absent; image 101 remains",
                "4040": "both copies were below 48 pixels and are absent",
            },
            "stable_id": "taco-i{image_id}-a{annotation_id}",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
