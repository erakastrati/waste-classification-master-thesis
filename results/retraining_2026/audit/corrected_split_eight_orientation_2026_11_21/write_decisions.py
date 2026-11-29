"""Write eight-orientation visual decisions and contact sheets.

Read-only with respect to manifests, images, checkpoints, and
candidates.json. Does not open data/real_test_dataset.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data_audit.check_duplicates import (
    TRANSFORMS,
    gray_for_sift,
    inliers,
    phash_dhash_thumb,
    sift_from_gray,
    znorm,
)
from src.exp008.identity import decoded_pixel_sha256, sha256_file
from src.retraining.protocol import PROJECT_ROOT

AUDIT = Path(__file__).resolve().parent
CANDIDATES = AUDIT / "candidates.json"
SHEETS = AUDIT / "contact_sheets"
REGISTER = AUDIT / "decision_register.json"
TRAIN = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt"
VAL = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
PRIOR = PROJECT_ROOT / "results/retraining_2026/audit/corrected_split_cross_split_review_2026_11_21/pair_register.json"
ORIENTATION_NAMES = ["identity"] + [str(item).split(".")[-1] for item in TRANSFORMS if item is not None]


def refuse(path):
    if "real_test_dataset" in str(path):
        raise RuntimeError(path)


def popcount_scalar(value):
    working = np.uint64(value)
    count = 0
    for _ in range(64):
        count += int(working & np.uint64(1))
        working >>= np.uint64(1)
    return count


def measure_pair(train_path, val_path):
    refuse(train_path)
    refuse(val_path)
    with Image.open(PROJECT_ROOT / train_path) as image:
        image.load()
        training = image.convert("RGB")
    with Image.open(PROJECT_ROOT / val_path) as image:
        image.load()
        validation = image.convert("RGB")
    val_ph, val_dh, val_th = phash_dhash_thumb(validation.convert("L"))
    val_th_n = znorm(val_th.astype(np.float32).reshape(1, -1))[0]
    rows = []
    best = None
    for index, name in enumerate(ORIENTATION_NAMES):
        view = training if index == 0 else training.transpose(TRANSFORMS[index])
        ph, dh, th = phash_dhash_thumb(view.convert("L"))
        zncc = float(znorm(th.astype(np.float32).reshape(1, -1))[0] @ val_th_n)
        record = {
            "orientation": name,
            "phash_distance": popcount_scalar(np.uint64(ph) ^ np.uint64(val_ph)),
            "dhash_distance": popcount_scalar(np.uint64(dh) ^ np.uint64(val_dh)),
            "zncc_32": zncc,
        }
        rows.append(record)
        if best is None or zncc > best["zncc_32"]:
            best = dict(record)
            best_view = view
    left_pts, left_desc = sift_from_gray(gray_for_sift(validation))
    right_pts, right_desc = sift_from_gray(gray_for_sift(best_view))
    file_train = sha256_file(PROJECT_ROOT / train_path)
    file_val = sha256_file(PROJECT_ROOT / val_path)
    pixel_train, shape_train = decoded_pixel_sha256(PROJECT_ROOT / train_path)
    pixel_val, shape_val = decoded_pixel_sha256(PROJECT_ROOT / val_path)
    return {
        "training_image": train_path,
        "validation_image": val_path,
        "orientations": rows,
        "best_orientation": best["orientation"],
        "phash_distance": best["phash_distance"],
        "dhash_distance": best["dhash_distance"],
        "zncc_32": best["zncc_32"],
        "sift": {
            "keypoints_validation": int(len(left_pts)),
            "keypoints_training": int(len(right_pts)),
            "ransac_inliers": int(inliers(left_pts, left_desc, right_pts, right_desc)),
        },
        "training_sha256": file_train,
        "validation_sha256": file_val,
        "training_pixel_sha256": pixel_train,
        "validation_pixel_sha256": pixel_val,
        "same_file_sha256": file_train == file_val,
        "same_pixel_sha256": pixel_train == pixel_val,
        "training_shape": list(shape_train),
        "validation_shape": list(shape_val),
    }


def thumb(path, size=220):
    refuse(path)
    with Image.open(PROJECT_ROOT / path) as image:
        image.load()
        rgb = image.convert("RGB")
    rgb.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    canvas.paste(rgb, ((size - rgb.size[0]) // 2, (size - rgb.size[1]) // 2))
    return canvas


def sheet(rows, destination, title):
    SHEETS.mkdir(exist_ok=True)
    font = ImageFont.load_default()
    cell_w, cell_h, label_h, gap = 220, 220, 42, 12
    columns = 2
    width = columns * cell_w + (columns + 1) * gap
    height = 28 + len(rows) * (cell_h + label_h + gap) + gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 8), title, fill=(20, 20, 20), font=font)
    y = 28
    for left, right, caption in rows:
        canvas.paste(thumb(left), (gap, y))
        canvas.paste(thumb(right), (gap * 2 + cell_w, y))
        draw.text((gap, y + cell_h + 4), caption, fill=(20, 20, 20), font=font)
        y += cell_h + label_h + gap
    canvas.save(destination)


def compact(row):
    return {
        "training_image": row["training_image"],
        "validation_image": row["validation_image"],
        "training_class": row.get("training_class", Path(row["training_image"]).parts[-2]),
        "validation_class": row.get("validation_class", Path(row["validation_image"]).parts[-2]),
        "best_orientation": row["best_orientation"],
        "phash_distance": row["phash_distance"],
        "dhash_distance": row["dhash_distance"],
        "zncc_32": row["zncc_32"],
        "sift_inliers": row["sift"]["ransac_inliers"],
        "sift_keypoints_validation": row["sift"]["keypoints_validation"],
        "sift_keypoints_training": row["sift"]["keypoints_training"],
        "training_sha256": row["training_sha256"],
        "validation_sha256": row["validation_sha256"],
        "training_pixel_sha256": row["training_pixel_sha256"],
        "validation_pixel_sha256": row["validation_pixel_sha256"],
        "same_file_sha256": row["same_file_sha256"],
        "same_pixel_sha256": row["same_pixel_sha256"],
    }


def main():
    if REGISTER.exists():
        raise SystemExit("refusing to overwrite decision_register.json")
    payload = json.loads(CANDIDATES.read_text())
    pairs = payload["pairs"]
    by_key = {
        (Path(row["training_image"]).name, Path(row["validation_image"]).name): row
        for row in pairs
    }

    def take(train_name, val_name):
        return compact(by_key[(train_name, val_name)])

    trash_measure = measure_pair(
        "data/trashNet-dataset/trash/trash131.jpg",
        "data/trashNet-dataset/trash/trash130.jpg",
    )

    recovered = [
        {**take("paper74.jpg", "paper68.jpg"), "group": "flyer", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
        {**take("paper474.jpg", "paper89.jpg"), "group": "menu", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
        {**take("paper246.jpg", "paper349.jpg"), "group": "DIRECTV_flyer", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
        {**take("paper314.jpg", "paper53.jpg"), "group": "book_page", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
        {**take("metal76.jpg", "metal394.jpg"), "group": "can_interior", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
        {**take("metal221.jpg", "metal11.jpg"), "group": "chipotle_lid", "decision": "CONFIRMED_SAME_PHOTOGRAPH", "new": False},
    ]
    newly_confirmed = [
        {
            **take("metal390.jpg", "metal141.jpg"),
            "group": "foil_ball",
            "decision": "CONFIRMED_SAME_PHOTOGRAPH",
            "new": True,
            "rationale": "The same crumpled foil with matching rust spots and crease geometry. metal141.jpg is a tighter crop of the same frame. SIFT 189 inliers. Thumbnail ZNCC 0.8749 is below 0.90 because of the crop.",
        },
        {
            **take("paper240.jpg", "paper306.jpg"),
            "group": "presorted_envelope",
            "decision": "CONFIRMED_SAME_PHOTOGRAPH",
            "new": True,
            "rationale": "The same PRE-SORTED FIRST-CLASS envelope, matching tear and table marks. SIFT 29 inliers. Thumbnail ZNCC 0.8454 is below 0.90.",
        },
    ]
    glass_pairs = [
        {
            **take("glass187.jpg", "glass12.jpg"),
            "decision": "UNRESOLVED",
            "relation": "different_photographs_object_identity_uncertain",
            "rationale": "Both are wine glasses on their side. glass187.jpg has a red mark at the stem-bowl junction that glass12.jpg does not clearly share. The frames differ. SIFT 0.",
        },
        {
            **take("glass13.jpg", "glass4.jpg"),
            "decision": "DIFFERENT_OBJECTS",
            "relation": "different_objects",
            "rationale": "glass13.jpg is a top view of a glass with a distinctive etched band. glass4.jpg is a three-quarter view of a plain goblet without that etched band.",
        },
        {
            **take("glass14.jpg", "glass4.jpg"),
            "decision": "DIFFERENT_OBJECTS",
            "relation": "different_objects",
            "rationale": "glass14.jpg is a stemless tumbler on its side. glass4.jpg is a stemmed goblet.",
        },
        {
            **take("glass180.jpg", "glass191.jpg"),
            "decision": "UNRESOLVED",
            "relation": "different_photographs_object_identity_uncertain",
            "rationale": "Side profile versus a view into a round bowl. No shared distinctive mark. SIFT 0. Not the same photograph.",
        },
        {
            **take("glass187.jpg", "glass191.jpg"),
            "decision": "UNRESOLVED",
            "relation": "different_photographs_object_identity_uncertain",
            "rationale": "Published thumbnail confirm screen fires (min hash 10, ZNCC 0.9334) but the viewpoints differ and SIFT is 0. The red mark on glass187.jpg may match a coloured highlight on glass191.jpg. Object identity is uncertain. Not the same photograph.",
        },
        {
            **take("glass187.jpg", "glass4.jpg"),
            "decision": "UNRESOLVED",
            "relation": "different_photographs_object_identity_uncertain",
            "rationale": "Wine-glass profile versus a three-quarter goblet. Different frames. SIFT 0.",
        },
        {
            **take("glass188.jpg", "glass4.jpg"),
            "decision": "DIFFERENT_OBJECTS",
            "relation": "different_objects",
            "rationale": "glass188.jpg is a wide shallow coupe. glass4.jpg is a deeper goblet.",
        },
        {
            **take("glass5.jpg", "glass4.jpg"),
            "decision": "UNRESOLVED",
            "relation": "different_photographs_object_identity_uncertain",
            "rationale": "Straight-down view of a circular foot versus a three-quarter goblet. Could be the foot of the same glass. SIFT 0. Not the same photograph.",
        },
    ]
    same_object = [
        {
            **take("plastic83.jpg", "plastic90.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "Naturipe berry box: corner close-up versus a full overhead with a rubber band. SIFT 21 comes from the shared label. Not the same frame.",
        },
        {
            **take("plastic420.jpg", "plastic411.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "The same Niagara-style bottle at two rotations and crops. SIFT 15. Not the same frame.",
        },
        {
            **take("plastic202.jpg", "plastic395.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "Green-cap bottle, barcode side. plastic395.jpg is more crushed. SIFT 13. Not the same frame.",
        },
        {
            **take("plastic202.jpg", "plastic379.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "The nutrition-facts side of the same bottle type as plastic202.jpg. SIFT 9.",
        },
        {
            **take("glass367.jpg", "glass395.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "Samuel Adams bottle rotated so a different portion of the label is visible. SIFT 10.",
        },
        {
            **take("glass183.jpg", "glass2.jpg"),
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "rationale": "The same distinctive fluted sherbet glass from two viewpoints. Thumbnail ZNCC 0.9085 with dHash 5 meets the published confirm screen. SIFT 0. The frames differ. Kept separate from the nine-image cluster.",
        },
    ]
    newly_rejected = [
        {
            **take("plastic191.jpg", "plastic411.jpg"),
            "decision": "REJECTED_DIFFERENT_PHOTOGRAPH",
            "rationale": "Dasani neck versus Niagara neck. Different brands. SIFT 5.",
        },
        {
            **take("metal127.jpg", "metal377.jpg"),
            "decision": "REJECTED_DIFFERENT_PHOTOGRAPH",
            "rationale": "Two different can interiors. metal127.jpg has a dark coating; metal377.jpg is a plain silver can with rust on the rim. SIFT 2.",
        },
    ]

    confirmed_groups = recovered + newly_confirmed
    unique_train = sorted({row["training_image"] for row in confirmed_groups})
    unique_val = sorted({row["validation_image"] for row in confirmed_groups})
    per_class_val = {}
    for row in confirmed_groups:
        per_class_val[row["validation_class"]] = per_class_val.get(row["validation_class"], 0) + 1

    register = {
        "inputs": {
            **payload["inputs"],
            "candidates_sha256": sha256_file(CANDIDATES),
            "train_manifest_sha256_reverified": sha256_file(TRAIN),
            "validation_manifest_sha256_reverified": sha256_file(VAL),
            "prior_pair_register_sha256_reverified": sha256_file(PRIOR),
        },
        "prior_confirmed_group_file_sha256": {
            "paper74.jpg": take("paper74.jpg", "paper68.jpg")["training_sha256"],
            "paper68.jpg": take("paper74.jpg", "paper68.jpg")["validation_sha256"],
            "paper474.jpg": take("paper474.jpg", "paper89.jpg")["training_sha256"],
            "paper89.jpg": take("paper474.jpg", "paper89.jpg")["validation_sha256"],
            "paper246.jpg": take("paper246.jpg", "paper349.jpg")["training_sha256"],
            "paper349.jpg": take("paper246.jpg", "paper349.jpg")["validation_sha256"],
            "paper314.jpg": take("paper314.jpg", "paper53.jpg")["training_sha256"],
            "paper53.jpg": take("paper314.jpg", "paper53.jpg")["validation_sha256"],
            "metal76.jpg": take("metal76.jpg", "metal394.jpg")["training_sha256"],
            "metal394.jpg": take("metal76.jpg", "metal394.jpg")["validation_sha256"],
            "metal221.jpg": take("metal221.jpg", "metal11.jpg")["training_sha256"],
            "metal11.jpg": take("metal221.jpg", "metal11.jpg")["validation_sha256"],
        },
        "method": payload["method"],
        "coverage": {
            **payload["coverage"],
            "train_images_hashed_at_eight_orientations": 2016,
            "validation_images_compared_at_identity": 501,
            "oriented_hash_comparisons": 2016 * 501 * 8,
            "nearest_neighbor_cutoff": False,
            "sift_ge_15": sum(row["sift"]["ransac_inliers"] >= 15 for row in pairs),
            "sift_8_to_14": sum(8 <= row["sift"]["ransac_inliers"] < 15 for row in pairs),
            "sift_1_to_7": sum(1 <= row["sift"]["ransac_inliers"] < 8 for row in pairs),
            "sift_0": sum(row["sift"]["ransac_inliers"] == 0 for row in pairs),
            "unique_validation_images_in_review_band": len({row["validation_image"] for row in pairs}),
            "unique_training_images_in_review_band": len({row["training_image"] for row in pairs}),
            "prior_45_recovered_in_review_band": 45,
            "prior_six_confirmed_recovered": 6,
            "specified_dihedral_coverage": "complete",
        },
        "prior_confirmed_recovered": recovered,
        "newly_confirmed_same_photograph": newly_confirmed,
        "glass_cluster_eight_pairs": glass_pairs,
        "same_object_different_photograph": same_object,
        "newly_rejected_after_visual_review": newly_rejected,
        "trash130_trash131_targeted": {
            **compact(trash_measure),
            "in_zncc_review_band": False,
            "decision": "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
            "relation": "same_object_different_photograph",
            "rationale": "The same toothpaste tube at two distances. Best eight-orientation match is not a same-frame copy. Conservative grouping is required for an object-level leakage-safe split. Do not label the pair as identical images.",
            "orientations": trash_measure["orientations"],
        },
        "consolidated_confirmed_groups": {
            "groups": 8,
            "unique_training_images": unique_train,
            "unique_validation_images": unique_val,
            "unique_training_count": len(unique_train),
            "unique_validation_count": len(unique_val),
            "per_class_validation_omissions_if_option_A": per_class_val,
        },
        "visual_review_scope": {
            "all_pairs_with_sift_ge_8": 13,
            "glass_cluster_pairs": 8,
            "targeted_trash130_trash131": 1,
            "additional_confirm_band_pairs_inspected": ["plastic191.jpg/plastic411.jpg", "metal127.jpg/metal377.jpg"],
            "remaining_review_band_pairs_not_individually_viewed": 3001 - 13 - 8,
            "hash_only_pairs_not_individually_listed": payload["coverage"]["hash_only_below_review_zncc"],
        },
    }
    REGISTER.write_text(json.dumps(register, indent=2) + "\n")

    sheet(
        [
            ("data/trashNet-dataset/metal/metal390.jpg", "data/trashNet-dataset/metal/metal141.jpg", "NEW confirmed: metal390 train  |  metal141 val"),
            ("data/trashNet-dataset/paper/paper240.jpg", "data/trashNet-dataset/paper/paper306.jpg", "NEW confirmed: paper240 train  |  paper306 val"),
        ],
        SHEETS / "new_confirmed.png",
        "Newly confirmed same-photograph groups",
    )
    sheet(
        [
            ("data/trashNet-dataset/glass/glass187.jpg", "data/trashNet-dataset/glass/glass12.jpg", "UNRESOLVED: glass187 train  |  glass12 val"),
            ("data/trashNet-dataset/glass/glass13.jpg", "data/trashNet-dataset/glass/glass4.jpg", "DIFFERENT OBJECTS: glass13 train  |  glass4 val"),
            ("data/trashNet-dataset/glass/glass14.jpg", "data/trashNet-dataset/glass/glass4.jpg", "DIFFERENT OBJECTS: glass14 train  |  glass4 val"),
            ("data/trashNet-dataset/glass/glass180.jpg", "data/trashNet-dataset/glass/glass191.jpg", "UNRESOLVED: glass180 train  |  glass191 val"),
            ("data/trashNet-dataset/glass/glass187.jpg", "data/trashNet-dataset/glass/glass191.jpg", "UNRESOLVED: glass187 train  |  glass191 val"),
            ("data/trashNet-dataset/glass/glass187.jpg", "data/trashNet-dataset/glass/glass4.jpg", "UNRESOLVED: glass187 train  |  glass4 val"),
            ("data/trashNet-dataset/glass/glass188.jpg", "data/trashNet-dataset/glass/glass4.jpg", "DIFFERENT OBJECTS: glass188 train  |  glass4 val"),
            ("data/trashNet-dataset/glass/glass5.jpg", "data/trashNet-dataset/glass/glass4.jpg", "UNRESOLVED: glass5 train  |  glass4 val"),
        ],
        SHEETS / "glass_cluster.png",
        "Nine-image glass cluster, eight cross-split pairs",
    )
    sheet(
        [
            ("data/trashNet-dataset/trash/trash131.jpg", "data/trashNet-dataset/trash/trash130.jpg", "same object, different photo: trash131 train  |  trash130 val"),
            ("data/trashNet-dataset/glass/glass183.jpg", "data/trashNet-dataset/glass/glass2.jpg", "same object, different photo: glass183 train  |  glass2 val"),
            ("data/trashNet-dataset/plastic/plastic83.jpg", "data/trashNet-dataset/plastic/plastic90.jpg", "same object, different photo: plastic83 train  |  plastic90 val"),
            ("data/trashNet-dataset/plastic/plastic420.jpg", "data/trashNet-dataset/plastic/plastic411.jpg", "same object, different photo: plastic420 train  |  plastic411 val"),
        ],
        SHEETS / "same_object_separate.png",
        "Same-object different photographs, kept outside the glass cluster",
    )
    print("WROTE", REGISTER)
    print("trash130 best", trash_measure["best_orientation"], trash_measure["phash_distance"], trash_measure["dhash_distance"], round(trash_measure["zncc_32"], 4), trash_measure["sift"]["ransac_inliers"])


if __name__ == "__main__":
    main()
