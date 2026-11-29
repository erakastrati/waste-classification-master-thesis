"""Approved Household keep/exclude policy for EXP-008 Design A.

The original provenance file is read and never rewritten. Corrections are
recorded only in the EXP-008 manifests. Image files are not deleted.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from src.exp008.identity import canonical_image_path, decoded_pixel_sha256, sha256_file
from src.exp008.protocol import (
    CLASS_NAMES,
    CLASS_WEIGHT_FORMULA,
    COMBINED_TRAIN_N,
    EXPECTED_COMBINED_COUNTS,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    HOUSEHOLD_DIR,
    HOUSEHOLD_DISK_N,
    HOUSEHOLD_EXCLUDE_N,
    HOUSEHOLD_KEEP_COUNTS,
    HOUSEHOLD_KEEP_N,
    PROJECT_ROOT,
    PROVENANCE_JSONL,
    PROVENANCE_SHA256,
    TRASH_WEIGHT_DENOMINATOR,
    TRASH_WEIGHT_NUMERATOR,
)

POLICY_VERSION = "exp008-household-v1"
SAME_CLASS_REASON = "same_class_exact_duplicate_lexicographic_minimum"
WATER_GLASS = "data/comment10_corrected/household/glass/glass_beverage_bottles__Image_23.png"
WATER_PLASTIC = "data/comment10_corrected/household/plastic/plastic_water_bottles__Image_60.png"
COKE_GLASS = "data/comment10_corrected/household/glass/glass_beverage_bottles__Image_67.png"
COKE_PLASTIC = "data/comment10_corrected/household/plastic/plastic_soda_bottles__Image_148.png"
MIXED_METAL = "data/comment10_corrected/household/metal/aluminum_soda_cans__Image_250.png"
MIXED_PLASTIC = "data/comment10_corrected/household/plastic/plastic_soda_bottles__Image_68.png"

CROSS_CLASS_RULES = {
    frozenset({WATER_GLASS, WATER_PLASTIC}): {
        "policy_id": "keep_plastic_pet_water_bottles",
        "keep": WATER_PLASTIC,
        "exclusion_reason": "cross_class_exact_duplicate_glass_copy_of_pet_water_bottles",
        "content": "five labeled PET water bottles",
    },
    frozenset({COKE_GLASS, COKE_PLASTIC}): {
        "policy_id": "keep_glass_coca_cola_contour_bottles",
        "keep": COKE_GLASS,
        "exclusion_reason": "cross_class_exact_duplicate_plastic_copy_of_glass_bottles",
        "content": "Coca-Cola contour glass bottles with a cardboard carrier",
    },
    frozenset({MIXED_METAL, MIXED_PLASTIC}): {
        "policy_id": "exclude_ambiguous_mixed_object_composite",
        "keep": None,
        "exclusion_reason": "cross_class_ambiguous_mixed_object_composite",
        "content": "split image of glass contour bottles and an aluminum can",
    },
}


def _relative(path):
    return canonical_image_path(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())


def list_household_files():
    if not HOUSEHOLD_DIR.is_dir():
        raise FileNotFoundError(f"Corrected Household is missing: {HOUSEHOLD_DIR}")
    files = []
    for class_name in CLASS_NAMES:
        directory = HOUSEHOLD_DIR / class_name
        if class_name == "trash":
            if directory.exists():
                raise ValueError("Corrected Household has a trash directory")
            continue
        if not directory.is_dir():
            raise FileNotFoundError(f"Household class directory is missing: {directory}")
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() != ".png":
                raise ValueError(f"Unexpected Household file: {path}")
            files.append(_relative(path))
    if len(files) != len(set(files)):
        raise ValueError("Household inventory contains a repeated path")
    return files


def load_household_provenance():
    if sha256_file(PROVENANCE_JSONL) != PROVENANCE_SHA256:
        raise ValueError("Household provenance file hash changed; refusing to rewrite it")
    rows = {}
    keep = 0
    exclude = 0
    with PROVENANCE_JSONL.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if row.get("dataset") != "household":
                continue
            if row.get("duplicate_status") != "none":
                raise ValueError(f"Provenance duplicate_status is not none at line {line_number}")
            if row.get("mapping_rule") == "KEEP":
                keep += 1
                output_name = row.get("output_name")
                if not output_name:
                    raise ValueError(f"KEEP provenance row {line_number} has no output name")
                relative = canonical_image_path(
                    f"data/comment10_corrected/household/{output_name}"
                )
                if relative in rows:
                    raise ValueError(f"Repeated Household provenance output: {relative}")
                rows[relative] = {
                    "provenance_line": line_number,
                    "source_path": row.get("source_path"),
                    "original_category": row.get("original_category"),
                    "source_filename": row.get("source_filename"),
                    "rule_id": row.get("rule_id"),
                    "mapping_rule": "KEEP",
                    "output_name": output_name,
                    "provenance_duplicate_status": "none",
                    "provenance_exclusion_reason": None,
                    "provenance_final_target": row.get("final_target"),
                }
            elif row.get("mapping_rule") == "EXCLUDE":
                exclude += 1
            else:
                raise ValueError(f"Unexpected Household mapping rule at line {line_number}")
    if keep != HOUSEHOLD_DISK_N or exclude != 2750:
        raise ValueError(f"Household provenance keep/exclude is {keep}/{exclude}")
    return rows


def decide_group(members):
    """Return keep and exclude decisions for one exact-file group.

    members are dicts with path, original_label, and file_sha256. The caller
    guarantees that every member shares one file hash.
    """
    if len(members) < 2:
        raise ValueError("A duplicate group needs at least two files")
    labels = {member["original_label"] for member in members}
    paths = [member["path"] for member in members]
    if len(paths) != len(set(paths)):
        raise ValueError("A duplicate group repeats a path")
    ordered = sorted(members, key=lambda member: member["path"])
    if len(labels) == 1:
        label = next(iter(labels))
        kept = ordered[0]
        excluded = []
        for member in ordered[1:]:
            excluded.append({
                **member,
                "decision": "exclude",
                "corrected_label": None,
                "exclusion_reason": SAME_CLASS_REASON,
                "policy_id": "lexicographic_minimum_relative_path",
                "kept_path": kept["path"],
                "content": None,
            })
        return [{
            **kept,
            "decision": "keep",
            "corrected_label": label,
            "exclusion_reason": None,
            "policy_id": "lexicographic_minimum_relative_path",
            "kept_path": kept["path"],
            "content": None,
        }], excluded
    rule = CROSS_CLASS_RULES.get(frozenset(paths))
    if rule is None or len(members) != 2:
        raise ValueError(f"Unapproved cross-class duplicate group: {sorted(paths)}")
    keep_path = rule["keep"]
    kept_rows = []
    excluded = []
    for member in ordered:
        if member["path"] == keep_path:
            kept_rows.append({
                **member,
                "decision": "keep",
                "corrected_label": member["original_label"],
                "exclusion_reason": None,
                "policy_id": rule["policy_id"],
                "kept_path": keep_path,
                "content": rule["content"],
            })
        else:
            excluded.append({
                **member,
                "decision": "exclude",
                "corrected_label": None,
                "exclusion_reason": rule["exclusion_reason"],
                "policy_id": rule["policy_id"],
                "kept_path": keep_path,
                "content": rule["content"],
            })
    if keep_path is not None and len(kept_rows) != 1:
        raise ValueError(f"Cross-class keep path was not in the group: {keep_path}")
    if keep_path is None and kept_rows:
        raise ValueError("The mixed-object group produced a keep row")
    return kept_rows, excluded


def _identity(relative):
    path = PROJECT_ROOT / relative
    file_sha = sha256_file(path)
    pixel_sha, shape = decoded_pixel_sha256(path)
    return file_sha, pixel_sha, list(shape)


def build_household_records():
    files = list_household_files()
    provenance = load_household_provenance()
    if set(files) != set(provenance):
        missing = sorted(set(files) - set(provenance))[:5]
        extra = sorted(set(provenance) - set(files))[:5]
        raise ValueError(f"Household disk and provenance differ: missing {missing}, extra {extra}")
    grouped = defaultdict(list)
    for relative in files:
        label = Path(relative).parent.name
        if provenance[relative]["provenance_final_target"] != label:
            raise ValueError(f"Provenance target does not match the folder: {relative}")
        file_sha, pixel_sha, shape = _identity(relative)
        grouped[file_sha].append({
            "path": relative,
            "original_label": label,
            "file_sha256": file_sha,
            "pixel_sha256": pixel_sha,
            "pixel_shape": shape,
            "provenance": provenance[relative],
        })
    keep = []
    exclude = []
    for file_sha, members in grouped.items():
        if len(members) == 1:
            member = members[0]
            keep.append({
                **member,
                "decision": "keep",
                "corrected_label": member["original_label"],
                "exclusion_reason": None,
                "policy_id": "unique_file",
                "kept_path": member["path"],
                "group_size": 1,
                "content": None,
            })
            continue
        pixel_hashes = {member["pixel_sha256"] for member in members}
        if len(pixel_hashes) != 1:
            raise ValueError(f"Byte-identical group decoded to different pixels: {file_sha}")
        kept_rows, excluded_rows = decide_group(members)
        for row in kept_rows + excluded_rows:
            row["group_size"] = len(members)
        keep.extend(kept_rows)
        exclude.extend(excluded_rows)
    keep = sorted(keep, key=lambda row: row["path"])
    exclude = sorted(exclude, key=lambda row: row["path"])
    counts = dict(Counter(row["corrected_label"] for row in keep))
    for name in CLASS_NAMES:
        counts.setdefault(name, 0)
    if len(keep) != HOUSEHOLD_KEEP_N or counts != HOUSEHOLD_KEEP_COUNTS:
        raise ValueError(f"Household keep result is {len(keep)} {counts}")
    if len(exclude) != HOUSEHOLD_EXCLUDE_N:
        raise ValueError(f"Household exclude result is {len(exclude)}")
    if len(keep) + len(exclude) != HOUSEHOLD_DISK_N:
        raise ValueError("Keep and exclude do not cover the Household folder")
    return keep, exclude


def _json_line(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"


def class_weight_audit(counts):
    ordered = [counts[name] for name in CLASS_NAMES]
    total = sum(ordered)
    if total != COMBINED_TRAIN_N or counts != EXPECTED_COMBINED_COUNTS:
        raise ValueError(f"Training counts are {counts}, total {total}")
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        count = ordered[index]
        denominator = 6 * count
        weight = total / denominator
        if weight <= 0 or weight != weight or weight in (float("inf"), float("-inf")):
            raise ValueError(f"Class weight for {name} is not a finite positive number")
        rows.append({
            "index": index,
            "class": name,
            "count": count,
            "numerator": total,
            "denominator": denominator,
            "weight": weight,
            "weight_repr": repr(weight),
        })
    trash = rows[-1]
    if trash["numerator"] != TRASH_WEIGHT_NUMERATOR or trash["denominator"] != TRASH_WEIGHT_DENOMINATOR:
        raise ValueError("Trash weight fraction does not match the approved counts")
    if abs(trash["weight"] * trash["denominator"] - total) > 1e-9:
        raise ValueError("Trash weight does not reconstruct the training total")
    plastic = next(row for row in rows if row["class"] == "plastic")
    return {
        "enabled": True,
        "capped": False,
        "modified": False,
        "unweighted_arm": False,
        "formula": CLASS_WEIGHT_FORMULA,
        "total_training_images": total,
        "counts_by_class": dict(counts),
        "weights": rows,
        "weights_by_class": {row["class"]: row["weight"] for row in rows},
        "trash_weight": trash,
        "trash_to_plastic_weight_ratio": trash["weight"] / plastic["weight"],
        "keras_reduction": "sum_over_batch_size",
        "validation_loss": "unweighted",
        "validation_metrics": "unweighted",
        "interpretation": (
            "Trash has 110 training images, 1.70 percent of 6475. Its weight is "
            f"{trash['weight_repr']}, the unmodified value of 6475/(6*110). "
            "A trash example therefore contributes "
            f"{trash['weight'] / plastic['weight']:.6f} times as much as a plastic "
            "example to the summed weighted loss before division by the batch size. "
            "About one batch in two contains a trash image at batch size 32. "
            "The weighted training loss is not comparable to the unweighted "
            "validation loss. Precision, recall, F1, and the confusion matrix are "
            "computed from hard predictions and do not include the class weight. "
            "The EXP-005 weighting comparison does not estimate this EXP-008 effect."
        ),
    }


def _manifest_paths(path, expected_sha):
    if sha256_file(path) != expected_sha:
        raise ValueError(f"Manifest hash changed: {path}")
    paths = [
        canonical_image_path(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Manifest repeats a path: {path}")
    return paths


def build_training_rows(household_keep):
    from src.retraining.frozen_split_2026_11_21 import (
        FROZEN_EXPECTED_VAL_N,
        FROZEN_TRAIN_MANIFEST,
        FROZEN_TRAIN_SHA256,
        FROZEN_VAL_MANIFEST,
        FROZEN_VAL_SHA256,
    )

    train_paths = _manifest_paths(FROZEN_TRAIN_MANIFEST, FROZEN_TRAIN_SHA256)
    val_paths = _manifest_paths(FROZEN_VAL_MANIFEST, FROZEN_VAL_SHA256)
    if len(train_paths) != EXPECTED_TRAIN_N or len(val_paths) != FROZEN_EXPECTED_VAL_N:
        raise ValueError("TrashNet split size changed")
    labels = []
    for relative in train_paths:
        label = Path(relative).parent.name
        if label not in EXPECTED_TRAIN_COUNTS:
            raise ValueError(f"TrashNet path is outside the six classes: {relative}")
        labels.append(label)
    label_counts = dict(Counter(labels))
    if label_counts != EXPECTED_TRAIN_COUNTS:
        raise ValueError(f"TrashNet training counts are {label_counts}")
    rows = []
    for relative, label in zip(train_paths, labels):
        file_sha, pixel_sha, shape = _identity(relative)
        rows.append({
            "path": canonical_image_path(relative),
            "source": "trashnet_seed42_dedup_train",
            "original_label": label,
            "corrected_label": label,
            "file_sha256": file_sha,
            "pixel_sha256": pixel_sha,
            "pixel_shape": list(shape),
            "decision": "keep",
            "exclusion_reason": None,
            "policy_id": "approved_trashnet_training_manifest",
        })
    household_paths = {row["path"] for row in household_keep}
    if household_paths & {row["path"] for row in rows}:
        raise ValueError("A Household path is already in the TrashNet training manifest")
    if household_paths & {canonical_image_path(path) for path in val_paths}:
        raise ValueError("A kept Household path is in the validation manifest")
    for row in household_keep:
        rows.append({
            "path": row["path"],
            "source": "comment10_corrected_household",
            "original_label": row["original_label"],
            "corrected_label": row["corrected_label"],
            "file_sha256": row["file_sha256"],
            "pixel_sha256": row["pixel_sha256"],
            "pixel_shape": row["pixel_shape"],
            "decision": "keep",
            "exclusion_reason": None,
            "policy_id": row["policy_id"],
        })
    if len(rows) != COMBINED_TRAIN_N or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Design A training list is not the approved size")
    counts = dict(Counter(row["corrected_label"] for row in rows))
    weighting = class_weight_audit(counts)
    return rows, weighting


def write_jsonl(path, rows):
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text("".join(_json_line(row) for row in rows), encoding="utf-8")
    temporary.replace(destination)
    return sha256_file(destination)


def write_json(path, payload):
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return sha256_file(destination)


def manifest_hashes():
    from src.exp008.protocol import (
        EXCLUDE_JSONL,
        KEEP_JSONL,
        POLICY_JSON,
        TRAIN_JSONL,
    )

    return {
        "keep_jsonl_sha256": sha256_file(KEEP_JSONL),
        "exclude_jsonl_sha256": sha256_file(EXCLUDE_JSONL),
        "policy_json_sha256": sha256_file(POLICY_JSON),
        "train_jsonl_sha256": sha256_file(TRAIN_JSONL),
    }


def write_approved_manifests():
    """Write the immutable manifests once. Existing files are left unchanged."""
    from src.exp008.protocol import EXCLUDE_JSONL, KEEP_JSONL, POLICY_JSON, TRAIN_JSONL

    keep, exclude = build_household_records()
    training_rows, weighting = build_training_rows(keep)
    policy = {
        "policy_version": POLICY_VERSION,
        "design": "A",
        "original_provenance_modified": False,
        "original_provenance_sha256": PROVENANCE_SHA256,
        "image_files_deleted": False,
        "household_disk_n": HOUSEHOLD_DISK_N,
        "household_keep_n": len(keep),
        "household_exclude_n": len(exclude),
        "household_keep_counts": dict(HOUSEHOLD_KEEP_COUNTS),
        "trashnet_train_n": EXPECTED_TRAIN_N,
        "combined_train_n": len(training_rows),
        "combined_counts": dict(EXPECTED_COMBINED_COUNTS),
        "taco_replay": False,
        "realwaste_replay": False,
        "class_weight_audit": weighting,
        "same_class_rule": "keep the lexicographically smallest project-relative path",
        "cross_class_rules": {
            "pet_water_bottles": "keep plastic path; exclude glass path",
            "coca_cola_contour_bottles": "keep glass path; exclude plastic path",
            "mixed_object_composite": "exclude both paths",
        },
    }
    hashes = {
        "keep_jsonl_sha256": write_jsonl(KEEP_JSONL, keep),
        "exclude_jsonl_sha256": write_jsonl(EXCLUDE_JSONL, exclude),
        "train_jsonl_sha256": write_jsonl(TRAIN_JSONL, training_rows),
        "policy_json_sha256": write_json(POLICY_JSON, policy),
    }
    return hashes


def assert_pinned_manifests():
    from src.exp008.protocol import (
        EXCLUDE_JSONL_SHA256,
        KEEP_JSONL_SHA256,
        POLICY_JSON_SHA256,
        TRAIN_JSONL_SHA256,
    )

    actual = manifest_hashes()
    expected = {
        "keep_jsonl_sha256": KEEP_JSONL_SHA256,
        "exclude_jsonl_sha256": EXCLUDE_JSONL_SHA256,
        "policy_json_sha256": POLICY_JSON_SHA256,
        "train_jsonl_sha256": TRAIN_JSONL_SHA256,
    }
    if any(not value for value in expected.values()):
        raise ValueError("EXP-008 manifest hashes are not pinned")
    if actual != expected:
        raise ValueError(f"EXP-008 manifest hashes changed: {actual}")
    return actual
