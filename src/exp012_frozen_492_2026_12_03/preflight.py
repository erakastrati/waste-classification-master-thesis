"""Integrity gate for the isolated frozen-split EXP-012 study.

This module can build one probe model. It does not call fit and it does not
create a configuration directory.
"""

import json
import sys

import tensorflow as tf

from src.exp012_comment15.safety import (
    CHECKPOINT_KWARGS,
    EARLY_STOPPING_KWARGS,
    FULL_EPOCHS,
    FULL_RUNS,
    SELECTION_RULE,
    SHUFFLE_BUFFER_SIZE,
    TRAINING_SEED,
)
from src.exp012_frozen_492_2026_12_03.guards import (
    assert_metric_self_check,
    assert_study_output,
    free_bytes,
    pinned_hash_errors,
    sha256_file,
    train_source_errors,
    trashnet_image_paths,
    write_json,
)
from src.exp012_frozen_492_2026_12_03.protocol import (
    ACCEPTED_EXCLUSIONS,
    ACCEPTED_LIMITATIONS,
    CHECKPOINT,
    CLASS_NAMES,
    CONFIGS,
    EARLY_STOPPING,
    EXPECTED_HEAD_TRAINABLE_PARAMS,
    FROZEN_VALIDATION_OMISSIONS,
    FULL_RUNS_ROOT,
    HELD_OUT_MARKER,
    LABEL_CONFLICT_EXCLUSIONS,
    MINIMUM_FREE_BYTES,
    OUTPUT_ROOT,
    PREFLIGHT_REPORT,
    PROJECT_ROOT,
    SELECTION_RULE as PROTOCOL_SELECTION_RULE,
    SPLIT_SEED,
    STUDY_ID,
    TOOTHPASTE_TRAINING_PATH,
    VISUAL_COPY_EXCLUSIONS,
)
from src.models.efficientnet_model import build_efficientnet_model
from src.retraining.frozen_split_2026_11_21 import (
    FREEZE_ID,
    FREEZE_RECORD_SHA256,
    FROZEN_EXPECTED_TRAIN_COUNTS,
    FROZEN_EXPECTED_TRAIN_N,
    FROZEN_EXPECTED_VAL_COUNTS,
    FROZEN_EXPECTED_VAL_N,
    FROZEN_MANIFEST_DIR,
    FROZEN_TRAIN_SHA256,
    FROZEN_VAL_SHA256,
    OMITTED_VALIDATION_FILES,
    P038_PATHS,
    read_frozen_split,
)
from src.seed_study.protocol import (
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
)


def pin_cpu():
    devices = tf.config.list_physical_devices("GPU")
    if devices:
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError as exc:
            raise RuntimeError(f"Could not hide a GPU device: {exc}") from exc
    visible = [device.device_type for device in tf.config.list_logical_devices()]
    return visible


def parameter_count(weights):
    count = 0
    for weight in weights:
        size = 1
        for dim in weight.shape:
            size *= int(dim)
        count += size
    return count


def weight_digest(model):
    import hashlib

    digest = hashlib.sha256()
    for weight in model.trainable_weights:
        digest.update(tf.io.serialize_tensor(weight).numpy())
    return digest.hexdigest()


def probe_model(errors):
    visible = pin_cpu()
    if not visible or any(device != "CPU" for device in visible):
        errors.append(f"visible devices are {visible}")
        return
    tf.keras.utils.set_random_seed(TRAINING_SEED)
    model, base_model = build_efficientnet_model()
    first = weight_digest(model)
    tf.keras.utils.set_random_seed(TRAINING_SEED)
    model_again, _ = build_efficientnet_model()
    second = weight_digest(model_again)
    tf.keras.utils.set_random_seed(123)
    model_other, _ = build_efficientnet_model()
    other = weight_digest(model_other)
    if first != second:
        errors.append("seed 42 did not reproduce the initial trainable weights")
    if first == other:
        errors.append("seed 123 produced the same initial trainable weights as seed 42")
    if base_model.trainable or any(layer.trainable for layer in base_model.layers):
        errors.append("probe backbone is trainable")
    if parameter_count(base_model.trainable_weights) != 0:
        errors.append("probe backbone has trainable weights")
    head_params = parameter_count(model.trainable_weights)
    if head_params != EXPECTED_HEAD_TRAINABLE_PARAMS:
        errors.append(f"probe head has {head_params} parameters")
    if tuple(model.inputs[0].shape) != (None, 224, 224, 3):
        errors.append(f"probe input shape is {tuple(model.inputs[0].shape)}")
    layer_types = {type(layer).__name__ for layer in model.layers}
    if any(name.startswith("Random") for name in layer_types):
        errors.append(f"probe contains augmentation layers: {sorted(layer_types)}")
    del model, model_again, model_other


def check_split(errors):
    train_paths, val_paths = read_frozen_split()
    if len(train_paths) != 2016 or len(val_paths) != 492:
        errors.append(f"split counts are {len(train_paths)}/{len(val_paths)}")
    if set(train_paths) & set(val_paths):
        errors.append("train and validation paths overlap")
    if any(HELD_OUT_MARKER in path for path in train_paths + val_paths):
        errors.append("held-out marker is present in the frozen split")
    record_path = FROZEN_MANIFEST_DIR / "freeze_record.json"
    if sha256_file(record_path) != FREEZE_RECORD_SHA256:
        errors.append("freeze record hash does not match the frozen-split module")
        return train_paths, val_paths
    record = json.loads(record_path.read_text(encoding="utf-8"))
    manifests = record["manifests"]
    if manifests["train"]["sha256"] != FROZEN_TRAIN_SHA256 or manifests["train"]["count"] != 2016:
        errors.append("freeze record training manifest does not match the accepted hash")
    if manifests["validation"]["sha256"] != FROZEN_VAL_SHA256 or manifests["validation"]["count"] != 492:
        errors.append("freeze record validation manifest does not match the accepted hash")
    if tuple(record["lineage"]["excluded_validation_files_in_old_validation_order"]) != OMITTED_VALIDATION_FILES:
        errors.append("freeze record omissions differ from the module constant")
    if tuple(OMITTED_VALIDATION_FILES) != FROZEN_VALIDATION_OMISSIONS:
        errors.append("protocol omissions differ from the frozen-split module")
    membership = set(train_paths) | set(val_paths)
    if set(ACCEPTED_EXCLUSIONS) & membership:
        errors.append("an accepted exclusion is inside the frozen split")
    disk = trashnet_image_paths()
    outside = sorted(set(disk) - membership)
    if outside != sorted(ACCEPTED_EXCLUSIONS):
        errors.append(
            f"disk images outside the freeze are {len(outside)}; "
            f"the accepted exclusion set has {len(ACCEPTED_EXCLUSIONS)}"
        )
    missing_exclusions = [path for path in ACCEPTED_EXCLUSIONS if not (PROJECT_ROOT / path).is_file()]
    if missing_exclusions:
        errors.append(f"accepted exclusions missing on disk: {missing_exclusions}")
    for group in record["separation"]["confirmed_photograph_groups_training_kept_validation_omitted"]:
        if group["train"] not in train_paths or group["validation_omitted"] in membership:
            errors.append(f"photograph group is not train-kept and validation-omitted: {group}")
    for path in record["separation"]["P038_both_in_training"]:
        if path not in train_paths or path in val_paths:
            errors.append(f"P038 path is not training-only: {path}")
    if tuple(record["separation"]["P038_both_in_training"]) != P038_PATHS:
        errors.append("freeze record P038 paths differ from the module")
    toothpaste = record["separation"]["confirmed_toothpaste_pair"]
    if toothpaste["training"] != TOOTHPASTE_TRAINING_PATH or toothpaste["training"] not in train_paths:
        errors.append("toothpaste training image is not in frozen training")
    if toothpaste["omitted_validation"] in membership:
        errors.append("omitted toothpaste validation image entered the frozen split")
    if record["freeze_identifier"] != FREEZE_ID:
        errors.append("freeze identifier changed")
    if not record["lineage"]["training_byte_identical"]:
        errors.append("freeze record does not claim byte-identical training")
    return train_paths, val_paths


def check_historical_safeguards(errors):
    if (EXPECTED_TRAIN_N, EXPECTED_VAL_N) != (2022, 505):
        errors.append(f"historical seed-study counts are {EXPECTED_TRAIN_N}/{EXPECTED_VAL_N}")
    if EXPECTED_TRAIN_COUNTS["trash"] != 103 or EXPECTED_VAL_COUNTS["trash"] != 34:
        errors.append("historical trash counts changed")
    if TRAINING_SEED != 42 or FULL_EPOCHS != 15 or SHUFFLE_BUFFER_SIZE != 256:
        errors.append("historical runner seed, epoch budget, or shuffle buffer changed")
    if list(FULL_RUNS) != list(CONFIGS):
        errors.append("historical six configurations differ from this study's six configurations")
    if EARLY_STOPPING_KWARGS != EARLY_STOPPING or CHECKPOINT_KWARGS != CHECKPOINT:
        errors.append("historical callback settings differ from this study")
    if SELECTION_RULE != PROTOCOL_SELECTION_RULE:
        errors.append("historical selection rule text differs from this study")
    if (FROZEN_EXPECTED_TRAIN_N, FROZEN_EXPECTED_VAL_N) != (2016, 492):
        errors.append("active frozen-split constants are not 2016/492")
    if FROZEN_EXPECTED_TRAIN_COUNTS["trash"] != 110 or FROZEN_EXPECTED_VAL_COUNTS["trash"] != 26:
        errors.append("frozen trash counts changed")
    if SPLIT_SEED != 42:
        errors.append("study split seed is not 42")


def check_outputs(errors):
    assert_study_output(OUTPUT_ROOT)
    assert_study_output(PREFLIGHT_REPORT)
    if FULL_RUNS_ROOT.exists():
        present = sorted(path.name for path in FULL_RUNS_ROOT.iterdir())
        errors.append(f"full-run directory already exists and contains {present}")
    for config in CONFIGS:
        path = FULL_RUNS_ROOT / config["id"]
        assert_study_output(path)
        if path.exists():
            errors.append(f"configuration directory already exists: {path}")


def build_report(errors, train_paths, val_paths):
    from collections import Counter

    def counts(paths):
        return dict(sorted(Counter(path.split("/")[2] for path in paths).items()))

    decision = "GO" if not errors else "NO-GO"
    return {
        "study_id": STUDY_ID,
        "decision": decision,
        "replaces_historical_exp012": False,
        "authorizes_retraining_exp001_through_exp011": False,
        "official_table_19_updated": False,
        "thesis_document_updated": False,
        "held_out_600_opened": False,
        "split_regenerated": False,
        "previous_decision": (
            "NO-GO for replacing the historical EXP-012 study or retuning "
            "EXP-001 through EXP-011. This authorization is limited to an "
            "isolated versioned study."
        ),
        "class_names": list(CLASS_NAMES),
        "n_train": None if train_paths is None else len(train_paths),
        "n_validation": None if val_paths is None else len(val_paths),
        "train_class_counts": None if train_paths is None else counts(train_paths),
        "val_class_counts": None if val_paths is None else counts(val_paths),
        "train_manifest_sha256": FROZEN_TRAIN_SHA256,
        "validation_manifest_sha256": FROZEN_VAL_SHA256,
        "freeze_record_sha256": FREEZE_RECORD_SHA256,
        "freeze_id": FREEZE_ID,
        "training_seed": TRAINING_SEED,
        "split_seed": SPLIT_SEED,
        "configurations": list(CONFIGS),
        "class_weight": None,
        "augmentation": False,
        "accepted_exclusion_counts": {
            "label_conflict": len(LABEL_CONFLICT_EXCLUSIONS),
            "visual_copy": len(VISUAL_COPY_EXCLUSIONS),
            "frozen_validation_omission": len(FROZEN_VALIDATION_OMISSIONS),
        },
        "accepted_limitations": list(ACCEPTED_LIMITATIONS),
        "errors": errors,
    }


def main():
    errors = []
    errors.extend(pinned_hash_errors())
    errors.extend(train_source_errors())
    try:
        assert_metric_self_check()
    except RuntimeError as exc:
        errors.append(str(exc))
    check_historical_safeguards(errors)
    train_paths = None
    val_paths = None
    try:
        train_paths, val_paths = check_split(errors)
    except Exception as exc:
        errors.append(f"split verification failed: {exc}")
    try:
        check_outputs(errors)
    except Exception as exc:
        errors.append(str(exc))
    available = free_bytes()
    if available < MINIMUM_FREE_BYTES:
        errors.append(f"free disk space is {available} bytes")
    if not errors:
        try:
            probe_model(errors)
        except Exception as exc:
            errors.append(f"model probe failed: {exc}")
    report = build_report(errors, train_paths, val_paths)
    write_json(PREFLIGHT_REPORT, report)
    print(f"PREFLIGHT {report['decision']} errors={len(errors)} report={PREFLIGHT_REPORT}")
    for message in errors:
        print(f"FAIL {message}")
    return 0 if report["decision"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
