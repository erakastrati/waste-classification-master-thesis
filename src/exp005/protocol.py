"""Approved EXP-005 settings. These constants describe the authorized design.

Nothing in this module reads the 600-image set or writes a training artifact.
"""

from pathlib import Path

from src.retraining.protocol import (
    ADAM_KWARGS,
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    IMAGE_SIZE,
    PROJECT_ROOT,
    TRAIN_MANIFEST,
    TRAINING_SEEDS,
    VAL_MANIFEST,
)

LOSS = "sparse_categorical_crossentropy"
METRICS = ["accuracy"]
MAX_EPOCHS = 15
LEARNING_RATE = 1e-5
EARLY_STOPPING_PATIENCE = 5
HEAD_TRAINABLE_PARAMETERS = 164742
BATCH_NORM_LAYERS = 49

TRAIN_TXT_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_TXT_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"

TACO_DIR = PROJECT_ROOT / "data/comment10_corrected/taco"
TACO_EXPECTED_N = 2827
TACO_EXPECTED_COUNTS = {
    "cardboard": 198,
    "glass": 163,
    "metal": 455,
    "paper": 105,
    "plastic": 747,
    "trash": 1159,
}
TACO_PATH_LIST_SHA256 = "9980e3527719e760381b00cef53320295ab5f0978101bc37810975ae0bfd783d"
HISTORICAL_TACO_DIR = PROJECT_ROOT / "data/taco-prepared"
HISTORICAL_TACO_SOURCE = PROJECT_ROOT / "data/taco"
HISTORICAL_TACO_RUN = PROJECT_ROOT / "experiments/EXP-005/runs/seed_42"
PRESERVED_CONTROL_RUN = PROJECT_ROOT / "experiments/EXP-005-control/runs/seed_42"
FORBIDDEN_DATASET_PREFIXES = (
    "data/taco-prepared/",
    "data/taco/",
)

PARENT_EXPERIMENT = "EXP-004"
PARENT_SHA256 = {
    42: "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2",
    123: "9454eca9908ff90322a149ae2ad267e9cf269fa55f8880cf32257b2a25b602c4",
    456: "95c4ba97c9d0bfe62d0c72d56b2d6d8cb39f1111f8948e87e27072c214f960ec",
}
HEAD_WEIGHTS = (
    ("dense", "kernel", (1280, 128), 163840),
    ("dense", "bias", (128,), 128),
    ("dense_1", "kernel", (128, 6), 768),
    ("dense_1", "bias", (6,), 6),
)
AUGMENTATION_LAYERS = (
    "random_flip",
    "random_rotation",
    "random_zoom",
    "random_contrast",
)

ARMS = ("taco", "trashnet_only")
WEIGHTED_ARM = "taco_weighted"
WEIGHTED_SEED = 42
CLASS_WEIGHT_FORMULA = "total_training_images / (6 * training_count[class])"
EXPECTED_COMBINED_COUNTS = {
    "cardboard": 521,
    "glass": 563,
    "metal": 782,
    "paper": 576,
    "plastic": 1132,
    "trash": 1269,
}
ARM_EXPERIMENT = {
    "taco": "EXP-005-corrected",
    "trashnet_only": "EXP-005-control",
    WEIGHTED_ARM: "EXP-005-weighted",
}
COMBINED_TRAIN_N = EXPECTED_TRAIN_N + TACO_EXPECTED_N

HELD_OUT_MARKERS = (
    "data/real_test_dataset",
    "data/taco-prepared/",
    "data/taco/",
    "results/real_world_test",
    "results/final_held_out_evaluation",
    "results/efficientnet_taco",
    "results/efficientnet_augmented",
    "results/efficientnet/",
    "experiments/EXP-005/runs/",
)
PROTECTED_PREFIXES = (
    "data/",
    "results/",
    "src/retraining/",
    "src/corrected_baselines/",
    "src/training/",
    "experiments/EXP-001/",
    "experiments/EXP-002/",
    "experiments/EXP-003/",
    "experiments/EXP-004/",
)

UNEQUAL_UPDATE_NOTE = (
    "The two arms share a maximum of 15 epochs and a patience of 5 epochs. "
    "Optimizer updates are unequal: the TACO arm has 4843 images and 152 steps "
    "per epoch, and the TrashNet-only arm has 2016 images and 63 steps per epoch. "
    "At a given epoch, each TrashNet training image has been presented once in both arms."
)

VALIDATION_NOTE = (
    "VALIDATION accuracy on the corrected 501-image TrashNet split. "
    "The same images selected the EXP-004 parent checkpoint. "
    "This is not independent test accuracy. "
    "The 600-image real-world set stays held out and is not scored here."
)

REPRODUCIBILITY = {
    "seed_function": "keras.utils.set_random_seed",
    "seed_effects": ["python", "numpy", "tensorflow"],
    "call_site": (
        "after authorization and before manifest use, model load, "
        "dataset construction, and fit"
    ),
    "operation_determinism": False,
    "bitwise_identical_results": False,
    "remaining_nondeterminism": (
        "TensorFlow operation determinism stays off, the same execution policy "
        "as EXP-004. The seeded Python, NumPy, and TensorFlow generators make a "
        "rerun follow the same random stream. They do not guarantee "
        "bitwise-identical weights when a kernel selects a non-deterministic "
        "algorithm. The training-order shuffle uses its own "
        "random.Random(training_seed). Augmentation and dropout follow the "
        "seeded global generators during fit. Parent weights are read from the "
        "EXP-004 checkpoint and are not redrawn."
    ),
}


def parent_checkpoint(training_seed):
    if training_seed not in PARENT_SHA256:
        raise ValueError(f"Training seed must be one of {tuple(PARENT_SHA256)}")
    return (
        PROJECT_ROOT
        / "experiments"
        / PARENT_EXPERIMENT
        / "runs"
        / f"seed_{training_seed}"
        / "published.keras"
    )


def uses_corrected_taco(arm):
    return arm in {"taco", WEIGHTED_ARM}


def build_class_weight_record(labels):
    """Balanced weights from the training labels only.

    The returned weight is the Python float passed to Keras. The numerator
    and denominator keep the exact ratio.
    """
    labels = [int(label) for label in labels]
    counts = [0] * len(CLASS_NAMES)
    for label in labels:
        if label < 0 or label >= len(CLASS_NAMES):
            raise ValueError(f"Label {label} is outside the six classes")
        counts[label] += 1
    expected = [EXPECTED_COMBINED_COUNTS[name] for name in CLASS_NAMES]
    total = len(labels)
    if total != COMBINED_TRAIN_N or counts != expected:
        raise ValueError(
            f"Class-weight counts are {counts}, total {total}; "
            f"expected {expected}, total {COMBINED_TRAIN_N}"
        )
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        denominator = len(CLASS_NAMES) * counts[index]
        weight = total / denominator
        rows.append({
            "index": index,
            "class": name,
            "count": counts[index],
            "numerator": total,
            "denominator": denominator,
            "weight": weight,
            "weight_repr": repr(weight),
        })
    return {
        "enabled": True,
        "formula": CLASS_WEIGHT_FORMULA,
        "total_training_images": total,
        "n_classes": len(CLASS_NAMES),
        "class_order": list(CLASS_NAMES),
        "counts_by_index": counts,
        "counts_by_class": {row["class"]: row["count"] for row in rows},
        "weights_by_class": {row["class"]: row["weight"] for row in rows},
        "weights": rows,
        "keras_reduction": "sum_over_batch_size",
        "training_loss": (
            "Each sample's sparse categorical cross-entropy is multiplied by "
            "its class weight. The batch loss divides that sum by the batch size."
        ),
        "validation_loss": "unweighted",
        "validation_metrics": "unweighted",
    }


def keras_fit_class_weight(record):
    if not record or not record.get("enabled"):
        return None
    return {row["index"]: row["weight"] for row in record["weights"]}


def run_directory(arm, training_seed):
    if arm not in ARM_EXPERIMENT:
        raise ValueError(f"Unknown arm {arm}")
    if arm == WEIGHTED_ARM and training_seed != WEIGHTED_SEED:
        raise ValueError("The class-weighted comparison is seed 42 only")
    if training_seed not in TRAINING_SEEDS:
        raise ValueError(f"Training seed must be one of {TRAINING_SEEDS}")
    return (
        PROJECT_ROOT
        / "experiments"
        / ARM_EXPERIMENT[arm]
        / "runs"
        / f"seed_{training_seed}"
    )


def steps_for(n_images):
    if n_images <= 0:
        raise ValueError("An epoch needs at least one image")
    return (n_images + BATCH_SIZE - 1) // BATCH_SIZE


def exposure_record(arm, n_images):
    steps = steps_for(n_images)
    trashnet = EXPECTED_TRAIN_N
    taco = TACO_EXPECTED_N if uses_corrected_taco(arm) else 0
    if uses_corrected_taco(arm) and n_images != trashnet + taco:
        raise ValueError(f"TACO arm has {n_images} images, expected {trashnet + taco}")
    if arm == "trashnet_only" and n_images != trashnet:
        raise ValueError(f"Control arm has {n_images} images, expected {trashnet}")
    return {
        "images_per_epoch": n_images,
        "trashnet_presentations_per_epoch": trashnet,
        "taco_presentations_per_epoch": taco,
        "optimizer_steps_per_epoch": steps,
        "max_epochs": MAX_EPOCHS,
        "max_optimizer_updates": steps * MAX_EPOCHS,
        "patience_epochs": EARLY_STOPPING_PATIENCE,
        "patience_optimizer_updates": steps * EARLY_STOPPING_PATIENCE,
        "epoch_matched_update_counts": "unequal",
        "note": UNEQUAL_UPDATE_NOTE,
    }
