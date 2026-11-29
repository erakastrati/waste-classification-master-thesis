"""Approved EXP-007-corrected settings.

Nothing in this module reads the 600-image set or writes a training artifact.
"""

from pathlib import Path

from src.retraining.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    IMAGE_SIZE,
    PROJECT_ROOT,
)

LOSS = "sparse_categorical_crossentropy"
METRICS = ["accuracy"]
MAX_EPOCHS = 15
LEARNING_RATE = 1e-5
EARLY_STOPPING_PATIENCE = 5
HEAD_TRAINABLE_PARAMETERS = 164742
BATCH_NORM_LAYERS = 49
TRAINING_SEED = 42

TRAIN_TXT_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_TXT_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"

REALWASTE_DIR = PROJECT_ROOT / "data/comment10_corrected/realwaste"
REALWASTE_EXPECTED_N = 3587
REALWASTE_EXPECTED_COUNTS = {
    "cardboard": 461,
    "glass": 420,
    "metal": 790,
    "paper": 500,
    "plastic": 921,
    "trash": 495,
}
REALWASTE_PATH_LIST_SHA256 = (
    "97b90fb0bc782c0f74ab473ee187f3f72419de6490c2840e939c83b37b1be26b"
)
PROVENANCE_JSONL = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/comment10_implementation/provenance.jsonl"
)
PROVENANCE_SHA256 = "b762280e67e8677ab256bee08f8cd0a4bbcededbd88d0474d9d5749ceb6a6721"
REALWASTE_PROVENANCE_ROWS = 3905
REALWASTE_KEEP_ROWS = 3587
REALWASTE_EXCLUDE_ROWS = 318
TEXTILE_EXCLUSION_REASON = "approved_exclude_textile"

PARENT_EXPERIMENT = "EXP-005-weighted"
PARENT_RELATIVE = "experiments/EXP-005-weighted/runs/seed_42/best.keras"
PARENT_SHA256 = "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e"
FORBIDDEN_PARENTS = {
    "experiments/EXP-005-corrected/runs/seed_42/best.keras": (
        "12bc5447d05c2eeb08709e614106e459760608144eb0d02b79806824df33f62a"
    ),
    "experiments/EXP-005/runs/seed_42/best.keras": (
        "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10"
    ),
    "experiments/EXP-005-control/runs/seed_42/best.keras": (
        "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879"
    ),
    "experiments/EXP-004/runs/seed_42/published.keras": (
        "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2"
    ),
    "results/efficientnet_taco/efficientnet_taco.keras": (
        "1d8f3d6c21a8a9d0f0b6adfaed8a627ffac18338f0801167176bb3405514e5be"
    ),
    "results/efficientnet_realwaste/efficientnet_realwaste.keras": (
        "cd25d480aa3116ae9b6e6bd810aea431b3c673c8d1797ea2432fc9d50085c1c3"
    ),
}

CLASS_WEIGHT_FORMULA = "total_training_images / (6 * training_count[class])"
EXPECTED_COMBINED_COUNTS = {
    "cardboard": 784,
    "glass": 820,
    "metal": 1117,
    "paper": 971,
    "plastic": 1306,
    "trash": 605,
}
COMBINED_TRAIN_N = EXPECTED_TRAIN_N + REALWASTE_EXPECTED_N
EXPERIMENT = "EXP-007-corrected"
RUN_RELATIVE = "experiments/EXP-007-corrected/runs/seed_42"

FORBIDDEN_DATASET_PREFIXES = (
    "data/realwaste-prepared/",
    "data/taco-prepared/",
    "data/taco/",
    "data/comment10_corrected/taco/",
)
HELD_OUT_MARKERS = (
    "data/real_test_dataset",
    "results/real_world_test",
    "results/final_held_out_evaluation",
    "results/efficientnet_taco",
    "results/efficientnet_realwaste",
    "results/efficientnet_augmented",
    "results/efficientnet/",
)

AUGMENTATION = {
    "random_flip": {"mode": "horizontal", "seed": 42},
    "random_rotation": {"factor": [-0.15, 0.15], "seed": 42},
    "random_zoom": {"height_factor": 0.15, "width_factor": None, "seed": 42},
    "random_contrast": {"factor": [0, 0.2], "seed": 42},
}
HEAD_DROPOUT_RATE = 0.3

VALIDATION_NOTE = (
    "VALIDATION accuracy on the corrected 501-image TrashNet split. "
    "The same images selected the EXP-004 checkpoint and the EXP-005-weighted parent. "
    "This is not independent test accuracy. "
    "The 600-image real-world set stays held out and is not scored here."
)
EXPOSURE_NOTE = (
    "Each epoch presents the 2016 approved TrashNet training images and the "
    "3587 corrected RealWaste images once. TACO crops are not replayed. "
    "The parent checkpoint already contains the EXP-005-weighted TACO fine-tune. "
    "A maximum of 15 epochs is 2640 Adam updates. Patience of 5 epochs is 880 updates."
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
        "as EXP-004 and EXP-005. The seeded Python, NumPy, and TensorFlow "
        "generators make a rerun follow the same random stream. They do not "
        "guarantee bitwise-identical weights when a kernel selects a "
        "non-deterministic algorithm. The training-order shuffle uses its own "
        "random.Random(42). Augmentation and dropout follow the seeded global "
        "generators during fit. Parent weights are read from the "
        "EXP-005-weighted checkpoint and are not redrawn."
    ),
}

# Same candidate and review cutoffs as src/data_audit/check_duplicates.py.
NEAR_DUPLICATE_HASH_T = 10
NEAR_DUPLICATE_CONFIRM_ZNCC = 0.90
NEAR_DUPLICATE_REVIEW_ZNCC = 0.75


def parent_checkpoint():
    return PROJECT_ROOT / PARENT_RELATIVE


def run_directory(training_seed=TRAINING_SEED):
    if int(training_seed) != TRAINING_SEED:
        raise ValueError("EXP-007-corrected is seed 42 only")
    return PROJECT_ROOT / RUN_RELATIVE


def steps_for(n_images):
    if n_images <= 0:
        raise ValueError("An epoch needs at least one image")
    return (n_images + BATCH_SIZE - 1) // BATCH_SIZE


def exposure_record(n_images):
    steps = steps_for(n_images)
    if n_images != COMBINED_TRAIN_N:
        raise ValueError(f"EXP-007 has {n_images} images, expected {COMBINED_TRAIN_N}")
    return {
        "images_per_epoch": n_images,
        "trashnet_presentations_per_epoch": EXPECTED_TRAIN_N,
        "realwaste_presentations_per_epoch": REALWASTE_EXPECTED_N,
        "taco_presentations_per_epoch": 0,
        "taco_replay": False,
        "optimizer_steps_per_epoch": steps,
        "max_epochs": MAX_EPOCHS,
        "max_optimizer_updates": steps * MAX_EPOCHS,
        "patience_epochs": EARLY_STOPPING_PATIENCE,
        "patience_optimizer_updates": steps * EARLY_STOPPING_PATIENCE,
        "note": EXPOSURE_NOTE,
    }


def build_class_weight_record(labels):
    """Balanced weights from the training labels only."""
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
        "sampler": None,
        "training_loss": (
            "Each sample's sparse categorical cross-entropy is multiplied by "
            "its class weight. The batch loss divides that sum by the batch size."
        ),
        "validation_loss": "unweighted",
        "validation_metrics": "unweighted",
    }


def keras_fit_class_weight(record):
    if not record or not record.get("enabled"):
        raise ValueError("EXP-007-corrected requires class weights")
    return {row["index"]: row["weight"] for row in record["weights"]}
