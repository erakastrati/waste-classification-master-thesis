"""Run records for the corrected EXP-001 through EXP-004 comparison.

Writing these files does not change a fit call, a seed, or a checkpoint rule.
This module does not read the historical 78-image set or the 600-image set.
"""

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from src.corrected_baselines.metrics import validation_metrics
from src.corrected_baselines.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    EVALUATED_FILE,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    IMAGE_SIZE,
    PHASE1_EPOCHS,
    PHASE1_LEARNING_RATE,
    PHASE2_EPOCHS,
    PHASE2_LEARNING_RATE,
    PROJECT_ROOT,
    REPORT_NOTE,
    SELECTION_RULE,
    COMPARISON_NAME,
    HISTORICAL_MANIFEST_DIR,
    HISTORICAL_VAL_TXT_SHA256,
    TRAIN_MANIFEST,
    TRAIN_TXT_SHA256,
    VAL_MANIFEST,
    VAL_TXT_SHA256,
)
# Same absolute tolerance write_predictions uses before saving a row.
PROBABILITY_SUM_ATOL = 1e-4
PROBABILITY_COLUMNS = tuple(f"prob_{name}" for name in CLASS_NAMES)
PREDICTION_COLUMNS = (
    "index",
    "path",
    "true_index",
    "predicted_index",
    "true_class",
    "predicted_class",
    *PROBABILITY_COLUMNS,
)
HISTORY_KEYS = ("loss", "accuracy", "val_loss", "val_accuracy", "learning_rate")
ADAM_DEFAULTS = {
    "name": "Adam",
    "beta_1": 0.9,
    "beta_2": 0.999,
    "epsilon": 1e-7,
    "amsgrad": False,
}


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _class_counts(paths):
    return dict(Counter(path.split("/")[2] for path in paths))


def dataset_provenance(train_paths, val_paths, training_seed):
    """Hash the approved manifests and record the membership this run used."""
    train_hash = sha256_file(TRAIN_MANIFEST)
    val_hash = sha256_file(VAL_MANIFEST)
    if val_hash == HISTORICAL_VAL_TXT_SHA256:
        raise RuntimeError("Refusing the historical 501-image validation manifest")
    if train_hash != TRAIN_TXT_SHA256 or val_hash != VAL_TXT_SHA256:
        raise RuntimeError("Manifest hash does not match the frozen 2016/492 split")
    train_counts = _class_counts(train_paths)
    val_counts = _class_counts(val_paths)
    if len(train_paths) != EXPECTED_TRAIN_N or train_counts != EXPECTED_TRAIN_COUNTS:
        raise RuntimeError("Training membership does not match the approved split")
    if len(val_paths) != EXPECTED_VAL_N or val_counts != EXPECTED_VAL_COUNTS:
        raise RuntimeError("Validation membership does not match the approved split")
    return {
        "train_manifest": TRAIN_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
        "val_manifest": VAL_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
        "train_txt_sha256": train_hash,
        "val_txt_sha256": val_hash,
        "manifest_seed": 42,
        "training_seed": int(training_seed),
        "training_seed_redraws_split": False,
        "n_train": len(train_paths),
        "n_validation": len(val_paths),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "validation_order": "val.txt order",
    }


def environment_record():
    import keras
    import tensorflow as tf

    devices = [
        {"type": device.device_type, "name": device.name}
        for device in tf.config.list_physical_devices()
    ]
    return {
        "python": sys.version,
        "python_version": platform.python_version(),
        "numpy": np.__version__,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "system": platform.system(),
        "devices": devices,
        "TF_DETERMINISTIC_OPS": os.environ.get("TF_DETERMINISTIC_OPS"),
        "TF_CUDNN_DETERMINISTIC": os.environ.get("TF_CUDNN_DETERMINISTIC"),
        "op_determinism_enabled": False,
        "tf_data_pipeline_deterministic": True,
        "bit_for_bit_guarantee": False,
    }


def configuration(experiment, training_seed):
    """Static training record. It does not alter the constants it describes."""
    if experiment not in SELECTION_RULE:
        raise ValueError(f"Unknown experiment {experiment}")
    shared = {
        "comparison": COMPARISON_NAME,
        "experiment": experiment,
        "training_seed": int(training_seed),
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "loss": "sparse_categorical_crossentropy",
        "label_smoothing": None,
        "metrics": ["accuracy"],
        "class_weight": None,
        "training_shuffle": "full index list shuffled by random.Random(training_seed) every epoch",
        "validation_order": "sorted val.txt",
        "selection_rule": SELECTION_RULE[experiment],
        "evaluated_file": EVALUATED_FILE[experiment],
        "metric_set": "VALIDATION",
    }
    if experiment == "EXP-001":
        shared.update({
            "architecture": (
                "Sequential CNN, input 224x224x3, Conv2D 32/64/128 with 3x3 relu "
                "and MaxPool 2x2, GlobalAveragePooling2D, Dense 128 relu, "
                "Dropout 0.3, Dense 6 softmax"
            ),
            "initialization": "keras.utils.set_random_seed(training_seed) before build",
            "preprocessing": "pixel values divided by 255",
            "augmentation": None,
            "optimizer": {**ADAM_DEFAULTS, "construction": "optimizer='adam'", "learning_rate": PHASE1_LEARNING_RATE},
            "phases": [{"phase": 1, "max_epochs": PHASE1_EPOCHS, "learning_rate": PHASE1_LEARNING_RATE}],
            "batch_normalization": "The CNN has no batch-norm layers.",
            "early_stopping": None,
            "checkpoint": None,
        })
    elif experiment == "EXP-002":
        shared.update({
            "architecture": (
                "MobileNetV2 include_top=False, ImageNet weights, input 224x224x3; "
                "GlobalAveragePooling2D, Dense 128 relu, Dropout 0.3, Dense 6 softmax"
            ),
            "initialization": "keras.utils.set_random_seed(training_seed) before build; base weights are ImageNet",
            "preprocessing": "MobileNetV2 preprocess_input, TensorFlow mode: x/127.5 - 1",
            "augmentation": None,
            "optimizer": ADAM_DEFAULTS,
            "phases": [
                {
                    "phase": 1,
                    "max_epochs": PHASE1_EPOCHS,
                    "learning_rate": PHASE1_LEARNING_RATE,
                    "base_trainable": False,
                },
                {
                    "phase": 2,
                    "max_epochs": PHASE2_EPOCHS,
                    "learning_rate": PHASE2_LEARNING_RATE,
                    "unfreeze_last_n": 30,
                    "batch_norm_in_unfrozen_tail": "left trainable",
                },
            ],
            "batch_normalization": (
                "Phase 1 freezes the whole base. Phase 2 unfreezes the last 30 "
                "layers and leaves batch-norm layers inside that tail trainable. "
                "The original graph calls the base with training=False; fit "
                "supplies its own training flag, so those layers can update."
            ),
            "early_stopping": {
                "monitor": "val_accuracy",
                "patience": 5,
                "restore_best_weights": True,
                "shared_across_phases": True,
            },
            "checkpoint": {
                "file": "best.keras",
                "monitor": "val_accuracy",
                "mode": "max",
                "save_best_only": True,
                "shared_across_phases": True,
                "tie": "an equal val_accuracy does not replace the file",
                "preserved_phase_files": ["phase1_best.keras", "phase2_best.keras"],
                "phase_files_do_not_select": True,
            },
        })
    else:
        shared.update({
            "architecture": (
                "EfficientNetB0 include_top=False, ImageNet weights, input 224x224x3; "
                "GlobalAveragePooling2D, Dense 128 relu, Dropout 0.3, Dense 6 softmax"
            ),
            "initialization": "keras.utils.set_random_seed(training_seed) before build; base weights are ImageNet",
            "preprocessing": (
                "decode, bilinear resize to 224, keras EfficientNet preprocess_input "
                "(no-op). The model stem rescales by 1/255 and applies ImageNet normalization."
            ),
            "augmentation": None if experiment == "EXP-003" else {
                "RandomFlip": "horizontal",
                "RandomRotation": {
                    "factor": 0.15,
                    "semantics": (
                        "Installed Keras RandomRotation treats a float factor as a "
                        "fraction of one full turn and multiplies each bound by 360. "
                        "factor 0.15 is -54 to +54 degrees."
                    ),
                    "range_degrees": [-54.0, 54.0],
                },
                "RandomZoom": {"height_factor": 0.15, "width_factor": None},
                "RandomContrast": {"factor": [0.0, 0.2], "effect": "0% to +20%, not plus or minus 20%"},
                "seed": "each augmentation layer receives training_seed",
                "active": "training only",
            },
            "optimizer": ADAM_DEFAULTS,
            "phases": [
                {
                    "phase": 1,
                    "max_epochs": PHASE1_EPOCHS,
                    "learning_rate": PHASE1_LEARNING_RATE,
                    "base_trainable": False,
                },
                {
                    "phase": 2,
                    "max_epochs": PHASE2_EPOCHS,
                    "learning_rate": PHASE2_LEARNING_RATE,
                    "unfreeze_last_n": 30,
                    "batch_norm": "every base batch-norm layer set trainable false before compile",
                },
            ],
            "batch_normalization": (
                "Phase 1 freezes the whole base. Phase 2 unfreezes the last 30 "
                "layers, then sets every base batch-norm layer trainable false "
                "before the phase-2 compile. The base is called with no training "
                "keyword."
            ),
            "early_stopping": {
                "monitor": "val_accuracy",
                "patience": 5,
                "restore_best_weights": True,
                "new_object_each_phase": True,
            },
            "checkpoint": {
                "files": ["phase1_best.keras", "phase2_best.keras", "published.keras"],
                "monitor": "val_accuracy",
                "mode": "max",
                "save_best_only": True,
                "separate_phase_objects": True,
                "tie": "equal val_accuracy keeps phase 1",
            },
        })
    return shared


def git_provenance():
    """Read the repository revision when a training run starts.

    The commit is not stored in this source file. A clean worktree matches
    the committed revision; any tracked change means it does not.
    """
    def _git(args):
        completed = subprocess.run(
            args,
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout

    try:
        sha = _git(["git", "rev-parse", "HEAD"]).strip()
        status = _git(["git", "status", "--porcelain", "--untracked-files=all"])
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        return {
            "commit": None,
            "dirty": None,
            "matches_committed_revision": False,
            "error": str(detail).strip() or exc.__class__.__name__,
        }
    full_sha = len(sha) == 40 and all(character in "0123456789abcdef" for character in sha)
    if not full_sha:
        return {
            "commit": sha or None,
            "dirty": None,
            "matches_committed_revision": False,
            "error": "git rev-parse HEAD did not return a full SHA",
        }
    dirty = bool(status.strip())
    return {
        "commit": sha,
        "dirty": dirty,
        "matches_committed_revision": not dirty,
        "status": status,
    }


def write_run_header(run_dir, experiment, training_seed, train_paths, val_paths):
    run_dir = Path(run_dir)
    config = configuration(experiment, training_seed)
    config["provenance"] = dataset_provenance(train_paths, val_paths, training_seed)
    config["git"] = git_provenance()
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "environment.json", environment_record())
    write_status(run_dir / "status.json", "running")
    return config


def write_status(path, state, exception=None):
    if state not in {"running", "completed", "failed", "interrupted"}:
        raise ValueError(f"Unknown run state {state}")
    payload = {"state": state}
    if exception is not None:
        payload["exception_type"] = type(exception).__name__
        payload["exception"] = f"{type(exception).__name__}: {exception}"
        payload["traceback"] = traceback.format_exc()
    write_json(path, payload)


def mark_run_stopped(run_dir, exception):
    """Record a failed or interrupted run. This never writes completed."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return
    state = "interrupted" if isinstance(exception, (KeyboardInterrupt, SystemExit)) else "failed"
    try:
        write_status(run_dir / "status.json", state, exception=exception)
    except Exception:
        return


def selected_checkpoint_record(run_dir, checkpoint_path, source_path=None):
    """Hash the checkpoint that evaluation loads. A historical path is refused."""
    run_dir = Path(run_dir).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    relative_dir = run_dir.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if not run_dir.name.endswith("_freeze_2026_11_21"):
        raise RuntimeError(f"Refusing a historical run directory: {relative_dir}")
    if checkpoint_path.parent != run_dir:
        raise RuntimeError("Evaluation checkpoint is outside the clean run directory")
    digest = sha256_file(checkpoint_path)
    if digest in {
        "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2",
        "9454eca9908ff90322a149ae2ad267e9cf269fa55f8880cf32257b2a25b602c4",
        "95c4ba97c9d0bfe62d0c72d56b2d6d8cb39f1111f8948e87e27072c214f960ec",
    }:
        raise RuntimeError("Refusing a historical EXP-004 checkpoint")
    record = {
        "evaluated_file": checkpoint_path.name,
        "relative_path": checkpoint_path.relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "sha256": digest,
    }
    if source_path is not None:
        source_path = Path(source_path).resolve()
        if source_path.parent != run_dir:
            raise RuntimeError("Phase checkpoint is outside the clean run directory")
        source_digest = sha256_file(source_path)
        if source_digest != digest:
            raise RuntimeError("Published bytes differ from the selected phase checkpoint")
        record["source_file"] = source_path.name
        record["source_sha256"] = source_digest
    return record


def normalize_repo_relative(value):
    """Return one repository-relative posix path.

    Absolute paths and parent segments are rejected. ``.`` and empty segments
    are removed, so ``./data//trashNet-dataset/cardboard/cardboard101.jpg``
    is the same path as the manifest line. The path is not resolved on disk.
    """
    if not isinstance(value, str):
        raise RuntimeError(f"Prediction path is not text: {value!r}")
    text = value.strip().replace("\\", "/")
    if not text:
        raise RuntimeError("Prediction path is empty")
    if text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise RuntimeError(f"Prediction path is absolute: {value}")
    parts = []
    for part in text.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise RuntimeError(f"Prediction path escapes the repository: {value}")
        parts.append(part)
    if not parts:
        raise RuntimeError("Prediction path is empty")
    return "/".join(parts)


def _manifest_paths(path):
    paths = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if relative:
            paths.append(normalize_repo_relative(relative))
    return paths


def assert_predictions_match_frozen_validation(path):
    """Require the prediction table to be the frozen 492-image validation list.

    Rows must follow val.txt order. A training path, a historical 501-image
    validation path, a duplicate, or a probability that is non-finite, outside
    [0, 1], or more than PROBABILITY_SUM_ATOL away from a unit sum is rejected.
    """
    frozen = _manifest_paths(VAL_MANIFEST)
    if len(frozen) != EXPECTED_VAL_N or len(set(frozen)) != len(frozen):
        raise RuntimeError("Frozen validation manifest is not 492 unique paths")
    training = set(_manifest_paths(TRAIN_MANIFEST))
    historical_only = set(_manifest_paths(HISTORICAL_MANIFEST_DIR / "val.txt")) - set(frozen)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            raise RuntimeError(
                f"Prediction columns are not the approved class order: {reader.fieldnames}"
            )
        rows = list(reader)
    observed = []
    for index, row in enumerate(rows):
        if int(row["index"]) != index:
            raise RuntimeError(f"Prediction index left val.txt order at row {index}")
        relative = normalize_repo_relative(row["path"])
        if relative in training:
            raise RuntimeError(f"Prediction path is a training image: {relative}")
        if relative in historical_only:
            raise RuntimeError(f"Prediction path is a historical validation entry: {relative}")
        observed.append(relative)
        class_name = relative.split("/")[2] if relative.count("/") >= 2 else ""
        if class_name not in CLASS_TO_INDEX:
            raise RuntimeError(f"Prediction path is outside the six-class table: {relative}")
        expected_index = CLASS_TO_INDEX[class_name]
        if int(row["true_index"]) != expected_index or row["true_class"] != CLASS_NAMES[expected_index]:
            raise RuntimeError(f"True class does not match the manifest path at row {index}")
        try:
            predicted_index = int(row["predicted_index"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Predicted class is invalid at row {index}") from exc
        if predicted_index not in range(len(CLASS_NAMES)) or row["predicted_class"] != CLASS_NAMES[predicted_index]:
            raise RuntimeError(f"Predicted class is outside the approved class order at row {index}")
        values = []
        for column in PROBABILITY_COLUMNS:
            try:
                value = float(row[column])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Probability is invalid at row {index}") from exc
            if not math.isfinite(value):
                raise RuntimeError(f"Probability is not finite at row {index}")
            if value < 0.0 or value > 1.0:
                raise RuntimeError(f"Probability is outside [0, 1] at row {index}")
            values.append(value)
        if abs(sum(values) - 1.0) > PROBABILITY_SUM_ATOL:
            raise RuntimeError(
                f"Probabilities do not sum to 1 within {PROBABILITY_SUM_ATOL} at row {index}"
            )
        winner = 0
        for candidate, value in enumerate(values):
            if value > values[winner]:
                winner = candidate
        if predicted_index != winner:
            raise RuntimeError(f"Predicted class does not match the probability columns at row {index}")
    if len(observed) != len(set(observed)):
        raise RuntimeError("Prediction paths contain a duplicate")
    missing = [item for item in frozen if item not in set(observed)]
    extra = [item for item in observed if item not in set(frozen)]
    if missing:
        raise RuntimeError("Prediction paths are missing a frozen validation entry")
    if extra:
        raise RuntimeError("Prediction paths contain an entry outside the frozen validation manifest")
    if observed != frozen:
        raise RuntimeError(
            "Prediction paths are not the frozen 492-image validation manifest in val.txt order"
        )
    return rows


class StrictBest:
    """First strict maximum. An equal value does not replace the current best."""

    def __init__(self):
        self.value = float("-inf")
        self.identity = None

    def observe(self, identity, value):
        value = float(value)
        if value > self.value:
            self.value = value
            self.identity = identity
            return True
        return False


def optimizer_learning_rate(model):
    """Read the optimizer value. This does not change the optimizer."""
    value = model.optimizer.learning_rate
    if hasattr(value, "numpy"):
        value = value.numpy()
    return float(value)


def assert_run_integrity(run_dir, experiment, require_completed):
    """Read a clean run back from disk and reject a partial or historical result."""
    run_dir = Path(run_dir).resolve()
    relative_dir = run_dir.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if not run_dir.name.endswith("_freeze_2026_11_21"):
        raise RuntimeError(f"Refusing a historical seed directory: {relative_dir}")
    required = (
        "config.json",
        "environment.json",
        "history.json",
        "selection.json",
        "val_predictions.csv",
        "evaluation.json",
        "warnings.txt",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Run is missing {missing}")
    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    state = status.get("state")
    if require_completed and state != "completed":
        raise RuntimeError(f"Run status is {state}, not completed")
    if not require_completed and state in {"completed", "failed", "interrupted"}:
        raise RuntimeError(f"Refusing to complete a run whose status is {state}")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    provenance = config.get("provenance") or {}
    if (
        provenance.get("train_txt_sha256") != TRAIN_TXT_SHA256
        or provenance.get("val_txt_sha256") != VAL_TXT_SHA256
        or provenance.get("n_validation") != EXPECTED_VAL_N
        or provenance.get("n_train") != EXPECTED_TRAIN_N
    ):
        raise RuntimeError("Run provenance is not the frozen 2016/492 split")
    if provenance.get("val_txt_sha256") == HISTORICAL_VAL_TXT_SHA256 or provenance.get("n_validation") == 501:
        raise RuntimeError("Refusing a historical 501-image result")
    if config.get("experiment") != experiment or config.get("comparison") != COMPARISON_NAME:
        raise RuntimeError("Run configuration does not match the frozen comparison")
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    if evaluation.get("n_validation") != EXPECTED_VAL_N or evaluation.get("comparison") != COMPARISON_NAME:
        raise RuntimeError("Evaluation is not a frozen 492-image result")
    if evaluation.get("experiment") != experiment:
        raise RuntimeError("Evaluation experiment does not match the run directory")
    expected_name = EVALUATED_FILE[experiment]
    relative = selection.get("relative_path")
    if not relative or Path(relative).name != expected_name or "_freeze_2026_11_21/" not in relative:
        raise RuntimeError("Selection does not name the clean evaluated checkpoint")
    checkpoint = (PROJECT_ROOT / relative).resolve()
    if checkpoint.parent != run_dir or not checkpoint.is_file():
        raise RuntimeError("Evaluated checkpoint is not the file inside this clean run")
    digest = sha256_file(checkpoint)
    if digest != selection.get("sha256") or evaluation.get("checkpoint_sha256") != digest:
        raise RuntimeError("Recorded checkpoint SHA-256 does not match the checkpoint bytes")
    if selection.get("evaluated_file") != expected_name:
        raise RuntimeError("Selection evaluated file is ambiguous")
    if selection.get("source_sha256") not in (None, digest):
        raise RuntimeError("Selected phase checkpoint does not match the evaluated bytes")
    assert_predictions_match_frozen_validation(run_dir / "val_predictions.csv")
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    if not history.get("epochs"):
        raise RuntimeError("History has no completed epochs")
    _assert_history_evidence(history, experiment, selection)
    _assert_timing(run_dir, history, experiment)
    _assert_phase_checkpoints(run_dir, experiment, selection)
    from src.corrected_baselines.snapshot import verify_source_snapshot

    verify_source_snapshot(run_dir)
    return evaluation


def _assert_history_evidence(history, experiment, selection):
    for row in history["epochs"]:
        for key in ("phase", "epoch_in_phase", "global_epoch", *HISTORY_KEYS):
            if key not in row:
                raise RuntimeError(f"Epoch row is missing {key}")
    progress = history.get("selection_progress") or {}
    if experiment == "EXP-001":
        if selection.get("global_epoch") != PHASE1_EPOCHS or progress.get("global_epoch") != PHASE1_EPOCHS:
            raise RuntimeError("EXP-001 must select epoch 10")
        if selection.get("epoch_in_phase") != PHASE1_EPOCHS or progress.get("epoch_in_phase") != PHASE1_EPOCHS:
            raise RuntimeError("EXP-001 must select epoch 10")
        return
    if selection.get("global_epoch") != progress.get("global_epoch") or selection.get("phase") != progress.get("phase"):
        raise RuntimeError("Selection epoch does not match the strict-maximum record")


def _assert_timing(run_dir, history, experiment):
    path = Path(run_dir) / "timing.json"
    if not path.is_file():
        raise RuntimeError("Run is missing timing.json")
    timing = json.loads(path.read_text(encoding="utf-8"))
    for key in ("started_at", "ended_at", "duration_seconds"):
        if key not in timing:
            raise RuntimeError(f"Timing is missing {key}")
    if float(timing["duration_seconds"]) < 0:
        raise RuntimeError("Timing duration is negative")
    recorded = {int(item["phase"]): item for item in timing.get("phases") or []}
    required_phases = {int(row["phase"]) for row in history["epochs"]}
    if experiment in {"EXP-002", "EXP-003", "EXP-004"}:
        required_phases.update({1, 2})
    for phase in required_phases:
        item = recorded.get(phase)
        if item is None:
            raise RuntimeError(f"Timing is missing phase {phase}")
        for key in ("started_at", "ended_at", "duration_seconds"):
            if key not in item:
                raise RuntimeError(f"Phase {phase} timing is missing {key}")
        if float(item["duration_seconds"]) < 0:
            raise RuntimeError(f"Phase {phase} duration is negative")


def _assert_phase_checkpoints(run_dir, experiment, selection):
    if experiment != "EXP-002":
        return
    preserved = selection.get("preserved_checkpoints") or []
    by_role = {item.get("role"): item for item in preserved}
    for role, filename in (
        ("phase1_best", "phase1_best.keras"),
        ("phase2_best", "phase2_best.keras"),
        ("global_best", "best.keras"),
    ):
        item = by_role.get(role)
        path = Path(run_dir) / filename
        if item is None or not path.is_file():
            raise RuntimeError(f"EXP-002 is missing {filename}")
        if item.get("file") != filename or sha256_file(path) != item.get("sha256"):
            raise RuntimeError(f"EXP-002 {filename} hash does not match its record")
        for key in ("phase", "epoch_in_phase", "global_epoch", "monitor", "monitored_value"):
            if key not in item:
                raise RuntimeError(f"EXP-002 {filename} record is missing {key}")
        if item.get("monitor") != "val_accuracy":
            raise RuntimeError("EXP-002 checkpoint monitor is not val_accuracy")
    if by_role["global_best"]["sha256"] != selection.get("sha256"):
        raise RuntimeError("Global best hash does not match the evaluated checkpoint")
    if by_role["global_best"].get("selects_model") is not True:
        raise RuntimeError("Only best.keras selects the EXP-002 model")
    if by_role["phase1_best"].get("selects_model") or by_role["phase2_best"].get("selects_model"):
        raise RuntimeError("Phase checkpoint files must not select the EXP-002 model")


def finalize_completed_run(run_dir, experiment):
    """Write completed only after the saved artifacts pass the integrity checks."""
    assert_run_integrity(run_dir, experiment, require_completed=False)
    write_status(Path(run_dir) / "status.json", "completed")
    return assert_run_integrity(run_dir, experiment, require_completed=True)


@contextmanager
def capture_warnings(path):
    path = Path(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield caught
        finally:
            lines = [
                f"{item.category.__name__}: {item.filename}:{item.lineno}: {item.message}"
                for item in caught
            ]
            path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class RunTiming:
    """UTC timestamps plus durations from a monotonic clock.

    Closing the clock writes timing.json. It does not select a checkpoint.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.monotonic_start = time.monotonic()
        self.phases = {}
        self.closed = False
        self.payload = {
            "started_at": utc_now(),
            "clock": "time.monotonic",
            "phases": [],
        }
        self.write()

    def start_phase(self, phase):
        phase = int(phase)
        self.phases[phase] = {
            "phase": phase,
            "started_at": utc_now(),
            "monotonic_start": time.monotonic(),
        }
        self.write()

    def end_phase(self, phase):
        phase = int(phase)
        row = self.phases[phase]
        if "ended_at" not in row:
            row["ended_at"] = utc_now()
            row["duration_seconds"] = time.monotonic() - row["monotonic_start"]
        self.write()

    def finish(self):
        if self.closed:
            return self.payload
        now = time.monotonic()
        stamp = utc_now()
        for row in self.phases.values():
            if "ended_at" not in row:
                row["ended_at"] = stamp
                row["duration_seconds"] = now - row["monotonic_start"]
        self.payload["ended_at"] = stamp
        self.payload["duration_seconds"] = now - self.monotonic_start
        self.closed = True
        self.write()
        return self.payload

    def write(self):
        phases = []
        for phase in sorted(self.phases):
            row = {
                key: value
                for key, value in self.phases[phase].items()
                if key != "monotonic_start"
            }
            phases.append(row)
        self.payload["phases"] = phases
        write_json(self.path, self.payload)


def checkpoint_inventory_record(run_dir, role, filename, phase, epoch_in_phase, global_epoch, value, selects_model):
    """Hash one checkpoint file. The hash is of the bytes already on disk."""
    path = Path(run_dir) / filename
    return {
        "role": role,
        "file": filename,
        "phase": int(phase),
        "epoch_in_phase": int(epoch_in_phase),
        "global_epoch": int(global_epoch),
        "monitor": "val_accuracy",
        "monitored_value": float(value),
        "relative_path": path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "sha256": sha256_file(path),
        "selects_model": bool(selects_model),
    }


def write_checkpoint_inventory(run_dir, records):
    write_json(Path(run_dir) / "checkpoints.json", {"checkpoints": records})
    return records


class HistoryStore:
    """Flush every completed epoch. A later exception keeps the epochs already written."""

    def __init__(self, path, experiment, training_seed):
        self.path = Path(path)
        self.experiment = experiment
        self.training_seed = int(training_seed)
        self.records = []
        self.phase_lists = {}
        self.selection_progress = None
        self.write()

    def start_phase(self, phase):
        self.phase_lists.setdefault(phase, {key: [] for key in HISTORY_KEYS})
        self.write()

    def adopt(self, row):
        required = ("phase", "epoch_in_phase", "global_epoch", *HISTORY_KEYS)
        missing = [key for key in required if key not in row]
        if missing:
            raise KeyError(f"Epoch row is missing {missing}")
        stored = {
            "phase": int(row["phase"]),
            "epoch_in_phase": int(row["epoch_in_phase"]),
            "global_epoch": int(row["global_epoch"]),
            **{key: float(row[key]) for key in HISTORY_KEYS},
        }
        self.records.append(stored)
        bucket = self.phase_lists.setdefault(stored["phase"], {key: [] for key in HISTORY_KEYS})
        for key in HISTORY_KEYS:
            bucket[key].append(stored[key])
        self._track_selection(stored)
        self.write()
        return stored

    def _track_selection(self, stored):
        if self.experiment == "EXP-001":
            if stored["global_epoch"] == PHASE1_EPOCHS and stored["epoch_in_phase"] == PHASE1_EPOCHS:
                self.selection_progress = _selection_progress(stored, "epoch_10")
            return
        current = self.selection_progress
        if current is None or stored["val_accuracy"] > current["monitored_value"]:
            self.selection_progress = _selection_progress(stored, "strict_val_accuracy")

    def record_epoch(self, phase, epoch_in_phase, global_epoch, logs):
        if "learning_rate" not in logs:
            raise KeyError("Epoch log is missing learning_rate")
        return self.adopt({
            "phase": phase,
            "epoch_in_phase": epoch_in_phase,
            "global_epoch": global_epoch,
            "loss": logs["loss"],
            "accuracy": logs["accuracy"],
            "val_loss": logs["val_loss"],
            "val_accuracy": logs["val_accuracy"],
            "learning_rate": logs["learning_rate"],
        })

    def write(self):
        payload = {
            "experiment": self.experiment,
            "training_seed": self.training_seed,
            "metric_set": "VALIDATION",
            "epochs_completed": len(self.records),
            "epochs": self.records,
            "selection_progress": self.selection_progress,
        }
        for phase, key in ((1, "phase1"), (2, "phase2")):
            if phase in self.phase_lists:
                payload[key] = self.phase_lists[phase]
        write_json(self.path, payload)


def _selection_progress(stored, rule):
    return {
        "rule": rule,
        "phase": stored["phase"],
        "epoch_in_phase": stored["epoch_in_phase"],
        "global_epoch": stored["global_epoch"],
        "monitor": "val_accuracy",
        "monitored_value": stored["val_accuracy"],
    }


def history_callback(store, phase, global_offset):
    """Keras callback that flushes one epoch. It does not select a checkpoint."""
    import keras

    class _Flush(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            recorded = dict(logs or {})
            recorded["learning_rate"] = optimizer_learning_rate(self.model)
            store.record_epoch(
                phase,
                int(epoch) + 1,
                global_offset + int(epoch) + 1,
                recorded,
            )

    return _Flush()


def write_predictions(path, image_paths, y_true, probabilities):
    """Write validation predictions in the given path order, which must be val.txt."""
    image_paths = list(image_paths)
    y_true = [int(label) for label in y_true]
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(image_paths), len(CLASS_NAMES)):
        raise ValueError(
            f"Probabilities have shape {probabilities.shape}, "
            f"expected {(len(image_paths), len(CLASS_NAMES))}"
        )
    if len(y_true) != len(image_paths):
        raise ValueError("Label count does not match the validation paths")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each prediction row must be a six-class probability distribution")
    predicted = np.argmax(probabilities, axis=1)
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        for index, (image_path, truth, guess, probs) in enumerate(
            zip(image_paths, y_true, predicted, probabilities)
        ):
            writer.writerow([
                index,
                image_path,
                truth,
                int(guess),
                CLASS_NAMES[truth],
                CLASS_NAMES[int(guess)],
                *[f"{float(value):.8f}" for value in probs],
            ])
    return predicted


def read_predictions(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            raise ValueError(f"Prediction columns are {reader.fieldnames}")
        rows = list(reader)
    for index, row in enumerate(rows):
        if int(row["index"]) != index:
            raise ValueError("Prediction index left val.txt order")
        if row["true_class"] != CLASS_NAMES[int(row["true_index"])]:
            raise ValueError(f"True class does not match its index at row {index}")
        if row["predicted_class"] != CLASS_NAMES[int(row["predicted_index"])]:
            raise ValueError(f"Predicted class does not match its index at row {index}")
    return rows


def paired_contingency(left_rows, right_rows):
    """Pair two prediction tables on path order for McNemar's test.

    left_only_correct and right_only_correct are the discordant cells.
    """
    if [row["path"] for row in left_rows] != [row["path"] for row in right_rows]:
        raise RuntimeError("Prediction tables are not paired on the same images in val.txt order")
    if [row["true_index"] for row in left_rows] != [row["true_index"] for row in right_rows]:
        raise RuntimeError("Paired predictions do not share true labels")
    both_correct = both_wrong = left_only = right_only = 0
    for left, right in zip(left_rows, right_rows):
        left_correct = left["true_index"] == left["predicted_index"]
        right_correct = right["true_index"] == right["predicted_index"]
        if left_correct and right_correct:
            both_correct += 1
        elif left_correct:
            left_only += 1
        elif right_correct:
            right_only += 1
        else:
            both_wrong += 1
    return {
        "n": len(left_rows),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "mcnemar_exact_p": mcnemar_exact_p(left_only, right_only),
        "test": "two-sided exact McNemar on discordant validation pairs",
        "metric_set": "VALIDATION",
        "independent_test_set": False,
    }


def mcnemar_exact_p(left_only_correct, right_only_correct):
    """Two-sided exact test. Discordant counts are Binomial(n, 0.5) under the null."""
    left_only_correct = int(left_only_correct)
    right_only_correct = int(right_only_correct)
    if left_only_correct < 0 or right_only_correct < 0:
        raise ValueError("Discordant counts cannot be negative")
    discordant = left_only_correct + right_only_correct
    if discordant == 0:
        return 1.0
    smaller = min(left_only_correct, right_only_correct)
    tail = sum(math.comb(discordant, index) for index in range(smaller + 1))
    return min(1.0, 2.0 * tail / (2 ** discordant))


def build_evaluation(experiment, training_seed, y_true, probabilities, val_loss, selection):
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = np.argmax(probabilities, axis=1)
    metrics = validation_metrics(y_true, predicted)
    metrics.update({
        "comparison": COMPARISON_NAME,
        "experiment": experiment,
        "training_seed": int(training_seed),
        "val_loss": float(val_loss),
        "val_accuracy": metrics["accuracy"],
        "held_out_600_used": False,
        "historical_78_used": False,
        "historical_seed_study_included": False,
        "evaluated_file": EVALUATED_FILE[experiment],
        "selection_rule": SELECTION_RULE[experiment],
        "selection": selection,
        "checkpoint_file": selection.get("evaluated_file"),
        "checkpoint_relative_path": selection.get("relative_path"),
        "checkpoint_sha256": selection.get("sha256"),
        "prediction_file": "val_predictions.csv",
        "prediction_order": "val.txt",
        "class_weight": None,
        "note": REPORT_NOTE,
    })
    return metrics


def manifest_paths_and_labels(manifest_path):
    paths = []
    labels = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if not relative:
            continue
        class_name = relative.split("/")[2]
        if class_name not in CLASS_TO_INDEX:
            raise ValueError(f"Path is outside the six-class table: {relative}")
        paths.append(relative)
        labels.append(CLASS_TO_INDEX[class_name])
    return paths, labels
