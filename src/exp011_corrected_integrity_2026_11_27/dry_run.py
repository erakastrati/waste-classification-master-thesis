"""Full-membership decoder dry-run. Does not call model.fit."""

from __future__ import annotations

import hashlib

import numpy as np

from src.exp005_proposed_2026_11_26.data import first_epoch_order
from src.exp011_proposed_2026_11_27.decoder import WEBP_PATHS, load_image

from .protocol import (
    BATCH_SIZE,
    CLASS_TO_INDEX,
    EXECUTION_AUTHORIZED,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_MARKERS,
    IMAGE_SIZE,
    PROJECT_ROOT,
    TRAINING_SEED,
)
from .registers import read_lines
from .protocol import VAL_SPLIT


def _guard(relative: str) -> None:
    text = relative.lower()
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Refusing held-out path: {relative}")


def decode_one(relative: str) -> np.ndarray:
    _guard(relative)
    image = load_image(relative)
    array = np.asarray(image)
    if array.shape != (*IMAGE_SIZE, 3):
        raise RuntimeError(f"Shape {array.shape} for {relative}")
    if not np.isfinite(array).all():
        raise RuntimeError(f"Non-finite values for {relative}")
    return array


def run_dry_run(rows: list[dict], val_paths: list[str] | None = None) -> dict:
    if EXECUTION_AUTHORIZED is True:
        raise RuntimeError("Dry-run refuses an authorized training flag")
    if HELD_OUT_600_AUTHORIZED is True:
        raise RuntimeError("Dry-run refuses held-out authorization")

    val_paths = val_paths if val_paths is not None else read_lines(VAL_SPLIT)
    train_paths = [row["relative_path"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    if labels != [CLASS_TO_INDEX[row["class_name"]] for row in rows]:
        raise RuntimeError("Label/class_name mismatch")

    decoded = 0
    webp_decoded = []
    for relative, label in zip(train_paths, labels):
        if not 0 <= label < 6:
            raise RuntimeError(f"Label out of range: {relative}")
        decode_one(relative)
        decoded += 1
        if relative in WEBP_PATHS:
            webp_decoded.append(relative)

    val_labels = [
        CLASS_TO_INDEX[relative.split("/")[2]] for relative in val_paths
    ]
    for relative in val_paths:
        decode_one(relative)
        decoded += 1

    order = first_epoch_order(len(train_paths), TRAINING_SEED)
    if sorted(order) != list(range(len(train_paths))):
        raise RuntimeError("Shuffle is not a permutation of the membership")
    again = first_epoch_order(len(train_paths), TRAINING_SEED)
    if order != again:
        raise RuntimeError("Shuffle is not deterministic")
    order_hash = hashlib.sha256(
        ",".join(map(str, order)).encode()
    ).hexdigest()

    batches = (len(train_paths) + BATCH_SIZE - 1) // BATCH_SIZE
    val_batches = (len(val_paths) + BATCH_SIZE - 1) // BATCH_SIZE
    if decoded != len(train_paths) + len(val_paths):
        raise RuntimeError("Dry-run did not cover every membership path")
    missing_webp = [path for path in WEBP_PATHS if path in train_paths and path not in webp_decoded]
    if missing_webp:
        raise RuntimeError(f"Pinned WebP files were not decoded: {missing_webp}")

    return {
        "status": "PASS",
        "training_decoded": len(train_paths),
        "validation_decoded": len(val_paths),
        "total_decoded": decoded,
        "training_batches": batches,
        "validation_batches": val_batches,
        "webp_decoded": webp_decoded,
        "first_epoch_order_sha256": order_hash,
        "model_fit_called": False,
        "optimizer_updates": 0,
        "held_out_600_accessed": False,
    }


def dry_run_subset(rows: list[dict], val_paths: list[str]) -> dict:
    """Test helper. Still uses the intended decoder."""
    return run_dry_run(rows, val_paths)
