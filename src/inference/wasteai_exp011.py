"""WasteAI inference for the accepted EXP-011 checkpoint.

The application loads only:

    experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras

SHA-256: cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2

The weights are intentionally excluded from Git. A missing file or a
different checksum stops the application. There is no fallback to a
historical checkpoint.

EXP-011 is sequential classifier adaptation with a frozen backbone.
Prediction uses the locked five-view TTA configuration: TensorFlow RGB
decoding without EXIF transposition, crops taken before bilinear resize
to 224 x 224, EfficientNet preprocessing, training=False, per-view
probability normalization, and an equal average of the five views.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

CHECKPOINT_RELATIVE = (
    "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras"
)
EXPECTED_SHA256 = (
    "cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2"
)
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_SIZE = (224, 224)
N_VIEWS = 5
N_CLASSES = 6


class CheckpointError(RuntimeError):
    """The accepted EXP-011 checkpoint cannot be loaded."""


class InvalidUploadError(ValueError):
    """The uploaded bytes are not a usable image."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def accepted_checkpoint_path() -> Path:
    root = repository_root()
    path = (root / CHECKPOINT_RELATIVE).resolve()
    if path != root and root not in path.parents:
        raise CheckpointError(
            "The EXP-011 checkpoint path resolves outside the repository. "
            "WasteAI does not fall back to a historical checkpoint."
        )
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_accepted_checkpoint(path: Path | None = None) -> str:
    """Hash the checkpoint before any model load. Refuse any other file."""
    checkpoint = accepted_checkpoint_path() if path is None else Path(path)
    if not checkpoint.is_file():
        raise CheckpointError(
            "Accepted EXP-011 checkpoint is missing: "
            f"{CHECKPOINT_RELATIVE}. WasteAI does not fall back to a "
            "historical checkpoint."
        )
    digest = sha256_file(checkpoint)
    if digest != EXPECTED_SHA256:
        raise CheckpointError(
            f"Refusing to load {checkpoint.name}: SHA-256 {digest} does not "
            f"match the accepted EXP-011 checkpoint {EXPECTED_SHA256}. "
            "WasteAI does not fall back to a historical checkpoint."
        )
    from src.final_evaluation_real_world_2026_11_27.protocol import (
        OFFICIAL_TRAINED_FINAL_SHA256,
    )

    if OFFICIAL_TRAINED_FINAL_SHA256 != EXPECTED_SHA256:
        raise CheckpointError(
            "The locked evaluation protocol checksum does not match the "
            "required EXP-011 checkpoint checksum. WasteAI will not load a model."
        )
    return digest


def load_accepted_model():
    """Verify the checksum, then load the accepted checkpoint for inference."""
    path = accepted_checkpoint_path()
    verify_accepted_checkpoint(path)
    import keras

    model = keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3):
        raise CheckpointError(
            f"EXP-011 input shape {model.input_shape} is not "
            f"(batch, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}, 3)."
        )
    if int(model.output_shape[-1]) != N_CLASSES:
        raise CheckpointError(
            f"EXP-011 output shape {model.output_shape} is not six classes."
        )
    return model


def _as_numpy(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=float)


def decode_rgb(data: bytes) -> np.ndarray:
    """Decode upload bytes the same way as the locked evaluation decoder.

    tf.image.decode_image converts the file to RGB and does not apply EXIF
    orientation. The application therefore does not transpose EXIF either.
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise InvalidUploadError("Asnje imazh nuk eshte ngarkuar")
    import tensorflow as tf

    try:
        image = tf.image.decode_image(
            bytes(data), channels=3, expand_animations=False
        )
        image.set_shape((None, None, 3))
        rgb = np.asarray(image.numpy())
    except (tf.errors.InvalidArgumentError, ValueError, TypeError) as exc:
        raise InvalidUploadError(
            "Imazhi i ngarkuar nuk eshte i vlefshem"
        ) from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[0], rgb.shape[1]) < 2:
        raise InvalidUploadError("Imazhi i ngarkuar nuk eshte i vlefshem")
    return rgb


def five_view_batch(rgb: np.ndarray) -> np.ndarray:
    """Build the locked EXP-011 TTA batch for one decoded RGB image."""
    import tensorflow as tf
    from src.exp009_proposed_2026_11_27.views import prepared_views
    from src.final_evaluation_real_world_2026_11_27.preprocess import apply_family

    try:
        views = prepared_views(tf.convert_to_tensor(rgb))
        stacked = [
            apply_family(tf.cast(view, tf.float32), "efficientnet").numpy()
            for view in views
        ]
    except (ValueError, tf.errors.InvalidArgumentError) as exc:
        raise InvalidUploadError(
            "Imazhi i ngarkuar nuk eshte i vlefshem"
        ) from exc
    batch = np.stack(stacked, axis=0)
    if batch.shape != (N_VIEWS, IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
        raise CheckpointError(f"Unexpected TTA batch shape {batch.shape}")
    return batch


def aggregate_views(model, views: np.ndarray) -> np.ndarray:
    """Match the locked scorer: training=False, per-view normalize, equal mean."""
    probabilities = _as_numpy(model(views, training=False))
    if probabilities.shape != (N_VIEWS, N_CLASSES) or not np.isfinite(probabilities).all():
        raise CheckpointError(
            "EXP-011 returned an incompatible or non-finite probability tensor."
        )
    totals = probabilities.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise CheckpointError("EXP-011 returned a non-positive probability row.")
    averaged = (probabilities / totals).mean(axis=0)
    if averaged.shape != (N_CLASSES,) or not np.isfinite(averaged).all():
        raise CheckpointError("EXP-011 aggregation failed.")
    return averaged


def predict_upload(model, data: bytes):
    """Return the decoded RGB image and the six-class TTA probability vector."""
    rgb = decode_rgb(data)
    return rgb, aggregate_views(model, five_view_batch(rgb))
