"""Load one EXP-004 checkpoint and freeze it to the approved head-only mask.

The checkpoint is loaded with compile=False so its saved optimizer is discarded.
"""

import hashlib

import keras
import numpy as np
from keras.src.utils.rng_utils import get_random_seed
from tensorflow.keras.layers import BatchNormalization, Dense
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.exp005.protocol import (
    ADAM_KWARGS,
    AUGMENTATION_LAYERS,
    BATCH_NORM_LAYERS,
    HEAD_TRAINABLE_PARAMETERS,
    HEAD_WEIGHTS,
    LEARNING_RATE,
    LOSS,
    METRICS,
    PARENT_SHA256,
    TRAINING_SEEDS,
    parent_checkpoint,
)


def operation_determinism_enabled():
    """Read the installed TensorFlow flag. This does not change it."""
    from tensorflow.python.framework.config import is_op_determinism_enabled

    return bool(is_op_determinism_enabled())


def initialize_run_seed(training_seed):
    """Seed Python, NumPy, and TensorFlow before load, datasets, and fit.

    keras.utils.set_random_seed sets random.seed, np.random.seed, and
    tf.random.set_seed. This function does not enable operation determinism.
    """
    seed = int(training_seed)
    if seed not in TRAINING_SEEDS:
        raise ValueError(f"Training seed must be one of {TRAINING_SEEDS}")
    keras.utils.set_random_seed(seed)
    # This Keras build exports set_random_seed and keeps the getter internal.
    if get_random_seed() != seed:
        raise RuntimeError(f"The recorded global seed is {get_random_seed()}")
    if operation_determinism_enabled():
        raise RuntimeError(
            "EXP-005 leaves TensorFlow operation determinism off"
        )
    return seed


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_parent_file(training_seed):
    """Refuse the historical EXP-004 checkpoint. A clean parent is not loaded here."""
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    path, digest, _relative = require_clean_parent("EXP-005", training_seed)
    return path, digest


def _weight_name(weight):
    name = weight.name.split("/")[-1]
    return name.replace(":0", "")


def apply_head_only(model):
    base_layers = [layer for layer in model.layers if layer.name == "efficientnetb0"]
    if len(base_layers) != 1:
        raise ValueError("The parent does not contain one efficientnetb0 layer")
    base = base_layers[0]
    base.trainable = False
    for layer in base.layers:
        layer.trainable = False
    return base


def assert_head_only(model):
    base = apply_head_only(model)
    present = [layer.name for layer in model.layers]
    missing = [name for name in AUGMENTATION_LAYERS if name not in present]
    if missing:
        raise ValueError(f"Augmentation layers missing from the parent: {missing}")
    if tuple(model.input_shape) != (None, 224, 224, 3):
        raise ValueError(f"Input shape is {model.input_shape}")
    if tuple(model.output_shape) != (None, 6):
        raise ValueError(f"Output shape is {model.output_shape}")
    batch_norm = [layer for layer in base.layers if isinstance(layer, BatchNormalization)]
    if len(batch_norm) != BATCH_NORM_LAYERS:
        raise ValueError(f"Batch Normalization count is {len(batch_norm)}")
    if any(layer.trainable for layer in batch_norm) or base.trainable:
        raise ValueError("The EfficientNetB0 base is not fully frozen")
    trainable = []
    total = 0
    for layer in model.layers:
        if layer is base:
            continue
        for weight in layer.trainable_weights:
            count = int(np.prod(weight.shape))
            total += count
            trainable.append((layer.name, _weight_name(weight), tuple(weight.shape), count))
    if tuple(trainable) != HEAD_WEIGHTS or total != HEAD_TRAINABLE_PARAMETERS:
        raise ValueError(f"Trainable head is {trainable}, total {total}")
    dense_layers = [layer for layer in model.layers if isinstance(layer, Dense)]
    if [layer.name for layer in dense_layers] != ["dense", "dense_1"]:
        raise ValueError(f"Dense layers are {[layer.name for layer in dense_layers]}")
    if dense_layers[0].units != 128 or dense_layers[1].units != 6:
        raise ValueError("The classification head is not Dense 128 then Dense 6")
    if dense_layers[1].activation.__name__ != "softmax":
        raise ValueError("The output activation is not softmax")
    return {
        "trainable_parameters": total,
        "trainable_weights": [
            {"layer": layer, "name": name, "shape": list(shape), "parameters": count}
            for layer, name, shape, count in trainable
        ],
        "batch_norm_layers": len(batch_norm),
        "batch_norm_trainable": 0,
        "augmentation_layers": list(AUGMENTATION_LAYERS),
    }


def weight_checksum(model):
    """Checksum of the head kernel and one frozen base tensor."""
    base = next(layer for layer in model.layers if layer.name == "efficientnetb0")
    dense = next(layer for layer in model.layers if layer.name == "dense")
    head = dense.get_weights()[0]
    frozen = base.weights[0].numpy()
    return float(head.sum()), float(frozen.sum()), int(head.size), int(frozen.size)


def compile_fresh_adam(model):
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE, **ADAM_KWARGS),
        loss=LOSS,
        metrics=list(METRICS),
    )
    iterations = model.optimizer.iterations
    value = int(iterations.numpy() if hasattr(iterations, "numpy") else iterations)
    if value != 0:
        raise ValueError(f"The new Adam optimizer has inherited iterations {value}")
    learning_rate = model.optimizer.learning_rate
    learning_rate = float(learning_rate.numpy() if hasattr(learning_rate, "numpy") else learning_rate)
    if abs(learning_rate - LEARNING_RATE) > 1e-8:
        raise ValueError(f"Learning rate is {learning_rate}")
    if model.optimizer.name != "adam":
        raise ValueError(f"Optimizer is {model.optimizer.name}")
    return learning_rate


def load_prepared_model(training_seed):
    seed = initialize_run_seed(training_seed)
    path, digest = verify_parent_file(training_seed)
    model = load_model(path, compile=False)
    description = assert_head_only(model)
    learning_rate = compile_fresh_adam(model)
    description["parent_sha256"] = digest
    description["learning_rate"] = learning_rate
    description["optimizer_iterations"] = 0
    description["random_seed"] = seed
    description["operation_determinism"] = False
    return model, description
