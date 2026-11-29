"""Inspect the proposed EXP-004 parent without training or scoring images."""

from tensorflow.keras.layers import BatchNormalization, Dense
from tensorflow.keras.models import load_model

from src.exp005_proposed_2026_11_26.data import sha256_file
from src.exp005_proposed_2026_11_26.protocol import (
    PARENT_GLOBAL_EPOCH,
    PARENT_PHASE,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
)


def describe_parent():
    path = PROJECT_ROOT / PARENT_RELATIVE
    digest = sha256_file(path)
    if digest != PARENT_SHA256:
        raise RuntimeError(f"Parent hash is {digest}")
    model = load_model(path, compile=False)
    base_layers = [layer for layer in model.layers if layer.name == "efficientnetb0"]
    if len(base_layers) != 1:
        raise RuntimeError("The parent does not contain one EfficientNetB0")
    base = base_layers[0]
    base.trainable = False
    for layer in base.layers:
        layer.trainable = False
    batch_norm = [layer for layer in base.layers if isinstance(layer, BatchNormalization)]
    if len(batch_norm) != 49 or any(layer.trainable for layer in batch_norm):
        raise RuntimeError("Batch Normalization is not the frozen set of 49 layers")
    if tuple(model.input_shape) != (None, 224, 224, 3) or tuple(model.output_shape) != (None, 6):
        raise RuntimeError(f"Shapes are {model.input_shape} -> {model.output_shape}")
    dense = [layer for layer in model.layers if isinstance(layer, Dense)]
    if len(dense) != 2 or dense[0].units != 128 or dense[1].units != 6:
        raise RuntimeError(f"Head is {[(layer.name, layer.units) for layer in dense]}")
    if dense[1].activation.__name__ != "softmax":
        raise RuntimeError("The output activation is not softmax")
    augmentation = {}
    for name in ("random_flip", "random_rotation", "random_zoom", "random_contrast"):
        matches = [layer for layer in model.layers if layer.name == name]
        if len(matches) != 1:
            raise RuntimeError(f"Augmentation layer {name} count is {len(matches)}")
        augmentation[name] = matches[0].get_config()
    trainable = 0
    for layer in model.layers:
        if layer is base:
            continue
        for weight in layer.trainable_weights:
            trainable += int(weight.shape.num_elements())
    return {
        "path": PARENT_RELATIVE,
        "sha256": digest,
        "phase": PARENT_PHASE,
        "global_epoch": PARENT_GLOBAL_EPOCH,
        "input_shape": [224, 224, 3],
        "output_units": 6,
        "dense_layers": [layer.name for layer in dense],
        "trainable_parameters": trainable,
        "batch_norm_layers": 49,
        "batch_norm_trainable": 0,
        "augmentation": {
            "random_flip": augmentation["random_flip"].get("mode"),
            "random_rotation_factor": augmentation["random_rotation"].get("factor"),
            "random_zoom_height_factor": augmentation["random_zoom"].get("height_factor"),
            "random_contrast_factor": augmentation["random_contrast"].get("factor"),
        },
        "compiled": False,
    }
