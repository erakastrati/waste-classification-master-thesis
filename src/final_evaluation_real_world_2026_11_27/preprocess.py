"""Decode and preprocess. Callers must already have path permission."""

from __future__ import annotations

import numpy as np

from src.exp009_proposed_2026_11_27.views import prepared_views

from .protocol import IMAGE_SIZE


def decode_unresized(path):
    import tensorflow as tf

    image = tf.io.read_file(str(path))
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    return image


def resize_bilinear(image):
    import tensorflow as tf

    image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
    image.set_shape((IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    return image


def apply_family(image, family):
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import (
        preprocess_input as efficientnet_preprocess,
    )
    from tensorflow.keras.applications.mobilenet_v2 import (
        preprocess_input as mobilenet_preprocess,
    )

    if family == "cnn":
        return image / 255.0
    if family == "mobilenet":
        return mobilenet_preprocess(image)
    if family == "efficientnet":
        return efficientnet_preprocess(image)
    raise ValueError(f"Unknown preprocess family {family}")


def original_batch(paths, family):
    images = []
    for path in paths:
        decoded = decode_unresized(path)
        resized = resize_bilinear(decoded)
        images.append(apply_family(resized, family).numpy())
    return np.stack(images, axis=0)


def tta_views(path, family):
    import tensorflow as tf

    decoded = decode_unresized(path)
    views = prepared_views(decoded)
    stacked = []
    for view in views:
        stacked.append(apply_family(tf.cast(view, tf.float32), family).numpy())
    return np.stack(stacked, axis=0)
