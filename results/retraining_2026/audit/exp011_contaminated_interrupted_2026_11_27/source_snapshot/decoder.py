from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from .protocol import PROJECT_ROOT, IMAGE_SIZE
from src.retraining.data import load_image as original_load_image

WEBP_PATHS = frozenset({
    "data/garbage-v2/original/paper/paper_1227.jpg",
    "data/garbage-v2/original/paper/paper_1272.jpg",
})

def load_image(path):
    path = (PROJECT_ROOT / path).resolve()

    relative = path.relative_to(
        PROJECT_ROOT.resolve()
    ).as_posix()

    assert "real_test_dataset" not in relative.lower()
    assert "historical_78" not in relative.lower()

    if relative not in WEBP_PATHS:
        return original_load_image(str(path))

    with Image.open(path) as im:
        assert im.format == "WEBP"
        image = np.asarray(
            im.convert("RGB"),
            dtype=np.uint8
        )

    image = tf.convert_to_tensor(image)

    image = tf.image.resize(
        image,
        (224, 224),
        method="bilinear"
    )

    image = tf.keras.applications.efficientnet.preprocess_input(
        image
    )

    image.set_shape((224, 224, 3))

    return image

def load_batch(paths, labels):
    images = np.stack([
        load_image(path).numpy()
        for path in paths
    ])

    targets = np.asarray(labels, dtype=np.int32)

    return images, targets
