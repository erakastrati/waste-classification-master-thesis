"""File and decoded-pixel identities.

These helpers do not write files and do not open the held-out 600-image set.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def decoded_pixel_sha256(path):
    """SHA-256 of RGB bytes plus the array shape, matching the EXP-007 screen."""
    if "real_test_dataset" in str(path):
        raise ValueError(f"Refusing to open a held-out path: {path}")
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    payload = pixels.tobytes() + str(pixels.shape).encode()
    return hashlib.sha256(payload).hexdigest(), tuple(int(value) for value in pixels.shape)


def canonical_image_path(path):
    text = str(path).replace("\\", "/").strip()
    if text.startswith("./"):
        text = text[2:]
    parts = text.split("/")
    if not text or text.startswith("/") or ".." in parts or any(part == "" for part in parts):
        raise ValueError(f"Refusing a non-canonical image path: {path}")
    if "real_test_dataset" in text:
        raise ValueError(f"Refusing a held-out path: {path}")
    return text
