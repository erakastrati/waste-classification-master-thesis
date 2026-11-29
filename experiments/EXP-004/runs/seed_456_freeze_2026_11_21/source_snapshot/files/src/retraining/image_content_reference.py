"""Pinned SHA-256 identity of the 2,508 frozen TrashNet images.

The approved rollup is a source constant. Replacing the two reference files
cannot authorize different image bytes, because every check recomputes the
payload from the files named by the frozen manifests and compares it with
this constant. This module does not train and does not read the held-out set.
"""

import hashlib
import json
import os
from pathlib import Path

from src.retraining.frozen_split_2026_11_21 import (
    FREEZE_ID,
    FREEZE_RECORD_SHA256,
    FROZEN_MANIFEST_DIR,
    FROZEN_TRAIN_SHA256,
    FROZEN_VAL_SHA256,
    PROJECT_ROOT,
    sha256_file,
)

PINNED_IMAGE_ROLLUP_SHA256 = (
    "3c6c884f7c281ceef1dfc89549455bdd19703eef2954076f004ef084aef47332"
)
PINNED_IMAGE_COUNT = 2508
PINNED_REFERENCE_TXT_SHA256 = (
    "3c6c884f7c281ceef1dfc89549455bdd19703eef2954076f004ef084aef47332"
)
PINNED_REFERENCE_JSON_SHA256 = (
    "01837f1a822333d558e41624eece6271227fbb521db2606e2c0f9f036bd374d9"
)
FREEZE_MD_SHA256 = "fb8898cf6a37dc24a3dc03a43cb55acd0e692425cef066478c52cfe43a84e67f"
REFERENCE_TXT_NAME = "image_content_sha256.txt"
REFERENCE_JSON_NAME = "image_content_record.json"

FREEZE_FILE_HASHES = {
    "train.txt": FROZEN_TRAIN_SHA256,
    "val.txt": FROZEN_VAL_SHA256,
    "freeze_record.json": FREEZE_RECORD_SHA256,
    "FREEZE.md": FREEZE_MD_SHA256,
}


def _lines(path):
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _reject_held_out(relative):
    if "real_test_dataset" in relative:
        raise RuntimeError(f"Refusing to read the held-out dataset: {relative}")


def image_payload(root, train_paths, val_paths):
    """Canonical bytes: ``sha256 + two spaces + path + LF``, train then validation."""
    chunks = []
    for relative in list(train_paths) + list(val_paths):
        _reject_held_out(relative)
        path = Path(root) / relative
        if not path.is_file():
            raise RuntimeError(f"Aborting before fit. Frozen image is missing: {relative}")
        chunks.append(f"{sha256_file(path)}  {relative}\n")
    payload = "".join(chunks).encode("utf-8")
    return payload, hashlib.sha256(payload).hexdigest()


def _reference_record(rollup, txt_sha256, image_count, freeze_files):
    return {
        "freeze_id": FREEZE_ID,
        "image_count": image_count,
        "aggregate_sha256": rollup,
        "order": "train.txt then val.txt, in manifest order",
        "line_format": "{sha256}  {relative_path}\\n",
        "separator": "two spaces",
        "newline": "lf",
        "encoding": "utf-8",
        "reference_txt_sha256": txt_sha256,
        "freeze_files": freeze_files,
        "pinned_source_constant": "PINNED_IMAGE_ROLLUP_SHA256",
    }


def create_image_content_reference(
    root,
    manifest_dir,
    expected_rollup,
    expected_freeze_hashes,
    expected_count,
):
    """Write both reference files only when the computed rollup matches the pin.

    An existing file is left untouched. A mismatch writes nothing.
    """
    root = Path(root)
    manifest_dir = Path(manifest_dir)
    txt_path = manifest_dir / REFERENCE_TXT_NAME
    json_path = manifest_dir / REFERENCE_JSON_NAME
    if txt_path.exists() or json_path.exists():
        raise RuntimeError(
            "Refusing to overwrite or regenerate an existing image-content reference: "
            f"{txt_path.name}, {json_path.name}"
        )
    for name, expected in expected_freeze_hashes.items():
        actual = sha256_file(manifest_dir / name)
        if actual != expected:
            raise RuntimeError(f"Frozen file hash differs before reference creation: {name}")
    train_paths = _lines(manifest_dir / "train.txt")
    val_paths = _lines(manifest_dir / "val.txt")
    if len(train_paths) + len(val_paths) != expected_count:
        raise RuntimeError(
            f"Refusing to create a reference for {len(train_paths) + len(val_paths)} images"
        )
    payload, rollup = image_payload(root, train_paths, val_paths)
    if rollup != expected_rollup:
        raise RuntimeError(
            "Aborting before creating the image-content reference. "
            f"Computed rollup {rollup} does not match the approved reference"
        )
    txt_path.write_bytes(payload)
    txt_sha = hashlib.sha256(payload).hexdigest()
    record = _reference_record(
        expected_rollup, txt_sha, expected_count, dict(expected_freeze_hashes)
    )
    json_bytes = (json.dumps(record, indent=2) + "\n").encode("utf-8")
    json_path.write_bytes(json_bytes)
    os.chmod(txt_path, 0o444)
    os.chmod(json_path, 0o444)
    return {
        "reference_txt_sha256": txt_sha,
        "reference_json_sha256": hashlib.sha256(json_bytes).hexdigest(),
        "aggregate_sha256": rollup,
    }


def verify_image_content(
    root,
    manifest_dir,
    expected_rollup,
    expected_txt_sha256,
    expected_json_sha256,
    expected_freeze_hashes,
    expected_count,
    freeze_id,
):
    """Raise before training unless images, manifests, and both reference files match."""
    root = Path(root)
    manifest_dir = Path(manifest_dir)
    for name, expected in expected_freeze_hashes.items():
        path = manifest_dir / name
        if not path.is_file():
            raise RuntimeError(f"Aborting before fit. Frozen file is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Aborting before fit. Frozen manifest hash differs: {name}")
    txt_path = manifest_dir / REFERENCE_TXT_NAME
    json_path = manifest_dir / REFERENCE_JSON_NAME
    if not txt_path.is_file() or not json_path.is_file():
        raise RuntimeError("Aborting before fit. Image-content reference is missing")
    txt_bytes = txt_path.read_bytes()
    json_bytes = json_path.read_bytes()
    if (
        hashlib.sha256(txt_bytes).hexdigest() != expected_txt_sha256
        or hashlib.sha256(json_bytes).hexdigest() != expected_json_sha256
    ):
        raise RuntimeError("Aborting before fit. Image-content reference file has changed")
    record = json.loads(json_bytes.decode("utf-8"))
    if record.get("freeze_id") != freeze_id:
        raise RuntimeError("Aborting before fit. Image-content reference freeze identity differs")
    if record.get("image_count") != expected_count:
        raise RuntimeError("Aborting before fit. Image-content reference count differs")
    if record.get("aggregate_sha256") != expected_rollup:
        raise RuntimeError("Aborting before fit. Aggregate rollup differs")
    if record.get("freeze_files") != expected_freeze_hashes:
        raise RuntimeError("Aborting before fit. Reference freeze-file hashes differ")
    if record.get("reference_txt_sha256") != expected_txt_sha256:
        raise RuntimeError("Aborting before fit. Image-content reference file has changed")
    train_paths = _lines(manifest_dir / "train.txt")
    val_paths = _lines(manifest_dir / "val.txt")
    if len(train_paths) + len(val_paths) != expected_count or len(set(train_paths + val_paths)) != expected_count:
        raise RuntimeError("Aborting before fit. Frozen image count differs")
    payload, rollup = image_payload(root, train_paths, val_paths)
    if payload != txt_bytes:
        raise RuntimeError(
            "Aborting before fit. Image path, order, or bytes differ from the reference"
        )
    if rollup != expected_rollup:
        raise RuntimeError("Aborting before fit. Aggregate rollup differs")
    return rollup


def assert_image_content_reference():
    """Production check. The approved rollup is not read from the reference files alone."""
    if len(PINNED_REFERENCE_TXT_SHA256) != 64 or len(PINNED_REFERENCE_JSON_SHA256) != 64:
        raise RuntimeError("Aborting before fit. Image-content reference file hash is not pinned")
    if set(PINNED_REFERENCE_TXT_SHA256) - set("0123456789abcdef"):
        raise RuntimeError("Aborting before fit. Image-content reference file hash is not pinned")
    return verify_image_content(
        PROJECT_ROOT,
        FROZEN_MANIFEST_DIR,
        PINNED_IMAGE_ROLLUP_SHA256,
        PINNED_REFERENCE_TXT_SHA256,
        PINNED_REFERENCE_JSON_SHA256,
        FREEZE_FILE_HASHES,
        PINNED_IMAGE_COUNT,
        FREEZE_ID,
    )
