"""Software compatibility checks for the WasteAI EXP-011 application.

Uses synthetic images only. Does not open or score the Real World Dataset.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HELD_OUT_MARKERS = ("real_test_dataset", "old_real_test_dataset", "historical_78")


def _refuse_held_out(path: Path) -> None:
    text = str(path)
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Test path is not allowed: {path}")


def _synthetic(width, height, seed, kind):
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    array[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
    image = Image.fromarray(array, mode="RGB")
    buffer = io.BytesIO()
    if kind == "jpeg-exif":
        exif = image.getexif()
        exif[274] = 6
        image.save(buffer, format="JPEG", quality=95, exif=exif)
    elif kind == "jpeg":
        image.save(buffer, format="JPEG", quality=90)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def _reference_probabilities(model, data, directory):
    from src.final_evaluation_real_world_2026_11_27.preprocess import tta_views

    path = Path(directory) / "synthetic_input.bin"
    _refuse_held_out(path)
    path.write_bytes(data)
    views = tta_views(path, "efficientnet")
    probabilities = model(views, training=False)
    if hasattr(probabilities, "numpy"):
        probabilities = probabilities.numpy()
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return probabilities.mean(axis=0)


def main():
    from src.inference.wasteai_exp011 import (
        CHECKPOINT_RELATIVE,
        CLASS_NAMES,
        EXPECTED_SHA256,
        CheckpointError,
        InvalidUploadError,
        accepted_checkpoint_path,
        decode_rgb,
        predict_upload,
        repository_root,
        verify_accepted_checkpoint,
    )

    assert CLASS_NAMES == (
        "cardboard", "glass", "metal", "paper", "plastic", "trash"
    )
    checkpoint = accepted_checkpoint_path()
    digest = verify_accepted_checkpoint(checkpoint)
    assert digest == EXPECTED_SHA256
    assert checkpoint.relative_to(repository_root()) == Path(CHECKPOINT_RELATIVE)
    _refuse_held_out(checkpoint)

    with tempfile.TemporaryDirectory() as temporary:
        missing = Path(temporary) / "missing.keras"
        try:
            verify_accepted_checkpoint(missing)
        except CheckpointError as exc:
            assert "missing" in str(exc).lower()
        else:
            raise RuntimeError("Missing checkpoint was accepted")
        wrong = Path(temporary) / "wrong.keras"
        wrong.write_bytes(b"not a checkpoint")
        try:
            verify_accepted_checkpoint(wrong)
        except CheckpointError as exc:
            assert EXPECTED_SHA256 in str(exc)
        else:
            raise RuntimeError("Mismatched checkpoint was accepted")

    import app as wasteai

    assert wasteai.model.input_shape[1:] == (224, 224, 3)
    assert wasteai.model.output_shape[-1] == 6
    client = wasteai.app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "92.2%" not in html
    assert "80.33" not in html
    assert "EXP-011" in html

    samples = [
        _synthetic(64, 48, 1, "png"),
        _synthetic(300, 220, 2, "jpeg"),
        _synthetic(180, 140, 3, "jpeg-exif"),
        _synthetic(224, 224, 4, "png"),
    ]
    agreement = []
    with tempfile.TemporaryDirectory(prefix="wasteai_synth_") as temporary:
        temporary_path = Path(temporary)
        _refuse_held_out(temporary_path)
        for index, data in enumerate(samples):
            rgb, probabilities = predict_upload(wasteai.model, data)
            assert probabilities.shape == (6,)
            assert np.isfinite(probabilities).all()
            assert abs(float(probabilities.sum()) - 1.0) < 1e-6
            _, repeated = predict_upload(wasteai.model, data)
            if not np.allclose(probabilities, repeated, rtol=0, atol=1e-6):
                raise RuntimeError(f"Sample {index} is not repeatable")
            reference = _reference_probabilities(
                wasteai.model, data, temporary_path
            )
            difference = float(np.max(np.abs(probabilities - reference)))
            agreement.append(difference)
            if difference > 1e-5:
                raise RuntimeError(
                    f"Sample {index} differs from the locked reference by {difference}"
                )
            predicted = CLASS_NAMES[int(np.argmax(probabilities))]
            response = client.post(
                "/predict",
                data={"image": (io.BytesIO(data), f"synthetic_{index}.img")},
                content_type="multipart/form-data",
            )
            payload = response.get_json()
            assert response.status_code == 200, payload
            assert list(payload["all_scores"]) == list(CLASS_NAMES)
            assert payload["predicted_class"] == predicted
            assert payload["predicted_class"] in wasteai.CLASS_INFO
            assert all(np.isfinite(value) for value in payload["all_scores"].values())
            if index == 2:
                oriented = decode_rgb(data)
                assert oriented.shape == rgb.shape == (140, 180, 3)

    invalid = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"this is not an image"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert invalid.status_code == 400
    empty = client.post(
        "/predict",
        data={"image": (io.BytesIO(b""), "empty.png")},
        content_type="multipart/form-data",
    )
    assert empty.status_code == 400
    try:
        predict_upload(wasteai.model, b"")
    except InvalidUploadError:
        pass
    else:
        raise RuntimeError("Empty upload was accepted")

    print("checkpoint", CHECKPOINT_RELATIVE)
    print("sha256", digest)
    print("agreement_max_abs", max(agreement))
    print("samples", len(samples))
    print("PASS")


if __name__ == "__main__":
    main()
