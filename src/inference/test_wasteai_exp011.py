"""Software compatibility checks for the WasteAI EXP-011 application.

Uses synthetic images only. Does not open or score the Real World Dataset.
The closed evaluation JSON files are read only to confirm the figures shown
in the interface. No evaluation image is opened.
"""

from __future__ import annotations

import io
import json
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
    elif kind == "gif":
        image.save(buffer, format="GIF")
    elif kind == "bmp":
        image.save(buffer, format="BMP")
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def _recorded_percent(correct, total):
    return f"{(correct / total) * 100:.2f}%"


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


def heuristic_boundaries():
    from app import heuristic_warning

    very_low = heuristic_warning(49.99)
    low = heuristic_warning(50)
    still_low = heuristic_warning(69.99)
    clear = heuristic_warning(70)
    return (
        very_low["level"] == "very_low"
        and low["level"] == "low"
        and still_low["level"] == "low"
        and clear["level"] == "none"
        and clear["message"] == ""
        and "kalibruar" in very_low["message"]
        and "kalibruar" in low["message"]
    )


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
    assert "HEIC" not in html
    assert "Real Test Images" not in html
    assert "EXP-011" in html
    root = repository_root()
    without = json.loads(
        (
            root
            / "experiments/final_evaluation_real_world_600_2026_11_27"
            / "EXP-011"
            / "EXP-011_evaluation.json"
        ).read_text()
    )
    with_tta = json.loads(
        (
            root
            / "experiments/final_evaluation_real_world_600_2026_11_27"
            / "EXP-011-tta"
            / "EXP-011-tta_evaluation.json"
        ).read_text()
    )
    run_config = json.loads(
        (
            root
            / "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42"
            / "run_config.json"
        ).read_text()
    )
    assert without["correct"] == 439 and without["n"] == 600
    assert with_tta["correct"] == 449 and with_tta["n"] == 600
    assert _recorded_percent(439, 600) == "73.17%"
    assert _recorded_percent(449, 600) == "74.83%"
    assert wasteai.RECORDED_WITHOUT_TTA_PERCENT in html
    assert wasteai.RECORDED_WITH_TTA_PERCENT in html
    assert "439/600" in html and "449/600" in html
    assert "konfigurimin e trajnimit EXP-011" in html
    assert "numri kumulativ" in html
    assert "probabilitet i kalibruar" in html
    assert run_config["training_images"] == wasteai.TRAINING_IMAGES == 16538
    assert sum(run_config["training_sources"].values()) == 16538
    assert run_config["realwaste_replay"] is False
    assert "RealWaste" not in run_config["training_sources"]
    assert set(wasteai.CLASS_INFO) == set(CLASS_NAMES)
    assert "pergjithshme" in wasteai.CLASS_INFO["paper"]["tip"]
    assert heuristic_boundaries()

    samples = [
        _synthetic(64, 48, 1, "png"),
        _synthetic(300, 220, 2, "jpeg"),
        _synthetic(180, 140, 3, "jpeg-exif"),
        _synthetic(224, 224, 4, "png"),
        _synthetic(40, 30, 5, "gif"),
        _synthetic(48, 36, 6, "bmp"),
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
            assert payload["score_is_calibrated_probability"] is False
            assert "kalibruar" in payload["score_meaning"]
            assert payload["heuristic_very_low_below"] == 50
            assert payload["heuristic_low_below"] == 70
            assert payload["heuristic_warning"] == wasteai.heuristic_warning(
                payload["confidence"]
            )
            assert payload["image_b64"]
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

    too_big = b"\x00" * (wasteai.MAX_UPLOAD_BYTES + 1)
    oversized = client.post(
        "/predict",
        data={"image": (io.BytesIO(too_big), "oversized.jpg")},
        content_type="multipart/form-data",
    )
    assert oversized.status_code == 413
    assert oversized.get_json()["error"] == wasteai.UPLOAD_TOO_LARGE
    at_limit = client.post(
        "/predict",
        data={
            "image": (
                io.BytesIO(b"\x00" * wasteai.MAX_UPLOAD_BYTES),
                "limit.jpg",
            )
        },
        content_type="multipart/form-data",
    )
    assert at_limit.status_code == 400

    print("checkpoint", CHECKPOINT_RELATIVE)
    print("sha256", digest)
    print("agreement_max_abs", max(agreement))
    print("samples", len(samples))
    print("PASS")


if __name__ == "__main__":
    main()
