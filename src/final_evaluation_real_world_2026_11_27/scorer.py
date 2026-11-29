"""Locked Real World Dataset scorer.

Does not train. Does not open held-out photographs unless
HELD_OUT_SCORING_AUTHORIZED is True. Synthetic control uses a separate
directory that must not contain held-out markers.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .catalog import CONFIGS, N_INFERENCE_CONFIGURATIONS, require_known_config
from .preprocess import original_batch, tta_views
from .protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    HELD_OUT_SCORING_AUTHORIZED,
    LOCKED_MANIFEST,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REMBG_BACKGROUND_RGB,
    REMBG_MODEL,
    TRAINING_AUTHORIZED,
)
from .safeguards import (
    assert_aligned,
    assert_not_training,
    assert_scoring_authorized,
    load_locked_query_rows,
    refuse_held_out_unless_scoring_authorized,
    refuse_historical_78,
    verify_config_checkpoint,
)
from .stats import per_class_metrics

_PROB_CACHE = {}


def _jsonify(value):
    if isinstance(value, dict):
        return {key: _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(_jsonify(value), indent=2) + "\n",
        encoding="utf-8",
    )


def environment_metadata():
    meta = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import numpy

        meta["numpy"] = numpy.__version__
    except Exception as exc:
        meta["numpy_error"] = str(exc)
    try:
        import tensorflow as tf

        meta["tensorflow"] = tf.__version__
        devices = tf.config.list_physical_devices()
        meta["tensorflow_devices"] = [f"{item.device_type}:{item.name}" for item in devices]
    except Exception as exc:
        meta["tensorflow_error"] = str(exc)
    try:
        import keras

        meta["keras"] = keras.__version__
    except Exception as exc:
        meta["keras_error"] = str(exc)
    return meta


def _as_numpy(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=float)


def _cache_key(config):
    if config["mode"] in ("ensemble_original", "ensemble_tta"):
        return None
    return (config.get("sha256"), config["mode"], config["family"])


def _release_model(model):
    del model
    try:
        import keras
        import gc

        keras.backend.clear_session()
        gc.collect()
    except Exception:
        pass


def write_prediction_table(path, paths, labels, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(paths), 6):
        raise RuntimeError(f"probability shape {probabilities.shape}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("rows are not probability distributions")
    predicted = probabilities.argmax(axis=1)
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index",
                "path",
                "true_index",
                "predicted_index",
                "true_class",
                "predicted_class",
                *[f"prob_{name}" for name in CLASS_NAMES],
            ]
        )
        for index, relative in enumerate(paths):
            writer.writerow(
                [
                    index,
                    relative,
                    int(labels[index]),
                    int(predicted[index]),
                    CLASS_NAMES[int(labels[index])],
                    CLASS_NAMES[int(predicted[index])],
                    *[f"{float(value):.8f}" for value in probabilities[index]],
                ]
            )
    return predicted


def locked_paths_and_labels():
    rows = load_locked_query_rows()
    paths = [row["path"] for row in rows]
    labels = [CLASS_TO_INDEX[row["class_name"]] for row in rows]
    for path in paths:
        refuse_historical_78(path)
        refuse_held_out_unless_scoring_authorized(path)
    return paths, labels


def _predict_original(model, abs_paths, family):
    chunks = []
    for start in range(0, len(abs_paths), BATCH_SIZE):
        batch = original_batch(abs_paths[start:start + BATCH_SIZE], family)
        chunks.append(_as_numpy(model(batch, training=False)))
    probs = np.concatenate(chunks, axis=0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def _predict_tta(model, abs_paths, family):
    rows = []
    for index, path in enumerate(abs_paths, start=1):
        views = tta_views(path, family)
        view_probs = _as_numpy(model(views, training=False))
        view_probs = view_probs / view_probs.sum(axis=1, keepdims=True)
        rows.append(view_probs.mean(axis=0))
        if index == 1 or index % 50 == 0 or index == len(abs_paths):
            print(f"tta {index}/{len(abs_paths)}", flush=True)
    return np.stack(rows, axis=0)


def _apply_rembg(abs_path):
    from PIL import Image
    from rembg import new_session, remove

    session = getattr(_apply_rembg, "_session", None)
    if session is None:
        session = new_session(REMBG_MODEL)
        _apply_rembg._session = session
    with Image.open(abs_path) as image:
        rgb = image.convert("RGB")
        cutout = remove(
            rgb,
            session=session,
            alpha_matting=False,
            post_process_mask=False,
            bgcolor=(*REMBG_BACKGROUND_RGB, 255),
        )
    array = np.asarray(cutout.convert("RGB"), dtype=np.uint8)
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input

    tensor = tf.convert_to_tensor(array)
    tensor = tf.image.resize(tensor, (224, 224), method="bilinear")
    return preprocess_input(tensor).numpy()


def _predict_rembg(model, abs_paths):
    chunks = []
    batch = []
    for index, path in enumerate(abs_paths, start=1):
        batch.append(_apply_rembg(path))
        if len(batch) == BATCH_SIZE or index == len(abs_paths):
            arrays = np.stack(batch, axis=0)
            probs = _as_numpy(model(arrays, training=False))
            chunks.append(probs)
            batch = []
            print(f"rembg {index}/{len(abs_paths)}", flush=True)
    probs = np.concatenate(chunks, axis=0)
    return probs / probs.sum(axis=1, keepdims=True)


def _load_keras(config):
    import keras

    verify_config_checkpoint(config)
    model = keras.models.load_model(PROJECT_ROOT / config["path"], compile=False)
    assert tuple(model.input_shape[1:]) == (224, 224, 3)
    assert model.output_shape[-1] == 6
    return model


def infer_config(config, rel_paths, labels, *, model=None):
    assert_not_training()
    assert_aligned(rel_paths, labels)
    for relative in rel_paths:
        refuse_historical_78(relative)
        refuse_held_out_unless_scoring_authorized(relative)
    abs_paths = [str(PROJECT_ROOT / relative) if not Path(relative).is_absolute() else str(relative) for relative in rel_paths]
    # For synthetic control, rel_paths may already be absolute under a temp root.
    if config["mode"] == "ensemble_original":
        member_probs = []
        for member_id in config["members"]:
            member = require_known_config(member_id)
            member_probs.append(
                infer_config(member, rel_paths, labels, model=model)
            )
        return np.mean(member_probs, axis=0)
    if config["mode"] == "ensemble_tta":
        member_probs = []
        for member_id in config["members"]:
            tta_member = dict(require_known_config(member_id))
            tta_member = {
                **tta_member,
                "mode": "tta",
                "id": tta_member["id"] + "-tta-member",
            }
            member_probs.append(
                infer_config(tta_member, rel_paths, labels, model=model)
            )
        return np.mean(member_probs, axis=0)

    key = _cache_key(config)
    if model is None and key is not None and key in _PROB_CACHE:
        print(f"reuse cached softmax {config['id']} {config['mode']}", flush=True)
        return _PROB_CACHE[key]

    loaded = model
    own_model = False
    if loaded is None:
        loaded = _load_keras(config)
        own_model = True
    try:
        if config["mode"] == "original":
            probs = _predict_original(loaded, abs_paths, config["family"])
        elif config["mode"] == "tta":
            print(f"tta {config['id']} n={len(abs_paths)}", flush=True)
            probs = _predict_tta(loaded, abs_paths, config["family"])
        elif config["mode"] == "rembg":
            if model is not None:
                # Synthetic control: identity RGB, then EfficientNet family preprocess
                # is skipped; the injected model consumes original_batch instead.
                probs = _predict_original(loaded, abs_paths, config["family"])
            else:
                probs = _predict_rembg(loaded, abs_paths)
        else:
            raise RuntimeError(f"Unsupported mode {config['mode']}")
    finally:
        if own_model:
            _release_model(loaded)
    if model is None and key is not None:
        _PROB_CACHE[key] = probs
    return probs


def score_configuration(config_id, rel_paths, labels, output_dir=None, model=None):
    assert_not_training()
    if TRAINING_AUTHORIZED:
        raise RuntimeError("scorer refuses to run while training is authorized")
    config = require_known_config(config_id)
    if model is None:
        verify_config_checkpoint(config)
    started = time.time()
    started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    probabilities = infer_config(config, rel_paths, labels, model=model)
    duration_s = time.time() - started
    predicted = probabilities.argmax(axis=1)
    metrics = per_class_metrics(labels, predicted)
    metrics.update(
        {
            "config_id": config_id,
            "experiment": config["experiment"],
            "seed": config["seed"],
            "mode": config["mode"],
            "family": config["family"],
            "members": list(config.get("members") or []),
            "independent_test_set": True,
            "dataset_name": "Real World Dataset",
            "held_out_used_for_selection": False,
            "official_trained_final_model": bool(
                config.get("official_trained_final_model")
            ),
            "checkpoint_path": config.get("path"),
            "checkpoint_sha256": config.get("sha256"),
            "inference_configuration": {
                "id": config["id"],
                "mode": config["mode"],
                "family": config["family"],
                "seed": config["seed"],
                "views": list(config.get("views") or []),
            },
            "started_utc": started_iso,
            "completed_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "duration_s": duration_s,
            "environment": environment_metadata(),
            "n_inference_configurations_in_protocol": N_INFERENCE_CONFIGURATIONS,
        }
    )
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_prediction_table(
            output_dir / f"{config_id}_predictions.csv",
            rel_paths,
            labels,
            probabilities,
        )
        _write_json(output_dir / f"{config_id}_evaluation.json", metrics)
    return probabilities, metrics


def score_held_out(config_id, output_dir=None):
    assert_scoring_authorized()
    if HELD_OUT_SCORING_AUTHORIZED is not True:
        raise RuntimeError("held-out scoring is not authorized")
    paths, labels = locked_paths_and_labels()
    destination = Path(output_dir) if output_dir else OUTPUT_DIR / config_id
    return score_configuration(config_id, paths, labels, output_dir=destination)


def write_locked_manifest():
    rows = load_locked_query_rows()
    # Metadata only. Photograph bytes are not opened.
    LOCKED_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with LOCKED_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "path", "class_name", "file_sha256"],
        )
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "index": index,
                    "path": row["path"],
                    "class_name": row["class_name"],
                    "file_sha256": row["file_sha256"],
                }
            )
    return LOCKED_MANIFEST
