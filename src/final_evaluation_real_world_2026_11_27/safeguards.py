"""Authorization, path and checkpoint safeguards. No photograph I/O."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .catalog import CONFIGS, N_INFERENCE_CONFIGURATIONS, require_known_config
from .protocol import (
    EXECUTE_HELD_OUT_GLOB,
    FINE_TUNING_AUTHORIZED,
    FORBIDDEN_CHECKPOINT_SHA256,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_MARKERS,
    HELD_OUT_SCORING_AUTHORIZED,
    HISTORICAL_78_MARKERS,
    HISTORICAL_78_REOPEN_AUTHORIZED,
    LOCKED_MANIFEST,
    LOCKED_MANIFEST_SHA256,
    LOCKED_PATH_ORDER_SHA256,
    MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED,
    N_IMAGES,
    N_PER_CLASS,
    PROJECT_ROOT,
    QUERIES_META,
    QUERIES_META_SHA256,
    TRAINING_AUTHORIZED,
    CLASS_NAMES,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def protocol_violations():
    failures = []
    if TRAINING_AUTHORIZED is True:
        failures.append("training is authorized")
    if FINE_TUNING_AUTHORIZED is True:
        failures.append("fine-tuning is authorized")
    if MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED is True:
        failures.append("held-out model selection is authorized")
    if HISTORICAL_78_REOPEN_AUTHORIZED is True:
        failures.append("historical 78-image reopen is authorized")
    if HELD_OUT_600_AUTHORIZED is True and HELD_OUT_SCORING_AUTHORIZED is not True:
        failures.append("held-out 600 authorized without scoring grant")
    if HELD_OUT_SCORING_AUTHORIZED is True and TRAINING_AUTHORIZED is True:
        failures.append("scoring grant cannot coexist with training")
    if EXECUTE_HELD_OUT_GLOB is True:
        failures.append("held-out glob execution is authorized")
    if N_INFERENCE_CONFIGURATIONS != 21:
        failures.append(f"catalog has {N_INFERENCE_CONFIGURATIONS} configs, not 21")
    return failures


def path_is_historical_78(path):
    text = str(path).replace("\\", "/").lower()
    return any(marker in text for marker in HISTORICAL_78_MARKERS)


def path_is_held_out(path):
    text = str(path).replace("\\", "/").lower()
    return any(marker in text for marker in HELD_OUT_MARKERS)


def refuse_historical_78(path):
    if path_is_historical_78(path):
        raise RuntimeError(
            "Refusing the historical 78-image dataset: " + str(path)
        )


def refuse_held_out_unless_scoring_authorized(path):
    refuse_historical_78(path)
    if path_is_held_out(path) and HELD_OUT_SCORING_AUTHORIZED is not True:
        raise RuntimeError(
            "Held-out Real World Dataset access is not authorized: " + str(path)
        )


def assert_scoring_authorized():
    failures = protocol_violations()
    if HELD_OUT_SCORING_AUTHORIZED is not True:
        failures.append("held-out scoring is not authorized")
    if HELD_OUT_600_AUTHORIZED is not True:
        failures.append("HELD_OUT_600_AUTHORIZED is not true for locked evaluation")
    if failures:
        raise RuntimeError(
            "Real World Dataset scoring refused:\n- " + "\n- ".join(failures)
        )


def verify_locked_manifest_hashes():
    live_manifest = sha256_file(LOCKED_MANIFEST)
    if live_manifest != LOCKED_MANIFEST_SHA256:
        raise RuntimeError(
            f"locked manifest SHA-256 {live_manifest} != {LOCKED_MANIFEST_SHA256}"
        )
    rows = load_locked_query_rows()
    order = "\n".join(row["path"] for row in rows).encode()
    live_order = sha256_bytes(order)
    if live_order != LOCKED_PATH_ORDER_SHA256:
        raise RuntimeError(
            f"path-order SHA-256 {live_order} != {LOCKED_PATH_ORDER_SHA256}"
        )
    return rows


def verify_locked_image_bytes(rows):
    failures = []
    for row in rows:
        refuse_historical_78(row["path"])
        refuse_held_out_unless_scoring_authorized(row["path"])
        path = PROJECT_ROOT / row["path"]
        if not path.is_file():
            failures.append("missing " + row["path"])
            continue
        live = sha256_file(path)
        if live != row["file_sha256"]:
            failures.append("byte mismatch " + row["path"])
    if failures:
        raise RuntimeError(
            "Real World Dataset file verification failed:\n- "
            + "\n- ".join(failures[:20])
        )


def assert_not_training():
    if TRAINING_AUTHORIZED or FINE_TUNING_AUTHORIZED:
        raise RuntimeError("Training or fine-tuning is forbidden in this package")
    if MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED:
        raise RuntimeError("Held-out model selection is forbidden")


def refuse_forbidden_checkpoint(sha256):
    if sha256 in FORBIDDEN_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Forbidden checkpoint "
            + sha256
            + ": "
            + FORBIDDEN_CHECKPOINT_SHA256[sha256]
        )


def verify_config_checkpoint(config):
    if config["family"] == "ensemble":
        for member_id in config["members"]:
            verify_config_checkpoint(require_known_config(member_id))
        return
    refuse_forbidden_checkpoint(config["sha256"])
    path = PROJECT_ROOT / config["path"]
    live = sha256_file(path)
    if live != config["sha256"]:
        raise RuntimeError(
            f"{config['id']} live hash {live} != locked {config['sha256']}"
        )
    refuse_forbidden_checkpoint(live)


def verify_all_locked_checkpoints():
    for config in CONFIGS:
        verify_config_checkpoint(config)


def load_locked_query_rows():
    live = sha256_file(QUERIES_META)
    if live != QUERIES_META_SHA256:
        raise RuntimeError("queries_meta.json hash mismatch")
    rows = json.loads(QUERIES_META.read_text(encoding="utf-8"))
    if len(rows) != N_IMAGES:
        raise RuntimeError(f"queries_meta has {len(rows)} rows, not {N_IMAGES}")
    order = "\n".join(row["path"] for row in rows).encode()
    if sha256_bytes(order) != LOCKED_PATH_ORDER_SHA256:
        raise RuntimeError("locked Real World Dataset path order changed")
    counts = {name: 0 for name in CLASS_NAMES}
    for row in rows:
        refuse_historical_78(row["path"])
        if not path_is_held_out(row["path"]):
            raise RuntimeError("locked row is not the Real World Dataset")
        counts[row["class_name"]] += 1
    if counts != {name: N_PER_CLASS for name in CLASS_NAMES}:
        raise RuntimeError(f"locked class counts {counts}")
    return rows


def assert_aligned(paths, labels, other_paths=None, other_labels=None):
    if len(paths) != len(labels):
        raise RuntimeError("paths and labels are not aligned")
    if len(paths) != len(set(paths)):
        raise RuntimeError("duplicate evaluation paths")
    if other_paths is not None and list(paths) != list(other_paths):
        raise RuntimeError("evaluation path order differs across configurations")
    if other_labels is not None and list(labels) != list(other_labels):
        raise RuntimeError("ground-truth labels differ across configurations")
