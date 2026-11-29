"""Load the approved EXP-005-weighted checkpoint and freeze the base.

The checkpoint is loaded with compile=False so its saved optimizer is discarded.
"""

import hashlib
import json
import zipfile

from tensorflow.keras.models import load_model

from src.exp005.model import (
    assert_head_only,
    compile_fresh_adam,
    initialize_run_seed,
    weight_checksum,
)
from src.exp007.protocol import (
    AUGMENTATION,
    FORBIDDEN_PARENTS,
    HEAD_DROPOUT_RATE,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
    TRAINING_SEED,
    parent_checkpoint,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_parent_identity(path, digest):
    """Accept only the weighted EXP-005 seed-42 checkpoint."""
    relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != PARENT_RELATIVE:
        raise ValueError(f"Refusing parent path {relative}")
    if digest != PARENT_SHA256:
        raise ValueError(f"Parent hash is {digest}, expected {PARENT_SHA256}")
    if digest in FORBIDDEN_PARENTS.values() or relative in FORBIDDEN_PARENTS:
        raise ValueError(f"Forbidden checkpoint selected as the EXP-007 parent: {relative}")
    return relative


def verify_parent_file():
    """Refuse the historical EXP-005-weighted checkpoint."""
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    path, digest, relative = require_clean_parent("EXP-007", 42)
    return path, digest, relative


def parent_config_facts(path):
    """Read augmentation and head settings from the saved Keras config."""
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
    found = {}
    dropout = []

    def walk(node):
        if isinstance(node, dict):
            class_name = node.get("class_name")
            layer_config = node.get("config")
            if class_name and isinstance(layer_config, dict):
                name = layer_config.get("name")
                if name in AUGMENTATION:
                    found[name] = {
                        key: layer_config.get(key)
                        for key in AUGMENTATION[name]
                    }
                if name == "dropout":
                    dropout.append(layer_config.get("rate"))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(config)
    return {"augmentation": found, "head_dropout_rates": dropout}


def assert_parent_config(path):
    facts = parent_config_facts(path)
    if facts["augmentation"] != AUGMENTATION:
        raise ValueError(f"Parent augmentation is {facts['augmentation']}")
    if facts["head_dropout_rates"] != [HEAD_DROPOUT_RATE]:
        raise ValueError(f"Head dropout is {facts['head_dropout_rates']}")
    return facts


def load_prepared_model(training_seed=TRAINING_SEED):
    if int(training_seed) != TRAINING_SEED:
        raise ValueError("EXP-007-corrected is seed 42 only")
    seed = initialize_run_seed(int(training_seed))
    path, digest, relative = verify_parent_file()
    facts = assert_parent_config(path)
    model = load_model(path, compile=False)
    description = assert_head_only(model)
    learning_rate = compile_fresh_adam(model)
    head_sum, frozen_sum, head_size, frozen_size = weight_checksum(model)
    description.update({
        "parent_sha256": digest,
        "parent_relative": relative,
        "learning_rate": learning_rate,
        "optimizer_iterations": 0,
        "random_seed": seed,
        "operation_determinism": False,
        "augmentation_config": facts["augmentation"],
        "head_dropout_rate": HEAD_DROPOUT_RATE,
        "weight_checksum": {
            "head_sum": head_sum,
            "frozen_sum": frozen_sum,
            "head_size": head_size,
            "frozen_size": frozen_size,
        },
    })
    return model, description
