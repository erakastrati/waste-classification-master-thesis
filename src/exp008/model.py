"""Parent-checkpoint inspection for EXP-008.

Loading the parent does not train, does not predict, and does not save a
checkpoint.
"""

from src.exp005.model import assert_head_only, compile_fresh_adam
from src.exp007.model import parent_config_facts
from src.exp008.identity import sha256_file
from src.exp008.protocol import (
    AUGMENTATION,
    FORBIDDEN_PARENTS,
    HEAD_DROPOUT_RATE,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
    parent_checkpoint,
)
from tensorflow.keras.models import load_model


def verify_parent_file():
    """Refuse the historical EXP-007 checkpoint."""
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    path, digest, relative = require_clean_parent("EXP-008", 42)
    return path, digest, relative


def inspect_parent():
    """Load the accepted EXP-007 checkpoint and check the frozen head-only policy."""
    _model, description = load_prepared_model()
    return description


def load_prepared_model():
    path, digest, relative = verify_parent_file()
    facts = parent_config_facts(path)
    if facts["augmentation"] != AUGMENTATION:
        raise ValueError(f"Parent augmentation is {facts['augmentation']}")
    if facts["head_dropout_rates"] != [HEAD_DROPOUT_RATE]:
        raise ValueError(f"Head dropout is {facts['head_dropout_rates']}")
    model = load_model(path, compile=False)
    description = assert_head_only(model)
    learning_rate = compile_fresh_adam(model)
    description.update({
        "parent_relative": relative,
        "parent_sha256": digest,
        "learning_rate": learning_rate,
        "optimizer_iterations": 0,
        "checkpoint_written": False,
        "fit_called": False,
    })
    return model, description
