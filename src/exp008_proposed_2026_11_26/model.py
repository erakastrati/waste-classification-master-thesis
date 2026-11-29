import json
import keras

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import BatchNormalization, Dense
from tensorflow.keras.optimizers import Adam

from .protocol import *
from .data import sha256_file


def prepare_model(compile_model=False):
    parent = PROJECT_ROOT / PARENT_RELATIVE

    assert sha256_file(parent) == PARENT_SHA256

    parent_dir = parent.parent

    status = json.loads(
        (parent_dir / "status.json").read_text()
    )

    selection = json.loads(
        (parent_dir / "selection.json").read_text()
    )

    config = json.loads(
        (parent_dir / "run_config.json").read_text()
    )

    assert status["state"] == "completed"
    assert status["training_completed"] is True
    assert status["evaluation_completed"] is True
    assert status["held_out_600_accessed"] is False

    assert selection["checkpoint_sha256"] == PARENT_SHA256
    assert selection["selected_epoch"] == 2

    assert config["experiment"] == "EXP-007"
    assert config["training_seed"] == TRAINING_SEED
    assert config["validation_manifest_sha256"] == VAL_SHA256

    keras.utils.set_random_seed(TRAINING_SEED)

    model = load_model(parent, compile=False)

    assert tuple(model.input_shape) == (None, 224, 224, 3)
    assert tuple(model.output_shape) == (None, 6)

    base = model.get_layer("efficientnetb0")
    base.trainable = False

    for layer in base.layers:
        layer.trainable = False

    bn = [
        layer for layer in base.layers
        if isinstance(layer, BatchNormalization)
    ]

    assert len(bn) == 49
    assert not any(layer.trainable for layer in bn)

    dense = [
        layer for layer in model.layers
        if isinstance(layer, Dense)
    ]

    assert [layer.units for layer in dense] == [128, 6]
    assert dense[-1].activation.__name__ == "softmax"

    trainable = sum(
        int(w.shape.num_elements())
        for w in model.trainable_weights
    )

    assert trainable == 164742

    augmentation = {}

    for name in (
        "random_flip",
        "random_rotation",
        "random_zoom",
        "random_contrast",
    ):
        augmentation[name] = model.get_layer(name).get_config()

    facts = {
        "parent_path": PARENT_RELATIVE,
        "parent_sha256": PARENT_SHA256,
        "trainable_parameters": trainable,
        "batch_norm_layers": len(bn),
        "batch_norm_trainable": 0,
        "augmentation": augmentation,
        "compiled": compile_model,
    }

    if compile_model:
        model.compile(
            optimizer=Adam(
                learning_rate=LEARNING_RATE,
                **ADAM_KWARGS
            ),
            loss=LOSS,
            metrics=list(METRICS),
        )

        assert int(model.optimizer.iterations.numpy()) == 0

    return model, facts
