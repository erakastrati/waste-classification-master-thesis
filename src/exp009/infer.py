"""Gated EXP-009 inference entry point.

run() raises unless inference execution has been separately enabled and
approve_inference is exactly True. This module's command line does not call
run() and does not create an output directory.
"""

from src.exp009.protocol import inference_execution_permitted


def run(approve_inference=False):
    if not inference_execution_permitted(approve_inference):
        raise RuntimeError(
            "EXP-009 inference is not authorized. "
            "Execution requires INFERENCE_EXECUTION_AUTHORIZED and approve_inference=True."
        )
    return _execute()


def _execute():
    """Authorized inference path. The historical EXP-008 checkpoint is refused."""
    from src.retraining.frozen_split_2026_11_21 import refuse_historical_execution

    refuse_historical_execution("EXP-009")
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input
    from tensorflow.keras.models import load_model

    from src.corrected_baselines.evidence import capture_warnings, read_predictions, write_json, write_predictions, write_status
    from src.exp009.agreement import assert_baseline_agreement, average_softmax, comparison_record
    from src.exp009.evidence import configuration_record, write_run_header
    from src.exp009.integrity import (
        assert_lineage_records,
        assert_output_available,
        assert_parent_and_baseline,
        assert_trashnet_split,
        refuse_held_out_paths,
    )
    from src.exp009.protocol import (
        BASELINE_PREDICTIONS_SHA256,
        CHECKPOINT_SHA256,
        CLASS_NAMES,
        PROBABILITY_TOLERANCE,
        VIEW_NAMES,
        baseline_predictions_path,
        checkpoint_path,
    )
    from src.exp009.views import geometric_view, resize_bilinear
    from src.retraining.data import load_batch
    from src.retraining.protocol import BATCH_SIZE, CLASS_TO_INDEX, PROJECT_ROOT

    val_paths = assert_trashnet_split()
    lineage = assert_lineage_records()
    parent = assert_parent_and_baseline()
    labels = [CLASS_TO_INDEX[path.split("/")[-2]] for path in val_paths]
    refuse_held_out_paths(val_paths)
    output = assert_output_available()
    model = load_model(checkpoint_path(), compile=False)
    from tensorflow.keras.layers import BatchNormalization

    base_layers = [layer for layer in model.layers if layer.name == "efficientnetb0"]
    if len(base_layers) != 1:
        raise RuntimeError("The EXP-008 checkpoint does not contain one EfficientNetB0 base")
    base = base_layers[0]
    batch_norm = [layer for layer in base.layers if isinstance(layer, BatchNormalization)]
    if len(batch_norm) != 49 or any(layer.trainable for layer in batch_norm) or base.trainable:
        raise RuntimeError("EXP-009 parent does not have 49 frozen BatchNormalization layers")

    def original_view():
        probabilities = []
        observed = []
        for start in range(0, len(val_paths), BATCH_SIZE):
            images, batch_labels = load_batch(
                val_paths[start:start + BATCH_SIZE],
                labels[start:start + BATCH_SIZE],
            )
            probabilities.append(model(images, training=False).numpy())
            observed.extend(int(label) for label in batch_labels)
        if observed != list(labels):
            raise RuntimeError("Original-view predictions left manifest order")
        return np.concatenate(probabilities, axis=0)

    def five_views(relative):
        refuse_held_out_paths([relative])
        decoded = tf.image.decode_image(
            tf.io.read_file(str(PROJECT_ROOT / relative)),
            channels=3,
            expand_animations=False,
        )
        prepared = []
        for name in VIEW_NAMES:
            view = resize_bilinear(geometric_view(decoded, name))
            view = preprocess_input(view)
            view.set_shape((224, 224, 3))
            prepared.append(view)
        return model(tf.stack(prepared), training=False).numpy()

    try:
        output.mkdir(parents=True)
        with capture_warnings(output / "warnings.txt"):
            config = configuration_record()
            config["inference_authorized"] = True
            config["lineage_sha256"] = lineage
            config["parent_training_class_weights"] = parent["class_weights"]
            write_run_header(output, config)
            saved = read_predictions(baseline_predictions_path())
            original = original_view()
            agreement = assert_baseline_agreement(saved, original, val_paths, labels)
            write_json(output / "original_view_agreement.json", agreement)
            tta_rows = []
            first_views = []
            for relative in val_paths:
                view_probabilities = five_views(relative)
                if abs(float(np.max(np.abs(view_probabilities[0] - original[len(tta_rows)])))) > PROBABILITY_TOLERANCE:
                    raise RuntimeError("The TTA original view differs from the EXP-008 loader")
                first_views.append(view_probabilities[0])
                tta_rows.append(average_softmax(view_probabilities))
            tta = np.vstack(tta_rows)
            metrics, paired = comparison_record(labels, saved, tta)
            metrics["original_view_max_abs_difference"] = agreement["max_abs_probability_difference"]
            write_predictions(output / "tta_predictions.csv", val_paths, labels, tta)
            write_json(output / "evaluation.json", metrics)
            write_json(output / "paired_comparison.json", paired)
            write_json(output / "integrity_audit.json", {
                "held_out_600_used": False,
                "historical_78_used": False,
                "checkpoint_written": False,
                "training_executed": False,
                "parent_sha256": CHECKPOINT_SHA256,
                "baseline_predictions_sha256": BASELINE_PREDICTIONS_SHA256,
                "prediction_rows": len(val_paths),
                "probability_columns": len(CLASS_NAMES),
                "views": list(VIEW_NAMES),
                "lineage_sha256": lineage,
            })
            if (output / "best.keras").exists():
                raise RuntimeError("EXP-009 created a checkpoint")
            write_status(output / "status.json", "completed")
            return metrics
    except Exception as exc:
        if output.exists():
            try:
                write_status(output / "status.json", "failed", exception=exc)
            except Exception:
                pass
        if output.exists() and not any(output.iterdir()):
            output.rmdir()
        raise


if __name__ == "__main__":
    raise SystemExit(
        "EXP-009 inference is not started from this module. "
        "Inference execution is not authorized."
    )
