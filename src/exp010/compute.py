"""Gated EXP-010 computation entry point.

run() raises unless computation has been separately enabled and
approve_computation is exactly True. This module's command line does not
call run() and does not create an output directory.
"""

from src.exp010.protocol import computation_execution_permitted


def run(approve_computation=False):
    if not computation_execution_permitted(approve_computation):
        raise RuntimeError(
            "EXP-010 computation is not authorized. "
            "Execution requires COMPUTATION_EXECUTION_AUTHORIZED and approve_computation=True."
        )
    return _execute()


def _execute():
    """Authorized computation path. Historical 501-image members are refused."""
    from src.retraining.frozen_split_2026_11_21 import refuse_historical_execution

    refuse_historical_execution("EXP-010")
    if not computation_execution_permitted(True):
        raise RuntimeError("EXP-010 computation is not authorized")
    from src.corrected_baselines.evidence import capture_warnings, write_json, write_predictions, write_status
    from src.exp009.integrity import assert_lineage_records, assert_trashnet_split
    from src.exp010.average import comparison_record, equal_weight_average
    from src.exp010.evidence import REQUIRED_ARTIFACTS, configuration_record, write_run_header
    from src.exp010.integrity import assert_member_files, assert_output_available, refuse_held_out_paths

    val_paths = assert_trashnet_split()
    lineage = assert_lineage_records()
    checked = assert_member_files(val_paths)
    refuse_held_out_paths(val_paths)
    output = assert_output_available()
    output.mkdir(parents=True, exist_ok=False)
    try:
        with capture_warnings(output / "warnings.txt"):
            config = configuration_record()
            config["lineage_sha256"] = lineage
            config["member_prediction_sha256"] = {
                member["role"]: member["predictions_sha256"] for member in checked["members"]
            }
            write_run_header(output, config)
            write_json(output / "member_manifest.json", {
                "members": checked["members"],
                "aggregation": config["aggregation"],
                "weight_rational": "1/3",
                "weights_optimized": False,
                "tta_applied": False,
                "validation_manifest_sha256": config["validation_manifest_sha256"],
                "class_order": config["class_order"],
                "nested_fine_tunes": True,
            })
            averaged = equal_weight_average(checked.pop("probability_stack"))
            metrics, paired = comparison_record(checked["labels"], checked["reference_rows"], averaged)
            write_predictions(output / "ensemble_predictions.csv", val_paths, checked["labels"], averaged)
            write_json(output / "evaluation.json", metrics)
            write_json(output / "paired_comparison.json", paired)
            write_json(output / "integrity_audit.json", {
                "held_out_600_used": False,
                "historical_78_used": False,
                "checkpoint_written": False,
                "tta_applied": False,
                "weights_optimized": False,
                "prediction_rows": 501,
                "members": checked["members"],
                "lineage_sha256": lineage,
                "schema_fixture": False,
            })
        if (output / "best.keras").exists():
            raise RuntimeError("EXP-010 created a checkpoint")
        missing = [name for name in REQUIRED_ARTIFACTS if not (output / name).is_file()]
        if missing:
            raise RuntimeError(f"EXP-010 evidence is missing {missing}")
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
        "EXP-010 computation is not started from this module. "
        "Computation execution is not authorized."
    )
