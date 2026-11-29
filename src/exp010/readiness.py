"""Registry gate for EXP-010.

Reading this module does not rewrite the experiment registry. A completed
row requires a finished computation directory that does not exist yet.
"""

import json

from src.exp010.protocol import OUTPUT_RELATIVE, PROJECT_ROOT


def exp010_ready_to_register():
    directory = PROJECT_ROOT / OUTPUT_RELATIVE
    required = (
        directory / "status.json",
        directory / "evaluation.json",
        directory / "ensemble_predictions.csv",
        directory / "paired_comparison.json",
        directory / "member_manifest.json",
    )
    if (directory / "best.keras").exists() or not all(path.is_file() for path in required):
        return False
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    return (
        status.get("state") == "completed"
        and evaluation.get("schema_fixture") is not True
        and evaluation.get("training_executed") is False
        and evaluation.get("tta_applied") is False
        and evaluation.get("n_validation") == 501
        and evaluation.get("held_out_600_used") is False
        and evaluation.get("checkpoint_written") is False
    )
