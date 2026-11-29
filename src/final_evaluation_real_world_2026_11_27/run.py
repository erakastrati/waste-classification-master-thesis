"""Authorized locked Real World Dataset scoring. Does not train."""

from __future__ import annotations

import csv
import json
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .catalog import CONFIGS, N_INFERENCE_CONFIGURATIONS
from .protocol import (
    CLASS_NAMES,
    EXECUTE_HELD_OUT_GLOB,
    FINE_TUNING_AUTHORIZED,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_SCORING_AUTHORIZED,
    HISTORICAL_78_REOPEN_AUTHORIZED,
    INDEPENDENCE_DISCLOSURE,
    LOCKED_DIR,
    LOCKED_MANIFEST_SHA256,
    LOCKED_PATH_ORDER_SHA256,
    MCNEMAR_FAMILY,
    MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED,
    N_IMAGES,
    N_PER_CLASS,
    OFFICIAL_TRAINED_FINAL_MODEL,
    OFFICIAL_TRAINED_FINAL_SHA256,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REMBG_U2NET_SHA256,
    TABLE19_EDIT_AUTHORIZED,
    TRAINING_AUTHORIZED,
)
from .safeguards import (
    protocol_violations,
    sha256_file,
    verify_all_locked_checkpoints,
    verify_config_checkpoint,
    verify_locked_image_bytes,
    verify_locked_manifest_hashes,
)
from .scorer import environment_metadata, score_held_out
from .stats import holm_family, mcnemar_from_correct, three_seed_mean_sd


AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "final_evaluation_real_world_600_2026_11_27"
)
PROTOCOL_PATH = Path(__file__).with_name("protocol.py")
MULTI_SEED_EXPERIMENTS = ("EXP-001", "EXP-002", "EXP-003", "EXP-004")
METRIC_COLUMNS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_scoring_flags(authorized):
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    value = "True" if authorized else "False"
    for name in ("HELD_OUT_SCORING_AUTHORIZED", "HELD_OUT_600_AUTHORIZED"):
        pattern = rf"^{name} = (True|False)$"
        if re.search(pattern, text, flags=re.M) is None:
            raise RuntimeError(f"cannot update {name} in protocol.py")
        text = re.sub(pattern, f"{name} = {value}", text, count=1, flags=re.M)
    PROTOCOL_PATH.write_text(text, encoding="utf-8")


def close_scoring_authorization(status, extra=None):
    set_scoring_flags(False)
    record = {
        "authorization": "HELD_OUT_600_AUTHORIZED",
        "closed_utc": _now(),
        "status": status,
        "training_authorized": False,
        "held_out_scoring_authorized": False,
        "held_out_600_authorized": False,
        **(extra or {}),
    }
    _write_json(OUTPUT_DIR / "authorization_closed.json", record)
    _write_json(AUDIT_DIR / "authorization_closed.json", record)
    return record


def verify_training_still_blocked():
    from src.exp011_proposed_2026_11_27.protocol import (
        EXECUTION_AUTHORIZED as EXP011_EXECUTION,
        HELD_OUT_600_AUTHORIZED as EXP011_HELD_OUT,
        TRAINING_AUTHORIZED as EXP011_TRAINING,
    )
    from src.data_audit.heldout_600_integrity_audit_2026_11_27.protocol import (
        EXECUTE_HELD_OUT_GLOB as INTEGRITY_GLOB,
        HELD_OUT_600_AUTHORIZED as INTEGRITY_HELD_OUT,
    )

    failures = []
    if EXP011_EXECUTION or EXP011_TRAINING:
        failures.append("EXP-011 training execution is authorized")
    if EXP011_HELD_OUT:
        failures.append("EXP-011 protocol HELD_OUT_600_AUTHORIZED is true")
    if INTEGRITY_GLOB:
        failures.append("integrity EXECUTE_HELD_OUT_GLOB is true")
    if INTEGRITY_HELD_OUT:
        failures.append("integrity-audit HELD_OUT_600_AUTHORIZED is true")
    if TRAINING_AUTHORIZED or FINE_TUNING_AUTHORIZED:
        failures.append("evaluation-package training is authorized")
    if MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED:
        failures.append("held-out model selection is authorized")
    if HISTORICAL_78_REOPEN_AUTHORIZED:
        failures.append("historical 78 reopen is authorized")
    if TABLE19_EDIT_AUTHORIZED:
        failures.append("Table 19 edit is authorized")
    if EXECUTE_HELD_OUT_GLOB:
        failures.append("evaluation-package glob is authorized")
    if failures:
        raise RuntimeError("training/integrity gates failed:\n- " + "\n- ".join(failures))


def verify_rembg_weights():
    path = Path.home() / ".u2net" / "u2net.onnx"
    if not path.is_file():
        raise RuntimeError(f"missing rembg weights: {path}")
    live = sha256_file(path)
    if live != REMBG_U2NET_SHA256:
        raise RuntimeError(f"u2net SHA-256 {live} != {REMBG_U2NET_SHA256}")
    return {"path": str(path), "sha256": live}


def preflight_locked_inputs():
    verify_training_still_blocked()
    violations = protocol_violations()
    if violations:
        raise RuntimeError("protocol_violations:\n- " + "\n- ".join(violations))
    if HELD_OUT_SCORING_AUTHORIZED is not True or HELD_OUT_600_AUTHORIZED is not True:
        raise RuntimeError("scoring grant flags are not active")
    rows = verify_locked_manifest_hashes()
    verify_all_locked_checkpoints()
    exp011 = next(item for item in CONFIGS if item["id"] == "EXP-011")
    verify_config_checkpoint(exp011)
    if exp011["sha256"] != OFFICIAL_TRAINED_FINAL_SHA256:
        raise RuntimeError("EXP-011 catalog hash is not the locked official hash")
    rembg = verify_rembg_weights()
    return {
        "n_rows": len(rows),
        "locked_manifest_sha256": LOCKED_MANIFEST_SHA256,
        "locked_path_order_sha256": LOCKED_PATH_ORDER_SHA256,
        "official_trained_final_model": OFFICIAL_TRAINED_FINAL_MODEL,
        "official_trained_final_sha256": OFFICIAL_TRAINED_FINAL_SHA256,
        "n_configs": N_INFERENCE_CONFIGURATIONS,
        "rembg": rembg,
        "rows": rows,
    }


def write_config_tables(config_id, metrics, output_dir):
    per_class_path = output_dir / f"{config_id}_per_class.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["class_name", "precision", "recall", "f1", "support", "wilson_lower", "wilson_upper"]
        )
        for name in CLASS_NAMES:
            row = metrics["per_class"][name]
            wilson = row["recall_wilson"] or {}
            writer.writerow(
                [
                    name,
                    f"{row['precision']:.8f}",
                    f"{row['recall']:.8f}",
                    f"{row['f1']:.8f}",
                    row["support"],
                    "" if not wilson else f"{wilson['lower']:.8f}",
                    "" if not wilson else f"{wilson['upper']:.8f}",
                ]
            )
    raw_path = output_dir / f"{config_id}_confusion_matrix.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, metrics["confusion_matrix"]):
            writer.writerow([name, *row])
    norm_path = output_dir / f"{config_id}_confusion_matrix_normalized.csv"
    with norm_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, metrics["confusion_matrix_normalized_true"]):
            writer.writerow([name, *[f"{value:.8f}" for value in row]])
    return [per_class_path, raw_path, norm_path]


def load_prediction_alignment(config_id):
    path = OUTPUT_DIR / config_id / f"{config_id}_predictions.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if len(rows) != N_IMAGES:
        raise RuntimeError(f"{config_id} has {len(rows)} prediction rows")
    return rows


def mcnemar_results(reference_paths):
    raw = []
    for left_id, right_id in MCNEMAR_FAMILY:
        left_rows = load_prediction_alignment(left_id)
        right_rows = load_prediction_alignment(right_id)
        left_paths = [row["path"] for row in left_rows]
        right_paths = [row["path"] for row in right_rows]
        if left_paths != reference_paths or right_paths != reference_paths:
            raise RuntimeError(f"path order mismatch in {left_id} vs {right_id}")
        left_true = [int(row["true_index"]) for row in left_rows]
        right_true = [int(row["true_index"]) for row in right_rows]
        if left_true != right_true:
            raise RuntimeError(f"label mismatch in {left_id} vs {right_id}")
        left_correct = [
            int(row["true_index"]) == int(row["predicted_index"]) for row in left_rows
        ]
        right_correct = [
            int(row["true_index"]) == int(row["predicted_index"]) for row in right_rows
        ]
        raw.append(
            mcnemar_from_correct(left_correct, right_correct, left_id, right_id)
        )
    family = holm_family(raw)
    for row in family:
        row["independence_disclosure"] = INDEPENDENCE_DISCLOSURE
        row["confirmatory_claim_authorized"] = False
    return family


def multi_seed_aggregates(summaries):
    by_experiment = {name: [] for name in MULTI_SEED_EXPERIMENTS}
    for item in summaries:
        if item["experiment"] in by_experiment:
            by_experiment[item["experiment"]].append(item)
    aggregates = {}
    for experiment, items in by_experiment.items():
        if len(items) != 3:
            raise RuntimeError(f"{experiment} has {len(items)} seed results, not 3")
        seeds = [item["seed"] for item in items]
        if seeds != [42, 123, 456]:
            raise RuntimeError(f"{experiment} seed order {seeds}")
        aggregates[experiment] = {
            "seeds": seeds,
            "n_images": N_IMAGES,
            "metrics": {
                name: three_seed_mean_sd([item[name] for item in items])
                for name in METRIC_COLUMNS
            },
            "correct": [item["correct"] for item in items],
            "individual": items,
        }
    return aggregates


def summary_row(metrics):
    wilson = metrics["accuracy_wilson"]
    return {
        "config_id": metrics["config_id"],
        "experiment": metrics["experiment"],
        "seed": metrics["seed"],
        "mode": metrics["mode"],
        "official_trained_final_model": metrics["official_trained_final_model"],
        "n": metrics["n"],
        "correct": metrics["correct"],
        "incorrect": metrics["incorrect"],
        "accuracy": metrics["accuracy"],
        "accuracy_wilson_lower": wilson["lower"],
        "accuracy_wilson_upper": wilson["upper"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "checkpoint_sha256": metrics.get("checkpoint_sha256"),
        "duration_s": metrics["duration_s"],
    }


def write_results_table(rows, path):
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def hash_tree(root):
    files = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": str(path.relative_to(PROJECT_ROOT)),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    return files


def write_integrity_report(payload):
    lines = [
        "# Final Real World Dataset evaluation close-out",
        "",
        f"- Status: `{payload['status']}`",
        f"- Completed UTC: `{payload['completed_utc']}`",
        f"- Dataset: Real World Dataset, {N_IMAGES} photographs, {N_PER_CLASS} per class",
        f"- Locked manifest SHA-256: `{LOCKED_MANIFEST_SHA256}`",
        f"- Locked path-order SHA-256: `{LOCKED_PATH_ORDER_SHA256}`",
        f"- Predefined final trained model: `{OFFICIAL_TRAINED_FINAL_MODEL}` `{OFFICIAL_TRAINED_FINAL_SHA256}`",
        f"- Inference configurations scored: `{payload['n_scored']}` / 21",
        "- Training, fine-tuning, EXP-012, historical 78-image restore, and Word Table 19 edits were not authorized",
        "- Held-out scores were not used to select a seed, model, TTA recipe, ensemble, threshold, or hyperparameter",
        "- Comments 19 and 28 remain partially unresolved because of the historical 78-image dataset replacement",
        "- Qualified held-out integrity close-out is reused; 45,851 detector pairs remain pending",
        "",
        "## Independence limitation",
        "",
        INDEPENDENCE_DISCLOSURE,
        "",
        "## Runtime failures or deviations",
        "",
        payload.get("failure") or "None recorded.",
        "",
    ]
    Path(payload["report_md"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    status = {
        "phase": "preflight",
        "started_utc": _now(),
        "n_configs": N_INFERENCE_CONFIGURATIONS,
        "scored": [],
        "failures": [],
    }
    grant = _read_json(AUDIT_DIR / "authorization.json") if (AUDIT_DIR / "authorization.json").exists() else {}
    try:
        if OUTPUT_DIR.exists():
            existing = [path for path in OUTPUT_DIR.rglob("*") if path.is_file()]
            if existing:
                raise RuntimeError(
                    "refusing to overwrite existing evaluation directory "
                    + str(OUTPUT_DIR)
                )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        preflight = preflight_locked_inputs()
        rows = preflight.pop("rows")
        verify_locked_image_bytes(rows)
        reference_paths = [row["path"] for row in rows]
        _write_json(
            OUTPUT_DIR / "preflight.json",
            {**preflight, "image_bytes_verified": True, "n_images": len(rows)},
        )
        _write_json(
            OUTPUT_DIR / "environment.json",
            environment_metadata(),
        )
        status["phase"] = "scoring"
        _write_json(OUTPUT_DIR / "status.json", status)
        summaries = []
        for config in CONFIGS:
            config_id = config["id"]
            print(f"=== scoring {config_id} ===", flush=True)
            destination = OUTPUT_DIR / config_id
            _, metrics = score_held_out(config_id, output_dir=destination)
            if metrics["n"] != N_IMAGES:
                raise RuntimeError(f"{config_id} n={metrics['n']}")
            supports = [metrics["per_class"][name]["support"] for name in CLASS_NAMES]
            if supports != [N_PER_CLASS] * 6:
                raise RuntimeError(f"{config_id} supports {supports}")
            prediction_rows = load_prediction_alignment(config_id)
            paths = [item["path"] for item in prediction_rows]
            if paths != reference_paths:
                raise RuntimeError(f"{config_id} path order differs from the locked manifest")
            write_config_tables(config_id, metrics, destination)
            row = summary_row(metrics)
            summaries.append(row)
            status["scored"].append(config_id)
            status["last_completed_utc"] = _now()
            _write_json(OUTPUT_DIR / "status.json", status)
            print(
                f"{config_id} accuracy={row['accuracy']:.6f} "
                f"correct={row['correct']}/{row['n']} duration_s={row['duration_s']:.1f}",
                flush=True,
            )
        if len(summaries) != 21:
            raise RuntimeError(f"scored {len(summaries)} configurations, not 21")
        status["phase"] = "statistics"
        aggregates = multi_seed_aggregates(summaries)
        family = mcnemar_results(reference_paths)
        per_class_all = {}
        for config in CONFIGS:
            evaluation = _read_json(
                OUTPUT_DIR / config["id"] / f"{config['id']}_evaluation.json"
            )
            per_class_all[config["id"]] = evaluation["per_class"]
        write_results_table(summaries, OUTPUT_DIR / "results_table.csv")
        _write_json(OUTPUT_DIR / "results_table.json", summaries)
        _write_json(OUTPUT_DIR / "multi_seed_aggregates.json", aggregates)
        _write_json(OUTPUT_DIR / "per_class_results.json", per_class_all)
        _write_json(OUTPUT_DIR / "mcnemar_holm.json", family)
        _write_json(
            OUTPUT_DIR / "confidence_intervals.json",
            {
                item["config_id"]: {
                    "accuracy_wilson": _read_json(
                        OUTPUT_DIR / item["config_id"] / f"{item['config_id']}_evaluation.json"
                    )["accuracy_wilson"],
                    "per_class_recall_wilson": {
                        name: per_class_all[item["config_id"]][name]["recall_wilson"]
                        for name in CLASS_NAMES
                    },
                }
                for item in summaries
            },
        )
        closeout = {
            "status": "COMPLETED",
            "completed_utc": _now(),
            "n_scored": len(summaries),
            "official_trained_final_model": OFFICIAL_TRAINED_FINAL_MODEL,
            "official_trained_final_sha256": OFFICIAL_TRAINED_FINAL_SHA256,
            "held_out_used_for_selection": False,
            "comments_19_and_28": "partially_unresolved_historical_dataset_replacement",
            "pending_detector_pairs": 45851,
            "independence_disclosure": INDEPENDENCE_DISCLOSURE,
            "grant": grant,
            "preflight": {
                key: value for key, value in preflight.items() if key != "rows"
            },
            "output_dir": str(OUTPUT_DIR.relative_to(PROJECT_ROOT)),
            "audit_dir": str(AUDIT_DIR.relative_to(PROJECT_ROOT)),
            "report_md": str(
                (AUDIT_DIR / "final_integrity_report.md").relative_to(PROJECT_ROOT)
            ),
            "failure": None,
        }
        artifact_hashes = hash_tree(OUTPUT_DIR)
        closeout["artifact_files"] = artifact_hashes
        _write_json(OUTPUT_DIR / "closeout.json", closeout)
        _write_json(AUDIT_DIR / "final_integrity_report.json", closeout)
        write_integrity_report(
            {
                **closeout,
                "report_md": AUDIT_DIR / "final_integrity_report.md",
            }
        )
        status["phase"] = "completed"
        status["completed_utc"] = closeout["completed_utc"]
        _write_json(OUTPUT_DIR / "status.json", status)
        close_scoring_authorization(
            "COMPLETED",
            {"n_scored": 21, "output_dir": str(OUTPUT_DIR)},
        )
        print("evaluation completed", flush=True)
        return 0
    except Exception as exc:
        status["phase"] = "failed"
        status["failures"].append(str(exc))
        status["traceback"] = traceback.format_exc()
        status["failed_utc"] = _now()
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            _write_json(OUTPUT_DIR / "status.json", status)
            _write_json(AUDIT_DIR / "failure.json", status)
        except Exception:
            pass
        try:
            close_scoring_authorization(
                "FAILED",
                {"error": str(exc), "scored": status.get("scored", [])},
            )
        except Exception as close_exc:
            status["close_authorization_error"] = str(close_exc)
            _write_json(AUDIT_DIR / "failure.json", status)
        print("evaluation failed:", exc, flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
