"""Non-training preflight for the frozen 2016/492 clean-rerun configuration.

This module hashes manifests and checkpoints. It does not import TensorFlow,
train, score, or open the held-out 600-image set.
"""

import os
import stat
from pathlib import Path

from src.corrected_baselines.evidence import configuration, dataset_provenance
from src.corrected_baselines.protocol import (
    COMPARISON_NAME,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    HISTORICAL_EXPECTED_VAL_N,
    PHASE1_EPOCHS,
    PHASE1_LEARNING_RATE,
    PHASE2_EPOCHS,
    PHASE2_LEARNING_RATE,
    UNFREEZE_LAST_N,
)
from src.retraining.frozen_split_2026_11_21 import (
    CLEAN_PARENTS,
    CONTAMINATED_PARENTS,
    FREEZE_ID,
    FREEZE_RECORD_SHA256,
    FROZEN_TRAIN_SHA256,
    FROZEN_VAL_SHA256,
    HISTORICAL_EXPECTED_VAL_N as FROZEN_HISTORICAL_VAL_N,
    HISTORICAL_VAL_MANIFEST,
    HISTORICAL_VAL_SHA256,
    PROJECT_ROOT,
    clean_run_directory,
    read_frozen_split,
    refuse_contaminated_parent,
    refuse_historical_execution,
    reject_manifest,
    require_clean_parent,
    sha256_file,
)
from src.retraining.protocol import (
    BATCH_SIZE,
    EXPECTED_VAL_N as PROTOCOL_HISTORICAL_VAL_N,
    PHASE1_LEARNING_RATE as PROTOCOL_PHASE1_LR,
    PHASE2_LEARNING_RATE as PROTOCOL_PHASE2_LR,
)
from src.seed_study.protocol import EXPECTED_VAL_N as EXP012_VAL_N

CHECKS = []


def check(name, ok, detail):
    CHECKS.append({"check": name, "passed": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + ": " + str(detail))
    return bool(ok)


def _expect_raise(name, function, exception_type, text):
    try:
        function()
    except exception_type as exc:
        return check(name, text in str(exc), exc)
    except Exception as exc:
        return check(name, False, f"{type(exc).__name__}: {exc}")
    return check(name, False, "no exception")


def main():
    ok = True
    train_paths, val_paths = read_frozen_split()
    ok &= check("frozen train count", len(train_paths) == 2016, len(train_paths))
    ok &= check("frozen validation count", len(val_paths) == 492, len(val_paths))
    ok &= check(
        "frozen manifest hashes",
        sha256_file(PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt") == FROZEN_TRAIN_SHA256
        and sha256_file(PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt") == FROZEN_VAL_SHA256
        and sha256_file(PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/freeze_record.json") == FREEZE_RECORD_SHA256,
        FREEZE_ID,
    )
    provenance = dataset_provenance(train_paths, val_paths, 42)
    ok &= check(
        "active provenance records 2016 and 492",
        provenance["n_train"] == 2016
        and provenance["n_validation"] == 492
        and provenance["val_txt_sha256"] == FROZEN_VAL_SHA256
        and provenance["train_txt_sha256"] == FROZEN_TRAIN_SHA256
        and provenance["val_class_counts"] == dict(EXPECTED_VAL_COUNTS),
        provenance["val_manifest"],
    )
    ok &= check("active comparison id", COMPARISON_NAME == FREEZE_ID, COMPARISON_NAME)
    ok &= check("active validation count", EXPECTED_VAL_N == 492, EXPECTED_VAL_N)
    ok &= check(
        "historical protocol count remains 501",
        PROTOCOL_HISTORICAL_VAL_N == 501 and HISTORICAL_EXPECTED_VAL_N == 501 and FROZEN_HISTORICAL_VAL_N == 501,
        PROTOCOL_HISTORICAL_VAL_N,
    )
    ok &= check("EXP-012 remains on 505", EXP012_VAL_N == 505, EXP012_VAL_N)
    ok &= check(
        "hyperparameters unchanged",
        PROTOCOL_PHASE1_LR == 1e-3
        and PROTOCOL_PHASE2_LR == 1e-5
        and PHASE1_LEARNING_RATE == 1e-3
        and PHASE2_LEARNING_RATE == 1e-5
        and PHASE1_EPOCHS == 10
        and PHASE2_EPOCHS == 15
        and UNFREEZE_LAST_N == 30
        and BATCH_SIZE == 32,
        "Adam 1e-3 then 1e-5, 10 then 15 epochs, last 30 layers, batch 32",
    )
    for experiment in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
        config = configuration(experiment, 42)
        ok &= check(
            f"{experiment} class weight stays null",
            config["class_weight"] is None and config["comparison"] == FREEZE_ID,
            config["selection_rule"],
        )
    exp004 = configuration("EXP-004", 42)
    ok &= check(
        "EXP-004 augmentation unchanged",
        exp004["augmentation"]["RandomContrast"]["factor"] == [0.0, 0.2]
        and exp004["augmentation"]["RandomRotation"]["factor"] == 0.15
        and exp004["augmentation"]["RandomRotation"]["range_degrees"] == [-54.0, 54.0],
        exp004["augmentation"],
    )
    ok &= _expect_raise(
        "501-image validation manifest is rejected",
        lambda: reject_manifest(HISTORICAL_VAL_MANIFEST),
        RuntimeError,
        "Refusing the historical 501-image validation manifest",
    )
    ok &= check(
        "historical 501-image file is unchanged",
        sha256_file(HISTORICAL_VAL_MANIFEST) == HISTORICAL_VAL_SHA256
        and len([line for line in HISTORICAL_VAL_MANIFEST.read_text().splitlines() if line.strip()]) == 501,
        HISTORICAL_VAL_SHA256,
    )
    preserved = {
        "results/retraining_2026/audit/experiment_registry/registry.json": "3f2bee932362ef5998fecc725b044e994716fa1fe14ec50a47b511114559303c",
        "results/retraining_2026/audit/experiment_registry/table19_readiness.md": "8e29453609438af2974ada6809b42185c3d3ac6708825c0b9c92743587638e34",
        "results/retraining_2026/manifests/trashnet_seed42_provisional_492/val.txt": FROZEN_VAL_SHA256,
        "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt": FROZEN_TRAIN_SHA256,
    }
    for relative, expected in preserved.items():
        ok &= check(f"unchanged {Path(relative).name}", sha256_file(PROJECT_ROOT / relative) == expected, expected)
    freeze_dir = PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21"
    modes = {path.name: stat.S_IMODE(path.stat().st_mode) for path in freeze_dir.iterdir() if path.is_file()}
    ok &= check("freeze files remain read-only", set(modes.values()) == {0o444}, modes)
    for experiment in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
        for seed in (42, 123, 456):
            clean = clean_run_directory(experiment, seed)
            historical = PROJECT_ROOT / "experiments" / experiment / "runs" / f"seed_{seed}"
            ok &= check(
                f"{experiment} seed {seed} output is versioned",
                clean != historical and not clean.exists() and CLEAN_RUN_SUFFIX_PRESENT(clean),
                clean.relative_to(PROJECT_ROOT).as_posix(),
            )
    for key in CLEAN_PARENTS:
        ok &= _expect_raise(
            f"{key[0]} seed {key[1]} refuses its historical parent",
            lambda key=key: require_clean_parent(*key),
            FileNotFoundError,
            "Refusing historical checkpoint",
        )
    for experiment in ("EXP-006", "EXP-010", "EXP-011"):
        ok &= _expect_raise(
            f"{experiment} historical execution is refused",
            lambda experiment=experiment: refuse_historical_execution(experiment),
            RuntimeError,
            "cannot load a historical 501-image parent",
        )
    historical_checkpoint = PROJECT_ROOT / "experiments/EXP-004/runs/seed_42/published.keras"
    ok &= _expect_raise(
        "historical EXP-004 digest is refused by name",
        lambda: refuse_contaminated_parent(historical_checkpoint),
        RuntimeError,
        "Refusing historical checkpoint",
    )
    from src.retraining.image_content_reference import assert_image_content_reference

    ok &= check(
        "frozen image-content reference matches the approved rollup",
        assert_image_content_reference() == (
            "3c6c884f7c281ceef1dfc89549455bdd19703eef2954076f004ef084aef47332"
        ),
        "2,508 image bytes",
    )
    exp011 = Path("src/evaluation/evaluate_final_model.py").read_text(encoding="utf-8")
    ok &= check(
        "EXP-011 script stops before the held-out set",
        "raise SystemExit" in exp011.split("import os", 1)[0],
        "SystemExit precedes the dataset import",
    )
    ok &= check(
        "held-out directory was not required",
        "data/real_test_dataset" not in "\n".join(train_paths + val_paths),
        "no held-out path in the frozen split",
    )
    print(f"{sum(item['passed'] for item in CHECKS)}/{len(CHECKS)} passed")
    if not ok:
        raise SystemExit(1)


def CLEAN_RUN_SUFFIX_PRESENT(path):
    return path.name.endswith("_freeze_2026_11_21")


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    main()
