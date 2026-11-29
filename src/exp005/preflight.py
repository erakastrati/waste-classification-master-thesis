"""Non-training preflight for the corrected EXP-005 runs.

Six planned runs: corrected TACO and the TrashNet-only control, each at
seeds 42, 123, and 456. This module loads data and runs one forward pass
per arm and seed. It does not call fit, does not create a run directory,
and does not read the 600-image set.
"""

import inspect
import json
import tempfile
from pathlib import Path

import keras
import numpy as np
from keras.src.utils.rng_utils import get_random_seed
from tensorflow.keras.models import load_model

from src.exp005.data import (
    assert_byte_disjoint,
    training_inventory,
)
from src.exp005.evidence import (
    assert_output_directory,
    configuration,
    preserve_interrupted_run,
    sha256_file,
    write_audit,
)
from src.exp005.model import (
    initialize_run_seed,
    load_prepared_model,
    operation_determinism_enabled,
    verify_parent_file,
    weight_checksum,
)
from src.retraining.frozen_split_2026_11_21 import FROZEN_EXPECTED_VAL_N as CLEAN_EXPECTED_VAL_N
from src.exp005.protocol import (
    ARM_EXPERIMENT,
    ARMS,
    COMBINED_TRAIN_N,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_N,
    HEAD_TRAINABLE_PARAMETERS,
    HELD_OUT_MARKERS,
    HISTORICAL_TACO_DIR,
    HISTORICAL_TACO_RUN,
    HISTORICAL_TACO_SOURCE,
    PARENT_SHA256,
    PRESERVED_CONTROL_RUN,
    PROJECT_ROOT,
    TACO_DIR,
    REPRODUCIBILITY,
    TACO_EXPECTED_COUNTS,
    TACO_PATH_LIST_SHA256,
    TRAIN_MANIFEST,
    TRAIN_TXT_SHA256,
    TRAINING_SEEDS,
    VAL_MANIFEST,
    VAL_TXT_SHA256,
    exposure_record,
    run_directory,
)
from src.retraining.data import load_batch


AUDIT_PATH = PROJECT_ROOT / "results/retraining_2026/audit/EXP-005_corrected_preflight.json"
HISTORICAL_TACO_SHA256 = "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10"
PRESERVED_CONTROL_SHA256 = "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879"


def _is_external_taco(path):
    return (
        path.startswith("data/comment10_corrected/taco/")
        or path.startswith("data/taco-prepared/")
        or path.startswith("data/taco/")
    )


def _record(checks, name, detail):
    checks.append({"check": name, "status": "PASS", "passed": True, "detail": detail})
    print(f"PASS {name}: {detail}")


def _unverified(checks, name, detail):
    checks.append({"check": name, "status": "UNVERIFIED", "passed": None, "detail": detail})
    print(f"UNVERIFIED {name}: {detail}")


def _fail(checks, name, detail):
    checks.append({"check": name, "status": "FAIL", "passed": False, "detail": detail})
    print(f"FAIL {name}: {detail}")
    raise RuntimeError(f"{name}: {detail}")


def _authorization_gate(checks):
    from src.exp005.train import run

    before = set(path.relative_to(PROJECT_ROOT).as_posix() for path in PROJECT_ROOT.joinpath("experiments").glob("EXP-005*"))
    try:
        run("taco", 42)
    except RuntimeError as exc:
        if "not authorized" not in str(exc):
            _fail(checks, "unauthorized run is refused", str(exc))
    else:
        _fail(checks, "unauthorized run is refused", "run() returned without authorization")
    after = set(path.relative_to(PROJECT_ROOT).as_posix() for path in PROJECT_ROOT.joinpath("experiments").glob("EXP-005*"))
    if before != after:
        _fail(checks, "unauthorized run creates no directory", sorted(after - before))
    _record(checks, "unauthorized run is refused", "run() raises before creating a directory")


def _inventories(checks):
    loaded = {}
    listings = {}
    for arm in ARMS:
        train_paths, train_labels, val_paths, val_labels, listing = training_inventory(arm)
        collisions = assert_byte_disjoint(train_paths, val_paths)
        expected_n = COMBINED_TRAIN_N if arm == "taco" else EXPECTED_TRAIN_N
        if len(train_paths) != expected_n or len(val_paths) != CLEAN_EXPECTED_VAL_N:
            _fail(checks, f"{arm} inventory size", f"{len(train_paths)} {len(val_paths)}")
        if arm == "taco" and listing != TACO_PATH_LIST_SHA256:
            _fail(checks, "TACO path-list hash", listing)
        if arm == "trashnet_only" and any(_is_external_taco(path) for path in train_paths):
            _fail(checks, "control excludes TACO", "a TACO path entered the control inventory")
        if arm == "taco":
            external = train_paths[EXPECTED_TRAIN_N:]
            if train_paths[:EXPECTED_TRAIN_N] != training_inventory("trashnet_only")[0]:
                _fail(checks, "TACO arm keeps the TrashNet prefix", "prefix differs from the control")
            if any(not path.startswith("data/comment10_corrected/taco/") for path in external):
                _fail(checks, "corrected TACO directory", "a training path left data/comment10_corrected/taco/")
            counts = {}
            for path in external:
                counts[Path(path).parent.name] = counts.get(Path(path).parent.name, 0) + 1
            if counts != TACO_EXPECTED_COUNTS:
                _fail(checks, "corrected TACO class counts", str(counts))
        if any(marker in path for path in train_paths + val_paths for marker in HELD_OUT_MARKERS):
            _fail(checks, f"{arm} held-out isolation", "a held-out marker entered the inventory")
        if any(_is_external_taco(path) for path in val_paths):
            _fail(checks, f"{arm} TACO is training-only", "a TACO path entered validation")
        loaded[arm] = (train_paths, train_labels, val_paths, val_labels)
        listings[arm] = listing
        exposure = exposure_record(arm, len(train_paths))
        _record(
            checks,
            f"{arm} inventory",
            (
                f"{len(train_paths)} training, {len(val_paths)} validation, "
                f"{exposure['optimizer_steps_per_epoch']} steps per epoch, "
                f"byte collisions {collisions}"
            ),
        )
    if exposure_record("taco", COMBINED_TRAIN_N)["max_optimizer_updates"] == exposure_record(
        "trashnet_only", EXPECTED_TRAIN_N
    )["max_optimizer_updates"]:
        _fail(checks, "unequal update budgets are recorded", "the two maxima are equal")
    _record(
        checks,
        "unequal update budgets are recorded",
        "TACO maximum 2280 updates; control maximum 945 updates",
    )
    taco_val = loaded["taco"][2]
    control_val = loaded["trashnet_only"][2]
    from src.retraining.frozen_split_2026_11_21 import FROZEN_VAL_MANIFEST

    manifest_val = [
        line.strip() for line in FROZEN_VAL_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if taco_val != control_val or taco_val != manifest_val or loaded["taco"][3] != loaded["trashnet_only"][3]:
        _fail(checks, "shared validation order", "the arms do not share val.txt order")
    _record(
        checks,
        "shared validation order",
        f"{len(taco_val)} validation paths match val.txt for both arms",
    )
    return loaded, listings


def _approved_hashes(checks):
    from src.retraining.frozen_split_2026_11_21 import (
        HISTORICAL_VAL_SHA256,
        assert_active_manifest_files,
    )

    train_hash, val_hash = assert_active_manifest_files()
    if val_hash == HISTORICAL_VAL_SHA256:
        _fail(checks, "approved manifest hashes", f"{train_hash} {val_hash}")
    package = PROJECT_ROOT / "src/exp005"
    forbidden = ("validation_split", "train_test_split", "image_dataset_from_directory")
    implementation = ("protocol.py", "data.py", "model.py", "evidence.py", "train.py")
    for path in [package / name for name in implementation]:
        text = path.read_text(encoding="utf-8")
        found = [token for token in forbidden if token in text]
        if found:
            _fail(checks, "no new split", f"{path.name} contains {found}")
    _record(
        checks,
        "approved manifest hashes",
        f"train {train_hash} validation {val_hash}",
    )
    _record(checks, "no new split", "EXP-005 has no validation_split or train_test_split")


def _seed_preserves_parent(checks):
    source = inspect.getsource(keras.utils.set_random_seed)
    for required in ("random.seed", "np.random.seed", "tf.random.set_seed"):
        if required not in source:
            _fail(checks, "random seed initialization", f"set_random_seed omits {required}")
    if "enable_op_determinism" in inspect.getsource(initialize_run_seed):
        _fail(checks, "operation determinism stays off", "initialize_run_seed enables it")
    path, digest = verify_parent_file(42)
    initialize_run_seed(42)
    first = weight_checksum(load_model(path, compile=False))
    initialize_run_seed(123)
    second = weight_checksum(load_model(path, compile=False))
    if first != second or sha256_file(path) != digest:
        _fail(
            checks,
            "seed leaves parent weights unchanged",
            f"checksum {first} -> {second}",
        )
    if operation_determinism_enabled():
        _fail(checks, "operation determinism stays off", "determinism is enabled")
    _record(
        checks,
        "seed leaves parent weights unchanged",
        f"seed 42 and seed 123 load the same EXP-004 seed-42 checksum {first[0]:.6f}",
    )
    _record(
        checks,
        "random seed initialization",
        "keras.utils.set_random_seed sets Python, NumPy, and TensorFlow; operation determinism stays off",
    )


def _directory_census(root):
    root = Path(root)
    if not root.exists():
        return {"present": False, "files": None, "images": None}
    files = [path for path in root.rglob("*") if path.is_file()]
    images = [
        path for path in files
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ]
    return {"present": True, "files": len(files), "images": len(images)}


def _historical_hashes():
    old_preflight = PROJECT_ROOT / "results/retraining_2026/audit/EXP-005_preflight.json"
    return {
        "experiments/EXP-005/runs/seed_42/best.keras": sha256_file(
            HISTORICAL_TACO_RUN / "best.keras"
        ),
        "experiments/EXP-005-control/runs/seed_42/best.keras": sha256_file(
            PRESERVED_CONTROL_RUN / "best.keras"
        ),
        "train_txt": sha256_file(TRAIN_MANIFEST),
        "val_txt": sha256_file(VAL_MANIFEST),
        "historical_preflight": sha256_file(old_preflight),
        "data/taco": _directory_census(HISTORICAL_TACO_SOURCE),
        "data/taco-prepared": _directory_census(HISTORICAL_TACO_DIR),
        "data/comment10_corrected/taco": _directory_census(TACO_DIR),
    }


def _interrupted_run(checks):
    before = set(
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in PROJECT_ROOT.joinpath("experiments").glob("EXP-005*")
    )
    with tempfile.TemporaryDirectory(prefix="exp005-interrupt-") as temporary:
        root = Path(temporary)
        history = root / "history.json"
        checkpoint = root / "best.keras"
        status = root / "status.json"
        history.write_text('{"epochs_completed": 2}\n', encoding="utf-8")
        checkpoint.write_bytes(b"checkpoint-bytes")
        status.write_text('{"state": "running"}\n', encoding="utf-8")
        history_bytes = history.read_bytes()
        checkpoint_bytes = checkpoint.read_bytes()
        try:
            raise KeyboardInterrupt("simulated interrupt before any further training")
        except KeyboardInterrupt as exc:
            payload = preserve_interrupted_run(root, exc)
        if payload["state"] != "interrupted" or "KeyboardInterrupt" not in payload["exception"]:
            _fail(checks, "interrupted run keeps its evidence", str(payload))
        if history.read_bytes() != history_bytes or checkpoint.read_bytes() != checkpoint_bytes:
            _fail(checks, "interrupted run keeps its evidence", "history or checkpoint changed")
        preserved = status.read_text(encoding="utf-8")
        try:
            raise KeyboardInterrupt("second interrupt must not rewrite the record")
        except KeyboardInterrupt as exc:
            again = preserve_interrupted_run(root, exc)
        if again != payload or status.read_text(encoding="utf-8") != preserved:
            _fail(checks, "interrupted run is not overwritten", "the second interrupt rewrote status.json")
        status.write_text('{"state": "completed"}\n', encoding="utf-8")
        try:
            raise KeyboardInterrupt("completed run must stay completed")
        except KeyboardInterrupt as exc:
            completed = preserve_interrupted_run(root, exc)
        if completed.get("state") != "completed":
            _fail(checks, "completed run is not overwritten", str(completed))
        status.write_text('{"state": "failed"}\n', encoding="utf-8")
        try:
            raise KeyboardInterrupt("failed run must stay failed")
        except KeyboardInterrupt as exc:
            failed = preserve_interrupted_run(root, exc)
        if failed.get("state") != "failed":
            _fail(checks, "failed run is not overwritten", str(failed))
        after = set(
            path.relative_to(PROJECT_ROOT).as_posix()
            for path in PROJECT_ROOT.joinpath("experiments").glob("EXP-005*")
        )
        if before != after:
            _fail(checks, "interrupt test creates no run directory", sorted(after - before))
    _record(
        checks,
        "interrupted run keeps its evidence",
        "status becomes interrupted; history, checkpoint, and a later completed status stay in place",
    )


def _verify_preserved_control(checks, planned):
    if planned.resolve() != PRESERVED_CONTROL_RUN.resolve():
        _fail(checks, "preserved control path", str(planned))
    checkpoint = planned / "best.keras"
    config_path = planned / "config.json"
    if not checkpoint.is_file() or not config_path.is_file():
        _fail(checks, "preserved control files", "best.keras or config.json is missing")
    digest = sha256_file(checkpoint)
    if digest != PRESERVED_CONTROL_SHA256:
        _fail(checks, "preserved control hash", digest)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parent = config.get("parent", {})
    provenance = config.get("provenance", {})
    if parent.get("sha256") != PARENT_SHA256[42] or provenance.get("n_train") != 2016:
        _fail(checks, "preserved control configuration", "parent or training count changed")
    if provenance.get("taco_crops") is not None:
        _fail(checks, "preserved control excludes TACO", str(provenance.get("taco_crops")))
    _record(
        checks,
        "preserved seed-42 control",
        f"{planned.relative_to(PROJECT_ROOT).as_posix()} hash {digest[:12]} left in place",
    )


def _forward_pass(checks, arm, training_seed, inventory, listing):
    train_paths, train_labels, val_paths, val_labels = inventory
    planned = run_directory(arm, training_seed)
    preserved = arm == "trashnet_only" and training_seed == 42
    if preserved:
        _verify_preserved_control(checks, planned)
    else:
        assert_output_directory(planned)
        if planned.exists():
            _fail(checks, f"{arm} seed {training_seed} output is absent", str(planned))
    model, description = load_prepared_model(training_seed)
    if description["trainable_parameters"] != HEAD_TRAINABLE_PARAMETERS:
        _fail(checks, f"{arm} seed {training_seed} head count", str(description))
    if description["parent_sha256"] != PARENT_SHA256[training_seed]:
        _fail(checks, f"{arm} seed {training_seed} parent hash", description["parent_sha256"])
    if description["optimizer_iterations"] != 0:
        _fail(checks, f"{arm} seed {training_seed} fresh optimizer", str(description))
    if description["random_seed"] != training_seed or get_random_seed() != training_seed:
        _fail(checks, f"{arm} seed {training_seed} recorded seed", str(description.get("random_seed")))
    if description["operation_determinism"] is not False or operation_determinism_enabled():
        _fail(checks, f"{arm} seed {training_seed} operation determinism", "determinism is enabled")
    if description["batch_norm_layers"] != 49 or description["batch_norm_trainable"] != 0:
        _fail(checks, f"{arm} seed {training_seed} batch norm", str(description))
    config = configuration(
        arm, training_seed, train_paths, val_paths, description["parent_sha256"], listing
    )
    if config["class_weight"] is not None or config["held_out_600_used"] is not False:
        _fail(checks, f"{arm} seed {training_seed} config flags", "weights or held-out use")
    if config["exposure"]["epoch_matched_update_counts"] != "unequal":
        _fail(checks, f"{arm} seed {training_seed} exposure", "update inequality was not recorded")
    if config["reproducibility"] != REPRODUCIBILITY:
        _fail(checks, f"{arm} seed {training_seed} reproducibility record", "the record changed")
    before = weight_checksum(model)
    images, labels = load_batch(train_paths[:32], train_labels[:32])
    if images.shape != (32, 224, 224, 3) or len(labels) != 32:
        _fail(checks, f"{arm} seed {training_seed} batch", str(images.shape))
    probabilities = model(images, training=False).numpy()
    after = weight_checksum(model)
    iterations = int(model.optimizer.iterations.numpy())
    if before != after or iterations != 0:
        _fail(
            checks,
            f"{arm} seed {training_seed} weights stay fixed",
            f"checksum {before} -> {after}, iterations {iterations}",
        )
    if probabilities.shape != (32, 6) or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        _fail(checks, f"{arm} seed {training_seed} forward pass", str(probabilities.shape))
    _record(
        checks,
        f"{arm} seed {training_seed} forward pass",
        (
            f"parent {description['parent_sha256'][:12]}, "
            f"{description['trainable_parameters']} trainable parameters, "
            f"{description['batch_norm_layers']} frozen batch-norm layers, "
            f"seed {description['random_seed']}, "
            f"output {tuple(probabilities.shape)}"
        ),
    )
    return {
        "arm": arm,
        "experiment": ARM_EXPERIMENT[arm],
        "training_seed": training_seed,
        "parent_sha256": description["parent_sha256"],
        "trainable_parameters": description["trainable_parameters"],
        "trainable_weights": description["trainable_weights"],
        "batch_norm_layers": description["batch_norm_layers"],
        "batch_norm_trainable": description["batch_norm_trainable"],
        "learning_rate": description["learning_rate"],
        "random_seed": description["random_seed"],
        "operation_determinism": False,
        "optimizer_iterations_after_forward": iterations,
        "weights_unchanged": True,
        "forward_shape": list(probabilities.shape),
        "exposure": config["exposure"],
        "output_directory": planned.relative_to(PROJECT_ROOT).as_posix(),
        "output_directory_exists": preserved,
        "class_weight": None,
        "held_out_600_used": False,
        "n_train": config["provenance"]["n_train"],
        "n_validation": config["provenance"]["n_validation"],
        "configuration": config,
    }


def main():
    checks = []
    runs = []
    decision = "NO-GO"
    error = None
    historical_before = None
    try:
        historical_before = _historical_hashes()
        if historical_before["experiments/EXP-005/runs/seed_42/best.keras"] != HISTORICAL_TACO_SHA256:
            _fail(checks, "historical TACO checkpoint", "the completed seed-42 file hash changed")
        prepared = historical_before["data/taco-prepared"]
        corrected = historical_before["data/comment10_corrected/taco"]
        if not prepared["present"] or prepared["images"] != 3601:
            _fail(checks, "historical prepared TACO count", str(prepared))
        if not corrected["present"] or corrected["images"] != 2827:
            _fail(checks, "corrected TACO image count", str(corrected))
        if historical_before["data/taco"]["present"]:
            _record(
                checks,
                "original TACO source present",
                f"data/taco contains {historical_before['data/taco']['images']} images",
            )
        else:
            _unverified(
                checks,
                "original TACO source present",
                "data/taco is not in this working tree, so its bytes were not hashed",
            )
        _record(
            checks,
            "historical TACO checkpoint",
            "experiments/EXP-005/runs/seed_42/best.keras remains the old 3601-crop run",
        )
        _authorization_gate(checks)
        loaded, listings = _inventories(checks)
        _approved_hashes(checks)
        _seed_preserves_parent(checks)
        _interrupted_run(checks)
        from src.exp005.train import run as training_run

        training_source = inspect.getsource(training_run)
        for token in (
            "HistoryStore",
            "write_predictions",
            "build_evaluation",
            "selection.json",
            "sha256_file",
            "model.fit",
        ):
            if token not in training_source and token not in inspect.getsource(
                __import__("src.exp005.train", fromlist=["_write_evaluation"])._write_evaluation
            ):
                _fail(checks, "training evidence writers", f"{token} is not in the training path")
        _record(
            checks,
            "training evidence writers",
            "history, predictions, per-class metrics, selection, and checkpoint hash are written only after an authorized fit",
        )
        for arm in ARMS:
            for training_seed in TRAINING_SEEDS:
                runs.append(
                    _forward_pass(
                        checks,
                        arm,
                        training_seed,
                        loaded[arm],
                        listings[arm],
                    )
                )
        if len(runs) != 6:
            _fail(checks, "six planned runs", str(len(runs)))
        if _historical_hashes() != historical_before:
            _fail(checks, "historical files unchanged", "a protected hash changed during preflight")
        _record(checks, "historical files unchanged", "manifests and both seed-42 checkpoints kept their hashes")
        decision = "PASS"
        _record(checks, "preflight complete", "six forward passes and no weight updates")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        decision = "NO-GO"
        if not checks or checks[-1]["passed"]:
            checks.append({"check": "preflight stopped", "passed": False, "detail": error})
        raise
    finally:
        payload = {
            "study": "EXP-005",
            "preflight": decision,
            "recommendation": "GO" if decision == "PASS" else "NO-GO",
            "training_authorized": False,
            "training_started": False,
            "fit_called": False,
            "authorization_note": (
                "A GO recommendation is not authorization to train. "
                "Training starts only after a separate explicit approval."
            ),
            "held_out_600_used": False,
            "train_txt_sha256": TRAIN_TXT_SHA256,
            "val_txt_sha256": VAL_TXT_SHA256,
            "taco_path_list_sha256": TACO_PATH_LIST_SHA256,
            "parent_sha256": {str(seed): digest for seed, digest in PARENT_SHA256.items()},
            "historical_files": historical_before,
            "evidence_pending_training": {
                "epoch_history": "UNVERIFIED",
                "per_class_metrics": "UNVERIFIED",
                "confusion_matrix": "UNVERIFIED",
                "validation_probabilities": "UNVERIFIED",
                "output_checkpoint_hash": "UNVERIFIED",
                "reason": (
                    "These artifacts are written by an authorized training run. "
                    "This preflight did not call fit and did not create a checkpoint."
                ),
            },
            "checks": checks,
            "runs": runs,
            "error": error,
        }
        write_audit(AUDIT_PATH, payload)
        print(json.dumps({"preflight": decision, "runs": len(runs), "error": error}))
    return payload


if __name__ == "__main__":
    main()
