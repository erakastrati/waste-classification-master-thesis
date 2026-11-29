"""Non-training tests for clean-run evidence integrity.

These tests write synthetic files under a temporary audit directory. They do
not train, load a model, or open the held-out 600-image set.
"""

import csv
import hashlib
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.corrected_baselines.evidence import (
    PREDICTION_COLUMNS,
    PROBABILITY_SUM_ATOL,
    HistoryStore,
    RunTiming,
    StrictBest,
    assert_predictions_match_frozen_validation,
    assert_run_integrity,
    build_evaluation,
    checkpoint_inventory_record,
    finalize_completed_run,
    mark_run_stopped,
    selected_checkpoint_record,
    sha256_file,
    write_json,
    write_predictions,
    write_status,
)
from src.corrected_baselines.protocol import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    COMPARISON_NAME,
    EVALUATED_FILE,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    HISTORICAL_VAL_TXT_SHA256,
    PROJECT_ROOT,
    TRAIN_MANIFEST,
    TRAIN_TXT_SHA256,
    TRAINING_SEEDS,
    VAL_MANIFEST,
    VAL_TXT_SHA256,
    assert_safe_output,
    refuse_existing_run,
)
from src.corrected_baselines.report import (
    CLEAN_SUMMARY_PATH,
    HISTORICAL_SUMMARY_PATH,
    clean_per_class_path,
    clean_summary_directory,
    load_completed_runs,
    refuse_historical_summary_destination,
    write_summary,
)
from src.corrected_baselines.snapshot import capture_source_snapshot


FIXTURE_ROOT = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/_evidence_integrity_test_2026_11_21"
)


def _frozen_validation():
    paths = []
    labels = []
    for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if not relative:
            continue
        paths.append(relative)
        labels.append(CLASS_TO_INDEX[relative.split("/")[2]])
    if len(paths) != EXPECTED_VAL_N:
        raise AssertionError(len(paths))
    return paths, labels


def _read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def _probabilities(labels):
    probabilities = np.zeros((len(labels), len(CLASS_NAMES)), dtype=float)
    for index, label in enumerate(labels):
        probabilities[index, label] = 1.0
    return probabilities


def _write_snapshot(run_dir):
    root = run_dir / "source_snapshot" / "files"
    contents = {
        "src/corrected_baselines/train.py": b"fixture-baseline",
        "src/retraining/train.py": b"fixture-efficient",
        "requirements.txt": b"fixture-requirements",
    }
    listed = []
    for relative, content in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        listed.append({"relative": relative, "sha256": hashlib.sha256(content).hexdigest()})
    write_json(run_dir / "source_snapshot" / "manifest.json", {
        "git": {"commit": "a" * 40, "dirty": True},
        "installed_versions": {"tensorflow": "2.16.2", "keras": "3.10.0"},
        "frozen_manifests": {
            "train_txt_sha256": TRAIN_TXT_SHA256,
            "val_txt_sha256": VAL_TXT_SHA256,
            "image_count": 2508,
        },
        "imagenet_weights": [{"name": "efficientnetb0_notop.h5", "bytes": 1, "sha256": "b" * 64}],
        "files": listed,
        "excluded": ["data/real_test_dataset", "venv"],
    })


def _write_run(run_dir, experiment, training_seed, checkpoint_bytes, status, provenance=None, selection_sha=None):
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = run_dir / EVALUATED_FILE[experiment]
    checkpoint.write_bytes(checkpoint_bytes)
    source = None
    if experiment in {"EXP-003", "EXP-004"}:
        source = run_dir / "phase1_best.keras"
        source.write_bytes(checkpoint_bytes)
    identity = selected_checkpoint_record(run_dir, checkpoint, source_path=source)
    if selection_sha is not None:
        identity["sha256"] = selection_sha
    epoch = 10 if experiment == "EXP-001" else 1
    paths, labels = _frozen_validation()
    selection = {
        "file": checkpoint.name,
        "rule": "test fixture",
        "phase": 1,
        "epoch_in_phase": epoch,
        "global_epoch": epoch,
        **identity,
    }
    if experiment == "EXP-002":
        (run_dir / "phase1_best.keras").write_bytes(checkpoint_bytes)
        (run_dir / "phase2_best.keras").write_bytes(b"phase2-independent")
        selection["preserved_checkpoints"] = [
            checkpoint_inventory_record(
                run_dir, "phase1_best", "phase1_best.keras", 1, 1, 1, 1.0, False
            ),
            checkpoint_inventory_record(
                run_dir, "phase2_best", "phase2_best.keras", 2, 1, 2, 0.4, False
            ),
            checkpoint_inventory_record(
                run_dir, "global_best", "best.keras", 1, epoch, epoch, 1.0, True
            ),
        ]
    write_json(run_dir / "selection.json", selection)
    write_predictions(run_dir / "val_predictions.csv", paths, labels, _probabilities(labels))
    evaluation = build_evaluation(experiment, training_seed, labels, _probabilities(labels), 0.2, selection)
    write_json(run_dir / "evaluation.json", evaluation)
    write_json(run_dir / "history.json", {
        "epochs": [{
            "phase": 1,
            "epoch_in_phase": epoch,
            "global_epoch": epoch,
            "loss": 1.0,
            "accuracy": 0.2,
            "val_loss": 0.4,
            "val_accuracy": 1.0,
            "learning_rate": 0.001,
        }],
        "selection_progress": {
            "phase": 1,
            "epoch_in_phase": epoch,
            "global_epoch": epoch,
            "monitor": "val_accuracy",
            "monitored_value": 1.0,
        },
    })
    phases = [1] if experiment == "EXP-001" else [1, 2]
    write_json(run_dir / "timing.json", {
        "started_at": "2026-11-25T12:00:00.000000Z",
        "ended_at": "2026-11-25T12:00:01.000000Z",
        "duration_seconds": 1.0,
        "phases": [
            {
                "phase": phase,
                "started_at": "2026-11-25T12:00:00.000000Z",
                "ended_at": "2026-11-25T12:00:01.000000Z",
                "duration_seconds": 1.0,
            }
            for phase in phases
        ],
    })
    _write_snapshot(run_dir)
    write_json(run_dir / "environment.json", {"tensorflow": "not-loaded"})
    (run_dir / "warnings.txt").write_text("", encoding="utf-8")
    record = {
        "comparison": COMPARISON_NAME,
        "experiment": experiment,
        "provenance": provenance or {
            "train_txt_sha256": TRAIN_TXT_SHA256,
            "val_txt_sha256": VAL_TXT_SHA256,
            "n_train": EXPECTED_TRAIN_N,
            "n_validation": EXPECTED_VAL_N,
            "train_class_counts": dict(EXPECTED_TRAIN_COUNTS),
            "val_class_counts": dict(EXPECTED_VAL_COUNTS),
        },
    }
    write_json(run_dir / "config.json", record)
    write_status(run_dir / "status.json", status)
    return checkpoint, selection


class EvidenceIntegrityTests(unittest.TestCase):
    def setUp(self):
        if FIXTURE_ROOT.exists():
            shutil.rmtree(FIXTURE_ROOT)
        FIXTURE_ROOT.mkdir(parents=True)

    def tearDown(self):
        if FIXTURE_ROOT.exists():
            shutil.rmtree(FIXTURE_ROOT)

    def _run_dir(self, experiment, seed):
        return FIXTURE_ROOT / experiment / f"seed_{seed}_freeze_2026_11_21"

    def test_checkpoint_hash_matches_the_bytes_used_for_evaluation(self):
        run_dir = self._run_dir("EXP-001", 42)
        checkpoint, selection = _write_run(run_dir, "EXP-001", 42, b"clean-exp001-seed42", "running")
        finalized = finalize_completed_run(run_dir, "EXP-001")
        self.assertEqual(finalized["checkpoint_sha256"], selection["sha256"])
        self.assertTrue(selection["relative_path"].endswith("seed_42_freeze_2026_11_21/model.keras"))
        self.assertEqual(json_state(run_dir), "completed")
        other = self._run_dir("EXP-001", 123)
        _other_checkpoint, other_selection = _write_run(other, "EXP-001", 123, b"clean-exp001-seed123", "running")
        self.assertNotEqual(selection["sha256"], other_selection["sha256"])
        self.assertNotEqual(selection["relative_path"], other_selection["relative_path"])

    def test_wrong_or_missing_checkpoint_hash_is_rejected(self):
        run_dir = self._run_dir("EXP-002", 42)
        _write_run(run_dir, "EXP-002", 42, b"clean-exp002", "running", selection_sha="a" * 64)
        with self.assertRaises(RuntimeError):
            finalize_completed_run(run_dir, "EXP-002")
        self.assertNotEqual(json_state(run_dir), "completed")
        missing = self._run_dir("EXP-002", 123)
        _checkpoint, selection = _write_run(missing, "EXP-002", 123, b"clean-exp002-missing", "running")
        del selection["sha256"]
        write_json(missing / "selection.json", selection)
        evaluation = json.loads((missing / "evaluation.json").read_text(encoding="utf-8"))
        evaluation.pop("checkpoint_sha256", None)
        write_json(missing / "evaluation.json", evaluation)
        with self.assertRaises(RuntimeError):
            finalize_completed_run(missing, "EXP-002")
        self.assertNotEqual(json_state(missing), "completed")
        intact = self._run_dir("EXP-004", 456)
        checkpoint, _selection = _write_run(intact, "EXP-004", 456, b"phase-and-published", "running")
        finalize_completed_run(intact, "EXP-004")
        checkpoint.write_bytes(b"replaced-after-completion")
        with self.assertRaises(RuntimeError):
            assert_run_integrity(intact, "EXP-004", require_completed=True)

    def test_historical_directory_and_incomplete_or_interrupted_runs_are_rejected(self):
        historical = FIXTURE_ROOT / "EXP-003" / "seed_42"
        historical.mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            selected_checkpoint_record(historical, historical / "published.keras")
        clean = self._run_dir("EXP-003", 42)
        _write_run(clean, "EXP-003", 42, b"published-bytes", "interrupted")
        with self.assertRaises(RuntimeError):
            assert_run_integrity(clean, "EXP-003", require_completed=True)
        failed = self._run_dir("EXP-003", 123)
        _write_run(failed, "EXP-003", 123, b"failed-bytes", "failed")
        with self.assertRaises(RuntimeError):
            assert_run_integrity(failed, "EXP-003", require_completed=True)
        partial = self._run_dir("EXP-003", 456)
        _write_run(partial, "EXP-003", 456, b"partial-bytes", "running")
        (partial / "evaluation.json").unlink()
        with self.assertRaises(RuntimeError):
            finalize_completed_run(partial, "EXP-003")
        self.assertNotEqual(json_state(partial), "completed")

    def test_mixed_manifest_is_rejected(self):
        run_dir = self._run_dir("EXP-001", 456)
        _write_run(
            run_dir,
            "EXP-001",
            456,
            b"mixed-manifest",
            "running",
            provenance={
                "train_txt_sha256": TRAIN_TXT_SHA256,
                "val_txt_sha256": HISTORICAL_VAL_TXT_SHA256,
                "n_train": EXPECTED_TRAIN_N,
                "n_validation": 501,
            },
        )
        with self.assertRaises(RuntimeError):
            finalize_completed_run(run_dir, "EXP-001")

    def test_three_seed_summary_reads_only_clean_completed_runs(self):
        directories = {}
        for experiment in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
            for seed in TRAINING_SEEDS:
                run_dir = self._run_dir(experiment, seed)
                _write_run(run_dir, experiment, seed, f"{experiment}-{seed}".encode(), "running")
                finalize_completed_run(run_dir, experiment)
                directories[(experiment, seed)] = run_dir

        def fake_clean(experiment, training_seed):
            return directories[(experiment, int(training_seed))]

        with patch("src.retraining.frozen_split_2026_11_21.clean_run_directory", fake_clean):
            loaded = load_completed_runs()
        self.assertEqual(set(loaded), {"EXP-001", "EXP-002", "EXP-003", "EXP-004"})
        for experiment, rows in loaded.items():
            self.assertEqual([row["training_seed"] for row in rows], list(TRAINING_SEEDS))
            for row in rows:
                self.assertEqual(row["n_validation"], 492)
                self.assertIn("_freeze_2026_11_21/", row["checkpoint_relative_path"])
                self.assertNotIn("/seed_42/", row["checkpoint_relative_path"])
        interrupted = directories[("EXP-001", 42)]
        write_status(interrupted / "status.json", "interrupted")
        with patch("src.retraining.frozen_split_2026_11_21.clean_run_directory", fake_clean):
            with self.assertRaises(RuntimeError):
                load_completed_runs()

    def test_real_summary_reader_does_not_fall_back_to_historical_directories(self):
        for experiment in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
            for seed in TRAINING_SEEDS:
                clean = clean_summary_directory(experiment, seed)
                historical = PROJECT_ROOT / "experiments" / experiment / "runs" / f"seed_{seed}"
                self.assertNotEqual(clean.resolve(), historical.resolve())
                self.assertFalse(clean.exists())
                self.assertTrue(historical.exists())
        with self.assertRaises(FileNotFoundError) as caught:
            load_completed_runs()
        self.assertIn("Historical seed directories are not a substitute", str(caught.exception))

    def test_prediction_table_must_match_the_frozen_validation_manifest(self):
        run_dir = self._run_dir("EXP-001", 42)
        _write_run(run_dir, "EXP-001", 42, b"prediction-check", "running")
        prediction_path = run_dir / "val_predictions.csv"
        rewritten = prediction_path.read_text(encoding="utf-8").replace(
            "data/trashNet-dataset/",
            "./data//trashNet-dataset/",
            1,
        )
        prediction_path.write_text(rewritten, encoding="utf-8")
        assert_predictions_match_frozen_validation(prediction_path)

        def reject(mutator, message):
            original = prediction_path.read_text(encoding="utf-8")
            mutator()
            with self.assertRaises(RuntimeError) as caught:
                finalize_completed_run(run_dir, "EXP-001")
            self.assertIn(message, str(caught.exception))
            self.assertEqual(json_state(run_dir), "running")
            prediction_path.write_text(original, encoding="utf-8")

        def replace_first(column, value):
            current = _read_rows(prediction_path)
            current[0][column] = value
            _write_rows(prediction_path, current)

        def duplicate_first():
            current = _read_rows(prediction_path)
            current[-1] = dict(current[0])
            current[-1]["index"] = str(len(current) - 1)
            _write_rows(prediction_path, current)

        reject(duplicate_first, "duplicate")
        shortened = _read_rows(prediction_path)[:-1]
        reject(lambda: _write_rows(prediction_path, shortened), "missing")
        extra = _read_rows(prediction_path)
        extra.append(dict(extra[0]))
        extra[-1]["path"] = "data/trashNet-dataset/cardboard/not-in-manifest.jpg"
        extra[-1]["index"] = str(len(extra) - 1)
        reject(lambda: _write_rows(prediction_path, extra), "outside the frozen validation manifest")
        training = next(
            line.strip() for line in TRAIN_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()
        )
        reject(lambda: replace_first("path", training), "training image")
        reject(
            lambda: replace_first("path", "data/trashNet-dataset/trash/trash130.jpg"),
            "historical validation entry",
        )
        reject(lambda: replace_first("true_class", "glass"), "True class")
        reject(lambda: replace_first("true_index", "1"), "True class")
        reject(lambda: replace_first("prob_cardboard", "nan"), "not finite")
        reject(lambda: replace_first("prob_cardboard", "inf"), "not finite")
        reject(lambda: replace_first("prob_cardboard", "not-a-number"), "invalid")
        reject(lambda: replace_first("prob_cardboard", "1.2"), "outside [0, 1]")
        reject(lambda: replace_first("prob_cardboard", "0.50000000"), "do not sum to 1")
        self.assertGreater(PROBABILITY_SUM_ATOL, 0)
        header = prediction_path.read_text(encoding="utf-8").splitlines()
        header[0] = header[0].replace("prob_trash", "prob_unknown")
        reject(lambda: prediction_path.write_text("\n".join(header) + "\n", encoding="utf-8"), "class order")

        finalized = finalize_completed_run(run_dir, "EXP-001")
        self.assertEqual(finalized["n_validation"], 492)
        self.assertEqual(json_state(run_dir), "completed")
        replace_first("path", training)
        with patch(
            "src.retraining.frozen_split_2026_11_21.clean_run_directory",
            lambda experiment, training_seed: run_dir,
        ):
            with self.assertRaises(RuntimeError) as caught:
                load_completed_runs()
        self.assertIn("training image", str(caught.exception))

    def test_historical_summary_cannot_be_overwritten(self):
        before = HISTORICAL_SUMMARY_PATH.read_bytes()
        self.assertNotEqual(CLEAN_SUMMARY_PATH.resolve(), HISTORICAL_SUMMARY_PATH.resolve())
        self.assertIn(COMPARISON_NAME, CLEAN_SUMMARY_PATH.as_posix())
        with self.assertRaises(RuntimeError) as caught:
            write_summary(destination=HISTORICAL_SUMMARY_PATH)
        self.assertIn("historical 501-image summary", str(caught.exception))
        with self.assertRaises(RuntimeError):
            refuse_historical_summary_destination(
                PROJECT_ROOT / "results/retraining_2026/comparison/../comparison/summary.json"
            )
        self.assertEqual(HISTORICAL_SUMMARY_PATH.read_bytes(), before)
        paths, labels = _frozen_validation()
        loaded = {}
        for experiment in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
            loaded[experiment] = [
                build_evaluation(
                    experiment,
                    seed,
                    labels,
                    _probabilities(labels),
                    0.2,
                    {
                        "evaluated_file": EVALUATED_FILE[experiment],
                        "relative_path": (
                            f"experiments/{experiment}/runs/seed_{seed}_freeze_2026_11_21/"
                            f"{EVALUATED_FILE[experiment]}"
                        ),
                        "sha256": "abc",
                    },
                )
                for seed in TRAINING_SEEDS
            ]
        destination = FIXTURE_ROOT / "clean_summary.json"
        with patch("src.corrected_baselines.report.load_completed_runs", return_value=loaded):
            written = write_summary(destination=destination)
        self.assertEqual(written.resolve(), destination.resolve())
        self.assertIn(COMPARISON_NAME, destination.read_text(encoding="utf-8"))
        self.assertEqual(HISTORICAL_SUMMARY_PATH.read_bytes(), before)
        self.assertFalse(CLEAN_SUMMARY_PATH.exists())

    def test_keyboard_interrupt_cannot_be_marked_completed(self):
        run_dir = self._run_dir("EXP-002", 456)
        run_dir.mkdir(parents=True)
        write_status(run_dir / "status.json", "running")
        mark_run_stopped(run_dir, KeyboardInterrupt("stopped"))
        self.assertEqual(json_state(run_dir), "interrupted")

    def test_exp004_rotation_metadata_matches_installed_keras(self):
        from keras.layers import RandomRotation
        from src.corrected_baselines.evidence import configuration

        self.assertEqual(RandomRotation._FACTOR_BOUNDS, (-1, 1))
        layer = RandomRotation(0.15)
        self.assertEqual(tuple(layer.factor), (-0.15, 0.15))
        rotation = configuration("EXP-004", 42)["augmentation"]["RandomRotation"]
        self.assertEqual(rotation["factor"], 0.15)
        self.assertEqual(rotation["range_degrees"], [-54.0, 54.0])
        self.assertNotIn("range_radians", rotation)
        source = (PROJECT_ROOT / "src/retraining/model.py").read_text(encoding="utf-8")
        self.assertIn("RandomRotation(0.15, seed=training_seed)", source)
        self.assertIn('RandomFlip("horizontal", seed=training_seed)', source)
        self.assertIn("RandomZoom(0.15, seed=training_seed)", source)
        self.assertIn("RandomContrast(0.2, seed=training_seed)", source)


    def test_exp001_selection_stays_on_epoch_10(self):
        run_dir = self._run_dir("EXP-001", 42)
        run_dir.mkdir(parents=True)
        store = HistoryStore(run_dir / "history.json", "EXP-001", 42)
        for epoch in range(1, 11):
            accuracy = 0.9 if epoch == 4 else 0.2
            store.record_epoch(1, epoch, epoch, {
                "loss": 1.0, "accuracy": accuracy, "val_loss": 0.4,
                "val_accuracy": accuracy, "learning_rate": 0.001,
            })
        self.assertEqual(store.selection_progress["global_epoch"], 10)
        self.assertEqual(store.selection_progress["monitored_value"], 0.2)
        self.assertEqual(store.selection_progress["rule"], "epoch_10")

    def test_exp002_phase_best_is_independent_of_the_global_best(self):
        def trace(phase1, phase2):
            global_best = StrictBest()
            phase_best = StrictBest()
            index = 0
            for epoch, value in enumerate(phase1, start=1):
                index += 1
                global_best.observe((1, epoch, index), value)
            phase1_identity = global_best.identity
            for epoch, value in enumerate(phase2, start=1):
                index += 1
                phase_best.observe((2, epoch, index), value)
                global_best.observe((2, epoch, index), value)
            return phase1_identity, phase_best.identity, global_best.identity

        self.assertEqual(trace([0.4, 0.6], [0.5, 0.9]), ((1, 2, 2), (2, 2, 4), (2, 2, 4)))
        self.assertEqual(trace([0.4, 0.8], [0.8]), ((1, 2, 2), (2, 1, 3), (1, 2, 2)))
        self.assertEqual(trace([0.9], [0.2, 0.4]), ((1, 1, 1), (2, 2, 3), (1, 1, 1)))
        self.assertFalse(np.greater(0.8, 0.8))
        run_dir = self._run_dir("EXP-002", 42)
        run_dir.mkdir(parents=True)
        best = run_dir / "best.keras"
        phase2 = run_dir / "phase2_best.keras"
        best.write_bytes(b"phase1-global")
        global_best = StrictBest()
        phase_best = StrictBest()
        global_best.observe("phase1", 0.9)
        for epoch, value in enumerate([0.2, 0.4], start=1):
            if phase_best.observe(epoch, value):
                phase2.write_bytes(f"phase2-{epoch}".encode())
            if global_best.observe(epoch, value):
                best.write_bytes(f"global-{epoch}".encode())
        self.assertEqual(best.read_bytes(), b"phase1-global")
        self.assertEqual(phase2.read_bytes(), b"phase2-2")
        from src.corrected_baselines.train import trainer_uses_shared_exp002_callbacks

        source = (PROJECT_ROOT / "src/corrected_baselines/train.py").read_text(encoding="utf-8")
        self.assertTrue(trainer_uses_shared_exp002_callbacks())
        self.assertIn('exp002_callback_list(run_dir / "best.keras")', source)
        self.assertIn('shutil.copyfile(run_dir / "best.keras", run_dir / "phase1_best.keras")', source)
        self.assertIn('run_dir / "phase2_best.keras"', source)

    def test_exp003_tie_keeps_phase1_and_a_higher_phase2_is_published(self):
        from src.retraining.train import select_published

        def publish(seed, phase2_accuracy, name):
            run_dir = self._run_dir("EXP-003", seed)
            run_dir.mkdir(parents=True)
            (run_dir / "phase1_best.keras").write_bytes(b"phase1")
            (run_dir / "phase2_best.keras").write_bytes(name)
            selection = select_published(run_dir, [
                {"phase": 1, "epoch_in_phase": 2, "global_epoch": 2, "val_accuracy": 0.8},
                {"phase": 2, "epoch_in_phase": 1, "global_epoch": 3, "val_accuracy": phase2_accuracy},
            ])
            return selection, (run_dir / "published.keras").read_bytes()

        tied, tied_bytes = publish(42, 0.8, b"phase2-equal")
        self.assertEqual(tied["file"], "phase1_best.keras")
        self.assertEqual(tied_bytes, b"phase1")
        higher, higher_bytes = publish(123, 0.81, b"phase2-higher")
        self.assertEqual(higher["file"], "phase2_best.keras")
        self.assertEqual(higher_bytes, b"phase2-higher")

    def test_timing_learning_rate_and_interrupt_keep_evidence(self):
        run_dir = self._run_dir("EXP-002", 456)
        run_dir.mkdir(parents=True)
        clock = RunTiming(run_dir / "timing.json")
        clock.start_phase(1)
        store = HistoryStore(run_dir / "history.json", "EXP-002", 456)
        store.record_epoch(1, 1, 1, {
            "loss": 1.0, "accuracy": 0.2, "val_loss": 0.4,
            "val_accuracy": 0.3, "learning_rate": 0.001,
        })
        clock.end_phase(1)
        clock.finish()
        timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
        self.assertIn("started_at", timing)
        self.assertIn("ended_at", timing)
        self.assertGreaterEqual(timing["duration_seconds"], 0)
        self.assertEqual(timing["phases"][0]["phase"], 1)
        self.assertGreaterEqual(timing["phases"][0]["duration_seconds"], 0)
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        self.assertEqual(history["epochs"][0]["learning_rate"], 0.001)
        self.assertEqual(history["epochs"][0]["global_epoch"], 1)
        mark_run_stopped(run_dir, KeyboardInterrupt("stopped"))
        self.assertEqual(json_state(run_dir), "interrupted")
        self.assertTrue((run_dir / "history.json").is_file())
        self.assertTrue((run_dir / "timing.json").is_file())
        with self.assertRaises(RuntimeError):
            finalize_completed_run(run_dir, "EXP-002")
        self.assertEqual(json_state(run_dir), "interrupted")

        incomplete = self._run_dir("EXP-001", 123)
        _write_run(incomplete, "EXP-001", 123, b"missing-lr", "running")
        history = json.loads((incomplete / "history.json").read_text(encoding="utf-8"))
        del history["epochs"][0]["learning_rate"]
        write_json(incomplete / "history.json", history)
        with self.assertRaises(RuntimeError) as caught:
            finalize_completed_run(incomplete, "EXP-001")
        self.assertIn("learning_rate", str(caught.exception))
        self.assertEqual(json_state(incomplete), "running")

    def test_source_snapshot_hashes_and_aborts_before_a_partial_archive(self):
        destination = self._run_dir("EXP-001", 42)
        destination.mkdir(parents=True)
        with patch(
            "src.corrected_baselines.snapshot.git_provenance",
            return_value={"commit": None, "error": "git unavailable"},
        ):
            with self.assertRaises(RuntimeError) as caught:
                capture_source_snapshot(destination)
        self.assertIn("Aborting before fit", str(caught.exception))
        self.assertFalse((destination / "source_snapshot").exists())
        captured = self._run_dir("EXP-004", 42)
        captured.mkdir(parents=True)
        capture_source_snapshot(captured)
        manifest = json.loads((captured / "source_snapshot" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frozen_manifests"]["image_count"], 2508)
        self.assertEqual(manifest["frozen_manifests"]["val_txt_sha256"], VAL_TXT_SHA256)
        self.assertEqual(len(manifest["imagenet_weights"]), 2)
        self.assertIn("tensorflow", manifest["installed_versions"])
        names = {item["name"] for item in manifest["imagenet_weights"]}
        self.assertIn("efficientnetb0_notop.h5", names)
        self.assertIn("mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5", names)
        relatives = {item["relative"] for item in manifest["files"]}
        self.assertIn("src/corrected_baselines/train.py", relatives)
        self.assertIn("src/retraining/train.py", relatives)
        self.assertIn("requirements.txt", relatives)
        self.assertFalse(any(relative.endswith(".keras") or "real_test_dataset" in relative for relative in relatives))
        archived = captured / "source_snapshot" / "files" / "requirements.txt"
        self.assertEqual(sha256_file(archived), next(
            item["sha256"] for item in manifest["files"] if item["relative"] == "requirements.txt"
        ))
        image_lines = (captured / "source_snapshot" / "image_hashes.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(image_lines), 2508)
        self.assertNotIn("real_test_dataset", "\n".join(image_lines))

    def test_historical_destinations_and_existing_runs_are_refused(self):
        before = HISTORICAL_SUMMARY_PATH.read_bytes()
        registry = PROJECT_ROOT / "results/retraining_2026/audit/experiment_registry/registry.json"
        table = PROJECT_ROOT / "results/retraining_2026/audit/experiment_registry/table19_readiness.md"
        registry_before = registry.read_bytes()
        table_before = table.read_bytes()
        for path in (
            PROJECT_ROOT / "results/retraining_2026/comparison/per_class/EXP-001_seed_42.json",
            PROJECT_ROOT / "results/retraining_2026/comparison/summary.json",
            registry,
            table,
            PROJECT_ROOT / "experiments/EXP-001/runs/seed_42/model.keras",
            PROJECT_ROOT / "experiments/EXP-004/runs/seed_42/published.keras",
        ):
            with self.assertRaises(RuntimeError):
                assert_safe_output(path)
        link = FIXTURE_ROOT / "linked_summary.json"
        link.symlink_to(HISTORICAL_SUMMARY_PATH)
        with self.assertRaises(RuntimeError):
            assert_safe_output(link)
        nested = FIXTURE_ROOT / "nested"
        nested.mkdir()
        alias = nested / "summary.json"
        alias.symlink_to(HISTORICAL_SUMMARY_PATH)
        with self.assertRaises(RuntimeError):
            assert_safe_output(alias)
        with self.assertRaises(RuntimeError):
            assert_safe_output(PROJECT_ROOT / "results/retraining_2026/comparison/../comparison/summary.json")
        destination = clean_per_class_path("EXP-001", 42)
        self.assertIn("/summaries/", destination.as_posix())
        self.assertIn(COMPARISON_NAME, destination.as_posix())
        self.assertNotIn("/comparison/", destination.as_posix())
        existing = self._run_dir("EXP-001", 456)
        _write_run(existing, "EXP-001", 456, b"completed-run", "running")
        finalize_completed_run(existing, "EXP-001")
        with self.assertRaises(RuntimeError) as caught:
            refuse_existing_run(existing)
        self.assertIn("existing run directory", str(caught.exception))
        self.assertEqual(json_state(existing), "completed")
        self.assertEqual(HISTORICAL_SUMMARY_PATH.read_bytes(), before)
        self.assertEqual(registry.read_bytes(), registry_before)
        self.assertEqual(table.read_bytes(), table_before)

def json_state(run_dir):
    return json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))["state"]


if __name__ == "__main__":
    unittest.main()
