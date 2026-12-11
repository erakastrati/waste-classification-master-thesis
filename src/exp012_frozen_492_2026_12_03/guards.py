"""Path, hash, metric, and termination guards.

No TensorFlow import. No training. No writes except through write_json,
which refuses every protected historical path.
"""

import ast
import csv
import hashlib
import json
import os
from pathlib import Path

from src.exp012_comment15.safety import termination_reason
from src.exp012_frozen_492_2026_12_03.protocol import (
    ACCEPTED_EXCLUSIONS,
    ANALYSIS_ROOT,
    CLASS_NAMES,
    FULL_RUNS_ROOT,
    HELD_OUT_MARKER,
    OUTPUT_ROOT,
    PREFLIGHT_REPORT,
    PROJECT_ROOT,
    PROTECTED_PREFIXES,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_root(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
    except ValueError:
        return False
    return True


def assert_study_output(path):
    resolved = Path(path).resolve()
    if not is_within(resolved, OUTPUT_ROOT):
        raise RuntimeError(f"Refusing to write outside the new study directory: {resolved}")
    for relative in PROTECTED_PREFIXES:
        protected = (PROJECT_ROOT / relative).resolve()
        if resolved == protected or is_within(resolved, protected) or is_within(protected, resolved):
            raise RuntimeError(f"Refusing to write a path that meets protected data: {resolved}")
    text = resolved.as_posix()
    if HELD_OUT_MARKER in text:
        raise RuntimeError(f"Refusing a held-out dataset path: {resolved}")
    return resolved


def run_directory(config_id):
    return assert_study_output(FULL_RUNS_ROOT / config_id)


def write_json(path, payload):
    destination = assert_study_output(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.resolve() != OUTPUT_ROOT.resolve() and not is_within(destination.parent, OUTPUT_ROOT):
        raise RuntimeError(f"Refusing unexpected parent for {destination}")
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def pinned_hash_errors():
    from src.exp012_frozen_492_2026_12_03.protocol import PINNED_SHA256

    errors = []
    for relative, expected in PINNED_SHA256.items():
        path = PROJECT_ROOT / relative
        if not path.is_file():
            errors.append(f"missing pinned file {relative}")
            continue
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"pinned hash changed {relative} {actual}")
    return errors


def free_bytes(path=None):
    target = PROJECT_ROOT if path is None else Path(path)
    return int(os.statvfs(target).f_bavail * os.statvfs(target).f_frsize)


def class_name(path):
    name = path.replace("\\", "/").split("/")[-2]
    if name not in CLASS_NAMES:
        raise ValueError(f"Path is outside the six TrashNet classes: {path}")
    return name


def class_index(path):
    return CLASS_NAMES.index(class_name(path))


def trashnet_image_paths():
    """List TrashNet images only. Does not enter the held-out dataset."""
    root = PROJECT_ROOT / "data" / "trashNet-dataset"
    extensions = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
    found = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            full = Path(directory) / name
            relative = full.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            if HELD_OUT_MARKER in relative:
                raise RuntimeError(f"TrashNet walk reached a held-out path: {relative}")
            if full.suffix.lower() in extensions:
                found.append(relative)
            else:
                raise RuntimeError(f"Non-image file in TrashNet: {relative}")
    return found


def resolve_termination(completed_epochs, stopped_epoch_attribute, epoch_budget):
    """Use the historical rule, with one documented final-epoch edge.

    Keras can set the early-stopping flag on epoch 15 when patience expires
    on the last allowed epoch. No later epoch is skipped. The stopping reason
    remains the epoch budget, and the flag is recorded separately.
    """
    try:
        reason = termination_reason(completed_epochs, stopped_epoch_attribute, epoch_budget)
    except RuntimeError:
        if (
            completed_epochs == epoch_budget
            and stopped_epoch_attribute == epoch_budget - 1
        ):
            return "epoch_budget", True
        raise
    return reason, False


def classification_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Prediction and label lengths differ")
    n_classes = len(CLASS_NAMES)
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for true_index, predicted_index in zip(y_true, y_pred):
        if true_index not in range(n_classes) or predicted_index not in range(n_classes):
            raise ValueError("Class index is outside 0..5")
        matrix[true_index][predicted_index] += 1
    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []
    for index, name in enumerate(CLASS_NAMES):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(n_classes))
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        precision = true_positive / (true_positive + false_positive) if predicted else 0.0
        recall = true_positive / (true_positive + false_negative) if support else 0.0
        f1_score = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[index][index] for index in range(n_classes))
    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "macro_precision": sum(precisions) / n_classes,
        "macro_recall": sum(recalls) / n_classes,
        "macro_f1": sum(f1_scores) / n_classes,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "class_names": list(CLASS_NAMES),
    }


def assert_metric_self_check():
    y_true = [0, 1, 2, 3, 4, 5]
    y_pred = [0, 1, 2, 3, 4, 4]
    result = classification_metrics(y_true, y_pred)
    if result["correct"] != 5 or result["total"] != 6:
        raise RuntimeError("Metric self-check failed on the confusion count")
    if abs(result["macro_f1"] - (7 / 9)) > 1e-12:
        raise RuntimeError(f"Metric self-check macro-F1 is {result['macro_f1']}")
    if result["per_class"]["plastic"]["precision"] != 0.5:
        raise RuntimeError("Metric self-check missed the plastic false positive")
    if result["per_class"]["trash"]["recall"] != 0:
        raise RuntimeError("Metric self-check missed the trash false negative")
    reason, flag = resolve_termination(15, 0, 15)
    if reason != "epoch_budget" or flag:
        raise RuntimeError("Epoch-budget termination was not recognized")
    reason, flag = resolve_termination(11, 10, 15)
    if reason != "early_stopping" or flag:
        raise RuntimeError("Early-stopping termination was not recognized")
    reason, flag = resolve_termination(15, 14, 15)
    if reason != "epoch_budget" or not flag:
        raise RuntimeError("Final-epoch early-stopping edge was not recognized")
    try:
        resolve_termination(14, 10, 15)
    except RuntimeError:
        return
    raise RuntimeError("An ambiguous termination was accepted")


def write_prediction_csv(path, rows):
    destination = assert_study_output(path)
    fieldnames = [
        "path",
        "true_index",
        "true_label",
        "predicted_index",
        "predicted_label",
        *["p_" + name for name in CLASS_NAMES],
    ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return destination


def read_prediction_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metrics_from_csv(path):
    rows = read_prediction_csv(path)
    y_true = []
    y_pred = []
    for row in rows:
        probabilities = [float(row["p_" + name]) for name in CLASS_NAMES]
        argmax = max(range(len(probabilities)), key=lambda index: (probabilities[index], -index))
        if int(row["predicted_index"]) != argmax:
            raise RuntimeError(f"Stored prediction disagrees with saved probabilities: {row['path']}")
        y_true.append(int(row["true_index"]))
        y_pred.append(int(row["predicted_index"]))
    return classification_metrics(y_true, y_pred), rows


def probability_text(value):
    return format(float(value), ".17g")


def train_source_errors():
    path = Path(__file__).resolve().parent / "train.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    errors = []
    if "HELD_OUT_MARKER" not in source:
        errors.append("train.py does not reject the held-out marker")
    fit_calls = []
    class_weight = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit":
            fit_calls.append(node)
            for keyword in node.keywords:
                if keyword.arg == "class_weight":
                    class_weight.append(node.lineno)
                if keyword.arg == "epochs" and not (
                    isinstance(keyword.value, ast.Name) and keyword.value.id == "FULL_EPOCHS"
                ):
                    errors.append("train.py fit does not use epochs=FULL_EPOCHS")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "trainable"
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is True
                ):
                    errors.append(f"train.py:{node.lineno} sets trainable = True")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"rmtree", "unlink", "image_dataset_from_directory"}:
                errors.append(f"train.py calls {node.func.id}")
    if len(fit_calls) != 1:
        errors.append(f"train.py has {len(fit_calls)} fit calls")
    if class_weight:
        errors.append("train.py passes class_weight to fit")
    preflight = Path(__file__).resolve().parent / "preflight.py"
    preflight_tree = ast.parse(preflight.read_text(encoding="utf-8"), filename=str(preflight))
    for node in ast.walk(preflight_tree):
        if isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "fit")
            or (isinstance(node.func, ast.Name) and node.func.id == "fit")
        ):
            errors.append("preflight.py calls fit")
    if not is_within(ANALYSIS_ROOT, OUTPUT_ROOT) or not is_within(PREFLIGHT_REPORT, OUTPUT_ROOT):
        errors.append("analysis or preflight path escaped the study root")
    return errors
