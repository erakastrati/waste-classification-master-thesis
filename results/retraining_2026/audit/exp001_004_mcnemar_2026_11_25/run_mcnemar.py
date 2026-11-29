"""Exact McNemar tests for six approved frozen-split validation comparisons.

Reads saved prediction CSV files, evaluation records, the current registry key,
and checkpoint bytes. Writes only inside this directory. Does not train, load
a model, score an image, or open the 600-image set.
"""

import csv
import hashlib
import json
import math
import platform
import sys
from fractions import Fraction
from pathlib import Path

import scipy
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
PROBABILITY_COLUMNS = tuple(f"prob_{name}" for name in CLASSES)
PREDICTION_COLUMNS = (
    "index",
    "path",
    "true_index",
    "predicted_index",
    "true_class",
    "predicted_class",
    *PROBABILITY_COLUMNS,
)
VAL_MANIFEST = (
    ROOT
    / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
VAL_SHA256 = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"
REGISTRY = ROOT / "results/retraining_2026/audit/experiment_registry/registry.json"
REGISTRY_KEY = "frozen_split_exp001_004_2026_11_25"
METRICS = (
    ROOT
    / "results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/metrics.json"
)
EVALUATED = {
    "EXP-002": "best.keras",
    "EXP-003": "published.keras",
    "EXP-004": "published.keras",
}
SEEDS = (42, 123, 456)
COMPARISONS = (
    ("EXP-003", "EXP-004", 42),
    ("EXP-003", "EXP-004", 123),
    ("EXP-003", "EXP-004", 456),
    ("EXP-002", "EXP-003", 42),
    ("EXP-002", "EXP-003", 123),
    ("EXP-002", "EXP-003", 456),
)
ALPHA = Fraction(5, 100)
N_IMAGES = 492
P_TOLERANCE = 1e-9


class VerificationFailure(RuntimeError):
    """A pairing or provenance check failed. No test result is written."""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message):
    raise VerificationFailure(message)


def run_directory(experiment, seed):
    directory = ROOT / "experiments" / experiment / "runs" / f"seed_{seed}_freeze_2026_11_21"
    if "interrupted" in directory.name or not directory.name.endswith("freeze_2026_11_21"):
        fail(f"Refusing a non-frozen run directory: {directory}")
    return directory


def exact_two_sided_p(successes, trials):
    """Sum binomial probabilities at p=0.5 whose mass is at most the observed mass."""
    if trials == 0:
        return Fraction(1)
    if successes < 0 or successes > trials:
        fail(f"Discordant count {successes} is outside 0..{trials}")
    observed = math.comb(trials, successes)
    numerator = sum(
        math.comb(trials, index)
        for index in range(trials + 1)
        if math.comb(trials, index) <= observed
    )
    return Fraction(numerator, 1 << trials)


def holm_adjusted(p_values):
    """Holm adjusted p-values. Ties keep the original comparison order."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: (p_values[index], index))
    adjusted = [None] * count
    running = Fraction(0)
    for rank, index in enumerate(order):
        scaled = (count - rank) * p_values[index]
        running = max(running, scaled)
        adjusted[index] = min(Fraction(1), running)
    return adjusted


def self_test():
    known = exact_two_sided_p(1, 10)
    if known != Fraction(22, 1024):
        fail(f"Exact binomial self-test returned {known}, expected 22/1024")
    if exact_two_sided_p(5, 10) != 1:
        fail("A central binomial outcome must have p-value 1")
    if exact_two_sided_p(0, 0) != 1:
        fail("Zero trials must have p-value 1")
    for successes, trials in ((1, 10), (0, 10), (3, 20), (8, 15)):
        exact = float(exact_two_sided_p(successes, trials))
        scipy_value = float(binomtest(successes, trials, 0.5, alternative="two-sided").pvalue)
        if abs(exact - scipy_value) > P_TOLERANCE:
            fail(
                f"Self-test disagreement at k={successes}, n={trials}: "
                f"exact {exact}, scipy {scipy_value}"
            )
    sample = holm_adjusted([Fraction(1, 100), Fraction(4, 100), Fraction(3, 100)])
    expected = [Fraction(3, 100), Fraction(6, 100), Fraction(6, 100)]
    if sample != expected:
        fail(f"Holm self-test returned {sample}, expected {expected}")


def load_predictions(experiment, seed):
    path = run_directory(experiment, seed) / "val_predictions.csv"
    if not path.is_file():
        fail(f"Missing prediction file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            fail(f"{path} columns are {reader.fieldnames}, expected {PREDICTION_COLUMNS}")
        rows = list(reader)
    if len(rows) != N_IMAGES:
        fail(f"{path} has {len(rows)} rows, expected {N_IMAGES}")
    parsed = []
    for row_number, row in enumerate(rows):
        probabilities = []
        for column in PROBABILITY_COLUMNS:
            probabilities.append(float(row[column]))
        true_index = int(row["true_index"])
        predicted_index = int(row["predicted_index"])
        if true_index not in range(6) or predicted_index not in range(6):
            fail(f"{path} row {row_number} has an index outside 0..5")
        if row["true_class"] != CLASSES[true_index] or row["predicted_class"] != CLASSES[predicted_index]:
            fail(f"{path} row {row_number} class name does not match its index")
        if Path(row["path"]).parent.name != row["true_class"]:
            fail(f"{path} row {row_number} path class does not match true_class")
        if max(probabilities) == probabilities[predicted_index] and probabilities.count(max(probabilities)) >= 1:
            first_max = probabilities.index(max(probabilities))
        else:
            first_max = None
        if first_max != predicted_index:
            fail(
                f"{path} row {row_number} predicted_index {predicted_index} "
                f"is not the first maximum of the six probabilities"
            )
        probability_sum = sum(probabilities)
        if abs(probability_sum - 1.0) > 1e-4:
            fail(f"{path} row {row_number} probabilities sum to {probability_sum}")
        parsed.append({
            "path": row["path"],
            "true_index": true_index,
            "predicted_index": predicted_index,
            "true_class": row["true_class"],
            "correct": predicted_index == true_index,
        })
    paths = [item["path"] for item in parsed]
    if len(set(paths)) != N_IMAGES:
        fail(f"{path} does not contain {N_IMAGES} unique paths")
    return path, parsed


def accepted_accuracy(experiment, seed, correct):
    directory = run_directory(experiment, seed)
    evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    reconstructed = correct / N_IMAGES
    if reconstructed != evaluation["accuracy"]:
        fail(
            f"{experiment} seed {seed} reconstructed accuracy {reconstructed} "
            f"does not equal evaluation.json accuracy {evaluation['accuracy']}"
        )
    if evaluation["prediction_file"] != "val_predictions.csv":
        fail(f"{experiment} seed {seed} evaluation prediction file is {evaluation['prediction_file']}")
    if evaluation["prediction_order"] != "val.txt":
        fail(f"{experiment} seed {seed} prediction order is {evaluation['prediction_order']}")
    expected_name = EVALUATED[experiment]
    if evaluation["checkpoint_file"] != expected_name:
        fail(f"{experiment} seed {seed} evaluated file is {evaluation['checkpoint_file']}")
    relative = f"experiments/{experiment}/runs/seed_{seed}_freeze_2026_11_21/{expected_name}"
    if evaluation["checkpoint_relative_path"] != relative:
        fail(f"{experiment} seed {seed} checkpoint path is {evaluation['checkpoint_relative_path']}")
    checkpoint = ROOT / relative
    digest = sha256(checkpoint)
    if digest != evaluation["checkpoint_sha256"]:
        fail(f"{experiment} seed {seed} checkpoint hash does not match evaluation.json")
    return evaluation, relative, digest, reconstructed


def verify():
    self_test()
    manifest_hash = sha256(VAL_MANIFEST)
    if manifest_hash != VAL_SHA256:
        fail(f"Frozen val.txt hash is {manifest_hash}")
    manifest_paths = [
        line.strip() for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(manifest_paths) != N_IMAGES or len(set(manifest_paths)) != N_IMAGES:
        fail(f"Frozen val.txt has {len(manifest_paths)} rows and {len(set(manifest_paths))} unique paths")

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if REGISTRY_KEY not in registry:
        fail(f"Registry key {REGISTRY_KEY} is missing")
    registry_runs = {
        (item["experiment_id"], item["seed"]): item
        for item in registry[REGISTRY_KEY]["runs"]
    }
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    metric_runs = {
        (item["experiment"], item["seed"]): item
        for item in metrics["runs"]
        if item["experiment"] in EVALUATED
    }

    loaded = {}
    provenance_runs = []
    for experiment in EVALUATED:
        for seed in SEEDS:
            prediction_path, rows = load_predictions(experiment, seed)
            paths = [item["path"] for item in rows]
            if paths != manifest_paths:
                fail(f"{experiment} seed {seed} prediction paths are not the frozen val.txt order")
            correct = sum(item["correct"] for item in rows)
            evaluation, checkpoint_relative, digest, reconstructed = accepted_accuracy(
                experiment, seed, correct
            )
            record = registry_runs.get((experiment, seed))
            if record is None:
                fail(f"Registry has no current record for {experiment} seed {seed}")
            if record["checkpoint"]["path"] != checkpoint_relative:
                fail(
                    f"Registry checkpoint path for {experiment} seed {seed} "
                    f"is {record['checkpoint']['path']}"
                )
            if record["checkpoint"]["sha256"] != digest:
                fail(f"Registry checkpoint hash does not match the file for {experiment} seed {seed}")
            if record["n_validation"] != N_IMAGES or record["validation_accuracy"] != reconstructed:
                fail(f"Registry accuracy does not match predictions for {experiment} seed {seed}")
            metric = metric_runs.get((experiment, seed))
            if metric is None or metric["validation_accuracy"] != reconstructed:
                fail(f"Accepted metrics.json accuracy does not match predictions for {experiment} seed {seed}")
            if metric["checkpoint_sha256"] != digest:
                fail(f"metrics.json checkpoint hash does not match {experiment} seed {seed}")
            if "freeze_2026_11_21" not in str(prediction_path) or "interrupted" in str(prediction_path):
                fail(f"Prediction path is not a current frozen run: {prediction_path}")
            loaded[(experiment, seed)] = {item["path"]: item for item in rows}
            provenance_runs.append({
                "experiment": experiment,
                "seed": seed,
                "prediction_path": str(prediction_path.relative_to(ROOT)),
                "prediction_sha256": sha256(prediction_path),
                "prediction_rows": N_IMAGES,
                "unique_paths": N_IMAGES,
                "matches_frozen_val_txt_order": True,
                "correct": correct,
                "accuracy": reconstructed,
                "checkpoint_path": checkpoint_relative,
                "checkpoint_sha256": digest,
                "checkpoint_sha256_matches_evaluation": True,
                "checkpoint_sha256_matches_registry": True,
                "checkpoint_sha256_matches_metrics_json": True,
            })
    for (experiment_a, seed_a), rows_a in loaded.items():
        for (experiment_b, seed_b), rows_b in loaded.items():
            if (experiment_a, seed_a) >= (experiment_b, seed_b):
                continue
            for image_path, left in rows_a.items():
                right = rows_b[image_path]
                if left["true_index"] != right["true_index"] or left["true_class"] != right["true_class"]:
                    fail(f"Ground truth disagrees for {image_path} between {experiment_a} and {experiment_b}")
    return loaded, provenance_runs, manifest_hash


def compare(loaded, experiment_a, experiment_b, seed):
    rows_a = loaded[(experiment_a, seed)]
    rows_b = loaded[(experiment_b, seed)]
    if set(rows_a) != set(rows_b) or len(rows_a) != N_IMAGES:
        fail(f"{experiment_a} vs {experiment_b} seed {seed} is not a 492-image pair")
    both_correct = a_only = b_only = both_wrong = 0
    for image_path, left in rows_a.items():
        right = rows_b[image_path]
        if left["true_index"] != right["true_index"]:
            fail(f"Ground truth changed while pairing {image_path}")
        if left["correct"] and right["correct"]:
            both_correct += 1
        elif left["correct"] and not right["correct"]:
            a_only += 1
        elif not left["correct"] and right["correct"]:
            b_only += 1
        else:
            both_wrong += 1
    total = both_correct + a_only + b_only + both_wrong
    if total != N_IMAGES:
        fail(f"Contingency total is {total} for {experiment_a} vs {experiment_b} seed {seed}")
    correct_a = both_correct + a_only
    correct_b = both_correct + b_only
    accuracy_a = correct_a / N_IMAGES
    accuracy_b = correct_b / N_IMAGES
    discordant = a_only + b_only
    exact = exact_two_sided_p(a_only, discordant)
    if discordant == 0:
        scipy_value = 1.0
        scipy_note = "n=0 is defined as p=1; scipy.stats.binomtest requires n>=1"
    else:
        scipy_b = float(binomtest(a_only, discordant, 0.5, alternative="two-sided").pvalue)
        scipy_c = float(binomtest(b_only, discordant, 0.5, alternative="two-sided").pvalue)
        if abs(scipy_b - scipy_c) > P_TOLERANCE:
            fail(f"SciPy p-values for b and c disagree: {scipy_b} versus {scipy_c}")
        scipy_value = scipy_b
        scipy_note = "scipy.stats.binomtest two-sided, p=0.5, called on both discordant counts"
    if abs(float(exact) - scipy_value) > P_TOLERANCE:
        fail(
            f"Exact and SciPy p-values disagree for {experiment_a} vs {experiment_b} "
            f"seed {seed}: {float(exact)} versus {scipy_value}"
        )
    return {
        "comparison": f"{experiment_a} vs {experiment_b}",
        "model_a": experiment_a,
        "model_b": experiment_b,
        "seed": seed,
        "a_both_correct": both_correct,
        "b_a_correct_b_incorrect": a_only,
        "c_a_incorrect_b_correct": b_only,
        "d_both_incorrect": both_wrong,
        "total": total,
        "correct_a": correct_a,
        "correct_b": correct_b,
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,
        "accuracy_difference_b_minus_a": accuracy_b - accuracy_a,
        "accuracy_difference_percentage_points": float((Fraction(correct_b - correct_a, N_IMAGES)) * 100),
        "discordant_pairs": discordant,
        "p_value_exact": exact,
        "p_value_scipy": scipy_value,
        "p_value_abs_difference": abs(float(exact) - scipy_value),
        "scipy_note": scipy_note,
    }


def write_outputs(results, provenance_runs, manifest_hash):
    adjusted = holm_adjusted([item["p_value_exact"] for item in results])
    for item, holm in zip(results, adjusted):
        item["holm_adjusted_p_value"] = holm
        item["alpha"] = ALPHA
        item["significant_at_0_05"] = holm <= ALPHA
        item["decision"] = (
            "reject the McNemar null hypothesis"
            if item["significant_at_0_05"]
            else "do not reject the McNemar null hypothesis"
        )

    with (OUT / "paired_contingency_tables.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "comparison", "model_a", "model_b", "seed",
            "a_both_correct", "b_a_correct_b_incorrect", "c_a_incorrect_b_correct",
            "d_both_incorrect", "total", "correct_a", "correct_b",
            "accuracy_a", "accuracy_b", "accuracy_difference_percentage_points",
        ])
        writer.writeheader()
        for item in results:
            writer.writerow({key: item[key] for key in writer.fieldnames})

    with (OUT / "mcnemar_results.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "comparison", "model_a", "model_b", "seed", "discordant_pairs",
            "b_a_correct_b_incorrect", "c_a_incorrect_b_correct",
            "p_value_exact", "p_value_scipy", "p_value_abs_difference",
            "holm_adjusted_p_value", "alpha", "decision",
            "accuracy_a", "accuracy_b", "accuracy_difference_percentage_points",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in results:
            row = {key: item[key] for key in fields}
            row["p_value_exact"] = (
                f"{item['p_value_exact'].numerator}/{item['p_value_exact'].denominator}"
            )
            row["holm_adjusted_p_value"] = (
                f"{item['holm_adjusted_p_value'].numerator}/{item['holm_adjusted_p_value'].denominator}"
            )
            row["alpha"] = "0.05"
            writer.writerow(row)

    json_results = []
    for item in results:
        copied = dict(item)
        copied["p_value_exact"] = {
            "numerator": str(item["p_value_exact"].numerator),
            "denominator": str(item["p_value_exact"].denominator),
            "float": float(item["p_value_exact"]),
        }
        copied["holm_adjusted_p_value"] = {
            "numerator": str(item["holm_adjusted_p_value"].numerator),
            "denominator": str(item["holm_adjusted_p_value"].denominator),
            "float": float(item["holm_adjusted_p_value"]),
        }
        copied["alpha"] = 0.05
        json_results.append(copied)
    (OUT / "mcnemar_results.json").write_text(
        json.dumps({"alpha": 0.05, "family_size": 6, "results": json_results}, indent=2) + "\n",
        encoding="utf-8",
    )
    provenance = {
        "analysis": "two-sided exact McNemar test on paired frozen-split validation predictions",
        "recorded_on": "2026-11-25",
        "frozen_val_txt": str(VAL_MANIFEST.relative_to(ROOT)),
        "frozen_val_txt_sha256": manifest_hash,
        "n_images": N_IMAGES,
        "class_order": list(CLASSES),
        "correct_definition": "predicted_index == true_index",
        "prediction_columns": list(PREDICTION_COLUMNS),
        "historical_501_image_predictions_included": False,
        "interrupted_run_artifacts_included": False,
        "held_out_600_opened": False,
        "new_inference": False,
        "training": False,
        "seeds_pooled": False,
        "probabilities_averaged": False,
        "ensemble_constructed": False,
        "best_seed_selected": False,
        "statistical_implementation": {
            "primary": "exact sum of Binomial(n, 0.5) probabilities whose mass is <= the observed mass",
            "zero_discordant_pairs": "p-value = 1",
            "independent_check": f"scipy.stats.binomtest two-sided, scipy {scipy.__version__}",
            "multiple_testing": "Holm-Bonferroni across the six approved tests, one family",
            "alpha": 0.05,
            "p_value_agreement_tolerance": P_TOLERANCE,
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "scipy": scipy.__version__,
        },
        "runs": provenance_runs,
        "comparisons": [
            {"model_a": a, "model_b": b, "seed": seed}
            for a, b, seed in COMPARISONS
        ],
    }
    (OUT / "input_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    try:
        loaded, provenance_runs, manifest_hash = verify()
        results = [compare(loaded, a, b, seed) for a, b, seed in COMPARISONS]
        if len(results) != 6:
            fail(f"Expected 6 comparisons, calculated {len(results)}")
        write_outputs(results, provenance_runs, manifest_hash)
    except VerificationFailure as error:
        print(f"VERIFICATION FAILED: {error}")
        return 1
    print("VERIFICATION PASSED")
    for item in results:
        print(
            f"{item['comparison']} seed {item['seed']}: "
            f"a={item['a_both_correct']} b={item['b_a_correct_b_incorrect']} "
            f"c={item['c_a_incorrect_b_correct']} d={item['d_both_incorrect']} "
            f"acc {item['correct_a']}/492 vs {item['correct_b']}/492 "
            f"diff_pp={item['accuracy_difference_percentage_points']:.6f} "
            f"discordant={item['discordant_pairs']} "
            f"p={float(item['p_value_exact']):.6g} "
            f"holm={float(item['holm_adjusted_p_value']):.6g} "
            f"{item['decision']}"
        )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
