"""Wilson intervals and exact McNemar. These assume independent observations."""

from __future__ import annotations

import math
from fractions import Fraction

from .protocol import CLASS_NAMES, MCNEMAR_ALPHA, WILSON_Z


def wilson_interval(successes, trials, z=WILSON_Z):
    if trials <= 0:
        raise ValueError("trials must be positive")
    if successes < 0 or successes > trials:
        raise ValueError("successes outside 0..trials")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    margin = (
        z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    ) / denom
    return {
        "successes": int(successes),
        "trials": int(trials),
        "estimate": p,
        "z": z,
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
        "method": "Wilson",
        "confidence": 0.95,
    }


def exact_two_sided_mcnemar_p(successes, trials):
    if trials == 0:
        return Fraction(1)
    if successes < 0 or successes > trials:
        raise ValueError("discordant count outside 0..n")
    observed = math.comb(trials, successes)
    numerator = sum(
        math.comb(trials, index)
        for index in range(trials + 1)
        if math.comb(trials, index) <= observed
    )
    return Fraction(numerator, 1 << trials)


def holm_adjusted(p_values):
    count = len(p_values)
    order = sorted(range(count), key=lambda index: (p_values[index], index))
    adjusted = [None] * count
    running = Fraction(0)
    for rank, index in enumerate(order):
        scaled = (count - rank) * p_values[index]
        running = max(running, scaled)
        adjusted[index] = min(Fraction(1), running)
    return adjusted


def paired_contingency(left_correct, right_correct):
    if len(left_correct) != len(right_correct):
        raise ValueError("paired vectors have different lengths")
    both_correct = both_wrong = left_only = right_only = 0
    for left, right in zip(left_correct, right_correct):
        if left and right:
            both_correct += 1
        elif left:
            left_only += 1
        elif right:
            right_only += 1
        else:
            both_wrong += 1
    return {
        "both_correct": both_correct,
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "both_wrong": both_wrong,
        "n": both_correct + both_wrong + left_only + right_only,
    }


def mcnemar_from_correct(left_correct, right_correct, left_id, right_id):
    table = paired_contingency(left_correct, right_correct)
    discordant = table["left_only_correct"] + table["right_only_correct"]
    k = min(table["left_only_correct"], table["right_only_correct"])
    p_value = exact_two_sided_mcnemar_p(k, discordant)
    return {
        "left": left_id,
        "right": right_id,
        **table,
        "discordant": discordant,
        "exact_p": str(p_value),
        "exact_p_float": float(p_value),
        "right_minus_left_correct": (
            table["right_only_correct"] - table["left_only_correct"]
        ),
        "status": "confirmatory_if_independence_holds",
    }


def holm_family(results):
    parsed = []
    for item in results:
        parsed.append(Fraction(item["exact_p"]))
    adjusted = holm_adjusted(parsed)
    out = []
    for item, adj in zip(results, adjusted):
        row = dict(item)
        row["holm_adjusted_p"] = str(adj)
        row["holm_adjusted_p_float"] = float(adj)
        row["reject_null_alpha_0.05"] = bool(adj <= Fraction(1, 20))
        row["call_improvement_only_if_rejected"] = True
        out.append(row)
    return out


def per_class_metrics(y_true, y_pred):
    y_true = list(map(int, y_true))
    y_pred = list(map(int, y_pred))
    per_class = {}
    matrix = [[0] * 6 for _ in range(6)]
    for truth, guess in zip(y_true, y_pred):
        matrix[truth][guess] += 1
    for index, name in enumerate(CLASS_NAMES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(6)) - tp
        fn = sum(matrix[index]) - tp
        support = sum(matrix[index])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "recall_wilson": wilson_interval(tp, support) if support else None,
        }
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    n = len(y_true)
    macro = {
        metric: sum(per_class[name][metric] for name in CLASS_NAMES) / 6
        for metric in ("precision", "recall", "f1")
    }
    if n:
        weighted = {
            metric: sum(
                per_class[name][metric] * per_class[name]["support"]
                for name in CLASS_NAMES
            )
            / n
            for metric in ("precision", "recall", "f1")
        }
    else:
        weighted = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    normalized = []
    for row in matrix:
        total = sum(row)
        if total:
            normalized.append([count / total for count in row])
        else:
            normalized.append([0.0] * 6)
    return {
        "n": n,
        "correct": correct,
        "incorrect": n - correct,
        "accuracy": correct / n if n else 0.0,
        "accuracy_wilson": wilson_interval(correct, n) if n else None,
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "weighted_precision": weighted["precision"],
        "weighted_recall": weighted["recall"],
        "weighted_f1": weighted["f1"],
        "per_class": per_class,
        "confusion_matrix": matrix,
        "confusion_matrix_normalized_true": normalized,
        "class_names": list(CLASS_NAMES),
    }


def three_seed_mean_sd(values):
    if len(values) != 3:
        raise ValueError("three-seed summaries require exactly three values")
    mean = sum(values) / 3
    variance = sum((value - mean) ** 2 for value in values) / 2
    return {"mean": mean, "sample_sd": math.sqrt(variance), "n": 3, "ddof": 1}
