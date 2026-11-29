"""Derive proposed EXP-011 membership from registers. Does not freeze a manifest."""

from __future__ import annotations

from collections import Counter

from .protocol import CLASS_NAMES, CONTAMINATED_MANIFEST, WEBP_PATHS
from .registers import (
    exact_garbage_copies_of_paths,
    load_registers,
    read_csv,
    strong_garbage_train_candidates,
)


def load_contaminated_rows() -> list[dict]:
    return read_csv(CONTAMINATED_MANIFEST)


def derive_exclusions(
    registers: dict | None = None,
    contaminated_paths: set[str] | None = None,
) -> dict:
    registers = registers or load_registers()
    val_set = registers["val_set"]
    train_set = registers["train_set"]

    exact_val = exact_garbage_copies_of_paths(
        registers["exact_groups"], val_set
    )
    same_source_val = {
        rec["garbage_path"]
        for rec in registers["same_source_11"]
        if rec["approved_validation_path"] in val_set
    }
    train_side_sha = {
        rec["garbage_path"]
        for rec in registers["train_side_from_omitted_val"]
        if rec["frozen_training_path"] in train_set
    }
    train_side_visual = {
        rec["garbage_path"]
        for rec in registers["train_side_visual_confirmed"]
        if rec["verdict"] == "CONFIRMED_SAME_PHOTOGRAPH"
        and rec["trashnet_path"] in train_set
    }
    exact_train = {
        row["candidate_path"] for row in registers["train_exclusion_csv"]
    }
    household = {row["source_path"] for row in registers["household_conflicts"]}
    drop = same_source_val | train_side_sha | train_side_visual
    payload = {
        "exact_garbage_copies_of_frozen_val": sorted(exact_val),
        "confirmed_same_source_of_frozen_val": sorted(same_source_val),
        "confirmed_garbage_copies_of_frozen_train": sorted(train_side_sha),
        "confirmed_visual_garbage_copies_of_frozen_train": sorted(train_side_visual),
        "exact_garbage_copies_of_frozen_train": sorted(exact_train),
        "household_label_conflicts": sorted(household),
        "union_val_side": sorted(exact_val | same_source_val),
        "union_train_side_confirmed": sorted(train_side_sha | train_side_visual),
        "drop_from_contaminated_exp011": sorted(drop),
        "training_side_redundancy_not_train_validation_leakage": True,
        "candidate_based_not_exhaustive_uniqueness": True,
    }
    if contaminated_paths is not None:
        payload["val_leaks_in_contaminated"] = sorted(
            same_source_val & contaminated_paths
        )
        payload["sha_train_side_in_contaminated"] = sorted(
            train_side_sha & contaminated_paths
        )
        payload["visual_train_side_in_contaminated"] = sorted(
            train_side_visual & contaminated_paths
        )
        payload["excluded_from_contaminated_manifest"] = sorted(
            drop & contaminated_paths
        )
    return payload


def propose_rows(contaminated: list[dict] | None = None, registers: dict | None = None) -> dict:
    registers = registers or load_registers()
    rows = contaminated if contaminated is not None else load_contaminated_rows()
    contaminated_paths = {row["relative_path"] for row in rows}
    exclusions = derive_exclusions(registers, contaminated_paths)
    drop = set(exclusions["drop_from_contaminated_exp011"])
    proposed = [row for row in rows if row["relative_path"] not in drop]
    counts = Counter(row["class_name"] for row in proposed)
    sources = Counter(row["source"] for row in proposed)
    n = len(proposed)
    weights = {
        name: n / (6 * counts[name])
        for name in CLASS_NAMES
        if counts[name]
    }
    remaining = {row["relative_path"] for row in proposed}
    retained_trashnet = [
        rec["trashnet_path"]
        for rec in registers["train_side_visual_confirmed"]
        if rec["trashnet_path"] in remaining
    ]
    unresolved = strong_garbage_train_candidates(remaining)
    resize_pattern = [
        row for row in unresolved
        if row["min_hash"] == 0 and row["zncc"] >= 0.999
    ]
    return {
        "frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "rows": proposed,
        "training_images": n,
        "validation_images": len(registers["val_set"]),
        "source_counts": dict(sources),
        "class_counts": {name: counts[name] for name in CLASS_NAMES},
        "class_weights": weights,
        "class_weight_formula": "N / (6 * n_c)",
        "exclusions": exclusions,
        "webp_paths_present": [
            path for path in WEBP_PATHS if path in remaining
        ],
        "unresolved_strong_garbage_train_candidates": unresolved,
        "unresolved_resize_pattern_candidates": resize_pattern,
        "retained_visual_pair_trashnet": sorted(set(retained_trashnet)),
        "training_side_redundancy_not_train_validation_leakage": True,
        "candidate_based_not_exhaustive_uniqueness": True,
    }


def named_path_list(paths: list[str]) -> dict:
    return {"n": len(paths), "paths": paths}


def audit_payload(proposal: dict, verify_result: dict | None = None) -> dict:
    exclusions = {}
    for key, value in proposal["exclusions"].items():
        if isinstance(value, list):
            exclusions[key] = named_path_list(value)
        else:
            exclusions[key] = value
    payload = {
        "created_at": None,
        "frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "proposed_training_images": proposal["training_images"],
        "proposed_validation_images": proposal["validation_images"],
        "source_counts": proposal["source_counts"],
        "class_counts": proposal["class_counts"],
        "class_weights": proposal["class_weights"],
        "class_weight_formula": proposal["class_weight_formula"],
        "exclusions": exclusions,
        "webp_paths_present": proposal["webp_paths_present"],
        "unresolved_strong_garbage_train_n": len(
            proposal["unresolved_strong_garbage_train_candidates"]
        ),
        "unresolved_resize_pattern_n": len(
            proposal["unresolved_resize_pattern_candidates"]
        ),
        "unresolved_resize_pattern_paths": [
            item["garbage_path"]
            for item in proposal["unresolved_resize_pattern_candidates"]
        ],
        "retained_visual_pair_trashnet_n": len(proposal["retained_visual_pair_trashnet"]),
        "retained_visual_pair_trashnet": proposal["retained_visual_pair_trashnet"],
        "training_side_redundancy_not_train_validation_leakage": True,
        "candidate_based_not_exhaustive_uniqueness": True,
        "visual_review": (
            "Author visual review of 25 Garbage v2 × frozen TrashNet training "
            "SIFT candidates, including metal_872.jpg versus metal122.jpg and "
            "paper_1279.jpg versus paper101.jpg. Strong SIFT was not used as "
            "automatic confirmation. Candidate-based review is not proof of "
            "exhaustive photograph-level uniqueness."
        ),
    }
    if verify_result is not None:
        payload["proposed_verifier_status"] = verify_result["status"]
        payload["proposed_val_leaks"] = verify_result["train_val_photograph_leaks"]
        payload["proposed_remaining_train_side_copies"] = verify_result[
            "remaining_confirmed_train_side_copies"
        ]
        payload["proposed_failures"] = verify_result["failures"]
    return payload

