"""Emit Comment 10 decision artifacts from existing evidence. Does not freeze or train."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
NOW = datetime.now(timezone.utc).isoformat()

OFFICIAL_TACO_60 = [
    "Aerosol",
    "Aluminium blister pack",
    "Aluminium foil",
    "Battery",
    "Broken glass",
    "Carded blister pack",
    "Cigarette",
    "Clear plastic bottle",
    "Corrugated carton",
    "Crisp packet",
    "Disposable food container",
    "Disposable plastic cup",
    "Drink can",
    "Drink carton",
    "Egg carton",
    "Foam cup",
    "Foam food container",
    "Food Can",
    "Food waste",
    "Garbage bag",
    "Glass bottle",
    "Glass cup",
    "Glass jar",
    "Magazine paper",
    "Meal carton",
    "Metal bottle cap",
    "Metal lid",
    "Normal paper",
    "Other carton",
    "Other plastic",
    "Other plastic bottle",
    "Other plastic container",
    "Other plastic cup",
    "Other plastic wrapper",
    "Paper bag",
    "Paper cup",
    "Paper straw",
    "Pizza box",
    "Plastic bottle cap",
    "Plastic film",
    "Plastic glooves",
    "Plastic lid",
    "Plastic straw",
    "Plastic utensils",
    "Plastified paper bag",
    "Polypropylene bag",
    "Pop tab",
    "Rope & strings",
    "Scrap metal",
    "Shoe",
    "Single-use carrier bag",
    "Six pack rings",
    "Spread tub",
    "Squeezable tube",
    "Styrofoam piece",
    "Tissues",
    "Toilet tube",
    "Tupperware",
    "Unlabeled litter",
    "Wrapping paper",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_list(value):
    if isinstance(value, dict) and "paths" in value:
        return list(value["paths"])
    return list(value)


def household_category(path: str, known: set[str]) -> str:
    for part in path.replace("\\", "/").split("/"):
        if part in known:
            return part
    return "UNKNOWN"


def garbage_folder(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    return parts[parts.index("original") + 1]


def reconstruct_selected_epoch(history, evaluation_acc):
    series = history["val_accuracy"]
    best = max(series)
    index = series.index(best)
    return {
        "selected_epoch_reconstructed": index + 1,
        "epochs_completed": len(series),
        "selected_val_accuracy_history": best,
        "evaluation_accuracy": evaluation_acc,
        "selection_rule": (
            "highest val_accuracy within 15 epochs; "
            "an equal val_accuracy does not replace best.keras"
        ),
        "reconstruction_basis": (
            "history.json val_accuracy series plus the documented selection rule; "
            "the first maximum is kept"
        ),
    }


def main() -> None:
    assert len(OFFICIAL_TACO_60) == 60

    taco_included = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "taco_quality_excluded_proposal_2026_11_26/included_manifest.csv"
            ).open()
        )
    )
    taco_quality = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "taco_quality_excluded_proposal_2026_11_26/excluded_quality_crops.csv"
            ).open()
        )
    )
    taco_policy = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "comment10_category_policy_2026_11_26/taco/category_counts.csv"
            ).open()
        )
    )
    trained_taco = Counter(
        (row["original_category"], row["proposed_class"]) for row in taco_included
    )
    quality_by_cat = Counter(row["original_category"] for row in taco_quality)
    policy_by_name = {row["original_category"]: row for row in taco_policy}

    taco_rows = []
    for name in OFFICIAL_TACO_60:
        policy = policy_by_name.get(name)
        if policy is None:
            taco_rows.append(
                {
                    "original_category": name,
                    "policy_decision": "not_present_in_crop_manifest",
                    "proposed_class": "cardboard" if name == "Plastified paper bag" else "",
                    "policy_n": 0,
                    "quality_excluded": 0,
                    "trained_n": 0,
                    "reason": (
                        "zero annotations in the local TACO annotations used for "
                        "the display-coordinate crop set"
                    ),
                }
            )
            continue
        trained_n = sum(n for (cat, _cls), n in trained_taco.items() if cat == name)
        taco_rows.append(
            {
                "original_category": name,
                "policy_decision": policy["decision"],
                "proposed_class": policy["proposed_class"],
                "policy_n": int(policy["images"]),
                "quality_excluded": int(quality_by_cat.get(name, 0)),
                "trained_n": trained_n if policy["decision"] == "include" else 0,
                "reason": policy["reason"],
            }
        )

    hh_policy = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "comment10_category_policy_2026_11_26/household/category_counts.csv"
            ).open()
        )
    )
    known_hh = {row["original_category"] for row in hh_policy}
    exp008_rows = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/manifests/"
                "exp008_proposed_11325_2026_11_26/training_manifest.csv"
            ).open()
        )
    )
    hh_trained = [row for row in exp008_rows if row["source"] == "Household"]
    hh_trained_counts = Counter(
        household_category(row["relative_path"], known_hh) for row in hh_trained
    )

    from src.exp011_corrected_integrity_2026_11_27.membership import (
        load_contaminated_rows,
        propose_rows,
    )
    from src.exp011_corrected_integrity_2026_11_27.registers import load_registers

    proposal = propose_rows(load_contaminated_rows(), load_registers())
    garbage_rows = [row for row in proposal["rows"] if row["source"] == "Garbage v2"]
    g_trained = Counter(garbage_folder(row["relative_path"]) for row in garbage_rows)
    g_policy = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "comment10_category_policy_2026_11_26/garbage_v2/category_counts.csv"
            ).open()
        )
    )
    rw_policy = list(
        csv.DictReader(
            (
                ROOT
                / "results/retraining_2026/candidate_datasets/"
                "comment10_category_policy_2026_11_26/realwaste/category_counts.csv"
            ).open()
        )
    )

    exclusions = proposal["exclusions"]
    val9 = set(as_list(exclusions["val_leaks_in_contaminated"]))
    sha6 = set(as_list(exclusions["sha_train_side_in_contaminated"]))
    vis25 = set(as_list(exclusions["visual_train_side_in_contaminated"]))
    excluded_40 = as_list(exclusions["excluded_from_contaminated_manifest"])
    assert len(excluded_40) == 40
    assert val9.isdisjoint(sha6) and val9.isdisjoint(vis25) and sha6.isdisjoint(vis25)
    assert set(excluded_40) == val9 | sha6 | vis25

    with (OUT / "exclusions_40.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["relative_path", "reason_group", "class_folder"]
        )
        writer.writeheader()
        for path in excluded_40:
            if path in val9:
                reason = "val_same_source_leak_still_in_16578"
            elif path in sha6:
                reason = "sha256_train_side_copy_of_omitted_validation"
            else:
                reason = "author_visual_T01_T25_confirmed_same_photograph"
            writer.writerow(
                {
                    "relative_path": path,
                    "reason_group": reason,
                    "class_folder": garbage_folder(path),
                }
            )

    recon = {
        "record_status": "RECONSTRUCTED_2026_11_27",
        "not_an_original_run_file": True,
        "do_not_treat_as_historical_run_config": True,
        "written_under": str(OUT.relative_to(ROOT)),
        "not_written_into": "experiments/EXP-005-proposed-2026_11_26/",
        "created_at": NOW,
        "experiment": "EXP-005-proposed-2026_11_26",
        "parent": {
            "path": "experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras",
            "sha256": "1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926",
            "source": "src/exp005_proposed_2026_11_26/protocol.py and EXP-004 freeze selection.json",
            "label": "verified_from_existing_artifacts",
        },
        "split": {
            "name": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
            "train_n": 2016,
            "val_n": 492,
            "train_sha256": "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549",
            "val_sha256": "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc",
            "label": "verified_from_existing_artifacts",
        },
        "training_membership": {
            "n": 5668,
            "sources": {"TrashNet": 2016, "TACO": 3652},
            "class_counts": {
                "cardboard": 595,
                "glass": 566,
                "metal": 789,
                "paper": 677,
                "plastic": 2405,
                "trash": 636,
            },
            "manifest": "results/retraining_2026/manifests/exp005_proposed_5668_2026_11_26/training_manifest.csv",
            "manifest_sha256": "c28dce98b40b405ea0c86420884bc06ceefb44926dbc184658f3821808fb2e6c",
            "frozen_as_a_list": True,
            "training_authorized_in_summary": False,
            "label": "verified_from_existing_artifacts",
        },
        "hyperparameters_from_protocol_py": {
            "label": "reconstructed_from_src/exp005_proposed_2026_11_26/protocol.py",
            "training_seed": 42,
            "image_size": [224, 224],
            "batch_size": 32,
            "loss": "sparse_categorical_crossentropy",
            "learning_rate": 1e-5,
            "max_epochs": 15,
            "early_stopping_patience": 5,
            "optimizer": "Adam",
            "adam_kwargs": {
                "beta_1": 0.9,
                "beta_2": 0.999,
                "epsilon": 1e-7,
                "amsgrad": False,
            },
            "selection_rule": (
                "highest val_accuracy within 15 epochs; "
                "an equal val_accuracy does not replace best.keras"
            ),
            "validation_weighted": False,
            "single_seed": True,
        },
        "environment": {
            "label": "not_recorded_in_EXP-005_run_directory",
            "do_not_fabricate": True,
            "sibling_note": (
                "EXP-007-proposed run_config.json on 26 Nov 2026 recorded "
                "tensorflow 2.16.2, keras 3.10.0, python 3.9.21, macOS-15.7.9. "
                "That is a sibling proposed-chain record, not an EXP-005 environment.json."
            ),
        },
        "arms": {},
    }

    for arm in ("weighted", "unweighted"):
        directory = ROOT / f"experiments/EXP-005-proposed-2026_11_26/{arm}/seed_42"
        evaluation = json.loads((directory / "evaluation.json").read_text())
        history = json.loads((directory / "history.json").read_text())
        class_weight = json.loads((directory / "class_weight.json").read_text())
        recon["arms"][arm] = {
            "checkpoint": f"experiments/EXP-005-proposed-2026_11_26/{arm}/seed_42/best.keras",
            "checkpoint_sha256": sha256_file(directory / "best.keras"),
            "evaluation_sha256": sha256_file(directory / "evaluation.json"),
            "history_sha256": sha256_file(directory / "history.json"),
            "class_weight_sha256": sha256_file(directory / "class_weight.json"),
            "val_predictions_sha256": sha256_file(directory / "val_predictions.csv"),
            "n_val_predictions": 492,
            "accuracy": evaluation["accuracy"],
            "macro_f1": evaluation["macro_f1"],
            "macro_precision": evaluation["macro_precision"],
            "macro_recall": evaluation["macro_recall"],
            "per_class": evaluation["per_class"],
            "selection": reconstruct_selected_epoch(history, evaluation["accuracy"]),
            "class_weight_file": class_weight,
            "absent_original_files": [
                "run_config.json",
                "status.json",
                "selection.json",
                "environment.json",
            ],
            "history_val_accuracy": history["val_accuracy"],
            "history_val_loss": history["val_loss"],
        }

    (OUT / "exp005_reconstructed_run_envelope.json").write_text(
        json.dumps(recon, indent=2) + "\n"
    )

    class_counts_011 = {
        "cardboard": 2061,
        "glass": 2615,
        "metal": 2219,
        "paper": 2416,
        "plastic": 6189,
        "trash": 1038,
    }
    n_011 = 16538
    weights_011 = {name: n_011 / (6 * class_counts_011[name]) for name in CLASS_NAMES}
    assert class_counts_011 == proposal["class_counts"]
    for name in CLASS_NAMES:
        assert abs(weights_011[name] - proposal["class_weights"][name]) < 1e-12

    decision = {
        "record_type": "comment10_mapping_decision",
        "date": "2026-11-27",
        "recorded_at": NOW,
        "protocol": "docs/research_integrity_protocol.md",
        "author_authorization": {
            "retain_trained_mapping": True,
            "trained_policy": "comment10_category_policy_2026_11_26",
            "include_taco_quality_18": True,
            "include_household_label_conflicts_and_exact_duplicates": True,
            "adopt_comment10_corrected_as_final_design": False,
            "preserve_comment10_corrected_as_historical_evidence": True,
            "retrain_exp005_007_008_for_class_mapping": False,
            "freeze_exp011": False,
            "train_exp011": False,
            "score_held_out_600": False,
            "edit_table19": False,
            "promote_checkpoints": False,
        },
        "committee_comment_10": {
            "seq": 10,
            "word_id": "119",
            "source": "/Users/erakastrati/Desktop/Punim_Diplome_Master_Era_Kastrati_Reviewed.docx",
            "extraction": (
                "results/retraining_2026/audit/committee_readiness_audit_2026_11_27/"
                "committee_comments_extracted.json"
            ),
        },
        "approved_mapping": {
            "rule": "material_based_external_mapping",
            "not_trashnet_residual_rule": True,
            "semantic_limitation_disclosed": True,
            "taco_trained_sum": sum(row["trained_n"] for row in taco_rows),
            "household_trained_sum": sum(hh_trained_counts.values()),
            "garbage_trained_sum": sum(g_trained.values()),
            "exp011_class_counts": class_counts_011,
            "exp011_class_weights": weights_011,
            "class_weight_formula": "N / (6 * n_c)",
            "biological_paths_in_16538": 0,
        },
        "decisions": {
            "mapping_for_experimental_design": "GO",
            "comment10_corrected_as_final_design": "NO-GO",
            "retrain_exp005_007_008_for_mapping": "NO-GO",
            "official_acceptance_exp005_007_008": "NEEDS VERIFICATION",
            "exp011_freeze": "NO-GO",
            "exp011_training": "NO-GO",
            "held_out_600_scoring": "NO-GO",
            "table19_edit": "NO-GO",
            "promote_checkpoints": "NO-GO",
            "repeat_35_comment_audit": "NO-GO",
            "reopen_heldout_gates": "NO-GO",
        },
        "restrictions_observed": {
            "retrained": False,
            "froze_membership": False,
            "promoted_checkpoints": False,
            "scored_600": False,
            "reopened_access_gates": False,
            "edited_table19": False,
            "wrote_into_exp005_run_directory": False,
        },
    }
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (OUT / "taco_trained_category_counts.json").write_text(
        json.dumps(taco_rows, indent=2) + "\n"
    )
    (OUT / "household_trained_category_counts.json").write_text(
        json.dumps(
            {
                "policy": [{**row, "images": int(row["images"])} for row in hh_policy],
                "trained_5657": dict(hh_trained_counts),
                "trained_class_counts": dict(
                    Counter(row["class_name"] for row in hh_trained)
                ),
            },
            indent=2,
        )
        + "\n"
    )
    (OUT / "garbage_trained_category_counts.json").write_text(
        json.dumps(
            {
                "policy": [{**row, "images": int(row["images"])} for row in g_policy],
                "trained_5213": dict(g_trained),
            },
            indent=2,
        )
        + "\n"
    )

    lines = []
    add = lines.append
    add("# Shtojcë — Comment 10 (Word ID 119): harta e klasave të trajnuara")
    add("")
    add(
        "**Vendimi i autorit, 27 nëntor 2026.** Harta e miratuar është "
        "`comment10_category_policy_2026_11_26`, plus 18 përjashtime cilësie TACO "
        "dhe përjashtimet Household (konflikt etiketash + kopje të sakta). "
        "Harta `comment10_corrected` **nuk** është dizajni përfundimtar; ruhet si "
        "evidencë historike metodologjike."
    )
    add("")
    add(
        "Numrat janë anëtarësia e **trajnuar**, jo harta më e rreptë. Validimi i "
        "ngrirë është 492 imazhe TrashNet "
        "(`4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`), jo 501."
    )
    add("")
    add(
        "Kufizim semantik (i detyrueshëm në tezë): klasa `trash` e TrashNet është "
        "klasë **mbetje** (objekte që annotuesit e TrashNet nuk i vendosën te pesë "
        "materialet). Datasetet e jashtme janë mapuar sipas **materialit** (p.sh. "
        "film plastik → `plastic`, jo → `trash`). Këto dy rregulla nuk përputhen. "
        "Kjo nuk është shkelje e Comment 10; është kufizim i taksonomisë."
    )
    add("")
    add(
        "Burimi i politikës: `src/data/build_comment10_category_candidates.py`. "
        "18 TACO: `taco_quality_excluded_proposal_2026_11_26`. Household 5,657: "
        "manifesti EXP-008 SHA-256 "
        "`4c45ad1a434eca0e4d7f68d8b2a0e22fd2ced29dd9d63c5e0787a68176c2826a`."
    )
    add("")
    add("## (a) TACO — 60 kategori origjinale")
    add("")
    add(
        "`Plastified paper bag` është emër zyrtar TACO me **0** annotime në kopjen "
        "lokale; mbetet në tabelë që të jenë 60 rreshta. 59 kategoritë e tjera janë "
        "në `category_counts.csv` të politikës (3,670 të përfshira + 16 të "
        "përjashtuara = 3,686). Pas 18 përjashtimeve cilësore mbeten **3,652**."
    )
    add("")
    add(
        "| Kategoria origjinale | Vendimi | Klasa e studimit | N politika | "
        "Përjashtime cilësie | N e trajnuar (3,652) | Arsyeja |"
    )
    add("|---|---|---|---:|---:|---:|---|")
    for row in taco_rows:
        cls = row["proposed_class"] if row["proposed_class"] else "—"
        if row["policy_decision"] == "exclude":
            reason = row["reason"]
        elif row["policy_decision"] == "not_present_in_crop_manifest":
            reason = row["reason"]
        elif row["quality_excluded"]:
            reason = "include sipas materialit; minus përjashtime cilësie"
        else:
            reason = row["reason"] or "identity / material"
        add(
            f"| {row['original_category']} | {row['policy_decision']} | {cls} | "
            f"{row['policy_n']} | {row['quality_excluded']} | {row['trained_n']} | "
            f"{reason} |"
        )
    trained_sum = sum(row["trained_n"] for row in taco_rows)
    add("")
    add(f"Shuma e kolonës së trajnuar: **{trained_sum}** (duhet 3,652).")
    add("")
    add("Përjashtime cilësie TACO (18), të gjitha të aplikuara:")
    add("")
    add("| review_id | Kategoria | Klasa e propozuar | Kriteri |")
    add("|---|---|---|---|")
    for row in taco_quality:
        add(
            f"| {row['review_id']} | {row['original_category']} | "
            f"{row['proposed_class']} | {row['criterion']} |"
        )
    add("")
    add("## (a) Garbage Classification v2 — 10 kategori")
    add("")
    add(
        "Kolona e trajnuar është anëtarësia e propozuar EXP-011 (5,213), pas "
        "filtrave të kopjeve TrashNet dhe 40 përjashtimeve train-side. Nuk është "
        "5,238 e `comment10_corrected`."
    )
    add("")
    add(
        "| Kategoria origjinale | Vendimi | Klasa e studimit | N në dosje | "
        "N e trajnuar EXP-011 (5,213) | Arsyeja |"
    )
    add("|---|---|---|---:|---:|---|")
    for row in g_policy:
        name = row["original_category"]
        trained = g_trained.get(name, 0)
        add(
            f"| {name} | {row['decision']} | {row['proposed_class'] or '—'} | "
            f"{row['images']} | {trained} | {row['reason'] or 'identity'} |"
        )
    add("")
    add(
        f"Shuma e trajnuar Garbage: **{sum(g_trained.values())}** (duhet 5,213). "
        f"`biological` e trajnuar: **{g_trained.get('biological', 0)}**."
    )
    add("")
    add("## (a) Household Waste")
    add("")
    add(
        "Politika: 24 kategori × 250 = 6,000 të përfshira; 6 kategori × 250 = "
        "1,500 të përjashtuara. Pastaj 17 konflikte etiketash (6,000 → 5,983) dhe "
        "326 kopje të sakta të tepërta (5,983 → **5,657**). Klasa `trash` e "
        "Household mbetet 0 sepse organike dhe veshje u përjashtuan, jo sepse u "
        "mapuan te `trash`."
    )
    add("")
    add(
        "| Kategoria origjinale | Vendimi | Klasa e studimit | N politika | "
        "N e trajnuar EXP-008 (5,657) | Arsyeja |"
    )
    add("|---|---|---|---:|---:|---|")
    for row in hh_policy:
        name = row["original_category"]
        trained = hh_trained_counts.get(name, 0)
        add(
            f"| {name} | {row['decision']} | {row['proposed_class'] or '—'} | "
            f"{row['images']} | {trained} | {row['reason'] or 'identity'} |"
        )
    add("")
    add(
        f"Shuma e trajnuar Household: **{sum(hh_trained_counts.values())}** "
        "(duhet 5,657)."
    )
    add("")
    add("## (a) RealWaste (EXP-007)")
    add("")
    add("| Kategoria origjinale | Vendimi | Klasa e studimit | N | Arsyeja |")
    add("|---|---|---|---:|---|")
    for row in rw_policy:
        add(
            f"| {row['original_category']} | {row['decision']} | "
            f"{row['proposed_class'] or '—'} | {row['images']} | "
            f"{row['reason'] or 'identity'} |"
        )
    included_rw = sum(int(row["images"]) for row in rw_policy if row["decision"] == "include")
    excluded_rw = sum(int(row["images"]) for row in rw_policy if row["decision"] == "exclude")
    add("")
    add(
        f"Të përfshira: **{included_rw}**. Textile Trash e përjashtuar: "
        f"**{excluded_rw}**. EXP-007 trajnoi **3,587** (TrashNet 2,016 + RealWaste "
        "3,587 = 5,603)."
    )
    add("")
    add("## (a) TrashNet")
    add("")
    add(
        "Mapim identiteti i 6 klasave. Split i ngrirë: trajnim 2,016, validim 492. "
        "Nuk u rihap split-i për Comment 10."
    )
    add("")
    add("| Klasa | Trajnim | Validim |")
    add("|---|---:|---:|")
    for name, train_n, val_n in [
        ("cardboard", 323, 80),
        ("glass", 400, 100),
        ("metal", 327, 78),
        ("paper", 471, 112),
        ("plastic", 385, 96),
        ("trash", 110, 26),
    ]:
        add(f"| {name} | {train_n} | {val_n} |")
    add("| **Total** | **2016** | **492** |")
    add("")
    add("## (b) Numra të saktë pas mapimit dhe filtrimit")
    add("")
    add(
        "Numri historik i përafërt **~12,259** nuk përdoret. Numrat e mëposhtëm "
        "janë bashkësitë e trajnuara:"
    )
    add("")
    add("| Eksperimenti | Burimet | N trajnim | N validim |")
    add("|---|---|---:|---:|")
    add("| EXP-005 | TrashNet 2,016 + TACO 3,652 | 5,668 | 492 |")
    add("| EXP-007 | TrashNet 2,016 + RealWaste 3,587 | 5,603 | 492 |")
    add("| EXP-008 | TrashNet 2,016 + TACO 3,652 + Household 5,657 | 11,325 | 492 |")
    add("| EXP-011 (propozuar, i pangrirë) | + Garbage v2 5,213 | **16,538** | 492 |")
    add("")
    add(
        "Klasat e EXP-011 16,538: cardboard 2,061; glass 2,615; metal 2,219; "
        "paper 2,416; plastic 6,189; trash 1,038."
    )
    add("")
    add(
        "16,578 (CSV i kontaminuar `d855879f…`) minus 40 rrugë = 16,538. CSV-ja "
        "16,538 **nuk** është shkruar në këtë hap."
    )
    add("")
    add("## (c) biological — u hoq, nuk u justifikua si trash")
    add("")
    add(
        "Comment 10(c) lejon dy degë: arsyeto `biological`→`trash`, **ose hiqe** "
        "dhe shpjego ndikimin. Harta e miratuar përdor degën e **heqjes**."
    )
    add("")
    add(
        "- Garbage v2 `biological`: 699 skedarë, `exclude` / `organic_waste`. "
        "Në 16,538: **0** rrugë `/biological/`."
    )
    add("- TACO `Food waste`: 7, exclude.")
    add(
        "- Household: `coffee_grounds`, `eggshells`, `food_waste`, `tea_bags` "
        "(4 × 250 = 1,000), exclude."
    )
    add("- RealWaste Food Organics / Vegetation nuk janë në kopjen lokale.")
    add("")
    add(
        "Ndikimi në klasën `trash`: klasa e mbetjes është më e vogël dhe pa mbetje "
        "organike të dosjes. Nëse 699 `biological` do të ishin mapuar te `trash`, "
        "trash i EXP-011 do të rritej me ato skedarë (pas çdo filtri kopjesh). "
        "Harta historike i vendoste te `trash`; harta e miratuar nuk e bën. Kjo "
        "është zgjedhja e lejuar e Comment 10, jo heshtje."
    )
    add("")
    add("## (d) EXP-008 — përzierja, raportet, balancimi, validimi")
    add("")
    add(
        "Burimi: `results/retraining_2026/manifests/exp008_proposed_11325_2026_11_26/"
        "summary.json` (status `frozen` si listë)."
    )
    add("")
    add("| Burimi | N | Përqindje |")
    add("|---|---:|---:|")
    add("| TrashNet trajnim | 2,016 | 17.801324503311257% |")
    add("| TACO | 3,652 | 32.24724061810155% |")
    add("| Household | 5,657 | 49.9514348785872% |")
    add("| **Total trajnim** | **11,325** | 100% |")
    add("")
    add("- `taco_replay`: true. `realwaste_replay`: false.")
    add("- `oversampling`: false. `undersampling`: false. Nuk u përdor sampler klase.")
    add(
        "- Peshat e klasës `N/(6 n_c)` në humbjen e trajnimit; validimi i papeshuar."
    )
    add(
        "- `exact_train_validation_overlap`: 0. "
        "`decoded_pixel_train_validation_overlap`: 0."
    )
    add(
        "- Imazhet e **validimit** TrashNet (492) **u përjashtuan** nga trajnimi. "
        "Hash i val: `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`."
    )
    add("- Household kontribuon 0 imazhe `trash`.")
    add("")
    add(
        "Peshat EXP-008 (indeks 0–5 = cardboard…trash): 1.8201542912246866, "
        "1.485051140833989, 1.1181872037914693, 1.143939393939394, "
        "0.3742811818362086, 2.967767295597484."
    )
    add("")
    add("## Kufizimi semantik material vs trash residual")
    add("")
    add(
        "TrashNet `trash` përmban mbështjellësa, filma, gota dhe objekte të tjera "
        "që annotuesit i lanë jashtë pesë materialeve. TACO dhe Household i mapojnë "
        "filmin, mbështjellësit, gotat e letrës dhe shumë shkumë te materialet "
        "përkatëse. Prandaj një mbështjellëse plastike mund të jetë `trash` në "
        "TrashNet dhe `plastic` në TACO. Harta `comment10_corrected` do t’i "
        "afrohej rregullit residual; **nuk u adoptua**. Ky kufizim mbetet në tezë."
    )
    add("")
    (OUT / "appendix_comment10_tables.md").write_text("\n".join(lines) + "\n")

    print("taco_trained_sum", trained_sum)
    print("hh", sum(hh_trained_counts.values()))
    print("garbage", sum(g_trained.values()), dict(g_trained))
    print("weights", weights_011)
    print("40", len(excluded_40))
    print("selected_w", recon["arms"]["weighted"]["selection"])
    print("selected_u", recon["arms"]["unweighted"]["selection"])
    print("keras_w", recon["arms"]["weighted"]["checkpoint_sha256"])
    print("keras_u", recon["arms"]["unweighted"]["checkpoint_sha256"])
    if trained_sum != 3652:
        raise SystemExit(f"TACO trained sum {trained_sum}")
    if sum(hh_trained_counts.values()) != 5657:
        raise SystemExit("Household sum mismatch")
    if sum(g_trained.values()) != 5213:
        raise SystemExit("Garbage sum mismatch")


if __name__ == "__main__":
    main()
