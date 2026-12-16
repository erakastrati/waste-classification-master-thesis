"""Non-held-out SSCD control study.

The preflight stage writes the locked rules and the split.
The score stage may run only after that file exists. It does not retune the
sensitivity or false-positive limits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(
    "/Users/erakastrati/Desktop/WasteClassification/waste-classification-master-thesis"
)
STUDY = PROJECT / (
    "results/retraining_2026/audit/sscd_control_study_2026_12_03"
)
TRAIN_TXT = PROJECT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)
DECISION = PROJECT / (
    "results/retraining_2026/audit/"
    "corrected_split_eight_orientation_2026_11_21/decision_register.json"
)
PAIR_REGISTER = PROJECT / (
    "results/retraining_2026/audit/"
    "corrected_split_cross_split_review_2026_11_21/pair_register.json"
)
GARBAGE_REVIEW = PROJECT / (
    "results/retraining_2026/audit/"
    "exp011_train_side_sift_review_2026_11_27/review.csv"
)
WEIGHT_URL = (
    "https://dl.fbaipublicfiles.com/sscd-copy-detection/"
    "sscd_disc_mixup.torchscript.pt"
)
WEIGHT_BYTES = 98791638
PREREG = STUDY / "preregistration.json"
FORBIDDEN = ("real_test_dataset", "historical_78", "old_real_test_dataset")
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
SOURCE_SEED = 20261203
SPLIT_SEED = 20261204
SOURCES_PER_CLASS = 4
CALIBRATION_RECALL_MIN = 0.95
CALIBRATION_FPR_MAX = 0.10
CONFIRMATION_RECALL_MIN = 0.90
CONFIRMATION_FPR_MAX = 0.10
RECALL_GAIN_MIN = 0.10
HASH_T = 12
REVIEW_ZNCC = 0.75
TRANSFORMS = (
    "resize_short_128",
    "rotate_90",
    "rotate_15",
    "mirror_h",
    "mirror_v",
    "crop_center_50",
    "jpeg_q20",
)
ORIGINAL_HASHES = {
    "adjudication.csv": "366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b",
    "candidates.csv": "9bcf0a36ec4fcea2276c998e2dbfcb64f22121c4ce17b940d31dd2fb4dc8495e",
    "report.json": "99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50",
}
AUDIT = PROJECT / (
    "results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse(path: str) -> None:
    text = path.lower()
    for marker in FORBIDDEN:
        if marker in text:
            raise SystemExit(f"Refusing held-out path: {path}")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_edges():
    decision = json.loads(DECISION.read_text())
    positives = []
    hard = []
    for row in decision["prior_confirmed_recovered"] + decision["newly_confirmed_same_photograph"]:
        positives.append(("trashnet_confirmed_copy", row["training_image"], row["validation_image"]))
    for row in decision["same_object_different_photograph"]:
        hard.append(("same_object_different_photograph", row["training_image"], row["validation_image"]))
    trash = decision["trash130_trash131_targeted"]
    hard.append(("same_object_different_photograph", trash["training_image"], trash["validation_image"]))
    for row in decision["newly_rejected_after_visual_review"]:
        hard.append(("similar_product_different_photograph", row["training_image"], row["validation_image"]))
    with GARBAGE_REVIEW.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["verdict"] != "CONFIRMED_SAME_PHOTOGRAPH":
                raise SystemExit("Unexpected Garbage review verdict")
            positives.append(("garbage_confirmed_copy", row["garbage_path"], row["trashnet_path"]))
    excluded = set()
    for row in decision["glass_cluster_eight_pairs"]:
        excluded.add(row["training_image"])
        excluded.add(row["validation_image"])
    register = json.loads(PAIR_REGISTER.read_text())
    unrelated = []
    for row in register["pairs"]:
        if row["decision"] == "REJECTED_DIFFERENT_PHOTOGRAPH" and row["relation"] == "unrelated":
            unrelated.append((row["training_image"], row["validation_image"]))
            excluded.add(row["training_image"])
            excluded.add(row["validation_image"])
    for kind, left, right in positives + hard:
        refuse(left)
        refuse(right)
        excluded.add(left)
        excluded.add(right)
        if not (PROJECT / left).is_file() or not (PROJECT / right).is_file():
            raise SystemExit(f"Missing control file: {left} | {right}")
    return positives, hard, unrelated, excluded


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def assign_splits(positives, hard, excluded):
    graph = UnionFind()
    for _, left, right in positives + hard:
        graph.union(left, right)
    members = defaultdict(set)
    kinds = defaultdict(set)
    for kind, left, right in positives:
        root = graph.find(left)
        members[root].update((left, right))
        kinds[root].add("copy")
    for kind, left, right in hard:
        root = graph.find(left)
        members[root].update((left, right))
        kinds[root].add("hard")
    hard_ids = sorted((root for root, kind in kinds.items() if "hard" in kind), key=lambda root: min(members[root]))
    copy_ids = sorted((root for root, kind in kinds.items() if "hard" not in kind), key=lambda root: min(members[root]))
    splitter = random.Random(SPLIT_SEED)
    splitter.shuffle(hard_ids)
    splitter.shuffle(copy_ids)
    split_of = {}
    for index, root in enumerate(hard_ids + copy_ids):
        split_of[root] = "calibration" if index % 2 == 0 else "confirmation"
    # The shuffle mixed the two strata. Re-assign within each stratum so a
    # hard-negative component is not stranded by the copy-component count.
    split_of = {}
    for index, root in enumerate(hard_ids):
        split_of[root] = "calibration" if index % 2 == 0 else "confirmation"
    for index, root in enumerate(copy_ids):
        split_of[root] = "calibration" if index % 2 == 0 else "confirmation"
    file_split = {}
    for root, files in members.items():
        for path in files:
            file_split[path] = split_of[root]
    train = [line.strip() for line in TRAIN_TXT.read_text().splitlines() if line.strip()]
    if len(train) != 2016:
        raise SystemExit(f"Training manifest count is {len(train)}")
    by_class = defaultdict(list)
    for path in train:
        refuse(path)
        if path in excluded:
            continue
        by_class[Path(path).parent.name].append(path)
    picker = random.Random(SOURCE_SEED)
    sources = []
    for class_name in CLASSES:
        pool = sorted(by_class[class_name])
        if len(pool) < SOURCES_PER_CLASS:
            raise SystemExit(f"Not enough clean training images in {class_name}")
        picker.shuffle(pool)
        chosen = pool[:SOURCES_PER_CLASS]
        for index, path in enumerate(chosen):
            split = "calibration" if index < SOURCES_PER_CLASS // 2 else "confirmation"
            sources.append({"path": path, "class_name": class_name, "split": split})
            file_split[path] = split
    return file_split, sources, hard_ids, copy_ids


def build_records():
    positives, hard, unrelated, excluded = load_edges()
    file_split, sources, hard_ids, copy_ids = assign_splits(positives, hard, excluded)
    records = []
    for kind, left, right in positives:
        if file_split[left] != file_split[right]:
            raise SystemExit("Copy pair crossed the split")
        records.append({
            "pair_role": "positive",
            "pair_kind": kind,
            "transform": "original_confirmed_pair",
            "split": file_split[left],
            "left": left,
            "right": right,
        })
    for kind, left, right in hard:
        if file_split[left] != file_split[right]:
            raise SystemExit("Hard-negative pair crossed the split")
        records.append({
            "pair_role": "hard_negative",
            "pair_kind": kind,
            "transform": "original_confirmed_different",
            "split": file_split[left],
            "left": left,
            "right": right,
        })
    for source in sources:
        for name in TRANSFORMS:
            records.append({
                "pair_role": "positive",
                "pair_kind": "synthetic_copy",
                "transform": name,
                "split": source["split"],
                "left": source["path"],
                "right": f"synthetic/{source['split']}/{Path(source['path']).stem}__{name}.png"
                if name != "jpeg_q20"
                else f"synthetic/{source['split']}/{Path(source['path']).stem}__{name}.jpg",
            })
    descriptive = []
    for left, right in unrelated:
        descriptive.append({"left": left, "right": right, "pair_kind": "unrelated_rejected"})
    summary = {
        "positive_records": sum(row["pair_role"] == "positive" for row in records),
        "hard_negative_records": sum(row["pair_role"] == "hard_negative" for row in records),
        "by_split": {},
    }
    for split in ("calibration", "confirmation"):
        chosen = [row for row in records if row["split"] == split]
        summary["by_split"][split] = {
            "positives": sum(row["pair_role"] == "positive" for row in chosen),
            "hard_negatives": sum(row["pair_role"] == "hard_negative" for row in chosen),
            "real_copies": sum(row["pair_kind"] != "synthetic_copy" and row["pair_role"] == "positive" for row in chosen),
            "synthetic_copies": sum(row["pair_kind"] == "synthetic_copy" for row in chosen),
        }
    summary["hard_components"] = len(hard_ids)
    summary["copy_components"] = len(copy_ids)
    summary["synthetic_sources"] = len(sources)
    summary["descriptive_unrelated_pairs_not_used_for_threshold"] = len(descriptive)
    return records, sources, descriptive, summary


def write_preregistration() -> None:
    records, sources, descriptive, summary = build_records()
    STUDY.mkdir(parents=True, exist_ok=True)
    rules = {
        "written_at_utc": now(),
        "scores_computed": False,
        "model": {
            "name": "sscd_disc_mixup",
            "file": "sscd_disc_mixup.torchscript.pt",
            "url": WEIGHT_URL,
            "expected_bytes": WEIGHT_BYTES,
            "trunk": "ResNet50",
            "dimensions": 512,
            "fine_tuning": False,
            "score_normalization": False,
            "whitening": False,
        },
        "preprocessing": {
            "exif_transpose": False,
            "color": "RGB",
            "resize": "torchvision.transforms.Resize(288), shorter edge, bilinear",
            "normalization": "ImageNet mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]",
            "similarity": "dot product of the model vectors; L2-normalize only if the median vector norm is outside 0.99-1.01",
        },
        "targets_locked_before_scores": {
            "justification": (
                "A copy detector used for leakage evidence must recover transformed copies "
                "and must not call a visually similar but different photograph a copy. "
                "The false-positive limit is set on the hard-negative class, not on random images. "
                "The threshold is the highest cosine that still meets the calibration floors, "
                "so the cutoff is not lowered to flag more pairs."
            ),
            "calibration_recall_min": CALIBRATION_RECALL_MIN,
            "calibration_hard_negative_fpr_max": CALIBRATION_FPR_MAX,
            "confirmation_recall_min": CONFIRMATION_RECALL_MIN,
            "confirmation_hard_negative_fpr_max": CONFIRMATION_FPR_MAX,
            "threshold_rule": (
                "On calibration scores only, test every observed cosine as a threshold t. "
                "Predict copy when cosine >= t. Among thresholds with recall >= 0.95 and "
                "hard-negative FPR <= 0.10, keep the highest t. If none exist, do not search "
                "the confirmation scores and do not relax either limit."
            ),
            "small_negative_sample": (
                "Nine author-confirmed hard-negative pairs are available. At that size, "
                "FPR <= 0.10 allows no confirmation false positive, and zero observed errors "
                "still cannot statistically confirm a 10% ceiling. A pass therefore supports "
                "only a candidate-generating audit, not automatic clearance."
            ),
            "material_improvement": (
                "On confirmation positives, the existing review band is min(pHash, dHash) "
                "Hamming <= 12 and 32x32 ZNCC >= 0.75, using the repository's eight dihedral "
                "orientations. SSCD materially improves detection if its confirmation recall "
                "is at least 0.10 above that review-band recall, or if it recovers at least "
                "80% of the confirmation copies the review band misses when there are five or "
                "more such misses. Existing SIFT is reported and is not the comparison gate."
            ),
            "go_rule": (
                "GO for a later supplementary candidate audit only if calibration finds a "
                "threshold, confirmation recall is at least 0.90, confirmation hard-negative "
                "false positives are zero, and the material-improvement test passes. "
                "Otherwise NO-GO. Neither result authorizes embedding the 600."
            ),
        },
        "splits": summary,
        "synthetic_sources": sources,
        "transforms": list(TRANSFORMS),
        "source_seed": SOURCE_SEED,
        "split_seed": SPLIT_SEED,
        "held_out_600_accessed": False,
    }
    PREREG.write_text(json.dumps(rules, indent=2) + "\n")
    with (STUDY / "control_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_role", "pair_kind", "transform", "split", "left", "right"])
        writer.writeheader()
        writer.writerows(records)
    with (STUDY / "descriptive_unrelated_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["left", "right", "pair_kind"])
        writer.writeheader()
        writer.writerows({"left": left, "right": right, "pair_kind": kind} for left, right, kind in (
            (row["left"], row["right"], row["pair_kind"]) for row in descriptive
        ))
    print(json.dumps(summary, indent=2))
    print("preregistration", sha256_file(PREREG))


def make_transform(image, name: str):
    from PIL import Image

    if name == "resize_short_128":
        scale = 128 / min(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        return image.resize(size, Image.Resampling.LANCZOS), "PNG"
    if name == "rotate_90":
        return image.transpose(Image.Transpose.ROTATE_90), "PNG"
    if name == "rotate_15":
        return image.rotate(15, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(0, 0, 0)), "PNG"
    if name == "mirror_h":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), "PNG"
    if name == "mirror_v":
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), "PNG"
    if name == "crop_center_50":
        width, height = image.size
        left = width // 4
        top = height // 4
        return image.crop((left, top, left + width // 2, top + height // 2)), "PNG"
    if name == "jpeg_q20":
        return image, "JPEG"
    raise SystemExit(name)


def generate_synthetics(records) -> None:
    sys.path.insert(0, str(PROJECT / "src"))
    from data_audit.heldout_600_integrity_audit_2026_11_27.detect import open_rgb

    for record in records:
        if record["pair_kind"] != "synthetic_copy":
            continue
        refuse(record["left"])
        destination = STUDY / record["right"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = open_rgb(record["left"], apply_exif=False)
        transformed, kind = make_transform(image, record["transform"])
        if kind == "JPEG":
            transformed.save(destination, format="JPEG", quality=20, subsampling=2)
        else:
            transformed.save(destination, format="PNG")


def existing_scores(left: Path, right: Path) -> dict:
    from data_audit.heldout_600_integrity_audit_2026_11_27.detect import (
        dihedral_features,
        hamming_min,
        open_rgb,
        sift_best,
        zncc_thumbs,
    )

    left_rgb = open_rgb(left, apply_exif=False)
    right_rgb = open_rgb(right, apply_exif=False)
    left_feat = dihedral_features(left_rgb)
    right_feat = dihedral_features(right_rgb)
    min_hash = min(
        hamming_min(left_feat["phash"], right_feat["phash"]),
        hamming_min(left_feat["dhash"], right_feat["dhash"]),
    )
    best_zncc = -1.0
    for thumb in left_feat["thumbs"]:
        score, _ = zncc_thumbs(
            thumb.reshape(1, -1),
            right_feat["thumbs"],
        )
        # zncc_thumbs expects left shaped like dihedral thumbs and reads left[0].
        best_zncc = max(best_zncc, score)
    # The call above passes a (1, 1024) array, so left[0] is the orientation.
    sift = sift_best(left_rgb, right_rgb)
    return {
        "min_hash": min_hash,
        "zncc": best_zncc,
        "review_band": int(min_hash <= HASH_T and best_zncc >= REVIEW_ZNCC),
        "sift_inliers": sift["sift_inliers"],
        "sift_band": sift["sift_band"],
    }


def embed_all(paths: list[Path], weight: Path):
    import torch
    from PIL import Image
    from torchvision import transforms

    started = time.perf_counter()
    model = torch.jit.load(str(weight), map_location="cpu")
    model.eval()
    load_seconds = time.perf_counter() - started
    transform = transforms.Compose([
        transforms.Resize(288),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    vectors = {}
    embed_started = time.perf_counter()
    with torch.inference_mode():
        for path in paths:
            refuse(str(path))
            image = Image.open(path).convert("RGB")
            batch = transform(image).unsqueeze(0)
            output = model(batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            vector = output.detach().cpu().reshape(-1).float()
            vectors[str(path)] = vector
    embed_seconds = time.perf_counter() - embed_started
    norms = torch.stack([vector.norm() for vector in vectors.values()])
    normalize = not (0.99 <= float(norms.median()) <= 1.01)
    if normalize:
        vectors = {key: vector / vector.norm().clamp(min=1e-8) for key, vector in vectors.items()}
    return vectors, {
        "model_load_seconds": load_seconds,
        "embed_seconds": embed_seconds,
        "images": len(paths),
        "seconds_per_image": embed_seconds / max(len(paths), 1),
        "median_l2_norm_before_optional_normalization": float(norms.median()),
        "l2_normalized_after_model": normalize,
        "torch": torch.__version__,
    }


def rates(rows, threshold):
    positives = [row for row in rows if row["pair_role"] == "positive"]
    negatives = [row for row in rows if row["pair_role"] == "hard_negative"]
    true_positive = sum(float(row["cosine"]) >= threshold for row in positives)
    false_positive = sum(float(row["cosine"]) >= threshold for row in negatives)
    recall = true_positive / len(positives) if positives else None
    fpr = false_positive / len(negatives) if negatives else None
    predicted = true_positive + false_positive
    precision = true_positive / predicted if predicted else None
    return {
        "positives": len(positives),
        "hard_negatives": len(negatives),
        "true_positives": true_positive,
        "false_negatives": len(positives) - true_positive,
        "false_positives": false_positive,
        "true_negatives": len(negatives) - false_positive,
        "recall": recall,
        "false_positive_rate": fpr,
        "precision": precision,
    }


def choose_threshold(calibration):
    candidates = sorted({float(row["cosine"]) for row in calibration}, reverse=True)
    best = None
    for threshold in candidates:
        metric = rates(calibration, threshold)
        if metric["recall"] >= CALIBRATION_RECALL_MIN and metric["false_positive_rate"] <= CALIBRATION_FPR_MAX:
            best = threshold
            break
    return best


def score() -> None:
    if not PREREG.is_file():
        raise SystemExit("Pre-registration is missing")
    locked = json.loads(PREREG.read_text())
    if locked["scores_computed"] is not False:
        raise SystemExit("Pre-registration was already marked scored")
    if locked["targets_locked_before_scores"]["calibration_recall_min"] != CALIBRATION_RECALL_MIN:
        raise SystemExit("Locked recall was changed")
    for name, expected in ORIGINAL_HASHES.items():
        if sha256_file(AUDIT / name) != expected:
            raise SystemExit(f"Original audit hash changed before scoring: {name}")
    records = list(csv.DictReader((STUDY / "control_pairs.csv").open()))
    descriptive = list(csv.DictReader((STUDY / "descriptive_unrelated_pairs.csv").open()))
    generate_started = time.perf_counter()
    generate_synthetics(records)
    generate_seconds = time.perf_counter() - generate_started
    paths = []
    for record in records:
        for key in ("left", "right"):
            path = Path(record[key])
            if not path.is_absolute():
                path = PROJECT / path if (PROJECT / path).exists() else STUDY / path
            refuse(str(path))
            record[key] = str(path)
            paths.append(path)
    for record in descriptive:
        for key in ("left", "right"):
            record[key] = str(PROJECT / record[key])
            refuse(record[key])
            paths.append(Path(record[key]))
    unique_paths = sorted(set(paths), key=str)
    weight = STUDY / "sscd_disc_mixup.torchscript.pt"
    if weight.stat().st_size != WEIGHT_BYTES:
        raise SystemExit("SSCD weight size mismatch")
    vectors, timing = embed_all(unique_paths, weight)
    timing["weight_sha256"] = sha256_file(weight)
    timing["synthetic_generation_seconds"] = generate_seconds
    existing_started = time.perf_counter()
    scored = []
    for record in records:
        cosine = float(vectors[record["left"]].dot(vectors[record["right"]]))
        prior = existing_scores(Path(record["left"]), Path(record["right"]))
        scored.append({**record, "cosine": cosine, **prior, "used_for_threshold": True})
    timing["existing_method_seconds"] = time.perf_counter() - existing_started
    calibration = [row for row in scored if row["split"] == "calibration"]
    confirmation = [row for row in scored if row["split"] == "confirmation"]
    threshold = choose_threshold(calibration)
    descriptive_scored = []
    for record in descriptive:
        cosine = float(vectors[record["left"]].dot(vectors[record["right"]]))
        prior = existing_scores(Path(record["left"]), Path(record["right"]))
        descriptive_scored.append({**record, "cosine": cosine, **prior, "used_for_threshold": False})
    result = {
        "scored_at_utc": now(),
        "threshold": threshold,
        "timing": timing,
        "calibration": None if threshold is None else rates(calibration, threshold),
        "confirmation": None if threshold is None else rates(confirmation, threshold),
    }
    if threshold is None:
        result["decision"] = "NO-GO"
        result["reason"] = "No calibration threshold met recall >= 0.95 and hard-negative FPR <= 0.10."
    else:
        confirmation_metrics = result["confirmation"]
        review_hits = sum(int(row["review_band"]) for row in confirmation if row["pair_role"] == "positive")
        positives = confirmation_metrics["positives"]
        existing_recall = review_hits / positives
        missed = [row for row in confirmation if row["pair_role"] == "positive" and not int(row["review_band"])]
        recovered = sum(float(row["cosine"]) >= threshold for row in missed)
        recovery = (recovered / len(missed)) if missed else None
        gain = confirmation_metrics["recall"] - existing_recall
        material = gain >= RECALL_GAIN_MIN or (len(missed) >= 5 and recovery is not None and recovery >= 0.80)
        passed = (
            confirmation_metrics["recall"] >= CONFIRMATION_RECALL_MIN
            and confirmation_metrics["false_positives"] == 0
            and material
        )
        result["existing_confirmation_review_band_recall"] = existing_recall
        result["confirmation_copies_missed_by_review_band"] = len(missed)
        result["sscd_recovery_of_those_misses"] = recovery
        result["recall_gain"] = gain
        result["material_improvement"] = material
        result["decision"] = "GO" if passed else "NO-GO"
        result["reason"] = (
            "Confirmation met the locked recall, false-positive, and improvement rules."
            if passed else
            "Confirmation did not meet every locked rule."
        )
        false_negatives = [
            {
                "transform": row["transform"],
                "pair_kind": row["pair_kind"],
                "cosine": row["cosine"],
                "min_hash": row["min_hash"],
                "zncc": row["zncc"],
                "review_band": row["review_band"],
                "left": row["left"],
                "right": row["right"],
            }
            for row in confirmation
            if row["pair_role"] == "positive" and float(row["cosine"]) < threshold
        ]
        false_positives = [
            {
                "pair_kind": row["pair_kind"],
                "cosine": row["cosine"],
                "min_hash": row["min_hash"],
                "zncc": row["zncc"],
                "left": row["left"],
                "right": row["right"],
            }
            for row in confirmation
            if row["pair_role"] == "hard_negative" and float(row["cosine"]) >= threshold
        ]
        result["confirmation_false_negatives"] = false_negatives
        result["confirmation_false_positives"] = false_positives
    fields = ["split", "pair_role", "pair_kind", "transform", "cosine", "min_hash", "zncc", "review_band", "sift_inliers", "sift_band", "used_for_threshold", "left", "right"]
    with (STUDY / "pair_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in scored + [
            {**row, "split": "descriptive", "pair_role": "descriptive_unrelated", "transform": "original_rejected_unrelated"}
            for row in descriptive_scored
        ]:
            writer.writerow({key: row.get(key, "") for key in fields})
    (STUDY / "score_result.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, expected in ORIGINAL_HASHES.items():
        if sha256_file(AUDIT / name) != expected:
            raise SystemExit(f"Original audit hash changed after scoring: {name}")
    print(json.dumps({key: result[key] for key in result if key not in {"confirmation_false_negatives"}}, indent=2))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "preflight"
    if stage == "preflight":
        write_preregistration()
    elif stage == "score":
        score()
    else:
        raise SystemExit("Use preflight or score")
