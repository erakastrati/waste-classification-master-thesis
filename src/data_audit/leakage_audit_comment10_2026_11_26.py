"""Non-destructive leakage audit of the approved Comment 10 candidates.

Compares the orientation-corrected TACO candidate, RealWaste, Household,
Garbage v2 originals, and the frozen TrashNet 2016/492 manifests.

Does not open the held-out 600-image set. Does not remove images, edit
manifests, calculate class weights, or train.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "comment10_category_policy_2026_11_26"
)
ORIENTATION = ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "taco_display_coordinates_2026_11_26"
)
FREEZE = ROOT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21"
)
OUT = ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)
EXPECTED = {
    "taco": 3670,
    "realwaste": 3587,
    "household": 6000,
    "garbage_v2": 7463,
    "trashnet_train": 2016,
    "trashnet_val": 492,
}
EXPECTED_SHA = {
    "src/data/prepare_taco.py": "f533a6f6261092390fbbc88e0171e14e46afd0e7d97e19ae92bbe0adc880acb7",
    "train.txt": "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549",
    "val.txt": "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc",
}
HASH_T = 12
CONFIRM_HASH_T = 10
CONFIRM_ZNCC = 0.90
REVIEW_ZNCC = 0.75
SIFT_STRONG = 15
SIFT_WEAK = 8
TRANSFORMS = [
    None,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
]
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
HISTORICAL_NAMED = {
    "removed_from_501_validation": [
        "paper68.jpg", "paper89.jpg", "paper349.jpg", "paper53.jpg", "paper306.jpg",
        "metal394.jpg", "metal11.jpg", "metal141.jpg", "trash130.jpg",
    ],
    "same_object_train_partner": ["trash131.jpg", "metal149.jpg", "metal9.jpg"],
    "unresolved_glass": [
        "glass187.jpg", "glass12.jpg", "glass191.jpg", "glass4.jpg",
        "glass183.jpg", "glass2.jpg", "glass13.jpg", "glass14.jpg",
        "glass188.jpg", "glass180.jpg", "glass5.jpg",
    ],
}


def guard(path: Path) -> None:
    text = path.as_posix()
    if "real_test_dataset" in text:
        raise SystemExit(f"Refusing held-out path: {path}")


def sha256_file(path: Path) -> str:
    guard(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pack_bits(bits) -> np.uint64:
    return np.packbits(bits.astype(np.uint8)).view(">u8")[0].astype(np.uint64)


def phash_dhash(gray: Image.Image) -> tuple[np.uint64, np.uint64, np.ndarray]:
    g32 = gray.resize((32, 32), Image.LANCZOS, reducing_gap=2.0)
    array = np.asarray(g32, dtype=np.uint8)
    low = dctn(array.astype(np.float64), norm="ortho")[:8, :8].flatten()
    phash = pack_bits(low > np.median(low[1:]))
    g98 = np.asarray(gray.resize((9, 8), Image.LANCZOS, reducing_gap=2.0), dtype=np.float64)
    dhash = pack_bits((g98[:, 1:] > g98[:, :-1]).flatten())
    return np.uint64(phash), np.uint64(dhash), array.reshape(-1)


def open_rgb(path: str, apply_exif: bool) -> Image.Image:
    guard(Path(path))
    with Image.open(path) as image:
        image.load()
        current = ImageOps.exif_transpose(image) if apply_exif else image
        return current.convert("RGB")


def feature_worker(job: tuple[int, str, bool]) -> tuple:
    index, path, apply_exif = job
    try:
        file_sha = sha256_file(Path(path))
        rgb = open_rgb(path, apply_exif)
        array = np.asarray(rgb, dtype=np.uint8)
        pixel_sha = hashlib.sha256(array.tobytes() + str(array.shape).encode()).hexdigest()
        gray = rgb.convert("L")
        phashes = np.empty(8, dtype=np.uint64)
        dhashes = np.empty(8, dtype=np.uint64)
        thumbs = np.empty((8, 1024), dtype=np.uint8)
        for orient, transform in enumerate(TRANSFORMS):
            view = gray if transform is None else gray.transpose(transform)
            phashes[orient], dhashes[orient], thumbs[orient] = phash_dhash(view)
        return index, file_sha, pixel_sha, rgb.size[0], rgb.size[1], phashes, dhashes, thumbs, ""
    except Exception as exc:
        empty = np.zeros(8, dtype=np.uint64)
        thumbs = np.zeros((8, 1024), dtype=np.uint8)
        return index, "", "", 0, 0, empty, empty, thumbs, str(exc)


def hamming_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(query[:, None], gallery[None, :])
    xor = np.ascontiguousarray(xor)
    return POP8[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1, dtype=np.int16)


def build_inventory() -> list[dict]:
    rows = []
    eighteen = {
        row["review_id"]
        for row in read_manifest(CANDIDATE / "taco_eighteen_pending_decision.csv")
    }
    if len(eighteen) != 18:
        raise SystemExit(f"Expected 18 pending crops, found {len(eighteen)}")
    for name in ("taco", "realwaste", "household", "garbage_v2"):
        included = read_manifest(CANDIDATE / name / "included_manifest.csv")
        if len(included) != EXPECTED[name]:
            raise SystemExit(f"{name} count {len(included)} != {EXPECTED[name]}")
        for record in included:
            source = ROOT / record["source_path"]
            guard(source)
            link = CANDIDATE / name / "links" / record["proposed_class"] / record["link_name"]
            if not link.is_symlink() or link.resolve() != source.resolve():
                raise SystemExit(f"Symlink mismatch: {link}")
            if sha256_file(source) != record["sha256"]:
                raise SystemExit(f"SHA-256 mismatch: {record['source_path']}")
            rows.append({
                "dataset": name,
                "role": "candidate",
                "class_name": record["proposed_class"],
                "path": record["source_path"],
                "file_sha256": record["sha256"],
                "review_id": record.get("review_id", ""),
                "annotation_id": record.get("annotation_id", ""),
                "image_id": record.get("image_id", ""),
                "category": record.get("original_category", ""),
                "pending_quality": "yes" if record.get("review_id", "") in eighteen else "",
                "apply_exif": "0",
            })
    for role, filename in (("trashnet_train", "train.txt"), ("trashnet_val", "val.txt")):
        lines = [line.strip() for line in (FREEZE / filename).read_text().splitlines() if line.strip()]
        if len(lines) != EXPECTED[role]:
            raise SystemExit(f"{role} count {len(lines)} != {EXPECTED[role]}")
        for line in lines:
            guard(Path(line))
            source = ROOT / line
            if not source.is_file():
                raise SystemExit(f"Missing frozen image: {line}")
            class_name = line.split("/")[2]
            rows.append({
                "dataset": role,
                "role": "train" if role == "trashnet_train" else "val",
                "class_name": class_name,
                "path": line,
                "file_sha256": sha256_file(source),
                "review_id": "",
                "annotation_id": "",
                "image_id": "",
                "category": class_name,
                "pending_quality": "",
                "apply_exif": "0",
            })
    crop_rows = read_manifest(ORIENTATION / "crop_manifest.csv")
    by_review = {row["review_id"]: row for row in crop_rows}
    taco_rows = [row for row in rows if row["dataset"] == "taco"]
    if any(row["review_id"] not in by_review for row in taco_rows):
        raise SystemExit("A mapped TACO crop is absent from the orientation manifest")
    excluded = read_manifest(CANDIDATE / "taco" / "excluded_manifest.csv")
    if len(excluded) != 16:
        raise SystemExit(f"TACO exclusions changed: {len(excluded)}")
    source_ids = {}
    for record in crop_rows:
        source_ids.setdefault(record["source_path"], record["image_id"])
    for source_path, image_id in sorted(source_ids.items()):
        source = ROOT / source_path
        guard(source)
        if not source.is_file():
            raise SystemExit(f"Missing TACO source: {source_path}")
        rows.append({
            "dataset": "taco_source",
            "role": "source",
            "class_name": "",
            "path": source_path,
            "file_sha256": sha256_file(source),
            "review_id": "",
            "annotation_id": "",
            "image_id": image_id,
            "category": "",
            "pending_quality": "",
            "apply_exif": "1",
        })
    return rows


def write_inventory(rows: list[dict]) -> None:
    fields = list(rows[0])
    with (OUT / "inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compute_features(rows: list[dict]) -> None:
    jobs = [
        (index, str(ROOT / row["path"]), row["apply_exif"] == "1")
        for index, row in enumerate(rows)
    ]
    count = len(jobs)
    file_sha = [""] * count
    pixel_sha = [""] * count
    width = np.zeros(count, dtype=np.int32)
    height = np.zeros(count, dtype=np.int32)
    phash = np.zeros((count, 8), dtype=np.uint64)
    dhash = np.zeros((count, 8), dtype=np.uint64)
    thumbs = np.zeros((count, 8, 1024), dtype=np.uint8)
    errors = []
    with Pool(processes=max(1, min(8, os.cpu_count() or 1))) as pool:
        for done, result in enumerate(pool.imap_unordered(feature_worker, jobs, chunksize=16), start=1):
            index, sha, pixels, w, h, ph, dh, thumb, error = result
            file_sha[index] = sha
            pixel_sha[index] = pixels
            width[index] = w
            height[index] = h
            phash[index] = ph
            dhash[index] = dh
            thumbs[index] = thumb
            if error:
                errors.append({"index": index, "path": rows[index]["path"], "error": error})
            if done % 2000 == 0:
                print(f"features {done}/{count}", flush=True)
    if errors:
        (OUT / "feature_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
        raise SystemExit(f"{len(errors)} images could not be decoded")
    for index, row in enumerate(rows):
        if file_sha[index] != row["file_sha256"]:
            raise SystemExit(f"Feature hash diverged: {row['path']}")
    np.savez(
        OUT / "features.npz",
        width=width,
        height=height,
        phash=phash,
        dhash=dhash,
        thumbs=thumbs,
    )
    with (OUT / "pixel_sha256.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(pixel_sha) + "\n")


def load_rows() -> list[dict]:
    rows = read_manifest(OUT / "inventory.csv")
    pixel = (OUT / "pixel_sha256.txt").read_text().splitlines()
    if len(pixel) != len(rows):
        raise SystemExit("Pixel hash count does not match inventory")
    for row, digest in zip(rows, pixel):
        row["pixel_sha256"] = digest
    return rows


def connected_groups(pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = {}

    def find(item: int) -> int:
        parent.setdefault(item, item)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    for left, right in pairs:
        union(left, right)
    groups = defaultdict(list)
    for item in parent:
        groups[find(item)].append(item)
    return [sorted(group) for group in groups.values() if len(group) > 1]


def exact_report(rows: list[dict]) -> dict:
    def grouping(key: str) -> list[dict]:
        buckets = defaultdict(list)
        for index, row in enumerate(rows):
            if row["role"] == "source":
                continue
            buckets[row[key]].append(index)
        groups = []
        for digest, members in buckets.items():
            if len(members) < 2:
                continue
            classes = sorted({rows[index]["class_name"] for index in members})
            datasets = sorted({rows[index]["dataset"] for index in members})
            roles = sorted({rows[index]["role"] for index in members})
            groups.append({
                "kind": key,
                "digest": digest,
                "size": len(members),
                "datasets": "|".join(datasets),
                "roles": "|".join(roles),
                "classes": "|".join(classes),
                "cross_class": "yes" if len(classes) > 1 else "no",
                "touches_validation": "yes" if "val" in roles else "no",
                "members": " ".join(rows[index]["path"] for index in members),
                "review_ids": " ".join(rows[index]["review_id"] for index in members if rows[index]["review_id"]),
            })
        return groups

    file_groups = grouping("file_sha256")
    pixel_groups = grouping("pixel_sha256")
    fields = list(file_groups[0]) if file_groups else [
        "kind", "digest", "size", "datasets", "roles", "classes",
        "cross_class", "touches_validation", "members", "review_ids",
    ]
    with (OUT / "exact_duplicate_groups.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(file_groups)
        writer.writerows(pixel_groups)
    return {
        "file_groups": len(file_groups),
        "pixel_groups": len(pixel_groups),
        "file_validation_groups": sum(group["touches_validation"] == "yes" for group in file_groups),
        "pixel_validation_groups": sum(group["touches_validation"] == "yes" for group in pixel_groups),
        "file_cross_class": sum(group["cross_class"] == "yes" for group in file_groups),
        "pixel_cross_class": sum(group["cross_class"] == "yes" for group in pixel_groups),
    }


def perceptual_candidates(rows: list[dict]) -> None:
    features = np.load(OUT / "features.npz")
    phash = features["phash"]
    dhash = features["dhash"]
    count = len(rows)
    candidate_ids = [index for index, row in enumerate(rows) if row["role"] != "source"]
    source_ids = [index for index, row in enumerate(rows) if row["role"] == "source"]
    val_ids = [index for index, row in enumerate(rows) if row["role"] == "val"]
    query_ids = np.array(candidate_ids + source_ids, dtype=np.int32)
    gallery_ids = np.array(candidate_ids, dtype=np.int32)
    best = {}
    block = 300
    for start in range(0, len(query_ids), block):
        query = query_ids[start:start + block]
        ph = hamming_matrix(phash[query, 0], phash[gallery_ids, 0])
        dh = hamming_matrix(dhash[query, 0], dhash[gallery_ids, 0])
        for orient in range(1, 8):
            ph = np.minimum(ph, hamming_matrix(phash[query, 0], phash[gallery_ids, orient]))
            dh = np.minimum(dh, hamming_matrix(dhash[query, 0], dhash[gallery_ids, orient]))
        smallest = np.minimum(ph, dh)
        hits = np.argwhere(smallest <= HASH_T)
        for local_query, local_gallery in hits:
            left = int(query[local_query])
            right = int(gallery_ids[local_gallery])
            if left == right:
                continue
            pair = (min(left, right), max(left, right))
            score = (
                int(smallest[local_query, local_gallery]),
                int(ph[local_query, local_gallery]),
                int(dh[local_query, local_gallery]),
            )
            previous = best.get(pair)
            if previous is None or score < previous:
                best[pair] = score
        print(f"hash queries {min(start + block, len(query_ids))}/{len(query_ids)} pairs {len(best)}", flush=True)
    # Sources are also compared with validation through the gallery of candidates.
    # Validation images are inside candidate_ids, so source-vs-val is included.
    del source_ids, val_ids
    with (OUT / "perceptual_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "left", "right", "min_hash", "phash", "dhash",
            "left_dataset", "right_dataset", "left_role", "right_role",
            "left_class", "right_class", "left_path", "right_path",
            "left_review_id", "right_review_id",
        ])
        for (left, right), (minimum, ph, dh) in best.items():
            a, b = rows[left], rows[right]
            writer.writerow([
                left, right, minimum, ph, dh,
                a["dataset"], b["dataset"], a["role"], b["role"],
                a["class_name"], b["class_name"], a["path"], b["path"],
                a["review_id"], b["review_id"],
            ])
    print(f"perceptual candidates {len(best)}", flush=True)


def directed_zncc(anchor: np.ndarray, orientations: np.ndarray) -> tuple[float, int]:
    base = anchor.astype(np.float32)
    base -= base.mean()
    other = orientations.astype(np.float32)
    other -= other.mean(axis=1, keepdims=True)
    denom = float(np.linalg.norm(base)) * np.linalg.norm(other, axis=1)
    scores = other @ base
    valid = denom > 0
    scores[valid] /= denom[valid]
    scores[~valid] = 0.0
    orient = int(scores.argmax())
    return float(scores[orient]), orient


def best_zncc(thumbs: np.ndarray, left: int, right: int) -> tuple[float, int]:
    right_score, right_orient = directed_zncc(thumbs[left, 0], thumbs[right])
    left_score, left_orient = directed_zncc(thumbs[right, 0], thumbs[left])
    if left_score > right_score:
        return left_score, left_orient
    return right_score, right_orient


def add_zncc(rows: list[dict]) -> None:
    thumbs = np.load(OUT / "features.npz")["thumbs"]
    source = OUT / "perceptual_candidates.csv"
    output = OUT / "perceptual_scored.csv"
    with source.open(newline="", encoding="utf-8") as incoming, output.open("w", newline="", encoding="utf-8") as outgoing:
        reader = csv.DictReader(incoming)
        fields = reader.fieldnames + ["zncc", "zncc_orient", "band"]
        writer = csv.DictWriter(outgoing, fieldnames=fields)
        writer.writeheader()
        for done, row in enumerate(reader, start=1):
            score, orient = best_zncc(thumbs, int(row["left"]), int(row["right"]))
            minimum = int(row["min_hash"])
            if minimum <= CONFIRM_HASH_T and score >= CONFIRM_ZNCC:
                band = "confirm_screen"
            elif minimum <= HASH_T and score >= REVIEW_ZNCC:
                band = "review"
            else:
                band = "below_review"
            row["zncc"] = f"{score:.6f}"
            row["zncc_orient"] = orient
            row["band"] = band
            writer.writerow(row)
            if done % 500 == 0:
                print(f"zncc {done}", flush=True)


def sift_inliers(left_path: str, right_path: str, left_exif: bool, right_exif: bool) -> int:
    import cv2
    def points(path: str, apply_exif: bool):
        gray = np.asarray(open_rgb(path, apply_exif).convert("L"))
        scale = 512 / max(gray.shape)
        if scale < 1:
            gray = cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        keypoints, descriptors = cv2.SIFT_create(nfeatures=400).detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
        return np.float32([point.pt for point in keypoints]), np.clip(descriptors, 0, 255).astype(np.uint8)
    p1, d1 = points(left_path, left_exif)
    p2, d2 = points(right_path, right_exif)
    if len(d1) < 10 or len(d2) < 10:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1.astype(np.float32), d2.astype(np.float32), k=2)
    best = {}
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            chosen = pair[0]
            if chosen.trainIdx not in best or chosen.distance < best[chosen.trainIdx].distance:
                best[chosen.trainIdx] = chosen
    good = list(best.values())
    if len(good) < 6:
        return 0
    src = p1[[item.queryIdx for item in good]]
    dst = p2[[item.trainIdx for item in good]]
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995,
    )
    if matrix is None or inliers is None:
        return 0
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not (0.15 < scale < 6.0):
        return 0
    keep = inliers.ravel().astype(bool)
    return int(len(np.unique(np.round(src[keep]).astype(int), axis=0)))


def run_sift(rows: list[dict]) -> None:
    scored = read_manifest(OUT / "perceptual_scored.csv")
    selected = []
    for row in scored:
        roles = {row["left_role"], row["right_role"]}
        datasets = {row["left_dataset"], row["right_dataset"]}
        validation = "val" in roles or "trashnet_val" in datasets
        if row["band"] == "confirm_screen" or (validation and row["band"] == "review"):
            selected.append(row)
    print(f"sift pairs {len(selected)}", flush=True)
    fields = (list(selected[0]) if selected else ["left", "right"]) + ["sift_inliers", "geometry"]
    with (OUT / "sift_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for done, row in enumerate(selected, start=1):
            left = rows[int(row["left"])]
            right = rows[int(row["right"])]
            inliers = sift_inliers(
                str(ROOT / left["path"]), str(ROOT / right["path"]),
                left["apply_exif"] == "1", right["apply_exif"] == "1",
            )
            row["sift_inliers"] = inliers
            if inliers >= SIFT_STRONG:
                row["geometry"] = "strong"
            elif inliers >= SIFT_WEAK:
                row["geometry"] = "weak"
            else:
                row["geometry"] = "none"
            writer.writerow(row)
            if done % 100 == 0:
                print(f"sift {done}/{len(selected)}", flush=True)


def validation_membership(rows: list[dict]) -> dict:
    by_name = defaultdict(list)
    for row in rows:
        if row["dataset"] in {"trashnet_train", "trashnet_val"}:
            by_name[Path(row["path"]).name].append(row["dataset"])
    found = {}
    for group, names in HISTORICAL_NAMED.items():
        found[group] = {name: by_name.get(name, []) for name in names}
    return found


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Audit directory already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    protected = {
        "prepare_taco.py": sha256_file(ROOT / "src/data/prepare_taco.py"),
        "train.txt": sha256_file(FREEZE / "train.txt"),
        "val.txt": sha256_file(FREEZE / "val.txt"),
    }
    if protected["prepare_taco.py"] != EXPECTED_SHA["src/data/prepare_taco.py"]:
        raise SystemExit("prepare_taco.py hash changed")
    if protected["train.txt"] != EXPECTED_SHA["train.txt"] or protected["val.txt"] != EXPECTED_SHA["val.txt"]:
        raise SystemExit("Frozen manifest hash changed")
    rows = build_inventory()
    write_inventory(rows)
    print(f"inventory {len(rows)}", flush=True)
    compute_features(rows)
    rows = load_rows()
    exact = exact_report(rows)
    perceptual_candidates(rows)
    add_zncc(rows)
    run_sift(rows)
    summary = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "inventory": dict(Counter(row["dataset"] for row in rows)),
        "exact": exact,
        "historical_named_membership": validation_membership(rows),
        "thresholds": {
            "hash_candidate": HASH_T,
            "confirm_hash": CONFIRM_HASH_T,
            "confirm_zncc": CONFIRM_ZNCC,
            "review_zncc": REVIEW_ZNCC,
            "sift_strong": SIFT_STRONG,
            "sift_weak": SIFT_WEAK,
            "transforms": "8 dihedral orientations; query identity against gallery orientations",
            "held_out_600_opened": False,
            "exclusions_applied": False,
        },
        "protected_hashes": protected,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"exact": exact, "inventory": summary["inventory"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
