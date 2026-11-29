"""One-time feature extraction with on-disk SIFT cache. No held-out access."""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .detect import (
    dihedral_features,
    gray_for_sift,
    guard,
    open_rgb,
    pixel_sha256,
    sha256_file,
    sift_describe,
)
from .io_util import atomic_write_json, write_progress
from .protocol import HELD_OUT_ROOT, PROJECT_ROOT, WORKERS


def _mean_desc(desc: np.ndarray) -> np.ndarray:
    if desc is None or len(desc) == 0:
        return np.zeros(128, dtype=np.float32)
    vec = desc.astype(np.float32).mean(axis=0)
    norm = float(np.linalg.norm(vec)) + 1e-6
    return (vec / norm).astype(np.float32)


def extract_one(path: str, apply_exif: bool, *, allow_authorized_real_test: bool = False) -> dict:
    allow = bool(allow_authorized_real_test)
    guard(PROJECT_ROOT / path, allow_authorized_real_test=allow)
    raw = open_rgb(path, False, allow_authorized_real_test=allow)
    display = open_rgb(path, True, allow_authorized_real_test=allow) if apply_exif else raw
    feats = dihedral_features(raw)
    gray = gray_for_sift(raw)
    points, desc, nfeat = sift_describe(gray)
    flipped = np.ascontiguousarray(gray[:, ::-1])
    points_f, desc_f, _ = sift_describe(flipped)
    display_sift = None
    if apply_exif:
        dgray = gray_for_sift(display)
        dp, dd, dn = sift_describe(dgray)
        dflip = np.ascontiguousarray(dgray[:, ::-1])
        dpf, ddf, _ = sift_describe(dflip)
        display_sift = (dp, dd, dpf, ddf, dn)
    return {
        "path": path,
        "apply_exif": apply_exif,
        "file_sha256": sha256_file(PROJECT_ROOT / path, allow_authorized_real_test=allow),
        "pixel_sha_raw": pixel_sha256(raw),
        "pixel_sha_display": pixel_sha256(display),
        "width": raw.size[0],
        "height": raw.size[1],
        "phash": feats["phash"],
        "dhash": feats["dhash"],
        "thumbs": feats["thumbs"],
        "keypoints": nfeat,
        "points": points,
        "desc": desc,
        "points_flip": points_f,
        "desc_flip": desc_f,
        "mean_desc": _mean_desc(desc),
        "display_sift": display_sift,
        "std": float(np.asarray(raw.convert("L"), dtype=np.float32).std()),
    }


def write_sift_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = record["display_sift"]
    empty_p = np.zeros((0, 2), np.float32)
    empty_d = np.zeros((0, 128), np.uint8)
    payload = {
        "points": record["points"],
        "desc": record["desc"],
        "points_flip": record["points_flip"],
        "desc_flip": record["desc_flip"],
        "display_points": ds[0] if ds is not None else empty_p,
        "display_desc": ds[1] if ds is not None else empty_d,
        "display_points_flip": ds[2] if ds is not None else empty_p,
        "display_desc_flip": ds[3] if ds is not None else empty_d,
        "keypoints": np.int16(record["keypoints"]),
    }
    tmp = path.with_name(path.stem + ".writing.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def compact_record(record: dict) -> dict:
    return {
        "path": record["path"],
        "apply_exif": record["apply_exif"],
        "file_sha256": record["file_sha256"],
        "pixel_sha_raw": record["pixel_sha_raw"],
        "pixel_sha_display": record["pixel_sha_display"],
        "width": record["width"],
        "height": record["height"],
        "phash": record["phash"],
        "dhash": record["dhash"],
        "thumbs": record["thumbs"],
        "keypoints": record["keypoints"],
        "mean_desc": record["mean_desc"],
        "std": record["std"],
        "error": "",
    }


def _worker(job: tuple) -> tuple:
    index, path, apply_exif, sift_path, allow_held_out = job
    try:
        record = extract_one(path, apply_exif, allow_authorized_real_test=bool(allow_held_out))
        write_sift_record(Path(sift_path), record)
        return index, compact_record(record)
    except Exception as exc:
        return index, {"path": path, "error": str(exc)}


class SiftBank:
    """On-demand SIFT with optional preload of TACO/query indexes."""

    def __init__(self, directory: Path, n: int):
        self.directory = directory
        self.n = n
        self._cache: dict[int, dict] = {}

    def _load(self, index: int) -> dict:
        path = self.directory / f"{index:05d}.npz"
        blob = np.load(path, allow_pickle=False)
        return {key: blob[key] for key in blob.files}

    def preload(self, indexes) -> None:
        for index in indexes:
            self._cache[int(index)] = self._load(int(index))

    def get(self, index: int) -> dict:
        if index not in self._cache:
            self._cache[index] = self._load(index)
        return self._cache[index]


def extract_members(members: list[dict], output_dir: Path, role: str) -> dict:
    """Extract hashes and SIFT; write cache. Returns compact arrays plus SIFT bank."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    cache.mkdir(exist_ok=True)
    sift_dir = cache / f"{role}_sift"
    sift_dir.mkdir(exist_ok=True)
    jobs = [
        (
            i,
            row["path"],
            bool(row.get("apply_exif")),
            str(sift_dir / f"{i:05d}.npz"),
            bool(row.get("dataset") == "held_out_600" or HELD_OUT_ROOT in str(row.get("path") or "")),
        )
        for i, row in enumerate(members)
    ]
    n = len(jobs)
    records = [None] * n
    workers = max(1, min(WORKERS, n, 4))
    if n <= 2 or workers == 1:
        iterator = (_worker(job) for job in jobs)
        pool = None
    else:
        pool = Pool(processes=workers)
        iterator = pool.imap_unordered(_worker, jobs, chunksize=1)
    try:
        done = 0
        for index, record in iterator:
            records[index] = record
            done += 1
            if done % 5 == 0 or done == n:
                write_progress(output_dir, f"extract_{role}", done, n)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    errors = [row for row in records if row.get("error")]
    if errors:
        raise RuntimeError(
            f"Feature extraction failed for {len(errors)} {role} images: {errors[0]}"
        )

    phash = np.stack([row["phash"] for row in records])
    dhash = np.stack([row["dhash"] for row in records])
    thumbs = np.stack([row["thumbs"] for row in records])
    mean_desc = np.stack([row["mean_desc"] for row in records])
    keypoints = np.array([row["keypoints"] for row in records], dtype=np.int16)
    std = np.array([row["std"] for row in records], dtype=np.float32)
    meta = []
    for row, member in zip(records, members):
        meta.append({
            "path": row["path"],
            "dataset": member.get("dataset"),
            "layer": member.get("layer"),
            "class_name": member.get("class_name") or "",
            "apply_exif": row["apply_exif"],
            "file_sha256": row["file_sha256"] or member.get("file_sha256"),
            "pixel_sha_raw": row["pixel_sha_raw"],
            "pixel_sha_display": row["pixel_sha_display"],
            "keypoints": int(row["keypoints"]),
            "width": row["width"],
            "height": row["height"],
        })

    arrays_path = cache / f"{role}_arrays.npz"
    np.savez_compressed(
        arrays_path,
        phash=phash,
        dhash=dhash,
        thumbs=thumbs,
        mean_desc=mean_desc,
        keypoints=keypoints,
        std=std,
    )
    meta_path = cache / f"{role}_meta.json"
    atomic_write_json(meta_path, meta)
    bank = SiftBank(sift_dir, n)
    return {
        "n": n,
        "meta": meta,
        "phash": phash,
        "dhash": dhash,
        "thumbs": thumbs,
        "mean_desc": mean_desc,
        "keypoints": keypoints,
        "std": std,
        "sift": bank,
        "arrays_path": arrays_path,
        "sift_dir": sift_dir,
        "meta_path": meta_path,
    }


def load_extracted(output_dir: Path, role: str) -> dict:
    cache = output_dir / "cache"
    arrays = np.load(cache / f"{role}_arrays.npz")
    meta = json.loads((cache / f"{role}_meta.json").read_text(encoding="utf-8"))
    return {
        "n": len(meta),
        "meta": meta,
        "phash": arrays["phash"],
        "dhash": arrays["dhash"],
        "thumbs": arrays["thumbs"],
        "mean_desc": arrays["mean_desc"],
        "keypoints": arrays["keypoints"],
        "std": arrays["std"],
        "sift": SiftBank(cache / f"{role}_sift", len(meta)),
    }
