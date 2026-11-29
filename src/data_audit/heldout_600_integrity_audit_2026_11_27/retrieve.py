"""Candidate retrieval that is not exclusively hash-gated and not same-class-only."""

from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .detect import hamming_vs_gallery, sift_inliers, zncc_vs_gallery
from .protocol import (
    HASH_T,
    LOW_KEYPOINT,
    MEAN_DESC_TOPK,
    REVIEW_GLOBAL,
    REVIEW_ZNCC,
    SIFT_STRONG,
    SIFT_WEAK,
    WIDE_HASH_T,
    WORKERS,
)


def overlap_kind(dataset: str) -> str:
    if dataset == "TrashNet_val":
        return "validation_pixels"
    if dataset == "TACO_exif_sources":
        return "source_only"
    if dataset == "RealWaste":
        return "inherited_training_pixels"
    return "training_pixels"


def exact_matches(queries: dict, gallery: dict) -> list[dict]:
    file_index = {}
    pixel_raw = {}
    pixel_disp = {}
    for j, row in enumerate(gallery["meta"]):
        file_index.setdefault(row["file_sha256"], []).append(j)
        pixel_raw.setdefault(row["pixel_sha_raw"], []).append(j)
        pixel_disp.setdefault(row["pixel_sha_display"], []).append(j)
    hits = []
    for i, row in enumerate(queries["meta"]):
        for kind, table, key in (
            ("file_sha256", file_index, row["file_sha256"]),
            ("pixel_sha_raw", pixel_raw, row["pixel_sha_raw"]),
            ("pixel_sha_display", pixel_disp, row["pixel_sha_display"]),
        ):
            for j in table.get(key, []):
                hits.append({
                    "query_index": i,
                    "gallery_index": j,
                    "query_path": row["path"],
                    "gallery_path": gallery["meta"][j]["path"],
                    "query_class": row.get("class_name") or "",
                    "gallery_class": gallery["meta"][j].get("class_name") or "",
                    "gallery_dataset": gallery["meta"][j]["dataset"],
                    "overlap_kind": overlap_kind(gallery["meta"][j]["dataset"]),
                    "cross_class": (row.get("class_name") or "") != (gallery["meta"][j].get("class_name") or "")
                    and bool(row.get("class_name")) and bool(gallery["meta"][j].get("class_name")),
                    "reason": kind,
                    "band": "exact",
                })
    return hits


def perceptual_candidates(queries: dict, gallery: dict, progress=None) -> tuple[list[dict], dict]:
    """Exhaustive Hamming and ZNCC versus the whole gallery, class-agnostic."""
    rows = []
    stats = {
        "hash_le12": 0,
        "hash_le16": 0,
        "zncc_ge_review": 0,
        "low_texture_zncc": 0,
        "mean_desc_topk": 0,
        "union_pairs": 0,
        "gallery_n": int(gallery["n"]),
        "query_n": int(queries["n"]),
        "exhaustive_hamming_pairs": int(queries["n"]) * int(gallery["n"]),
        "exhaustive_zncc_pairs": int(queries["n"]) * int(gallery["n"]),
        "same_class_only": False,
    }
    if queries["n"] == 0 or gallery["n"] == 0:
        return [], stats
    gallery_mean = gallery["mean_desc"].astype(np.float32)
    g_low = gallery["keypoints"] < LOW_KEYPOINT
    for i, qmeta in enumerate(queries["meta"]):
        ph = hamming_vs_gallery(queries["phash"][i], gallery["phash"])
        dh = hamming_vs_gallery(queries["dhash"][i], gallery["dhash"])
        ham = np.minimum(ph, dh)
        zncc = zncc_vs_gallery(queries["thumbs"][i, 0], gallery["thumbs"])
        cosine = gallery_mean @ queries["mean_desc"][i].astype(np.float32)
        k = min(MEAN_DESC_TOPK, len(cosine))
        topk_idx = np.argpartition(-cosine, kth=k - 1)[:k] if k else np.array([], dtype=int)
        topk = np.zeros(len(cosine), dtype=bool)
        topk[topk_idx] = True
        q_low = int(queries["keypoints"][i]) < LOW_KEYPOINT
        ham12 = ham <= HASH_T
        ham16 = (ham <= WIDE_HASH_T) & ~ham12
        zncc_hit = zncc >= REVIEW_ZNCC
        low_hit = (q_low | g_low) & (zncc >= REVIEW_GLOBAL)
        keep = ham12 | (ham <= WIDE_HASH_T) | zncc_hit | low_hit | topk
        chosen = np.flatnonzero(keep)
        stats["hash_le12"] += int(ham12.sum())
        stats["hash_le16"] += int(ham16.sum())
        stats["zncc_ge_review"] += int(zncc_hit.sum())
        stats["low_texture_zncc"] += int(low_hit.sum())
        stats["mean_desc_topk"] += int(topk.sum())
        stats["union_pairs"] += int(len(chosen))
        for j in chosen.tolist():
            reasons = []
            if ham12[j]:
                reasons.append("hash_le12")
            elif ham16[j]:
                reasons.append("hash_le16")
            if zncc_hit[j]:
                reasons.append("zncc_ge_review")
            if low_hit[j]:
                reasons.append("low_texture_zncc")
            if topk[j]:
                reasons.append("mean_desc_topk")
            gmeta = gallery["meta"][j]
            rows.append({
                "query_index": i,
                "gallery_index": j,
                "query_path": qmeta["path"],
                "gallery_path": gmeta["path"],
                "query_class": qmeta.get("class_name") or "",
                "gallery_class": gmeta.get("class_name") or "",
                "gallery_dataset": gmeta["dataset"],
                "overlap_kind": overlap_kind(gmeta["dataset"]),
                "cross_class": (qmeta.get("class_name") or "") != (gmeta.get("class_name") or "")
                and bool(qmeta.get("class_name")) and bool(gmeta.get("class_name")),
                "min_hash": int(ham[j]),
                "zncc": float(zncc[j]),
                "mean_desc_cosine": float(cosine[j]),
                "reasons": "|".join(reasons),
                "same_class_filter": False,
            })
        if progress:
            progress(i + 1, int(queries["n"]))
    return rows, stats


def taco_gallery_indexes(gallery: dict) -> list[int]:
    return [
        j for j, row in enumerate(gallery["meta"])
        if row["dataset"] in {"TACO_crops", "TACO_exif_sources"}
    ]


def sift_score_from_records(q: dict, g: dict, use_display: bool) -> int:
    if use_display and len(g["display_desc"]):
        pg, dg = g["display_points"], g["display_desc"]
        scores = [
            sift_inliers(q["points"], q["desc"], pg, dg),
            sift_inliers(q["points_flip"], q["desc_flip"], pg, dg),
        ]
        if len(q["display_desc"]):
            scores.extend([
                sift_inliers(q["display_points"], q["display_desc"], pg, dg),
                sift_inliers(q["display_points_flip"], q["display_desc_flip"], pg, dg),
            ])
        return int(max(scores))
    return int(max(
        sift_inliers(q["points"], q["desc"], g["points"], g["desc"]),
        sift_inliers(q["points_flip"], q["desc_flip"], g["points"], g["desc"]),
    ))


def _band(score: int) -> str:
    if score >= SIFT_STRONG:
        return "strong"
    if score >= SIFT_WEAK:
        return "weak"
    return "below"


def verify_pair(queries: dict, gallery: dict, i: int, j: int) -> dict:
    q = queries["sift"].get(i)
    g = gallery["sift"].get(j)
    gmeta = gallery["meta"][j]
    use_display = bool(gmeta.get("apply_exif")) and gmeta["dataset"] == "TACO_exif_sources"
    score = sift_score_from_records(q, g, use_display)
    return {
        "sift_inliers": int(score),
        "sift_band": _band(score),
        "query_keypoints": int(queries["keypoints"][i]),
        "gallery_keypoints": int(gallery["keypoints"][j]),
        "low_texture": int(queries["keypoints"][i]) < LOW_KEYPOINT
        or int(gallery["keypoints"][j]) < LOW_KEYPOINT,
    }


_GEOM_Q = None
_GEOM_G = None


def _init_geom_workers(query_dir: str, gallery_dir: str) -> None:
    global _GEOM_Q, _GEOM_G
    from .features import SiftBank
    _GEOM_Q = SiftBank(Path(query_dir), 0)
    _GEOM_G = SiftBank(Path(gallery_dir), 0)


def _geom_chunk(chunk: list[tuple]) -> list[tuple]:
    out = []
    for i, j, use_display, qk, gk in chunk:
        score = sift_score_from_records(_GEOM_Q.get(i), _GEOM_G.get(j), use_display)
        out.append((i, j, int(score), int(qk), int(gk)))
    return out


def _keep_hit(geom: dict, perc: dict, exhaustive_taco: bool) -> bool:
    if geom["sift_band"] in {"strong", "weak"}:
        return True
    if geom.get("taco_crop_rescue"):
        return True
    reasons = perc.get("reasons") or ""
    if "hash_le12" in reasons or "zncc_ge_review" in reasons or "low_texture_zncc" in reasons:
        return True
    if exhaustive_taco and geom["low_texture"]:
        return True
    return False


def rescue_small_crops_in_taco_sources(queries: dict, gallery: dict, pair_list, geom_by_pair: dict) -> int:
    """Pyramid NCC for small queries versus large TACO sources after SIFT miss.

    Full-resolution held-out photographs (max side > 400) rely on exhaustive SIFT.
    Tiny crop queries cannot be represented in a 512-px SIFT window.
    """
    from .detect import multi_scale_ncc, open_rgb
    from .protocol import PROJECT_ROOT, REVIEW_TEMPLATE

    n = 0
    for i, j in pair_list:
        gmeta = gallery["meta"][j]
        if gmeta["dataset"] != "TACO_exif_sources":
            continue
        geom = geom_by_pair[(i, j)]
        if geom["sift_band"] in {"strong", "weak"}:
            continue
        qmeta = queries["meta"][i]
        if max(int(qmeta["width"]), int(qmeta["height"])) > 400:
            continue
        q_im = open_rgb(
            PROJECT_ROOT / qmeta["path"],
            False,
            allow_authorized_real_test=True,
        )
        g_im = open_rgb(PROJECT_ROOT / gmeta["path"], True)
        ncc = multi_scale_ncc(q_im, g_im)
        geom["crop_ncc"] = ncc["template"]
        geom["global48"] = ncc["global48"]
        if float(ncc["template"]) >= REVIEW_TEMPLATE:
            geom["taco_crop_rescue"] = True
        n += 1
    return n


def geometry_pairs(queries: dict, gallery: dict, perceptual_rows: list[dict], progress=None) -> tuple[list[dict], dict]:
    """Union of exhaustive TACO SIFT and class-agnostic candidate SIFT."""
    taco = set(taco_gallery_indexes(gallery))
    candidate = {(row["query_index"], row["gallery_index"]) for row in perceptual_rows}
    pairs = set(candidate)
    for i in range(len(queries["meta"])):
        for j in taco:
            pairs.add((i, j))
    pair_list = sorted(pairs)
    stats = {
        "exhaustive_taco_pairs": len(queries["meta"]) * len(taco),
        "perceptual_union_pairs": len(candidate),
        "verified_pairs": len(pair_list),
        "strong": 0,
        "weak": 0,
        "cross_class_strong": 0,
        "kept_after_sift": 0,
        "same_class_only": False,
        "geometry_workers": 1,
    }
    geom_by_pair = {}
    if len(pair_list) < 64:
        queries["sift"].preload(range(len(queries["meta"])))
        extra = {j for _, j in candidate if j not in taco}
        gallery["sift"].preload(set(taco) | extra)
        for n_done, (i, j) in enumerate(pair_list, start=1):
            geom_by_pair[(i, j)] = verify_pair(queries, gallery, i, j)
            if progress and (n_done % 10 == 0 or n_done == len(pair_list)):
                progress(n_done, len(pair_list))
    else:
        workers = max(1, min(WORKERS, 4))
        stats["geometry_workers"] = workers
        jobs = []
        chunk = []
        chunk_size = 32
        for i, j in pair_list:
            gmeta = gallery["meta"][j]
            use_display = bool(gmeta.get("apply_exif")) and gmeta["dataset"] == "TACO_exif_sources"
            chunk.append((i, j, use_display, int(queries["keypoints"][i]), int(gallery["keypoints"][j])))
            if len(chunk) >= chunk_size:
                jobs.append(chunk)
                chunk = []
        if chunk:
            jobs.append(chunk)
        with Pool(
            processes=workers,
            initializer=_init_geom_workers,
            initargs=(str(queries["sift"].directory), str(gallery["sift"].directory)),
        ) as pool:
            done = 0
            for part in pool.imap_unordered(_geom_chunk, jobs, chunksize=1):
                for i, j, score, qk, gk in part:
                    geom_by_pair[(i, j)] = {
                        "sift_inliers": score,
                        "sift_band": _band(score),
                        "query_keypoints": qk,
                        "gallery_keypoints": gk,
                        "low_texture": qk < LOW_KEYPOINT or gk < LOW_KEYPOINT,
                    }
                done += len(part)
                if progress:
                    progress(done, len(pair_list))
    stats["taco_source_pyramid_ncc_pairs"] = rescue_small_crops_in_taco_sources(
        queries, gallery, pair_list, geom_by_pair
    )
    hits = []
    perc_lookup = {(r["query_index"], r["gallery_index"]): r for r in perceptual_rows}
    for i, j in pair_list:
        geom = geom_by_pair[(i, j)]
        perc = perc_lookup.get((i, j), {})
        exhaustive = j in taco
        if not _keep_hit(geom, perc, exhaustive):
            continue
        gmeta = gallery["meta"][j]
        qmeta = queries["meta"][i]
        cross = (qmeta.get("class_name") or "") != (gmeta.get("class_name") or "") and bool(
            qmeta.get("class_name")
        ) and bool(gmeta.get("class_name"))
        if geom["sift_band"] == "strong":
            stats["strong"] += 1
            if cross:
                stats["cross_class_strong"] += 1
        elif geom["sift_band"] == "weak":
            stats["weak"] += 1
        stats["kept_after_sift"] += 1
        hits.append({
            "query_index": i,
            "gallery_index": j,
            "query_path": qmeta["path"],
            "gallery_path": gmeta["path"],
            "query_class": qmeta.get("class_name") or "",
            "gallery_class": gmeta.get("class_name") or "",
            "gallery_dataset": gmeta["dataset"],
            "overlap_kind": overlap_kind(gmeta["dataset"]),
            "cross_class": cross,
            "exhaustive_taco": exhaustive,
            "from_hash_or_zncc_or_mean_desc": (i, j) in candidate,
            "min_hash": perc.get("min_hash"),
            "zncc": perc.get("zncc"),
            "reasons": perc.get("reasons", "exhaustive_taco"),
            **geom,
        })
    return hits, stats


COVERAGE_CONTRACT = {
    "exact_sha_pixel": "exhaustive dict lookup, class-agnostic",
    "phash_dhash_hamming": "exhaustive vectorized 8-dihedral Hamming versus all gallery records",
    "zncc_32x32": "exhaustive vectorized identity-thumb ZNCC versus all gallery dihedrals",
    "mean_sift_descriptor_topk": (
        f"class-agnostic cosine top-{MEAN_DESC_TOPK}; independent of pHash; "
        "not embedding-top-5 of a CNN. Used only to select SIFT pairs."
    ),
    "sift_vs_taco_crops_and_sources": "exhaustive geometric verification of every query versus every TACO crop and EXIF source",
    "sift_vs_other_galleries": (
        "candidate-based: union of Hamming<=12, Hamming<=16, ZNCC>=0.75, "
        "low-texture ZNCC, and mean-descriptor top-k; not same-class-only"
    ),
    "crop_ncc": (
        "targeted on kept geometry/hash/low-texture pairs, plus pyramid NCC for small "
        "queries (max side <= 400) versus TACO EXIF sources after SIFT miss; "
        "crop NCC is a cue; confirmation requires visual review"
    ),
    "limitations": (
        "Candidate SIFT can miss a transformed copy that is far in Hamming, ZNCC, "
        "and mean-descriptor space simultaneously, except on TACO where SIFT is exhaustive. "
        "Low-texture photographs can yield few keypoints; they are never treated as unique. "
        "Mean-descriptor top-k without a hash/ZNCC/SIFT/low-texture signal is not listed for review."
    ),
}
