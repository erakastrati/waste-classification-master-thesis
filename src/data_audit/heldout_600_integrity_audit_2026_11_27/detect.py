"""Integrity detection primitives.

Held-out photographs open only when the caller opts in and authorization is active.
Gallery paths never use that opt-in.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from .protocol import (
    CONFIRM_HASH_T,
    CONFIRM_ZNCC,
    HASH_T,
    HELD_OUT_ALWAYS_REFUSE,
    HELD_OUT_MARKERS,
    HELD_OUT_ROOT,
    LOW_KEYPOINT,
    MIN_CROP_CLAIM,
    NCC_MAX_SIDE,
    NCC_PYRAMID_LARGE,
    NCC_PYRAMID_TEMPLATE,
    PROJECT_ROOT,
    REVIEW_GLOBAL,
    REVIEW_TEMPLATE,
    REVIEW_ZNCC,
    SIFT_MAX_DIM,
    SIFT_NFEAT,
    SIFT_STRONG,
    SIFT_WEAK,
    STRONG_GLOBAL,
    STRONG_TEMPLATE,
    TEMPLATE_SCALES,
    held_out_access_permitted,
)

TRANSFORMS = (
    None,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
)
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def guard(path: Path | str, *, allow_authorized_real_test: bool = False) -> Path:
    path = Path(path)
    text = path.as_posix().lower()
    for marker in HELD_OUT_ALWAYS_REFUSE:
        if marker in text:
            raise RuntimeError(f"Refusing held-out path: {path}")
    if HELD_OUT_ROOT in text:
        if allow_authorized_real_test and held_out_access_permitted():
            return path
        raise RuntimeError(f"Refusing held-out path: {path}")
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Refusing held-out path: {path}")
    return path


def sha256_file(path: Path | str, *, allow_authorized_real_test: bool = False) -> str:
    path = guard(path, allow_authorized_real_test=allow_authorized_real_test)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_rgb(
    path: Path | str,
    apply_exif: bool,
    *,
    allow_authorized_real_test: bool = False,
) -> Image.Image:
    path = guard(path, allow_authorized_real_test=allow_authorized_real_test)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
        guard(path, allow_authorized_real_test=allow_authorized_real_test)
    with Image.open(path) as image:
        image.load()
        current = ImageOps.exif_transpose(image) if apply_exif else image
        return current.convert("RGB")


def pixel_sha256(rgb: Image.Image) -> str:
    array = np.asarray(rgb, dtype=np.uint8)
    return hashlib.sha256(array.tobytes() + str(array.shape).encode()).hexdigest()


def pack_bits(bits) -> np.uint64:
    return np.packbits(bits.astype(np.uint8)).view(">u8")[0].astype(np.uint64)


def phash_dhash(gray: Image.Image) -> tuple[np.uint64, np.uint64, np.ndarray]:
    g32 = gray.resize((32, 32), Image.Resampling.LANCZOS, reducing_gap=2.0)
    array = np.asarray(g32, dtype=np.uint8)
    low = dctn(array.astype(np.float64), norm="ortho")[:8, :8].flatten()
    phash = pack_bits(low > np.median(low[1:]))
    g98 = np.asarray(
        gray.resize((9, 8), Image.Resampling.LANCZOS, reducing_gap=2.0),
        dtype=np.float64,
    )
    dhash = pack_bits((g98[:, 1:] > g98[:, :-1]).flatten())
    return np.uint64(phash), np.uint64(dhash), array.reshape(-1)


def dihedral_features(rgb: Image.Image) -> dict:
    gray = rgb.convert("L")
    phashes = np.empty(8, dtype=np.uint64)
    dhashes = np.empty(8, dtype=np.uint64)
    thumbs = np.empty((8, 1024), dtype=np.uint8)
    for index, transform in enumerate(TRANSFORMS):
        view = gray if transform is None else gray.transpose(transform)
        phashes[index], dhashes[index], thumbs[index] = phash_dhash(view)
    return {"phash": phashes, "dhash": dhashes, "thumbs": thumbs}


def hamming_min(left: np.ndarray, right: np.ndarray) -> int:
    xor = np.bitwise_xor(left[:, None], right[None, :])
    xor = np.ascontiguousarray(xor)
    distances = POP8[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1)
    return int(distances.min())


def hamming_vs_gallery(query_8: np.ndarray, gallery_n8: np.ndarray) -> np.ndarray:
    """Minimum Hamming over 8×8 dihedral pairs. query (8,), gallery (N, 8)."""
    xor = np.bitwise_xor(query_8[:, None, None], gallery_n8[None, :, :])
    packed = np.ascontiguousarray(xor)
    dist = POP8[packed.view(np.uint8).reshape(8, gallery_n8.shape[0], 8, 8)].sum(axis=-1)
    return dist.min(axis=(0, 2)).astype(np.int16)


def zncc_vs_gallery(
    query_thumb: np.ndarray,
    gallery_thumbs: np.ndarray,
    batch: int = 1500,
) -> np.ndarray:
    """Identity query thumb versus all gallery dihedral thumbs. (N, 8, 1024) -> (N,).

    Gallery thumbs stay uint8 in RAM. Float conversion is chunked so a 22,100-image
    gallery does not materialize a 700 MB float32 tensor.
    """
    a = query_thumb.astype(np.float32)
    a = a - a.mean()
    norm = float(np.linalg.norm(a)) + 1e-6
    a = a / norm
    n = gallery_thumbs.shape[0]
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch):
        g = gallery_thumbs[start:start + batch].astype(np.float32)
        g = g - g.mean(axis=2, keepdims=True)
        g = g / (np.linalg.norm(g, axis=2, keepdims=True) + 1e-6)
        out[start:start + batch] = (g * a).sum(axis=2).max(axis=1)
    return out


def zncc_thumbs(left: np.ndarray, right: np.ndarray) -> tuple[float, int]:
    a = left[0].astype(np.float64)
    a = a - a.mean()
    denom_a = float(np.dot(a, a))
    best = -1.0
    orient = 0
    for index, thumb in enumerate(right):
        b = thumb.astype(np.float64)
        b = b - b.mean()
        denom = float(np.sqrt(denom_a * np.dot(b, b)))
        score = 0.0 if denom < 1e-6 else float(np.dot(a, b) / denom)
        if score > best:
            best = score
            orient = index
    return best, orient


def hash_band(min_hash: int, zncc: float) -> str:
    if min_hash <= CONFIRM_HASH_T and zncc >= CONFIRM_ZNCC:
        return "confirm_screen"
    if min_hash <= HASH_T and zncc >= REVIEW_ZNCC:
        return "review"
    return "below_review"


def gray_for_sift(rgb: Image.Image) -> np.ndarray:
    import cv2
    array = np.asarray(rgb.convert("L"))
    scale = SIFT_MAX_DIM / max(array.shape)
    if scale < 1:
        array = cv2.resize(
            array,
            (max(1, int(array.shape[1] * scale)), max(1, int(array.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return array


def sift_describe(gray: np.ndarray):
    import cv2
    cv2.setNumThreads(1)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=SIFT_NFEAT).detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), 0
    points = np.float32([point.pt for point in keypoints])
    return points, np.clip(descriptors, 0, 255).astype(np.uint8), len(keypoints)


def sift_inliers(points_q, desc_q, points_g, desc_g) -> int:
    import cv2
    if len(desc_q) < 10 or len(desc_g) < 10:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        desc_q.astype(np.float32), desc_g.astype(np.float32), k=2
    )
    best = {}
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            chosen = pair[0]
            if chosen.trainIdx not in best or chosen.distance < best[chosen.trainIdx].distance:
                best[chosen.trainIdx] = chosen
    good = list(best.values())
    if len(good) < 6:
        return 0
    src = points_q[[item.queryIdx for item in good]]
    dst = points_g[[item.trainIdx for item in good]]
    matrix, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=2000, confidence=0.995,
    )
    if matrix is None or mask is None:
        return 0
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not (0.15 < scale < 6.0):
        return 0
    keep = mask.ravel().astype(bool)
    return int(len(np.unique(np.round(src[keep]).astype(int), axis=0)))


def sift_best(rgb_query: Image.Image, rgb_gallery: Image.Image) -> dict:
    gray_q = gray_for_sift(rgb_query)
    gray_g = gray_for_sift(rgb_gallery)
    pq, dq, nq = sift_describe(gray_q)
    pg, dg, ng = sift_describe(gray_g)
    flipped = np.ascontiguousarray(gray_q[:, ::-1])
    pqf, dqf, _ = sift_describe(flipped)
    score = max(sift_inliers(pq, dq, pg, dg), sift_inliers(pqf, dqf, pg, dg))
    low_texture = nq < LOW_KEYPOINT or ng < LOW_KEYPOINT
    if score >= SIFT_STRONG:
        band = "strong"
    elif score >= SIFT_WEAK:
        band = "weak"
    else:
        band = "below"
    return {
        "sift_inliers": score,
        "query_keypoints": nq,
        "gallery_keypoints": ng,
        "low_texture": low_texture,
        "sift_band": band,
        "low_texture_not_unique": low_texture,
    }


def _downscale_gray(array: np.ndarray, max_side: int) -> np.ndarray:
    import cv2
    scale = max_side / max(array.shape)
    if scale >= 1:
        return array
    return cv2.resize(
        array,
        (max(8, int(array.shape[1] * scale)), max(8, int(array.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def global_zncc_resized(left: np.ndarray, right: np.ndarray, side: int = 48) -> float:
    import cv2
    a = cv2.resize(left, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    b = cv2.resize(right, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def pyramid_ncc(small: np.ndarray, large: np.ndarray) -> float:
    """Find a smaller photograph inside a larger one across template sizes.

    Independent 512-px SIFT windows can shrink a crop to a few pixels. Several
    template sizes are required; a single size is not fitted to one file.
    Not a confirmation by itself.
    """
    import cv2
    if min(small.shape) < 8 or min(large.shape) < 8:
        return -1.0
    img0 = _downscale_gray(large, NCC_PYRAMID_LARGE)
    peak = -1.0
    for templ_side in (32, 48, 64):
        templ = _downscale_gray(small, templ_side)
        if min(templ.shape) < 12:
            continue
        img = img0
        for _ in range(4):
            if img.shape[0] < templ.shape[0] or img.shape[1] < templ.shape[1]:
                break
            score = cv2.matchTemplate(img, templ, cv2.TM_CCOEFF_NORMED)
            peak = max(peak, float(score.max()))
            img = cv2.resize(
                img,
                (max(1, img.shape[1] // 2), max(1, img.shape[0] // 2)),
                interpolation=cv2.INTER_AREA,
            )
    return peak


def multi_scale_ncc(query: Image.Image, gallery: Image.Image) -> dict:
    """Template matching and global ZNCC. Not a confirmation by itself."""
    q = np.asarray(query.convert("L"), dtype=np.float32)
    g = np.asarray(gallery.convert("L"), dtype=np.float32)
    q128 = _downscale_gray(q, NCC_MAX_SIDE)
    g128 = _downscale_gray(g, NCC_MAX_SIDE)
    global48 = global_zncc_resized(q128, g128, 48)
    global32 = global_zncc_resized(q128, g128, 32)
    peak = max(_template_scales(g128, q128), _template_scales(q128, g128))
    q_area = float(q.shape[0] * q.shape[1])
    g_area = float(g.shape[0] * g.shape[1])
    ratio = min(q_area, g_area) / max(q_area, g_area)
    if ratio < 0.25:
        if q_area <= g_area:
            peak = max(peak, pyramid_ncc(q, g))
        else:
            peak = max(peak, pyramid_ncc(g, q))
    return {
        "global48": global48,
        "global32": global32,
        "template": peak,
        "size_ratio": ratio,
    }


def _template_scales(large: np.ndarray, small: np.ndarray) -> float:
    import cv2
    peak = -1.0
    if min(large.shape) < 16 or min(small.shape) < 8:
        return peak
    for scale in TEMPLATE_SCALES:
        height = max(8, int(round(large.shape[0] * scale)))
        width = max(8, int(round(large.shape[1] * scale)))
        ratio = small.shape[1] / max(small.shape[0], 1)
        if width / max(height, 1) > ratio:
            width = max(8, int(round(height * ratio)))
        else:
            height = max(8, int(round(width / max(ratio, 1e-6))))
        if height >= large.shape[0] or width >= large.shape[1]:
            continue
        templ = cv2.resize(small, (width, height), interpolation=cv2.INTER_AREA)
        if templ.shape[0] < 8 or templ.shape[1] < 8:
            continue
        score = cv2.matchTemplate(large, templ, cv2.TM_CCOEFF_NORMED)
        peak = max(peak, float(score.max()))
    return peak


def crop_ncc(query: Image.Image, gallery: Image.Image) -> float:
    return float(multi_scale_ncc(query, gallery)["template"])


def compare_images(query_rgb: Image.Image, gallery_rgb: Image.Image) -> dict:
    qf = dihedral_features(query_rgb)
    gf = dihedral_features(gallery_rgb)
    phash = hamming_min(qf["phash"], gf["phash"])
    dhash = hamming_min(qf["dhash"], gf["dhash"])
    min_hash = min(phash, dhash)
    zncc, orient = zncc_thumbs(qf["thumbs"], gf["thumbs"])
    geometry = sift_best(query_rgb, gallery_rgb)
    ncc = multi_scale_ncc(query_rgb, gallery_rgb)
    hash_hit = hash_band(min_hash, zncc)
    query_pix = pixel_sha256(query_rgb)
    gallery_pix = pixel_sha256(gallery_rgb)
    crop = ncc["template"]
    crop_cue = crop >= MIN_CROP_CLAIM
    crop_geom = crop >= STRONG_TEMPLATE
    low = geometry["low_texture"]
    found_low_texture = low and (
        ncc["global48"] >= REVIEW_GLOBAL or ncc["template"] >= REVIEW_TEMPLATE
    )
    found_by_hash = hash_hit in {"confirm_screen", "review"}
    found_by_sift = geometry["sift_band"] in {"strong", "weak"}
    found_without_hash_gate = found_by_sift or crop_geom or found_low_texture
    pixel_equal = query_pix == gallery_pix
    return {
        "file_sha_equal": False,
        "pixel_sha_equal": pixel_equal,
        "min_hash": min_hash,
        "phash": phash,
        "dhash": dhash,
        "zncc": zncc,
        "zncc_orient": orient,
        "hash_band": hash_hit,
        "crop_ncc": crop,
        "crop_hit": crop_cue,
        "crop_geom": crop_geom,
        "global48": ncc["global48"],
        "found_low_texture": found_low_texture,
        **geometry,
        "found_by_hash": found_by_hash,
        "found_by_sift": found_by_sift,
        "found_by_crop": crop_geom,
        "found_without_hash_gate": found_without_hash_gate,
        "found_by_any": found_by_hash or found_without_hash_gate or pixel_equal,
    }


def describe_path(relative: str, apply_exif: bool) -> dict:
    rgb = open_rgb(relative, apply_exif)
    features = dihedral_features(rgb)
    gray = gray_for_sift(rgb)
    _, _, nfeat = sift_describe(gray)
    return {
        "path": relative,
        "apply_exif": apply_exif,
        "file_sha256": sha256_file(PROJECT_ROOT / relative),
        "pixel_sha256": pixel_sha256(rgb),
        "width": rgb.size[0],
        "height": rgb.size[1],
        "features": features,
        "rgb": rgb,
        "keypoints": nfeat,
        "low_texture": nfeat < LOW_KEYPOINT,
    }
