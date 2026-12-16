"""Controlled CPU inference benchmark for Thesis Section 5.10.

Read-only with respect to checkpoints, datasets, and historical results.
Benchmarks exclusively the four accepted checkpoints (EXP-001, EXP-002,
EXP-003 seed 42; EXP-011 seed 42) and the locked EXP-011 five-view TTA
configuration on five fixed TrashNet training-manifest images.

Does not train, modify checkpoints, or access the 600-image Real World Dataset.

Run from repository root:
    ./venv/bin/python -m src.evaluation.benchmark_accepted_section510
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# Enforce CPU-only execution before TensorFlow import.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import h5py
import numpy as np
import tensorflow as tf
import keras

from src.final_evaluation_real_world_2026_11_27.preprocess import (
    apply_family,
    resize_bilinear,
)
from src.inference.wasteai_exp011 import (
    aggregate_views,
    decode_rgb,
    five_view_batch,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/manifests/"
    / "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)
VAL_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/manifests/"
    / "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/section510_inference_benchmark_2026_12_11"
)

FORBIDDEN_MARKERS = ("real_test_dataset", "historical_78", "old_real_test_dataset")
IMAGE_SIZE = (224, 224)
N_IMAGES = 5
N_WARMUP = 20
N_RUNS = 100
TARGET_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic")

ACCEPTED_CONFIGS = (
    {
        "config_id": "EXP-001-seed42",
        "display_name": "EXP-001 (Baseline CNN, seed 42)",
        "family": "cnn",
        "mode_type": "single_view",
        "batch_size": 1,
        "checkpoint_rel": "experiments/EXP-001/runs/seed_42_freeze_2026_11_21/model.keras",
        "expected_sha256": "18b9b0a0141fc8ae9b347f245be1c6ba5d995cf71b7700b16e6c592e8d0fd55c",
    },
    {
        "config_id": "EXP-002-seed42",
        "display_name": "EXP-002 (MobileNetV2, seed 42)",
        "family": "mobilenet",
        "mode_type": "single_view",
        "batch_size": 1,
        "checkpoint_rel": "experiments/EXP-002/runs/seed_42_freeze_2026_11_21/best.keras",
        "expected_sha256": "0110b66184eca1c3098d96d86ed01b015b3b98431acb6fc3863b96cb2e407032",
    },
    {
        "config_id": "EXP-003-seed42",
        "display_name": "EXP-003 (EfficientNetB0, seed 42)",
        "family": "efficientnet",
        "mode_type": "single_view",
        "batch_size": 1,
        "checkpoint_rel": "experiments/EXP-003/runs/seed_42_freeze_2026_11_21/published.keras",
        "expected_sha256": "94336e6f1d5f4b7347a8dffcfa05d68579b8f531e5f3474df7d917444d9df3e7",
    },
    {
        "config_id": "EXP-011-seed42",
        "display_name": "EXP-011 (Final EfficientNetB0, seed 42)",
        "family": "efficientnet",
        "mode_type": "single_view",
        "batch_size": 1,
        "checkpoint_rel": "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras",
        "expected_sha256": "cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2",
    },
    {
        "config_id": "EXP-011-seed42-tta",
        "display_name": "EXP-011 + 5-view TTA (seed 42)",
        "family": "efficientnet",
        "mode_type": "five_view_tta",
        "batch_size": 5,
        "checkpoint_rel": "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras",
        "expected_sha256": "cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_not_forbidden(path_str: str) -> None:
    lower = path_str.lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in lower:
            raise RuntimeError(f"Refusing forbidden path: {path_str}")


def select_five_training_images() -> list[dict]:
    """Deterministically pick 1st image per class (5 classes) from frozen train.txt."""
    train_lines = [
        line.strip()
        for line in TRAIN_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_set = {
        line.strip()
        for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    selected = []
    for cls in TARGET_CLASSES:
        prefix = f"data/trashNet-dataset/{cls}/"
        matches = [p for p in train_lines if p.startswith(prefix)]
        if not matches:
            raise RuntimeError(f"No training manifest image found for class {cls}")
        rel = matches[0]
        assert_not_forbidden(rel)
        if rel in val_set:
            raise RuntimeError(f"Selected image unexpectedly in val.txt: {rel}")
        abs_path = (PROJECT_ROOT / rel).resolve()
        if not abs_path.is_file():
            raise RuntimeError(f"Selected image missing on disk: {abs_path}")
        raw_bytes = abs_path.read_bytes()
        rgb = decode_rgb(raw_bytes)
        selected.append(
            {
                "class_name": cls,
                "relative_path": rel,
                "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "file_bytes": len(raw_bytes),
                "decoded_shape": list(rgb.shape),
                "rgb": rgb,
            }
        )
    if len(selected) != N_IMAGES:
        raise RuntimeError(f"Expected {N_IMAGES} images, got {len(selected)}")
    return selected


def inspect_checkpoint_archive(path: Path) -> dict:
    size_bytes = path.stat().st_size
    with zipfile.ZipFile(path, "r") as zf:
        cfg = json.loads(zf.read("config.json").decode("utf-8"))
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        compile_cfg = cfg.get("compile_config")
        opt_name = None
        if isinstance(compile_cfg, dict):
            opt = compile_cfg.get("optimizer")
            opt_name = opt.get("class_name") if isinstance(opt, dict) else opt
        with zf.open("model.weights.h5") as hf:
            with h5py.File(hf, "r") as h5:
                opt_present = "optimizer" in h5
                stats = {"datasets": 0, "elements": 0, "raw_bytes": 0}
                if opt_present:
                    def visit(_name, obj):
                        if isinstance(obj, h5py.Dataset):
                            stats["datasets"] += 1
                            stats["elements"] += int(np.prod(obj.shape))
                            stats["raw_bytes"] += int(obj.size * obj.dtype.itemsize)
                    h5["optimizer"].visititems(visit)
    return {
        "size_bytes": size_bytes,
        "size_mb_decimal": size_bytes / 1_000_000.0,
        "size_mib_binary": size_bytes / (1024.0 * 1024.0),
        "keras_metadata": meta,
        "optimizer_included": bool(opt_present),
        "optimizer_class": opt_name,
        "optimizer_h5_datasets": stats["datasets"],
        "optimizer_h5_elements": stats["elements"],
        "optimizer_h5_raw_bytes": stats["raw_bytes"],
    }


def collect_environment() -> dict:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unavailable"

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_brand_string": _sysctl("machdep.cpu.brand_string"),
        "physical_cores": _sysctl("hw.physicalcpu"),
        "logical_cores": _sysctl("hw.logicalcpu"),
        "ram_bytes": _sysctl("hw.memsize"),
        "numpy": np.__version__,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "h5py": h5py.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "tensorflow_visible_devices": [
            f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()
        ],
        "tf_intra_op_parallelism_threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "tf_inter_op_parallelism_threads": tf.config.threading.get_inter_op_parallelism_threads(),
    }


def summarize_latencies(times_ms: list[float]) -> dict:
    arr = np.asarray(times_ms, dtype=np.float64)
    q25, median, q75, p95 = np.percentile(arr, [25, 50, 75, 95])
    return {
        "n_runs": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "sample_sd_ms": float(np.std(arr, ddof=1)),
        "median_ms": float(median),
        "q25_ms": float(q25),
        "q75_ms": float(q75),
        "iqr_ms": float(q75 - q25),
        "p95_ms": float(p95),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def preprocess_single_view(rgb: np.ndarray, family: str) -> np.ndarray:
    tensor = tf.convert_to_tensor(rgb)
    resized = resize_bilinear(tensor)
    prepped = apply_family(resized, family).numpy()
    return np.expand_dims(prepped, axis=0)


def infer_single_view_mode_b(model, rgb: np.ndarray, family: str) -> np.ndarray:
    batch = preprocess_single_view(rgb, family)
    out = model(batch, training=False)
    probs = np.asarray(out.numpy(), dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs[0]


def verify_all_checkpoints(stage: str) -> dict[str, str]:
    verified = {}
    seen = set()
    for cfg in ACCEPTED_CONFIGS:
        rel = cfg["checkpoint_rel"]
        if rel in seen:
            continue
        seen.add(rel)
        abs_path = PROJECT_ROOT / rel
        if not abs_path.is_file():
            raise RuntimeError(f"[{stage}] Missing checkpoint: {abs_path}")
        actual = sha256_file(abs_path)
        if actual != cfg["expected_sha256"]:
            raise RuntimeError(
                f"[{stage}] SHA-256 mismatch for {rel}: "
                f"expected {cfg['expected_sha256']}, got {actual}"
            )
        verified[rel] = actual
    return verified


def benchmark_config(cfg: dict, images: list[dict]) -> tuple[dict, list[dict]]:
    ckpt_path = PROJECT_ROOT / cfg["checkpoint_rel"]
    archive_info = inspect_checkpoint_archive(ckpt_path)

    model = keras.models.load_model(ckpt_path, compile=False)
    assert tuple(model.input_shape[1:]) == (*IMAGE_SIZE, 3), model.input_shape
    assert int(model.output_shape[-1]) == 6, model.output_shape

    total_params = int(model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable_params = int(
        sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    )
    assert total_params == trainable_params + non_trainable_params

    # Pre-build exact input batches for Mode A (forward pass only).
    if cfg["mode_type"] == "single_view":
        mode_a_batches = [
            preprocess_single_view(item["rgb"], cfg["family"]) for item in images
        ]
    elif cfg["mode_type"] == "five_view_tta":
        mode_a_batches = [five_view_batch(item["rgb"]) for item in images]
    else:
        raise ValueError(f"Unknown mode_type {cfg['mode_type']}")

    per_run_rows = []

    # ---- Mode A: forward pass only ----
    for i in range(N_WARMUP):
        out = model(mode_a_batches[i % N_IMAGES], training=False)
        arr = np.asarray(out.numpy(), dtype=np.float64)
        assert np.isfinite(arr).all()

    mode_a_times = []
    for i in range(N_RUNS):
        img_idx = i % N_IMAGES
        batch = mode_a_batches[img_idx]
        t0 = time.perf_counter()
        out = model(batch, training=False)
        arr = np.asarray(out.numpy(), dtype=np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert arr.shape == (cfg["batch_size"], 6) and np.isfinite(arr).all()
        mode_a_times.append(elapsed_ms)
        per_run_rows.append(
            {
                "config_id": cfg["config_id"],
                "benchmark_mode": "mode_a_forward_only",
                "run_index": i,
                "image_index": img_idx,
                "image_path": images[img_idx]["relative_path"],
                "latency_ms": elapsed_ms,
            }
        )

    # ---- Mode B: preprocessing + inference (+ TTA aggregation) ----
    def run_mode_b(rgb: np.ndarray) -> np.ndarray:
        if cfg["mode_type"] == "single_view":
            return infer_single_view_mode_b(model, rgb, cfg["family"])
        views = five_view_batch(rgb)
        return aggregate_views(model, views)

    for i in range(N_WARMUP):
        probs = run_mode_b(images[i % N_IMAGES]["rgb"])
        assert probs.shape == (6,) and np.isfinite(probs).all()

    mode_b_times = []
    for i in range(N_RUNS):
        img_idx = i % N_IMAGES
        rgb = images[img_idx]["rgb"]
        t0 = time.perf_counter()
        probs = run_mode_b(rgb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert probs.shape == (6,) and np.isfinite(probs).all()
        mode_b_times.append(elapsed_ms)
        per_run_rows.append(
            {
                "config_id": cfg["config_id"],
                "benchmark_mode": "mode_b_preprocess_and_inference",
                "run_index": i,
                "image_index": img_idx,
                "image_path": images[img_idx]["relative_path"],
                "latency_ms": elapsed_ms,
            }
        )

    del model
    keras.backend.clear_session()
    gc.collect()

    result = {
        "config_id": cfg["config_id"],
        "display_name": cfg["display_name"],
        "family": cfg["family"],
        "mode_type": cfg["mode_type"],
        "batch_size": cfg["batch_size"],
        "checkpoint_rel": cfg["checkpoint_rel"],
        "checkpoint_sha256": cfg["expected_sha256"],
        "params": {
            "total": total_params,
            "trainable": trainable_params,
            "non_trainable": non_trainable_params,
            "raw_fp32_weights_mb_decimal": (total_params * 4) / 1_000_000.0,
        },
        "checkpoint_file": archive_info,
        "mode_a_forward_only": summarize_latencies(mode_a_times),
        "mode_b_preprocess_and_inference": summarize_latencies(mode_b_times),
    }
    return result, per_run_rows


def write_readme(
    out_dir: Path,
    env: dict,
    images: list[dict],
    results: list[dict],
    sha_before: dict[str, str],
    sha_after: dict[str, str],
) -> None:
    lines = [
        "# Section 5.10 Controlled CPU Inference Benchmark (2026-12-11)",
        "",
        "## Benchmark Conditions",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"- **CPU:** `{env['cpu_brand_string']}` (physical cores: `{env['physical_cores']}`, logical cores: `{env['logical_cores']}`)",
        f"- **Platform:** `{env['platform']}`",
        f"- **Software:** Python `{sys.version.split()[0]}`, TensorFlow `{env['tensorflow']}`, Keras `{env['keras']}`, NumPy `{env['numpy']}`",
        f"- **Devices:** `{env['tensorflow_visible_devices']}` (`CUDA_VISIBLE_DEVICES=\"\"`)",
        f"- **Input resolution:** `{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} x 3`",
        f"- **Batch size:** `1` (single-view models), `5` (EXP-011 + 5-view TTA, one image as 5 views)",
        f"- **Warm-up calls:** `{N_WARMUP}` per configuration and mode",
        f"- **Timed repetitions:** `{N_RUNS}` per configuration and mode (20 full cycles over 5 fixed TrashNet training images)",
        "- **Timer:** `time.perf_counter()`, stopped only after `.numpy()` output materialization",
        "- **Mode A (forward pass only):** `model(batch, training=False).numpy()` on pre-built preprocessed batch",
        "- **Mode B (preprocessing + inference):** in-memory decoded RGB → bilinear resize / family `preprocess_input` (or locked 5-view TTA crop/flip/resize) → `model(..., training=False).numpy()` → probability normalization / 5-view averaging",
        "- **Held-out 600-image Real World Dataset accessed:** `False`",
        f"- **Checkpoint SHA-256 unchanged before/after:** `{sha_before == sha_after}`",
        "",
        "## Five Fixed TrashNet Training-Manifest Images",
        "",
        "| # | Class | Manifest Path | Decoded Shape | File SHA-256 (prefix) |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for idx, item in enumerate(images, start=1):
        lines.append(
            f"| {idx} | {item['class_name']} | `{item['relative_path']}` | "
            f"`{tuple(item['decoded_shape'])}` | `{item['file_sha256'][:16]}…` |"
        )

    lines.extend(
        [
            "",
            "## Summary Results (ms/image)",
            "",
            "| Model | Total Params | Trainable | Non-Trainable | Size (MB, decimal) | Mode A Mean ± SD (ms) | Mode A Median [IQR] (ms) | Mode A p95 (ms) | Mode B Mean ± SD (ms) | Mode B Median [IQR] (ms) | Mode B p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results:
        a = r["mode_a_forward_only"]
        b = r["mode_b_preprocess_and_inference"]
        p = r["params"]
        f = r["checkpoint_file"]
        lines.append(
            f"| {r['display_name']} | {p['total']:,} | {p['trainable']:,} | {p['non_trainable']:,} | "
            f"{f['size_mb_decimal']:.2f} | "
            f"{a['mean_ms']:.2f} ± {a['sample_sd_ms']:.2f} | {a['median_ms']:.2f} [{a['iqr_ms']:.2f}] | {a['p95_ms']:.2f} | "
            f"{b['mean_ms']:.2f} ± {b['sample_sd_ms']:.2f} | {b['median_ms']:.2f} [{b['iqr_ms']:.2f}] | {b['p95_ms']:.2f} |"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if (OUTPUT_DIR / "benchmark_results.json").exists():
        raise SystemExit(
            f"STOP: {OUTPUT_DIR / 'benchmark_results.json'} already exists; refusing to overwrite."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sha_before = verify_all_checkpoints("PRE")
    env = collect_environment()
    images = select_five_training_images()

    results = []
    all_per_run = []
    for cfg in ACCEPTED_CONFIGS:
        print(f"Benchmarking {cfg['config_id']} ...", flush=True)
        res, rows = benchmark_config(cfg, images)
        results.append(res)
        all_per_run.extend(rows)
        a = res["mode_a_forward_only"]
        b = res["mode_b_preprocess_and_inference"]
        print(
            f"  Mode A: mean={a['mean_ms']:.2f} sd={a['sample_sd_ms']:.2f} "
            f"median={a['median_ms']:.2f} iqr={a['iqr_ms']:.2f} p95={a['p95_ms']:.2f} ms",
            flush=True,
        )
        print(
            f"  Mode B: mean={b['mean_ms']:.2f} sd={b['sample_sd_ms']:.2f} "
            f"median={b['median_ms']:.2f} iqr={b['iqr_ms']:.2f} p95={b['p95_ms']:.2f} ms",
            flush=True,
        )

    sha_after = verify_all_checkpoints("POST")
    if sha_before != sha_after:
        raise RuntimeError("Checkpoint SHA-256 changed during benchmarking!")

    # Save environment.json
    (OUTPUT_DIR / "environment.json").write_text(
        json.dumps(env, indent=2) + "\n", encoding="utf-8"
    )

    # Save benchmark_results.json
    payload = {
        "protocol": {
            "section": "5.10",
            "train_manifest": str(TRAIN_MANIFEST.relative_to(PROJECT_ROOT)),
            "held_out_600_accessed": False,
            "image_size": list(IMAGE_SIZE),
            "n_images": N_IMAGES,
            "n_warmup": N_WARMUP,
            "n_runs": N_RUNS,
            "sd_ddof": 1,
            "timer": "time.perf_counter",
            "materialization": "output.numpy() inside timed region",
            "mode_a_definition": "Forward pass only: model(preprocessed_batch, training=False).numpy()",
            "mode_b_definition": (
                "Preprocessing + inference from in-memory decoded RGB uint8 array: "
                "bilinear resize + family preprocess_input (or locked 5-view TTA) + "
                "model(..., training=False).numpy() + probability normalization / 5-view averaging"
            ),
        },
        "environment": env,
        "fixed_images": [
            {k: v for k, v in item.items() if k != "rgb"} for item in images
        ],
        "checkpoint_sha256_before": sha_before,
        "checkpoint_sha256_after": sha_after,
        "checkpoint_sha256_verified_unchanged": sha_before == sha_after,
        "results": results,
    }
    (OUTPUT_DIR / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    # Save benchmark_summary.csv
    summary_fields = [
        "config_id",
        "display_name",
        "checkpoint_rel",
        "checkpoint_sha256",
        "batch_size",
        "total_params",
        "trainable_params",
        "non_trainable_params",
        "size_bytes",
        "size_mb_decimal",
        "size_mib_binary",
        "raw_fp32_weights_mb_decimal",
        "optimizer_included",
        "mode_a_mean_ms",
        "mode_a_sample_sd_ms",
        "mode_a_median_ms",
        "mode_a_iqr_ms",
        "mode_a_p95_ms",
        "mode_a_min_ms",
        "mode_a_max_ms",
        "mode_b_mean_ms",
        "mode_b_sample_sd_ms",
        "mode_b_median_ms",
        "mode_b_iqr_ms",
        "mode_b_p95_ms",
        "mode_b_min_ms",
        "mode_b_max_ms",
    ]
    with (OUTPUT_DIR / "benchmark_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for r in results:
            a = r["mode_a_forward_only"]
            b = r["mode_b_preprocess_and_inference"]
            p = r["params"]
            f = r["checkpoint_file"]
            writer.writerow(
                {
                    "config_id": r["config_id"],
                    "display_name": r["display_name"],
                    "checkpoint_rel": r["checkpoint_rel"],
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "batch_size": r["batch_size"],
                    "total_params": p["total"],
                    "trainable_params": p["trainable"],
                    "non_trainable_params": p["non_trainable"],
                    "size_bytes": f["size_bytes"],
                    "size_mb_decimal": f"{f['size_mb_decimal']:.6f}",
                    "size_mib_binary": f"{f['size_mib_binary']:.6f}",
                    "raw_fp32_weights_mb_decimal": f"{p['raw_fp32_weights_mb_decimal']:.6f}",
                    "optimizer_included": f["optimizer_included"],
                    "mode_a_mean_ms": f"{a['mean_ms']:.6f}",
                    "mode_a_sample_sd_ms": f"{a['sample_sd_ms']:.6f}",
                    "mode_a_median_ms": f"{a['median_ms']:.6f}",
                    "mode_a_iqr_ms": f"{a['iqr_ms']:.6f}",
                    "mode_a_p95_ms": f"{a['p95_ms']:.6f}",
                    "mode_a_min_ms": f"{a['min_ms']:.6f}",
                    "mode_a_max_ms": f"{a['max_ms']:.6f}",
                    "mode_b_mean_ms": f"{b['mean_ms']:.6f}",
                    "mode_b_sample_sd_ms": f"{b['sample_sd_ms']:.6f}",
                    "mode_b_median_ms": f"{b['median_ms']:.6f}",
                    "mode_b_iqr_ms": f"{b['iqr_ms']:.6f}",
                    "mode_b_p95_ms": f"{b['p95_ms']:.6f}",
                    "mode_b_min_ms": f"{b['min_ms']:.6f}",
                    "mode_b_max_ms": f"{b['max_ms']:.6f}",
                }
            )

    # Save per_run_latencies_ms.csv
    with (OUTPUT_DIR / "per_run_latencies_ms.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "config_id",
                "benchmark_mode",
                "run_index",
                "image_index",
                "image_path",
                "latency_ms",
            ],
        )
        writer.writeheader()
        for row in all_per_run:
            writer.writerow(row)

    write_readme(OUTPUT_DIR, env, images, results, sha_before, sha_after)
    print(f"\nSaved all benchmark artifacts to {OUTPUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
