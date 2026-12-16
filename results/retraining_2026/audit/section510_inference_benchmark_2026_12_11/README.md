# Section 5.10 Controlled CPU Inference Benchmark (2026-12-11)

## Benchmark Conditions
- **Timestamp (UTC):** `2026-12-11T14:19:44Z`
- **CPU:** `Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz` (physical cores: `6`, logical cores: `12`)
- **Platform:** `macOS-15.7.9-x86_64-i386-64bit`
- **Software:** Python `3.9.21`, TensorFlow `2.16.2`, Keras `3.10.0`, NumPy `1.26.4`
- **Devices:** `['CPU:/physical_device:CPU:0']` (`CUDA_VISIBLE_DEVICES=""`)
- **Input resolution:** `224 x 224 x 3`
- **Batch size:** `1` (single-view models), `5` (EXP-011 + 5-view TTA, one image as 5 views)
- **Warm-up calls:** `20` per configuration and mode
- **Timed repetitions:** `100` per configuration and mode (20 full cycles over 5 fixed TrashNet training images)
- **Timer:** `time.perf_counter()`, stopped only after `.numpy()` output materialization
- **Mode A (forward pass only):** `model(batch, training=False).numpy()` on pre-built preprocessed batch
- **Mode B (preprocessing + inference):** in-memory decoded RGB → bilinear resize / family `preprocess_input` (or locked 5-view TTA crop/flip/resize) → `model(..., training=False).numpy()` → probability normalization / 5-view averaging
- **Held-out 600-image Real World Dataset accessed:** `False`
- **Checkpoint SHA-256 unchanged before/after:** `True`

## Five Fixed TrashNet Training-Manifest Images

| # | Class | Manifest Path | Decoded Shape | File SHA-256 (prefix) |
| ---: | --- | --- | --- | --- |
| 1 | cardboard | `data/trashNet-dataset/cardboard/cardboard1.jpg` | `(384, 512, 3)` | `9573fd98a5aca2ab…` |
| 2 | glass | `data/trashNet-dataset/glass/glass1.jpg` | `(384, 512, 3)` | `084511aff76ddb26…` |
| 3 | metal | `data/trashNet-dataset/metal/metal1.jpg` | `(384, 512, 3)` | `c9e3856e65f887bd…` |
| 4 | paper | `data/trashNet-dataset/paper/paper1.jpg` | `(384, 512, 3)` | `25063c2320fd0fff…` |
| 5 | plastic | `data/trashNet-dataset/plastic/plastic1.jpg` | `(384, 512, 3)` | `5a81a13c442580a6…` |

## Summary Results (ms/image)

| Model | Total Params | Trainable | Non-Trainable | Size (MB, decimal) | Mode A Mean ± SD (ms) | Mode A Median [IQR] (ms) | Mode A p95 (ms) | Mode B Mean ± SD (ms) | Mode B Median [IQR] (ms) | Mode B p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-001 (Baseline CNN, seed 42) | 110,534 | 110,534 | 0 | 1.37 | 23.81 ± 1.41 | 23.43 [1.80] | 26.83 | 30.13 ± 13.00 | 27.55 [1.57] | 43.96 |
| EXP-002 (MobileNetV2, seed 42) | 2,422,726 | 164,742 | 2,257,984 | 11.60 | 244.08 ± 67.31 | 224.18 [55.57] | 395.23 | 198.53 ± 21.43 | 191.70 [9.63] | 226.67 |
| EXP-003 (EfficientNetB0, seed 42) | 4,214,313 | 1,648,102 | 2,566,211 | 30.90 | 333.85 ± 26.51 | 326.95 [15.84] | 386.36 | 429.64 ± 91.13 | 414.53 [122.98] | 585.83 |
| EXP-011 (Final EfficientNetB0, seed 42) | 4,214,313 | 164,742 | 4,049,571 | 19.03 | 369.55 ± 64.05 | 354.73 [39.12] | 487.83 | 345.31 ± 65.52 | 325.00 [18.84] | 426.73 |
| EXP-011 + 5-view TTA (seed 42) | 4,214,313 | 164,742 | 4,049,571 | 19.03 | 876.12 ± 223.90 | 800.21 [331.80] | 1300.37 | 1520.04 ± 602.54 | 1360.95 [551.00] | 2575.48 |
