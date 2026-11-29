# EXP-011 contaminated / interrupted runs

These directories are **INVALID_FOR_OFFICIAL_RESULTS**. Do not load `best.keras` as a parent, resume training, or report their metrics.

| Run | Path |
|---|---|
| Decoder failure before training batches | `weighted/seed_42_failed_decoder_20261127` |
| Interrupted epoch 3 after two completed epochs; nine Garbage v2 train/val leaks | `weighted/seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27` |

Durable copy with hashes: `results/retraining_2026/audit/exp011_contaminated_interrupted_2026_11_27/`.
