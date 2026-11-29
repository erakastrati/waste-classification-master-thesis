# EXP-012 historical hyperparameter study — limitations

EXP-012 is retained as a completed historical study. It is **not** retrained. It is **not** scored on the Real World Dataset. It is **not** comparable to the frozen 492-image EXP-001–004 records.

## Model and protocol

- Architecture: EfficientNetB0, ImageNet initialization, backbone frozen, no phase-2 unfreeze, no augmentation.
- Head: freshly initialized Dense 128 + Dense 6 after the training-seed reset.
- Optimizer: Adam; loss sparse categorical crossentropy.
- Maximum epochs: 15.
- EarlyStopping: `val_accuracy`, patience 5, restore best weights.
- Selection: first epoch whose `val_accuracy` is strictly greater than every earlier epoch.
- Training seed: 42.
- Split: **2,022 train / 505 validation** (`results/seed_study/manifest`). This is not the frozen 2,016/492 split.

## Completed configurations

| ID | LR | Batch | Best epoch | Stop | Correct / 505 | Checkpoint SHA-256 |
|---|---:|---:|---:|---|---:|---|
| lr1e-3_bs16 | 1e-3 | 16 | 8 | early stopping | 455 | `6cb46127aa6c23fa0582d39ec384cf4a8f5d8e909a235018da0ddab23f66267e` |
| lr1e-3_bs32 | 1e-3 | 32 | 6 | early stopping | 457 | `2569a40e7a902d13f65b43e7362a052e090d70942eb567243e9dc58e1754c661` |
| lr1e-3_bs64 | 1e-3 | 64 | 15 | early stopping | 456 | `72b5e94f1cf43131db50d90b9de37c3f42d148e1a25bfbaf99645e1b40912c97` |
| lr1e-4_bs32 | 1e-4 | 32 | 12 | early stopping | 445 | `a3a4fd01490b7d23a8d8c8673e880c729e5430d51db72392ea3b8f635921a4d1` |
| lr1e-5_bs32 | 1e-5 | 32 | 15 | 15-epoch cap | 353 | `e88a76de78247963a7330be79155dcbb267227249058f40648d96294ed9cfa8e` |
| lr1e-6_bs32 | 1e-6 | 32 | 15 | 15-epoch cap | 139 | `87916ce2eb901db78cd39c4cd1e9869a0a36be077542744e1958f11533078afd` |

Artifacts: `results/exp012_comment15/full_runs/<id>/`. Each run has `config.json`, `history.json`, `COMPLETE.json`, and `best.keras`. There is no `val_predictions.csv` and no 492-image evaluation.

## Comment 15

- (a) The model is EfficientNetB0 with a frozen backbone (phase-1 style), not the two-phase EXP-003 protocol. Epochs are in the table.
- (b) The same-LR=1e-3 batch-size arm (16/32/64) is the comparison the comment allowed as an alternative to a 3×3 grid. The 3×3 grid is not filled.
- (c) EarlyStopping was used; `COMPLETE.json` records the stop reason and best epoch; `history.json` is the epoch analysis source.

## What must not be claimed

- Direct comparability with freeze EXP-003 three-seed 492-image mean accuracy 90.58% ± 0.62%.
- That 457/505 is a current validation cell for Table 19.
- That any EXP-012 checkpoint is a Real World Dataset model or a parent of EXP-005–011.
- That `selected_single_checkpoint` exists; it is null. This is a six-configuration study, not one selected model.
