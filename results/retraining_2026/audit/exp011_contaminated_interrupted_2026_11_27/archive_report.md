# EXP-011 contaminated interrupted run — archive

Status: **INVALID_FOR_OFFICIAL_RESULTS**. Checkpoint reuse: **PROHIBITED**. Training: **not authorized**. The 600-image set was not opened.

This directory is a durable copy. Historical manifests, preflight files, and the renamed experiment folder were not overwritten.

## Process

The EXP-011 job was stopped with Ctrl+C during epoch 3 (exit 130, `KeyboardInterrupt` in `model.fit`). No Python EXP-011 process remained afterward. `status.json` records `state=failed`, `stage=training`, and an empty `error` string because `str(KeyboardInterrupt())` is empty.

| Event | Record |
|---|---|
| Start (local) | 2026-11-27 10:55:12 CET |
| Epoch 1 | completed; `val_accuracy` 0.89431; `best.keras` written |
| Epoch 2 | completed; `val_accuracy` 0.8882; checkpoint not replaced |
| Epoch 3 | started, not completed |
| Interrupt (local) | 2026-11-27 11:27:10 CET |
| Epochs completed | 2 |
| Best checkpoint | epoch 1, `val_accuracy` 0.89431 |
| `history.json` | not written |

## Reason for interruption

Nine confirmed same-photograph Garbage v2 files were in the 16,578-row training list while their TrashNet partners remain in the frozen 492-image validation list. EarlyStopping and ModelCheckpoint already used that validation set.

Scientific validity of this run: **INVALID_FOR_OFFICIAL_RESULTS**. Do not resume `best.keras`, use it as a parent, or report its metrics.

## Artifact SHA-256

| File | SHA-256 |
|---|---|
| `best.keras` (19,028,658 bytes) | `655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c` |
| `run_config.json` | `e96b6a064bdf3a764da942aac4cc0b30ac8e55a7a4a72925ae5b792c57d5164f` |
| `class_weight.json` | `93ce8889404d990d2e608be9836063dfd8099f93b8274ebfc77d51deb4bf8610` |
| `status.json` | `54bbf71754fc09bdd703feb393c8f487ac02dc7ba05e0ebead5e237bfaa28ae5` |
| Leaky training manifest | `d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce` |
| Frozen validation | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| EXP-008 parent | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` |
| Authorized `protocol.py` (`EXECUTION_AUTHORIZED = True`) | `5e718b5c42d0a769cc5d0bb509d2faa43653cfa8fb4775028f9f2ca9845af119` |

Full copy hashes: `sha256_manifest.json`.

## Locations

| Role | Path |
|---|---|
| Durable archive | `results/retraining_2026/audit/exp011_contaminated_interrupted_2026_11_27/` |
| Renamed original run | `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27/` |
| Prior decoder-failure archive | `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42_failed_decoder_20261127/` |
| Live `seed_42/` | absent (prevents silent overwrite of this checkpoint) |

After snapshotting the authorized sources, `src/exp011_proposed_2026_11_27/protocol.py` was set to `EXECUTION_AUTHORIZED = False` (hash `37f05b18e05059858d6d630b6e422d742b8db1bd50a026496addbdb27880a699`, matching the pre-authorization preflight copy). That lock does **not** authorize a corrected retrain.

## What this archive does not do

- It does not freeze a 16,569-image manifest.
- It does not start training.
- It does not modify EXP-001–010 implementations or shared `src/exp005_proposed_2026_11_26` modules.
- It does not open the 600-image held-out set.
