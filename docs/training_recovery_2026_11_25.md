# Training recovery, 25 November 2026

Status: **recovery decision for the authorized EXP-001–EXP-004 schedule.** This file does not approve the held-out protocol, EXP-005–EXP-012, or a change of method.

## Interruption

The laptop shut down while EXP-002 seed 42 was in phase 1. The process is not running. `status.json` is still `running` because the shutdown did not pass through `mark_run_stopped`. `history.json` records five completed epochs. Epoch 6 had been entered and has no completed row. `best.keras` is the strict `val_accuracy` maximum through epoch 5, value 0.8638211488723755. Phase 2 had not started. No predictions, selection file, or evaluation file were written.

## Completed runs kept

EXP-001 seeds 42, 123, and 456 have `status.json` state `completed`, ten history epochs, selection file `model.keras` at epoch 10, 492 prediction rows, a confusion matrix, and per-class metrics. They are not retrained.

## Resume decision

Exact resume is not supported.

- `src/corrected_baselines/train.py` always builds a new model and calls `fit` from epoch 1. There is no `initial_epoch` argument and no load of `best.keras` before training.
- The checkpoint callback saves the best model file. It does not save the data-order generator, the Python `random.Random(training_seed)` state, or the callback tracker outside that file.
- Epoch 6 was incomplete, so the in-memory weights from that epoch were not saved.
- Continuing from `best.keras` would start a different optimization path from the one the approved schedule defines.

The interrupted directory is preserved unchanged as:

`experiments/EXP-002/runs/seed_42_freeze_2026_11_21_interrupted_shutdown_2026_11_25`

That name does not end with `_freeze_2026_11_21`, so it is not a clean completed run and it is not a historical `seed_42` directory. EXP-002 seed 42 is restarted from the original initialization with the same approved configuration.

## Runs still to execute

EXP-002 seeds 42, 123, and 456, then EXP-003 and EXP-004 for seeds 42, 123, and 456.

`HELD_OUT_PROTOCOL_APPROVED` stays false. The 600-image set is not used. EXP-005–EXP-012 are not started.

## Preflight before the restart

The frozen-split preflight was run after the interrupted directory was moved. Forty-three checks passed, including the frozen manifest hashes, the image-content rollup, and the unchanged hyperparameters. Three checks failed because the completed EXP-001 directories already exist. That check requires the clean directory to be absent before the first creation. It is not a split, hash, or configuration failure, and those three runs are not deleted or retrained.

## Completion addendum, 25 November 2026

The nine runs listed above as still to execute have completed. The restart process printed `ALL_AUTHORIZED_RUNS_COMPLETED` and exited 0 at 20:32:22 UTC. EXP-002, EXP-003, and EXP-004 each have completed seed 42, 123, and 456 directories ending in `_freeze_2026_11_21`. Together with the three EXP-001 runs kept above, these are the 12 current frozen-split validation results.

The interrupted directory is unchanged and is excluded. Its `status.json` still says `running` because the shutdown never reached the normal stop writer. The completed EXP-002 seed 42 checkpoint is a different file from the interrupted `best.keras`.

The results record is `results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/report.md`. No training artifact was edited to produce it. The 600-image set was not used. EXP-005–EXP-012 were not started.
