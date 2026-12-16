# Addendum: historical evaluation lock and completed scoring close-out

**Date:** 16 December 2026.

**Scope:** This note explains one field in `official_thesis_chain_492_2026_11_27.json`. It does not edit that file, `decision.json`, `decisions.json`, or any accepted result.

## What the field records

`final_evaluation_protocol.status` is `LOCKED_DESIGN_SCORING_NOT_AUTHORIZED`, with `held_out_600_authorized` false, 21 inference configurations, and official EXP-011 SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`.

That status is the pre-scoring design lock. The same status and the validity label `LOCKED_EVALUATION_DESIGN_NOT_A_SCORING_AUTHORIZATION` are in `results/retraining_2026/audit/final_evaluation_protocol_2026_11_27/protocol.json`, created at `2026-11-27T22:42:10Z`. Git blame attributes the chain field to commit `e239fbd` on 30 November 2026. The 11 December 2026 EXP-012 update did not change these four values.

The field describes the locked design before scoring was granted. It does not describe the scoring result.

## What happened afterwards on 27 November 2026

The close-out records a separate, completed scoring run:

| Event | Time (UTC) | Record |
| --- | --- | --- |
| Design lock written | `2026-11-27T22:42:10Z` | `results/retraining_2026/audit/final_evaluation_protocol_2026_11_27/protocol.json` |
| Scoring grant opened | `2026-11-27T22:52:00Z` | `grant.opened_utc` in the close-out below |
| Scoring window | `2026-11-27T22:52:11Z` – `2026-11-27T23:50:35Z` | `results/retraining_2026/audit/final_evaluation_real_world_600_2026_11_27/final_integrity_report.md` |
| Run completed and grant closed | `2026-11-27T23:50:35Z` | authorization closure and close-out below |

Verified from those records:

- Status `COMPLETED`, `n_scored` 21, `failure` null.
- Grant `HELD_OUT_600_AUTHORIZED` with companion flag `HELD_OUT_SCORING_AUTHORIZED`, limited to locked 21-configuration inference on the 600-image Real World Dataset.
- `held_out_used_for_selection` is false. The official trained model remains EXP-011, SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`.
- After closure, `training_authorized`, `held_out_scoring_authorized`, and `held_out_600_authorized` are false.

## Records

These two pairs are byte-identical:

- `experiments/final_evaluation_real_world_600_2026_11_27/closeout.json`
- `results/retraining_2026/audit/final_evaluation_real_world_600_2026_11_27/final_integrity_report.json`

- `experiments/final_evaluation_real_world_600_2026_11_27/authorization_closed.json`
- `results/retraining_2026/audit/final_evaluation_real_world_600_2026_11_27/authorization_closed.json`

The prose close-out is `results/retraining_2026/audit/final_evaluation_real_world_600_2026_11_27/final_integrity_report.md`. Its decision is GO for evaluation close-out and NO-GO for training, fine-tuning, or replacing EXP-011 from the held-out scores.
