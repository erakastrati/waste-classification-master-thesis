# Scientific limitations and remaining thesis-writing tasks

## Preserved limitations (must remain in the thesis)

1. **Shared 492-image validation.** The frozen TrashNet validation split (n = 492, SHA-256 `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`) is used for EarlyStopping / ModelCheckpoint (EXP-002–011) and for the reported validation scores. EXP-001 reports epoch-10 weights on the same images. These cells are not independent test accuracy.

2. **Single-seed fine-tuning.** EXP-005, 007, 008, and 011 used training seed 42 only. Three-seed mean ± sample SD applies only to EXP-001–004.

3. **Reconstructed EXP-005 metadata.** `run_config.json` / `status.json` / `selection.json` / `environment.json` were not original. The envelope in `comment10_mapping_decision_2026_11_27` is labeled RECONSTRUCTED. Evaluation JSON, predictions, class weights, and `best.keras` hashes are original artifacts.

4. **Material mapping versus TrashNet residual `trash`.** External datasets were mapped by material (`comment10_category_policy_2026_11_26`). TrashNet `trash` is a residual class. Plastic film → `plastic` is consistent with the material rule and inconsistent with residual-trash semantics. That is a taxonomy limitation, not a silent map change.

5. **Qualified held-out integrity.** 133 reviewed pairs DIFFERENT, 0 CONFIRMED, **45,851 pending**. Author-captured provenance of the 600 photographs is declared, not independently verified from EXIF. Photograph-level independence is not established.

6. **Statistical independence.** Wilson 95% intervals and exact McNemar + Holm assume independent observations. Pending pairs can make nominal coverage and p-values optimistic. Confirmatory claims are not authorized.

7. **EXP-012 independent sensitivity study (`EXP-012-FROZEN-492-2026-12-03`, accepted 11 December 2026).** Uses the frozen 2,016/492 split (seed 42, frozen EfficientNetB0 backbone + fresh 164,742-parameter head, 15-epoch budget with censoring on four arms). Reference `lr=0.001, bs=32` = 88.62% (436/492); highest observed `lr=0.001, bs=64` = 89.43% (440/492). Not scored on the Real World Dataset. Not a parent of EXP-005–011 and does not authorize retraining EXP-001–011 or changing EXP-011 selection. The historical 2,022/505 study is superseded for official reporting and retained in `results/exp012_comment15/` for audit traceability.

8. **Retirement of the historical 78-image dataset.** Not restored to Table 19. Comments 19 and 28 remain partially unresolved.

9. **EXP-011 as predefined final trained model.** Checkpoint `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. TTA is reported separately (EXP-011-tta Real World Dataset accuracy 0.7483333333333333) and was not used to replace EXP-011.

10. **Epoch-1 selection** for EXP-005, EXP-008, and EXP-011 (first maximum `val_accuracy`).

11. **EXP-004 augmentation semantics** as recorded (rotation factor implemented as ±54°, contrast multiplier 1.0–1.2). Training accuracy is on augmented batches.

12. **Keras 3 named-input UserWarning** during inference; same pattern as 492-image evaluation; not treated as a validity failure.

13. **Contaminated 16,578 EXP-011 run** (`655af589…`) is invalid historical evidence and is not a results row.

14. **Operation determinism off** on freeze runs; bit-identical re-execution is not promised.

## Remaining thesis-writing tasks (Word not edited)

Await a separate authorization before touching the `.docx`. Suggested order:

1. Apply Comments 1, 2, 27 spelling/duplicate-figure fixes.
2. Replace “Real Test Dataset v1/v2” with **Real World Dataset** (Comment 17) and add Table 4: 600 photographs, 100 per class, all author-captured; 78 retired.
3. Replace Table 19 using `02_proposed_table19.md` (Comments 21, 24, 28 for the 600 column only). Leave 78-image cells unrestored.
4. Insert Comment 10 appendix from `appendix_comment10_tables.md` and the material-vs-residual-trash limitation.
5. Paste three-seed 492 and 600 summaries; disclose shared validation (Comment 9).
6. Hyperparameter table EXP-001–011 (Comment 13) and class-weight table (Comment 14).
7. Insert CNN, EXP-008, and EXP-011 learning curves (Comment 29) from `figures/`.
8. Insert EXP-011 492 and 600 confusion matrices; align error-pair sentences (Comments 26, 31).
9. EXP-009 naming as EXP-008+TTA; state TTA was not selected on 600 (Comments 23, 35).
10. McNemar/Holm/Wilson with independence disclosure; no unconditional significance language (Comment 22).
11. EXP-012 as accepted `EXP-012-FROZEN-492-2026-12-03` (frozen 2,016/492 split; ref `lr=0.001, bs=32` 88.62%; max `lr=0.001, bs=64` 89.43%; independent sensitivity study; historical 505 superseded and retained for audit) (Comments 15, 25).
12. CNN discussion: freeze 0.5467479674796748 ± 0.003520428470668453; trash F1 0; replace 56.44% (Comment 18).
13. Domain-shift interval as 492 vs 600, with Comment 19 remaining partially unresolved.
14. Correct F1 definition (Comment 3); English terms in parentheses (Comment 4); strip Introduction parameter dump (Comment 5).
15. Literature: 8–10 waste papers, comparison table, citations for class weights and TTA (Comments 6, 7, 8, 33).
16. Discussion vs TrashNet/RealWaste/TACO literature; H1–H3 table; contribution paragraph (Comments 30, 32, 34).
17. Reorder the Table 3 results paragraph (Comment 16); cite non-author figures (Comment 20).
18. Move the “table results” / methods details that currently contradict Comment 35 so the independent-evaluation claim matches the locked protocol.

## Still not a thesis-writing task

- Retraining
- Rescoring the 600 photographs
- Restoring the 78-image set
- Scoring EXP-012 on the Real World Dataset (600) or using it to retune EXP-001–011
- Selecting a new final model from 600 rank
- Editing Word before approval
