# Pre-training decision register

Status: **additive record, 25 November 2026.** This file is not inside the frozen manifest directory and not inside `results/retraining_2026/comparison/`. It does not change `FREEZE.md`, historical configuration files, or historical results.

Labels used below:

- **Verified fact:** checked against a file, a hash, or installed code.
- **User-approved:** an explicit user authorization already given. A Cursor summary is not this label.
- **Proposed:** written for approval and not yet a license to train or to change a method.
- **Professor confirmation required:** absent from the 35 Word comments and from any professor message in the repository. Not obtained.

## Leakage and the frozen split

**Verified fact.** Path overlap of the frozen manifests is 0. The approved image-byte rollup is `3c6c884f7c281ceef1dfc89549455bdd19703eef2954076f004ef084aef47332`. No confirmed copied frame remains across the split in the audits cited below.

**User-approved.** The photograph-level freeze `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21` was authorized as a split freeze. A copied frame, including rotation, reflection, resize, and recompression, does not cross the split. The training copy stays. The validation copy is omitted. Unresolved physical-object identity was not used to remove any further file.

**Verified fact. Eight transformed-copy exclusions.** The validation file was removed. The training partner remains.

| Validation file removed | Training partner kept | Recorded kind |
| --- | --- | --- |
| `paper68.jpg` | `paper74.jpg` | Transformed copy |
| `paper89.jpg` | `paper474.jpg` | Transformed copy |
| `paper349.jpg` | `paper246.jpg` | Transformed copy |
| `paper53.jpg` | `paper314.jpg` | Transformed copy |
| `metal394.jpg` | `metal76.jpg` | Transformed copy |
| `metal11.jpg` | `metal221.jpg` | Transformed copy |
| `metal141.jpg` | `metal390.jpg` | Transformed copy |
| `paper306.jpg` | `paper240.jpg` | Recompressed same frame |

Source: `results/retraining_2026/audit/corrected_split_complete_leakage_audit_2026_11_21/verification_report.md`.

**Verified fact. Same object, different photograph.** `trash130.jpg` is on neither side. `trash131.jpg` remains in training. The audit rejected them as the same photograph (SIFT 10, ZNCC 0.6841, scale about 1.04) and confirmed them as one toothpaste tube at two camera distances. Removing `trash130.jpg` follows the same-object rule. It is not a ninth copied frame.

**Verified fact. Unresolved physical objects, still in the split.**

- Green bottle: `plastic360.jpg` and `plastic313.jpg` in training, `plastic421.jpg` in validation. Same photograph rejected. Physical identity unresolved.
- Glass pairs with SIFT 0 and no shared mark: glass187/glass12, glass180/glass191, glass187/glass191, glass187/glass4, glass5/glass4, glass183/glass2.
- Similar products that were not confirmed as one instance: glass382/glass87, trash111/trash109, and shared carton printing (Unisource, First Quality `BOX00112`).

**Verified fact. Coverage limits.**

- 456 candidate pairs at eight-orientation hash distance 7 or 8 and 32×32 correlation below 0.60 were counted and not SIFT-measured.
- Nine low-keypoint validation images were outside local-feature retrieval and were screened by hash, correlation, color, and inspection: cardboard110, glass212, metal12, paper294, paper95, plastic12, plastic150, plastic2, plastic59. None was confirmed as the same photograph. `cardboard110` is a featureless field.
- Crop search did not cover regions below 55% of the frame. Perspective and other non-similarity transforms were not exhaustively searched. Local-feature retrieval was a top-5 vote, not an all-pairs search.

**Verified fact. Parent versus freeze.** The parent generator stratified by class with `random.Random(42)` and assigned the last `int(0.2 * n)` units of each class to validation. The frozen training file is that parent training file. The frozen validation file is the parent validation file minus the nine files above. Cardboard, glass, and plastic still match `int(0.2 * n)`. Metal, paper, and trash do not, because validation files were removed. `trash130.jpg` is in neither subset, so the trash rows inside the split are 110 and 26.

**Verified fact. Seeds.** The split seed is 42. Training seeds are 42, 123, and 456. Three training seeds are not three dataset splits.

**Professor confirmation required.** Comment 9 asks whether the 80/20 split was stratified, and it offers either a limitation statement or a 70/15/15 split. No professor message in the repository chooses between those options. The disclosure choice is a user decision, not a professor approval.

## Augmentation

**Verified fact.** Installed Keras 3.10.0, the same version recorded in `experiments/EXP-004/runs/seed_42/environment.json`, serializes `RandomContrast(0.2)` as factor `(0, 0.2)`. The sampled multiplier is drawn from `[1.0, 1.2)`. `RandomRotation(0.15)` is `[−54, +54)` degrees. `RandomZoom(0.15)` uses height and width zoom `[0.85, 1.15)`, with width copied from height. `RandomFlip("horizontal")` is a left-right flip during training only.

**User-approved for the rerun.** The layer calls stay as they are. The contrast range is not changed to ±20%. The thesis sentence that says ±20% is a documentation correction, not a code change. The historical `config.json` label `range_radians: [-0.15, 0.15]` does not match the multiplication by 360. The call remains `RandomRotation(0.15)`.

## Documents that are stale or missing

**Verified fact.** `FREEZE.md` still says the trainers require the 501-image validation hash. The live loader is `read_frozen_split()`. That sentence was not edited, so the `FREEZE.md` hash `fb8898cf6a37dc24a3dc03a43cb55acd0e692425cef066478c52cfe43a84e67f` stays in force.

**Verified fact.** No TrashNet license file is in the repository. `docs/notes.md` names TrashNet as a Kaggle dataset and records licenses for TACO and RealWaste only.

**Professor confirmation required.** No professor email or meeting note is in the repository. The 35 comments in `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx` are the committee text on file. They do not approve the corrected EXP-005, EXP-007, EXP-008, or EXP-011 designs, the Comment 10 map, or `biological` mapped to `trash`.

## Held-out provenance

**Verified fact.** Two summary files name the same checkpoint path and the same dataset path, with different accuracies:

- `results/final_model_eval/summary.txt`: 553/600 = 92.17%, model path `results/efficientnet_garbage/efficientnet_garbage_best.keras`, dataset path `data/real_test_dataset`.
- `results/final_held_out_evaluation/summary.txt`: 482/600 = 80.33%, the same two path strings, plus a sentence that this was a new held-out set.

Neither file records a checkpoint SHA-256 or a file list. `docs/notes.md` reports macro-F1 0.9236 for the 92.17% result. The summary file reports 0.9216. `results/single_pass_reference_misclassified.txt` reports 537/600 = 89.50% and does not name a checkpoint. Protocol §5 states 78.83% without TTA. No result file contains 78.83%.

**Professor confirmation required.** Which checkpoint byte string produced which held-out figure, and whether the 78-image set is reported or omitted. Comments 19, 21, and 28 ask for v1 results. No professor message approves omitting them.

## This implementation

**User-approved.** The image-content reference and the default-deny held-out guards were authorized on 25 November 2026. They do not authorize training.

**Proposed.** The statistical analysis plan in `docs/proposed_statistical_analysis_plan_2026_11_25.md` is pending final user approval. It is not a result.

## Comment 10 mapping (27 November 2026)

**User-approved.** The experimental class map is the trained material map `comment10_category_policy_2026_11_26`, including 18 TACO quality exclusions and Household label-conflict plus exact-duplicate exclusions. `comment10_corrected` is not the final design. EXP-005, EXP-007, and EXP-008 are not authorized for mapping retraining.

**Verified fact.** Trained source sizes used by the proposed chain: TrashNet train 2,016; TACO 3,652; Household 5,657; RealWaste 3,587 (EXP-007); Garbage v2 5,213 in the unfrozen EXP-011 proposal (16,538). Frozen validation remains 492, hash `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`.

**Verified fact.** Garbage v2 `biological` is excluded (699). The 16,538 proposal contains 0 `/biological/` paths. That is Comment 10(c) removal, not a `biological`→`trash` justification.

**Proposed.** EXP-011 freeze and training remain unauthorized until a versioned 16,538 CSV exists, live `src/exp011_proposed_2026_11_27/protocol.py` is retargeted off 16,578, a freeze preflight passes, and the user grants freeze then training separately.

Full record: `results/retraining_2026/audit/comment10_mapping_decision_2026_11_27/`. This pointer does not freeze membership, promote checkpoints, score the 600, or edit Table 19.

## Official 492-split chain and EXP-011 F6–F9 (27 November 2026)

**User-approved.** The `*-proposed-2026_11_26` EXP-005/007/008 runs on the freeze split are the official thesis chain, with the documented single-seed, epoch-1, shared-validation, and reconstructed-EXP-005-metadata disclosures. Historical 501-image directories were not overwritten.

**Verified fact.** Versioned EXP-011 training list `results/retraining_2026/manifests/exp011_proposed_16538_2026_11_27/training_manifest.csv` SHA-256 `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437` has 16,538 images (Garbage v2 5,213). The 16,578 CSV SHA-256 `d855879f…` is unchanged and remains invalid. Live protocol TRAIN_N=16538, TRAIN_STEPS=517, parent `93d33179…`. `MANIFEST_FROZEN` is false.

**Proposed.** F10 freeze and EXP-011 training remain unauthorized. Preflight status is `PASS_PREFLIGHT_NOT_FROZEN`.

## EXP-011 F10 freeze (27 November 2026)

**User-approved.** F10 freeze of the 16,538-image EXP-011 membership and configuration. Training was not authorized.

**Verified fact.** Training CSV SHA-256 remained `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437`. Parent SHA-256 remained `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4`. `MANIFEST_FROZEN = True`. `EXECUTION_AUTHORIZED = False`. `HELD_OUT_600_AUTHORIZED = False`. Frozen summary SHA-256 `c4de7a4c10dfe3d115c942e917075576d57ee10c8ad9a6ccd8bf8d56637bb314`.

**Proposed.** EXP-011 training remains unauthorized until a separate execution grant. The 600-image set remains closed. Table 19 was not edited.

## EXP-011 execution grant (27 November 2026)

**User-approved.** Clean EXP-011 training on the frozen 16,538-image membership, parent EXP-008 `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4`.

**Verified fact.** Manifest SHA-256 remained `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437`. `MANIFEST_FROZEN = True`. `EXECUTION_AUTHORIZED = True`. `HELD_OUT_600_AUTHORIZED = False`. Contaminated 16,578 run is not resumed.

**Proposed.** Close execution authorization after this run. Do not score the 600-image set. Do not edit Table 19. Do not start later experiments automatically.

## EXP-011 training completed (27 November 2026)

**User-approved.** Clean EXP-011 run completed from official EXP-008. Execution authorization closed after the run.

**Verified fact.** Selected epoch 1. Checkpoint SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. Validation accuracy 0.8943089430894309. Macro F1 0.8895657138223894. Manifest and parent hashes unchanged. `HELD_OUT_600_AUTHORIZED = False`. Table 19 was not edited.

**Proposed.** Do not score the 600-image set or start later experiments until a separate grant.

## Final evaluation protocol draft (27 November 2026)

**User-approved for planning only.** EXP-011 close-out recorded. Held-out 600-image scoring was not authorized.

**Verified fact.** EXP-011 SHA-256 remained `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. `HELD_OUT_600_AUTHORIZED = False`. EXP-012 was not started. Table 19 was not edited.

**Proposed.** Await explicit approval of `results/retraining_2026/audit/final_evaluation_protocol_2026_11_27/protocol.md`, then a separate held-out scoring grant. Do not rerun EXP-012 on 492.

## Final evaluation design locked (27 November 2026)

**User-approved.** Real World Dataset is the 600 author-captured photographs. The historical 78-image set is not restored. EXP-012 is retained on its 2,022/505 split. 21 inference configurations are locked. Held-out scoring is not authorized.

**Verified fact.** EXP-011 SHA-256 remained `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. Scorer safeguard tests 9/9 passed. `HELD_OUT_SCORING_AUTHORIZED = False`. Table 19 was not edited. Comments 19 and 28 are not fully satisfied without committee acceptance of dropping the 78-image cells.

**Proposed.** Await a separate Real World Dataset scoring grant.
