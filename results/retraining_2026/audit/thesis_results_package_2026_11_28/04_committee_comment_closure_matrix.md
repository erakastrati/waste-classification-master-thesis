# Committee comment closure matrix

Original text: 35 Reviewer comments in `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx` (25 October 2026). Machine copy: `results/retraining_2026/audit/committee_readiness_audit_2026_11_27/committee_comments_extracted.json`.

**Rule:** technical completion is not closure. Nothing below is “fully closed in the thesis,” because the Word file has not been edited.

Status values used here:

- **documentation pending** — required evidence exists; the thesis text/table/figure still needs to be updated.
- **partially unresolved** — the original request cannot be met as written with the accepted design.
- **committee clarification required** — substitution or omission needs reviewer acceptance.
- **satisfied by evidence** is **not** used as a standalone closed state.

| Seq | Word ID | Exact original requirement (compressed; full text in JSON) | Supporting evidence | Required thesis modification | Chapter / section / table / figure | Status |
| ---: | ---: | --- | --- | --- | --- | --- |
| 1 | 1 | `'NEVORE'` → `'NERVORE'` | Reviewed docx | Spelling fix | Abstract / front matter | documentation pending |
| 2 | 3 | Same `'NERVORE'` | Reviewed docx | Spelling fix | Same region | documentation pending |
| 3 | 12 | F1 is harmonic, not arithmetic; match Ch. 2.6 | `src/corrected_baselines/metrics.py`; scorer `per_class_metrics` uses 2PR/(P+R) | Correct the sentence | Ch. 2.6 | documentation pending |
| 4 | 16 | English terms in parentheses after Albanian | — | Terminology pass | Whole thesis | documentation pending |
| 5 | 54 | Remove aug/TTA/fine-tune parameters from the Introduction | Protocol stores those details in Ch. 4 sources | Delete repeated parameter paragraphs from Hyrja | Introduction; keep Ch. 4 | documentation pending |
| 6 | 91 | ≥8–10 waste-classification papers 2019–2026; comparative table; research gap | Not verified in this package | Literature table and gap paragraph | Literature chapter | documentation pending |
| 7 | 92 | Cite class-weighting / oversampling sentence | EXP-005 weighted/unweighted artifacts | Add citation | Literature / EXP-005 | documentation pending |
| 8 | 94 | TTA paragraph needs a reference (also Ch. 6.10) | EXP-009 five-view locked protocol | Cite literature or state author choice | Methods TTA; Ch. 6.10 | documentation pending |
| 9 | 118 | (a) stratified 80/20? (b) shared val optimistic; 70/15/15 or disclose (c) ≥3 seeds mean ± SD for EXP-001–003 | Freeze is class-stratified after copied-frame removal; three seeds; mean ± sample SD in this package | State stratified freeze; disclose shared 492 val; paste three-seed table. 70/15/15 was not used | Methods split; Table 19; Limitations | documentation pending |
| 10 | 119 | Appendix maps TACO 60 and Garbage 10; exact counts not ~12,259; biological→trash; EXP-008 mix | `appendix_comment10_tables.md`; material mapping approved; biological folder 0 in 16,538; EXP-008 2016+3652+5657 | Insert appendix; state material vs residual-trash limitation; do not adopt `comment10_corrected` as the trained map | Appendix; EXP-005/007/008/011 methods | documentation pending (design accepted; Word appendix not inserted) |
| 11 | 120 | Author vs internet photos per class; v1 (78) vs v2 (600) | Author declaration: all 600 personally captured, 100/class; 78 retired | Table of 100/class author-captured; explain 78 retirement; do not claim independent photo forensics | Dataset chapter; Table 4 | documentation pending; 78 relation also committee clarification required |
| 12 | 122 | Cross-subset duplicate checks, especially test vs train | Freeze copied-frame removal; Garbage copies excluded; held-out 0 exact SHA vs 22,100; 133 DIFFERENT; 0 CONFIRMED; 45,851 pending | Describe methods; disclose pending 45,851; do not claim exhaustive independence | Methods leakage; Limitations | documentation pending |
| 13 | 130 | Hyperparameter table EXP-001–011 | Freeze configs; 007/008/011 `run_config.json`; EXP-005 reconstructed envelope | One table: optimizer, loss, epochs/LR, BN, EarlyStopping, rescale | Methods | documentation pending |
| 14 | 131 | Concrete class-weight values; with/without comparison | Values in `01_consolidated_exp001_012.md`; EXP-005 492 comparison; 001–004 null | Paste weight table; state 001–004 unweighted; 600 unweighted EXP-005 not scored | Methods; EXP-005 | documentation pending |
| 15 | 134 | Identify EXP-012 model; fair LR/batch; epoch analysis / EarlyStopping | Accepted `EXP-012-FROZEN-492-2026-12-03` (frozen 2,016/492 split; ref `lr=1e-3, bs=32` 88.62%; max `lr=1e-3, bs=64` 89.43%); historical 505 runs superseded and retained for audit | Identify EfficientNetB0 frozen-backbone (164,742 head params); report all 6 frozen-492 configs, epoch budget/EarlyStopping, and ref vs max distinction | EXP-012 section; Table 19 | documentation pending |
| 16 | 140 | Move “table results” paragraph after Table 3 | — | Reorder paragraph | Around Table 3 | documentation pending |
| 17 | 142 | Name Real Test Dataset v2 before Table 4; grammar; author/internet split | Accepted name: **Real World Dataset**; 600 author-captured | Rename; drop v1/v2 as current labels; 100/class provenance | Table 4 | documentation pending |
| 18 | 145 | CNN 56.44% conditions; Fig. 12 trash recall 0; v1 11.54% vs chance; CNN curves | Freeze mean 0.5467479674796748; trash F1 0; curves in package figures; historical 56.44% is old single-run | Replace 56.44% with freeze three-seed result; discuss trash recall 0; do not restore v1 11.54% as a current cell | EXP-001 discussion; Fig. CNN curves | documentation pending |
| 19 | 149 | Analyse v1 vs v2; report EXP-011+TTA **on v1**; domain shift as v1/v2 interval | 78 not scored; 600 EXP-011 and EXP-011-tta exist; 492-vs-600 gaps exist | Report 492-vs-600 interval as a **substitute**; state v1 cell absent | Table 19; Discussion | **partially unresolved**; committee clarification required |
| 20 | 153 | Cite non-author figures | — | Add citations | Figure captions | documentation pending |
| 21 | 174 | Score saved EXP-005 and EXP-007 on v2; fill Tables 8 and 19 | 600 scores: EXP-005 0.67 (402/600); EXP-007 0.68 (408/600) | Fill Table 8/19 from `02_proposed_table19.md` | Tables 8 and 19 | documentation pending |
| 22 | 176 | McNemar on paired predictions; do not call tiny gaps improvements | 492 McNemar EXP-001–004; 600 Holm family | Report discordant counts, exact p, Holm p; independence disclosure; no “improvement” without rejection **and** independence | Results statistics | documentation pending |
| 23 | 178 | If TTA kept because it helped on v2, v2 entered design; rename EXP-009; v1 +5.13 pp is 4/78 | TTA locked before 600; 492 TTA hurt EXP-008; 600 TTA higher but not selected | Rename EXP-009 to EXP-008+TTA; state TTA not selected on 600; drop 78 +5.13 pp as current evidence | EXP-009 methods/results | documentation pending |
| 24 | 180 | EXP-006 and EXP-010 only on v1, inconclusive; score on v2 | 600 rembg 0.6666666666666666; ensemble original 0.6816666666666666; ensemble TTA 0.7 | Replace “negative on v1” with 492 drop + 600 near-tie for rembg; report ensembles including worse-than-baseline 600 rows | EXP-006, EXP-010 | documentation pending |
| 25 | 183 | 86.08% EXP-012 vs 89.90% EXP-003; explain; 3 seeds; rank EfficientNet>MobileNet cautiously | Three freeze seeds (EXP-001–003); accepted frozen-492 EXP-012 (ref `lr=1e-3, bs=32` 88.62%, max `lr=1e-3, bs=64` 89.43%); historical 86.08% trainer absent | Report accepted frozen-492 EXP-012 as 1-seed frozen-backbone sensitivity study; base architecture ranking on 3-seed EXP-001–003; retain historical 86.08% note | Discussion ranking; EXP-012 | documentation pending |
| 26 | 191 | Error-pair frequencies must match across chapters | 492 and 600 confusion matrices in this package | Use one source per split; do not mix 492 off-diagonals into 600 text | Results confusion; Discussion | documentation pending |
| 27 | 193 | `diagonae`→`diagonale`; duplicate Fig. 14 / Fig. 3 | — | Spelling; remove duplicate figure | Figures | documentation pending |
| 28 | 272 | Fill RW v2 for 001,002,005,006,007,010 and RW v1 for EXP-011 | 600 cells exist for those models (and the rest of the locked 21). **No 78-image EXP-011 cell** | Fill Real World Dataset column; omit v1 column or mark not restored | Table 19 | **partially unresolved** (v1); 600 fill is documentation pending; committee clarification required for dropping v1 |
| 29 | 458 | Training curves for progressive FT (at least EXP-008 and EXP-011) and CNN | `fig11`–`fig14`, freeze curve PNGs, EXP-011 `learning_curves.png` | Insert EXP-001, EXP-008, EXP-011 curves; mark selected epoch 1 for 008/011 | Results figures | documentation pending |
| 30 | 473 | Discussion must compare to literature (TrashNet 90–98%, RealWaste, TACO) | Current numbers in this package | Rewrite discussion vs literature, not only Ch. 5 repeat | Discussion | documentation pending |
| 31 | 479 | Recheck error pairs | Same as 26 | Same as 26 | Results / Discussion | documentation pending |
| 32 | 487 | Hypothesis table H1–H3 accepted / partial / rejected | 600 and 492 numbers now exist | Draft H1–H3 **after** deciding wording that does not overclaim McNemar | Discussion | documentation pending |
| 33 | 502 | Cite TTA literature or author choice | Locked five-view protocol | Citation or explicit author-choice sentence | TTA section | documentation pending |
| 34 | 507 | State contribution vs TrashNet/RealWaste literature | Official chain + 600 scores | Contribution paragraph using 492-vs-600 gap, not highest-600 ranking | Conclusions | documentation pending |
| 35 | 508 | Independent dataset claim vs using v2 for model/TTA selection | 600 not used for selection; EXP-011 predefined; TTA locked a priori | State independent evaluation protocol; do not claim 492 val is independent | Methods evaluation; Limitations | documentation pending |

## Comments that cannot be marked satisfied even after Word edits, without committee agreement

- **19:** no scored 78-image analysis; no EXP-011+TTA v1 cell; domain-shift interval is 492 vs 600, not historical v1/v2 percentages.
- **28:** no RW v1 cell for EXP-011.

Keep those two **partially unresolved** in any thesis response to the committee.
