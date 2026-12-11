# Consolidated EXP-001–012 results

Exact values from saved evaluation files. The 492-image column is **frozen TrashNet validation** (`val` SHA-256 `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`, n = 492). It is the same split used for EarlyStopping / ModelCheckpoint (except EXP-001, which reports epoch-10 weights). It is **not** an independent test.

The Real World Dataset column is the locked 600-image evaluation (100 images per class). Historical 78-image cells are omitted. EXP-012 (`EXP-012-FROZEN-492-2026-12-03`, accepted 11 December 2026) uses the same frozen **2,016 / 492** split as EXP-001–011 and has **no** Real World Dataset score; the earlier historical 2,022/505 EXP-012 study is retained below as a superseded historical audit record.

Machine-readable companion: `tables/val_vs_real_world_exact.csv`.

## Training membership (official 492 chain)

| Experiment | Training composition | Train n | Val n | Val split |
| --- | --- | ---: | ---: | --- |
| EXP-001–004 | TrashNet freeze only. Class counts train 323/400/327/471/385/110; val 80/100/78/112/96/26 | 2016 | 492 | frozen 2016/492 |
| EXP-005 official weighted | TrashNet 2016 + TACO 3652 | 5668 | 492 | same frozen 492 |
| EXP-005 unweighted | same membership; ablation, not a 600 row | 5668 | 492 | same frozen 492 |
| EXP-006 | inference only on EXP-005 weighted | — | 492 and 600 | no new training |
| EXP-007 | TrashNet 2016 + RealWaste 3587 | 5603 | 492 | same frozen 492 |
| EXP-008 | TrashNet 2016 + TACO 3652 + Household 5657 | 11325 | 492 | same frozen 492 |
| EXP-009 | inference: EXP-008 + five-view TTA | — | 492 and 600 | no new training |
| EXP-010 | inference: equal mean of EXP-005, 007, 008 softmax (original and TTA) | — | 492 and 600 | no new training |
| EXP-011 | TrashNet 2016 + TACO 3652 + Household 5657 + Garbage v2 5213 (`realwaste_replay: false`) | 16538 | 492 | same frozen 492 |
| EXP-012 (accepted, `EXP-012-FROZEN-492-2026-12-03`) | TrashNet freeze only (6 independent LR × batch-size configs; frozen backbone + fresh head) | 2016 | 492 | same frozen 492 |

Mapping policy for EXP-005/007/008/011: `comment10_category_policy_2026_11_26`. See `appendix_comment10_tables.md`.

## Architecture, parent, seeds, class weights

| Exp | Architecture | Parent checkpoint SHA-256 | Seeds | Class weights |
| --- | --- | --- | --- | --- |
| 001 | Sequential CNN from scratch; `/255` | none | 42, 123, 456 | null |
| 002 | MobileNetV2 ImageNet + new head | ImageNet | 42, 123, 456 | null |
| 003 | EfficientNetB0 ImageNet + new head; no aug | ImageNet | 42, 123, 456 | null |
| 004 | EfficientNetB0 + training-only augmentation | ImageNet; freeze seed-42 parent of EXP-005 is `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` | 42, 123, 456 | null |
| 005 | EfficientNetB0 head-only fine-tune (164,742 params; backbone + 49 BN frozen) from EXP-004; Adam 1e-5 | `1520ad90…` | 42 only | official: `N/(6 n_c)` on training loss; val unweighted. Ablation unweighted exists |
| 006 | rembg u2net, white background, then EXP-005 (inference only) | `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534` | 42 | n/a (inference) |
| 007 | EfficientNetB0 head-only fine-tune (164,742 params; backbone + 49 BN frozen) from EXP-005 weighted | `0e12dcaa…` | 42 only | weighted training, val unweighted |
| 008 | EfficientNetB0 head-only fine-tune (164,742 params; backbone + 49 BN frozen) from EXP-007 | `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513` | 42 only | weighted training, val unweighted |
| 009 | EXP-008 + five-view TTA (inference only) | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` | 42 | n/a |
| 010 | equal 1/3 softmax ensemble of EXP-005, 007, 008 (inference only; excludes EXP-011) | members `0e12dcaa…`, `e2bdff0b…`, `93d33179…` | 42 | n/a |
| 011 | EfficientNetB0 head-only fine-tune (164,742 params; backbone + 49 BN frozen) from EXP-008; official final trained model | `93d33179…` → `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2` | 42 only | weighted training, val unweighted |
| 012 | EfficientNetB0 frozen ImageNet backbone + freshly initialized head (164,742 params); 6-config LR × batch grid; independent study | none (ImageNet init; not a parent of 005–011) | 42 (6 config IDs) | null (no aug, no class weights) |

Official EXP-005 weights: cardboard 1.5876750700280111, glass 1.6690223792697292, metal 1.1972961554710604, paper 1.395371738060069, plastic 0.3927927927927928, trash 1.4853249475890986.

Official EXP-007 weights: cardboard 1.1911139455782314, glass 1.1388211382113822, metal 0.8360190987764846, paper 0.9617233093031239, plastic 0.7150331801939765, trash 1.543526170798898.

Official EXP-008 weights: cardboard 1.8201542912246866, glass 1.485051140833989, metal 1.1181872037914693, paper 1.143939393939394, plastic 0.3742811818362086, trash 2.967767295597484.

Official EXP-011 weights: cardboard 1.3373766779880316, glass 1.0540471637985978, metal 1.242151119122728, paper 1.1408664459161149, plastic 0.4453600473959175, trash 2.655427103403982.

## Frozen 492-image validation versus Real World Dataset (exact)

| Config | Val acc | Val macro F1 | RWD acc | RWD macro F1 | RWD correct | Gap (val−RWD acc) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-001-seed42 | 0.5508130081300813 | 0.4693296861002522 | 0.21 | 0.14389392987217195 | 126/600 | 0.3408130081300813 |
| EXP-001-seed123 | 0.5447154471544715 | 0.4648432037104042 | 0.21666666666666667 | 0.15690802904315107 | 130/600 | 0.32804878048780484 |
| EXP-001-seed456 | 0.5447154471544715 | 0.46460424926477023 | 0.195 | 0.13743063795574814 | 117/600 | 0.3497154471544715 |
| EXP-002-seed42 | 0.8638211382113821 | 0.8527822040955249 | 0.6083333333333333 | 0.6016021016757823 | 365/600 | 0.2554878048780488 |
| EXP-002-seed123 | 0.8678861788617886 | 0.8593143671478777 | 0.64 | 0.626781096049421 | 384/600 | 0.22788617886178864 |
| EXP-002-seed456 | 0.8658536585365854 | 0.8584768623797308 | 0.64 | 0.6275717019533261 | 384/600 | 0.22585365853658534 |
| EXP-003-seed42 | 0.9004065040650406 | 0.8965186009777583 | 0.6533333333333333 | 0.6459615846361167 | 392/600 | 0.24707317073170731 |
| EXP-003-seed123 | 0.9044715447154471 | 0.8994423057084374 | 0.6633333333333333 | 0.6491359832647187 | 398/600 | 0.24113821138211378 |
| EXP-003-seed456 | 0.9126016260162602 | 0.9079168084245005 | 0.6766666666666666 | 0.6676740802672612 | 406/600 | 0.23593495934959352 |
| EXP-004-seed42 | 0.9065040650406504 | 0.9000140371765922 | 0.6816666666666666 | 0.6756208482535005 | 409/600 | 0.22483739837398375 |
| EXP-004-seed123 | 0.9085365853658537 | 0.8982501036165879 | 0.6283333333333333 | 0.6179866288718973 | 377/600 | 0.2802032520325204 |
| EXP-004-seed456 | 0.9065040650406504 | 0.9040228947267014 | 0.6533333333333333 | 0.6429855676714245 | 392/600 | 0.2531707317073171 |
| EXP-005 weighted | 0.9024390243902439 | 0.8963844906395663 | 0.67 | 0.6617535280181365 | 402/600 | 0.2324390243902439 |
| EXP-005 unweighted | 0.8983739837398373 | 0.8952093242479283 | not scored | not scored | — | — |
| EXP-006 rembg | 0.7378048780487805 | 0.7043628131249317 | 0.6666666666666666 | 0.6649480209528665 | 400/600 | 0.07113821138211385 |
| EXP-007 | 0.9044715447154471 | 0.9010831675798042 | 0.68 | 0.6737986783789297 | 408/600 | 0.22447154471544706 |
| EXP-008 | 0.8922764227642277 | 0.887020353384124 | 0.7016666666666667 | 0.6968178681707204 | 421/600 | 0.19060975609756103 |
| EXP-009 (008+TTA) | 0.8841463414634146 | 0.86869747761799 | 0.7183333333333334 | 0.7143376909476172 | 431/600 | 0.16581300813008126 |
| EXP-010 ensemble orig. | 0.8983739837398373 | 0.8917701952401734 | 0.6816666666666666 | 0.674623196991853 | 409/600 | 0.2167073170731707 |
| EXP-010 ensemble TTA | 0.8902439024390244 | 0.884150763936781 | 0.7 | 0.6952418201668692 | 420/600 | 0.19024390243902445 |
| **EXP-011 (final trained model)** | **0.8943089430894309** | **0.8895657138223894** | **0.7316666666666667** | **0.7287977062663943** | **439/600** | **0.1626422764227642** |
| EXP-011-tta | no 492 TTA evaluation file | — | 0.7483333333333333 | 0.7467060605366128 | 449/600 | — |

EXP-011-tta is reported because it was locked before scoring. It does not replace EXP-011.

## Multi-seed mean ± sample SD (ddof = 1)

### Frozen 492-image validation

| Experiment | Accuracy | Macro F1 |
| --- | --- | --- |
| EXP-001 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 |
| EXP-002 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 |
| EXP-003 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 |
| EXP-004 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 |

### Real World Dataset (600)

| Experiment | Accuracy | Macro F1 | Correct counts (42, 123, 456) |
| --- | --- | --- | --- |
| EXP-001 | 0.2072222222222222 ± 0.011097213530798986 | 0.14607753229035705 ± 0.009920598799137008 | 126, 130, 117 |
| EXP-002 | 0.6294444444444444 ± 0.018282758524338187 | 0.6186516332261766 ± 0.014770618097755315 | 365, 384, 384 |
| EXP-003 | 0.6644444444444444 ± 0.011706281947614146 | 0.6542572160560322 ± 0.011727249703585024 | 392, 398, 406 |
| EXP-004 | 0.6544444444444445 ± 0.026684022130050732 | 0.645531014932274 ± 0.02890130251822605 | 409, 377, 392 |

EXP-005–011 are single-seed (42) on both columns.

## Training duration where recorded

| Experiment | Seed | Duration (s) |
| --- | ---: | ---: |
| EXP-001 | 42 | 799.19160008 |
| EXP-001 | 123 | 844.892294201 |
| EXP-001 | 456 | 755.6494259559997 |
| EXP-002 | 42 | 1402.600190315 |
| EXP-002 | 123 | 1659.9905590839999 |
| EXP-002 | 456 | 1192.4281789340002 |
| EXP-003 | 42 | 2403.729932573 |
| EXP-003 | 123 | 1975.6319886970005 |
| EXP-003 | 456 | 1973.996334208001 |
| EXP-004 | 42 | 2041.2298713290002 |
| EXP-004 | 123 | 2862.821648358 |
| EXP-004 | 456 | 1925.523184304 |
| EXP-011 | 42 | 6223.911 |

EXP-005 duration is not in an original `status.json` (reconstructed envelope). EXP-007 and EXP-008 `status.json` files record completion but not `duration_seconds`. Do not invent those values.

## EXP-012 official frozen 492-image hyperparameter sensitivity study (`EXP-012-FROZEN-492-2026-12-03`, accepted 11 December 2026)

Accepted via `results/retraining_2026/audit/official_acceptance_exp012_frozen_492_2026_12_11/acceptance.json`. Independent sensitivity study on the frozen 2,016/492 TrashNet split (seed 42, ImageNet EfficientNetB0 with frozen backbone and freshly initialized 164,742-parameter classification head, no augmentation, no class weights, 15-epoch budget). Not a parent of EXP-005–011, not evaluated on the Real World Dataset (n = 600), and does not alter EXP-001–011 or the selection of EXP-011.

- **Reference configuration:** `lr1e-3_bs32` (LR = 0.001, batch size = 32), validation accuracy = **88.62%** (436/492; macro-F1 = 88.13%).
- **Highest observed validation accuracy:** `lr1e-3_bs64` (LR = 0.001, batch size = 64), validation accuracy = **89.43%** (440/492; macro-F1 = 88.30%).

| ID | Role | LR | Batch | Best epoch | Epochs run | Stopping reason | Correct / 492 | Accuracy (492) | Macro F1 (492) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `lr1e-3_bs16` | Batch-size arm | 1e-3 | 16 | 15 | 15 | epoch_budget | 421 | 0.8556910569105691 | 0.8533900847443281 |
| **`lr1e-3_bs32`** | **Reference configuration** | **1e-3** | **32** | **14** | **15** | epoch_budget | **436** | **0.8861788617886179** | **0.8813323288434152** |
| **`lr1e-3_bs64`** | **Highest observed val acc** | **1e-3** | **64** | **14** | **15** | epoch_budget | **440** | **0.8943089430894309** | **0.8829577495468572** |
| `lr1e-4_bs32` | Learning-rate arm | 1e-4 | 32 | 15 | 15 | epoch_budget | 426 | 0.8658536585365854 | 0.8476410261148052 |
| `lr1e-5_bs32` | Learning-rate arm | 1e-5 | 32 | 15 | 15 | epoch_budget | 342 | 0.6951219512195121 | 0.6233369672739658 |
| `lr1e-6_bs32` | Learning-rate arm | 1e-6 | 32 | 15 | 15 | epoch_budget | 145 | 0.29471544715447157 | 0.2540204126136323 |

### Superseded historical EXP-012 505-image study (retained for audit traceability only; do not report as current)

| ID | LR | Batch | Best epoch | Correct / 505 | Accuracy (505) |
| --- | ---: | ---: | ---: | ---: | ---: |
| lr1e-3_bs16 | 1e-3 | 16 | 8 | 455 | 0.900990099009901 |
| lr1e-3_bs32 | 1e-3 | 32 | 6 | 457 | 0.904950495049505 |
| lr1e-3_bs64 | 1e-3 | 64 | 15 | 456 | 0.902970297029703 |
| lr1e-4_bs32 | 1e-4 | 32 | 12 | 445 | 0.8811881188118812 |
| lr1e-5_bs32 | 1e-5 | 32 | 15 | 353 | 0.699009900990099 |
| lr1e-6_bs32 | 1e-6 | 32 | 15 | 139 | 0.27524752475247525 |

Superseded on 11 December 2026 by `EXP-012-FROZEN-492-2026-12-03`. Preserved in `results/exp012_comment15/` for audit traceability. No `val_predictions.csv`, no Real World Dataset evaluation, not comparable to 492-image cells.

## Methodological limitations that attach to the table

- Shared 492-image validation for selection and reporting (EXP-002–011).
- Single seed for all sequential fine-tunes.
- EXP-005 run envelope reconstructed; labeled RECONSTRUCTED.
- Material mapping vs TrashNet residual `trash` semantics.
- Qualified held-out independence; 45,851 pending pairs.
- EXP-005 and EXP-008 selected epoch 1; EXP-011 selected epoch 1.
- Contaminated EXP-011 16,578 run (`655af589…`) is invalid and is not in this table.
