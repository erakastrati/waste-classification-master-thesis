# EXP-012-FROZEN-492-2026-12-03

Status: separate proposed study, pending author review. This file does not replace the historical EXP-012 results and does not update Table 19 or the thesis document.

## Authorization boundary

The previous decision was NO-GO for replacing the historical EXP-012 study or retuning EXP-001–EXP-011. The present runs are a new study on the accepted frozen 2,016/492 split. They do not authorize a change to those experiments.

## Results

| Configuration | Learning rate | Batch size | Best epoch | Epochs run | Stopping reason | Frozen correct | Frozen accuracy | Frozen macro-F1 | Historical correct | Historical stop | Historical best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr1e-3_bs16 | 0.001 | 16 | 15 | 15 | epoch_budget | 421/492 | 0.855691 | 0.853390 | 455/505 | early_stopping | 8 |
| lr1e-3_bs32 | 0.001 | 32 | 14 | 15 | epoch_budget | 436/492 | 0.886179 | 0.881332 | 457/505 | early_stopping | 6 |
| lr1e-3_bs64 | 0.001 | 64 | 14 | 15 | epoch_budget | 440/492 | 0.894309 | 0.882958 | 456/505 | epoch_budget | 15 |
| lr1e-4_bs32 | 0.0001 | 32 | 15 | 15 | epoch_budget | 426/492 | 0.865854 | 0.847641 | 445/505 | epoch_budget | 12 |
| lr1e-5_bs32 | 1e-05 | 32 | 15 | 15 | epoch_budget | 342/492 | 0.695122 | 0.623337 | 353/505 | epoch_budget | 15 |
| lr1e-6_bs32 | 1e-06 | 32 | 15 | 15 | epoch_budget | 145/492 | 0.294715 | 0.254020 | 139/505 | epoch_budget | 15 |

Highest frozen-split validation accuracy: `lr1e-3_bs64` with 440/492 and macro-F1 0.882958. The reference configuration `lr1e-3_bs32` has 436/492 and macro-F1 0.881332. The accuracy gap is 4 validation images, and the macro-F1 gap is 0.0016. Trash F1 moves the other way: 0.840 at batch size 32 and 0.800 at batch size 64. For batch size 64, validation loss is lower at epoch 15 than at the selected epoch 14, while validation accuracy is higher at epoch 14. The saved checkpoint follows the accuracy rule. One training seed and a shared selection/reporting split are not enough to treat batch size 64 as universally superior, and this gap does not authorize retraining EXP-001–EXP-011.

Every configuration ran all 15 epochs. EarlyStopping did not end any run before the budget. Learning rates `1e-4`, `1e-5`, and `1e-6`, and batch size 16 at `1e-3`, still set their accuracy maximum on epoch 15, so the epoch cap censors those rows.

## Learning rate at batch size 32

| Configuration | Learning rate | Batch size | Best epoch | Epochs run | Stopping reason | Frozen correct | Frozen accuracy | Frozen macro-F1 | Historical correct | Historical stop | Historical best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr1e-3_bs32 | 0.001 | 32 | 14 | 15 | epoch_budget | 436/492 | 0.886179 | 0.881332 | 457/505 | early_stopping | 6 |
| lr1e-4_bs32 | 0.0001 | 32 | 15 | 15 | epoch_budget | 426/492 | 0.865854 | 0.847641 | 445/505 | epoch_budget | 12 |
| lr1e-5_bs32 | 1e-05 | 32 | 15 | 15 | epoch_budget | 342/492 | 0.695122 | 0.623337 | 353/505 | epoch_budget | 15 |
| lr1e-6_bs32 | 1e-06 | 32 | 15 | 15 | epoch_budget | 145/492 | 0.294715 | 0.254020 | 139/505 | epoch_budget | 15 |

## Batch size at learning rate 1e-3

| Configuration | Learning rate | Batch size | Best epoch | Epochs run | Stopping reason | Frozen correct | Frozen accuracy | Frozen macro-F1 | Historical correct | Historical stop | Historical best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr1e-3_bs16 | 0.001 | 16 | 15 | 15 | epoch_budget | 421/492 | 0.855691 | 0.853390 | 455/505 | early_stopping | 8 |
| lr1e-3_bs32 | 0.001 | 32 | 14 | 15 | epoch_budget | 436/492 | 0.886179 | 0.881332 | 457/505 | early_stopping | 6 |
| lr1e-3_bs64 | 0.001 | 64 | 14 | 15 | epoch_budget | 440/492 | 0.894309 | 0.882958 | 456/505 | epoch_budget | 15 |

## Per-class validation metrics

| Configuration | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| lr1e-3_bs16 | cardboard | 80 | 1.000000 | 0.887500 | 0.940397 |
| lr1e-3_bs16 | glass | 100 | 0.972222 | 0.700000 | 0.813953 |
| lr1e-3_bs16 | metal | 78 | 0.827160 | 0.858974 | 0.842767 |
| lr1e-3_bs16 | paper | 112 | 0.875000 | 0.937500 | 0.905172 |
| lr1e-3_bs16 | plastic | 96 | 0.707317 | 0.906250 | 0.794521 |
| lr1e-3_bs16 | trash | 26 | 0.840000 | 0.807692 | 0.823529 |
| lr1e-3_bs32 | cardboard | 80 | 0.986667 | 0.925000 | 0.954839 |
| lr1e-3_bs32 | glass | 100 | 0.952941 | 0.810000 | 0.875676 |
| lr1e-3_bs32 | metal | 78 | 0.816092 | 0.910256 | 0.860606 |
| lr1e-3_bs32 | paper | 112 | 0.905172 | 0.937500 | 0.921053 |
| lr1e-3_bs32 | plastic | 96 | 0.800000 | 0.875000 | 0.835821 |
| lr1e-3_bs32 | trash | 26 | 0.875000 | 0.807692 | 0.840000 |
| lr1e-3_bs64 | cardboard | 80 | 0.986667 | 0.925000 | 0.954839 |
| lr1e-3_bs64 | glass | 100 | 0.935484 | 0.870000 | 0.901554 |
| lr1e-3_bs64 | metal | 78 | 0.800000 | 0.923077 | 0.857143 |
| lr1e-3_bs64 | paper | 112 | 0.905172 | 0.937500 | 0.921053 |
| lr1e-3_bs64 | plastic | 96 | 0.872340 | 0.854167 | 0.863158 |
| lr1e-3_bs64 | trash | 26 | 0.833333 | 0.769231 | 0.800000 |
| lr1e-4_bs32 | cardboard | 80 | 0.972222 | 0.875000 | 0.921053 |
| lr1e-4_bs32 | glass | 100 | 0.943182 | 0.830000 | 0.882979 |
| lr1e-4_bs32 | metal | 78 | 0.823529 | 0.897436 | 0.858896 |
| lr1e-4_bs32 | paper | 112 | 0.832000 | 0.928571 | 0.877637 |
| lr1e-4_bs32 | plastic | 96 | 0.805825 | 0.864583 | 0.834171 |
| lr1e-4_bs32 | trash | 26 | 0.842105 | 0.615385 | 0.711111 |
| lr1e-5_bs32 | cardboard | 80 | 0.807229 | 0.837500 | 0.822086 |
| lr1e-5_bs32 | glass | 100 | 0.629921 | 0.800000 | 0.704846 |
| lr1e-5_bs32 | metal | 78 | 0.788462 | 0.525641 | 0.630769 |
| lr1e-5_bs32 | paper | 112 | 0.649635 | 0.794643 | 0.714859 |
| lr1e-5_bs32 | plastic | 96 | 0.704545 | 0.645833 | 0.673913 |
| lr1e-5_bs32 | trash | 26 | 0.600000 | 0.115385 | 0.193548 |
| lr1e-6_bs32 | cardboard | 80 | 0.429630 | 0.725000 | 0.539535 |
| lr1e-6_bs32 | glass | 100 | 0.200000 | 0.110000 | 0.141935 |
| lr1e-6_bs32 | metal | 78 | 0.288288 | 0.410256 | 0.338624 |
| lr1e-6_bs32 | paper | 112 | 0.333333 | 0.312500 | 0.322581 |
| lr1e-6_bs32 | plastic | 96 | 0.071429 | 0.010417 | 0.018182 |
| lr1e-6_bs32 | trash | 26 | 0.111111 | 0.307692 | 0.163265 |

## Convergence

Epoch histories are in each `history.json`. Learning curves are `analysis/learning_curves.png`. A stopping reason of `epoch_budget` means all 15 epochs ran. `early_stopping` means patience ended the run before epoch 15. When patience is also exhausted on epoch 15 itself, the reason remains `epoch_budget` and `early_stopping_flag_on_final_epoch` is true, because no epoch was skipped.

## Historical comparison

The controlled historical study used 2,022/505 images. Its six `COMPLETE.json` files remain the record of that study. The original table in `results/hyperparameter_analysis/results.json` reports 86.08% at learning rate 0.001, batch size 32, epoch 2. The trainer that wrote that table is not in the repository. These frozen-split runs are not a reconstruction of the 86.08% result.

Direct membership comparison between the Keras lists and the frozen lists: 1625 images stay in training, 107 stay in validation, 391 move from validation to training, 385 move from training to validation, 19 historical images are absent, and 0 frozen images were absent from the historical lists. Accuracy differences therefore combine duplicate removal with a different train/validation assignment. They are not attributed to duplicate removal alone.

## Committee comments

Comment 9: the frozen split is the accepted per-class redraw after the recorded removals. This study uses that split. It still selects the checkpoint and reports performance on the same 492 images. It uses one training seed, while the three-seed requirement applies to EXP-001–EXP-003 and is already recorded for those experiments.

Comment 12: the frozen lists follow the accepted exclusion decisions checked at preflight. The frozen claim is not exhaustive photograph-level or object-level independence. This study did not open the 600-image Real World Dataset.

Comment 15: the model is EfficientNetB0 with a frozen ImageNet backbone and a fresh classification head. The batch comparison holds learning rate at 1e-3. Epoch counts and the actual stopping reason are in the table above.

Comment 25: the historical 86.08% figure remains a separate result whose original implementation is unavailable. The frozen-split study does not replace the explanation of that figure. Architecture ranking continues to rest on the three-seed EXP-001–EXP-003 results, not on this one-seed sensitivity study.

## Limitations

- The frozen split claims photograph-level independence only for the copies it removed. It does not claim exhaustive photograph-level search or object-level independence.
- One training seed, 42, is used for every configuration.
- The epoch budget is 15. Learning-rate rows can be censored by that budget.
- Batch size changes the number of optimizer steps per epoch.
- The same 492 validation images select the checkpoint and supply the reported metrics.
- Historical versus updated differences combine duplicate removal with a changed train and validation membership.
- The original trainer that produced the 86.08% table is not in the repository. This study is not a reconstruction of that result.
- A different winning configuration does not authorize retraining EXP-001 through EXP-011.

## Impact on EXP-001–EXP-011

No checkpoint, configuration, or manifest from EXP-001–EXP-011 was modified. None of those checkpoints was loaded. The official final model and Table 19 were not changed.
