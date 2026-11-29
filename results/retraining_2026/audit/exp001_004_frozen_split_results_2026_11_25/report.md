# EXP-001–EXP-004 frozen-split validation results

Record date: 25 November 2026.

This file is the current validation record for the 12 completed runs. Every metric below was read from the saved run artifacts while this record was built. The values are validation results on the frozen 492-image split. They are not independent test accuracy.

## Split

| Role | Path | Count | SHA-256 |
|---|---|---:|---|
| Training | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt` | 2016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Validation | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |

Class counts are the same in every run configuration: training cardboard 323, glass 400, metal 327, paper 471, plastic 385, trash 110; validation 80, 100, 78, 112, 96, 26. The path overlap between the two lists is 0. `training_seed_redraws_split` is false for every run. The same 492 paths appear in every prediction file, in manifest order.

## Augmentation semantics

EXP-001, EXP-002, and EXP-003 record `augmentation: null`. EXP-004 calls `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, and `RandomContrast(0.2)` in Keras 3.10.0. These layers are inactive when `training` is false, so validation images are not augmented. The following ranges were checked against the installed layer objects and source, not against the class docstrings alone.

- `RandomRotation(0.15)` stores factor `(-0.15, 0.15)`. The implementation multiplies each bound by 360, so the sampled angle is −54° to +54°. The docstring calls the factor a fraction of 2π; the executed conversion is the multiplication by 360.
- `RandomZoom(0.15)` stores height bounds `(-0.15, 0.15)` and sets `width_factor` to null, so width uses the same draw as height. The sampled scale is 0.85 to 1.15. The Keras docstring describes a positive factor as zooming out and a negative factor as zooming in, so the float argument includes both directions. The layer is not a zoom-in-only transform.
- `RandomContrast(0.2)` stores factor `(0.0, 0.2)` because its bounds are `(0, 1)` and the negative side is clamped at 0. The sampled multiplier is drawn from 1.0 to 1.2. The pixel update is `(x - channel mean) * multiplier + channel mean`. A multiplier of 1 leaves contrast unchanged. A multiplier above 1 increases contrast. This call does not sample a multiplier below 1, so it does not decrease contrast. The class docstring says a single float sets both bounds equal and would imply the range 0.8 to 1.2. That sentence does not match `_set_factor` for this layer. The saved run configuration’s statement “0% to +20%, not plus or minus 20%” matches the executed path.

EXP-004 training accuracy and training loss are computed on augmented training batches. Validation accuracy and validation loss are computed on unaugmented validation images. A smaller training-validation gap than EXP-003 does not, by itself, prove better generalization.

## Selected-epoch results

Training accuracy and both losses are the history row at the selected epoch. Validation accuracy, macro-precision, macro-recall, and macro-F1 are computed from `val_predictions.csv`. Macro-precision and macro-recall are the unweighted means of the six per-class values. Macro-F1 is the unweighted mean of the six class F1 scores, and each class F1 is the harmonic mean of that class’s precision and recall.

| Experiment | Seed | Correct | Validation accuracy | Macro-P | Macro-R | Macro-F1 | Train accuracy | Train loss | Val loss | Selected epoch | Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| EXP-001 | 42 | 271 | 0.5508130081300813 | 0.462296318591572 | 0.49019536019536014 | 0.4693296861002522 | 0.5610119104385376 | 1.1669929027557373 | 1.2005696296691895 | phase 1, epoch 10, global 10 | `18b9b0a0141fc8ae9b347f245be1c6ba5d995cf71b7700b16e6c592e8d0fd55c` |
| EXP-001 | 123 | 268 | 0.5447154471544715 | 0.4789142724361158 | 0.47455051892551897 | 0.4648432037104042 | 0.5540674328804016 | 1.148227334022522 | 1.1518347263336182 | phase 1, epoch 10, global 10 | `568d865e29110128ca3b0e41a243f0c01e3df227c2b6b22bce6d83108110e61a` |
| EXP-001 | 456 | 268 | 0.5447154471544715 | 0.4725318833812966 | 0.47486797924297924 | 0.46460424926477023 | 0.5461309552192688 | 1.1694164276123047 | 1.1344066858291626 | phase 1, epoch 10, global 10 | `62972effb4288f2a9861d64f1aeb70b0da59d52f2d88e57492271a736569487a` |
| EXP-002 | 42 | 425 | 0.8638211382113821 | 0.8689199530444048 | 0.8410294566544567 | 0.8527822040955249 | 0.9375 | 0.18974724411964417 | 0.43268755078315735 | phase 1, epoch 5, global 5 | `0110b66184eca1c3098d96d86ed01b015b3b98431acb6fc3863b96cb2e407032` |
| EXP-002 | 123 | 427 | 0.8678861788617886 | 0.8628117502357976 | 0.8587583943833943 | 0.8593143671478777 | 0.9618055820465088 | 0.13746018707752228 | 0.3889632225036621 | phase 2, epoch 8, global 18 | `d843524d2e98ce8cfea4cf42819ba43cf527b4520e478e673500cbe627cf979c` |
| EXP-002 | 456 | 426 | 0.8658536585365854 | 0.8621183778296858 | 0.8557440476190475 | 0.8584768623797308 | 0.9563491940498352 | 0.14177453517913818 | 0.4201975464820862 | phase 1, epoch 6, global 6 | `346253a3cd540e79096f4277b64616e8de34c3ddb404a1bced1c6c14adde7360` |
| EXP-003 | 42 | 443 | 0.9004065040650406 | 0.9041942182981053 | 0.8900709706959705 | 0.8965186009777583 | 0.9920634627342224 | 0.033801570534706116 | 0.34205830097198486 | phase 2, epoch 7, global 17 | `94336e6f1d5f4b7347a8dffcfa05d68579b8f531e5f3474df7d917444d9df3e7` |
| EXP-003 | 123 | 445 | 0.9044715447154471 | 0.901575289359715 | 0.8977213064713064 | 0.8994423057084374 | 0.951884925365448 | 0.15624958276748657 | 0.32713258266448975 | phase 1, epoch 4, global 4 | `f88bf1070441a0b1242e0699f658d3a40a9e26ab89d59b0872a49822d5be0367` |
| EXP-003 | 456 | 449 | 0.9126016260162602 | 0.9047392605816026 | 0.9125320512820513 | 0.9079168084245005 | 0.9900793433189392 | 0.043957099318504333 | 0.2940939664840698 | phase 2, epoch 3, global 13 | `a47f8e63d9d89737df72097c8d8aa0b403a1ac2bd104a0689f82365409bef67e` |
| EXP-004 | 42 | 446 | 0.9065040650406504 | 0.897930431982444 | 0.9034768009768012 | 0.9000140371765922 | 0.9439483880996704 | 0.1711592972278595 | 0.3291889727115631 | phase 1, epoch 7, global 7 | `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` |
| EXP-004 | 123 | 447 | 0.9085365853658537 | 0.9019185380782688 | 0.8963087606837606 | 0.8982501036165879 | 0.9776785969734192 | 0.07173536717891693 | 0.3335851728916168 | phase 2, epoch 14, global 24 | `79a63b8fa317530998d0e7e01e4806fcf0d48fcc73f6c010ecdda468417d98d2` |
| EXP-004 | 456 | 446 | 0.9065040650406504 | 0.9050060816923772 | 0.9037286324786326 | 0.9040228947267014 | 0.9627976417541504 | 0.11022195965051651 | 0.3102964460849762 | phase 2, epoch 2, global 12 | `8a9e7390eaabb5d36fce321bc534d4242069df03d4da839895915b4dd67a388b` |

Checkpoint paths:

- EXP-001 seed 42: `experiments/EXP-001/runs/seed_42_freeze_2026_11_21/model.keras`
- EXP-001 seed 123: `experiments/EXP-001/runs/seed_123_freeze_2026_11_21/model.keras`
- EXP-001 seed 456: `experiments/EXP-001/runs/seed_456_freeze_2026_11_21/model.keras`
- EXP-002 seed 42: `experiments/EXP-002/runs/seed_42_freeze_2026_11_21/best.keras`
- EXP-002 seed 123: `experiments/EXP-002/runs/seed_123_freeze_2026_11_21/best.keras`
- EXP-002 seed 456: `experiments/EXP-002/runs/seed_456_freeze_2026_11_21/best.keras`
- EXP-003 seed 42: `experiments/EXP-003/runs/seed_42_freeze_2026_11_21/published.keras`
- EXP-003 seed 123: `experiments/EXP-003/runs/seed_123_freeze_2026_11_21/published.keras`
- EXP-003 seed 456: `experiments/EXP-003/runs/seed_456_freeze_2026_11_21/published.keras`
- EXP-004 seed 42: `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras`
- EXP-004 seed 123: `experiments/EXP-004/runs/seed_123_freeze_2026_11_21/published.keras`
- EXP-004 seed 456: `experiments/EXP-004/runs/seed_456_freeze_2026_11_21/published.keras`

## Mean and sample standard deviation

The sample standard deviation uses divisor n−1 over the three seeds. The inputs are the full-precision values above.

| Experiment | Validation accuracy | Macro-F1 | Macro-precision | Macro-recall |
|---|---|---|---|---|
| EXP-001 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 | 0.47124749146966144 ± 0.008383098736854543 | 0.47987128612128616 ± 0.008942319295267644 |
| EXP-002 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 | 0.8646166937032961 ± 0.0037428227370554347 | 0.8518439662189662 ± 0.009486136434006311 |
| EXP-003 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 | 0.9035029227464744 ± 0.0016914773507238766 | 0.9001081094831095 ± 0.01141917933725832 |
| EXP-004 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 | 0.9016183505843633 ± 0.0035473636835038685 | 0.9011713980463981 ± 0.004213049532905725 |

## Final epoch versus selected epoch

For EXP-001 the final epoch is the selected epoch. For EXP-002, EXP-003, and EXP-004, later epochs were trained and were not selected when their validation accuracy did not set a new strict maximum.

| Experiment | Seed | Final epoch | Final train accuracy | Final val accuracy | Final train loss | Final val loss |
|---|---:|---|---:|---:|---:|---:|
| EXP-001 | 42 | phase 1, epoch 10, global 10 | 0.5610119104385376 | 0.5508130192756653 | 1.1669929027557373 | 1.2005696296691895 |
| EXP-001 | 123 | phase 1, epoch 10, global 10 | 0.5540674328804016 | 0.5447154641151428 | 1.148227334022522 | 1.1518347263336182 |
| EXP-001 | 456 | phase 1, epoch 10, global 10 | 0.5461309552192688 | 0.5447154641151428 | 1.1694164276123047 | 1.1344066858291626 |
| EXP-002 | 42 | phase 2, epoch 9, global 19 | 0.9667658805847168 | 0.8597561120986938 | 0.12695465981960297 | 0.42850786447525024 |
| EXP-002 | 123 | phase 2, epoch 13, global 23 | 0.9776785969734192 | 0.8597561120986938 | 0.08530644327402115 | 0.3983785808086395 |
| EXP-002 | 456 | phase 2, epoch 7, global 17 | 0.971230149269104 | 0.8495935201644897 | 0.1279260516166687 | 0.4356709122657776 |
| EXP-003 | 42 | phase 2, epoch 12, global 22 | 0.9960317611694336 | 0.8983739614486694 | 0.0229477658867836 | 0.35608866810798645 |
| EXP-003 | 123 | phase 2, epoch 9, global 18 | 0.9885912537574768 | 0.892276406288147 | 0.058666229248046875 | 0.32237347960472107 |
| EXP-003 | 456 | phase 2, epoch 8, global 18 | 0.995039701461792 | 0.9044715166091919 | 0.027195701375603676 | 0.30337342619895935 |
| EXP-004 | 42 | phase 2, epoch 8, global 18 | 0.9692460298538208 | 0.9044715166091919 | 0.09360525757074356 | 0.32541218400001526 |
| EXP-004 | 123 | phase 2, epoch 15, global 25 | 0.9826388955116272 | 0.9085366129875183 | 0.06475607305765152 | 0.33048927783966064 |
| EXP-004 | 456 | phase 2, epoch 7, global 17 | 0.976190447807312 | 0.9024389982223511 | 0.08218106627464294 | 0.3127143681049347 |

## Per-class metrics

Supports are 80, 100, 78, 112, 96, and 26. Each cell is precision / recall / F1. The full values are in `tables/per_class_metrics.csv` and in each `evaluation.json`. Confusion matrices are in those evaluation files and in `figures/EXP-00N_confusion.png`.

| Experiment | Seed | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---|---|---|---|---|---|
| EXP-001 | 42 | 0.566372/0.800000/0.663212 | 0.461538/0.480000/0.470588 | 0.522727/0.589744/0.554217 | 0.586777/0.633929/0.609442 | 0.636364/0.437500/0.518519 | 0.000000/0.000000/0.000000 |
| EXP-001 | 123 | 0.644444/0.725000/0.682353 | 0.380282/0.540000/0.446281 | 0.611111/0.423077/0.500000 | 0.565517/0.732143/0.638132 | 0.672131/0.427083/0.522293 | 0.000000/0.000000/0.000000 |
| EXP-001 | 456 | 0.659091/0.725000/0.690476 | 0.410853/0.530000/0.462882 | 0.600000/0.423077/0.496241 | 0.532895/0.723214/0.613636 | 0.632353/0.447917/0.524390 | 0.000000/0.000000/0.000000 |
| EXP-002 | 42 | 0.945946/0.875000/0.909091 | 0.873786/0.900000/0.886700 | 0.878378/0.833333/0.855263 | 0.814516/0.901786/0.855932 | 0.843750/0.843750/0.843750 | 0.857143/0.692308/0.765957 |
| EXP-002 | 123 | 0.934211/0.887500/0.910256 | 0.808696/0.930000/0.865116 | 0.876712/0.820513/0.847682 | 0.860870/0.883929/0.872247 | 0.918605/0.822917/0.868132 | 0.777778/0.807692/0.792453 |
| EXP-002 | 456 | 0.897436/0.875000/0.886076 | 0.871287/0.880000/0.875622 | 0.833333/0.897436/0.864198 | 0.863636/0.848214/0.855856 | 0.873684/0.864583/0.869110 | 0.833333/0.769231/0.800000 |
| EXP-003 | 42 | 0.938272/0.950000/0.944099 | 0.892157/0.910000/0.900990 | 0.921053/0.897436/0.909091 | 0.886957/0.910714/0.898678 | 0.873684/0.864583/0.869110 | 0.913043/0.807692/0.857143 |
| EXP-003 | 123 | 0.974359/0.950000/0.962025 | 0.892157/0.910000/0.900990 | 0.853659/0.897436/0.875000 | 0.936937/0.928571/0.932735 | 0.872340/0.854167/0.863158 | 0.880000/0.846154/0.862745 |
| EXP-003 | 456 | 0.961039/0.925000/0.942675 | 0.885714/0.930000/0.907317 | 0.920000/0.884615/0.901961 | 0.921053/0.937500/0.929204 | 0.913043/0.875000/0.893617 | 0.827586/0.923077/0.872727 |
| EXP-004 | 42 | 0.961039/0.925000/0.942675 | 0.886792/0.940000/0.912621 | 0.875000/0.897436/0.886076 | 0.911504/0.919643/0.915556 | 0.931818/0.854167/0.891304 | 0.821429/0.884615/0.851852 |
| EXP-004 | 123 | 0.973684/0.925000/0.948718 | 0.920000/0.920000/0.920000 | 0.837209/0.923077/0.878049 | 0.897436/0.937500/0.917031 | 0.943182/0.864583/0.902174 | 0.840000/0.807692/0.823529 |
| EXP-004 | 456 | 0.973684/0.925000/0.948718 | 0.917526/0.890000/0.903553 | 0.855422/0.910256/0.881988 | 0.905172/0.937500/0.921053 | 0.893617/0.875000/0.884211 | 0.884615/0.884615/0.884615 |

## Configuration

All 12 runs use 224×224 images, batch size 32, Adam with β1 0.9, β2 0.999, ε 1e-7, and `amsgrad` false, sparse categorical cross-entropy, `label_smoothing` null, and `class_weight` null. Seeds are 42, 123, and 456. Phase 1 uses learning rate 0.001 for at most 10 epochs. EXP-002, EXP-003, and EXP-004 then use phase 2 at learning rate 1e-5 for at most 15 epochs. Early stopping monitors `val_accuracy` with patience 5 and restores the best weights. EXP-001 has no early stopping and keeps the weights after epoch 10.

| Experiment | Initialization | Phase-2 batch-norm | Augmentation | Evaluated file |
|---|---|---|---|---|
| EXP-001 | `keras.utils.set_random_seed(training_seed)` then a new Sequential CNN. Pixels divided by 255. | No batch-norm layers. | None. | `model.keras` |
| EXP-002 | New MobileNetV2 with `weights="imagenet"` and a new dense head. MobileNet preprocessing. | Phase 2 leaves the batch-norm layers inside the last 30 trainable. The saved call and the installed Keras path are stated below. | None. | `best.keras` |
| EXP-003 | New EfficientNetB0 with `weights="imagenet"` and a new dense head. | Every base batch-norm layer is set non-trainable before the phase-2 compile. | None. | `published.keras` |
| EXP-004 | Same builder as EXP-003. | Same batch-norm rule as EXP-003. | Training-only, ranges above. | `published.keras` |

Completed phase epoch counts and durations are in `metrics.json`. Layer counts, parameter counts, the classification head, and dropout are in `tables/hyperparameters.csv`. Base-model layer counts are separate from complete-model layer counts. InputLayer `trainable` is unset in the saved configs and is counted as neither frozen nor trainable. Trainable and frozen layer counts include layers that have no parameters. The three seeds of each experiment have the same counts.

For EXP-002, the saved graph calls MobileNetV2 with `training=false`. Installed Keras 3.10.0 `operation_fn` replaces a child `training` argument with the outer call’s training value when that value is not null, and `train_step` calls the model with `training=True`. `BatchNormalization.call` updates moving mean and moving variance only when `training` and `layer.trainable` are both true. Phase 1 leaves the base non-trainable, so that path does not update moving statistics. Phase 2 leaves the 11 batch-norm layers in the last 30 trainable, so that path updates their moving statistics. Gamma and beta are the trainable batch-norm parameters; moving statistics remain non-trainable variables. Those tensors were not compared before and after a step. EXP-003 and EXP-004 set every base batch-norm layer non-trainable before the phase-2 compile, including the 7 batch-norm layers inside the last 30, so this record does not claim that their moving statistics update.

## Training independence and the interrupted run

`build_exp001` seeds the generator and builds a new CNN with no loaded thesis checkpoint. `build_exp002` seeds the generator and builds MobileNetV2 from ImageNet weights with a new head. `build_model` does the same for EfficientNetB0. `load_model` in the trainers reloads the checkpoint written by that same run before prediction. The three seeds are separate directories and separate fits from epoch 1.

The interrupted EXP-002 seed 42 directory is `experiments/EXP-002/runs/seed_42_freeze_2026_11_21_interrupted_shutdown_2026_11_25`. Its status file still says `running` because the shutdown did not reach the normal stop writer. It has 5 completed history epochs, no `evaluation.json`, and no `val_predictions.csv`. Its `best.keras` SHA-256 is `4f301f9acba49f09c4aafbc0c888b19728c56c1e3b90e6f67457ecd83bf1eb32`. The completed replacement checkpoint SHA-256 is `0110b66184eca1c3098d96d86ed01b015b3b98431acb6fc3863b96cb2e407032`. The files are different. The trainer used for the replacement builds a new model and has no `initial_epoch` argument. The interrupted file was not the initialization of the completed run.

## EXP-002 seed 456 loss reporting error

The selected history row is phase 1, epoch 6, global epoch 6. Training loss is 0.14177453517913818. Validation loss is 0.4201975464820862. `evaluation.json` stores the same validation loss. The training log prints those values rounded to four decimals as 0.1418 and 0.4202. The figures 0.16433514654636383 and 0.3995581865310669 do not occur in this run. They were a reporting error in an earlier verification message. No training artifact was changed.

## Overfitting and underfitting

The gap is selected-epoch training accuracy minus selected-epoch Keras validation accuracy. It describes the curves. It is not, by itself, a proof that a model has memorized the training images, and for EXP-004 the training side is measured on augmented images.

| Experiment | Seed | Selected accuracy gap | Final accuracy gap |
|---|---:|---:|---:|
| EXP-001 | 42 | 0.010198891162872314 | 0.010198891162872314 |
| EXP-001 | 123 | 0.009351968765258789 | 0.009351968765258789 |
| EXP-001 | 456 | 0.0014154911041259766 | 0.0014154911041259766 |
| EXP-002 | 42 | 0.07367885112762451 | 0.10700976848602295 |
| EXP-002 | 123 | 0.09391939640045166 | 0.11792248487472534 |
| EXP-002 | 456 | 0.0904955267906189 | 0.12163662910461426 |
| EXP-003 | 42 | 0.09165698289871216 | 0.09765779972076416 |
| EXP-003 | 123 | 0.047413408756256104 | 0.09631484746932983 |
| EXP-003 | 456 | 0.07747769355773926 | 0.0905681848526001 |
| EXP-004 | 42 | 0.03744429349899292 | 0.0647745132446289 |
| EXP-004 | 123 | 0.06914198398590088 | 0.07410228252410889 |
| EXP-004 | 456 | 0.0562935471534729 | 0.07375144958496094 |

EXP-001 fails to identify trash, the minority class: precision, recall, and F1 are 0 for every seed. Training and validation accuracy both remain near 0.55. Those are observed signs of overall underfitting. These runs do not establish a cause. EXP-002, EXP-003, and EXP-004 have higher training accuracy than validation accuracy at the selected epoch, and the final epoch is usually farther apart. Early stopping and the strict validation-accuracy rule keep the reported checkpoint at the earlier maximum. Validation-based checkpoint selection may introduce optimistic selection bias, because those checkpoints are chosen on the same 492 images used to report the score. EXP-001 reports the epoch-10 weights and does not search over checkpoints. For EXP-004, training accuracy is measured on augmented batches, so a smaller training–validation gap than EXP-003 is not evidence of better generalization.

## Reproducibility and dataset limitations

Every run records Python 3.9.21, TensorFlow 2.16.2, Keras 3.10.0, CPU execution, `op_determinism_enabled` false, Git commit `55e47441ed290e996d0c444463b91435748396c8`, and a dirty worktree. The 27 files in each `source_snapshot/files` tree are the code-provenance record. Operation determinism was off, so another execution is not promised to be bit-identical.

The frozen split removed confirmed copied frames. Unresolved physical-object identity and the incomplete perceptual near-duplicate search remain properties of that split. This record does not close them. Comment 10 on the external class maps remains open and is outside these four experiments. No McNemar test was run, no final model was selected, and the 600-image set was not opened.

## Committee-comment status for these runs

Word comment 118 is met for the runs: the split is stratified, three seeds exist, and the mean and sample standard deviation are reported. The shared validation set remains a limitation that the thesis must state. Comment 130 is met by the saved configurations and still needs to be copied into the thesis table. Comment 131 is met for the weight statement: every run has `class_weight` null. A weighted comparison was not trained. Comment 145 is met by the EXP-001 histories and by the recorded zero trash recall; the explanation belongs in the thesis. Comment 176 is not met yet: the paired predictions exist, and the test has not been run. Comment 183 is met for the three-seed summary and remains open for the wording of any architecture ranking. Comment 508 is met for these runs: the 600-image set was not used to train or select them. Comments about external datasets, TTA, ensembles, EXP-012, and the held-out column remain open. Not every committee comment is closed.

## Figures and tables

Curves connect the saved epoch values without smoothing. The outlined point is the selected checkpoint’s validation value. EXP-001 has one phase and no phase boundary. EXP-002 and EXP-004 complete 10 phase-1 epochs for every seed, so their existing figures use one dotted line at global epoch 10.5. Those two figures were not redrawn. EXP-003 seed 123 completes 9 phase-1 epochs, so its boundary is 9.5. Seeds 42 and 456 complete 10, so they share one boundary at 10.5. The redrawn EXP-003 accuracy and loss figures use one line at 9.5 labeled for seed 123 and one shared line at 10.5 labeled for seeds 42 and 456.

- `figures/EXP-001_accuracy.png`
- `figures/EXP-001_loss.png`
- `figures/EXP-001_confusion.png`
- `figures/EXP-002_accuracy.png`
- `figures/EXP-002_loss.png`
- `figures/EXP-002_confusion.png`
- `figures/EXP-003_accuracy.png`
- `figures/EXP-003_loss.png`
- `figures/EXP-003_confusion.png`
- `figures/EXP-004_accuracy.png`
- `figures/EXP-004_loss.png`
- `figures/EXP-004_confusion.png`
- `tables/selected_epoch_metrics.csv`
- `tables/final_epoch_metrics.csv`
- `tables/per_class_metrics.csv`
- `tables/mean_sample_std.csv`
- `tables/confusion_matrices.csv`
- `tables/hyperparameters.csv`
- `proposed_table19_exp001_004.md`
- `metrics.json`

