"""Constants for the isolated frozen-split EXP-012 study.

This module does not import TensorFlow and does not write files.
The historical 2,022/505 runner remains the authority for its own safeguards.
"""

from pathlib import Path

STUDY_ID = "EXP-012-FROZEN-492-2026-12-03"
TRAINING_SEED = 42
SPLIT_SEED = 42
FULL_EPOCHS = 15
LOSS = "sparse_categorical_crossentropy"
METRICS = ["accuracy"]
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_SIZE = (224, 224)
SHUFFLE_BUFFER_SIZE = 256
EXPECTED_HEAD_TRAINABLE_PARAMS = 164742
HELD_OUT_MARKER = "real_test_dataset"
MINIMUM_FREE_BYTES = 4 * (1024 ** 3)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "results/retraining_2026/exp012_frozen_492_2026_12_03"
FULL_RUNS_ROOT = OUTPUT_ROOT / "full_runs"
ANALYSIS_ROOT = OUTPUT_ROOT / "analysis"
PREFLIGHT_REPORT = OUTPUT_ROOT / "preflight_report.json"

CONFIGS = (
    {"id": "lr1e-3_bs16", "learning_rate": 1e-3, "batch_size": 16},
    {"id": "lr1e-3_bs32", "learning_rate": 1e-3, "batch_size": 32},
    {"id": "lr1e-3_bs64", "learning_rate": 1e-3, "batch_size": 64},
    {"id": "lr1e-4_bs32", "learning_rate": 1e-4, "batch_size": 32},
    {"id": "lr1e-5_bs32", "learning_rate": 1e-5, "batch_size": 32},
    {"id": "lr1e-6_bs32", "learning_rate": 1e-6, "batch_size": 32},
)

EARLY_STOPPING = {
    "monitor": "val_accuracy",
    "mode": "max",
    "patience": 5,
    "min_delta": 0,
    "restore_best_weights": True,
    "verbose": 1,
}
CHECKPOINT = {
    "monitor": "val_accuracy",
    "mode": "max",
    "save_best_only": True,
    "verbose": 1,
}
SELECTION_RULE = (
    "First epoch whose val_accuracy is strictly greater than every earlier "
    "epoch. Equal values do not replace the checkpoint or the best epoch."
)

# Accepted exclusions. These files stay on disk and stay out of the frozen lists.
LABEL_CONFLICT_EXCLUSIONS = (
    "data/trashNet-dataset/glass/glass176.jpg",
    "data/trashNet-dataset/metal/metal91.jpg",
    "data/trashNet-dataset/plastic/plastic332.jpg",
)
VISUAL_COPY_EXCLUSIONS = (
    "data/trashNet-dataset/metal/metal57.jpg",
    "data/trashNet-dataset/paper/paper108.jpg",
    "data/trashNet-dataset/paper/paper284.jpg",
    "data/trashNet-dataset/paper/paper390.jpg",
    "data/trashNet-dataset/paper/paper40.jpg",
    "data/trashNet-dataset/paper/paper451.jpg",
    "data/trashNet-dataset/paper/paper99.jpg",
)
FROZEN_VALIDATION_OMISSIONS = (
    "data/trashNet-dataset/metal/metal11.jpg",
    "data/trashNet-dataset/metal/metal141.jpg",
    "data/trashNet-dataset/metal/metal394.jpg",
    "data/trashNet-dataset/paper/paper306.jpg",
    "data/trashNet-dataset/paper/paper349.jpg",
    "data/trashNet-dataset/paper/paper53.jpg",
    "data/trashNet-dataset/paper/paper68.jpg",
    "data/trashNet-dataset/paper/paper89.jpg",
    "data/trashNet-dataset/trash/trash130.jpg",
)
ACCEPTED_EXCLUSIONS = (
    LABEL_CONFLICT_EXCLUSIONS + VISUAL_COPY_EXCLUSIONS + FROZEN_VALIDATION_OMISSIONS
)
TOOTHPASTE_TRAINING_PATH = "data/trashNet-dataset/trash/trash131.jpg"

# SHA-256 pins recorded before this study wrote any output.
PINNED_SHA256 = {
    "src/exp012_comment15/full_run.py": "14655708614586abd0da1d452e58a213a2a2b70c6a8da6b20a5d41d6b62bb124",
    "src/exp012_comment15/safety.py": "f53abe0d694b26637e862fd0a3d112a37c14aebe4ecadcf5023c83fa4d8874b1",
    "src/exp012_comment15/data.py": "f0d3eb9b90164632aa0feedd0d581d61491f98d5e43a4c3809dc763731fb5c4c",
    "src/exp012_comment15/benchmark.py": "db5982b73a36edfda2714621c098cf152fb6809d3815f40262db7a88581fb142",
    "src/exp012_comment15/check.py": "501c3a29b1fa8aa5fca6d72a99dd121142ea69d6c69ca95ec3d792e6a51b6e0b",
    "src/models/efficientnet_model.py": "c89810b9e1bfebead5a91094246431f4a2f20c7e9443b84c2f48b1246b147ba0",
    "src/seed_study/protocol.py": "1aa38cff2a424807a08e613a523fd97f9beb7164dd9cf63274ebc6bf6b10fc0d",
    "src/seed_study/environment.py": "b3712f9e21319106c77d35eb14868d9214079dd90fd35de1e1441016e9f6b2bb",
    "src/seed_study/split.py": "80309b182120d1f0d4b226d4fce8fb0b2fd87212e04f0c61f51f204d5efa7b86",
    "src/retraining/frozen_split_2026_11_21.py": "36ebb665bcc87ba3c9234290171f09ec28db4d5071b5749ddb1591de031eaf74",
    "results/hyperparameter_analysis/results.json": "19882b5221f920200ee6094f4f33f2a0e60742fc160beac9e55a9e65ad562ef5",
    "results/hyperparameter_analysis/lr_analysis.png": "495adabdb2130128c38c827595fb922cce3b2128b82af5993c64e1dc5d94a2de",
    "results/hyperparameter_analysis/batch_analysis.png": "29f9750f80b289ef92bc62002dcbdae36c38b97b2723ba882beee7058a6c425e",
    "results/exp012_comment15/full_runs/lr1e-3_bs16/COMPLETE.json": "92242446eda1e710cfbb91a77d2b3e8ddb0f0241416e8d5131c759632c9852b2",
    "results/exp012_comment15/full_runs/lr1e-3_bs16/config.json": "5d51ff1b33b94c21a82ae19801669c8d1cda423bf2a98365bb5aef71fdd0c5e7",
    "results/exp012_comment15/full_runs/lr1e-3_bs16/history.json": "5d9ec7d0a8bc3dc70e11538e9b31ff562a9ec14b449ae723837b967660bc6b18",
    "results/exp012_comment15/full_runs/lr1e-3_bs16/best.keras": "6cb46127aa6c23fa0582d39ec384cf4a8f5d8e909a235018da0ddab23f66267e",
    "results/exp012_comment15/full_runs/lr1e-3_bs32/COMPLETE.json": "ba7b0b7e550dfbde577d256c71aed9d4b23f935af885a250ce4198d58b159d5e",
    "results/exp012_comment15/full_runs/lr1e-3_bs32/config.json": "a30ef4bb4d02196bc1c5ce47a62da77dcc9f3d4c3dd00e6f3040a8d2774d21c4",
    "results/exp012_comment15/full_runs/lr1e-3_bs32/history.json": "d68cfd4605173c6db532b8df36e2a504e02a626a3243af17c81c18639129c6a7",
    "results/exp012_comment15/full_runs/lr1e-3_bs32/best.keras": "2569a40e7a902d13f65b43e7362a052e090d70942eb567243e9dc58e1754c661",
    "results/exp012_comment15/full_runs/lr1e-3_bs64/COMPLETE.json": "753021c64bb63c6514f905529847894c3b78134948dacabf62d74838e378a7ec",
    "results/exp012_comment15/full_runs/lr1e-3_bs64/config.json": "cd3235a98ecf197ba605e3b537ecd1f73b98993b859e274df5aa1b52a1d365d0",
    "results/exp012_comment15/full_runs/lr1e-3_bs64/history.json": "93d83518d8ce155cf234722285cdd0c2ddb33f519011d670488cc4e6d09ecbcd",
    "results/exp012_comment15/full_runs/lr1e-3_bs64/best.keras": "72b5e94f1cf43131db50d90b9de37c3f42d148e1a25bfbaf99645e1b40912c97",
    "results/exp012_comment15/full_runs/lr1e-4_bs32/COMPLETE.json": "67e1d047d01c5518bceeef15cb6ab6a82352699efda64f44ef1c02c3f73211ec",
    "results/exp012_comment15/full_runs/lr1e-4_bs32/config.json": "c0383d86b0379e13db1e73233122b093dbe9d15cac6f2c3d4fa55fea1b91913e",
    "results/exp012_comment15/full_runs/lr1e-4_bs32/history.json": "4e6355a10a111948a845db3627c7c2f3290205f911f4bf8021861a9d70d53cfe",
    "results/exp012_comment15/full_runs/lr1e-4_bs32/best.keras": "a3a4fd01490b7d23a8d8c8673e880c729e5430d51db72392ea3b8f635921a4d1",
    "results/exp012_comment15/full_runs/lr1e-5_bs32/COMPLETE.json": "7c703d2d09b500fd97ebd86e9d3bacbac4d5bcc48c36af5fb0d8a3c38bdd2476",
    "results/exp012_comment15/full_runs/lr1e-5_bs32/config.json": "5bcf4358ab901863273702f53341a82bccf61a86bcd1982a911574be90b612b1",
    "results/exp012_comment15/full_runs/lr1e-5_bs32/history.json": "a0e796255a37a1fe25c0ca0ea42392f6e9e33011c0b0394a3dc2f3e48fcbd5d1",
    "results/exp012_comment15/full_runs/lr1e-5_bs32/best.keras": "e88a76de78247963a7330be79155dcbb267227249058f40648d96294ed9cfa8e",
    "results/exp012_comment15/full_runs/lr1e-6_bs32/COMPLETE.json": "9f443f7a580a8c2a819fa9282543445becaa073cca9f6ba2320a0b199ec1c67f",
    "results/exp012_comment15/full_runs/lr1e-6_bs32/config.json": "5bbf8b9ee8caa19bad54ef130ce70803d0eae08a07c98fb0ce92dbbf9ef35521",
    "results/exp012_comment15/full_runs/lr1e-6_bs32/history.json": "0e1ec4661fbecf8008e77d9d0f0b58e9db1ce2c934b4f146545fd626a384a5a5",
    "results/exp012_comment15/full_runs/lr1e-6_bs32/best.keras": "87916ce2eb901db78cd39c4cd1e9869a0a36be077542744e1958f11533078afd",
}

PROTECTED_PREFIXES = (
    "results/exp012_comment15",
    "results/hyperparameter_analysis",
    "results/seed_study",
    "results/retraining_2026/manifests",
    "results/efficientnet",
    "results/efficientnet_augmented",
    "results/efficientnet_garbage",
    "results/efficientnet_household",
    "results/cnn_baseline",
    "results/mobilenet",
    "data",
    "docs",
    "src/exp012_comment15",
    "experiments/EXP-001",
    "experiments/EXP-002",
    "experiments/EXP-003",
    "experiments/EXP-004",
    "experiments/EXP-005",
    "experiments/EXP-006",
    "experiments/EXP-007",
    "experiments/EXP-008",
    "experiments/EXP-009",
    "experiments/EXP-010",
    "experiments/EXP-011",
    "experiments/EXP-012",
)

ACCEPTED_LIMITATIONS = (
    "The frozen split claims photograph-level independence only for the copies it removed. It does not claim exhaustive photograph-level search or object-level independence.",
    "One training seed, 42, is used for every configuration.",
    "The epoch budget is 15. Learning-rate rows can be censored by that budget.",
    "Batch size changes the number of optimizer steps per epoch.",
    "The same 492 validation images select the checkpoint and supply the reported metrics.",
    "Historical versus updated differences combine duplicate removal with a changed train and validation membership.",
    "The original trainer that produced the 86.08% table is not in the repository. This study is not a reconstruction of that result.",
    "A different winning configuration does not authorize retraining EXP-001 through EXP-011.",
)
