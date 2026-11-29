"""Active clean-rerun split: TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21.

Historical 501-image constants stay in the experiment modules that describe
completed runs. New training must call this module. It does not train, score,
or open the held-out 600-image set.
"""

import hashlib
from pathlib import Path

FREEZE_ID = "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21"
CLEAN_RUN_SUFFIX = "_freeze_2026_11_21"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_MANIFEST_DIR = (
    PROJECT_ROOT
    / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21"
)
FROZEN_TRAIN_MANIFEST = FROZEN_MANIFEST_DIR / "train.txt"
FROZEN_VAL_MANIFEST = FROZEN_MANIFEST_DIR / "val.txt"
HISTORICAL_MANIFEST_DIR = (
    PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_dedup"
)
HISTORICAL_TRAIN_MANIFEST = HISTORICAL_MANIFEST_DIR / "train.txt"
HISTORICAL_VAL_MANIFEST = HISTORICAL_MANIFEST_DIR / "val.txt"

FROZEN_TRAIN_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
FROZEN_VAL_SHA256 = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"
HISTORICAL_VAL_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
FREEZE_RECORD_SHA256 = "ae852345cc23f70013328c033733f916dc88ef60e8fb63f47c9396563eab5c85"

FROZEN_EXPECTED_TRAIN_N = 2016
FROZEN_EXPECTED_VAL_N = 492
HISTORICAL_EXPECTED_VAL_N = 501
FROZEN_EXPECTED_TRAIN_COUNTS = {
    "cardboard": 323,
    "glass": 400,
    "metal": 327,
    "paper": 471,
    "plastic": 385,
    "trash": 110,
}
FROZEN_EXPECTED_VAL_COUNTS = {
    "cardboard": 80,
    "glass": 100,
    "metal": 78,
    "paper": 112,
    "plastic": 96,
    "trash": 26,
}
HISTORICAL_EXPECTED_VAL_COUNTS = {
    "cardboard": 80,
    "glass": 100,
    "metal": 81,
    "paper": 117,
    "plastic": 96,
    "trash": 27,
}
OMITTED_VALIDATION_FILES = (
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
P038_PATHS = (
    "data/trashNet-dataset/metal/metal149.jpg",
    "data/trashNet-dataset/metal/metal9.jpg",
)
HELD_OUT_MARKER = "real_test_dataset"

# Checkpoints selected on the 501-image validation list. A clean parent must not be one of these.
CONTAMINATED_PARENTS = {
    "experiments/EXP-004/runs/seed_42/published.keras": "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2",
    "experiments/EXP-004/runs/seed_123/published.keras": "9454eca9908ff90322a149ae2ad267e9cf269fa55f8880cf32257b2a25b602c4",
    "experiments/EXP-004/runs/seed_456/published.keras": "95c4ba97c9d0bfe62d0c72d56b2d6d8cb39f1111f8948e87e27072c214f960ec",
    "experiments/EXP-005-weighted/runs/seed_42/best.keras": "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e",
    "experiments/EXP-005-corrected/runs/seed_42/best.keras": "12bc5447d05c2eeb08709e614106e459760608144eb0d02b79806824df33f62a",
    "experiments/EXP-005/runs/seed_42/best.keras": "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10",
    "experiments/EXP-005-control/runs/seed_42/best.keras": "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879",
    "experiments/EXP-007-corrected/runs/seed_42/best.keras": "cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087",
    "experiments/EXP-008-corrected/runs/seed_42/best.keras": "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90",
    "results/efficientnet_garbage/efficientnet_garbage.keras": "cc2cbcd8e2a161db76cf7c4627a5c4a8ea290311f7949b9ee1062ccc22394fd9",
}
CLEAN_PARENTS = {
    ("EXP-005", 42): "experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras",
    ("EXP-005", 123): "experiments/EXP-004/runs/seed_123_freeze_2026_11_21/published.keras",
    ("EXP-005", 456): "experiments/EXP-004/runs/seed_456_freeze_2026_11_21/published.keras",
    ("EXP-007", 42): "experiments/EXP-005-weighted/runs/seed_42_freeze_2026_11_21/best.keras",
    ("EXP-008", 42): "experiments/EXP-007-corrected/runs/seed_42_freeze_2026_11_21/best.keras",
    ("EXP-009", 42): "experiments/EXP-008-corrected/runs/seed_42_freeze_2026_11_21/best.keras",
}
HISTORICAL_PARENT_FOR_CLEAN = {
    ("EXP-005", 42): "experiments/EXP-004/runs/seed_42/published.keras",
    ("EXP-005", 123): "experiments/EXP-004/runs/seed_123/published.keras",
    ("EXP-005", 456): "experiments/EXP-004/runs/seed_456/published.keras",
    ("EXP-007", 42): "experiments/EXP-005-weighted/runs/seed_42/best.keras",
    ("EXP-008", 42): "experiments/EXP-007-corrected/runs/seed_42/best.keras",
    ("EXP-009", 42): "experiments/EXP-008-corrected/runs/seed_42/best.keras",
    ("EXP-010", 42): (
        "experiments/EXP-005-weighted/runs/seed_42/best.keras",
        "experiments/EXP-007-corrected/runs/seed_42/best.keras",
        "experiments/EXP-008-corrected/runs/seed_42/best.keras",
    ),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _lines(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _counts(paths):
    counts = {name: 0 for name in FROZEN_EXPECTED_TRAIN_COUNTS}
    for relative in paths:
        parts = relative.split("/")
        if len(parts) < 3 or parts[2] not in counts:
            raise ValueError(f"Path is outside the six-class table: {relative}")
        counts[parts[2]] += 1
    return counts


def reject_manifest(path):
    """Refuse the 501-image validation manifest and any unexpected file."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Manifest is missing: {path}")
    relative = _relative(resolved)
    digest = sha256_file(resolved)
    historical = _relative(HISTORICAL_VAL_MANIFEST)
    frozen = _relative(FROZEN_VAL_MANIFEST)
    if relative == historical or digest == HISTORICAL_VAL_SHA256 or len(_lines(resolved)) == HISTORICAL_EXPECTED_VAL_N:
        raise RuntimeError(
            "Refusing the historical 501-image validation manifest "
            f"{relative} {digest}"
        )
    if relative != frozen or digest != FROZEN_VAL_SHA256:
        raise RuntimeError(f"Refusing unexpected validation manifest {relative} {digest}")
    return digest


def assert_active_manifest_files():
    """Hash the frozen manifests. Raise if either file is the 501-image split."""
    train_relative = _relative(FROZEN_TRAIN_MANIFEST)
    val_relative = _relative(FROZEN_VAL_MANIFEST)
    if train_relative.endswith("trashnet_seed42_dedup/train.txt"):
        raise RuntimeError("Refusing the historical training manifest path")
    train_hash = sha256_file(FROZEN_TRAIN_MANIFEST)
    val_hash = reject_manifest(FROZEN_VAL_MANIFEST)
    if train_hash != FROZEN_TRAIN_SHA256:
        raise RuntimeError(f"Frozen training manifest hash is {train_hash}")
    if val_hash == HISTORICAL_VAL_SHA256:
        raise RuntimeError("Refusing the historical 501-image validation manifest")
    return train_hash, val_hash


def read_frozen_split():
    """Return frozen train and validation paths. Does not decode an image."""
    train_hash, val_hash = assert_active_manifest_files()
    train_paths = _lines(FROZEN_TRAIN_MANIFEST)
    val_paths = _lines(FROZEN_VAL_MANIFEST)
    if train_hash != FROZEN_TRAIN_SHA256 or val_hash != FROZEN_VAL_SHA256:
        raise RuntimeError("Frozen manifest hash changed while reading")
    if len(train_paths) != FROZEN_EXPECTED_TRAIN_N or len(val_paths) != FROZEN_EXPECTED_VAL_N:
        raise ValueError(
            f"Frozen sizes are {len(train_paths)} and {len(val_paths)}, "
            f"expected {FROZEN_EXPECTED_TRAIN_N} and {FROZEN_EXPECTED_VAL_N}"
        )
    if train_paths != sorted(train_paths) or val_paths != sorted(val_paths):
        raise ValueError("Frozen manifests are not in sorted path order")
    if _counts(train_paths) != FROZEN_EXPECTED_TRAIN_COUNTS:
        raise ValueError(f"Frozen training counts are {_counts(train_paths)}")
    if _counts(val_paths) != FROZEN_EXPECTED_VAL_COUNTS:
        raise ValueError(f"Frozen validation counts are {_counts(val_paths)}")
    if set(train_paths) & set(val_paths):
        raise ValueError("Frozen train and validation paths overlap")
    omitted = set(OMITTED_VALIDATION_FILES)
    if omitted & set(val_paths) or not omitted <= set(_lines(HISTORICAL_VAL_MANIFEST)):
        raise ValueError("The nine omitted validation files are not the frozen exclusion set")
    if any(path in train_paths for path in omitted):
        raise ValueError("An omitted validation file is in training")
    if any(path not in train_paths for path in P038_PATHS) or any(path in val_paths for path in P038_PATHS):
        raise ValueError("P038 left the training side of the frozen split")
    if any(HELD_OUT_MARKER in path for path in train_paths + val_paths):
        raise ValueError("The held-out 600-image set entered the frozen split")
    for relative in train_paths + val_paths:
        if not (PROJECT_ROOT / relative).is_file():
            raise ValueError(f"Manifest path is missing on disk: {relative}")
    return train_paths, val_paths


def clean_run_directory(experiment, training_seed):
    """Versioned output directory. It is not an existing historical run."""
    if experiment not in {"EXP-001", "EXP-002", "EXP-003", "EXP-004"}:
        raise ValueError(f"{experiment} has no clean-rerun directory in this configuration")
    if int(training_seed) not in (42, 123, 456):
        raise ValueError("Training seed must be 42, 123, or 456")
    historical = PROJECT_ROOT / "experiments" / experiment / "runs" / f"seed_{int(training_seed)}"
    path = historical.parent / f"seed_{int(training_seed)}{CLEAN_RUN_SUFFIX}"
    if path.resolve() == historical.resolve() or path.name == historical.name:
        raise RuntimeError("Clean run directory aliases a historical run")
    return path


def _confirmed_historical_digest(relative):
    path = PROJECT_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"Historical checkpoint is missing: {relative}")
    digest = sha256_file(path)
    expected = CONTAMINATED_PARENTS.get(relative)
    if expected is None or digest != expected:
        raise RuntimeError(
            f"Historical checkpoint identity changed: {relative} {digest}"
        )
    return path, digest


def refuse_contaminated_parent(path, digest=None):
    """Raise when a checkpoint is one of the 501-image lineage files."""
    relative = _relative(path)
    actual = sha256_file(path) if digest is None else digest
    pinned = CONTAMINATED_PARENTS.get(relative)
    if pinned == actual or actual in CONTAMINATED_PARENTS.values() or relative in CONTAMINATED_PARENTS:
        raise RuntimeError(
            "Refusing historical checkpoint selected on the 501-image validation split: "
            f"{relative} {actual}"
        )
    return relative, actual


def require_clean_parent(experiment, training_seed=42):
    """Return a future clean parent. The historical file is never returned."""
    key = (experiment, int(training_seed))
    if key not in CLEAN_PARENTS:
        raise ValueError(f"No clean parent is defined for {experiment} seed {training_seed}")
    historical_relative = HISTORICAL_PARENT_FOR_CLEAN[key]
    historical_path, historical_digest = _confirmed_historical_digest(historical_relative)
    try:
        refuse_contaminated_parent(historical_path, historical_digest)
    except RuntimeError as exc:
        refusal = exc
    else:
        raise RuntimeError("The historical parent was not refused")
    clean_relative = CLEAN_PARENTS[key]
    clean_path = PROJECT_ROOT / clean_relative
    if clean_path.resolve() == historical_path.resolve():
        raise RuntimeError("Clean parent path aliases the historical checkpoint")
    if clean_path.exists():
        clean_digest = sha256_file(clean_path)
        refuse_contaminated_parent(clean_path, clean_digest)
        config = clean_path.parent / "config.json"
        if not config.is_file():
            raise RuntimeError(f"Clean parent has no config.json: {clean_relative}")
        text = config.read_text(encoding="utf-8")
        if FROZEN_VAL_SHA256 not in text or HISTORICAL_VAL_SHA256 in text:
            raise RuntimeError("Clean parent config does not record the frozen validation manifest")
        return clean_path, clean_digest, clean_relative
    raise FileNotFoundError(
        "No clean parent exists for the frozen 492-image split. "
        f"{refusal}"
    )


def refuse_historical_execution(experiment):
    """Block a clean rerun that would load a completed 501-image result."""
    if experiment == "EXP-010":
        relatives = HISTORICAL_PARENT_FOR_CLEAN[("EXP-010", 42)]
    elif experiment == "EXP-006":
        relatives = ("experiments/EXP-004/runs/seed_42/published.keras",)
    elif experiment == "EXP-011":
        relatives = ("results/efficientnet_garbage/efficientnet_garbage.keras",)
    elif experiment in {"EXP-009"}:
        relatives = (HISTORICAL_PARENT_FOR_CLEAN[("EXP-009", 42)],)
    else:
        raise ValueError(f"No historical-execution refusal is defined for {experiment}")
    refusals = []
    for relative in relatives:
        path, digest = _confirmed_historical_digest(relative)
        try:
            refuse_contaminated_parent(path, digest)
        except RuntimeError as exc:
            refusals.append(str(exc))
    if len(refusals) != len(tuple(relatives)):
        raise RuntimeError(f"{experiment} did not refuse every historical parent")
    raise RuntimeError(
        f"Clean {experiment} cannot load a historical 501-image parent. " + " ".join(refusals)
    )
