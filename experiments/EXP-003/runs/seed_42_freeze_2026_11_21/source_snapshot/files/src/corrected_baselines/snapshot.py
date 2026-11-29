"""Copy the source that a clean run will execute and hash the frozen images.

The copy is written inside the new run directory before fit. It does not
read the held-out 600-image set, and it does not copy model binaries.
"""

import hashlib
import importlib.metadata
from pathlib import Path

from src.corrected_baselines.evidence import (
    TRAIN_TXT_SHA256,
    VAL_TXT_SHA256,
    git_provenance,
    sha256_file,
    write_json,
)
from src.corrected_baselines.protocol import PROJECT_ROOT, TRAIN_MANIFEST, VAL_MANIFEST

SOURCE_ROOTS = (
    "src/corrected_baselines",
    "src/retraining",
    "src/models",
)
REQUIRED_PACKAGES = ("tensorflow", "keras", "numpy", "pillow", "scikit-learn")
IMAGENET_WEIGHTS = (
    Path.home() / ".keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5",
    Path.home() / ".keras/models/efficientnetb0_notop.h5",
)
EXCLUDED_PARTS = {"__pycache__", ".git", "venv"}
EXCLUDED_NAMES = {".env", "credentials.json", "secrets.json"}


def _reject_held_out(relative):
    if "real_test_dataset" in relative or relative.startswith("data/real_test_dataset"):
        raise RuntimeError(f"Refusing to read the held-out dataset: {relative}")


def _manifest_lines(path):
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if relative:
            _reject_held_out(relative)
            lines.append(relative)
    return lines


def _source_files():
    selected = []
    for relative_root in SOURCE_ROOTS:
        root = PROJECT_ROOT / relative_root
        if not root.is_dir():
            raise RuntimeError(f"Required source directory is missing: {relative_root}")
        for path in sorted(root.rglob("*.py")):
            if any(part in EXCLUDED_PARTS for part in path.parts):
                continue
            if path.name in EXCLUDED_NAMES or path.suffix in {".pem", ".key"}:
                continue
            selected.append(path)
    requirements = PROJECT_ROOT / "requirements.txt"
    if not requirements.is_file():
        raise RuntimeError("requirements.txt is missing")
    selected.append(requirements)
    return selected


def _installed_versions():
    versions = {}
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Aborting before fit. Required packages are not installed: " + ", ".join(missing)
        )
    return versions


def _image_record(paths):
    lines = []
    for relative in paths:
        _reject_held_out(relative)
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"Aborting before fit. Frozen image is missing: {relative}")
        lines.append(f"{sha256_file(path)}  {relative}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return lines, hashlib.sha256(payload).hexdigest()


def _weight_record():
    records = []
    for path in IMAGENET_WEIGHTS:
        if not path.is_file():
            raise RuntimeError(f"Aborting before fit. Cached ImageNet weights are missing: {path}")
        records.append({
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return records


def capture_source_snapshot(run_dir):
    """Write source_snapshot/ before fit. Raise if the record is incomplete."""
    run_dir = Path(run_dir)
    provenance = git_provenance()
    if not provenance.get("commit") or provenance.get("error"):
        raise RuntimeError("Aborting before fit. Git provenance could not be captured")
    from src.retraining.image_content_reference import (
        PINNED_IMAGE_ROLLUP_SHA256,
        assert_image_content_reference,
    )

    assert_image_content_reference()
    files = _source_files()
    versions = _installed_versions()
    image_paths = _manifest_lines(TRAIN_MANIFEST) + _manifest_lines(VAL_MANIFEST)
    if len(image_paths) != 2508 or len(set(image_paths)) != 2508:
        raise RuntimeError("Aborting before fit. The frozen manifests are not 2,508 unique images")
    image_lines, image_rollup = _image_record(image_paths)
    if image_rollup != PINNED_IMAGE_ROLLUP_SHA256:
        raise RuntimeError(
            "Aborting before fit. Aggregate rollup differs from the approved image-content reference"
        )
    weights = _weight_record()
    train_hash = sha256_file(TRAIN_MANIFEST)
    val_hash = sha256_file(VAL_MANIFEST)
    if train_hash != TRAIN_TXT_SHA256 or val_hash != VAL_TXT_SHA256:
        raise RuntimeError("Aborting before fit. Frozen manifest hash changed")

    destination = run_dir / "source_snapshot"
    file_root = destination / "files"
    file_root.mkdir(parents=True, exist_ok=False)
    listed = []
    for path in files:
        relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        _reject_held_out(relative)
        target = file_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        listed.append({"relative": relative, "sha256": sha256_file(target)})
    (destination / "image_hashes.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    manifest = {
        "git": provenance,
        "requirements_sha256": sha256_file(PROJECT_ROOT / "requirements.txt"),
        "installed_versions": versions,
        "frozen_manifests": {
            "train_txt_sha256": train_hash,
            "val_txt_sha256": val_hash,
            "image_count": len(image_paths),
            "image_hash_rollup_sha256": image_rollup,
        },
        "imagenet_weights": weights,
        "files": listed,
        "excluded": [
            "data/real_test_dataset",
            "venv",
            "historical checkpoints and result binaries",
            "credential files",
        ],
    }
    write_json(destination / "manifest.json", manifest)
    verify_source_snapshot(run_dir)
    return destination


def verify_source_snapshot(run_dir):
    """Recompute the archived source hashes. Image bytes are not read again."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "source_snapshot" / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Run is missing source_snapshot/manifest.json")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen = manifest.get("frozen_manifests") or {}
    if frozen.get("train_txt_sha256") != TRAIN_TXT_SHA256 or frozen.get("val_txt_sha256") != VAL_TXT_SHA256:
        raise RuntimeError("Source snapshot does not record the frozen 2016/492 manifests")
    if frozen.get("image_count") != 2508:
        raise RuntimeError("Source snapshot does not record 2,508 frozen images")
    if not manifest.get("imagenet_weights") or not manifest.get("installed_versions"):
        raise RuntimeError("Source snapshot is missing weights or dependency versions")
    if not (manifest.get("git") or {}).get("commit"):
        raise RuntimeError("Source snapshot is missing the git commit")
    text = json.dumps(manifest)
    if "real_test_dataset" in text and "data/real_test_dataset" not in text:
        raise RuntimeError("Source snapshot names the held-out dataset as an included file")
    file_root = run_dir / "source_snapshot" / "files"
    seen = set()
    for item in manifest.get("files") or []:
        relative = item.get("relative")
        if not relative or relative in seen:
            raise RuntimeError("Source snapshot file list is invalid")
        seen.add(relative)
        _reject_held_out(relative)
        if relative.startswith("venv/") or relative.endswith(".keras"):
            raise RuntimeError(f"Source snapshot includes an excluded file: {relative}")
        archived = file_root / relative
        if not archived.is_file() or sha256_file(archived) != item.get("sha256"):
            raise RuntimeError(f"Archived source hash does not match the manifest: {relative}")
    for required in ("src/corrected_baselines/train.py", "src/retraining/train.py", "requirements.txt"):
        if required not in seen:
            raise RuntimeError(f"Source snapshot is missing {required}")
    return manifest
