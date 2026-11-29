"""Synthetic checks for the pinned TrashNet image-content reference.

Failure cases use temporary files. They do not modify the frozen images.
"""

import ast
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from src.retraining.image_content_reference import (
    PINNED_IMAGE_ROLLUP_SHA256,
    assert_image_content_reference,
    create_image_content_reference,
    image_payload,
    verify_image_content,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, data):
    path.write_bytes(data)


class ImageContentReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifests"
        self.manifest.mkdir()
        self.images = {
            "data/example/a.jpg": b"alpha-image",
            "data/example/b.jpg": b"bravo-image",
        }
        for relative, content in self.images.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            _write(path, content)
        _write(self.manifest / "train.txt", b"data/example/a.jpg\n")
        _write(self.manifest / "val.txt", b"data/example/b.jpg\n")
        _write(self.manifest / "freeze_record.json", b'{"freeze": true}\n')
        _write(self.manifest / "FREEZE.md", b"frozen\n")
        self.freeze_hashes = {
            "train.txt": _sha(self.manifest / "train.txt"),
            "val.txt": _sha(self.manifest / "val.txt"),
            "freeze_record.json": _sha(self.manifest / "freeze_record.json"),
            "FREEZE.md": _sha(self.manifest / "FREEZE.md"),
        }
        payload, self.rollup = image_payload(
            self.root,
            ["data/example/a.jpg"],
            ["data/example/b.jpg"],
        )
        self.payload = payload

    def tearDown(self):
        self.temp.cleanup()

    def _create(self, rollup=None):
        return create_image_content_reference(
            self.root,
            self.manifest,
            self.rollup if rollup is None else rollup,
            self.freeze_hashes,
            2,
        )

    def _verify(self, **overrides):
        created = json.loads((self.manifest / "image_content_record.json").read_text(encoding="utf-8"))
        arguments = {
            "root": self.root,
            "manifest_dir": self.manifest,
            "expected_rollup": self.rollup,
            "expected_txt_sha256": _sha(self.manifest / "image_content_sha256.txt"),
            "expected_json_sha256": _sha(self.manifest / "image_content_record.json"),
            "expected_freeze_hashes": self.freeze_hashes,
            "expected_count": 2,
            "freeze_id": created["freeze_id"],
        }
        arguments.update(overrides)
        return verify_image_content(**arguments)

    def test_matching_reference_passes(self):
        self._create()
        self.assertEqual(self._verify(), self.rollup)
        self.assertEqual(oct((self.manifest / "image_content_sha256.txt").stat().st_mode & 0o777), "0o444")
        self.assertEqual(oct((self.manifest / "image_content_record.json").stat().st_mode & 0o777), "0o444")

    def test_creation_refuses_a_different_rollup_without_writing(self):
        with self.assertRaises(RuntimeError) as caught:
            self._create(rollup="0" * 64)
        self.assertIn("does not match the approved reference", str(caught.exception))
        self.assertFalse((self.manifest / "image_content_sha256.txt").exists())
        self.assertFalse((self.manifest / "image_content_record.json").exists())

    def test_existing_reference_is_not_regenerated(self):
        self._create()
        with self.assertRaises(RuntimeError) as caught:
            self._create()
        self.assertIn("overwrite", str(caught.exception))

    def test_one_byte_image_modification_fails(self):
        self._create()
        target = self.root / "data/example/a.jpg"
        os.chmod(target, 0o644)
        target.write_bytes(b"alpha-imagf")
        with self.assertRaises(RuntimeError) as caught:
            self._verify()
        self.assertIn("bytes differ", str(caught.exception))

    def test_missing_image_fails(self):
        self._create()
        (self.root / "data/example/b.jpg").unlink()
        with self.assertRaises(RuntimeError) as caught:
            self._verify()
        self.assertIn("missing", str(caught.exception))

    def test_missing_reference_fails(self):
        self._create()
        txt_sha = _sha(self.manifest / "image_content_sha256.txt")
        json_sha = _sha(self.manifest / "image_content_record.json")
        os.chmod(self.manifest / "image_content_sha256.txt", 0o644)
        (self.manifest / "image_content_sha256.txt").unlink()
        with self.assertRaises(RuntimeError) as caught:
            verify_image_content(
                self.root,
                self.manifest,
                self.rollup,
                txt_sha,
                json_sha,
                self.freeze_hashes,
                2,
                "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
            )
        self.assertIn("reference is missing", str(caught.exception))

    def test_modified_reference_fails(self):
        self._create()
        path = self.manifest / "image_content_sha256.txt"
        original_hash = _sha(path)
        os.chmod(path, 0o644)
        path.write_bytes(self.payload.replace(b"a.jpg", b"c.jpg"))
        with self.assertRaises(RuntimeError) as caught:
            self._verify(expected_txt_sha256=original_hash)
        self.assertIn("reference file has changed", str(caught.exception))

    def test_modified_ordering_fails(self):
        self._create()
        path = self.manifest / "image_content_sha256.txt"
        os.chmod(path, 0o644)
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(lines[1] + "\n" + lines[0] + "\n", encoding="utf-8")
        record_path = self.manifest / "image_content_record.json"
        os.chmod(record_path, 0o644)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["reference_txt_sha256"] = _sha(path)
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            self._verify(
                expected_txt_sha256=_sha(path),
                expected_json_sha256=_sha(record_path),
            )
        self.assertIn("order", str(caught.exception))

    def test_modified_aggregate_fails(self):
        self._create()
        path = self.manifest / "image_content_record.json"
        os.chmod(path, 0o644)
        record = json.loads(path.read_text(encoding="utf-8"))
        record["aggregate_sha256"] = "1" * 64
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            self._verify(expected_json_sha256=_sha(path))
        self.assertIn("Aggregate rollup differs", str(caught.exception))

    def test_modified_manifest_fails(self):
        self._create()
        path = self.manifest / "train.txt"
        os.chmod(path, 0o644)
        path.write_text("data/example/a.jpg\n# changed\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            self._verify()
        self.assertIn("manifest hash differs", str(caught.exception))

    def test_replaced_reference_files_cannot_authorize_changed_images(self):
        self._create()
        target = self.root / "data/example/a.jpg"
        os.chmod(target, 0o644)
        target.write_bytes(b"changed-image")
        payload, rollup = image_payload(
            self.root, ["data/example/a.jpg"], ["data/example/b.jpg"]
        )
        txt = self.manifest / "image_content_sha256.txt"
        js = self.manifest / "image_content_record.json"
        os.chmod(txt, 0o644)
        os.chmod(js, 0o644)
        txt.write_bytes(payload)
        record = json.loads(js.read_text(encoding="utf-8"))
        record["aggregate_sha256"] = rollup
        record["reference_txt_sha256"] = hashlib.sha256(payload).hexdigest()
        js.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self._verify()

    def test_approved_frozen_reference_matches(self):
        self.assertEqual(assert_image_content_reference(), PINNED_IMAGE_ROLLUP_SHA256)


class HeldOutGuardSourceTests(unittest.TestCase):
    def test_trainers_check_the_reference_before_fit(self):
        root = Path(__file__).resolve().parents[2]
        for relative in (
            "src/corrected_baselines/train.py",
            "src/retraining/train.py",
        ):
            source = (root / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            run_def = next(
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "run"
            )
            calls = []
            for node in ast.walk(run_def):
                if not isinstance(node, ast.Call):
                    continue
                name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                calls.append((node.lineno, name))
            calls.sort()
            names = [name for _, name in calls]
            self.assertIn("assert_image_content_reference", names)
            later = [
                lineno for lineno, name in calls
                if name in {"_run_exp001", "_run_exp002", "fit"}
            ]
            self.assertTrue(later, relative)
            guard = next(
                lineno for lineno, name in calls
                if name == "assert_image_content_reference"
            )
            self.assertLess(guard, min(later))


if __name__ == "__main__":
    unittest.main()
