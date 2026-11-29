"""Default-deny tests for historical held-out evaluation entry points.

These tests do not open, list, or hash the 600-image dataset.
"""

import ast
import importlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.evaluation.held_out_guard import (
    HELD_OUT_PROTOCOL_APPROVED,
    require_held_out_authorization,
)


ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    "evaluate_real_world.py",
    "evaluate_tta.py",
    "evaluate_ensemble.py",
    "evaluate_final_model.py",
    "evaluate_v2_table19.py",
)


def _load(name):
    namespace = {"__name__": "held_out_guard_test", "__file__": str(ROOT / "src/evaluation" / name)}
    source = (ROOT / "src/evaluation" / name).read_text(encoding="utf-8")
    # Execute only after parsing. The modules' historical bodies are functions,
    # so execution defines them and does not read a dataset.
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Call):
            raise AssertionError(f"{name} has module-level execution")
    compiled = compile(source, str(ROOT / "src/evaluation" / name), "exec")
    exec(compiled, namespace)
    return namespace


class HeldOutGuardTests(unittest.TestCase):
    def test_default_and_argument_alone_refuse_before_any_body(self):
        self.assertIs(HELD_OUT_PROTOCOL_APPROVED, False)
        with self.assertRaises(SystemExit) as caught:
            require_held_out_authorization()
        self.assertIn("before dataset access", str(caught.exception))
        with self.assertRaises(SystemExit):
            require_held_out_authorization(approved=True)

    def test_modules_refuse_before_the_historical_body(self):
        for name in MODULES:
            namespace = _load(name)
            called = {"historical": False}

            def historical():
                called["historical"] = True

            namespace["_historical_evaluation"] = historical
            with self.assertRaises(SystemExit) as caught:
                namespace["main"]()
            self.assertIn("before dataset access", str(caught.exception))
            self.assertFalse(called["historical"], name)
            with self.assertRaises(SystemExit):
                namespace["main"](approved=True)
            self.assertFalse(called["historical"], name)

    def test_final_model_source_stops_before_importing_the_dataset_stack(self):
        source = (ROOT / "src/evaluation/evaluate_final_model.py").read_text(encoding="utf-8")
        self.assertIn("raise SystemExit", source.split("import os", 1)[0])

    def test_table19_source_stops_before_dataset_access(self):
        source = (ROOT / "src/evaluation/evaluate_v2_table19.py").read_text(encoding="utf-8")
        self.assertIn("raise SystemExit", source.split("import os", 1)[0])
        self.assertIn("require_held_out_authorization(approved)", source)
        self.assertLess(
            source.index("require_held_out_authorization(approved)"),
            source.index("def _historical_evaluation"),
        )

    def test_both_flags_are_required_before_a_body_can_run(self):
        with patch("src.evaluation.held_out_guard.HELD_OUT_PROTOCOL_APPROVED", True):
            require_held_out_authorization(approved=True)
        with patch("src.evaluation.held_out_guard.HELD_OUT_PROTOCOL_APPROVED", True):
            with self.assertRaises(SystemExit):
                require_held_out_authorization(approved=False)

    def test_imported_functions_and_direct_execution_stop_before_dataset_access(self):
        calls = []
        real_listdir = os.listdir

        def spy_listdir(path, *args, **kwargs):
            text = os.fspath(path)
            calls.append(text)
            if "real_test_dataset" in text:
                raise AssertionError(text)
            return real_listdir(path, *args, **kwargs)

        guarded = (
            "src.evaluation.evaluate_real_world",
            "src.evaluation.evaluate_tta",
            "src.evaluation.evaluate_ensemble",
            "src.evaluation.evaluate_final_model",
            "src.evaluation.evaluate_v2_table19",
        )
        hidden = ("load_index", "resolve_class_dir", "eval_single_pass", "eval_ensemble", "load_images", "DATASET_PATH")
        with patch("os.listdir", spy_listdir):
            for name in guarded:
                module = importlib.import_module(name)
                for attribute in hidden:
                    self.assertFalse(hasattr(module, attribute), name + " " + attribute)
                for call in (
                    module.main,
                    lambda module=module: module.main(approved=True),
                    module._historical_evaluation,
                    lambda module=module: module._historical_evaluation(approved=True),
                ):
                    with self.assertRaises(SystemExit) as caught:
                        call()
                    self.assertIn("before dataset access", str(caught.exception))
            source = (ROOT / "src/evaluation/evaluate_v2_table19.py").read_text(encoding="utf-8")
            namespace = {"__name__": "__main__", "__file__": str(ROOT / "src/evaluation/evaluate_v2_table19.py")}
            with self.assertRaises(SystemExit) as caught:
                exec(compile(source, namespace["__file__"], "exec"), namespace)
            self.assertIn("before dataset access", str(caught.exception))
        self.assertTrue(all("real_test_dataset" not in text for text in calls))


class TrainingReachabilityTests(unittest.TestCase):
    def test_training_preflight_and_test_imports_do_not_reach_held_out_scripts(self):
        forbidden = {
            "src.evaluation.evaluate_rembg",
            "src.data_audit.check_duplicates",
            "src.corrected_baselines.preflight",
            "results.final_dataset_audit.run_audit",
            "results.real_world_dataset_eval.run_eval",
            "results.november_600_missing_checkpoints.evaluate_missing",
        }
        roots = [
            ROOT / "src/corrected_baselines/train.py",
            ROOT / "src/retraining/train.py",
            ROOT / "src/retraining/frozen_split_preflight.py",
            ROOT / "src/retraining/preflight.py",
        ]
        roots.extend(path for path in (ROOT / "src").rglob("test_*.py"))
        seen = set()
        pending = [path.resolve() for path in roots]
        while pending:
            path = pending.pop()
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
            for module in modules:
                self.assertNotIn(module, forbidden, str(path))
                relative = Path(*module.split(".")).with_suffix(".py")
                candidate = ROOT / relative
                package = ROOT / Path(*module.split(".")) / "__init__.py"
                if candidate.is_file():
                    pending.append(candidate.resolve())
                elif package.is_file():
                    pending.append(package.resolve())

    def test_historical_training_scripts_name_the_held_out_set_only_in_the_docstring(self):
        for relative in (
            "src/training/train_realwaste_finetune.py",
            "src/training/train_object_centric.py",
            "src/training/train_garbage_finetune.py",
        ):
            source = (ROOT / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            body = source.split('"""', 2)[2]
            self.assertNotIn("real_test_dataset", body, relative)
            self.assertIn("real_test_dataset", ast.get_docstring(tree), relative)

    def test_review_pairs_refuses_a_held_out_path_before_opening_it(self):
        source = (
            ROOT / "results/retraining_2026/audit/EXP-007_realwaste_validation_near_duplicates/review_pairs.py"
        ).read_text(encoding="utf-8")
        function = source.split("def open_gray", 1)[1].split("def main", 1)[0]
        self.assertLess(function.index("Refusing held-out path"), function.index("Image.open"))


if __name__ == "__main__":
    unittest.main()
