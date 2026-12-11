"""Run the isolated study: preflight, then six fresh processes, then analysis.

Training starts only when the preflight report decision is GO.
"""

import argparse
import json
import subprocess
import sys

from src.exp012_frozen_492_2026_12_03.protocol import CONFIGS, PREFLIGHT_REPORT, STUDY_ID


def run_module(name, extra=None):
    command = [sys.executable, "-m", name, *(extra or [])]
    completed = subprocess.run(command, check=False)
    return completed.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the isolated frozen-split EXP-012 study.")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.train_only:
        code = run_module("src.exp012_frozen_492_2026_12_03.preflight")
        if code != 0:
            return code
    report = json.loads(PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    if report.get("decision") != "GO" or report.get("study_id") != STUDY_ID:
        print("Refusing to train because the preflight decision is not GO.")
        return 2
    for config in CONFIGS:
        code = run_module(
            "src.exp012_frozen_492_2026_12_03.train",
            ["--config", config["id"]],
        )
        if code != 0:
            print(f"Stopping after {config['id']} returned {code}")
            return code
    return run_module("src.exp012_frozen_492_2026_12_03.analyze")


if __name__ == "__main__":
    sys.exit(main())
