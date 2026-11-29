"""Write the freeze-ready EXP-005 manifest. It does not set the freeze flag."""

from src.exp005_proposed_2026_11_26.data import prepare_training_manifest


def main():
    summary = prepare_training_manifest()
    print(summary["status"], summary["training_images"], summary["manifest_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
