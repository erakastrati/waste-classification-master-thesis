"""Atomic writes, progress, and path guards. Never opens held-out images here."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .detect import guard
from .protocol import FORBIDDEN_OUTPUTS, HELD_OUT_MARKERS, PROJECT_ROOT


def refuse_held_out(path: Path | str) -> Path:
    return guard(path)


def assert_isolated_output(output_dir: Path) -> None:
    text = output_dir.as_posix()
    for forbidden in FORBIDDEN_OUTPUTS:
        if forbidden in text:
            raise RuntimeError(f"Refusing to write into historical audit: {output_dir}")
    for marker in HELD_OUT_MARKERS:
        if marker in text.lower():
            raise RuntimeError(f"Output directory looks like a held-out path: {output_dir}")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def write_progress(output_dir: Path, stage: str, done: int, total: int, extra: dict | None = None) -> None:
    payload = {
        "stage": stage,
        "done": done,
        "total": total,
        "fraction": (done / total) if total else 1.0,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload.update(extra)
    atomic_write_json(output_dir / "progress.json", payload)


def load_status(output_dir: Path) -> dict:
    path = output_dir / "stage_status.json"
    if not path.is_file():
        return {"completed": [], "allow_held_out": False}
    return json.loads(path.read_text(encoding="utf-8"))


def mark_complete(output_dir: Path, stage: str, extra: dict | None = None) -> None:
    status = load_status(output_dir)
    completed = list(status.get("completed") or [])
    if stage not in completed:
        completed.append(stage)
    status["completed"] = completed
    status["last_stage"] = stage
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    if extra:
        status.update(extra)
    atomic_write_json(output_dir / "stage_status.json", status)


def rss_mb() -> float:
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if usage > 10**9:
        return usage / (1024 * 1024)
    if usage > 10**7:
        return usage / (1024 * 1024)
    return usage / 1024


def relative(path: Path | str) -> str:
    path = Path(path)
    if path.is_absolute():
        return path.relative_to(PROJECT_ROOT).as_posix()
    return path.as_posix()
