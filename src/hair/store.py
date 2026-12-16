"""Local storage of labelled events for later training.

data/events.jsonl        one JSON line per prompt (metadata + label)
data/windows/<id>.npz    landmark history leading up to the prompt (no images)
data/versions.jsonl      one line each time the detection logic differs from the previous run
"""

import json
import os
import threading
from datetime import datetime

import numpy as np

from .paths import DATA_DIR


def new_event_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]


def save_window(event_id: str, frames: list[dict]) -> str:
    """frames: list of per-frame dicts from the detector's ring buffer."""
    wdir = DATA_DIR / "windows"
    wdir.mkdir(parents=True, exist_ok=True)
    path = wdir / f"{event_id}.npz"
    np.savez_compressed(
        path,
        t=np.array([f["t"] for f in frames], dtype=np.float64),
        pose=np.stack([f["pose"] for f in frames]).astype(np.float32),  # (N, 33, 4) x,y,z,visibility
        hands=np.stack([f["hands"] for f in frames]).astype(np.float32),  # (N, 2, 21, 3)
        handedness=np.stack([f["handedness"] for f in frames]).astype(np.int8),  # (N, 2) -1/0=Left/1=Right
        metrics=np.stack([f["metrics"] for f in frames]).astype(np.float32),  # (N, len(METRIC_NAMES))
        active=np.array([f["active"] for f in frames], dtype=bool),
    )
    return str(path.relative_to(DATA_DIR))


def append_event(record: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "events.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")


def load_events() -> list[dict]:
    path = DATA_DIR / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# -- detection versions ------------------------------------------------------
# The engine (worker thread) appends, the stats window (main thread) edits notes.

_versions_lock = threading.Lock()


def _versions_path():
    return DATA_DIR / "versions.jsonl"


def _read_versions() -> list[dict]:
    path = _versions_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def load_versions() -> list[dict]:
    with _versions_lock:
        return _read_versions()


def record_version(record: dict) -> bool:
    """Append record unless the latest recorded version is the same. True if appended."""
    with _versions_lock:
        known = _read_versions()
        if known and known[-1]["version"] == record["version"]:
            return False
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(_versions_path(), "a") as fh:
            fh.write(json.dumps(record) + "\n")
        return True


def set_version_note(ts: str, note: str) -> None:
    """Set the free-text note of the version recorded at ts."""
    with _versions_lock:
        versions = _read_versions()
        for v in versions:
            if v.get("ts") == ts:
                v["note"] = note
        tmp = _versions_path().with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(v) + "\n" for v in versions))
        os.replace(tmp, _versions_path())
