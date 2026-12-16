"""Local storage of labelled events for later training.

data/events.jsonl        one JSON line per prompt (metadata + label)
data/windows/<id>.npz    landmark history leading up to the prompt (no images)
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("HAIR_DATA", Path(__file__).resolve().parents[2] / "data"))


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
