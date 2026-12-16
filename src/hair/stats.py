"""Numbers from data/events.jsonl and data/versions.jsonl for the menu-bar app (no AppKit in here)."""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime

from . import store


@dataclass
class Counts:
    pulls: int = 0  # answered yes
    false: int = 0  # answered no
    skipped: int = 0  # skipped, timed out or errored

    @property
    def total(self):
        return self.pulls + self.false + self.skipped


def count(events) -> Counts:
    c = Counter(str(e.get("label")) for e in events)
    return Counts(c["true"], c["false"], len(events) - c["true"] - c["false"])


def load_events() -> list[dict]:
    """Events with a parsed "_dt". Unreadable lines are skipped."""
    path = store.DATA_DIR / "events.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        try:
            ev = json.loads(line)
            ev["_dt"] = datetime.fromisoformat(ev["ts"])
        except (ValueError, KeyError):
            continue
        events.append(ev)
    return events


def today_counts(events, today: date | None = None) -> Counts:
    today = today or date.today()
    return count([e for e in events if e["_dt"].date() == today])


def _config_changes(old: dict, new: dict) -> list[list]:
    """[[name, old, new], ...] for thresholds that differ between two versions."""
    return [[k, old[k], v] for k, v in new.items() if k in old and old[k] != v]


def payload(events=None) -> dict:
    """Everything the stats window draws; the aggregation by hour/day/week/month happens there."""
    events = load_events() if events is None else events
    versions = store.load_versions()
    out_versions = []
    for i, v in enumerate(versions):
        out_versions.append(
            {
                "id": v["ts"],
                "t": v["ts"],
                "version": v["version"],
                "git": v.get("git"),
                "dirty": bool(v.get("dirty")),
                "subject": v.get("subject") or "",
                "note": v.get("note") or "",
                "changes": _config_changes(versions[i - 1].get("config", {}), v.get("config", {})) if i else [],
                "first": i == 0,
            }
        )
    return {
        "events": [
            {"t": e["ts"], "label": str(e.get("label")), "reason": e.get("reason", "?"), "v": e.get("detector_version")}
            for e in sorted(events, key=lambda e: e["_dt"])
        ],
        "versions": out_versions,
        "now": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }
