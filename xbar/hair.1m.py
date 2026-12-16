#!/usr/bin/python3
# <xbar.title>hair</xbar.title>
# <xbar.desc>Today's hair-pulling detections and how you answered them.</xbar.desc>
# <xbar.author>Jim van der Voort</xbar.author>
# <xbar.dependencies>python3</xbar.dependencies>
#
# Reads data/events.jsonl from the hair repo (found through this file's symlink,
# or $HAIR_DATA). Standard library only, compatible with the system Python 3.9.

import json
import os
import subprocess
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("HAIR_DATA", REPO / "data"))
EVENTS = DATA_DIR / "events.jsonl"
DAYS_BACK = 7


def load_events():
    if not EVENTS.exists():
        return []
    events = []
    for line in EVENTS.read_text().splitlines():
        try:
            ev = json.loads(line)
            ev["_dt"] = datetime.fromisoformat(ev["ts"])
            events.append(ev)
        except (ValueError, KeyError):
            continue
    return events


def detector_running():
    try:
        out = subprocess.run(
            ["/usr/bin/pgrep", "-f", str(REPO / ".venv/bin/hair")],
            capture_output=True,
            text=True,
        )
        return out.returncode == 0
    except OSError:
        return False


def counts(events):
    c = Counter(str(e.get("label")) for e in events)
    pulls, false = c["true"], c["false"]
    unanswered = len(events) - pulls - false
    return pulls, false, unanswered


def precision(pulls, false):
    answered = pulls + false
    return f"{100 * pulls / answered:.0f}%" if answered else "–"


def main():
    events = load_events()
    today = date.today()
    todays = [e for e in events if e["_dt"].date() == today]
    pulls, false, unanswered = counts(todays)
    running = detector_running()

    # Menu bar title
    icon = "💈" if running else "💤"
    print(f"{icon} {pulls}" if todays else icon)
    print("---")

    print(f"Today | size=13")
    print(f"Pulls (yes): {pulls} | color=#d9534f" if pulls else "Pulls (yes): 0")
    print(f"False alarms (no): {false}")
    print(f"Skipped / no answer: {unanswered}")
    print(f"Prompts: {len(todays)}  ·  accuracy {precision(pulls, false)}")

    pull_times = [e["_dt"] for e in todays if str(e.get("label")) == "true"]
    if pull_times:
        last = max(pull_times)
        mins = int((datetime.now() - last).total_seconds() // 60)
        ago = f"{mins} min ago" if mins < 60 else f"{mins // 60} h {mins % 60} min ago"
        print(f"Last pull: {last:%H:%M} ({ago})")

    if todays:
        print("By signal")
        by_reason = {}
        for e in todays:
            by_reason.setdefault(e.get("reason", "?"), []).append(e)
        for reason, evs in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
            p, f, u = counts(evs)
            print(f"--{reason}: {p} yes · {f} no · {u} skipped")

        print("Timeline")
        marks = {"true": "🔴", "false": "⚪️"}
        for e in sorted(todays, key=lambda e: e["_dt"], reverse=True):
            label = str(e.get("label"))
            print(f"--{marks.get(label, '⚫️')} {e['_dt']:%H:%M}  {e.get('reason', '?')} | font=Menlo size=12")

    print("---")
    print(f"Last {DAYS_BACK} days")
    for i in range(DAYS_BACK):
        d = today - timedelta(days=i)
        evs = [e for e in events if e["_dt"].date() == d]
        if not evs:
            continue
        p, f, u = counts(evs)
        name = "Today" if i == 0 else f"{d:%a %d %b}"
        print(f"--{name:<10}  {p:>3} yes  {f:>3} no  {u:>3} skip  {precision(p, f):>4} | font=Menlo size=12")

    print("---")
    print("Detector running" if running else "Detector not running | color=gray")
    print(f"Open data folder | shell=/usr/bin/open param1={DATA_DIR} terminal=false")
    print("Refresh | refresh=true")


if __name__ == "__main__":
    main()
