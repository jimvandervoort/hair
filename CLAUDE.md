# CLAUDE.md

Personal, local-only webcam detector for hair pulling (trichotillomania) on
macOS. See README.md for usage.

## Commands

- `uv run hair --debug`: try changes live. Shows no prompt and stores nothing
  (add `--prompt` to get the real prompt and stored answers alongside the window).
- `uv run hair --test-prompt`: check the prompt UI on its own.
- `uv run python -c "import hair.detector, hair.prompt"`: quick import check.
- No test suite yet. Check rule changes by building synthetic pose arrays and
  calling `evaluate()` (fill `nan_pose()` / `nan_hands()`, set the landmark
  indices used in the rules).

## Layout

- `src/hair/detector.py`: camera loop, MediaPipe Pose + Hand landmarkers (VIDEO
  mode), rule evaluation (`evaluate`), dwell timer, prompt handling, debug overlay.
  `Config` holds every threshold; each float field becomes a CLI flag.
- `src/hair/prompt.py`: AppKit (PyObjC) prompt. Runs as a **separate process**,
  because AppKit needs the main thread and OpenCV's window uses it in the
  detector. It prints exactly one JSON line to stdout and exits with `os._exit`.
- `src/hair/cameras.py`: maps camera names to OpenCV indices using
  the same list OpenCV's AVFoundation backend numbers from: video + muxed devices
  sorted by `uniqueID`, not the system order. The default is the built-in camera, so an iPhone (Continuity
  Camera) is never picked by accident.
- `xbar/hair.1m.py`: xbar menu-bar plugin with daily stats from `events.jsonl` (system Python 3.9, stdlib only).
- `src/hair/store.py`: `data/events.jsonl` plus a `data/windows/<id>.npz` per event.
- `models/`: MediaPipe `.task` files, downloaded, git-ignored (URLs in README).

## Conventions and gotchas

- All rule distances are in **shoulder widths**, so they don't depend on how
  far the user sits from the camera. Image y points down: "higher" means smaller y.
- The detector analyses the un-mirrored frame. Only the debug display is flipped.
- Pose wrist and elbow are the main signal on purpose: the user pulls at the
  nape, where the fingers are hidden from the camera. Finger rules require a
  thumb-index pinch, so plain touches don't trigger.
- PyObjC: Python-only helpers on `NSObject` subclasses need `@objc.python_method`.
  The key-monitor handler is a lambda, not an ObjC selector.
- The prompt picks the display with the frontmost app's window (via
  `CGWindowListCopyWindowInfo`) **before** activating itself.
- If you add or change metrics, update `METRIC_NAMES`. Each event stores its
  own `metric_names` and `config`, so older data stays readable.
- `data/` holds personal health data: never commit it, and never send it anywhere.
- Use `uv` for everything (`uv add`, `uv run`).
