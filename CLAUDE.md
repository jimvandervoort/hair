# CLAUDE.md

Personal, local-only webcam detector for hair pulling (trichotillomania) on
macOS. See README.md for usage.

## Commands

- `uv run hair-app`: the menu-bar app from source. `make build` builds `dist/Hair.app`;
  `make update` also installs it to `~/Applications` and restarts a running copy.
- `uv run hair --version`: current detection version id and git build.
- `uv run hair --debug`: try changes live. Shows no prompt and stores nothing
  (add `--prompt` to get the real prompt and stored answers alongside the window).
- `uv run hair --test-prompt`: check the prompt UI on its own.
- `uv run python -c "import hair.detector, hair.prompt"`: quick import check.
- No test suite yet. Check rule changes by building synthetic pose arrays and
  calling `evaluate()` (fill `nan_pose()` / `nan_hands()`, set the landmark
  indices used in the rules).

## Layout

- `src/hair/detector.py`: `Engine` (frame -> landmarks -> rules -> dwell -> prompt -> stored event; shared by
  CLI and app), MediaPipe Pose + Hand landmarkers (VIDEO mode), rule evaluation (`evaluate`),
  `detection_version`, the CLI loop and debug overlay (`draw`). `Config` holds every threshold; each float
  field becomes a CLI flag.
- `src/hair/app.py`: menu-bar app. AppKit on the main thread (status item, popover = debug view, right-click
  menu), the camera/Engine loop in a `Worker` thread, the prompt in-process (`InProcessPrompter`).
- `src/hair/prompt.py`: AppKit (PyObjC) prompt. `present()` shows it inside a running app; `show()` is the
  standalone process used by the CLI, which prints exactly one JSON line to stdout and exits with `os._exit`
  (AppKit needs the main thread and the CLI's OpenCV window uses it).
- `src/hair/stats.py`, `stats_window.py`, `stats.html`: numbers from the data files and the stats window
  (WKWebView, vanilla JS/SVG, no external libraries). Aggregation by hour/day/week/month happens in the page.
- `src/hair/version.py`: bytecode hash for the detection version and the git build info.
- `src/hair/paths.py`: models and data dir, in the repo or inside the bundle.
- `src/hair/cameras.py`: maps camera names to OpenCV indices using
  the same list OpenCV's AVFoundation backend numbers from: video + muxed devices
  sorted by `uniqueID`, not the system order. The default is the built-in camera, so an iPhone (Continuity
  Camera) is never picked by accident.
- `src/hair/store.py`: `data/events.jsonl`, a `data/windows/<id>.npz` per event, `data/versions.jsonl`.
- `packaging/`: PyInstaller spec, entry point and `build.sh` for `dist/Hair.app`.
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
- **Detection version:** `detection_version()` hashes `evaluate`, `extract`, `Dwell.update`, the uppercase
  constants of `detector.py`, `METRIC_NAMES`, the effective `Config` and the model files. If you add a new
  function or constant that changes what counts as pulling, add it there, or changes won't be marked.
  It uses bytecode (no source in the packaged app), so it is tied to the Python minor version.
- **Packaged app:** `packaging/entry.py` stubs `matplotlib` (mediapipe imports it for drawing helpers we
  don't use; the real one rebuilds a font cache on every launch of a bundle). The spec collects
  `libmediapipe.dylib` explicitly (loaded through `importlib.resources`, invisible to import analysis),
  bundles `models/` and `stats.html`, and bakes the data dir and git build into `Info.plist`.
- **App threads:** AppKit only on the main thread. The worker reaches it with `AppHelper.callAfter`; the
  popover pulls the latest JPEG with a timer, and the worker only renders the overlay while it is open.
