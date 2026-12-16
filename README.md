# hair

Local webcam detector for hair pulling (trichotillomania) on macOS. Everything
runs on this Mac: video frames are discarded right after analysis, and only
landmark coordinates and your answers are stored.

<a href="docs/demo.mp4"><img src="docs/demo.gif" width="560" alt="Demo: the debug window tracks a sideburn pinch, then the prompt asks whether the detection was accurate"></a>

*Demo with `--debug --prompt`: a sideburn pinch fills the dwell bar, then the prompt appears. Click for the full-quality video.*

## How it detects

Three signals, each of which has to be held for `--dwell` seconds (default 2 s):

| Signal | What the camera sees | Covers |
|---|---|---|
| **Arm posture** | Wrist at head height, elbow raised, hand next to the head | Crown, hairline, back of the head / nape (fingers hidden) |
| **Pinch on scalp** | Thumb and index tips together, above eye level | Front hairline, top of the head |
| **Pinch at sideburn** | Thumb and index tips together, right next to an ear | Sideburns |

Ignored on purpose:

- quick touches like tapping AirPods or scratching (shorter than the dwell time)
- resting your chin or cheek on your hand (elbow down, no pinch)
- both arms up, as in stretching or tying your hair (`suppress_both_arms`)

## The prompt

When it triggers, a prompt appears in the middle of the display with your
frontmost window:

| Key | Meaning | Stored as |
|---|---|---|
| `Y` | Yes, I was pulling | `true` |
| `N` | No, false alarm | `false` |
| `Esc` | Skip | `skip` |

Key presses in the first 0.4 s are ignored, so typing when it pops up won't
answer it. It closes by itself after 30 s (`timeout`). After an answer it waits
10 s (`true`) or 20 s (`false`) before it can trigger again.

## Run

```sh
uv run hair                # run it, Ctrl-C to stop
uv run hair --debug        # camera window with landmarks + live metrics; no prompt, nothing saved (q to quit)
uv run hair --debug --prompt  # camera window and the real prompt; answers are saved
uv run hair --test-prompt  # show the prompt once
uv run hair --list-cameras # cameras; default is the built-in one, never an iPhone
uv run hair --list-sounds  # sound names for --sound (drop .aiff files in ~/Library/Sounds to add your own)
uv run hair --help         # all thresholds are flags, e.g. --dwell 3 --sideburn-dx 0.4
```

| Option | Values |
|---|---|
| `--camera` | camera number or part of its name |
| `--screen` | `focused` (default), `mouse`, or `all` |
| `--sound` | a sound name from `--list-sounds` (default `Pop`), or `none` |

The first run asks for camera access for your terminal app.

### Tuning

Run with `--debug` and act out both real pulls and the things that shouldn't
count. The overlay shows each threshold next to its live value:

- `wrist_high`: wrist height relative to the ears, in shoulder widths (positive = above the ears)
- `elbow_lift`: elbow height relative to the shoulders (positive = above them)
- `dx`: how far the wrist is sideways from the nose
- `pinch`: `scalp`, `sideburn` or `-`

The bar at the bottom fills up while a posture is held. When it would prompt,
the window gets a red border.

## Setup

```sh
uv sync
mkdir -p models
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Data (for training later)

Both are kept out of git.

- `data/events.jsonl`: one line per prompt: label, trigger reason, how long the posture was held, response time, metric names and the thresholds in use
- `data/windows/<id>.npz`: the 10 s of landmarks before each prompt:
  - `pose` (N, 33, 4)
  - `hands` (N, 2, 21, 3)
  - `handedness`
  - per-frame `metrics`
  - per-frame `active`

Set `HAIR_DATA` to store data somewhere else.

## Ideas

- Train a small classifier on the labelled windows to replace the hand-tuned rules
- A global shortcut to record a pull it missed (needs Accessibility permission)
- Menu-bar app with pause/snooze and daily counts

## Menu bar (xbar)

`xbar/hair.1m.py` shows today's count of confirmed pulls in the menu bar
(💈 while the detector runs, 💤 when it doesn't). The menu shows false alarms,
skipped prompts, accuracy, a breakdown by signal, a timeline and the last 7 days.
It uses only the system Python and refreshes every minute.

```sh
ln -s "$PWD/xbar/hair.1m.py" ~/Library/Application\ Support/xbar/plugins/
```
