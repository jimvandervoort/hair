"""Webcam hair-pulling detector.

Watches the whole arm (MediaPipe Pose) rather than only fingers, so it also
works when the hand is behind the head where the camera can't see the fingers.
Fingers are used as an extra signal when they are visible (pinch on the scalp
or at the sideburns).

When the posture is held for --dwell seconds, a centered prompt asks whether
you were pulling; the answer plus the landmark history is stored in data/.
No images are stored.
"""

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from . import cameras, store, version
from .paths import MODELS

# Pose landmark indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, MOUTH_L, MOUTH_R = 0, 2, 5, 7, 8, 9, 10
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
# Hand landmark indices
H_WRIST, H_THUMB_TIP, H_INDEX_TIP, H_MIDDLE_MCP = 0, 4, 8, 9

METRIC_NAMES = [
    "l_wrist_high", "l_elbow_lift", "l_wrist_dx", "l_hit",
    "r_wrist_high", "r_elbow_lift", "r_wrist_dx", "r_hit",
    "hand_zone",
]


@dataclass
class Config:
    # All distances are in shoulder widths, so they don't depend on how far you sit.
    wrist_high: float = -0.30  # wrist at most this far below ear level (positive = above ears)
    elbow_lift: float = 0.30  # elbow at least this high above the shoulders (excludes leaning on an arm)
    wrist_dx: float = 1.00  # wrist horizontally within this distance of the nose
    pinch: float = 0.40  # thumb-index tip distance, in hand sizes
    scalp_above_eyes: float = 0.10  # fingertip must be this far above the eyes
    scalp_dx: float = 0.90
    sideburn_dx: float = 0.30  # pinch horizontally within this distance of an ear
    sideburn_above: float = 0.35  # ...from this far above the ear
    sideburn_below: float = 0.30  # ...to this far below it
    sideburn_above_mouth: float = 0.10  # pinch at least this far above the mouth (excludes chin/jaw touches)
    suppress_both_arms: bool = True  # both arms up = stretching / tying hair
    dwell: float = 2.0  # seconds the posture must be held
    grace: float = 0.6  # tolerated signal dropout while dwelling
    cooldown_true: float = 10.0
    cooldown_false: float = 20.0
    window: float = 10.0  # seconds of landmark history stored per event


@dataclass
class Signal:
    active: bool
    reason: str
    metrics: np.ndarray


def nan_pose():
    return np.full((33, 4), np.nan, dtype=np.float32)


def nan_hands():
    return np.full((2, 21, 3), np.nan, dtype=np.float32)


def extract(pose_res, hand_res):
    pose = nan_pose()
    if pose_res.pose_landmarks:
        pose = np.array(
            [[p.x, p.y, p.z, p.visibility if p.visibility is not None else np.nan] for p in pose_res.pose_landmarks[0]],
            dtype=np.float32,
        )
    hands = nan_hands()
    handed = np.full(2, -1, dtype=np.int8)
    for i, lms in enumerate(hand_res.hand_landmarks[:2]):
        hands[i] = [[p.x, p.y, p.z] for p in lms]
        handed[i] = 0 if hand_res.handedness[i][0].category_name == "Left" else 1
    return pose, hands, handed


def evaluate(pose, hands, cfg: Config) -> Signal:
    m = np.full(len(METRIC_NAMES), np.nan, dtype=np.float32)
    if np.isnan(pose[0, 0]):
        return Signal(False, "no person", m)
    xy = pose[:, :2]
    s = float(np.linalg.norm(xy[L_SH] - xy[R_SH]))
    if s < 0.05:
        return Signal(False, "too far / sideways", m)
    ear_y = float(np.mean(xy[[L_EAR, R_EAR], 1]))
    eye_y = float(np.mean(xy[[L_EYE, R_EYE], 1]))
    mouth_y = float(np.mean(xy[[MOUTH_L, MOUTH_R], 1]))
    sh_y = float(np.mean(xy[[L_SH, R_SH], 1]))
    head_x = float(xy[NOSE, 0])

    hits = []
    for k, (side, wi, ei) in enumerate((("left", L_WR, L_EL), ("right", R_WR, R_EL))):
        wrist_high = (ear_y - xy[wi, 1]) / s
        elbow_lift = (sh_y - xy[ei, 1]) / s
        wrist_dx = abs(xy[wi, 0] - head_x) / s
        hit = wrist_high > cfg.wrist_high and elbow_lift > cfg.elbow_lift and wrist_dx < cfg.wrist_dx
        m[k * 4 : k * 4 + 4] = (wrist_high, elbow_lift, wrist_dx, hit)
        if hit:
            hits.append(side)

    # 0 = none, 1 = pinch on scalp, 2 = pinch at sideburn (next to an ear)
    hand_zone = 0
    for h in hands:
        if np.isnan(h[0, 0]):
            continue
        size = float(np.linalg.norm(h[H_WRIST, :2] - h[H_MIDDLE_MCP, :2])) or 1e-6
        pinch = float(np.linalg.norm(h[H_THUMB_TIP, :2] - h[H_INDEX_TIP, :2])) / size
        if pinch >= cfg.pinch:
            continue
        tip = (h[H_THUMB_TIP, :2] + h[H_INDEX_TIP, :2]) / 2
        if (eye_y - tip[1]) / s > cfg.scalp_above_eyes and abs(tip[0] - head_x) / s < cfg.scalp_dx:
            hand_zone = 1
            break
        if (mouth_y - tip[1]) / s < cfg.sideburn_above_mouth:
            continue  # chin / jaw: touching the face, not the hairline
        for ear in (xy[L_EAR], xy[R_EAR]):
            dy = (tip[1] - ear[1]) / s  # positive = below the ear
            if abs(tip[0] - ear[0]) / s < cfg.sideburn_dx and -cfg.sideburn_above < dy < cfg.sideburn_below:
                hand_zone = 2
    m[8] = hand_zone

    if cfg.suppress_both_arms and len(hits) == 2:
        return Signal(False, "both arms up (ignored)", m)
    if hand_zone == 1:
        return Signal(True, "Pinch on scalp", m)
    if hand_zone == 2:
        return Signal(True, "Pinch at sideburn", m)
    if hits:
        return Signal(True, f"{hits[0].capitalize()} hand raised at head", m)
    return Signal(False, "", m)


class Dwell:
    def __init__(self, grace):
        self.grace = grace
        self.start = None
        self.last = None

    def update(self, active, now):
        if active:
            if self.start is None:
                self.start = now
            self.last = now
        elif self.start is not None and now - self.last > self.grace:
            self.start = None
        return 0.0 if self.start is None else self.last - self.start

    def reset(self):
        self.start = None


MODEL_FILES = ["pose_landmarker_full.task", "hand_landmarker.task"]


def detection_version(cfg: Config) -> str:
    """Id of the detection logic: rule bytecode, landmark constants, thresholds, models.

    Changes when evaluate/extract/Dwell change, a constant like L_SH or a Config value
    differs (also via a CLI flag), or a model file is swapped. Not for comments or
    docstrings, nor for the prompt, cooldowns or storage code.
    """
    constants = {k: v for k, v in sorted(globals().items()) if k.isupper() and isinstance(v, (int, float, str, list, tuple))}
    constants.pop("MODEL_FILES")
    return version.digest(
        evaluate, extract, Dwell.update, constants, METRIC_NAMES, asdict(cfg), *[MODELS / m for m in MODEL_FILES]
    )


def list_sounds() -> list[str]:
    """Names NSSound.soundNamed_ finds: user, local and system Sounds folders."""
    dirs = [Path.home() / "Library/Sounds", Path("/Library/Sounds"), Path("/System/Library/Sounds")]
    exts = {".aiff", ".aif", ".wav", ".caf", ".mp3", ".m4a"}
    return sorted({f.stem for d in dirs if d.is_dir() for f in d.iterdir() if f.suffix.lower() in exts})


def launch_prompt(reason, sound, screen):
    return subprocess.Popen(
        [sys.executable, "-m", "hair.prompt", "--reason", reason, "--sound", sound, "--screen", screen],
        stdout=subprocess.PIPE,
        text=True,
    )


def read_prompt(proc):
    out, _ = proc.communicate()
    for line in reversed(out.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {"label": "error", "response_s": None, "via": f"exit {proc.returncode}"}


class SubprocessPrompter:
    """Runs the prompt as its own process (the CLI: its main thread belongs to OpenCV)."""

    def __init__(self, sound, screen):
        self.sound, self.screen = sound, screen
        self.proc = None

    def start(self, reason):
        self.proc = launch_prompt(reason, self.sound, self.screen)

    def poll(self):
        """The answer once the prompt has closed, else None."""
        if self.proc is None or self.proc.poll() is None:
            return None
        proc, self.proc = self.proc, None
        return read_prompt(proc)

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


@dataclass
class Step:
    pose: np.ndarray
    hands: np.ndarray
    sig: Signal
    dwell_s: float
    status: str
    flash: bool  # debug dry run just "triggered"


class Engine:
    """Camera frame in; landmarks, rules, dwell, prompt and stored event out.

    prompter needs start(reason), poll() -> answer dict or None, and close().
    dry_run: when the dwell completes, only flash and print; no prompt, nothing stored.
    """

    def __init__(self, cfg: Config, fps: float, prompter, dry_run: bool = False):
        self.cfg, self.prompter, self.dry_run = cfg, prompter, dry_run
        base = mp.tasks.BaseOptions
        vis = mp.tasks.vision
        self.pose_lm = vis.PoseLandmarker.create_from_options(
            vis.PoseLandmarkerOptions(
                base_options=base(model_asset_path=str(MODELS / MODEL_FILES[0])),
                running_mode=vis.RunningMode.VIDEO,
                num_poses=1,
            )
        )
        self.hand_lm = vis.HandLandmarker.create_from_options(
            vis.HandLandmarkerOptions(
                base_options=base(model_asset_path=str(MODELS / MODEL_FILES[1])),
                running_mode=vis.RunningMode.VIDEO,
                num_hands=2,
            )
        )
        self.buf = deque(maxlen=int(cfg.window * fps) + 1)
        self.dwell = Dwell(cfg.grace)
        self.t0 = time.monotonic()
        self.cooldown_until = 0.0
        self.flash_until = 0.0
        self.pending = None  # event record waiting for the prompt's answer
        self.version = detection_version(cfg)
        self.build = version.build_info()
        if not dry_run:
            self._record_version()

    def _record_version(self):
        """Note in versions.jsonl when this run's detection differs from the previous run's."""
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "version": self.version,
            "git": self.build.get("git"),
            "dirty": self.build.get("dirty"),
            "subject": self.build.get("subject"),
            "config": asdict(self.cfg),
            "metric_names": METRIC_NAMES,
            "note": "",
        }
        if store.record_version(record):
            print(f"Detection version {self.version} ({self.build.get('git', 'no git')}): new, noted in versions.jsonl", flush=True)

    def reset(self):
        """Forget the recent past, e.g. after the camera was off."""
        self.buf.clear()
        self.dwell.reset()

    def close(self):
        self.prompter.close()
        self.pose_lm.close()
        self.hand_lm.close()

    def step(self, frame) -> Step:
        cfg = self.cfg
        loop_start = time.monotonic()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((loop_start - self.t0) * 1000)
        pose, hands, handed = extract(self.pose_lm.detect_for_video(img, ts_ms), self.hand_lm.detect_for_video(img, ts_ms))
        sig = evaluate(pose, hands, cfg)
        now = time.monotonic()
        self.buf.append({"t": now - self.t0, "pose": pose, "hands": hands, "handedness": handed, "metrics": sig.metrics, "active": sig.active})
        dwell_s = self.dwell.update(sig.active, now)

        ans = self.prompter.poll() if self.pending else None
        if ans is not None:
            rec, self.pending = self.pending, None
            rec.update(label=ans["label"], response_s=ans["response_s"], via=ans["via"], phrase=ans.get("phrase"))
            store.append_event(rec)
            print(f"{rec['id']}  {rec['reason']:<32} -> {ans['label']}", flush=True)
            self.cooldown_until = now + (cfg.cooldown_true if ans["label"] == "true" else cfg.cooldown_false)
            self.dwell.reset()
        elif not self.pending and now >= self.cooldown_until and dwell_s >= cfg.dwell and self.dry_run:
            print(f"would prompt: {sig.reason} for {dwell_s:.1f} s", flush=True)
            self.flash_until = now + 1.5
            self.cooldown_until = now + 3.0
            self.dwell.reset()
        elif not self.pending and now >= self.cooldown_until and dwell_s >= cfg.dwell:
            eid = store.new_event_id()
            self.pending = {
                "id": eid,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "trigger": "auto",
                "reason": sig.reason,
                "dwell_s": round(dwell_s, 2),
                "detector_version": self.version,
                "build": self.build.get("git"),
                "window": store.save_window(eid, list(self.buf)),
                "metric_names": METRIC_NAMES,
                "config": asdict(cfg),
            }
            self.prompter.start(f"{sig.reason} for {dwell_s:.1f} s")

        if self.pending:
            status = "PROMPT OPEN"
        elif now < self.flash_until:
            status = "TRIGGERED (would prompt)"
        elif now < self.cooldown_until:
            status = f"cooldown {self.cooldown_until - now:.0f} s"
        else:
            status = f"dwell {dwell_s:.1f}/{cfg.dwell} s"
        return Step(pose, hands, sig, dwell_s, status, now < self.flash_until)


def open_camera(spec):
    """Open the camera named by spec (None = built-in). Returns (capture, name)."""
    index, name = cameras.resolve(spec)
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open camera.")
    return cap, name


def draw(frame, pose, hands, sig: Signal, dwell_s, cfg, status, flash=False):
    h, w = frame.shape[:2]

    def pt(p):
        return int(p[0] * w), int(p[1] * h)

    if not np.isnan(pose[0, 0]):
        for a, b in ((L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR)):
            cv2.line(frame, pt(pose[a]), pt(pose[b]), (200, 200, 200), 2)
        for i in (NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR):
            vis = pose[i, 3]
            color = (0, 200, 0) if (np.isnan(vis) or vis > 0.5) else (0, 120, 255)
            cv2.circle(frame, pt(pose[i]), 5, color, -1)
    for hd in hands:
        if np.isnan(hd[0, 0]):
            continue
        for p in hd:
            cv2.circle(frame, pt(p), 2, (255, 200, 0), -1)
        cv2.line(frame, pt(hd[H_THUMB_TIP]), pt(hd[H_INDEX_TIP]), (255, 0, 255), 2)

    m = sig.metrics
    lines = [
        f"L  wrist_high {m[0]:+.2f} (>{cfg.wrist_high})  elbow_lift {m[1]:+.2f} (>{cfg.elbow_lift})  dx {m[2]:.2f} (<{cfg.wrist_dx})",
        f"R  wrist_high {m[4]:+.2f} (>{cfg.wrist_high})  elbow_lift {m[5]:+.2f} (>{cfg.elbow_lift})  dx {m[6]:.2f} (<{cfg.wrist_dx})",
        f"pinch: {['-', 'scalp', 'sideburn'][int(m[8])] if not np.isnan(m[8]) else '-'}   {sig.reason}",
        status,
    ]
    # Mirrored display is easier to read; text is drawn after flipping.
    frame[:] = cv2.flip(frame, 1)
    for i, t in enumerate(lines):
        # Outline = black copies at the same thickness: OpenCV 5 spaces thicker text wider, so a
        # thick outline drifts away from the white text.
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            cv2.putText(frame, t, (10 + dx, 22 + i * 20 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(frame, t, (10, 22 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    frac = min(dwell_s / cfg.dwell, 1.0)
    cv2.rectangle(frame, (10, h - 20), (10 + int((w - 20) * frac), h - 8), (0, 0, 255) if sig.active else (120, 120, 120), -1)
    cv2.rectangle(frame, (10, h - 20), (w - 10, h - 8), (255, 255, 255), 1)
    if flash:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)


def parse_args(argv=None, strict=True):
    """Returns (args, cfg); every float in Config is also a flag."""
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", help="camera index or part of its name (default: built-in camera)")
    p.add_argument("--list-cameras", action="store_true")
    p.add_argument("--list-sounds", action="store_true", help="sound names usable with --sound")
    p.add_argument("--version", action="store_true", help="print the detection version and build, then exit")
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--debug", action="store_true", help="show camera window with landmarks and metrics")
    p.add_argument("--sound", default="Pop", help='prompt sound, or "none"')
    p.add_argument("--screen", choices=["focused", "mouse", "all"], default="focused", help="where the prompt appears")
    p.add_argument("--prompt", action="store_true", help="with --debug: still show the prompt and store answers")
    p.add_argument("--test-prompt", action="store_true", help="just show the prompt once and print the answer")
    for name, val in asdict(cfg).items():
        if isinstance(val, float):
            p.add_argument(f"--{name.replace('_', '-')}", type=float, default=val)
    a = p.parse_args(argv) if strict else p.parse_known_args(argv)[0]
    for name in asdict(cfg):
        if hasattr(a, name):
            setattr(cfg, name, getattr(a, name))
    return a, cfg


def print_lists(a, cfg) -> bool:
    """Handle --list-cameras / --list-sounds / --version. True if one was given."""
    if a.list_cameras:
        print(cameras.fmt(cameras.list_cameras()))
    elif a.list_sounds:
        print("\n".join(list_sounds()))
    elif a.version:
        build = version.build_info()
        print(f"detection {detection_version(cfg)}  build {build.get('git', '?')}{'+' if build.get('dirty') else ''}")
    return a.list_cameras or a.list_sounds or a.version


def main():
    a, cfg = parse_args()
    if print_lists(a, cfg):
        return
    if a.test_prompt:
        print(read_prompt(launch_prompt("Test prompt", a.sound, a.screen)))
        return

    engine = Engine(cfg, a.fps, SubprocessPrompter(a.sound, a.screen), dry_run=a.debug and not a.prompt)
    try:
        cap, cam_name = open_camera(a.camera)
    except RuntimeError as e:
        sys.exit(f"{e} Grant camera access to your terminal in System Settings > Privacy & Security > Camera.")
    print(f"Camera: {cam_name}")
    period = 1.0 / a.fps
    print(f"Running. Data in {store.DATA_DIR}. Ctrl-C to stop" + (", q in the window to quit." if a.debug else "."))

    try:
        while True:
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.2)
                continue
            step = engine.step(frame)

            if a.debug:
                draw(frame, step.pose, step.hands, step.sig, step.dwell_s, cfg, step.status, step.flash)
                cv2.imshow("hair", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(max(0.0, period - (time.monotonic() - loop_start)))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


if __name__ == "__main__":
    main()
