"""Centered "were you pulling?" prompt.

Runs as its own process (AppKit wants the main thread) and prints exactly one
JSON line to stdout: {"label": "true"|"false"|"skip"|"timeout", "response_s": float, "via": str}

Keys:  Y = yes, pulling (true)   N = no, false alarm (false)   Esc = skip
Keys pressed in the first KEY_GUARD_S seconds are ignored, so you don't
answer by accident when the prompt pops up while you're typing.
"""

import argparse
import json
import os
import random
import time

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivateIgnoringOtherApps,
    NSApplicationActivationPolicyAccessory,
    NSBackingStoreBuffered,
    NSButton,
    NSColor,
    NSEvent,
    NSEventMaskKeyDown,
    NSFont,
    NSMakeRect,
    NSMouseInRect,
    NSPanel,
    NSScreen,
    NSSound,
    NSStatusWindowLevel,
    NSTextAlignmentCenter,
    NSTextField,
    NSVisualEffectBlendingModeBehindWindow,
    NSVisualEffectMaterialHUDWindow,
    NSVisualEffectStateActive,
    NSVisualEffectView,
    NSWorkspace,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
import Quartz
from Foundation import NSMakePoint, NSObject, NSTimer

KEY_GUARD_S = 0.4
WIDTH, HEIGHT = 460, 236

# Friendly nudges, one picked at random per prompt. Kind, never shaming.
PHRASES = [
    "Careful! 💁",
    "Hey, stop touching your hair",
    "Gentle hands 🤲",
    "Hands down, friend 🙌",
    "Let your hair be 💆",
    "Take a breath 🌬️",
    "Pause for a sec ⏸️",
    "Notice your hands ✋",
    "You've got this 💪",
    "Grab a fidget toy? 🧶",
]

# Virtual key codes (layout independent for Esc/Return; Y/N via characters).
KEY_ESC = 53


class KeyPanel(NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def canBecomeMainWindow(self):
        return True


class Controller(NSObject):
    def initWithTimeout_(self, timeout):
        self = objc.super(Controller, self).init()
        if self is None:
            return None
        self.shown_at = time.monotonic()
        self.timeout = timeout
        self.done = False
        self.panels = []
        self.phrase = ""
        self.on_done = None  # called once with the answer dict
        self.monitor = None  # key event monitor
        self.timer = None
        self.sound = None  # keep NSSound alive while it plays
        self.restore_app = None  # app to give focus back to afterwards
        return self

    @objc.python_method
    def finish(self, label, via):
        if self.done:
            return
        self.done = True
        out = {
            "label": label,
            "response_s": round(time.monotonic() - self.shown_at, 3),
            "via": via,
            "phrase": self.phrase,
        }
        self.close()
        self.on_done(out)

    @objc.python_method
    def close(self):
        if self.monitor is not None:
            NSEvent.removeMonitor_(self.monitor)
        if self.timer is not None:
            self.timer.invalidate()
        for panel in self.panels:
            panel.orderOut_(None)
        if self.restore_app is not None:
            self.restore_app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)

    def yes_(self, sender):
        self.finish("true", "click")

    def no_(self, sender):
        self.finish("false", "click")

    def timeout_(self, timer):
        self.finish("timeout", "timeout")

    @objc.python_method
    def handle_key(self, event):
        if time.monotonic() - self.shown_at < KEY_GUARD_S:
            return None  # swallow
        chars = (event.charactersIgnoringModifiers() or "").lower()
        if chars == "y":
            self.finish("true", "key")
        elif chars == "n":
            self.finish("false", "key")
        elif event.keyCode() == KEY_ESC:
            self.finish("skip", "key")
        return None  # swallow everything while the prompt is up


def _label(text, size, bold=False, color=None):
    f = NSTextField.labelWithString_(text)
    f.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    f.setAlignment_(NSTextAlignmentCenter)
    if color is not None:
        f.setTextColor_(color)
    return f


def _screen_at(x, y):
    for s in NSScreen.screens():
        if NSMouseInRect(NSMakePoint(x, y), s.frame(), False):
            return s
    return None


def _focused_screen():
    """Screen holding the frontmost app's front window (where you're looking)."""
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    if front is None:
        return None
    pid = front.processIdentifier()
    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    primary_h = NSScreen.screens()[0].frame().size.height
    for w in wins or []:  # front-to-back
        if w.get("kCGWindowOwnerPID") != pid or w.get("kCGWindowLayer", 1) != 0:
            continue
        b = w["kCGWindowBounds"]
        if b["Width"] < 50 or b["Height"] < 50:
            continue
        # CG coords are top-left origin; Cocoa is bottom-left of the primary screen.
        return _screen_at(b["X"] + b["Width"] / 2, primary_h - (b["Y"] + b["Height"] / 2))
    return None


def _mouse_screen():
    m = NSEvent.mouseLocation()
    return _screen_at(m.x, m.y)


def _build_panel(screen, ctl, phrase, reason, timeout):
    sf = screen.visibleFrame()
    rect = NSMakeRect(
        sf.origin.x + (sf.size.width - WIDTH) / 2,
        sf.origin.y + (sf.size.height - HEIGHT) / 2,
        WIDTH,
        HEIGHT,
    )
    panel = KeyPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect,
        NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
        NSBackingStoreBuffered,
        False,
    )
    panel.setLevel_(NSStatusWindowLevel)
    panel.setCollectionBehavior_(
        NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
    )
    panel.setOpaque_(False)
    panel.setBackgroundColor_(NSColor.clearColor())
    panel.setHasShadow_(True)
    panel.setHidesOnDeactivate_(False)

    bg = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH, HEIGHT))
    bg.setMaterial_(NSVisualEffectMaterialHUDWindow)
    bg.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
    bg.setState_(NSVisualEffectStateActive)
    bg.setWantsLayer_(True)
    bg.layer().setCornerRadius_(18)
    bg.layer().setMasksToBounds_(True)
    panel.setContentView_(bg)

    title = _label(phrase, 30, bold=True)
    size = 30.0  # shrink long phrases until they fit
    while size > 18 and title.attributedStringValue().size().width > WIDTH - 40:
        size -= 1
        title.setFont_(NSFont.boldSystemFontOfSize_(size))
    title.setFrame_(NSMakeRect(16, 164, WIDTH - 32, 44))
    bg.addSubview_(title)

    question = _label("Was this detection accurate?", 15, color=NSColor.secondaryLabelColor())
    question.setFrame_(NSMakeRect(20, 126, WIDTH - 40, 22))
    bg.addSubview_(question)

    sub = _label(reason, 11, color=NSColor.tertiaryLabelColor())
    sub.setFrame_(NSMakeRect(20, 100, WIDTH - 40, 16))
    bg.addSubview_(sub)

    bw, bh, gap = 196, 36, 16
    x0 = (WIDTH - (2 * bw + gap)) / 2
    yes = NSButton.buttonWithTitle_target_action_("Yes, I was pulling   Y", ctl, "yes:")
    yes.setFrame_(NSMakeRect(x0, 46, bw, bh))
    yes.setBezelColor_(NSColor.systemRedColor())
    bg.addSubview_(yes)
    no = NSButton.buttonWithTitle_target_action_("No, false alarm   N", ctl, "no:")
    no.setFrame_(NSMakeRect(x0 + bw + gap, 46, bw, bh))
    bg.addSubview_(no)

    hint = _label(f"Esc to skip · closes in {int(timeout)} s", 11, color=NSColor.tertiaryLabelColor())
    hint.setFrame_(NSMakeRect(20, 14, WIDTH - 40, 16))
    bg.addSubview_(hint)
    return panel


def present(reason, timeout, sound, where, on_done, restore_focus=False):
    """Show the prompt and return at once; on_done(answer dict) is called on the main thread.

    Needs a running NSApplication on the main thread. With restore_focus the app
    that was frontmost gets focus back afterwards (a standalone process doesn't
    need that: it exits and macOS refocuses).
    """
    app = NSApplication.sharedApplication()
    ctl = Controller.alloc().initWithTimeout_(timeout)
    ctl.phrase = random.choice(PHRASES)
    ctl.on_done = on_done

    # Decide before we activate, so the frontmost app is still yours.
    if restore_focus:
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is not None and front.processIdentifier() != os.getpid():
            ctl.restore_app = front
    primary = (_focused_screen() if where != "mouse" else None) or _mouse_screen() or NSScreen.mainScreen()
    screens = [primary] + ([s for s in NSScreen.screens() if s != primary] if where == "all" else [])
    panels = [_build_panel(s, ctl, ctl.phrase, reason, timeout) for s in screens]
    ctl.panels = panels  # keep references alive

    ctl.monitor = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(NSEventMaskKeyDown, lambda e: ctl.handle_key(e))
    ctl.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        timeout, ctl, "timeout:", None, False
    )

    for panel in reversed(panels):
        panel.orderFrontRegardless()
    panels[0].makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    if sound:
        ctl.sound = NSSound.soundNamed_(sound)
        if ctl.sound is not None:
            ctl.sound.play()
    ctl.shown_at = time.monotonic()
    return ctl


def _print_and_exit(answer):
    print(json.dumps(answer), flush=True)
    os._exit(0)


def show(reason: str, timeout: float, sound: str | None, where: str = "focused"):
    """Standalone process: show the prompt, print the answer as one JSON line, exit."""
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    ctl = present(reason, timeout, sound, where, _print_and_exit)  # noqa: F841 (kept alive by the run loop)
    app.run()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reason", default="Hand near head")
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--sound", default="Pop", help='macOS system sound name, or "none"')
    p.add_argument("--screen", choices=["focused", "mouse", "all"], default="focused",
                   help="display with the frontmost window (default), the mouse, or every display")
    a = p.parse_args()
    show(a.reason, a.timeout, None if a.sound.lower() == "none" else a.sound, a.screen)


if __name__ == "__main__":
    main()
