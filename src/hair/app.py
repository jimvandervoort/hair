"""Menu-bar app: the detector runs in the background, click the icon for the debug view.

AppKit owns the main thread (status item, popover, prompt panel); the camera and
MediaPipe loop runs in a worker thread. The popover shows the same overlay as
`hair --debug`, rendered only while it is open.
"""

import signal
import threading
import time
import traceback
from datetime import date, datetime

import AVFoundation as AV
import cv2
import objc
from AppKit import (
    NSMenuItem,
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBezelStyleRounded,
    NSButton,
    NSColor,
    NSFont,
    NSEventMaskLeftMouseUp,
    NSEventMaskRightMouseUp,
    NSEventModifierFlagControl,
    NSEventModifierFlagOption,
    NSEventTypeRightMouseUp,
    NSImage,
    NSImageLeft,
    NSImageScaleProportionallyUpOrDown,
    NSImageView,
    NSMakeRect,
    NSMenu,
    NSMinYEdge,
    NSPopover,
    NSPopoverBehaviorTransient,
    NSStatusBar,
    NSTextAlignmentCenter,
    NSTextField,
    NSVariableStatusItemLength,
    NSView,
    NSViewController,
    NSWorkspace,
)
from Foundation import (
    NSAttributedString,
    NSActivityUserInitiatedAllowingIdleSystemSleep,
    NSData,
    NSObject,
    NSProcessInfo,
    NSTimer,
    NSURL,
)
from PyObjCTools import AppHelper, MachSignals

from . import detector, prompt, stats, store
from .stats_window import StatsWindow

PAD, IMG_W, IMG_H, FOOT_H = 12, 560, 420, 28
POPOVER_W = IMG_W + 2 * PAD
POPOVER_H = PAD + FOOT_H + 8 + IMG_H + PAD
CAMERA_SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"
AUTH_AUTHORIZED, AUTH_NOT_DETERMINED = 3, 0


class InProcessPrompter:
    """The prompt as a panel in this app. Engine calls start() from the worker thread."""

    def __init__(self, sound, screen):
        self.sound = None if sound.lower() == "none" else sound
        self.screen = screen
        self.answer = None
        self.ctl = None

    def start(self, reason):
        self.answer = None
        AppHelper.callAfter(self._show, reason)  # AppKit only on the main thread

    def _show(self, reason):
        self.ctl = prompt.present(reason, 30.0, self.sound, self.screen, self._done, restore_focus=True)

    def _done(self, answer):
        self.ctl = None
        self.answer = answer

    def poll(self):
        answer, self.answer = self.answer, None
        return answer

    def close(self):
        pass  # the panel closes with the app


class Worker(threading.Thread):
    """Camera -> Engine loop. Pausing releases the camera, so its light goes off."""

    def __init__(self, a, cfg):
        super().__init__(daemon=True, name="detector")
        self.a, self.cfg = a, cfg
        self.stop_event = threading.Event()
        self.paused = False
        self.want_frames = False  # only draw the overlay while the popover is open
        self.jpeg = None  # latest overlay frame
        self.status = "Starting…"
        self.error = None
        self.camera = ""

    def run(self):
        engine = cap = None
        try:
            engine = detector.Engine(self.cfg, self.a.fps, InProcessPrompter(self.a.sound, self.a.screen))
            period = 1.0 / self.a.fps
            while not self.stop_event.is_set():
                t = time.monotonic()
                if self.paused:
                    if cap is not None:
                        cap.release()
                        cap = None
                        engine.reset()
                    self.status = "Paused"
                    self.stop_event.wait(0.2)
                    continue
                if cap is None:
                    try:
                        cap, self.camera = detector.open_camera(self.a.camera)
                        self.error = None
                    except (RuntimeError, SystemExit) as e:  # cameras.resolve exits when nothing matches
                        self.error = str(e.args[0]) if e.args else "Could not open the camera."
                        self.stop_event.wait(3)
                        continue
                ok, frame = cap.read()
                if not ok:
                    self.stop_event.wait(0.2)
                    continue
                step = engine.step(frame)
                self.status = step.status
                if self.want_frames:
                    detector.draw(frame, step.pose, step.hands, step.sig, step.dwell_s, self.cfg, step.status, step.flash)
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        self.jpeg = jpeg.tobytes()
                self.stop_event.wait(max(0.0, period - (time.monotonic() - t)))
        except BaseException:
            self.error = traceback.format_exc()
            print(self.error, flush=True)
        finally:
            if cap is not None:
                cap.release()
            if engine is not None:
                engine.close()


def _label(text, size=11, color=None, wrap=False):
    f = NSTextField.wrappingLabelWithString_(text) if wrap else NSTextField.labelWithString_(text)
    f.setFont_(NSFont.systemFontOfSize_(size))
    f.setTextColor_(color or NSColor.secondaryLabelColor())
    return f


def _is_menu_click(event) -> bool:
    """Right-click, or a left-click with ctrl or alt held (trackpads, one-button mice)."""
    if event is None:
        return False
    return event.type() == NSEventTypeRightMouseUp or bool(event.modifierFlags() & (NSEventModifierFlagControl | NSEventModifierFlagOption))


class AppDelegate(NSObject):
    @objc.python_method
    def configure(self, a, cfg):
        self.a, self.cfg = a, cfg
        self.worker = None
        self.timer = None
        self.closed_at = 0.0
        self.today = stats.Counts()
        self.refresh_key = None
        self.stats_window = StatsWindow()

    def applicationDidFinishLaunching_(self, note):
        # Without this, App Nap throttles a windowless menu-bar app and the loop stalls.
        self.activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            NSActivityUserInitiatedAllowingIdleSystemSleep, "Watching the camera"
        )
        self._build_status_item()
        self._build_popover()
        self._start_when_camera_allowed()
        self._update_controls()
        self._refresh()
        # Keeps the count in the menu bar and the open stats window current.
        self.refresh_timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            5.0, self, "refresh:", None, True
        )

    def applicationWillTerminate_(self, note):
        if self.worker is not None:
            self.worker.stop_event.set()
            self.worker.join(timeout=2)  # releases the camera

    # -- views ---------------------------------------------------------------

    @objc.python_method
    def _build_status_item(self):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.button = self.item.button()
        self.button.setTarget_(self)
        self.button.setAction_("toggle:")
        self.button.sendActionOn_(NSEventMaskLeftMouseUp | NSEventMaskRightMouseUp)
        self.button.setImagePosition_(NSImageLeft)

    @objc.python_method
    def _build_popover(self):
        view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, POPOVER_W, POPOVER_H))
        img_y = PAD + FOOT_H + 8

        self.image = NSImageView.alloc().initWithFrame_(NSMakeRect(PAD, img_y, IMG_W, IMG_H))
        self.image.setImageScaling_(NSImageScaleProportionallyUpOrDown)
        self.image.setWantsLayer_(True)
        self.image.layer().setBackgroundColor_(NSColor.blackColor().CGColor())
        self.image.layer().setCornerRadius_(6)
        self.image.layer().setMasksToBounds_(True)
        view.addSubview_(self.image)

        self.info = _label("", 13, NSColor.whiteColor(), wrap=True)
        self.info.setAlignment_(NSTextAlignmentCenter)
        self.info.setFrame_(NSMakeRect(PAD + 40, img_y + IMG_H / 2 - 60, IMG_W - 80, 120))
        view.addSubview_(self.info)

        self.status = _label("")
        self.status.setFrame_(NSMakeRect(PAD, PAD + 5, 250, 16))
        view.addSubview_(self.status)

        def button(title, x, w, action):
            b = NSButton.buttonWithTitle_target_action_(title, self, action)
            b.setBezelStyle_(NSBezelStyleRounded)
            b.setFrame_(NSMakeRect(x, PAD, w, FOOT_H))
            view.addSubview_(b)
            return b

        self.quit_button = button("Quit", POPOVER_W - PAD - 70, 70, "quit:")
        self.pause_button = button("Pause", POPOVER_W - PAD - 70 - 8 - 90, 90, "pause:")
        self.settings_button = button("Camera Settings…", POPOVER_W - PAD - 70 - 8 - 90 - 8 - 150, 150, "openSettings:")

        vc = NSViewController.alloc().init()
        vc.setView_(view)
        self.popover = NSPopover.alloc().init()
        self.popover.setContentViewController_(vc)
        self.popover.setBehavior_(NSPopoverBehaviorTransient)
        self.popover.setDelegate_(self)

    @objc.python_method
    def _update_controls(self):
        paused = self.worker is not None and self.worker.paused
        symbol = "hand.raised.slash" if paused else "hand.raised"
        img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, "hair")
        if img is not None:
            img.setTemplate_(True)
            self.button.setImage_(img)
        self._set_title()
        self.pause_button.setTitle_("Resume" if paused else "Pause")
        self.pause_button.setEnabled_(self.worker is not None)
        self.settings_button.setHidden_(self._camera_status() in (AUTH_AUTHORIZED, AUTH_NOT_DETERMINED))

    @objc.python_method
    def _set_title(self):
        """Today's pulls next to the icon (once there is a prompt today)."""
        parts = ["hair"] if self.button.image() is None else []
        if self.today.total:
            parts.append(str(self.today.pulls))
        self.button.setTitle_(" ".join(parts))

    @objc.python_method
    def _refresh(self):
        def mtime(name):
            try:
                return (store.DATA_DIR / name).stat().st_mtime_ns
            except OSError:
                return None

        key = (mtime("events.jsonl"), mtime("versions.jsonl"), date.today())
        if key == self.refresh_key:
            return
        self.refresh_key = key
        events = stats.load_events()
        self.today = stats.today_counts(events)
        self._set_title()
        if self.stats_window.visible:
            self.stats_window.refresh(events)

    def refresh_(self, timer):
        self._refresh()

    # -- right-click menu ----------------------------------------------------

    @objc.python_method
    def _build_menu(self):
        menu = NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)

        def info(text, bold=False):
            item = menu.addItemWithTitle_action_keyEquivalent_(text, None, "")
            font = NSFont.boldSystemFontOfSize_(13) if bold else NSFont.menuFontOfSize_(0)
            item.setAttributedTitle_(NSAttributedString.alloc().initWithString_attributes_(text, {"NSFont": font}))
            return item

        def action(title, sel, enabled=True):
            item = menu.addItemWithTitle_action_keyEquivalent_(title, sel, "")
            item.setTarget_(self)
            item.setEnabled_(enabled)
            return item

        events = stats.load_events()
        t = stats.today_counts(events)
        info("Today", bold=True)
        if t.total:
            info(f"{t.pulls} pulled · {t.false} false alarms · {t.skipped} skipped")
            pulls = [e["_dt"] for e in events if str(e.get("label")) == "true" and e["_dt"].date() == date.today()]
            if pulls:
                mins = int((datetime.now() - max(pulls)).total_seconds() // 60)
                ago = f"{mins} min ago" if mins < 60 else f"{mins // 60} h {mins % 60} min ago"
                info(f"Last pull {max(pulls):%H:%M} ({ago})")
        else:
            info("No prompts yet")
        menu.addItem_(NSMenuItem.separatorItem())
        action("Stats…", "showStats:")
        menu.addItem_(NSMenuItem.separatorItem())

        w = self.worker
        if w is None:
            denied = self._camera_status() not in (AUTH_AUTHORIZED, AUTH_NOT_DETERMINED)
            info("Camera access is off" if denied else "Waiting for camera access")
        elif w.paused:
            info("Paused, camera off")
        elif w.error:
            info("Problem: see the debug view")
        else:
            info("Watching")
        action("Resume" if w is not None and w.paused else "Pause", "pause:", enabled=w is not None)
        action("Open Data Folder", "openData:")
        menu.addItem_(NSMenuItem.separatorItem())
        action("Quit", "quit:")
        return menu

    @objc.python_method
    def _show_menu(self):
        if self.popover.isShown():
            self.popover.close()
        self.item.setMenu_(self._build_menu())
        self.button.performClick_(None)  # pops the menu up
        self.item.setMenu_(None)  # so left-clicks go to toggle: again

    # -- camera access -------------------------------------------------------

    @objc.python_method
    def _camera_status(self):
        return AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo)

    @objc.python_method
    def _start_when_camera_allowed(self):
        if self.worker is not None:
            return
        status = self._camera_status()
        if status == AUTH_AUTHORIZED:
            self.worker = Worker(self.a, self.cfg)
            self.worker.start()
            print(f"Running. Data in {store.DATA_DIR}", flush=True)
        elif status == AUTH_NOT_DETERMINED:
            AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AV.AVMediaTypeVideo, lambda granted: AppHelper.callAfter(self._camera_answered)
            )

    @objc.python_method
    def _camera_answered(self):
        self._start_when_camera_allowed()
        self._update_controls()

    # -- actions -------------------------------------------------------------

    def toggle_(self, sender):
        event = NSApplication.sharedApplication().currentEvent()
        if _is_menu_click(event):
            self._show_menu()
        elif self.popover.isShown():
            self.popover.close()
        elif time.monotonic() - self.closed_at > 0.25:  # the click that closed it also lands here
            self._start_when_camera_allowed()  # e.g. permission granted in System Settings meanwhile
            self._update_controls()
            self.popover.showRelativeToRect_ofView_preferredEdge_(self.button.bounds(), self.button, NSMinYEdge)
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    def pause_(self, sender):
        self.worker.paused = not self.worker.paused
        self._update_controls()

    def showStats_(self, sender):
        self.stats_window.show()

    def openData_(self, sender):
        store.DATA_DIR.mkdir(parents=True, exist_ok=True)
        NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(str(store.DATA_DIR)))

    def noop_(self, sender):
        pass

    def openSettings_(self, sender):
        NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(CAMERA_SETTINGS_URL))

    def quit_(self, sender):
        NSApplication.sharedApplication().terminate_(None)

    # -- live view -----------------------------------------------------------

    def popoverWillShow_(self, note):
        if self.worker is not None:
            self.worker.want_frames = True
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.1, self, "tick:", None, True
        )

    def popoverDidClose_(self, note):
        self.closed_at = time.monotonic()
        if self.timer is not None:
            self.timer.invalidate()
            self.timer = None
        if self.worker is not None:
            self.worker.want_frames = False

    def tick_(self, timer):
        w = self.worker
        if w is None:
            denied = self._camera_status() not in (AUTH_AUTHORIZED, AUTH_NOT_DETERMINED)
            msg = (
                "Camera access is off for hair.\n\nTurn it on in System Settings → Privacy & Security → Camera."
                if denied
                else "Waiting for camera access…"
            )
            self.info.setStringValue_(msg)
            self.info.setHidden_(False)
            self.status.setStringValue_("")
            return
        self.status.setStringValue_(f"{w.camera}  ·  {w.status}" if w.camera else w.status)
        if w.error:
            self.info.setStringValue_(w.error.strip().splitlines()[-1][:300])
            self.info.setHidden_(False)
            return
        jpeg = w.jpeg
        if jpeg is not None and not w.paused:
            img = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(jpeg, len(jpeg)))
            self.image.setImage_(img)
            self.info.setHidden_(True)
        elif w.paused:
            self.image.setImage_(None)
            self.info.setStringValue_("Paused. The camera is off.")
            self.info.setHidden_(False)
        else:
            self.info.setStringValue_("Waiting for the first frame…")
            self.info.setHidden_(False)


def main():
    a, cfg = detector.parse_args(strict=False)  # Finder may add its own arguments
    if detector.print_lists(a, cfg):
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    MachSignals.signal(signal.SIGINT, lambda sig: app.terminate_(None))
    if a.test_prompt:  # check the prompt on its own, without camera or menu bar icon
        def done(answer):
            print(answer, flush=True)
            app.terminate_(None)

        AppHelper.callAfter(lambda: prompt.present("Test prompt", 30.0, None if a.sound == "none" else a.sound, a.screen, done))
    else:
        delegate = AppDelegate.alloc().init()
        delegate.configure(a, cfg)
        app.setDelegate_(delegate)
    app.run()


if __name__ == "__main__":
    main()
