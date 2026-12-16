"""The stats window: stats.html in a WKWebView, fed by stats.payload()."""

import json
from pathlib import Path

import objc
from AppKit import (
    NSApplication,
    NSBackingStoreBuffered,
    NSMakeRect,
    NSWindow,
    NSWindowStyleMaskClosable,
    NSWindowStyleMaskMiniaturizable,
    NSWindowStyleMaskResizable,
    NSWindowStyleMaskTitled,
)
from Foundation import NSObject
from WebKit import WKUserContentController, WKWebView, WKWebViewConfiguration

from . import stats, store

TEMPLATE = Path(__file__).with_name("stats.html")
PLACEHOLDER = "/*DATA*/null"


class NoteHandler(NSObject, protocols=[objc.protocolNamed("WKScriptMessageHandler")]):
    """Receives {"type": "note", "id", "note"} from the page and saves it."""

    def userContentController_didReceiveScriptMessage_(self, controller, message):
        body = message.body()
        if body.get("type") == "note":
            store.set_version_note(str(body["id"]), str(body["note"]))


def _json(data) -> str:
    return json.dumps(data).replace("</", "<\\/")  # safe inside <script>


class StatsWindow:
    def __init__(self):
        self.window = None
        self.web = None
        self.handler = NoteHandler.alloc().init()

    @property
    def visible(self) -> bool:
        return self.window is not None and self.window.isVisible()

    def show(self, events=None):
        data = stats.payload(events)
        if self.window is None:
            self._build(data)
        else:
            self.refresh(events)
        self.window.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    def refresh(self, events=None):
        """Push fresh data into the open page (keeps the selected tab and scroll position)."""
        if self.web is not None:
            self.web.evaluateJavaScript_completionHandler_(f"window.setData({_json(stats.payload(events))})", None)

    def _build(self, data):
        config = WKWebViewConfiguration.alloc().init()
        config.userContentController().addScriptMessageHandler_name_(self.handler, "hair")
        rect = NSMakeRect(0, 0, 1000, 760)
        self.web = WKWebView.alloc().initWithFrame_configuration_(rect, config)
        mask = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(rect, mask, NSBackingStoreBuffered, False)
        self.window.setTitle_("Hair: stats")
        self.window.setReleasedWhenClosed_(False)  # reopen from the menu later
        self.window.setContentView_(self.web)
        self.window.setMinSize_((520, 400))
        self.window.center()
        html = TEMPLATE.read_text().replace(PLACEHOLDER, _json(data), 1)
        self.web.loadHTMLString_baseURL_(html, None)
