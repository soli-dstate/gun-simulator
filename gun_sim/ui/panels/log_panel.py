"""What has happened, in words."""

from __future__ import annotations

import time

from imgui_bundle import imgui

from .. import widgets


class LogPanel:
    def __init__(self, app):
        self.app = app
        self._seen = 0

    def gui(self) -> None:
        messages = self.app.ws.messages
        if not messages:
            widgets.text_dim("Nothing yet. Actions and warnings are noted here as they happen.")
            return
        imgui.begin_child("log")
        for when, kind, text in messages:
            widgets.text_dim(time.strftime("%H:%M:%S", time.localtime(when)))
            imgui.same_line()
            if kind in ("bad", "warn", "good"):
                widgets.text_wrapped_color(kind, text)
            else:
                imgui.text_wrapped(text)
        if len(messages) != self._seen:
            self._seen = len(messages)
            imgui.set_scroll_here_y(1.0)
        imgui.end_child()
