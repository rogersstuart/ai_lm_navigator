"""Switches the Quest on and off in the app, and holds the line to quest/lan.py.

The app runs inside WSL, where nothing from Wi-Fi arrives. So a small bridge runs in Windows' own Python: it answers the
headset and passes everything on to this app. It ends when the app does.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

from quest.headset import Headset

ROOT = Path(__file__).resolve().parent.parent


class QuestLink:
    def __init__(self, session, profile="smooth", headset=None, bridge=True) -> None:
        self.session, self.profile = session, profile
        self.headset = headset or Headset(session, profile)
        self.error, self.wants_code, self.connected, self.paired = None, False, False, False
        self.id = secrets.token_hex(8)                # so that a bridge knows whether it is still the one wanted
        self._code, self._typed = None, threading.Condition()
        self._forget, self._closed, self._proc, self._ready = False, False, None, False
        threading.Thread(target=self._start, args=(bridge,), daemon=True, name="quest: start").start()

    def _start(self, bridge) -> None:
        try:
            while self.headset.mirror is None and not self._closed:      # (no room open in the app yet)
                self.headset.prepare()                # its pictures first: the headset does not wait long
                time.sleep(0.3)
            self._ready = True
            if bridge and not self._closed:
                self._bridge()
        except Exception as e:
            self.error = self.error or f"{type(e).__name__}: {e}"[:300]

    def _bridge(self) -> None:
        here = str(ROOT).startswith("/mnt/")
        python = shutil.which("python.exe") or shutil.which("py.exe")
        command = [python] if here and python else ["python3"]
        if os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop") and not (here and python):
            self.error = "Windows needs Python (python.org) for the Wi-Fi connection to the Quest."
            return
        self._proc = subprocess.Popen([*command, "-B", "-m", "quest.lan", str(self.session.port), self.id], cwd=ROOT,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        said = b""
        for line in self._proc.stdout:
            said = (said + line)[-600:]
        if not self._closed:
            self.connected = False
            last = said.decode(errors="replace").strip().splitlines()
            self.error = f"The Wi-Fi connection ended: {last[-1] if last else 'no reason given'}"

    # --- from the bridge: {"event": "state", ...} or {"event": "code"} -----------------------------------
    def bridge(self, d) -> dict:
        if d.get("id", self.id) != self.id:
            return {"end": True}                      # one from before
        if d["event"] == "state":
            self.connected, self.paired = bool(d.get("connected")), bool(d.get("paired"))
            forget, self._forget = self._forget, False
            return {"forget": forget}
        if d["event"] != "code":
            raise ValueError("unknown event")
        with self._typed:                             # the headset shows six characters; wait until somebody types them
            self._code, self.wants_code = None, True
            self._typed.wait_for(lambda: self._code is not None or self._closed, timeout=110)
            self.wants_code = False
            return {"code": self._code or ""}

    # --- from the page ------------------------------------------------------------------------------------
    def enter(self, code: str) -> None:
        code = code.strip().upper()
        if not (len(code) == 6 and code.isalnum() and code.isascii()):
            raise ValueError("the code has six characters")
        with self._typed:
            self._code = code
            self._typed.notify_all()

    def forget(self) -> None:
        self._forget = True

    def state(self) -> dict:
        rate = self.headset.rate()
        phase = "error" if self.error else "starting" if not self._ready else "code" if self.wants_code else \
            "connected" if self.connected or rate else "waiting"
        return {"phase": phase, "error": self.error, "profile": self.profile, "paired": self.paired, "fps": rate and rate["fps"]}

    def close(self) -> None:
        self._closed = True
        with self._typed:
            self._typed.notify_all()
        try:
            if self._proc is not None:
                self._proc.stdin.close()              # (that is its sign to end)
                self._proc.wait(timeout=5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self._proc.kill()
        finally:
            self.headset.close()
