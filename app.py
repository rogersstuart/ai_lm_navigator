"""Robot Navigator, the app: pick a room, a starting spot and a target, then watch the robot search and
read every question it asks GPT.

    ~/.venvs/ai_lm_navigator/bin/python app.py          (or double-click "Robot Navigator.bat")

It opens its own window. Everything runs on this computer except the questions to OpenAI; the page is
served to this computer only. Runs are kept in runs/ (prompt log, pictures, video).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from gui.runlog import RUN_ID, past_runs
from gui.session import Session, rooms_on_disk

PAGE = Path(__file__).resolve().parent / "gui" / "index.html"
PORT = 8765


class Handler(BaseHTTPRequestHandler):
    session: Session = None                           # set by serve()
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass                                          # the console is for the robot's own remarks

    def _send(self, body: bytes, kind="application/json", code=200, cache="no-store", **headers):
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": cache,
                     "X-Content-Type-Options": "nosniff", **headers}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(json.dumps(data).encode(), code=code)

    def _local(self) -> bool:
        """Only pages served by this app may use it, not other websites open in the browser."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return (host.rsplit(":", 1)[0] in ("localhost", "127.0.0.1")
                and (origin is None or urlparse(origin).netloc == host))

    def do_GET(self):
        if not self._local():
            return self._json({"error": "not allowed"}, 403)
        s, path = self.session, urlparse(self.path).path
        if path == "/":
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/hello":
            return self._json({"app": "robot-navigator"})
        if path == "/api/rooms":
            return self._json(rooms_on_disk())
        if path == "/api/state":
            return self._json(s.snapshot())
        if path == "/api/room":
            return self._json(s.room)
        if path == "/api/runs":
            return self._json(past_runs(s.runs))
        if path == "/live/stream":
            return self._stream()
        if path.startswith("/live/"):
            pic = s.picture(path[6:].removesuffix(".jpg"))
            return self._send(pic, "image/jpeg") if pic else self._json({"error": "no picture"}, 404)
        if path.startswith("/runs/"):
            return self._run_file(path[6:])
        self._json({"error": "not found"}, 404)

    def _stream(self):
        """The live view: an endless row of [length][json: what it shows, when, and the time now]
        [length][jpeg]. Frames are sent ahead of time; the page shows each when it is due."""
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = 0
        try:
            while True:
                frames = self.session.live.frames_after(seen, timeout=2.0)
                for seen, due, about, jpeg in frames or [(seen, 0, {}, b"")]:          # (empty = still here)
                    head = json.dumps({**about, "due": due, "now": time.monotonic()}).encode()
                    self.wfile.write(b"".join((len(head).to_bytes(4, "big"), head,
                                               len(jpeg).to_bytes(4, "big"), jpeg)))
        except OSError:
            pass                                      # the window was closed

    def _run_file(self, rest):
        run, _, name = rest.partition("/")
        f = self.session.runs / run / name
        if not RUN_ID.fullmatch(run) or "/" in name or "\\" in name or name.startswith(".") or not f.is_file():
            return self._json({"error": "not found"}, 404)
        data, code, extra = f.read_bytes(), 200, {}
        part = self.headers.get("Range", "")
        if part.startswith("bytes=") and data:        # browsers need this to seek in a video
            a, _, b = part[6:].partition("-")
            try:
                lo = int(a) if a else max(0, len(data) - int(b))
                hi = min(int(b), len(data) - 1) if a and b else len(data) - 1
            except ValueError:
                lo, hi = 0, len(data) - 1
            if lo <= hi:
                extra = {"Content_Range": f"bytes {lo}-{hi}/{len(data)}"}
                data, code = data[lo:hi + 1], 206
        self._send(data, mimetypes.guess_type(name)[0] or "application/octet-stream", code,
                   "no-store" if name == "log.json" else "max-age=86400", Accept_Ranges="bytes", **extra)

    def _quest(self, what, body):
        """From quest/lan.py, which brings the headset over from Wi-Fi: its pictures, and its state."""
        quest = self.session.quest
        if quest is None:
            return self._json({"error": "the Quest is switched off"}, 404)
        try:
            d = json.loads(body or b"{}")
            if what == "frame":
                line, _, n = self.headers.get("X-Order", "").partition("-")
                order = (line, int(n)) if n.isdigit() else None
                return self._send(quest.headset.frame(d, order), "application/octet-stream")
            if what == "bridge":
                return self._json(quest.bridge(d))
        except PermissionError as e:
            return self._json({"error": str(e)}, 409)
        except (KeyError, TypeError, ValueError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            print(f"[quest] {type(e).__name__}: {e}")
            return self._json({"error": "no picture"}, 503)
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(size, 100_000))
        if not self._local() or self.headers.get("Content-Type") != "application/json":
            return self._json({"error": "not allowed"}, 403)
        s = self.session
        if self.path.startswith("/quest/"):
            return self._quest(self.path[7:], body)
        try:
            d = json.loads(body or b"{}")
            path = urlparse(self.path).path
            if path == "/api/load":
                s.ask_load(d["room"])
            elif path == "/api/place":
                s.ask_place(d["x"], d["z"], d["yaw"])
            elif path == "/api/run":
                s.ask_run(d["target"], d["goal"], d["start"], d.get("max_steps", 15), d.get("model"))
            elif path == "/api/sight":
                s.ask_sight(d["id"])
            elif path == "/api/drill":
                s.ask_drill(d["what"], d.get("jobs"), d.get("starts", 2), d.get("live", True))
            elif path == "/api/view":
                if d["view"] not in ("eyes", "outside"):
                    raise ValueError("unknown view")
                s.live.choose(d["view"])
            elif path == "/api/stop":
                s.stop()
            elif path == "/api/rearrange":
                return self._json({"ok": True, "says": s.rearrange(d)})
            elif path == "/api/manual":
                s.take_over(bool(d["on"]))
            elif path == "/api/steer":
                return self._json(s.steer(d))
            elif path == "/api/quest":
                s.ask_quest(bool(d["on"]), d.get("profile", "smooth"))
            elif path == "/api/quest/code":
                s.quest.enter(str(d["code"]))
            elif path == "/api/quest/forget":
                s.quest.forget()
            elif path == "/api/key":
                s.set_key(str(d["key"]))
            else:
                return self._json({"error": "not found"}, 404)
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            return self._json({"error": f"missing: {e}" if isinstance(e, KeyError) else str(e)}, 400)
        self._json({"ok": True})


def serve(session: Session, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), type("H", (Handler,), {"session": session}))
    session.port = server.server_port                 # (where the Quest's Wi-Fi bridge finds us)
    server.daemon_threads = True
    return server


def open_window(url: str) -> None:
    """A window of its own (Edge's app mode) on Windows/WSL; otherwise a browser tab."""
    cmd = shutil.which("cmd.exe")
    if cmd:
        r = subprocess.run([cmd, "/c", "start", "", "msedge", f"--app={url}", "--window-size=1500,960"],
                           cwd="/mnt/c" if os.path.isdir("/mnt/c") else None,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            return
    webbrowser.open(url)


def _already_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/hello", timeout=1) as r:
            return json.load(r).get("app") == "robot-navigator"
    except (OSError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Robot Navigator: the graphical app.")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-window", action="store_true", help="only serve; open the address yourself")
    args = ap.parse_args()
    url = f"http://localhost:{args.port}"
    if _already_running(url):
        print(f"Already running at {url}")
        return None if args.no_window else open_window(url)
    if not rooms_on_disk():
        sys.exit("No rooms on this computer yet. Run ./setup_local.sh first.")
    sys.setswitchinterval(0.0005)         # the robot's number crunching must not hold up the live view
    session = Session()
    try:
        server = serve(session, args.port)
    except OSError as e:
        sys.exit(f"Port {args.port} is taken by another program ({e}). Try --port {args.port + 1}")
    print(f"Robot Navigator is running at {url}\nClose this window (or press Ctrl+C) to quit.")
    if not args.no_window:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


if __name__ == "__main__":
    main()
