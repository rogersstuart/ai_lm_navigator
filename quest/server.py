"""Loopback Quest stream. Start with python -m quest.server [--scene FloorPlan10]."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from .observer import controls
from .manipulator import parse as parse_arm
from .quality import SIZE, QUALITY, encode

STATIC = Path(__file__).with_name("web")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/xr.js": ("xr.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
VIEWS = ("eyes", "gripper", "outside", "overhead", "god")
MAX_AGE = 0.35


class Source(Protocol):
    scene: str

    def advance(self, drive: float, turn: float, tilt: float, dt: float) -> bool:
        """Apply one increment. Return True on blocked translation."""

    def observe(self, command: dict, dt: float, entering: bool) -> str:
        """Move the spectator independently. Return the current simulation task."""

    def capture(self, view: str, depth: bool, telemetry: bool) -> tuple[list, dict]:
        """Square RGB arrays or JPEGs (camera pair, optional latest depth) and readings."""

    def close(self) -> None: ...


class Stream:
    """Only one pilot. A frame grants one short-lived ticket for the next movement."""

    def __init__(self, source: Source):
        self.source = source
        self.lock = threading.Lock()
        self.owner = self.ticket = self.view = None
        self.sent = self.last = 0.0
        self.previous = []

    def frame(self, req):
        if not isinstance(req, dict) or req.get("view") not in VIEWS:
            raise ValueError("Choose a camera")
        client = req.get("client")
        if not isinstance(client, str) or not 1 <= len(client) <= 64:
            raise ValueError("Missing pilot ID")
        view = req["view"]
        observer = controls(req.get("observer", {})) if view == "god" else None
        depth, telemetry = req.get("depth") is True, req.get("data") is True
        axes = [req.get(k, 0) for k in ("drive", "turn", "tilt")]
        if not all(type(a) in (int, float) and -1 <= a <= 1 and math.isfinite(a) for a in axes):
            raise ValueError("Invalid input")
        command = parse_arm(req["arm"]) if "arm" in req else None
        if command is not None and (observer or any(axes) or req.get("held") is not True):
            raise ValueError("Arm commands require exclusive manual control")
        with self.lock:
            now = time.monotonic()
            if self.owner and self.owner != client and now - self.sent < 1.5:
                raise PermissionError("Another pilot is connected. Close the other console first.")
            fresh = (self.owner == client and self.ticket and req.get("ticket") == self.ticket
                     and now - self.sent < MAX_AGE)
            self.ticket = None
            dt = min(0.1, now - self.last)
            self.last = now
            live = getattr(self.source, "live", False)
            if live:
                self.source.sync()
            moving = not live and req.get("held") is True and any(axes) and view != "god"
            tool = None if live else getattr(self.source, "manipulator", None)
            if tool:
                enabled = fresh and self.view == view and not observer
                if tool.step(command if enabled else None, dt if fresh else 0.):
                    self.source._cache.clear()
            blocked = False
            task = None
            if observer:
                task = self.source.observe(observer, dt if fresh else 0,
                                           self.view != view or self.owner != client)
            elif self.view == "god":
                fresh = False  # leaving observer mode must not carry over a drive command
            elif moving and fresh:
                blocked = self.source.advance(*axes, dt)
            self.view = view
            images, data = self.source.capture(view, depth, telemetry)
            stereo = len(images) - int(depth) == 2
            monitor = self.source.monitor() if live and telemetry else None
            if monitor:
                images.append(monitor)
            # Reuse individual unchanged JPEGs, including slower depth previews.
            old = {id(pic): buf for pic, buf in self.previous}
            new = [pic for pic in images if id(pic) not in old]
            old.update(zip(map(id, new), encode(new)))
            self.previous = [(pic, old[id(pic)]) for pic in images]
            self.owner, self.ticket = client, secrets.token_hex(12)
            head = json.dumps(dict(scene=self.source.scene, view=view, ticket=self.ticket,
                                   pixels=self.source.size if isinstance(images[0], bytes) else images[0].shape[1],
                                   stereo=stereo, live=live, monitor=bool(monitor),
                                   arm=tool.readings() if tool else None,
                                   coverage=self.source.coverage if live else None,
                                   quality=QUALITY, host_ms=round((time.monotonic()-now)*1000, 1),
                                   status=("paused" if moving and not fresh else "blocked" if blocked
                                           else "moving" if moving else "ready"),
                                   data=data, depth=depth, task=task, sizes=[len(buf) for _, buf in self.previous]),
                              allow_nan=False).encode()
            self.sent = time.monotonic()
            return b"".join([len(head).to_bytes(4, "big"), head, *(buf for _, buf in self.previous)])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 5

    def log_message(self, *_):
        pass

    def local(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in (f"localhost:{port}", f"127.0.0.1:{port}") and
                self.headers.get("Origin") in (None, f"http://{host}"))

    def reply(self, body, mime="text/plain", code=200):
        if code != 200:
            self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.local():
            return self.reply(b"Local only", code=403)
        if self.path not in FILES:
            return self.reply(b"Unknown route", code=404)
        name, mime = FILES[self.path]
        self.reply((STATIC / name).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.reply(b"Local JSON only", code=403)
        if self.path != "/frame":
            return self.reply(b"Unknown route", code=404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2048:
                raise ValueError("Invalid request size")
            req = json.loads(self.rfile.read(size))
            packet = self.server.stream.frame(req)
        except PermissionError as e:
            return self.reply(str(e).encode(), code=409)
        except ValueError as e:
            return self.reply(str(e).encode(), code=400)
        except Exception:
            import traceback
            traceback.print_exc()
            return self.reply(b"Camera unavailable. Check the Quest server.", code=503)
        self.reply(packet, "application/octet-stream")


def serve(make_source, port):
    # Reserve the port before starting a second renderer on a busy machine.
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        source = make_source()
        server.stream = Stream(source)
        if os.getenv("NAV_QUEST_PIPE") == "1":
            def watch_host():
                sys.stdin.buffer.read()
                server.shutdown()
            threading.Thread(target=watch_host, daemon=True).start()
        print(f"Quest console ready at http://localhost:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with server.stream.lock:
                source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="FloorPlan10")
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--size", type=int, choices=(384,512,640,768,896,960,1024,1152,1280,1536), default=SIZE)
    args = parser.parse_args()
    from .simulator import Simulator
    print(f"Loading a separate {args.scene} simulation…", flush=True)
    serve(lambda: Simulator(args.scene, args.size), args.port)


if __name__ == "__main__":
    main()
