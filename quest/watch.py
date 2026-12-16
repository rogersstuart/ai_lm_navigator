"""Read-only desktop spectator. No control requests are sent to the desktop app."""
import http.client
import json
import threading
import time

import numpy as np

from gui.session import rooms_on_disk
from .observer import Observer
from .server import serve
from .simulator import Simulator, DepthPreview


def state(connection, full):
    connection.request("GET", "/api/quest" if full else "/api/state")
    response = connection.getresponse()
    if response.status != 200:
        raise ConnectionError("Desktop state unavailable")
    return json.loads(response.read())


def block(stream, limit):
    size = int.from_bytes(stream.read(4), "big")
    if size > limit:
        raise ValueError("Invalid desktop frame")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


class Desktop:
    """Keep desktop I/O off the stereo rendering path. Hold only the latest observation."""
    def __init__(self, port, full):
        self.port, self.full = port, full
        self.latest = self.picture = None
        self.stop = threading.Event()

    def connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)

    def start(self):
        for target in (self.poll, self.video):
            threading.Thread(target=target, daemon=True).start()

    def poll(self):
        while not self.stop.is_set():
            conn = self.connection()
            try:
                while not self.stop.is_set():
                    data = state(conn, self.full)
                    self.latest = time.monotonic(), data
                    self.stop.wait(.04 if self.full else .25)
            except (OSError, ValueError, http.client.HTTPException):
                self.latest = None
                self.stop.wait(1)
            finally:
                conn.close()

    def video(self):
        while not self.stop.is_set():
            conn = self.connection()
            try:
                conn.request("GET", "/live/stream")
                stream = conn.getresponse()
                if stream.status != 200:
                    raise ConnectionError("No desktop video")
                while not self.stop.is_set():
                    meta = json.loads(block(stream, 4096))
                    jpeg = block(stream, 3_000_000)
                    if jpeg and "robot" in meta:
                        due = meta["due"]
                        self.stop.wait(max(0., min(.5, due - time.monotonic())))
                        self.picture = due, meta["robot"], jpeg
            except (EOFError, OSError, ValueError, KeyError, http.client.HTTPException):
                self.picture = None
                self.stop.wait(1)
            finally:
                conn.close()


class Watch(Simulator):
    live = True

    def __init__(self, desktop, room):
        self.desktop = desktop
        self.coverage = "Live" if desktop.full else "Base only"
        self.last = self.viewer = None
        self.monitor_image = None
        super().__init__(room)

    def sync(self):
        sample, video = self.desktop.latest, self.desktop.picture
        now = time.monotonic()
        if not sample or now - sample[0] > 2:
            self.coverage = "Desktop offline"
            self.monitor_image = None
            return
        _, current = sample
        room = current.get("room")
        if not room or current.get("paused") or current.get("live_on") is False:
            self.coverage = "Live view paused"
            self.monitor_image = None
            return
        if room != self.scene:
            if room not in rooms_on_disk():
                raise ValueError("Room unavailable")
            self.robot.reset(room)
            self.scene, self.last, self.viewer = room, None, None
            self.preview.worker.shutdown()
            self.preview = DepthPreview()
            self._cache.clear()
        self.monitor_image = video[2] if video and now-video[0] < 2 else None
        pose = current.get("robot")
        full = self.desktop.full
        if not full and video and now-video[0] < .45:
            pose = video[1]
        if pose is None:
            self.coverage = "Waiting for robot"
            return
        self.coverage = ("Live" if full else "Base only") + " · " + current.get("phase", "")
        new = (pose, current.get("pitch", 0.), current.get("qpos"))
        if new == self.last:
            return
        c = self.robot
        if full:
            q = np.asarray(new[2], float)
            if q.shape != c.d.qpos.shape or not np.isfinite(q).all():
                raise ValueError("Incompatible desktop model")
            c.d.qpos[:] = q
        c.x, c.z, c.yaw = pose
        c.horizon = new[1]
        c._place_base()
        c._mj.mj_forward(c.m, c.d)
        c._sync_objects()
        self.last = new
        self._cache.clear()

    def monitor(self):
        return self.monitor_image

    def advance(self, *args):
        raise RuntimeError("Read-only viewer")

    def observe(self, command, dt, entering):
        if entering or self.viewer is None:
            self.viewer = Observer(self.robot)
        self.viewer.update(self.robot, command, dt)
        self._cache.pop("god", None)
        return self.coverage

    def capture(self, view, depth, telemetry):
        images, data = super().capture(view, depth, telemetry)
        if not self.desktop.full:
            for key in ("pitch", "lift", "gap"):
                data.pop(key, None)
        return images, data

    def close(self):
        self.desktop.stop.set()
        super().close()


def attach():
    for port, full in ((8766, True), (8765, False)):
        desktop = Desktop(port, full)
        conn = desktop.connection()
        try:
            conn.request("GET", "/api/hello")
            if json.loads(conn.getresponse().read()).get("app") != "robot-navigator":
                continue
            current = state(conn, full)
        except (OSError, ValueError, http.client.HTTPException):
            continue
        finally:
            conn.close()
        if not full:
            print("Standard desktop exports base pose only. Use Robot Navigator Live.bat for arm and objects.")
        room = current.get("room")
        if not room or room not in rooms_on_disk():
            raise SystemExit("Load a room in the desktop app before choosing W.")
        print(f"Watching {room} on {port}. Starting a read-only stereo renderer.", flush=True)
        desktop.start()
        return Watch(desktop, room)
    raise SystemExit("Start Robot Navigator Live.bat and load a room before choosing W.")


if __name__ == "__main__":
    serve(attach, 8773)
