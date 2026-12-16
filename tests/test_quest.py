"""Tests for the Quest 3 joining the app: pointing, picking up, steering and the Wi-Fi bridge, with this test as the
headset. Needs setup_local.sh (skips if FloorPlan10 is missing):  python tests/test_quest.py"""

import hashlib
import io
import json
import math
import os
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
from quest import lan
from quest.link import QuestLink
from quest.observer import controls
from robot.mujoco_sim import scenes_dir
from tests.test_app import call, scripted_session, wait

KEEP = os.getenv("QUEST_PICTURES")                    # a folder for the pictures, to look at


class Goggles:
    """Asks for pictures the way the headset does. The head stands at `at` (its own room: x right, y up, z back)."""

    def __init__(self, frame):
        self.frame, self.ticket, self.head = frame, None, {}
        self.pick = self.stop = 0
        self.aim = None

    def look(self, view="god", **more):
        req = {"client": "test", "view": view, "ticket": self.ticket, "data": True, **more}
        if view == "god":
            req["observer"] = {"pose": [0, 1.6, 0, 1, 0, 0, 0, 1, 0], "ipd": 0.064, "extent": 1.4, "pick": self.pick,
                               "stop": self.stop, "reset": 1, **({"aim": self.aim} if self.aim else {})}
        raw = self.frame(req)
        n = int.from_bytes(raw[:4], "big")
        self.head, at, self.pics = json.loads(raw[4:4 + n]), 4 + n, []
        for size in self.head["sizes"]:
            self.pics.append(np.asarray(Image.open(io.BytesIO(raw[at:at + size]))))
            at += size
        assert at == len(raw)
        self.ticket = self.head["ticket"]
        return self.head

    def point_at(self, viewer, place):
        """Aim the controller, held in front of the chest, at a place in the room."""
        s, c = math.sin(viewer.offset), math.cos(viewer.offset)
        world = np.array([[c, 0, -s], [-s, 0, -c], [0, 1, 0]])
        hand = np.array([0.15, 1.3, -0.25])
        eye = np.array([*viewer.point, 1.6])
        way = world.T @ (np.asarray(place) - (eye + world @ (hand - [0, 1.6, 0])))
        self.aim = [*hand.tolist(), *(way / np.linalg.norm(way)).tolist()]


def keep(name, pics):
    if KEEP:
        Image.fromarray(np.hstack(pics[:2])).save(f"{KEEP}/{name}.jpg")


def test_bad_input_is_refused():
    head = {"pose": [0, 1.6, 0, 1, 0, 0, 0, 1, 0]}
    assert "aim" in controls({**head, "aim": [0, 1, 0, 0, 0, -1]})
    for raw in ({**head, "aim": [0] * 6}, {**head, "aim": [0, 0, 0, 1, 0]}, {"forward": 2}, {"pose": [0] * 9}, {"pick": "x"}):
        try:
            controls(raw)
        except ValueError:
            continue
        raise AssertionError(raw)


def test_look_point_and_pick_up(base, s):
    q = s.quest.headset
    g = Goggles(q.frame)
    g.look()
    head = g.look()
    assert head["live"] is False and len(g.pics) == 2 and not np.array_equal(*g.pics)
    assert g.pics[0].shape[0] == head["pixels"] and g.pics[0].std() > 20
    mug = next(o for o in s.c.objects if o["type"] == "Mug")
    spot = min(s.c.view_spots(mug["id"], 1.2, 2.5), key=lambda p: math.dist((p[0] * 0.1, p[1] * 0.1), mug["pos"][:2]))
    q.viewer.point = np.array(spot) * 0.1             # walk to where it is in view, and face it
    q.viewer.offset = math.atan2(*(mug["pos"][:2] - q.viewer.point))
    g.point_at(q.viewer, mug["pos"])
    head = g.look()
    keep("pointing", g.pics)
    print("    pointing at:", head["hover"], head["task"])
    assert head["hover"] == {"name": "mug", "ok": True}
    assert 0.3 < head["reach"] < 6
    g.pick += 1
    g.look()
    wait(base, "running", 5)
    seen, t0, n = set(), time.time(), 0
    while (st := s.snapshot())["phase"] == "running":
        seen.add(g.look()["task"])
        n += 1
        if st["spots"] and KEEP and "spots" not in seen:
            seen.add("spots")
            keep("thinking", g.pics)
        assert g.head["live"], "nobody else may steer while the robot works"
        assert time.time() - t0 < 240
    print(f"    {n / (time.time() - t0):.0f} pictures a second while it worked; it said:", sorted(seen)[:6])
    assert st["outcome"]["ok"], st["outcome"]
    assert s.c.held({"Mug"}) and st["holding"] == "mug"
    head = g.look()
    keep("holding", g.pics)
    assert head["holding"] and "put it back" in head["task"]
    g.look("gripper")
    keep("gripper", g.pics)
    g.look()
    g.pick += 1
    g.look()
    wait(base, "running", 5)
    st = wait(base, "ready", 60)
    assert st["holding"] is None and not s.c.held({"Mug"}) and s.quest.headset.hands.folded()
    assert s.c.objects and next(o for o in s.c.objects if o["type"] == "Mug")["pos"][2] > 0.6, "it fell"


def test_steering_needs_a_fresh_picture(base, s):
    g, c = Goggles(s.quest.headset.frame), s.c
    g.look("eyes")
    before = c.yaw
    for _ in range(5):
        g.look("eyes", held=True, turn=1.0)
    assert 1 < abs((c.yaw - before + 180) % 360 - 180) < 60
    assert abs(s.snapshot()["robot"][2] - c.yaw) < 1e-6           # and the screen knows
    before, g.ticket = c.yaw, "old"
    g.look("eyes", held=True, turn=1.0)
    assert c.yaw == before
    g.look("eyes", depth=True)
    g.look("eyes", depth=True)
    assert len(g.pics) == 3 and g.pics[2].shape[:2] == (256, 256)


def test_arm_by_hand(base, s):
    g = Goggles(s.quest.headset.frame)
    g.look("outside")
    g.look("outside", held=True, arm={"mode": "joints", "epoch": 1, "axes": [0] * 6, "preset": "ready"})
    for _ in range(200):
        head = g.look("outside", held=True, arm={"mode": "joints", "epoch": 1, "axes": [0] * 6, "preset": "ready"})
        if head["arm"]["status"] == "At ready":
            break
    assert head["arm"]["status"] == "At ready" and not head["arm"]["folded"]
    assert g.look("outside", held=True, drive=1.0)["status"] == "blocked", "driving with the arm out"
    g.look("outside", held=True, arm={"mode": "joints", "epoch": 2, "axes": [0] * 6, "preset": "fold"})
    for _ in range(200):
        head = g.look("outside", held=True, arm={"mode": "joints", "epoch": 2, "axes": [0] * 6, "preset": "fold"})
        if head["arm"]["folded"]:
            break
    assert head["arm"]["folded"]


def test_over_the_bridge(base, s):
    """Find the PC, pair with a code typed into the app, get a picture, and be known the next time."""
    with tempfile.TemporaryDirectory() as tmp:
        stop, port = threading.Event(), 18774
        bridge = threading.Thread(target=lan.run, args=(lan.App(s.port), Path(tmp), stop, port, "127.0.0.1"), daemon=True)
        bridge.start()
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.settimeout(1)
        for _ in range(20):
            udp.sendto(b"RNQ2 " + b"a" * 32, ("127.0.0.1", port))
            try:
                kind, nonce, fingerprint, _ = udp.recv(256).split(b" ")
                break
            except OSError:
                continue
        assert (kind, nonce) == (b"RNQ2", b"a" * 32)
        token, salt, code = b"1" * 64, b"2" * 32, b"AB12CD"

        def connect(mode):
            raw = socket.create_connection(("127.0.0.1", port), 5)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
            tls = ctx.wrap_socket(raw)
            assert hashlib.sha256(tls.getpeercert(True)).hexdigest().encode() == fingerprint
            tls.sendall(token + mode)
            return tls

        def frame(tls):
            def ask(req):
                body = json.dumps(req).encode()
                tls.sendall(struct.pack(">I", len(body)) + body)
                size, = struct.unpack(">i", lan.receive(tls, 4))
                assert size > 0, lan.receive(tls, -size)
                return lan.receive(tls, size)
            return ask
        tls = connect(b"P")
        assert lan.receive(tls, 1) == b"?"
        tls.sendall(hashlib.sha256(fingerprint + token + code + salt).hexdigest().encode())
        for _ in range(50):
            if s.snapshot()["quest"]["phase"] == "code":
                break
            time.sleep(0.1)
        assert call(base, "/api/quest/code", {"code": "ab"})[0] == 400
        assert call(base, "/api/quest/code", {"code": "ab12cd"})[0] == 200
        assert lan.receive(tls, 7) == b"=" + code
        tls.sendall(salt)
        assert lan.receive(tls, 1) == b"+"
        time.sleep(1.6)                               # (the one before counts as connected for this long)
        g = Goggles(frame(tls))
        assert g.look("eyes")["scene"] == "FloorPlan10"
        time.sleep(1.2)
        assert s.snapshot()["quest"]["phase"] == "connected" and s.snapshot()["quest"]["paired"]
        tls.close()
        tls = connect(b"R")                           # the second time without a code
        assert lan.receive(tls, 1) == b"+"
        tls.close()
        stop.set()
        bridge.join(3)
    assert call(base, "/quest/frame", {"view": "nothing"})[0] == 400
    assert call(base, "/quest/frame", {}, Origin="http://elsewhere.com")[0] == 403


if __name__ == "__main__":
    test_bad_input_is_refused()
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    with tempfile.TemporaryDirectory() as tmp:
        s = scripted_session(tmp)
        server = app.serve(s, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://localhost:{server.server_port}"
        call(base, "/api/load", {"room": "FloorPlan10"})
        wait(base, "ready")
        s.quest = QuestLink(s, bridge=False)
        while not s.quest.state()["phase"] == "waiting":
            assert s.quest.error is None, s.quest.error
            time.sleep(0.2)
        try:
            for name, fn in list(globals().items()):
                if name.startswith("test_") and fn.__code__.co_argcount:
                    if len(sys.argv) < 2 or sys.argv[1] in name:
                        fn(base, s)
                        print("  ok:", name)
        finally:
            s.close()
    print("OK: all Quest tests pass")
    os._exit(0)
