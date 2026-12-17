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

import av
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
from quest import lan
from quest.link import QuestLink
from quest.observer import controls
from robot import arm as robot_arm
from robot.mujoco_sim import scenes_dir
from tests.test_app import call, scripted_session, wait

KEEP = os.getenv("QUEST_PICTURES")                    # a folder for the pictures, to look at


class Goggles:
    """Asks for pictures the way the headset does. The head stands at `at` (its own room: x right, y up, z back)."""

    def __init__(self, frame, film=True):
        self.frame, self.ticket, self.head = frame, None, {}
        self.film = av.CodecContext.create("h264", "r") if film else None
        self.whole = True
        self.pick = self.stop = 0
        self.aim = None

    def look(self, view="god", **more):
        req = {"client": "test", "view": view, "ticket": self.ticket, "data": True, **more}
        if view == "god":
            req["observer"] = {"pose": [0, 1.6, 0, 1, 0, 0, 0, 1, 0], "ipd": 0.064, "extent": 1.4, "pick": self.pick,
                               "stop": self.stop, "reset": 1, **({"aim": self.aim} if self.aim else {})}
        if self.film:
            req.update(film="h264", whole=self.whole)
        raw = self.frame(req)
        n = int.from_bytes(raw[:4], "big")
        self.head, at, self.pics = json.loads(raw[4:4 + n]), 4 + n, []
        for k, size in enumerate(self.head["sizes"]):
            if self.head.get("film") and k == 0:      # both eyes side by side; each picture needs the one before
                got = self.film.decode(av.Packet(raw[at:at + size]))
                assert len(got) == 1, "a picture was held back"
                self.pics += np.hsplit(got[0].to_ndarray(format="rgb24"), 2)
                self.whole = False
            else:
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
    assert head["hover"]["name"] == "mug" and head["hover"]["ok"]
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
    assert s.belief.grid is s.keeper.grid, "the job went on with the map it had"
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
    assert st["holding"] is None and not s.c.held({"Mug"}) and s.manual().folded()
    assert s.c.objects and next(o for o in s.c.objects if o["type"] == "Mug")["pos"][2] > 0.6, "it fell"


def test_xray(base, s):
    """Button B: the room dimmed, and over it what the robot believes as a 3D model (gui/belief.py), after the grab above."""
    g = Goggles(s.quest.headset.frame)
    g.look()
    plain = g.look()["depth"], [p.copy() for p in g.pics]
    for _ in range(3):
        head = g.look(depth=True)
    keep("xray", g.pics)
    assert not plain[0] and head["depth"] and head["depth_title"] == "ROBOT'S DEPTH" and len(g.pics) == 3, head
    version, model = s.belief.scene()
    places, pose = model["places"], s.belief.pose
    print(f"    its model: {len(places)} corners, {len(model['triangles']) // 3} triangles from {s.belief.sightings} "
          f"depth pictures; it thinks it is {100 * math.dist((pose.x, pose.z), (s.c.x, s.c.z)):.0f} cm from where it is")
    assert len(places) > 1000 and np.mean((places[:, 2] > -0.15) & (places[:, 2] < 2.8)) > 0.95
    assert math.dist((pose.x, pose.z), (s.c.x, s.c.z)) < 0.3
    eye, was = g.pics[0].astype(int), plain[1][0].astype(int)
    vivid = (eye.max(2) - eye.min(2) > 120).mean()
    print(f"    brightness {was.mean():.0f} -> {eye.mean():.0f}; {vivid:.0%} of the picture is its model")
    assert vivid > 0.05
    assert not g.look()["depth"]


def test_grab_after_leaving_the_arm_out(base, s):
    """Somebody steers, reaches out, hands back with the arm still out, and points: it folds and gets on with it. (It
    broke off at once: folding asked the map, which had no picture in it yet.)"""
    s.take_over(True)
    for k in range(25):
        s.steer({"arm": {"mode": "nudge", "epoch": 7, "preset": "ready" if k == 0 else None, "move": [0, 0.6, 0.3, 0, 0, 0]}})
        time.sleep(0.05)
    assert not s.manual().folded()
    s.take_over(False)
    mug = next(o for o in s.c.objects if o["type"] == "Mug")
    s.ask_grab(mug["id"])
    wait(base, "running", 5)
    st = wait(base, "ready", 240)
    print("    with the arm left out:", st["outcome"]["title"], "-", st["outcome"]["detail"])
    assert st["outcome"]["title"] != "The run broke off" and s.manual().folded() or st["holding"], st["outcome"]
    if st["holding"]:
        s.ask_put_back()
        wait(base, "running", 5)
        wait(base, "ready", 120)


def test_film_starts_anew_when_asked(base, s):
    """A headset that has lost a picture asks for one that stands alone; an old one without H.264 still gets JPEGs."""
    g = Goggles(s.quest.headset.frame)
    g.look()
    assert g.head["film"] == "whole"
    first = g.head["sizes"][0]
    g.look()
    assert g.head["film"] == "next" and g.head["sizes"][0] < first / 2
    before = g.pics[0]
    g.film, g.whole = av.CodecContext.create("h264", "r"), True
    g.look()
    assert g.head["film"] == "whole" and np.abs(g.pics[0].astype(int) - before).mean() < 3
    old = Goggles(s.quest.headset.frame, film=False)
    time.sleep(1.6)
    old.look()
    assert old.head["film"] is None and np.abs(old.pics[0].astype(int) - before).mean() < 3
    time.sleep(1.6)


def test_steering_needs_a_fresh_picture(base, s):
    g, c = Goggles(s.quest.headset.frame), s.c
    g.look("eyes")
    try:
        g.look("eyes", turn=1.0)
        raise AssertionError("it moved without anybody taking over")
    except ValueError:
        pass
    g.look("eyes", manual=True)
    before = c.yaw
    for _ in range(8):
        g.look("eyes", manual=True, turn=1.0)
    assert 1 < abs((c.yaw - before + 180) % 360 - 180) < 70
    assert abs(s.snapshot()["robot"][2] - c.yaw) < 1e-6           # and the screen knows
    for _ in range(15):
        g.look("eyes", manual=True)
    before, g.ticket = c.yaw, "old"
    g.look("eyes", manual=True, turn=1.0)
    assert abs(c.yaw - before) < 0.1
    g.look("eyes", depth=True)
    g.look("eyes", depth=True)
    # (the panel: the robot's own depth picture once it has one, else what its head cameras make of it)
    assert len(g.pics) == 3 and g.pics[2].shape[0] == g.pics[2].shape[1] >= 256 and not s.snapshot()["manual"]


def _arm(epoch, **kw):
    return {"mode": "hand", "epoch": epoch, "pose": [0.2, 1.2, -0.3, 0, 0, 0, 1, 0], **kw}


def test_arm_and_driving_at_once(base, s):
    """From next to the robot: reach out, then the robot's hand goes where the person's goes in the room, while it
    drives. And back to automatic."""
    g, c, q = Goggles(s.quest.headset.frame), s.c, s.quest.headset
    call(base, "/api/place", {"x": s.c.x, "z": s.c.z, "yaw": s.c.yaw})
    time.sleep(1)
    g.look()
    for _ in range(200):
        head = g.look(manual=True, arm=_arm(1, preset="ready"))
        if (head["arm"] or {}).get("status") == "there: ready":
            break
    assert head["arm"]["status"] == "there: ready" and not head["arm"]["folded"] and "You steer" in head["task"]
    grip = lambda: c.to_world(robot_arm.forward(c.real_arm()["q"])["grip"])
    g.look(manual=True, arm=_arm(2))
    start, world = grip(), q.viewer.world
    for k in range(1, 21):                            # 10 cm to the right as the person stands, 4 cm up
        a = _arm(2)
        a["pose"][0] += 0.005 * k
        a["pose"][1] += 0.002 * k
        g.look(manual=True, arm=a)
    for _ in range(6):
        g.look(manual=True, arm=a)
    moved, wish = grip() - start, world @ np.array([0.10, 0.04, 0.0])
    print("    hand moved", moved.round(3), "wanted", wish.round(3))
    assert np.linalg.norm(moved - wish) < 0.025
    at, gap = (c.x, c.z, c.yaw), c.arm()["open"]
    for _ in range(25):
        head = g.look(manual=True, turn=-0.6, arm={**a, "jaw": 1})
    assert abs((c.yaw - at[2] + 180) % 360 - 180) > 5 and c.arm()["open"] > gap + 0.02, "both at once"
    for _ in range(250):                              # (no "arm" in a frame while the map keeper had the robot)
        head = g.look(manual=True, arm=_arm(3, preset="fold", jaw=-1))
        if (head["arm"] or {}).get("folded"):
            break
    assert head["arm"]["folded"], (head["arm"], head.get("task"), head.get("status"))
    for _ in range(250):                              # straight on: it stops at the furniture, and never inside it
        g.look(manual=True, drive=1.0)
        assert c._clear(c.x, c.z), ("inside", c.m.body(c.m.geom_bodyid[c.touched_geom]).name,
                                    c.d.geom_xpos[c.touched_geom].round(2).tolist(), round(c.x, 2), round(c.z, 2))
    assert "in the way" in g.look(manual=True, drive=1.0)["status"]
    g.look()
    assert not s.snapshot()["manual"]


def test_taking_over_in_the_middle_and_handing_back(base, s):
    g, c = Goggles(s.quest.headset.frame), s.c
    s.ask_place(*s.room_start)
    time.sleep(1.5)
    mug = next(o for o in c.objects if o["type"] == "Mug")
    s.ask_grab(mug["id"])
    t0 = time.time()
    while time.time() - t0 < 12:
        g.look()
    assert g.head["live"]
    while g.look(manual=True)["live"]:                # taken over: it stops
        assert time.time() - t0 < 40
    assert s.snapshot()["waits"] == "mug" and "then on with the mug" in g.head["task"]
    yaw = c.yaw
    for _ in range(25):
        g.look(manual=True, turn=1.0)
    assert abs((c.yaw - yaw + 180) % 360 - 180) > 10
    assert call(base, "/api/run", {"target": "Mug", "goal": "identify", "start": [0, 0, 0]})[0] == 400
    for _ in range(15):
        g.look(manual=True)
    g.look()                                          # handed back: on with the mug, from here
    t0 = time.time()
    while s.snapshot()["phase"] != "running":
        g.look()
        assert time.time() - t0 < 10
    while s.snapshot()["phase"] == "running":
        g.look()
        assert time.time() - t0 < 240
    print("    after handing back:", s.snapshot()["outcome"]["title"])
    assert s.snapshot()["outcome"]["ok"] and s.snapshot()["holding"] == "mug"
    s.ask_put_back()
    wait(base, "ready", 60)


def test_keyboard(base, s):
    """The app's own way of steering, without a headset."""
    assert call(base, "/api/steer", {"drive": 1})[1] == {"ok": False}
    assert call(base, "/api/manual", {"on": True})[0] == 200
    yaw, t0 = s.c.yaw, time.time()
    while time.time() - t0 < 1.0:
        code, r = call(base, "/api/steer", {"turn": 1, "arm": {"mode": "nudge", "move": [0, 0, 0, 0, 0, 0], "jaw": 1}})
        assert code == 200 and r["ok"]
        time.sleep(0.04)
    assert 25 < abs((s.c.yaw - yaw + 180) % 360 - 180) < 80 and r["arm"]["gap"] > 50
    assert call(base, "/api/steer", {"drive": 7})[0] == 400
    call(base, "/api/manual", {"on": False})


def test_the_map_is_kept(base, s):
    """The robot maps from the moment the room is loaded (robot/keeper.py), also while somebody steers it, and every job
    starts from that map instead of an empty one."""
    keeper = s.keeper
    assert keeper is not None and keeper.pictures >= 1 and keeper.grid.origin is not None
    before, known = keeper.pictures, int((np.abs(keeper.grid.prob() - 0.5) > 0.15).sum())
    call(base, "/api/manual", {"on": True})
    t0, answers = time.time(), []
    while time.time() - t0 < 2.5:                     # turn round by hand
        answers.append(call(base, "/api/steer", {"turn": 1})[1]["ok"])
        time.sleep(0.04)
    call(base, "/api/manual", {"on": False})
    print(f"    {sum(answers)} of {len(answers)} steering commands taken while it mapped")
    assert sum(answers) >= 0.8 * len(answers), "mapping must not get in the way of steering"
    time.sleep(1.5)
    now = int((np.abs(keeper.grid.prob() - 0.5) > 0.15).sum())
    print(f"    turning by hand: {keeper.pictures - before} more pictures, {known} -> {now} cells of floor known")
    assert keeper.pictures > before and now > known
    assert s.belief.grid is keeper.grid, "the X-ray shows that same map"


def test_rearranging(base, s):
    """Put a chair in the robot's way, open a door; with the app, with the headset, and while it works."""
    c, room = s.c, call(base, "/api/room")[1]
    chair = next(m for m in room["movables"] if m["type"] == "Chair")
    door = next(m for m in room["movables"] if m["type"] == "Fridge")
    a = math.radians(c.yaw)
    x, z = c.x + 0.9 * math.sin(a), c.z + 0.9 * math.cos(a)
    assert call(base, "/api/rearrange", {"id": chair["id"], "x": x, "z": z})[1]["says"] == "done"
    assert not c._clear(x, z), "the chair is in the way now"
    assert call(base, "/api/room")[1]["version"] == room["version"] + 1
    assert call(base, "/api/rearrange", {"id": chair["id"], "x": c.x, "z": c.z})[1]["says"] == "the robot is in the way"
    assert call(base, "/api/rearrange", {"id": door["id"], "x": 0, "z": 0})[0] == 400
    q = c.d.qpos.copy()
    assert call(base, "/api/rearrange", {"id": door["id"], "open": True})[1]["says"] == "done"
    assert (np.abs(c.d.qpos - q) > 0.1).any()
    call(base, "/api/place", {"x": c.x, "z": c.z, "yaw": c.yaw})
    time.sleep(1.5)
    assert not c._clear(x, z), "a new start keeps the room as it was rearranged"
    # with the headset: point at the chair, hold the grip, swing the beam, let go
    g, h = Goggles(s.quest.headset.frame), s.quest.headset
    o = next(o for o in c.objects if o["id"] == chair["id"])
    h.viewer = None
    g.look()
    def in_the_way(p):                                # (the robot between them hides the chair from the beam)
        a, b, r = np.array(p) * .1, o["pos"][:2], np.array([c.x, c.z])
        t = np.clip((r - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(a + t * (b - a) - r) < 0.45
    spots = sorted((p for p in c.view_spots(o["id"], 1.0, 2.5) if not in_the_way(p)),
                   key=lambda p: abs(math.dist((p[0] * .1, p[1] * .1), o["pos"][:2]) - 1.5))
    for spot in spots[:40]:                           # where the beam meets the chair first, not a shelf in front of it
        h.viewer.point = np.array(spot) * 0.1
        h.viewer.offset = math.atan2(*(o["pos"][:2] - h.viewer.point))
        g.point_at(h.viewer, o["pos"] + [0, 0, 0.2])
        head = g.look()
        if head["hover"] and head["hover"]["name"] == "chair":
            break
    assert head["hover"]["kind"] == "move" and "Hold the grip" in head["task"], (head["hover"], head["task"])
    was = o["pos"].copy()
    # Swing the beam sideways (it is carried at the same distance along the beam), to the side with open floor.
    line = (was[:2] - h.viewer.point) / np.linalg.norm(was[:2] - h.viewer.point)
    free = c._free_cells()
    toward = max((np.r_[-line[1], line[0], 0], np.r_[line[1], -line[0], 0]),
                 key=lambda d: sum((round((was[0] + k * d[0]) / .1), round((was[1] + k * d[1]) / .1)) in free for k in (.4, .5, .6)))
    for k in range(12):
        g.point_at(h.viewer, was + 0.04 * k * toward + [0, 0, 0.2])
        req_hold(g, True)
    req_hold(g, False)
    moved = math.dist(next(o for o in c.objects if o["id"] == chair["id"])["pos"][:2], was[:2])
    print(f"    the headset carried the chair {moved:.2f} m ({h.said and h.said[0]})")
    assert moved > 0.15
    # while it works: a door opens in front of it
    s.ask_place(*s.room_start)
    time.sleep(1.5)
    s.ask_run("Mug", "identify", list(s.room_start), 2)
    time.sleep(3)
    other = next(m for m in room["movables"] if m["kind"] == "open" and m["id"] != door["id"])
    says = call(base, "/api/rearrange", {"id": other["id"], "open": True})[1]["says"]
    assert "between two of the robot's steps" in says, says
    wait(base, "ready", 300)
    assert c.changes >= 4 and not c.later


def req_hold(g, hold):
    """One picture with the right grip held or not."""
    keep = g.look
    req = {"client": "test", "view": "god", "ticket": g.ticket, "data": True,
           "observer": {"pose": [0, 1.6, 0, 1, 0, 0, 0, 1, 0], "ipd": 0.064, "extent": 1.4, "pick": g.pick, "stop": g.stop,
                        "reset": 1, "hold": hold, **({"aim": g.aim} if g.aim else {})}}
    if g.film:
        req.update(film="h264", whole=g.whole)
    raw = g.frame(req)
    n = int.from_bytes(raw[:4], "big")
    g.head = json.loads(raw[4:4 + n])
    g.ticket = g.head["ticket"]
    if g.film and g.head.get("film"):
        g.film.decode(av.Packet(raw[4 + n:4 + n + g.head["sizes"][0]]))
        g.whole = False
    del keep


def test_switching_on_twice_leaves_nothing_behind(base, s):
    """An old bridge is told to end, and a room that was still loading for an old headset is let go of."""
    from quest.headset import Headset
    made = []

    class Slow:
        def __init__(self, *_):
            made.append(self)
            self.stopped = False
            time.sleep(0.5)

        def stop(self):
            self.stopped = True
    h = Headset(s, mirror=Slow)
    t = threading.Thread(target=h.prepare)
    t.start()
    time.sleep(0.2)
    h.close()
    t.join()
    assert len(made) == 1 and made[0].stopped and h.mirror is None
    assert call(base, "/quest/bridge", {"event": "state", "id": "of an old one"})[1] == {"end": True}
    assert "end" not in call(base, "/quest/bridge", {"event": "state", "id": s.quest.id})[1]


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
        s.room_start = s.c.x, s.c.z, s.c.yaw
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
