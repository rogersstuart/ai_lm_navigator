"""Tests for the app: a whole run through its web interface, on the real simulator with a scripted GPT.
Needs setup_local.sh (skips if FloorPlan10 is missing):  python tests/test_app.py"""

import json
import math
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
from gui.runlog import explain
from gui.session import Session, verdict
from robot.mujoco_sim import scenes_dir

KEY = "sk-proj-secret-123"


class ScriptedGPT:
    """Answers like GPT would, but knows from the simulator where things are. `slow` = seconds per answer."""

    def __init__(self, session, slow=0.0):
        self.session, self.slow, self.surveys = session, slow, 0
        self.chat = NS(completions=NS(create=self._create))

    def _where(self, v, kinds):
        """Box of a visible object of one of `kinds` in view `v`, in its shown picture, or None."""
        c, p = self.session.c, v.frame.pose
        eye, a = np.array([p.x, p.z, 1.576]), math.radians(p.yaw_deg)
        fwd, up, right = np.array([math.sin(a), math.cos(a), 0]), np.array([0, 0, 1.0]), np.array([math.cos(a), -math.sin(a), 0])
        for o in c.objects:
            d = o["pos"] - eye
            if o["type"] in kinds and np.linalg.norm(d) < 4.5 and c._sees(o, eye, fwd, up):
                z = d @ fwd
                x, y, r, k = .5 + d @ right / z / 2, .5 - d[2] / z / 2, o["narrow"] / z / 4, o["size"][2] / z / 4
                x0, y0, x1, y1 = v.window
                q = [(x - r - x0) / (x1 - x0), (y - k - y0) / (y1 - y0), (x + r - x0) / (x1 - x0), (y + k - y0) / (y1 - y0)]
                if min(q) > 0 and max(q) < 1:
                    return q
        return None

    def _create(self, **req):
        time.sleep(self.slow)
        agent = self.session.watch.agent
        if not hasattr(agent, "_spied"):              # remember which close-up was taken last
            take, agent._spied = agent._closeup, True
            agent._closeup = lambda *a: setattr(self, "closeup", take(*a)) or self.closeup
        if req["response_format"]["json_schema"]["name"] == "identify":
            r = {"shape": "A small round vessel with an open top.", "what": "a mug", "is_target": True, "box": None}
            r["box"] = self._where(self.closeup, {"Mug", "Cup"})
        else:
            self.surveys += 1
            r = {"scene": "A kitchen with an island and a long counter along the wall.", "target": None,
                 "points": [], "pins": [], "surfaces": []}
            for i, v in enumerate(agent.views):
                box = self._where(v, {"Mug", "Cup"})
                if box and self.surveys > 1:
                    r["target"] = {"view": i, "box": box}
            if not r["target"]:
                for i, v in enumerate(agent.views):
                    for kind, what, chance in (("CoffeeMachine", "counter by the coffee machine", 80),
                                               ("Sink", "edge of the sink", 45), ("Fridge", "top of the fridge", 10)):
                        b = self._where(v, {kind})
                        if b and v.closeup is None:
                            r["points"].append({"what": what, "kind": "surface", "view": i, "chance": chance,
                                                "point": [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]})
        return NS(choices=[NS(message=NS(content=json.dumps(r)))],
                  usage=NS(prompt_tokens=3100, completion_tokens=180))


def scripted_session(runs, slow=0.0) -> Session:
    s = Session(client_factory=lambda key: ScriptedGPT(s, slow), runs=Path(runs), key_file=Path(runs) / "key" / "openai_key")
    return s


def call(base, path, data=None, **headers):
    req = urllib.request.Request(base + path, None if data is None else json.dumps(data).encode(),
                                 {**({"Content-Type": "application/json"} if data is not None else {}), **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body, code = r.read(), r.status
    except urllib.error.HTTPError as e:
        body, code = e.read(), e.code
    return code, (json.loads(body) if body[:1] in b"[{n" else body)


def wait(base, phase, secs=240, until=None):
    end = time.time() + secs
    while time.time() < end:
        s = call(base, "/api/state")[1]
        if s["phase"] == phase and (until is None or until(s)):
            return s
        assert s["phase"] != "error" and not (phase == "running" and s["outcome"]), s
        time.sleep(0.2)
    raise AssertionError(f"still {s['phase']} after {secs} s")


def test_room_lists_places_and_targets(base, s):
    assert "FloorPlan10" in call(base, "/api/rooms")[1]
    assert call(base, "/api/load", {"room": "FloorPlan10"})[0] == 200
    assert call(base, "/api/load", {"room": "FloorPlan10"})[0] == 400        # busy
    wait(base, "ready")
    room = call(base, "/api/room")[1]
    kinds = {t["type"]: t for t in room["targets"]}
    assert kinds["Mug"]["can_grab"] and not kinds["Fridge"]["can_grab"]
    assert kinds["Mug"]["in_sight"] and not kinds["Egg"]["in_sight"]          # the egg is in the fridge
    assert "Cup" in room["same"]["Mug"] and not any("Wall" in k or "Door" in k for k in kinds)
    assert call(base, "/live/plan.jpg")[1][:2] == b"\xff\xd8"


def test_floor_plan_lines_up_with_the_room(base, s):
    """The tomato must show up at the tomato's place, with pale counter left and right of it."""
    tomato = next(o for o in s.c.objects if o["type"] == "Tomato")
    pic, (x0, z0, x1, z1) = s.c.floor_plan()
    h, w = pic.shape[:2]
    assert abs(w / h - (x1 - x0) / (z1 - z0)) < 0.01
    u, v = int((tomato["pos"][0] - x0) / (x1 - x0) * w), int((z1 - tomato["pos"][1]) / (z1 - z0) * h)

    def redness(du):
        patch = pic[v - 12:v + 13, u + du - 12:u + du + 13].reshape(-1, 3).astype(float)
        return np.median(patch[:, 0] - patch[:, 2])
    assert redness(0) > 100 > 40 > max(redness(-45), redness(45)), [redness(d) for d in (-45, 0, 45)]


def test_placing_the_robot(base, s):
    x, z = (v * 0.1 for v in sorted(s.c._free_cells())[200])
    before = call(base, "/api/state")[1]["pics"]["camera"]
    assert call(base, "/api/place", {"x": x, "z": z, "yaw": 135})[0] == 200
    st = wait(base, "ready", until=lambda q: q["pics"].get("camera", 0) > before)
    assert np.allclose(st["robot"], [x, z, 135])
    call(base, "/api/place", {"x": 99, "z": 0, "yaw": 0})
    st = wait(base, "ready", until=lambda q: q["message"])
    assert "cannot stand" in st["message"] and np.allclose(st["robot"], [x, z, 135])


def test_whole_run_and_its_prompt_log(base, s):
    start = [-3.0, -1.0, 90.0]
    assert call(base, "/api/run", {"target": "Dragon", "goal": "identify", "start": start})[0] == 400
    assert call(base, "/api/run", {"target": "Mug", "goal": "identify", "start": start})[0] == 200
    assert call(base, "/api/place", {"x": 0, "z": 0, "yaw": 0})[0] == 400                   # not while it runs
    wait(base, "running", until=lambda q: {"camera", "depth", "map"} <= set(q["pics"]))
    st = wait(base, "ready")
    assert st["outcome"]["ok"] is True, st["outcome"]
    assert np.allclose(st["trail"][0], start[:2], atol=1e-6) and st["pins"]
    log = call(base, f"/runs/{st['run']}/log.json")[1]
    asks = [i for i in log["items"] if i["kind"] == "ask"]
    assert [a["question"] for a in asks][0] == "survey" and asks[-1]["question"] == "identify"
    assert all(a["status"] == "done" and a["tokens"]["in"] == 3100 for a in asks)
    assert "eyes and judgement" in asks[0]["system"]
    assert all(i["caption"].startswith("VIEW") for i in asks[0]["images"])          # (photos only, no map)
    assert "Mug (a cup counts too)" in asks[0]["text"] and "VIEW" not in asks[0]["text"]
    for im in (i for a in asks for i in a["images"]):
        assert call(base, f"/runs/{st['run']}/{im['src']}")[1][:2] == b"\xff\xd8"
    code, video = call(base, f"/runs/{st['run']}/video.mp4", Range="bytes=0-99")
    assert code == 206 and len(video) == 100
    assert call(base, "/api/runs")[1][0]["id"] == st["run"]


def test_live_view_is_smooth_and_keeps_the_speed_limit(base, s):
    """At least 24 fps while driving, small sub-steps, never faster than the robot could go."""
    from gui.live import SPEED
    assert call(base, "/api/run", {"target": "Mug", "goal": "identify", "start": [-3.0, -1.0, 270]})[0] == 200
    stream = urllib.request.urlopen(base + "/live/stream", timeout=60)
    part = lambda: stream.read(int.from_bytes(stream.read(4), "big"))
    seen, shown, end = [], 0.0, time.monotonic() + 45
    while time.monotonic() < end and call(base, "/api/state")[1]["phase"] == "running":
        about, jpeg = json.loads(part()), part()
        if jpeg and (seen or about["robot"] == [-3.0, -1.0, 270.0]):           # (it is put at the start first)
            assert jpeg[:2] == b"\xff\xd8"
            shown = max(shown, about["due"], time.monotonic())                  # as the page does
            seen.append((shown, *about["robot"]))
    stream.close()
    call(base, "/api/stop", {})
    wait(base, "ready", secs=60)
    gaps, far = [], 0
    for (t0, x0, z0, a0), (t1, x1, z1, a1) in zip(seen, seen[1:]):
        step, turn = math.dist((x0, z0), (x1, z1)), abs((a1 - a0 + 180) % 360 - 180)
        if step > 0.001 or turn > 0.1:
            gaps.append(t1 - t0)
            far += step
    fps = len(gaps) / sum(gaps)
    print(f"     live: {fps:.0f} fps in motion, 95% of gaps under {np.percentile(gaps, 95) * 1000:.0f} ms, longest {max(gaps) * 1000:.0f} ms, "
          f"top speed {_top_speed(seen):.2f} m/s, {far:.1f} m driven")
    assert fps >= 24 and np.percentile(gaps, 95) < 0.045 and max(gaps) < 0.15 and _top_speed(seen) < SPEED * 1.15 and len(gaps) > 100


def test_arm_moves_in_real_time(base, s):
    """Its motion comes in tiny pieces: they must play back to back, not one per reserve."""
    s.live.jump(s.c)
    s.live.awake, s.c.on_motion = True, lambda sec=None: s.live.move(s.c, sec)
    now = s.c.arm()["q"]
    up = now.copy()
    up[0] += 0.1                                      # (the lift, which is free to move even when folded)
    t = time.monotonic()
    s.c.move_arm(np.array([now, up]), np.array([0.0, 1.5]), seconds=0.5)
    s.live.drain()
    took = time.monotonic() - t
    s.c.on_motion, s.live.awake = None, False
    print(f"     2 s of arm motion took {took:.1f} s")
    assert 1.9 < took < 3.5, took


def _top_speed(seen, over=0.5):
    best = 0.0
    for i, (t, x, z, _) in enumerate(seen):
        j = next((k for k in range(i, len(seen)) if seen[k][0] - t >= over), None)
        if j:
            best = max(best, sum(math.dist(p[1:3], q[1:3]) for p, q in zip(seen[i:j], seen[i + 1:j + 1])) / (seen[j][0] - t))
    return best


def test_gripper_test_mode(base, s):
    """One object, no GPT: it knows where the test can start, does it, and reports what happened."""
    mug = next(t for t in s.room["targets"] if t["type"] == "Mug")
    assert call(base, "/api/sight", {"id": mug["id"]})[0] == 200
    st = wait(base, "ready", until=lambda q: (q["sight"] or {}).get("id") == mug["id"])
    cells = st["sight"]["cells"]
    assert len(cells) > 20
    for bad in ([["nonsense", [0, 0]]], [[mug["id"], [0]]], [[mug["id"], [0, "x"]]], []):
        assert call(base, "/api/drill", {"what": "grab", "jobs": bad})[0] == 400, bad
    i, j = min(cells, key=lambda q: abs(math.dist((q[0] * .1, q[1] * .1), mug["at"][:2]) - 1.5))
    assert call(base, "/api/drill", {"what": "grab", "jobs": [[mug["id"], [i * .1, j * .1]]]})[0] == 200
    st = wait(base, "ready", until=lambda q: q["outcome"])
    assert st["outcome"]["ok"] and st["results"][0]["ok"], st["outcome"]
    log = call(base, f"/runs/{st['run']}/log.json")[1]
    assert log["drill"] == "grab" and not [x for x in log["items"] if x["kind"] == "ask"]                  # no GPT
    r = next(x for x in log["items"] if x["kind"] == "result")
    assert r["ok"] and abs(r["aims"][-1]["right"]) < 3 and s.c.camera


def test_driving_test_mode(base, s):
    jobs = [[[-3.0, -1.0, 0.0], [-1.0, 1.8]], [[-3.0, 2.0, 90.0], [0.0, -2.0]]]
    assert call(base, "/api/drill", {"what": "drive", "jobs": jobs, "live": False})[0] == 200
    st = wait(base, "ready", until=lambda q: q["outcome"])
    assert st["outcome"]["title"] == "2 of 2 worked", st
    assert [r["goal"] for r in st["results"]] == [j[1] for j in jobs]


def test_stop(base, s):
    assert call(base, "/api/run", {"target": "Mug", "goal": "identify", "start": [-3.0, -1.0, 270]})[0] == 200
    wait(base, "running", until=lambda q: q["pics"].get("map"))
    call(base, "/api/stop", {})
    st = wait(base, "ready", secs=30)
    assert st["outcome"]["title"] == "Stopped"
    assert call(base, "/api/runs")[1][0]["outcome"]["title"] == "Stopped"


def test_the_key_stays_secret(base, s):
    assert call(base, "/api/key", {"key": KEY})[0] == 200 and s.key == KEY
    assert call(base, "/api/state")[1]["has_key"]
    for path in ("/api/state", "/api/room", "/api/runs"):
        assert KEY not in json.dumps(call(base, path)[1])
    assert not [p for p in s.runs.rglob("*.json") if KEY in p.read_text()]
    assert s._saved_key() == KEY and s.key_file.stat().st_mode & 0o777 == 0o600       # remembered, privately
    assert call(base, "/api/key", {"key": "two words"})[0] == 400 and s.key == KEY
    assert call(base, "/api/key", {"key": ""})[0] == 200 and s.key is None and not s.key_file.exists()
    assert KEY not in explain(RuntimeError(f"bad key {KEY}"))


def test_other_websites_and_stray_paths_are_refused(base, s):
    assert call(base, "/api/state", Host="evil.example")[0] == 403
    assert call(base, "/api/stop", {}, Origin="https://evil.example")[0] == 403
    assert call(base, "/api/stop", {}, **{"Content-Type": "text/plain"})[0] == 403
    run = call(base, "/api/runs")[1][0]["id"]
    for path in (f"/runs/{run}/../../app.py", f"/runs/{run}/%2e%2e", "/runs/../app.py", "/live/nothing.jpg", "/app.py"):
        assert call(base, path)[0] == 404, path


def test_verdicts_are_honest(base, s):
    def v(goal="identify", **kw):
        return verdict({"steps": 3, "claimed": True, "success": True, "reason": "identified", **kw}, goal, "Mug")
    assert v(really="Cup")["ok"] and "a cup, which counts" in v(really="Cup")["detail"]
    assert not v(really="Vase", success=False)["ok"] and "Vase" in v(really="Vase", success=False)["detail"]
    assert "doesn't" in v("grab", really="Mug", success=False, reason="picked up on attempt 1")["title"]
    r = v("grab", really="Mug", claimed=False, success=False, reason="missed it")
    assert "could not pick it up" in r["title"] and "missed it" in r["detail"]
    assert "3 looks" in v(claimed=False, success=False, reason="timeout")["detail"]


if __name__ == "__main__":
    if not (scenes_dir() / "scenes/ithor/FloorPlan10_physics.xml").exists():
        print("SKIP: no local kitchen (run ./setup_local.sh)")
        sys.exit(0)
    sys.setswitchinterval(0.0005)                    # as app.py does
    with tempfile.TemporaryDirectory() as tmp:
        session = scripted_session(tmp)
        server = app.serve(session, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                fn(f"http://127.0.0.1:{server.server_address[1]}", session)
                print("  ok:", name)
        server.shutdown()
        session.close()
    print("OK: all app tests pass")
