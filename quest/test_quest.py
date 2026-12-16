"""CPU-only checks. Nothing opens a scene, calls the desktop app or talks to a headset."""

import http.client
from contextlib import closing
import json
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from robot.arm import STOWED
from robot.mujoco_sim import MujocoController
from . import server
from .check import TestCard
from .simulator import Simulator, DepthPreview
from .quality import SIZE, QUALITY
from .observer import Inspection, Observer, controls
from .practice import PracticeRoom


def unpack(packet):
    offset = int.from_bytes(packet[:4], "big") + 4
    head = json.loads(packet[4:offset])
    pictures = []
    for size in head["sizes"]:
        pictures.append(cv2.imdecode(np.frombuffer(packet[offset:offset + size], np.uint8), cv2.IMREAD_COLOR))
        offset += size
    assert offset == len(packet)
    return head, pictures


class TestStream(unittest.TestCase):
    def setUp(self):
        self.source = TestCard()
        self.addCleanup(self.source.close)
        self.stream = server.Stream(self.source)

    def request(self, **changes):
        return unpack(self.stream.frame({"client": "pilot", "view": "eyes", **changes}))

    def test_camera_order_depth_and_telemetry(self):
        head, images = self.request()
        self.assertEqual(head["data"], {})
        self.assertEqual(head["pixels"], SIZE)
        self.assertEqual(head["quality"], QUALITY)
        self.assertGreaterEqual(head["host_ms"], 0)
        self.assertEqual(images[0].shape, (SIZE, SIZE, 3))
        self.assertEqual(len(images), 2)
        self.assertIsNone(self.source.depth)
        self.assertFalse(np.array_equal(*images))
        for view in ("eyes", "gripper", "outside", "overhead"):
            head, pictures = self.request(view=view, data=True, depth=True)
            self.assertEqual(head["view"], view)
            self.assertIn("yaw", head["data"])
            self.assertEqual(len(pictures), 3)
            self.assertTrue(head["stereo"])
            self.assertFalse(np.array_equal(*pictures[:2]))
            depth = pictures[-1]
            self.assertEqual(depth.shape, (256, 256, 3))
            # Test card's 60 cm patch should be warmer than the 240 cm one (decoded BGR).
            near, far = [np.median(depth[90:116, x:x+20], axis=(0, 1)) for x in (48, 194)]
            self.assertGreater(near[2], far[2] + 100)
            self.assertGreater(far[0], near[0] + 100)

    def test_god_stereo_and_robot_control_isolation(self):
        pose = [0,1.65,0, 1,0,0, 0,1,0]
        observer = {"pose": pose, "pause": True}
        first, pictures = self.request(view="god", observer=observer, data=True, depth=True)
        self.assertEqual(first["task"], "Patrol paused")
        self.assertEqual(len(pictures), 3)
        self.assertFalse(np.array_equal(pictures[0], pictures[1]))
        self.assertEqual(pictures[2].shape, (256, 256, 3))
        pose[0] += .25
        second, walked = self.request(view="god", observer=observer, data=True,
                                      held=True, drive=1, ticket=first["ticket"])
        self.assertFalse(np.array_equal(walked[0], pictures[0]))
        self.assertEqual(second["data"], first["data"])
        returned, _ = self.request(view="eyes", held=True, drive=1, ticket=second["ticket"])
        self.assertEqual(returned["status"], "paused")
        self.assertEqual(self.source.x, 0)

    def test_observer_input_validation(self):
        for bad in (None, {"turn": 2}, {"side": float("nan")}, {"pose": [0]*9},
                    {"pose": [0,1,0, 0,1,0, 0,1,0]}, {"pose": [1,2,3]}):
            with self.assertRaises(ValueError):
                self.request(view="god", observer=bad)

    def test_deadman_stale_replayed_and_foreign_inputs(self):
        with patch("quest.server.time.monotonic") as clock:
            clock.return_value = 10
            first, _ = self.request(held=True, drive=1)
            self.assertEqual(first["status"], "paused")
            clock.return_value = 10.04
            released, _ = self.request(ticket=first["ticket"], drive=1)
            self.assertEqual(self.source.x, 0)
            clock.return_value = 10.24
            moving, _ = self.request(ticket=released["ticket"], held=True, drive=1)
            self.assertEqual(moving["status"], "moving")
            self.assertAlmostEqual(self.source.x, .1)
            with self.assertRaises(PermissionError):
                self.request(client="other", ticket=moving["ticket"], held=True, drive=1)
            clock.return_value = 10.29
            replay, _ = self.request(ticket=released["ticket"], held=True, drive=1)
            self.assertEqual(replay["status"], "paused")
            clock.return_value = 11
            expired, _ = self.request(ticket=replay["ticket"], held=True, drive=1)
            self.assertEqual(expired["status"], "paused")
            self.assertAlmostEqual(self.source.x, .1)
            clock.return_value = 13
            self.assertEqual(self.request(client="other")[0]["status"], "ready")

    def test_bad_input(self):
        for drive in ("1", 1.1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.request(drive=drive)
        with self.assertRaises(ValueError):
            self.request(view="other")

    def test_http_boundaries(self):
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
            httpd.stream = self.stream
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                def send(path, body=None, **headers):
                    with closing(http.client.HTTPConnection(*httpd.server_address, timeout=3)) as conn:
                        conn.request("POST" if body else "GET", path, body, headers)
                        r = conn.getresponse()
                        return r.status, r.read()

                for path in server.FILES:
                    self.assertEqual(send(path)[0], 200)
                for path in ("/api/key", "/runs", "/../app.py"):
                    self.assertEqual(send(path)[0], 404)
                self.assertEqual(send("/", Host="example.org")[0], 403)
                data = json.dumps(dict(client="pilot", view="eyes"))
                headers = {"Content-Type": "application/json"}
                self.assertEqual(send("/frame", data, Origin="https://example.org", **headers)[0], 403)
                self.assertEqual(send("/frame", data)[0], 403)
                code, packet = send("/frame", data, **headers)
                self.assertEqual(code, 200)
                self.assertEqual(len(unpack(packet)[1]), 2)
            finally:
                httpd.shutdown()
                thread.join()


class TestObserver(unittest.TestCase):
    def test_room_scale_height_snap_turn_and_ipd(self):
        robot = PracticeRoom()
        viewer = Observer(robot)
        pose = [0,1.7,0, 1,0,0, 0,1,0]
        viewer.update(robot, controls(dict(pose=pose, ipd=.068)), .05)
        (left, forward, _), (right, _, _) = viewer.eyes
        self.assertAlmostEqual(np.linalg.norm(right - left), .068)
        self.assertGreater(forward[:2] @ -viewer.point, 1.5)
        start = viewer.point.copy()
        pose[1:3] = [1.1, -.3]
        viewer.update(robot, controls(dict(pose=pose)), .05)
        self.assertAlmostEqual(viewer.eyes[0][0][2], 1.1)
        np.testing.assert_allclose(viewer.point, start + .3 * forward[:2])
        viewer.update(robot, controls(dict(pose=pose, snap=1)), .05)
        self.assertAlmostEqual(forward @ viewer.eyes[0][1], np.cos(np.pi/6))
        self.assertEqual((robot.x, robot.z, robot.yaw), (0,0,0))

    def test_wall_collision_and_recovery(self):
        viewer = Observer(PracticeRoom())
        viewer.floor = {(0,0), (0,1), (2,0)}
        viewer.point = np.zeros(2)
        viewer.walk(np.array([.2, .1]))
        self.assertLess(viewer.point[0], .05)
        self.assertAlmostEqual(viewer.point[1], .1)

    def test_autonomous_inspection_and_find_robot(self):
        robot = PracticeRoom()
        tour, viewer = Inspection(robot), Observer(robot)
        viewer.update(robot, controls({}), 0)
        start = viewer.point.copy()
        for _ in range(600):
            tour.tick(robot, .1)
            if tour.label.startswith("Inspecting"):
                break
        self.assertEqual(tour.label, "Inspecting Toaster")
        self.assertGreater(np.linalg.norm([robot.x, robot.z]), .5)
        np.testing.assert_allclose(start, viewer.point)
        viewer.update(robot, controls({"reset":1}), 0)
        direction = [robot.x, robot.z] - viewer.point
        np.testing.assert_allclose(viewer.eyes[0][1][:2] / np.cos(viewer.pitch),
                                   direction / np.linalg.norm(direction))


class TestPreview(unittest.TestCase):
    @patch("quest.simulator.depth_image")
    def test_only_one_pending_preview(self, match):
        preview = DepthPreview()
        self.addCleanup(preview.worker.shutdown)
        pair = [object(), object()]
        match.return_value = first = object()
        self.assertIs(preview.update(pair, .12), first)
        preview.due = 0
        self.assertTrue(preview.needs_pair())
        ready = threading.Event()
        self.addCleanup(ready.set)
        match.side_effect = lambda *_: ready.wait(3)
        self.assertIs(preview.update(pair, .12), first)
        preview.due = 0
        self.assertFalse(preview.needs_pair())
        ready.set()
        preview.pending.result(timeout=3)
        self.assertTrue(preview.needs_pair())
        self.assertIs(preview.last, True)


class TestSimulator(unittest.TestCase):
    def setUp(self):
        # Use the existing camera transforms and placement code, replacing GPU and scene queries.
        self.sim = Simulator.__new__(Simulator)
        c = self.sim.robot = MujocoController.__new__(MujocoController)
        self.sim._cache = {}
        c.x = c.z = c.yaw = c.horizon = 0.0
        c.on_photo = None
        c.camera = Mock()
        c._show = Mock()
        c._free_cells = lambda: {(0, 0)}
        c._clear = Mock(return_value=True)
        c.real_arm = lambda: dict(q=STOWED, open=.02)
        c._play = np.zeros(6)
        c.outside_view = Mock(return_value=([1, -1, 1.5], [0, 1, 0], [0, 0, 1]))
        c.camera.rgb.side_effect = lambda *args: np.zeros((16, 16, 3), np.uint8)

    def test_stereo_routing(self):
        c = self.sim.robot
        self.sim.capture("gripper", False, False)
        left, right = c.camera.rgb.call_args_list
        self.assertAlmostEqual(np.linalg.norm(right.args[0]-left.args[0]), .018)
        c.camera.rgb.reset_mock()
        _, data = self.sim.capture("eyes", False, True)
        self.assertEqual(data["gap"], 20)
        self.sim.capture("eyes", False, False)
        left, right = c.camera.rgb.call_args_list
        np.testing.assert_allclose(right.args[0] - left.args[0], [.12, 0, 0])
        self.sim.capture("outside", False, False)
        c.outside_view.assert_called_once()
        self.sim.capture("overhead", False, False)
        self.assertEqual(c.camera.rgb.call_args.args[1], [0, 0, -1])
        for left, right in (c.camera.rgb.call_args_list[2:4], c.camera.rgb.call_args_list[4:]):
            self.assertAlmostEqual(np.linalg.norm(right.args[0]-left.args[0]), .064)

    def test_mujoco_observer_uses_wide_stereo_cameras(self):
        c = self.sim.robot
        c.camera.rgb_part.side_effect = lambda *args: np.zeros((16, 16, 3), np.uint8)
        pose = [0,1.62,0, 1,0,0, 0,1,0]
        self.sim.observe(controls({"pose":pose, "pause":True}), .1, True)
        images, _ = self.sim.capture("god", False, False)
        self.assertEqual(len(images), 2)
        left, right = c.camera.rgb_part.call_args_list
        self.assertEqual(left.args[-1], (-.35, -.35, 1.35, 1.35))
        self.assertAlmostEqual(np.linalg.norm(right.args[0] - left.args[0]), .064)
        c.camera.rgb.assert_not_called()

    def test_movement_collision_and_cache(self):
        c = self.sim.robot
        self.sim.capture("eyes", False, False)
        self.assertFalse(self.sim.advance(1, 0, 0, .1))
        self.assertAlmostEqual(c.z, .04)
        self.assertFalse(self.sim._cache)
        c._clear.return_value = False
        self.assertTrue(self.sim.advance(-1, -1, -1, .1))
        self.assertAlmostEqual(c.z, .04)
        self.assertAlmostEqual(c.yaw, 353.5)
        self.assertAlmostEqual(c.horizon, -4.5)


if __name__ == "__main__":
    unittest.main()
