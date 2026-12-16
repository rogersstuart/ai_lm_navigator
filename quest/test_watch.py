"""Exercise the desktop handler and live mirror without launching Filament or moving a robot."""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import app
from gui.session import rooms_on_disk
from robot.arm import JOINTS
from .desktop import SpectatorHandler
from .render import BatchCamera
from .server import Stream
from .quality import jpeg
from .test_quest import unpack
from .watch import Desktop, Watch


class TestWatch(unittest.TestCase):
    @unittest.skipUnless("FloorPlan1" in rooms_on_disk(), "needs the downloaded kitchen")
    def test_desktop_motion_and_observer_isolation(self):
        rgb = np.full((32, 32, 3), 100, np.uint8)
        view = jpeg(rgb)
        live = SimpleNamespace(_cond=threading.Condition(), _at={}, error=None)
        session = SimpleNamespace(live=live, c=SimpleNamespace(horizon=9),
                                  snapshot=lambda: dict(room="FloorPlan1", phase="running", live_on=True))
        with patch.object(app, "Handler", SpectatorHandler), app.serve(session, 0) as server, \
                patch.object(BatchCamera, "load"), patch.object(BatchCamera, "_ask", return_value=rgb), \
                patch.object(BatchCamera, "batch", return_value=([view, view], None)) as batch:
            desktop = Desktop(server.server_port, True)
            mirror = Watch(desktop, "FloorPlan1")
            stream = Stream(mirror)
            c = mirror.robot
            frame = dict(x=c.x, z=c.z, yaw=c.yaw, qpos=c.d.qpos.copy())
            live._state_at = lambda _: frame

            def frames(seen, timeout):
                if seen:
                    desktop.stop.wait(.1)
                    return []
                return [(1, time.monotonic(), {"robot":[c.x,c.z,c.yaw]}, view)]

            live.frames_after = frames
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                desktop.start()

                def wait_for(predicate):
                    for _ in range(100):
                        if predicate():
                            return
                        time.sleep(.02)
                    self.fail("Desktop state did not arrive")

                wait_for(lambda: desktop.latest and desktop.picture)
                request = dict(client="watch", view="eyes", data=True, drive=1, held=True)
                first, images = unpack(stream.frame(request))
                self.assertTrue(first["monitor"] and first["live"] and first["stereo"])
                self.assertEqual(len(images), 3)
                self.assertEqual(first["data"]["pitch"], 9)
                joint = c.m.joint(JOINTS[0]).qposadr[0]
                with live._cond:
                    frame["qpos"][joint] -= .02
                    frame["yaw"] = 15.
                wait_for(lambda: desktop.latest[1]["robot"][2] == 15.)
                request.update(ticket=first["ticket"], view="gripper")
                second, _ = unpack(stream.frame(request))
                self.assertEqual(c.yaw, 15.)
                self.assertEqual((c.x,c.z), (frame["x"],frame["z"]))
                self.assertAlmostEqual(second["data"]["lift"], first["data"]["lift"] - .02)
                request.update(ticket=second["ticket"], view="god",
                               observer=dict(pose=[0,1.62,0,1,0,0,0,1,0], extent=1.25, forward=1))
                last, _ = unpack(stream.frame(request))
                self.assertIn("Live", last["task"])
                self.assertFalse(hasattr(mirror, "inspection"))
                self.assertEqual(batch.call_args.args[0][0][-1], (-.125,-.125,1.125,1.125))
                np.testing.assert_allclose(frame["qpos"], c.d.qpos)
                desktop.stop.set()
                desktop.latest = None
                mirror.sync()
                self.assertEqual(mirror.coverage, "Desktop offline")
                self.assertIsNone(mirror.monitor())
            finally:
                mirror.close()
                server.shutdown()
