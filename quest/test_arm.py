"""Contact and controller tests using the actual MuJoCo hand, with CPU cameras only."""
import unittest
from unittest.mock import patch

import numpy as np

from .bench import Bench
from .manipulator import parse, READY
from .server import Stream
from .test_quest import unpack


def joints(**changes):
    return dict(mode="joints", epoch=1, axes=[0]*6) | changes


def hand(x=0, y=0, z=0, epoch=2, rotation=(0,0,0,1)):
    return dict(mode="hand", epoch=epoch, pose=[x,y,z,*rotation,0])


class TestArm(unittest.TestCase):
    def setUp(self):
        self.b = Bench()
        self.addCleanup(self.b.close)
        self.c = self.b.robot
        self.m = self.b.manipulator

    def move(self, count, **changes):
        cmd = parse(joints(**changes))
        for _ in range(count):
            self.m.step(cmd, .04)

    def test_pick_hold_release_fold(self):
        self.move(55, preset="ready")
        self.assertFalse(self.m.folded())
        np.testing.assert_allclose(self.c.real_arm()["q"], READY, atol=.004)
        self.move(29, jaw=1)
        self.assertGreater(self.m.readings()["gap"], 115)
        self.move(15, axes=[-1,0,0,0,0,0])
        self.move(28, jaw=-1)
        self.assertEqual(self.m.readings()["contacts"], 2)
        self.move(20, axes=[1,0,0,0,0,0])
        for _ in range(10):
            self.m.step(None, .04)
        self.assertGreater(self.c.d.body("block").xpos[2], 1.03)
        self.move(29, jaw=1)
        self.assertAlmostEqual(self.c.d.body("block").xpos[2], .925, places=3)
        self.move(65, preset="fold")
        self.assertTrue(self.m.folded())

    def test_hand_reclutch_jump_and_rotation(self):
        self.move(55, preset="ready")
        self.m.step(parse(hand()), .05)
        self.m.step(parse(hand(y=.007)), .05)
        q = self.c._arm_goal["q"].copy()
        self.assertAlmostEqual(q[0], READY[0]+.007, places=4)
        self.m.step(parse(hand(y=.007, rotation=(0,.015,0,float(np.sqrt(1-.015**2))))), .05)
        self.assertGreater(np.linalg.norm(self.c._arm_goal["q"][1:]-q[1:]), .005)
        held = self.c._arm_goal["q"].copy()
        self.m.step(parse(hand(x=.8)), .05)
        self.m.step(parse(hand(x=.8, epoch=3)), .05)
        self.m.step(None, .05)
        self.m.step(parse(hand(x=.7, epoch=3)), .05)
        np.testing.assert_array_equal(held, self.c._arm_goal["q"])

    def test_gate_replays_invalid_and_read_only(self):
        stream = Stream(self.b)
        request = dict(client="a", view="outside", held=True, arm=joints(jaw=1))

        def send(**kw):
            return unpack(stream.frame(request | kw))[0]

        with patch("quest.server.time.monotonic") as clock:
            clock.return_value = 10
            first = send()
            clock.return_value = 10.04
            second = send(ticket=first["ticket"])
            clock.return_value = 10.08
            third = send(ticket=second["ticket"])
            self.assertGreater(third["arm"]["gap"], 0)
            before = self.c.d.qpos.copy()
            send(ticket=second["ticket"])
            np.testing.assert_array_equal(before, self.c.d.qpos)
            clock.return_value = 11
            send(ticket=stream.ticket)
            np.testing.assert_array_equal(before, self.c.d.qpos)
            with self.assertRaises(ValueError):
                send(view="god")
            with self.assertRaises(ValueError):
                send(drive=1)
            for raw in [joints(axes=[1]), joints(jaw=float("nan")), joints(preset="x"),
                        hand(rotation=(0,0,0,0)), joints(epoch=True), hand(x=float("inf"))]:
                with self.assertRaises(ValueError):
                    send(arm=raw)
            self.b.live=True
            self.b.coverage="Live"
            self.b.sync=lambda: None
            self.b.monitor=lambda: None
            for _ in range(3):
                clock.return_value += .05
                self.assertIsNone(send(ticket=stream.ticket)["arm"])
            np.testing.assert_array_equal(before, self.c.d.qpos)

    def test_all_stereo_views(self):
        stream = Stream(self.b)
        for view in ("eyes","outside","gripper","overhead","god"):
            head, images = unpack(stream.frame(dict(client="p",view=view,data=True,
                                              observer={"pose":[0,1.62,0,1,0,0,0,1,0]})))
            self.assertEqual(len(images), 2)
            self.assertTrue(head["arm"]["folded"])
            self.assertFalse(np.array_equal(*images))
