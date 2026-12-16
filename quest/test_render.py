"""Integration test for the isolated camera worker on a tiny software-rendered scene."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from .render import BatchCamera


class TestBatchCamera(unittest.TestCase):
    @patch.dict(os.environ, GALLIUM_DRIVER="llvmpipe", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1",
                MESA_GL_VERSION_OVERRIDE="4.6", MESA_GLSL_VERSION_OVERRIDE="460")
    def test_stereo_and_auxiliary(self):
        camera = BatchCamera(320, 320, 90)
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / "tiny.xml"
            xml.write_text('<mujoco><worldbody><geom type="box" size="2 2 .1" pos="0 0 -.1"/>'
                           '<geom type="box" size=".3 .2 .4" pos=".5 .6 .4" rgba="1 .2 .1 1"/>'
                           '</worldbody></mujoco>')
            shots = [([x, -1, 1], [0, 1, 0], [0, 0, 1], (0, 0, 1, 1)) for x in (-.04, .04)]
            try:
                camera.load(xml)
                self.assertIn("llvmpipe", camera.gpu.lower())
                for mode in ("main", "extra", None):
                    pictures, pair = camera.batch(shots * 2 if mode == "extra" else shots, mode)
                    self.assertEqual(len(pictures), 2)
                    self.assertNotEqual(*pictures)
                    for jpeg in pictures:
                        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape, (320, 320, 3))
                    if mode:
                        self.assertEqual(np.shape(pair), (2, 256, 256, 3))
                    else:
                        self.assertIsNone(pair)
            finally:
                camera.close()
