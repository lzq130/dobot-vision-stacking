"""起点提示的离线几何验证，不访问相机或机械臂。"""

import time
import unittest
from dataclasses import replace

import cv2 as cv
import numpy as np

from calibration.guidance import assess, measure
from camera.realsense_camera import Frame
from robot.feedback import State
from vision.coordinate import pose


CFG = {"board": [11, 8], "square_mm": 10}


def frame(dx=0, dy=0, tilt=0, roll=0, depth=320):
    """绕棋盘中心倾转，中心的相机 Z 固定为 320 mm。"""
    k = np.array([[930.0, 0, 640], [0, 930, 360], [0, 0, 1]])
    outer = np.float64([[-60, -45, 0], [60, -45, 0], [60, 45, 0], [-60, 45, 0]])
    t = np.array([dx * 320 / 930, dy * 320 / 930, 320.0])
    dst = cv.projectPoints(outer, np.radians([0, tilt, roll]), t, k, None)[0]
    src = np.float32([[0, 0], [480, 0], [480, 360], [0, 360]]) - 0.5
    pattern = np.kron(np.indices((9, 12)).sum(0) % 2, np.ones((40, 40), np.uint8))
    hom = cv.getPerspectiveTransform(src, dst.astype(np.float32))
    gray = cv.warpPerspective(np.uint8(pattern * 255), hom, (1280, 720), borderValue=255)
    image = cv.cvtColor(cv.GaussianBlur(gray, (5, 5), 1), cv.COLOR_GRAY2BGR)
    z = np.zeros(gray.shape, np.float32)
    z[340 + dy : 381 + dy, 620 + dx : 661 + dx] = depth
    return Frame(image, z, None, k, np.zeros(5), time.monotonic(), "SIM")


def idle():
    return State(
        stamp=time.monotonic(),
        mode=5,
        joints=np.zeros(6),
        command=0,
        fault=False,
        zero=True,
        flange=pose([325, 0, 410, 180, 0, 12]),
        paused_flag=False,
        queued=False,
        enabled=True,
    )


class Guidance(unittest.TestCase):
    def test_full_pattern_and_feedback(self):
        m = measure(frame(), CFG)
        self.assertAlmostEqual(m.height_mm, 320, delta=1)
        self.assertAlmostEqual(m.depth_mm, 320, delta=0.1)
        self.assertAlmostEqual(m.width_pct, 27.25, delta=0.2)
        self.assertAlmostEqual(m.height_pct, 36.33, delta=0.2)
        self.assertAlmostEqual(m.area_pct, 9.90, delta=0.2)
        self.assertTrue(m.margin_ok)
        self.assertEqual(assess(m, idle())[0], "good")
        self.assertNotEqual(assess(m, None)[0], "good")
        for change in (dict(fault=True), dict(enabled=False), dict(queued=True), dict(zero=False)):
            with self.subTest(change=change):
                self.assertNotEqual(assess(m, replace(idle(), **change))[0], "good")
        tilted = replace(idle(), flange=pose([325, 0, 410, 164, 0, 12]))
        self.assertEqual(assess(m, tilted)[0], "blocked")

    def test_offset_uses_image_axes_and_depth_at_board_center(self):
        m = measure(frame(dx=-190, dy=150, depth=323), CFG)
        self.assertAlmostEqual(m.dx_px, -190, delta=1)
        self.assertAlmostEqual(m.dy_px, 150, delta=1)
        self.assertAlmostEqual(m.depth_mm, 323, delta=0.1)
        self.assertFalse(m.margin_ok)
        self.assertNotEqual(assess(m, idle())[0], "good")

    def test_area_excludes_background_in_rotated_bounding_box(self):
        m = measure(frame(roll=25), CFG)
        self.assertAlmostEqual(m.area_pct, 9.90, delta=0.2)
        self.assertGreater(m.width_pct * m.height_pct / 100, 15)

    def test_height_is_perpendicular_even_without_depth(self):
        m = measure(frame(tilt=22, depth=0), CFG)
        self.assertAlmostEqual(m.height_mm, 320 * np.cos(np.radians(22)), delta=1.5)
        self.assertAlmostEqual(m.board_tilt_deg, 22, delta=0.5)
        self.assertIsNone(m.depth_mm)
        self.assertAlmostEqual(m.dx_px, 0, delta=1)
        self.assertAlmostEqual(m.dy_px, 0, delta=1)

    def test_incomplete_board(self):
        f = frame()
        f.image[:, 640:] = 255
        with self.assertRaises(RuntimeError):
            measure(f, CFG)

    def test_advice_follows_image_axes_and_shared_limits(self):
        m = measure(frame(dx=-120, dy=50), CFG)
        self.assertIn("右上", assess(m, idle())[1])
        self.assertIn("左下", assess(replace(m, dx_px=120, dy_px=-50), idle())[1])
        m = replace(m, dx_px=0, dy_px=0)
        self.assertEqual(assess(replace(m, height_mm=275), idle())[0], "adjust")
        self.assertEqual(assess(replace(m, depth_mm=None), idle())[0], "adjust")
        self.assertEqual(assess(replace(m, depth_mm=390), idle())[0], "adjust")
        self.assertEqual(assess(replace(m, margin_ok=False), idle())[0], "blocked")
        self.assertEqual(assess(replace(m, board_tilt_deg=17), idle())[0], "adjust")
