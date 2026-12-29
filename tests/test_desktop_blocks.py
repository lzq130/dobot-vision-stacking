"""抓取用顶面提取和尺寸核对，使用合成深度。"""
import time
import unittest

import cv2 as cv
import numpy as np

from camera.realsense_camera import Frame, rays_for
from coordinate import pose
from vision.desktop_blocks import top_faces
from vision.block_detector import measure_scene


class DesktopBlocksTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((360, 640, 3), (170, 132, 75), np.uint8)
        self.z = np.full((360, 640), 306, np.float32)
        self.k = np.array([[470., 0., 320.], [0., 470., 180.], [0., 0., 1.]])

    def block(self, x, y, color, depth, size=70):
        self.image[y : y + size, x : x + size] = color
        self.z[y : y + size, x : x + size] = depth

    def detect(self):
        height = 306 - self.z
        height[self.z <= 0] = np.nan
        return top_faces(self.image, self.z, self.k, height, stacking=True)

    def scene(self):
        rays = rays_for((640, 360), self.k, np.zeros(5))
        frame = Frame(self.image, self.z, rays, self.k, np.zeros(5), time.monotonic(), "test")
        return measure_scene(frame, pose([0, 0, 306, 180, 0, 0]),
                             dict(bounds=[-230, 230, -120, 120], table_z=0))

    def test_multicolor_and_clipped(self):
        self.block(20, 20, (10, 20, 165), 268)
        self.block(120, 32, (0, 185, 220), 269)
        self.block(230, 165, (86, 73, 84), 277, 50)
        self.block(350, 75, (20, 80, 191), 278, 50)
        self.block(430, 310, (50, 180, 140), 267)
        self.block(535, 200, (20, 15, 180), 266)
        self.z[52:58, 52:58] = 0
        self.z[59:62, 45:66] = 1000
        original = self.image.copy()
        blocks = self.detect()
        self.assertEqual([b.depth_mm for b in blocks], [269, 277, 278, 266])
        self.assertTrue(all(b.status == "top" for b in blocks))
        np.testing.assert_array_equal(self.image, original)

    def test_rotated_top_excludes_side(self):
        self.k[0, 0] = self.k[1, 1] = 712.
        for angle in (-43, -21, 0, 14, 34):
            with self.subTest(angle=angle):
                top = cv.boxPoints(((280, 160), (104, 104), angle)).round().astype(np.int32)
                side = cv.convexHull(np.vstack([top, top + np.int32([24, 0])]))
                cv.fillConvexPoly(self.image, side, (0, 105, 130))
                cv.fillConvexPoly(self.z, side, 289)
                cv.fillConvexPoly(self.image, top, (0, 170, 210))
                cv.fillConvexPoly(self.z, top, 267)
                obj, = self.detect()
                self.assertEqual(obj.status, "top")
                self.assertEqual(obj.depth_mm, 267)
                np.testing.assert_allclose(obj.center_px, (280, 160), atol=1)
                self.assertAlmostEqual(obj.angle_deg, angle, delta=1)
                self.assertEqual(obj.outline_px.shape, (4, 2))
                for pt in top:
                    self.assertLess(np.linalg.norm(obj.outline_px - pt, axis=1).min(), 4)
                self.image[:] = (170, 132, 75)
                self.z[:] = 306

    def test_no_reliable_depth(self):
        self.block(40, 40, (0, 0, 200), 0)
        self.block(200, 40, (0, 200, 200), np.nan)
        self.block(320, 40, (0, 190, 0), 260)
        self.z[40:110, 320:390:2] = 310
        self.assertEqual(self.detect(), [])

    def test_background_and_narrow_shapes(self):
        self.image[30:170, 230:245] = (0, 0, 200)
        self.image[80:90, 125:135] = (0, 200, 200)
        self.assertEqual(self.detect(), [])

    def test_narrow_gap_and_touching_different_colors(self):
        self.block(45, 80, (8, 28, 180), 267)
        self.block(115, 80, (8, 76, 205), 267)
        self.block(310, 120, (0, 165, 205), 267)
        self.block(381, 120, (0, 165, 205), 267)
        objects = self.detect()
        np.testing.assert_allclose([b.center_px[0] for b in objects], [79.5, 149.5, 344.5, 415.5], atol=2)

    def test_same_color_side_near_edge(self):
        self.block(12, 120, (15, 65, 200), 267)
        self.image[120:190, 82:113] = (15, 65, 200)
        self.z[120:190, 82:113] = np.linspace(269, 304, 31)
        obj, = self.detect()
        np.testing.assert_allclose(obj.center_px, (46.5, 154.5), atol=3)
        self.assertLess(obj.outline_px[:, 0].max(), 89)

    def test_hand_and_non_cubes(self):
        # 手指、圆形平面、扁平方片、长方体和倾斜曲面都不应输出坐标。
        skin = (66, 107, 152)
        cv.ellipse(self.image, (80, 140), (35, 58), 0, 0, 360, skin, -1)
        cv.ellipse(self.z, (80, 140), (35, 58), 0, 0, 360, 267, -1)
        for x in (46, 72, 98):
            self.image[20:120, x:x+19] = skin
            self.z[20:120, x:x+19] = 278
        cv.circle(self.image, (216, 110), 35, (5, 40, 180), -1)
        cv.circle(self.z, (216, 110), 35, 267, -1)
        self.block(295, 75, (0, 160, 210), 285)
        self.image[210:280, 306:432] = (65, 175, 121)
        self.z[210:280, 306:432] = 267
        self.block(495, 112, skin, 267)
        self.z[112:182, 495:565] += np.linspace(-9, 9, 70)
        self.assertEqual(self.scene().blocks, [])

    def test_clipped_on_all_edges_and_missing_table(self):
        for x, y in ((0, 60), (270, 0), (600, 160), (280, 325)):
            self.block(x, y, (20, 80, 191), 267)
        self.assertEqual(self.detect(), [])
        self.z[:] = 0
        self.block(190, 125, (0, 0, 200), 267)
        with self.assertRaisesRegex(RuntimeError, "可见桌面不足"):
            self.scene()
