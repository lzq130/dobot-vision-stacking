"""用离线相机和只读反馈检查手眼页。不会启动设备、发控制命令或写现场设置。"""

import os
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from tests.test_guidance import CFG, frame, idle
from tool.auto_calibration import Calibrator


class AlignmentUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_live_guide_clears_expired_frozen_and_disconnected_results(self):
        win = Calibrator(dict(CFG, contact_speed=8, speed=50, xy_travel_speed=20))
        self.addCleanup(win.close)
        win.timer.stop()
        panel = win.panel
        # 合成棋盘原图在 320 mm 边界附近。用匹配 310 mm 的内参检查有效区内的提示。
        f = frame(depth=310)
        f.k[0, 0] = f.k[1, 1] = 930 * 310 / 320
        pixels = f.image.copy()
        win.robot = SimpleNamespace(
            fb=SimpleNamespace(state=idle), abort=threading.Event(), close=lambda: None
        )
        win.camera = SimpleNamespace(check_stream=lambda: None, last=f, close=lambda: None)

        # 固定图像时钟，避免首帧 OpenCV 启动时间影响测试。
        with patch("tool.auto_calibration.time") as clock:
            clock.monotonic.return_value = f.stamp
            win.tick()
            task = panel.job[1]
            task.result(timeout=10)
            win.tick()
            self.assertEqual(panel.level, "good")
            self.assertIn("310", panel.numbers[0].text())
            self.assertIn("27.", panel.ratios.text())
            self.assertIn("px", panel.offset.text())
            np.testing.assert_array_equal(f.image, pixels)
            win.robot.abort.set()
            win.tick()
            self.assertEqual(panel.level, "blocked")
            win.robot.abort.clear()
            robot, win.robot = win.robot, None
            win.tick()
            self.assertEqual(panel.level, "unknown")
            self.assertEqual(panel.numbers[2].text(), "—")
            win.robot = robot
            win.tick()
            panel.job[1].result(timeout=10)
            clock.monotonic.return_value = f.stamp + 1
            win.tick()
            self.assertIn("过期", panel.tip.text())
            self.assertEqual(panel.numbers[0].text(), "—")
            win.camera.last = replace(f, stamp=f.stamp + 1)
            win.tick()
            win.freeze(f.image)
            win.tick()
            self.assertIsNone(panel.job)
            self.assertIn("快照", panel.tip.text())
            win.freeze(None)
            win.tick()
            self.assertIsNotNone(panel.job)
            win.camera = None
            win.tick()
            self.assertIn("连接", panel.tip.text())
            self.assertIsNone(win.image.pixmap())
