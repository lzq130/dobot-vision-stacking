"""连续搬运测试使用的模拟机械臂与方块。"""
from dataclasses import dataclass
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from tests.test_system import FakeRobot, frame, setup


@dataclass
class Cube:
    x: float
    y: float
    side: float
    angle: float
    color: tuple
    bottom: float = 0

    def draw(self, f, depth, x, y):
        scale = f.k[0, 0] / depth
        center = (320 + x * scale, 240 - y * scale)
        width = self.side * scale
        corners = cv.boxPoints((center, (width, width), -self.angle))
        polygon = np.rint(corners).astype(np.int32)
        cv.fillConvexPoly(f.image, polygon, self.color)
        cv.fillConvexPoly(f.z, polygon, depth)


class DemoRobot(FakeRobot):
    def __init__(self):
        super().__init__(dict(setup(), side=None, compression=0, output=1, active=1))
        self.blocks = [
            Cube(-105, 72, 31.2, 12, (230, 65, 20)),
            Cube(-105, -72, 42.5, -18, (40, 150, 230)),
            Cube(0, 0, 35.6, 7, (230, 65, 20)),
            Cube(105, 72, 28.3, -8, (30, 185, 65)),
            Cube(105, -72, 39.1, 25, (165, 50, 180)),
        ]
        self.held = None

    def queued(self, cmd, timeout):
        super().queued(cmd, timeout)
        x, y, z = self.m[:3, 3]
        z -= 100  # 模拟吸盘比法兰低 100 mm
        if self.on:
            self.pick_rotation = self.m[:3, :3].copy()
            self.held = next(b for b in self.blocks
                             if np.hypot(b.x - x, b.y - y) < 2 and abs(b.side - z) < 2)
            self.blocks.remove(self.held)
        else:
            b = self.held
            b.x, b.y, b.bottom = x, y, z - b.side
            turn = self.m[:3, :3] @ self.pick_rotation.T
            b.angle += np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))
            self.blocks.append(b)
            self.held = None

    def capture(self):
        f = frame([])
        if self.held is None:
            for b in self.blocks:
                b.draw(f, 500 - b.bottom - b.side, b.x, b.y)
        else:
            # 合成可见的持物顶面和露出的桌面，仅测试检查逻辑。
            f.z.fill(0)
            self.held.draw(f, 100, 0, 0)
            f.z[205:275, 260:294] = self.m[2, 3]
            f.image[205:275, 260:294] = 0
        return f
