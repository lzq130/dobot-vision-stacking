"""混合尺寸三层叠放，使用合成 RGB-D 和模拟机械臂，不连接设备。"""
import struct
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from robot.feedback import decode
from stacking import execute
from vision.layout import empty_sites
from planner import clear, confirm_selection, plan, route, stack_on, travel_floor
from tests.test_system import FakeRobot, frame, setup
from vision.block_detector import measure_scene


BLUE = (220, 76, 22)
BASE = (0, 46.5, 46.5)
MIDDLE = (-105, 35.6, 35.6)
TOP = (105, 28.5, 28.5)


def tabletop(*cubes, tone=BLUE):
    """每块用中心 X、边长和离桌顶高表示，从下到上绘制。"""
    f = frame([])
    for x, side, z in cubes:
        scale = 650 / (500 - z)
        rect = ((320 + x * scale, 240), (side * scale, side * scale), 0)
        corners = np.rint(cv.boxPoints(rect)).astype(np.int32)
        cv.fillConvexPoly(f.image, corners, tone)
        cv.fillConvexPoly(f.z, corners, 500 - z)
    return f


def holding(side):
    # 模拟相机能同时看到上移的顶面和一条露出的桌面。
    f = tabletop((0, side, 400))
    f.z[f.z == 500] = 0
    f.z[210:270, 265:295] = 100 + side + 20
    f.image[210:270, 265:295] = 0
    return f


class MixedStack(unittest.TestCase):
    def setUp(self):
        self.c = dict(setup(), side=None, compression=0.5)
        self.robot = FakeRobot(self.c)
        self.start = tabletop(BASE, MIDDLE, TOP)
        self.scene = self.see(self.start)

    def see(self, f, expected=None):
        return measure_scene(f, np.asarray(self.c["observe"]), self.c, expected=expected)

    def run_stack(self, captures, order=None):
        frames = iter(captures)
        cam = SimpleNamespace(check=lambda: None, last=self.start, capture=lambda: next(frames))
        log = []
        execute(self.robot, cam, self.c, "auto", log.append, lambda *_: None, order)
        return log

    def test_three_same_color_sizes_and_cumulative_z(self):
        base, mid, top = plan(self.scene, self.c, self.robot)
        self.assertEqual([o.color for o in (base, mid, top)], ["蓝"] * 3)
        self.assertEqual([o.side for o in (base, mid, top)], [46.5, 35.6, 28.5])
        first = route(base, mid, self.c)
        second = route(stack_on(base, mid), top, self.c)
        # 模拟 TCP 比法兰低 100 mm，接触压缩量为 0.5 mm。
        np.testing.assert_allclose([p[i].m[2, 3] - 100 for p in (first, second)
                                    for i in (2, 8)], [35.1, 81.6, 28, 110.1])
        self.assertAlmostEqual(first[8].m[0, 3], 0, delta=0.5)

    def test_random_subset_before_sort(self):
        extra = tabletop(BASE, MIDDLE, TOP)
        cv.rectangle(extra.image, (286, 60), (354, 128), (205, 205, 205), -1)
        cv.rectangle(extra.z, (286, 60), (354, 128), 452, -1)
        scene = self.see(extra)
        self.assertEqual(len(scene.blocks), 4)
        with patch("planner.random.shuffle", lambda seq: seq.sort(key=lambda o: o.side)):
            chosen = plan(scene, self.c, self.robot)
        self.assertEqual([o.side for o in chosen], [46.5, 35.6, 28.5])

    def test_height_ignores_local_depth_patch(self):
        f = tabletop(BASE)
        # 中心 19×19 像素偏高 2 mm，超过旧中心窗口的一半。
        f.z[231:250, 311:330] -= 2
        obj, = self.see(f).blocks
        self.assertAlmostEqual(obj.side, BASE[1], delta=0.05)

    def test_fused_near_equal_sizes_keep_order_and_total_height(self):
        initial = self.see(tabletop((0, 38.2, 38.2), (-105, 38, 38), TOP))
        later = self.see(tabletop((0, 37.6, 37.6), (-105, 38.2, 38.2), TOP))
        chosen = plan(initial, self.c, self.robot)
        result = confirm_selection(later, chosen, self.c, initial)
        self.assertEqual([o.id for o in result], [o.id for o in chosen])
        self.assertEqual([o.side for o in result], [38, 38, 28.5])

    def test_neutral_colors_and_equal_sides(self):
        for color in [(225, 225, 225), (80, 80, 80), (10, 10, 10), (20, 95, 205)]:
            f = tabletop(*[(x, 32, 32) for x in (-105, 0, 105)], tone=color)
            order = plan(self.see(f), self.c, self.robot)
            self.assertEqual(len(set(o.id for o in order)), 3)

    def test_quick_refresh_uses_new_pose_within_limits(self):
        prev = self.scene.blocks[0]
        area = np.array([[-200, -100], [200, -100], [200, 100], [-200, 100]], np.float32)
        quick = dict(self.c, quick_z_offset=0, visible_area=area, tool_radius=35)
        for shift, angle in [(1.36, 4.71), (2.99, 5.99)]:
            seen = replace(prev, xy=prev.xy + [shift, 0], angle=prev.angle + angle)
            sc = replace(self.scene, blocks=[seen, *self.scene.blocks[1:]])
            matched, = confirm_selection(sc, [prev], quick)
            np.testing.assert_allclose(matched.xy, seen.xy)
            self.assertAlmostEqual(matched.angle, seen.angle)
            with self.assertRaisesRegex(RuntimeError, "需 <4"):
                confirm_selection(sc, [prev], self.c)

        for shift, angle, message in [(3, 0, "需 <3"), (0, 6, "需 <6")]:
            seen = replace(prev, xy=prev.xy + [shift, 0], angle=prev.angle + angle)
            sc = replace(self.scene, blocks=[seen])
            with self.assertRaisesRegex(RuntimeError, message):
                confirm_selection(sc, [prev], quick)

    def test_continuous_height_reserves_space_for_tall_unselected_block(self):
        order = plan(self.scene, self.c, self.robot)
        cfg = dict(self.c, continuous=True, quick_z_offset=1.5, visible_area=True,
                   contact_flange_z=92, clearance=45)
        self.assertAlmostEqual(travel_floor(order, self.scene, cfg), 92+1.5+46.5+35.6+28.5+45)
        self.assertAlmostEqual(travel_floor(order, self.scene, cfg, before_top=True), 92+1.5+46.5+35.6+45)
        tall = replace(order[0], id=8, side=97, top=99)
        sc = replace(self.scene, blocks=[*order, tall])
        self.assertAlmostEqual(travel_floor(order, sc, cfg), 92+1.5+99+35.6+45)
        self.assertAlmostEqual(travel_floor(order, sc, cfg, before_top=True), 92+1.5+99+35.6+45)
        moved = replace(order[0], relocate_xy=np.array([10, 20]))
        self.assertAlmostEqual(travel_floor((moved, *order[1:]), sc, cfg), 92+1.5+99+46.5+45)
        self.assertAlmostEqual(travel_floor((moved, *order[1:]), sc, cfg, before_top=True), 92+1.5+99+46.5+45)

    def test_site_scoring_includes_round_trips_to_remaining_blocks(self):
        base, mid, top = plan(self.scene, self.c, self.robot)
        order = (replace(base, xy=np.array([0., 0.])), replace(mid, xy=np.array([215., 0.])),
                 replace(top, xy=np.array([210., 60.])))
        sc = replace(self.scene, blocks=list(order))
        area = np.array([[-350, -350], [350, -350], [350, 350], [-350, 350]], np.float32)
        cfg = dict(self.c, visible_area=area, tool_radius=35, quick_z_offset=0)
        # 两处空地支撑和间距均充足，较远的落点能缩短中层和顶层两次往返。
        room = np.zeros((61, 61), np.float32)
        room[48, 0] = room[0, 60] = 80
        table = np.zeros(2), room
        np.testing.assert_allclose(next(empty_sites(sc, cfg, order, table)), [0, 96])
        cfg["continuous"] = True
        np.testing.assert_allclose(next(empty_sites(sc, cfg, order, table)), [120, 0])

    def test_preview_changed_size_stops_before_motion(self):
        chosen = plan(self.scene, self.c, self.robot)
        with self.assertRaisesRegex(RuntimeError, "预览"):
            self.run_stack([tabletop(BASE, MIDDLE, (105, 32, 32))], chosen)
        self.assertFalse(self.robot.history)
        with self.assertRaisesRegex(RuntimeError, "顺序"):
            confirm_selection(self.scene, chosen[::-1], self.c)

    def test_same_color_ledge_and_obstacle(self):
        base, mid, _ = plan(self.scene, self.c, self.robot)
        sc = self.see(tabletop(BASE, (0, 35.6, 82.1)), stack_on(base, mid))
        tower, = sc.blocks
        self.assertEqual(tower.layer, 2)
        self.assertTrue(clear(sc, tower, self.c, [base]))
        near = sc.near(np.array([37, 0]), 4)
        sc.xyz[near, 2] = 22
        self.assertFalse(clear(sc, tower, self.c, [base]))

    def test_full_stack(self):
        middle = (0, 35.6, 82.1)
        log = self.run_stack([
            self.start, *([holding(35.6)] * 4),
            tabletop(BASE, middle, TOP), *([holding(28.5)] * 4),
            tabletop(BASE, middle, (0, 28.5, 110.6)),
        ])
        self.assertEqual(self.robot.history.count("ToolDO(1,1)"), 2)
        self.assertEqual(self.robot.history.count("ToolDO(1,0)"), 2)
        # 底座正好在观察位正下方，垂直撤离已到位，无需重复发移动指令。
        np.testing.assert_allclose(self.robot.m, self.c["observe"], atol=0.05)
        self.assertIn("第 3 层通过复检", log[-1])

    def test_stop_after_wrong_middle(self):
        with self.assertRaisesRegex(RuntimeError, "新增层"):
            self.run_stack([self.start, *([holding(35.6)] * 4),
                            tabletop(BASE, (5, 35.6, 82.1), TOP)])
        self.assertEqual(self.robot.history.count("ToolDO(1,1)"), 1)

    def test_unconfirmed_load_blocks_transfer(self):
        with self.assertRaisesRegex(RuntimeError, "试提未确认"):
            self.run_stack([self.start, frame([])])
        self.assertEqual(self.robot.history[-1], "低速试提")
        self.assertTrue(self.robot.on)

    def test_feedback_fields(self):
        packet = bytearray(1440)
        struct.pack_into("<H", packet, 0, 1440)
        struct.pack_into("<Q", packet, 48, 0x0123456789ABCDEF)
        packet[1031] = 150
        struct.pack_into("<6d", packet, 528, *range(6))
        struct.pack_into("<6d", packet, 720, *range(6, 12))
        state = decode(packet)
        self.assertEqual(state.currents, tuple(range(6)))
        self.assertEqual(state.tcp_force, tuple(range(6, 12)))
        self.assertIn("TCPForce=", state.load_sample())

    def test_fixed_camera_out_of_view_never_picks(self):
        self.c["tcp"] = [0, 0, 30]
        with self.assertRaisesRegex(RuntimeError, "试提顶面超出相机视野"):
            self.run_stack([self.start])
        self.assertFalse(self.robot.history)
