"""独立叠放窗口的离线联调，不访问真实控制器或相机。"""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from calibration.contact import contact_record
from robot.dobot_api import ControllerError
from robot.robot_controller import Robot, PathRejected
from calibration import station
from vision.layout import size_order_ok, same_size, square_gap, edge_distance
from planner import motion_steps, stack_routes, Step
from tests.demo_stack import Cube, DemoRobot
from tests.test_contact import arm
from tests.test_system import setup, frame, FakeRobot
from auto_stack import StackTask, show_camera
from vision.preview import GOLD, ORANGE, PINK, ring
from vision.block_detector import Block, measure_scene
from vision.coordinate import delta, distance


class OffsetRobot(DemoRobot):
    """腕部相机偏心 95 mm，低位看不到吸盘，高位可看到原取料点。"""
    def __init__(self):
        super().__init__()
        self.blocks = [self.blocks[i] for i in (0, 2, 3)]
        for b in self.blocks:
            b.y = 0
        self.empty_pick = False
        self.depth_loss = False
        self.camera_y = 95

    def guard(self, *args):
        return SimpleNamespace(flange=self.m, joints=np.zeros(6), queued=False, mode=5)

    def capture(self):
        f = frame([])
        x, y, z = self.m[:3, 3]
        f.z.fill(z)
        for b in self.blocks:
            b.draw(f, z - b.bottom - b.side, b.x - x, b.y - y + self.camera_y)
        if self.held and self.depth_loss:
            f.z.fill(0)
        return f

    def queued(self, cmd, timeout):
        if self.empty_pick:
            return FakeRobot.queued(self, cmd, timeout)
        super().queued(cmd, timeout)


class StackTaskTests(unittest.TestCase):
    def quick_window(self):
        cfg = setup()
        with patch.object(station, "load_station", return_value=cfg):
            w = StackTask(cfg, Mock())
        self.addCleanup(w.close)
        r = OffsetRobot()
        r.abort = threading.Event()
        r.active = False
        r.close = Mock()
        r.stop = Mock()
        w.robot = r
        w.camera = SimpleNamespace(last=r.capture(), capture=r.capture, check=lambda: None,
                                   check_stream=lambda: None, close=Mock())
        hand = np.eye(4)
        hand[1, 3] = 95
        touch = r.m.copy()
        touch[2, 3] = 100
        w.c.update(contact_record(touch, np.zeros(6)))
        w.c.update(hand=hand.tolist(), bounds=None, radius=None, checked=False, hover_ok=False, trial_ok=False,
                   tool_radius=30.0)
        return w

    def logs(self, w):
        return "\n".join(str(call.args[0]) for call in w.log.call_args_list)

    def run_command(self, w, text):
        w.command(text)
        self.assertTrue(w.busy, text)
        w.worker.join(12)
        w.poll()
        self.assertFalse(w.busy)

    def test_continuous_route_returns_once_and_uses_no_camera_after_pick(self):
        for relocate, n in [(False, 2), (True, 3)]:
            with self.subTest(relocate=relocate):
                w = self.quick_window()
                r = w.robot
                if relocate:
                    for b, x in zip(r.blocks, (-105, 0, 62)):
                        b.x, b.y, b.angle = x, -70, 0
                    w.c["tool_radius"] = 50
                else:
                    for b in r.blocks:
                        b.y = -65
                obs = r.m.copy()
                def capture():
                    self.assertFalse(r.history, "开始运动后不再采图")
                    return r.capture()
                w.camera.capture = capture
                paths = []
                def check(path):
                    paths.append(path)
                    return FakeRobot.check(r, path)
                r.check = check
                self.run_command(w, "p")
                self.assertIsNotNone(w.selection, w.result)
                base, mid, top = w.selection
                xy = base.relocate_xy if relocate else base.xy
                self.run_command(w, "s")
                self.assertIn("目视确认", w.result)
                self.assertNotIn("复检已通过", w.result)
                self.assertIsNone(w.frozen)
                self.assertEqual(r.history.count("ToolDO(1,1)"), n)
                self.assertEqual(r.history.count("ToolDO(1,0)"), n)
                self.assertEqual(r.history.count("返回观察位"), 1)
                self.assertEqual(r.history.count("直达下一取料点上方"), n - 1)
                self.assertFalse(r.on)
                np.testing.assert_allclose(r.m, obs)
                for b in r.blocks:
                    np.testing.assert_allclose([b.x, b.y], xy, atol=1)
                for path in paths:
                    self.assertEqual(path[0].label, "取料上方")
                    self.assertEqual(path[-1].label, "返回观察位")
                    high = path[0].m[2, 3]
                    self.assertLess(high, obs[2, 3])
                    self.assertAlmostEqual(high, path[-2].m[2, 3])
                    lifts = [s.m[2, 3] for s in path if s.label == "垂直提升"]
                    self.assertLess(lifts[0], high)
                    self.assertEqual(lifts, [lifts[0]] * (n - 1) + [high])
                    for end in (path[0], path[-1]):
                        self.assertTrue(end.samples)
                        self.assertTrue(all(high <= s.m[2, 3] <= obs[2, 3] for s in end.samples))
                    self.assertEqual(sum(s.label == "返回观察位" for s in path), 1)
                    self.assertEqual([s.action for s in path if s.action in ("on", "off")],
                                     ["on", "off"] * n)
                    for prev, step in zip(path, path[1:]):
                        if step.label == "直达下一取料点上方":
                            self.assertAlmostEqual(prev.m[2, 3], step.m[2, 3])
                            self.assertAlmostEqual(step.m[2, 3], lifts[0])
                            np.testing.assert_allclose(prev.m[:3, :3], step.m[:3, :3])
                            self.assertTrue(step.quick_travel)
                self.assertIn("指令平移总长", self.logs(w))
                self.assertIn("分层横移", self.logs(w))

    def test_early_travel_rejection_rechecks_uniform_height_before_pick(self):
        w = self.quick_window()
        r = w.robot
        for b in r.blocks:
            b.y = -65
        rejected = []
        def check(path):
            link = next(s for s in path if s.label == "直达下一取料点上方")
            if link.m[2, 3] < path[0].m[2, 3]:
                self.assertFalse(r.history)
                rejected.append(link)
                raise PathRejected(link, "较低横移面不可达")
            return FakeRobot.check(r, path)
        r.check = check
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)
        self.assertTrue(rejected)
        self.assertIn("改试统一横移", self.logs(w))
        self.assertEqual(r.history.count("ToolDO(1,1)"), 2)
        self.assertEqual(r.history.count("返回观察位"), 1)

    def test_opposite_turns_reduce_rotation_without_changing_grasp_or_drop(self):
        area = np.array([[-200, -150], [200, -150], [200, 150], [-200, 150]], np.float32)
        c = dict(setup(), continuous=True, visible_area=area, quick_z_offset=-1.4,
                 contact_flange_z=100, travel_z=270, direct_ends=True)
        obs = np.array(c["observe"])
        def cube(x, side, angle):
            return Block("红", np.array([x, -70]), side, angle, 1, None, side=side)
        # 底座角度跨越正方形的 ±45° 折算边界。
        base, mid, top = cube(0, 40, 40), cube(-100, 34, 10), cube(100, 28, -25)
        for relocate in (None, np.array([0, 60])):
            base.relocate_xy = relocate
            old, = stack_routes(base, mid, top, c)
            new, = stack_routes(base, mid, top, dict(c, keep_yaw=True))
            for path, total in [(old, 110), (new, 60)]:
                prev = obs
                turns = 0
                for step in motion_steps(path, c):
                    d, a = distance(prev, step.m)
                    if a > 1e-6:
                        self.assertAlmostEqual(d, 0)
                        self.assertEqual(step.m[2, 3], c["travel_z"])
                    turns += a
                    prev = step.m
                self.assertAlmostEqual(turns, total)
                np.testing.assert_allclose(prev, obs)
            def contacts(path):
                return [s.m[:3, 3] for s in path if s.action in ("on", "off")]
            np.testing.assert_allclose(contacts(new), contacts(old))
            self.assertEqual(len(new), len(old) - 1)

    def test_continuous_top_pick_yaw_and_preflight_fallback(self):
        for top_angle, reject, kept in [(25, False, True), (25, True, False), (-25, False, False)]:
            with self.subTest(top=top_angle, reject=reject):
                w = self.quick_window()
                r = w.robot
                for b, side, angle in zip(r.blocks, (34, 41, 27), (-30, 0, top_angle)):
                    b.y, b.side, b.angle = -70, side, angle
                obs = r.m.copy()
                checks = []
                def check(path):
                    link = next(s for s in path if s.label == "直达下一取料点上方")
                    yaw = distance(obs, link.m)[1]
                    checks.append(yaw)
                    if reject and yaw > 1:
                        raise PathRejected(link, "测试保留朝向不可达")
                    return FakeRobot.check(r, path)
                r.check = check
                self.run_command(w, "s")
                self.assertIn("目视确认", w.result)
                self.assertAlmostEqual(checks[-1], 30 if kept else 0, delta=1)
                self.assertEqual(r.history.count("恢复观察朝向"), 1 if kept else 2)
                if reject:
                    self.assertGreater(max(checks), 25)
                    self.assertIn("改试中层放置后恢复观察朝向", self.logs(w))
                self.assertIn("累计转角", self.logs(w))
                for b in r.blocks:
                    self.assertAlmostEqual(delta(b.angle), 0, delta=1)
                    np.testing.assert_allclose([b.x, b.y], [0, -70], atol=1)
                np.testing.assert_allclose(r.m, obs)

    def test_direct_ends_rejected_uses_checked_via_in_execution(self):
        w = self.quick_window()
        r = w.robot
        for b in r.blocks:
            b.y = -65
        rejected = []
        def check(path):
            if path[0].label == "取料上方":
                rejected.append(path[0].label)
                raise PathRejected(path[0].samples[0], "测试直达段不可达")
            self.assertEqual(path[0].label, "竖直降至横移高度")
            self.assertEqual(path[-2].label, "水平回到观察点下方")
            return FakeRobot.check(r, path)
        r.check = check
        self.run_command(w, "s")
        self.assertTrue(rejected)
        self.assertIn("目视确认", w.result)
        self.assertEqual(r.history.count("竖直降至横移高度"), 1)
        self.assertEqual(r.history.count("水平回到观察点下方"), 1)
        self.assertEqual(r.history.count("ToolDO(1,1)"), 2)

    def test_continuous_link_is_preflighted_before_first_pick(self):
        w = self.quick_window()
        def reject_link(path):
            link = next(s for s in path if s.label == "直达下一取料点上方")
            raise PathRejected(link, "衔接段不可达")
        w.robot.check = reject_link
        self.run_command(w, "s")
        self.assertIn("衔接段不可达", w.result)
        self.assertFalse(w.robot.history)


    def test_missing_radius_allows_only_detection(self):
        w = self.quick_window()
        w.c["tool_radius"] = 0
        self.run_command(w, "p")
        self.assertIn("实测末端半径", w.result)
        self.assertIsNone(w.selection)
        w.command("s")
        self.assertFalse(w.busy)
        self.assertFalse(w.robot.history)

    def test_quick_fuses_fresh_heights_excluding_preview(self):
        w = self.quick_window()
        r = w.robot
        mid = r.blocks[0]
        mid.side = 32.1
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection)
        mid.side = 31.0
        def delay(seconds):
            if seconds == 3:
                mid.side = 31.4
        r.delay = delay
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)
        self.assertIn("131.20/166.80", self.logs(w))
        self.assertIn("128.30/195.10", self.logs(w))

    def test_quick_speed_only_for_linear_travel(self):
        r = arm()
        r.cfg = dict(setup(), speed=50, contact_speed=8, travel_z=500)
        dest = np.array(r.cfg["observe"])
        dest[0, 3] += 100
        down = dest.copy()
        down[2, 3] -= 20
        steps = motion_steps([Step("横移", dest), Step("转向", dest), Step("接触", down, slow=True)], r.cfg)
        self.assertEqual(len(steps), 3)
        self.assertEqual(len(steps[0].samples), 1)
        for step, speed in zip(steps, [60, 50, 8]):
            r.m = step.m
            Robot.move(r, (step, np.zeros(6), np.zeros(6)))
            self.assertIn(f"speed={speed},", r.queued.call_args.args[0])

    def test_long_line_samples_ik_but_moves_once_after_full_check(self):
        r = self.quick_window().robot
        c = dict(observe=r.m.tolist(), travel_z=500)
        end = r.m.copy()
        end[2, 3] -= 180
        steps = motion_steps([Step("垂直移动", end, "carry")], c)
        r.api = Mock()
        r.api.call.side_effect = [[10]*6, [0], [20]*6, [0], [30]*6, [0], [0]]
        items = Robot.check(r, steps)
        self.assertEqual(len(items), 1)
        step, prev, target = items[0]
        self.assertEqual(step.action, "carry")
        np.testing.assert_array_equal(prev, np.zeros(6))
        np.testing.assert_array_equal(target, [30]*6)
        commands = [call.args[0] for call in r.api.call.call_args_list]
        self.assertEqual(sum(cmd.startswith("InverseKin") for cmd in commands), 3)
        self.assertEqual(sum(cmd.startswith("CheckOddMovL") for cmd in commands), 4)
        self.assertTrue(commands[-1].startswith("CheckOddMovL(joint={0.000000"))
        self.assertIn("joint={30.000000", commands[-1])
        r.api.call.side_effect = [[10]*6, [0], [20]*6, [0], [30]*6, [0], [26]]
        with self.assertRaisesRegex(PathRejected, "奇异"):
            Robot.check(r, steps)
        self.assertFalse(r.history)

    def test_long_joint_change_retains_checked_submoves(self):
        r = self.quick_window().robot
        end = r.m.copy()
        end[0, 3] += 120
        steps = motion_steps([Step("横移", end, "carry")], dict(observe=r.m.tolist(), travel_z=500))
        r.api = Mock()
        r.api.call.side_effect = [[55]*6, [0], [110]*6, [0]]
        items = Robot.check(r, steps)
        self.assertEqual([s.action for s, _, _ in items], ["", "carry"])
        np.testing.assert_array_equal(items[0][2], items[1][1])

    def test_quick_never_captures_while_holding(self):
        w = self.quick_window()
        w.robot.depth_loss = True
        def capture():
            self.assertFalse(w.robot.on)
            return w.robot.capture()
        w.camera.capture = capture
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)


    def test_quick_signed_offset_once_per_pick_and_release(self):
        w = self.quick_window()
        w.c["compression"] = 0.8
        w.c["stack_z_offset"] = -0.3
        self.run_command(w, "p")
        self.assertIn("抓取 Z 130.90 mm，放置 Z 166.50 mm", self.logs(w))
        self.assertIn("抓取 Z 128.00 mm，放置 Z 194.80 mm", self.logs(w))
        w = self.quick_window()
        w.c["compression"] = 0.8
        w.c["stack_z_offset"] = 0.2
        self.assertIsNone(w.selection)
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)
        self.assertIn("131.40/167.00", self.logs(w))
        self.assertIn("128.50/195.30", self.logs(w))


    def test_quick_permanent_ik_failure_is_not_executed(self):
        w = self.quick_window()
        r = w.robot
        r.api = Mock()
        r.api.call.side_effect = ControllerError("InverseKin", -1)
        r.check = lambda path: Robot.check(r, path)
        self.run_command(w, "s")
        self.assertIn("InverseKin 控制器错误 -1", w.result)
        self.assertIn("法兰 XYZ", w.result)
        self.assertFalse(r.history)


    def test_quick_stop_during_countdown(self):
        w = self.quick_window()
        def delay(seconds):
            if seconds == 3:
                w.robot.abort.set()
                raise RuntimeError("已停止")
        w.robot.delay = delay
        self.run_command(w, "s")
        self.assertIn("已停止", w.result)
        self.assertFalse(w.robot.history)
        w.command("s")
        self.assertFalse(w.busy)



    def close_tower(self):
        w = self.quick_window()
        for b, x in zip(w.robot.blocks, (-105, 0, 62)):
            b.x, b.y, b.angle = x, -70, 0
        w.c["tool_radius"] = 50
        return w

    def test_relocate_base_before_building_near_last_pick(self):
        w = self.close_tower()
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        dest = w.selection[0].relocate_xy
        self.assertIsNotNone(dest)
        self.assertIn("两层塔", self.logs(w))
        self.assertIn("要求 > 55.0 mm", self.logs(w))
        # 空地十字位于桌面像素，模拟相机光心向 Y 偏移 95 mm。
        u, v = round(320 + dest[0] * 1.3), round(240 - (dest[1] + 95) * 1.3)
        np.testing.assert_array_equal(w.frozen[v, u], GOLD)
        self.assertFalse(w.robot.history)
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result + self.logs(w))
        self.assertEqual(w.robot.history.count("ToolDO(1,1)"), 3)
        self.assertNotIn("底座移位通过复检", self.logs(w))
        for b in w.robot.blocks:
            np.testing.assert_allclose([b.x, b.y], dest, atol=1)

    def overlapping_tower(self):
        # 人工注入相交的实测轮廓，避免相机分割在重叠时先合并两块。
        w = self.close_tower()
        w.robot.blocks[2].side = 34.5
        def overlap(*args):
            sc = measure_scene(*args)
            sc.blocks[2].xy[0] = sc.blocks[1].xy[0] + 32
            return sc
        mock = patch("stacking.measure_scene", side_effect=overlap)
        mock.start()
        self.addCleanup(mock.stop)
        return w

    def test_relocation_cannot_fix_blocked_first_pick(self):
        w = self.overlapping_tower()
        w.c["tool_radius"] = 70
        self.run_command(w, "s")
        self.assertIn("轮廓接触或重叠", w.result)
        self.assertFalse(w.robot.history)

    def test_lost_depth_at_locked_empty_site_cancels_before_pick(self):
        w = self.close_tower()
        self.run_command(w, "p")
        x, y = w.selection[0].relocate_xy
        def capture():
            f = w.robot.capture()
            u, v = round(320 + x * 1.3), round(240 - (y + 95) * 1.3)
            f.z[v-10:v+10, u-10:u+10] = 0
            return f
        w.camera.capture = capture
        self.run_command(w, "s")
        self.assertIn("空地", w.result)
        self.assertFalse(w.robot.history)

    def test_prefer_isolated_equal_base(self):
        w = self.quick_window()
        for b, x in zip(w.robot.blocks, (-128, 0, 72)):
            b.x, b.y, b.angle, b.side = x, -70, 0, 36
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        self.assertAlmostEqual(w.selection[0].xy[0], -128, delta=1)
        self.assertIsNone(w.selection[0].relocate_xy)
        u, v = np.rint(w.selection[0].box.mean(axis=0)).astype(int)
        np.testing.assert_array_equal(w.frozen[v, u], GOLD)
        for color in (ORANGE, PINK):
            self.assertGreater(np.all(w.frozen == color, axis=2).sum(), 50)
        self.assertIn("第三块中心到预计塔边", self.logs(w))
        self.assertFalse(w.robot.history)

    def test_preview_projected_radius_depends_on_depth_and_intrinsics(self):
        scene = SimpleNamespace(projection=(np.eye(4), np.array([[600.,0,320],[0,500,240],[0,0,1]]),
                                            np.zeros(5)))
        for z, radii in ((300, (100, 83)), (500, (60, 50))):
            contour = ring(scene, np.array([0., 0.]), z, 50)
            np.testing.assert_array_equal(contour.max(axis=0) - [320, 240], radii)

    def test_blocked_preview_retains_rings_without_false_target(self):
        w = self.overlapping_tower()
        self.run_command(w, "p")
        self.assertIn("轮廓接触或重叠", w.result)
        self.assertIsNone(w.selection)
        self.assertTrue(np.all(w.frozen == ORANGE, axis=2).any())
        self.assertFalse(np.all(w.frozen == GOLD, axis=2).any())
        self.assertFalse(w.robot.history)

    def test_quick_ignores_low_clutter_away_from_cubes(self):
        w = self.quick_window()
        def obstructed():
            frame = w.robot.capture()
            frame.z[280:380, 350:370] -= 18
            return frame
        w.camera.capture = obstructed
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)

    def test_quick_nearby_cube_corner_does_not_block_pick(self):
        w = self.quick_window()
        # 由用户截图估算的相对位置。红块一角进入绿块 56 mm 搜索圆。
        w.robot.blocks = [
            Cube(-121.5, -72.7, 40, 1, (9, 210, 244)),
            Cube(-35.4, 3.9, 40, 4, (8, 13, 214)),
            Cube(32.8, -42.4, 40, -9, (31, 171, 83)),
        ]
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)
        self.assertIn("叠放识别 3 块", self.logs(w))
        self.assertEqual(w.robot.history.count("ToolDO(1,1)"), 2)

    def test_quick_separate_single_layer_neighbours_do_not_require_tool_gap(self):
        w = self.quick_window()
        w.robot.blocks[0].x = -41
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result)

    def test_rotated_neighbours_allow_red_base_with_overlapping_tool_circles(self):
        w = self.quick_window()
        w.c["tool_radius"] = 35
        w.c["stack_z_offset"] = -1.3
        w.robot.blocks = [
            Cube(-30, -60, 39.62, -35.4, (0, 220, 245)),
            Cube(-16.6, -110.2, 39.95, 36.2, (0, 220, 245)),
            Cube(62.6, -69.7, 36.8, 30.6, (0, 0, 230)),
        ]
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        base, mid, top = w.selection
        self.assertEqual(base.color, "红")
        self.assertIsNone(base.relocate_xy)
        self.assertAlmostEqual(square_gap(mid, top), 3.4, delta=1.2)
        self.assertLess(edge_distance(mid.xy, top), 35)
        self.assertLess(edge_distance(top.xy, mid), 35)
        self.assertFalse(w.robot.history)
        self.run_command(w, "s")
        self.assertEqual(w.robot.history.count("ToolDO(1,1)"), 2, w.result)
        self.assertIn("目视确认", w.result)

    def test_size_tier_does_not_chain_across_three_sizes(self):
        self.assertTrue(same_size(40, 36))
        self.assertFalse(same_size(40, 35.99))
        self.assertFalse(same_size(25, 22.4))
        self.assertFalse(same_size(80, 75.99))
        cfg = {"visible_area": True}
        self.assertTrue(size_order_ok([37, 40, 34], cfg))
        self.assertFalse(size_order_ok([34, 37, 40], cfg))
        self.assertFalse(size_order_ok([40, 34, 37], cfg))
        self.assertFalse(size_order_ok([37, 40, 34], {}))

    def test_three_crowded_blocks_choose_empty_site(self):
        w = self.quick_window()
        w.c["tool_radius"] = 35
        # 两边各有 39 mm 间距。单层可抓，叠两层后不足 40 mm。
        for block, x in zip(w.robot.blocks, (-59, 0, 59)):
            block.x, block.y, block.angle, block.side = x, -70, 0, 40
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        self.assertIsNotNone(w.selection[0].relocate_xy)
        self.assertFalse(w.robot.history)

    def test_isolated_small_block_requires_a_new_site(self):
        w = self.quick_window()
        # 独立块只有 36 mm。42 mm 抓不到，允许取同档的 40 mm 到空地。
        w.robot.blocks = [
            Cube(0, -70, 42, 0, (0, 220, 245)),
            Cube(60, -70, 40, 43, (0, 220, 245)),
            Cube(-90, -70, 36, 0, (0, 0, 230)),
        ]
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        self.assertIsNotNone(w.selection[0].relocate_xy)
        self.assertAlmostEqual(w.selection[0].side, 40, delta=0.2)
        self.run_command(w, "s")
        self.assertIn("目视确认", w.result + self.logs(w))
        self.assertEqual(w.robot.history.count("ToolDO(1,1)"), 3)

    def test_quick_preview_does_not_filter_by_local_depth(self):
        w = self.quick_window()
        def capture():
            f = w.robot.capture()
            # 中间块右侧约 25 mm，有连续的深度凸起。
            f.z[106:116, 350:358] = 480
            return f
        w.camera.capture = capture
        self.run_command(w, "p")
        self.assertIsNotNone(w.selection, w.result)
        self.assertFalse(w.robot.history)

    def test_explicit_clearance_only_and_no_queue(self):
        w = self.quick_window()
        for bad in ("", "start", "start cleared now", "y", "preview extra"):
            w.command(bad)
        self.assertFalse(w.robot.history)
        self.assertFalse(w.busy)
        ready, resume = threading.Event(), threading.Event()
        def hold():
            ready.set()
            resume.wait(3)
        w.run(hold)
        self.assertTrue(ready.wait(2))
        w.command("s")
        resume.set()
        w.worker.join(3)
        w.poll()
        self.assertFalse(w.busy)
        self.assertFalse(w.robot.history)

    def test_stop_during_holding_does_not_release_or_return(self):
        w = self.quick_window()
        r = w.robot
        def guard(*args):
            if r.abort.is_set():
                raise RuntimeError("持物中停止")
            return OffsetRobot.guard(r)
        def queued(command, timeout):
            OffsetRobot.queued(r, command, timeout)
            if r.on:
                w.command("esc")
                self.assertTrue(r.abort.wait(2))
        r.guard = guard
        r.queued = queued
        self.run_command(w, "s")
        self.assertIn("持物中停止", w.result)
        self.assertTrue(r.on)
        self.assertEqual(r.history[-1], "ToolDO(1,1)")
        w.stopping.join(2)
        r.stop.assert_called_once()
        w.command("s")
        self.assertFalse(w.busy)

    def test_busy_close_and_escape(self):
        for action in ("close", "escape"):
            w = self.quick_window()
            r = w.robot
            w.run(lambda: r.abort.wait(3))
            if action == "close":
                w.close()
                r.close.assert_called_once()
            else:
                w.command("esc")
                w.worker.join(4)
                w.poll()
                w.stopping.join(2)
                r.close.assert_not_called()
            r.stop.assert_called_once()
            self.assertTrue(r.abort.is_set())
            self.assertIsNone(w.selection)
            self.assertFalse(r.history)

    def test_opencv_keys_without_terminal_and_held_start(self):
        # 模拟 PyCharm 普通 Run 控制台。键盘只来自图像窗，长按 s 不能重复启动。
        task = Mock()
        task.frame.return_value = None
        with patch("sys.stdin", None), patch("auto_stack.cv") as cv, \
             patch("auto_stack.monotonic", return_value=1):
            cv.waitKeyEx.side_effect = [ord(key) for key in "prsss"] + [27, ord("q")]
            cv.getWindowProperty.return_value = 1
            show_camera(task)
        self.assertEqual([call.args[0] for call in task.command.call_args_list], ["r", "p", "r", "s"])
        task.stop.assert_called_once()
        task.close.assert_called_once()
        cv.destroyAllWindows.assert_called_once()

    def test_run_main_without_stdin(self):
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from auto_stack import main

        with TemporaryDirectory() as folder, patch("sys.stdin", None), \
             patch("sys.argv", ["auto_stack.py"]), patch("sys.stdout", new_callable=StringIO) as out, \
             patch("auto_stack.load_config") as config, patch("auto_stack.cv") as cv, \
             patch("auto_stack.station.load_station", return_value=setup()), \
             patch("auto_stack.Camera") as camera, patch("auto_stack.Robot") as robot:
            config.return_value = {"paths": {"logs": Path(folder)}}
            robot.return_value.active = False
            cv.waitKeyEx.return_value = ord("q")
            self.assertEqual(main(), 0)
            cv.namedWindow.assert_called_once()
            camera.assert_called_once()
            robot.return_value.move.assert_not_called()
            robot.return_value.close.assert_called_once()
            self.assertIn("连接设备", out.getvalue())

    def test_closing_camera_window_stops_before_disconnect(self):
        w = self.quick_window()
        r = w.robot
        def close():
            self.assertTrue(r.abort.is_set())
            self.assertFalse(w.busy)
            self.assertFalse(w.stopping.is_alive())
        r.close.side_effect = close
        w.run(lambda: r.abort.wait(3))
        with patch("auto_stack.cv") as cv:
            cv.waitKeyEx.return_value = -1
            cv.getWindowProperty.return_value = 0
            show_camera(w)
        r.stop.assert_called_once()
        r.close.assert_called_once()
        self.assertFalse(r.history)

    def test_out_of_range_tuning_still_blocks_motion(self):
        for key, value in (("speed", 61), ("contact_speed", 11), ("clearance", 24),
                           ("lift", 26), ("suction_s", 0), ("release_s", 5.1)):
            with self.subTest(key=key):
                w = self.quick_window()
                w.c[key] = value
                w.robot.start = Mock()
                self.run_command(w, "s")
                self.assertIn("参数越界", w.result)
                w.robot.start.assert_not_called()
                self.assertFalse(w.robot.history)

    def test_missing_contact_and_confirm_z(self):
        w = self.quick_window()
        w.c["contact_flange_z"] = None
        with patch.object(station, "record_z", return_value="记录成功") as save:
            w.command("p")
            w.command("s")
            w.command("c")
            w.command("")
            w.command("y")
            save.assert_not_called()
            w.command("c")
            self.run_command(w, "y")
            save.assert_called_once()
        self.assertFalse(w.robot.history)

    def test_startup_home_and_reconnect(self):
        w = self.quick_window()
        r = w.robot
        initial = r.m.copy()
        with patch("auto_stack.Camera", return_value=w.camera), patch("auto_stack.Robot", return_value=r):
            self.run_command(w, "r")
            r.m[0, 3] += 20
            self.run_command(w, "r")
            np.testing.assert_array_equal(w.home[0], initial)
            self.run_command(w, "o")
            np.testing.assert_array_equal(w.home[0], r.m)
            self.assertFalse(np.shares_memory(w.home[0], r.m))
            r.on = True
            r.m[0, 3] += 10
            self.run_command(w, "o")
            self.assertIn("吸气", w.result)
            self.assertNotEqual(w.home[0][0, 3], r.m[0, 3])
        self.assertFalse(r.history)

    def home_window(self):
        w = self.quick_window()
        r = w.robot
        self.run_command(w, "o")
        r.m[:3, 3] = [80, 0, 100]
        r.check = Mock(side_effect=lambda path: [(s, np.zeros(6), np.zeros(6)) for s in path])
        r.start = Mock()
        r.move = Mock(side_effect=lambda item, **kw: FakeRobot.move(r, item))
        return w

    def test_low_startup_does_not_set_home_and_limit_is_inclusive(self):
        w = self.quick_window()
        r = w.robot
        w.c["clearance"] = 55
        minimum = w.c["contact_flange_z"] + 20 + w.c["clearance"]
        r.m[2, 3] = minimum - 0.01
        with patch("auto_stack.Camera", return_value=w.camera), patch("auto_stack.Robot", return_value=r):
            self.run_command(w, "r")
        self.assertIsNone(w.home)
        self.assertIn("原点高度不足", self.logs(w))
        w.command("h")
        self.assertIsNone(w.pending)
        r.m[2, 3] = minimum
        self.run_command(w, "o")
        self.assertEqual(w.home[0][2, 3], minimum)
        self.assertFalse(r.history)

    def test_bad_home_record_preserves_previous_target(self):
        w = self.home_window()
        r, original = w.robot, w.home
        for contact in (100, None):
            with self.subTest(contact=contact):
                w.c["contact_flange_z"] = contact
                self.run_command(w, "o")
                self.assertIn("已保留旧原点", w.result)
                self.assertIs(w.home, original)
                r.move.assert_not_called()
        w.c["contact_flange_z"] = 100
        w.command("h")
        self.run_command(w, "y")
        np.testing.assert_array_equal(r.m, original[0])
        self.assertIn("已回原点", w.result)

    def test_home_confirmation_requires_unchanged_pose_and_joints(self):
        for change in ("position", "rotation", "joints"):
            with self.subTest(change=change):
                w = self.home_window()
                r = w.robot
                # 模拟驱动反复更新同一个数组，按 h 时必须复制位姿和关节。
                state = r.guard(True)
                r.guard = Mock(return_value=state)
                w.command("h")
                if change == "position":
                    r.m[0, 3] += 0.06
                elif change == "rotation":
                    a = np.deg2rad(0.06)
                    r.m[:3, :2] = r.m[:3, :2] @ np.array([[np.cos(a), -np.sin(a)],
                                                           [np.sin(a), np.cos(a)]])
                else:
                    state.joints[2] += 0.5
                self.run_command(w, "y")
                self.assertIn("重新按 h", w.result)
                self.assertIsNone(w.home_start)
                w.command("y")
                self.assertFalse(w.busy)
                r.check.assert_not_called()
                r.start.assert_not_called()
                r.move.assert_not_called()

    def test_home_change_seen_while_waiting_cannot_be_undone_by_moving_back(self):
        w = self.home_window()
        r = w.robot
        w.command("h")
        self.assertIsNotNone(w.frame())
        r.m[0, 3] += 2
        w.frame()
        r.m[0, 3] -= 2
        self.assertIsNone(w.pending)
        self.assertIsNone(w.home_start)
        self.assertIn("重新按 h", self.logs(w))
        w.command("y")
        r.check.assert_not_called()
        r.move.assert_not_called()
        w.command("h")
        self.run_command(w, "y")
        self.assertIn("已回原点", w.result)

    def test_home_invalid_feedback_cancels_confirmation(self):
        w = self.home_window()
        r = w.robot
        w.command("h")
        with patch.object(r, "guard", side_effect=RuntimeError("反馈过期")):
            w.frame()
            self.assertIsNone(w.pending)
            w.command("h")
            self.assertIsNone(w.pending)
        w.command("y")
        self.assertFalse(w.busy)
        self.assertIn("反馈过期", self.logs(w))
        r.check.assert_not_called()
        r.move.assert_not_called()

    def test_home_rechecks_static_pose_before_preflight(self):
        w = self.home_window()
        r = w.robot
        w.command("h")
        # y 时的反馈仍匹配，但实际静止采样读到的起点已经改变。
        with patch("stacking.static_flange") as read:
            changed = r.m.copy()
            changed[1, 3] += 1
            read.return_value = changed, np.zeros(6)
            self.run_command(w, "y")
        self.assertIn("重新按 h", w.result)
        r.check.assert_not_called()
        r.start.assert_not_called()
        r.move.assert_not_called()

    def test_home_stop_discards_confirmation(self):
        w = self.home_window()
        w.command("h")
        self.assertIsNotNone(w.home_start)
        w.command("esc")
        w.stopping.join(2)
        w.command("y")
        self.assertIsNone(w.pending)
        self.assertIsNone(w.home_start)
        self.assertTrue(w.robot.abort.is_set())
        w.robot.start.assert_not_called()
        w.robot.move.assert_not_called()

    def test_home_rechecks_height_after_contact_z_changes(self):
        w = self.home_window()
        w.c["contact_flange_z"] = w.home[0][2, 3] - w.c["clearance"] - 19
        w.command("h")
        self.assertIn("原点高度不足", self.logs(w))
        self.assertIsNone(w.pending)
        w.command("y")
        w.robot.check.assert_not_called()
        w.robot.move.assert_not_called()

    def test_return_home_explicit_and_checked(self):
        w = self.home_window()
        r = w.robot
        w.selection = ("old",)
        w.command("h")
        w.command("s")
        self.assertIsNone(w.home_start)
        w.command("y")
        self.assertFalse(w.busy)
        self.assertIsNone(w.selection)
        self.assertFalse(r.history)
        w.command("h")
        self.run_command(w, "y")
        self.assertIn("已回原点", w.result)
        self.assertEqual(r.check.call_count, 2)
        r.start.assert_called_once_with(w.camera.check_stream)
        self.assertEqual(r.history, ["低速撤离", "竖直提升", "高位横移"])
        first = r.move.call_args_list[0]
        self.assertEqual(first.kwargs["speed_limit"], 3)
        np.testing.assert_allclose(first.args[0][0].m[:3, 3], [80, 0, 115])
        np.testing.assert_allclose(r.move.call_args_list[1].args[0][0].m[:3, 3], [80, 0, 500])
        np.testing.assert_allclose(r.m, w.home[0])
        w.command("h")
        self.run_command(w, "y")
        self.assertEqual(r.move.call_count, 3)
        self.assertIn("已在原点", w.result)

    def test_home_refuses_unsafe_conditions(self):
        for case in ("missing", "low", "vacuum", "wrong_joint", "camera", "drift", "rejected", "stop"):
            with self.subTest(case=case):
                w = self.home_window()
                r = w.robot
                if case == "missing":
                    w.c["contact_flange_z"] = None
                elif case == "low":
                    w.home[0][2, 3] = 101
                elif case == "vacuum":
                    r.on = True
                elif case == "wrong_joint":
                    w.home[1][0] = 3
                elif case == "camera":
                    w.camera.check_stream = Mock(side_effect=RuntimeError("无画面"))
                elif case == "drift":
                    def change(t):
                        if t == 3:
                            r.m[0, 3] += 1
                    r.delay = change
                elif case == "rejected":
                    r.check.side_effect = RuntimeError("预检拒绝")
                else:
                    def cancel(t):
                        if t == 3:
                            w.command("esc")
                            raise RuntimeError("任务已停止")
                    r.delay = cancel
                w.command("h")
                if case in ("missing", "low"):
                    self.assertIsNone(w.pending)
                    self.assertIn("不能回原点", self.logs(w))
                    w.command("y")
                    self.assertFalse(w.busy)
                else:
                    self.run_command(w, "y")
                r.start.assert_not_called()
                r.move.assert_not_called()
                self.assertFalse(r.history)

    def test_home_stop_midway_never_continues(self):
        w = self.home_window()
        r = w.robot
        r.start.side_effect = lambda watch: setattr(r, "active", True)
        r.finish = Mock()
        def stop_on_first(item, **kw):
            FakeRobot.move(r, item)
            w.command("esc")
        def guard(*args):
            if r.abort.is_set():
                raise RuntimeError("任务已停止")
            return OffsetRobot.guard(r)
        r.guard = guard
        r.move.side_effect = stop_on_first
        w.command("h")
        self.run_command(w, "y")
        self.assertEqual(r.history, ["低速撤离"])
        self.assertTrue(r.abort.is_set())
        r.finish.assert_called_once()
        w.command("h")
        self.assertIsNone(w.pending)

    def test_home_driver_preflight_rotation_and_descent(self):
        w = self.home_window()
        r = w.robot
        r.m[2, 3] = 550
        r.m[:3, :2] = r.m[:3, :2] @ np.array([[0, -1], [1, 0]])
        r.api = Mock()
        r.api.call.side_effect = lambda cmd: [0] * 6 if cmd.startswith("InverseKin") else [0]
        r.check = lambda path: Robot.check(r, path)
        w.command("h")
        self.run_command(w, "y")
        self.assertEqual(r.history, ["高位横移", "恢复原点朝向", "竖直回原点"], w.result)
        self.assertTrue(any(call.args[0].startswith("CheckOddMovL") for call in r.api.call.call_args_list))
        np.testing.assert_allclose(r.m, w.home[0])

    def test_stop_message_once_but_keep_feedback(self):
        for detail in ("", "Stop 已应答，反馈为空闲或未使能", "Stop 未收到成功应答，停止未确认"):
            w = self.quick_window()
            r = w.robot
            r.fault = "已请求停止" + ("。" + detail if detail else "")
            for _ in range(2):
                w.command("esc")
                w.stopping.join(2)
            w.complete(None, r.fault)
            self.assertEqual(self.logs(w).count("已请求停止"), 1)
            if detail:
                self.assertEqual(self.logs(w).count(detail), 1)
            self.assertTrue(r.abort.is_set())

    def test_missing_visible_area_never_downgrades(self):
        w = self.quick_window()
        with patch.object(station, "current_station", return_value=w.c.copy()):
            self.run_command(w, "s")
        self.assertIn("快捷连续条件", w.result)
        self.assertFalse(w.robot.history)

    def test_stop_without_waiting_for_terminal_output(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from utils import setup_logging

        w = self.quick_window()
        blocked, release = threading.Event(), threading.Event()
        class SlowTerminal:
            def write(self, text):
                blocked.set()
                release.wait(3)
            def flush(self):
                pass

        with TemporaryDirectory() as folder, patch("sys.stdout", SlowTerminal()):
            logger, finish = setup_logging(Path(folder), "test-grab")
            w.log = logger.info
            try:
                w.log("阻塞终端")
                self.assertTrue(blocked.wait(1))
                w.command("esc")
                self.assertTrue(w.robot.abort.is_set())
                w.stopping.join(1)
                w.robot.stop.assert_called_once()
            finally:
                release.set()
                finish()
            self.assertIn("已请求停止", (Path(folder) / "test-grab.log").read_text(encoding="utf8"))

