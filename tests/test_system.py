import os
import time
import unittest
import struct
from dataclasses import replace
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
import yaml
from pathlib import Path
from calibration.tcp_calibration import pivot
from calibration.hand_eye import solve, board
from camera.realsense_camera import Frame, rays_for, registered
from vision.coordinate import matrix, pose, apply, delta, distance, plane_xy
from vision.verification import trial, placed
from vision.block_detector import detect
from planner import route, plan, confirm_selection
from stacking import execute, view_check
from robot.feedback import decode
from robot.dobot_api import parse
from robot.robot_controller import Robot


def setup():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    obs = pose([0, 0, 500, 180, 0, 0])
    cfg.update(
        compression=0.0, contact_flange_z=None, stack_z_offset=0.0,
        hsv={"红": [[0, 10], [170, 179]], "黄": [[18, 36]], "绿": [[37, 88]]},
        sat_min=75, value_min=55,
        side=40,
        table_z=0,
        radius=48,
        bounds=[-204, 204, -149, 149],
        hand=np.eye(4).tolist(),
        tcp=[0, 0, 100],
        observe=obs.tolist(),
        observe_q=[0] * 6,
        serial="test",
        checked=True,
        trial_ok=True,
        hover_ok=True,
        hand_err=1,
        tcp_err=1,
    )
    return cfg


K = np.array([[650.0, 0, 320], [0, 650, 240], [0, 0, 1]])
RAYS = rays_for((640, 480), K, np.zeros(5))
RED, YELLOW, GREEN = (10, 10, 230), (0, 225, 255), (20, 205, 50)
ORIGINAL = [(-105, 0, 40, 22, RED), (0, 0, 40, -12, RED), (105, 0, 40, 7, YELLOW)]


def frame(objects):
    z = np.full((480, 640), 500.0, np.float32)
    rgb = np.zeros((480, 640, 3), np.uint8)
    for x, y, h, angle, color in objects:
        scale = 650 / (500 - h)
        poly = cv.boxPoints(((320 + x * scale, 240 - y * scale), (39 * scale, 39 * scale), -angle))
        cv.fillConvexPoly(z, poly.round().astype(np.int32), 500 - h)
        cv.fillConvexPoly(rgb, poly.round().astype(np.int32), color)
    return Frame(rgb, z, RAYS, K, np.zeros(5), time.monotonic(), "test")


def scene(objects):
    c = setup()
    return detect(frame(objects), np.asarray(c["observe"]), c)


def lifted(src, expose=True):
    # 模拟试提可见部分顶面及侧向视线露出的原位桌面。
    f = frame([(*src.xy, 60, src.angle, RED if src.color == "红" else YELLOW)])
    if expose:
        u = int(320 + src.xy[0] * 650 / 440)
        f.image[:, u - 40 : u - 10] = 0
        f.z[:, u - 40 : u - 10] = 500
    return f


class FakeRobot:
    def __init__(self, c):
        self.cfg = c
        self.m = np.array(c["observe"])
        self.history = []
        self.on = False

    def guard(self, *a):
        return SimpleNamespace(joints=np.zeros(6))

    def start(self, *a):
        pass

    def output(self):
        return self.on

    def queued(self, cmd, timeout):
        self.history.append(cmd)
        self.on = cmd == "ToolDO(1,1)"

    def delay(self, t):
        pass

    def current(self):
        return self.m

    def check(self, path):
        return [(s, None, None) for s in path]

    def move(self, item):
        self.history.append(item[0].label)
        self.m = item[0].m


class Tests(unittest.TestCase):
    def test_oblique_ray_plane_intersection(self):
        world = pose([200, -50, 420, 173, -7, 15])
        for height in (35, 75, 115):
            xyz = np.array([[150, 0, height], [300, 20, height]], float)
            rays = apply(np.linalg.inv(world), xyz)
            rays /= rays[:, 2, None]
            np.testing.assert_allclose(plane_xy(world, rays, height), xyz[:, :2], atol=1e-6)
        with self.assertRaises(RuntimeError):
            plane_xy(np.eye(4), [[1, 0, 0]], 30)

    def test_depth_does_not_drive_xy_or_contact_height(self):
        c = setup()
        c["compression"] = 0.7
        c["table_z"] = 12.5
        for layer in [1, 2, 3]:
            z = c["table_z"] + 40 * layer
            f = frame([(105, 0, z, 7, YELLOW)])
            f.z[f.z == 500] = 500 - c["table_z"]
            mask = f.z == 500 - z
            baseline = detect(f, np.array(c["observe"]), c).blocks[0]
            f.z[mask] += 2.5
            shifted = detect(f, np.array(c["observe"]), c).blocks[0]
            self.assertAlmostEqual(shifted.top, z - 2.5, places=3)
            np.testing.assert_allclose(shifted.xy, baseline.xy, atol=0.001)
            self.assertAlmostEqual(shifted.angle, baseline.angle)
            if layer == 1:
                src = shifted
            if layer < 3:
                steps = route(shifted, src, c)
                self.assertAlmostEqual(apply(steps[2].m, c["tcp"])[2], 51.8)
                self.assertAlmostEqual(apply(steps[8].m, c["tcp"])[2], z + 40 - 0.7)
                with self.assertRaisesRegex(RuntimeError, "实测接触高度"):
                    route(replace(shifted, top=z + 3.1), src, c)
        with self.assertRaises(RuntimeError):
            placed(
                SimpleNamespace(
                    near=lambda *args: np.ones((10, 10), bool),
                    xyz=np.full((10, 10, 3), 12.5),
                    blocks=[replace(shifted, top=z + 3.2)],
                ),
                src,
                replace(shifted, layer=2, top=z - 40 + 2),
                c,
            )

    def test_registered_only_moves_rgb(self):
        f = frame([])
        model = dict(
            serial="test",
            image_size=[640, 480],
            camera_matrix=K.tolist(),
            sdk_distortion=[0] * 5,
            color_distortion=[0.08, 0, 0, 0, 0],
        )
        # SDK 像素 (580,240) 在修正彩色模型中位于约 (583.33,240)。
        f.image[240, 583:585] = RED
        aligned = registered(f, {"camera_model": model})
        np.testing.assert_array_equal(aligned.image[240, 580], RED)
        self.assertIs(aligned.z, f.z)
        self.assertIs(aligned.rays, f.rays)
        self.assertEqual(f.image[240, 580].sum(), 0)
        with self.assertRaisesRegex(RuntimeError, "序列号"):
            registered(replace(f, serial="other"), {"camera_model": model})

    def test_corrected_probe_samples_sdk_depth_grid(self):
        from calibration.spatial import sample_grid

        f = frame([])
        f.z[:] = 0
        f.z[238:243, 588:593] = 420
        d = np.array([0.1, 0.0, 0.0, 0.0, 0.0])
        ray = np.array([[270 / 650, 0.0, 1.0]])
        pixel = cv.projectPoints(ray, np.zeros(3), np.zeros(3), f.k, d)[0]
        uv, rays, depths = sample_grid(f, np.tile(pixel, (9, 1, 1)), [3, 3], d)
        self.assertGreater(uv[0, 0], 594)
        self.assertAlmostEqual(rays[0, 0], 270 / 650, places=6)
        self.assertEqual(depths[0], (420, None))

    def test_camera_geometry(self):
        c = setup()
        sc = scene(ORIGINAL + [(0, 90, 40, 0, (255, 255, 255))])
        self.assertEqual([b.color for b in sc.blocks], ["红", "红", "黄"])
        for b, o in zip(sc.blocks, ORIGINAL):
            self.assertLess(np.linalg.norm(b.xy - o[:2]), 1)
            self.assertLess(abs(delta(b.angle - o[3])), 2)
        self.assertEqual(len(set(o.id for o in sc.blocks)), 3)
        self.assertEqual(len(plan(sc, c, FakeRobot(c))), 3)
        with self.assertRaises(RuntimeError):
            plan(scene(ORIGINAL[:2]), c, FakeRobot(c))
        with self.assertRaises(RuntimeError):
            confirm_selection(scene(ORIGINAL[1:]), sc.blocks, c)

    def test_depth_loss(self):
        f = frame(ORIGINAL)
        f.z[:] = 0
        with self.assertRaises(RuntimeError):
            detect(f, np.array(setup()["observe"]), setup())

    def test_trial(self):
        c = setup()
        src = scene(ORIGINAL).blocks[1]
        w = np.asarray(c["observe"])
        trial(lifted(src), w, src, c)
        for f in [frame([]), frame(ORIGINAL), lifted(src, False)]:
            with self.assertRaises(RuntimeError):
                trial(f, w, src, c)

    def test_placement(self):
        base, src, _ = scene(ORIGINAL).blocks
        r = placed(scene([(-105, 0, 80, 22, RED)]), src, base, setup())
        self.assertEqual(r.layer, 2)
        for x, a, h in [(-99, 22, 80), (-105, 32, 80), (-105, 22, 40)]:
            with self.assertRaises(RuntimeError):
                placed(scene([(x, 0, h, a, RED)]), src, base, setup())

    def test_route(self):
        c = setup()
        c["tcp"] = [10, 5, 100]
        base, src, _ = scene(ORIGINAL).blocks
        p = route(base, src, c)
        np.testing.assert_allclose(apply(p[8].m, c["tcp"]), [*base.xy, 80], atol=0.5)
        self.assertAlmostEqual(delta(89), -1)

    def test_execution(self):
        self.check_execution(setup())

    def test_execution_contact_z(self):
        from calibration.contact import contact_record, empty_table

        c = setup()
        obs = np.asarray(c["observe"])
        c.update(contact_record(pose([0, 0, 100, 180, 0, 0]), np.zeros(6)))
        c.update(observe=obs.tolist(), observe_q=[0] * 6)
        c.update(empty_table(frame([]), obs, c))
        self.check_execution(c)

    def check_execution(self, c):
        base, a, b = scene(ORIGINAL).blocks
        for failure in (False, True):
            r = FakeRobot(c)

            def moving(col):
                # 机械臂竖直上升，顶面到相机的距离保持 100 mm。
                f = frame([(0, 0, 400, 0, col)])
                f.z[f.z == 500] = 0
                if not failure:
                    f.z[213:269, 252:277] = 160
                    f.image[213:269, 252:277] = 0
                return f

            frames = iter(
                [
                    frame(ORIGINAL),
                    *([moving(RED)] * 4),
                    frame([(-105, 0, 80, 22, RED), ORIGINAL[-1]]),
                    *([moving(YELLOW)] * 4),
                    frame([(-105, 0, 120, 22, YELLOW)]),
                ]
            )
            cam = SimpleNamespace(check=lambda: None, last=frame([]), capture=lambda: next(frames))
            with self.subTest(failure=failure):
                args = r, cam, c, "auto", lambda msg: None, lambda *a: None, (base, a, b)
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "原位"):
                        execute(*args)
                    self.assertTrue(r.on)
                    self.assertEqual(r.history[-1], "低速试提")
                else:
                    execute(*args)
                    self.assertEqual(r.history.count("ToolDO(1,0)"), 2)
                    self.assertEqual(r.history.count("ToolDO(1,1)"), 2)
                    self.assertFalse(r.on)
                    self.assertEqual(r.history[-1], "返回观察位")

    def test_fov(self):
        c = setup()
        b, a, _ = scene(ORIGINAL).blocks
        c["hand"][0][3] = 130
        with self.assertRaisesRegex(RuntimeError, "视野"):
            view_check(SimpleNamespace(last=frame([])), route(b, a, c)[3], a, c)

    def test_loss_in_transit(self):
        from vision.verification import carried

        c = setup()
        b = scene(ORIGINAL).blocks[1]
        with self.assertRaisesRegex(RuntimeError, "掉落"):
            carried(frame([]), np.array(c["observe"]), b, c)

    def test_not_tcp(self):
        from robot.dobot_api import Dashboard

        d = Dashboard(setup())
        with patch("robot.dobot_api.socket.create_connection") as connect:
            connect.return_value.recv.return_value = b"Control Mode Is Not Tcp\\t"
            with self.assertRaisesRegex(RuntimeError, "TCP"):
                d.call("RobotMode()")
            connect.return_value.close.assert_called_once()

    def test_e6_idle_flag(self):
        import threading

        packet = bytearray(1440)
        struct.pack_into("<H", packet, 0, 1440)
        struct.pack_into("<Q", packet, 48, 0x0123456789ABCDEF)
        packet[1031], packet[24], packet[1026], packet[1015] = 150, 5, 1, 1
        r = Robot.__new__(Robot)
        r.abort = threading.Event()
        r.fault = ""
        r.watch = None
        r.fb = SimpleNamespace(state=lambda: decode(packet))
        self.assertFalse(r.guard(True).fault)
        packet[1014] = 1
        with self.assertRaisesRegex(RuntimeError, "暂停"):
            r.guard()
        packet[1014], packet[24] = 0, 10
        with self.assertRaisesRegex(RuntimeError, "暂停"):
            r.guard()

    def test_manual_feedback_pose(self):
        data = bytearray(1440)
        struct.pack_into("<H", data, 0, 1440)
        struct.pack_into("<Q", data, 48, 0x0123456789ABCDEF)
        data[1031] = 150
        struct.pack_into("<6d", data, 624, 300, 40, 220, 180, 0, 0)
        np.testing.assert_allclose(decode(data).flange, pose([300, 40, 220, 180, 0, 0]))

    def test_camera_alert(self):
        from camera.realsense_camera import Camera

        camera = Camera.__new__(Camera)
        camera.last = frame([])
        camera.last.stamp = time.monotonic() - 2
        camera.error = ""
        with self.assertRaisesRegex(RuntimeError, "过期"):
            camera.check()

    def test_low_lift(self):
        c = setup()
        x = np.array(c["observe"])
        x[2, 3] = 250
        c["observe"] = x.tolist()
        with self.assertRaisesRegex(RuntimeError, "观察位"):
            plan(scene(ORIGINAL), c, FakeRobot(c))

    def test_settings_gate(self):
        c = setup()
        r = FakeRobot(c)
        c["trial_ok"] = False
        with self.assertRaisesRegex(RuntimeError, "试提"):
            execute(r, SimpleNamespace(last=frame([])), c, "auto", None, None)
        self.assertFalse(r.history)

    def test_tcp(self):
        rng = np.random.default_rng(31)
        t = np.array([8.0, -5.0, 120.0])
        poses = [
            matrix(r, [100, 250, 330] - r @ t)
            for r in Rotation.random(9, random_state=rng).as_matrix()
        ]
        np.testing.assert_allclose(pivot(poses)[0], t, atol=1e-6)
        poses[-1][0, 3] += 5
        with self.assertRaises(RuntimeError):
            pivot(poses)

    def test_handeye(self):
        x = pose([100, -20, 42, 5, 2, 10])
        target = pose([280, 50, 0, 0, 0, 38])
        rng = np.random.default_rng(12)
        samples = []
        for _ in range(18):
            g = pose(rng.uniform([200, -80, 300, 140, -30, -40], [300, 80, 450, 210, 30, 40]))
            samples.append((g, np.linalg.inv(g @ x) @ target))
        fit, _, err = solve(samples)
        np.testing.assert_allclose(fit, x, atol=1e-6)
        samples[-1][1][0, 3] += 10
        with self.assertRaises(RuntimeError):
            solve(samples)

    def test_chess(self):
        im = np.full((480, 640, 3), 245, np.uint8)
        for j in range(9):
            for i in range(12):
                if (i + j) % 2 == 0:
                    im[60 + j * 40 : 100 + j * 40, 80 + i * 40 : 120 + i * 40] = 0
        m, p, e = board(im, K, np.zeros(5), setup())
        self.assertEqual(len(p), 88)
        self.assertLess(e, 0.3)

    def test_protocol(self):
        self.assertEqual(parse("0,{27},ToolDO(1,1);", "ToolDO(1,1)"), [27])
        for s in ("-2,{},MovL();", "0,{},MovJ();", "Control Mode Is Not Tcp"):
            with self.assertRaises(RuntimeError):
                parse(s, "MovL()")
        data = bytearray(1440)
        struct.pack_into("<H", data, 0, 1440)
        struct.pack_into("<Q", data, 48, 0x0123456789ABCDEF)
        data[1031] = 150
        data[24] = 5
        self.assertTrue(decode(data).zero)
        data[1038] = 1
        self.assertTrue(decode(data).fault)
        with self.assertRaises(RuntimeError):
            decode(data[:-1])

    def test_robot_abort(self):
        import threading

        r = Robot.__new__(Robot)
        r.abort = threading.Event()
        r.active = True
        r.fault = ""
        r.abort.set()
        with self.assertRaises(RuntimeError):
            r.queued("MovL()")

    def test_stop_no_release(self):
        import threading

        r = Robot.__new__(Robot)
        r.cfg = setup()
        r.active = True
        r.abort = threading.Event()
        r.stop_lock = threading.Lock()
        r.fault = ""
        r.api = Mock()
        r.fb = Mock(latest=None)
        r.fb.after.side_effect = RuntimeError("反馈断开")
        with patch("robot.robot_controller.Dashboard") as client:
            r.stop("故障")
            r.stop("重复")
            client.assert_not_called()
            r.api.call.assert_called_once_with("Stop()")
            self.assertIn("未确认", r.fault)
            self.assertTrue(r.abort.is_set())

    def test_manual_trial_and_hover(self):
        c = setup()
        for mode in ("trial", "hover"):
            r = FakeRobot(c)
            f = frame([ORIGINAL[1]])
            held = frame([(0, 0, 400, 0, RED)])
            held.z[213:269, 252:277] = 160
            held.image[213:269, 252:277] = 0
            frames = iter([f, held, held, f] if mode == "trial" else [f, f])
            cam = SimpleNamespace(check=lambda: None, last=f, capture=lambda: next(frames))
            execute(r, cam, c, mode, lambda msg: None, lambda *args: None)
            self.assertFalse(r.on)
            self.assertEqual(r.history.count("ToolDO(1,1)"), int(mode == "trial"))


if __name__ == "__main__":
    unittest.main()
