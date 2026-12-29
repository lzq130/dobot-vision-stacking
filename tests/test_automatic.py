"""离线手眼标定，模拟固定棋盘与随腕相机，无网络及设备访问。"""

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import yaml

from calibration.automatic import automatic, manual
from calibration.adaptive import MAX_RETREATS, candidate_pool, perimeter
from calibration.hand_eye import BoardNotVisible
from calibration.spatial import sample_grid
from robot.robot_controller import PathRejected
from vision.coordinate import pose, apply, distance


class Arm:
    def __init__(self):
        self.m = pose([325, 0, 410, 180, 0, 5])
        self.active = self.stopped = False
        self.moves = []

    def current(self):
        return self.m

    def guard(self, idle):
        if self.stopped:
            raise RuntimeError("已停止")
        return SimpleNamespace(queued=False, joints=np.zeros(6))

    def output(self):
        return False

    def start(self, watch):
        self.active = True
        watch()

    def stop(self, reason):
        self.stopped = True

    def delay(self, sec):
        self.guard(True)

    def check(self, steps):
        return [(s, np.zeros(6), np.zeros(6)) for s in steps]

    def move(self, item, *, speed_limit=None):
        assert self.active and not self.stopped
        if not item[0].slow:
            assert speed_limit is not None and 1 <= speed_limit <= 30
        self.moves.append(item[0])
        self.m = item[0].m


class AutoCalibration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
        self.store = Mock()
        self.out = io.StringIO()
        self.arm = Arm()
        self.origin = self.arm.m.copy()
        self.x = pose([72, -10, 40, 1, -2, 9])
        self.fixed = self.origin @ self.x @ pose([-50, -35, 310, 0, 0, 0])
        self.f = SimpleNamespace(
            k=np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]]),
            dist=np.zeros(5),
            serial="SIM",
            image=np.zeros((720, 1280, 3), np.uint8),
        )
        self.cam = SimpleNamespace(last=self.f, check=lambda: None, capture=lambda n: self.f)
        self.fail_at = None

    def with_depth(self, bias_mm=0.0):
        """用仿真真值求各像素射线与固定棋盘平面的交点，偏差沿相机 Z 轴。"""
        original = self.cam.capture

        def capture(n):
            f = original(n)
            m = np.linalg.inv(self.arm.m @ self.x) @ self.fixed
            normal = m[:3, 2]
            h, w = f.image.shape[:2]
            x = (np.arange(w) - f.k[0, 2]) / f.k[0, 0]
            y = (np.arange(h)[:, None] - f.k[1, 2]) / f.k[1, 1]
            denom = normal[0] * x + normal[1] * y + normal[2]
            f.z = ((normal @ m[:3, 3]) / denom + bias_mm).astype(np.float32)
            return f

        self.cam.capture = capture

    def run_task(self, preview=False):
        automatic(
            self.arm,
            self.cam,
            self.cfg,
            lambda s: self.out.write(s + "\n"),
            lambda im: None,
            self.store,
            preview=preview,
            directory=self.path,
        )

    def report(self):
        (path,) = self.path.glob("*.yaml")
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def measure(self, *args):
        m = np.linalg.inv(self.arm.m @ self.x) @ self.fixed
        if len(self.arm.moves) == self.fail_at:
            m[0, 3] += 8
        grid = np.zeros((88, 3))
        grid[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * 10
        xyz = apply(m, grid) @ self.f.k.T
        points = (xyz[:, :2] / xyz[:, 2:]).astype("float32").reshape(-1, 1, 2)
        return m, points, 0.1

    def render_board(self, hide_at=None):
        # 将棋盘投影到每一个实际规划视角，再用 OpenCV 提取角点、PnP 和手眼求解。
        grid = np.indices((9, 12)).sum(axis=0) % 2
        pattern = np.kron(grid, np.ones((40, 40))).astype("uint8") * 255
        src = np.float32([[-0.5, -0.5], [479.5, -0.5], [479.5, 359.5], [-0.5, 359.5]])

        def capture(n):
            m = np.linalg.inv(self.arm.m @ self.x) @ self.fixed
            uv = apply(m, [[-10, -10, 0], [110, -10, 0], [110, 80, 0], [-10, 80, 0]]) @ self.f.k.T
            dst = np.float32(uv[:, :2] / uv[:, 2:])
            im = cv.warpPerspective(
                pattern, cv.getPerspectiveTransform(src, dst), (1280, 720), borderValue=255
            )
            if len(self.arm.moves) == hide_at:
                im[:, 640:] = 255
            self.f.image = cv.cvtColor(cv.GaussianBlur(im, (5, 5), 1), cv.COLOR_GRAY2BGR)
            return self.f

        self.cam.capture = capture

    def test_pause_on_way_to_view_12_keeps_diagnostics_only(self):
        move = self.arm.move
        reason = "控制器报告队列暂停，RobotMode=10"

        def interrupted(item):
            move(item)
            if len(self.arm.moves) == 11:
                self.arm.fault = reason
                self.arm.stop_result = dict(requested=True, acknowledged=True, idle_feedback=False)
                raise RuntimeError(reason)

        self.arm.move = interrupted
        with patch("calibration.automatic.board", self.measure):
            with self.assertRaisesRegex(RuntimeError, "RobotMode=10"):
                self.run_task()
        report = self.report()
        self.assertTrue(self.arm.stopped)
        self.assertEqual(len(self.arm.moves), 11)
        self.assertEqual(len(report["views"]), 11)
        self.assertIn("12/20", report["current_motion"]["label"])
        self.assertEqual(len(report["current_motion"]["target_joints_deg"]), 6)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stop_reason"], reason)
        self.assertEqual(report["stop_result"], self.arm.stop_result)
        self.store.assert_not_called()

    def test_real_vision_pipeline(self):
        self.render_board()
        self.with_depth()
        self.run_task()
        r = self.report()
        self.assertEqual(r["status"], "passed")
        self.assertEqual(len(r["views"]), 20)
        self.assertTrue(r["height_coverage"]["complete"])
        for v, h in zip(r["views"][-3:], (350, 310, 270)):
            self.assertLessEqual(abs(v["height_mm"] - h), 6)
            self.assertEqual(len(v["worst_signed_xyz_mm"]), 3)
        self.assertEqual([v["subset"] for v in r["views"]], ["train"] * 17 + ["validation"] * 3)
        self.assertEqual(len(self.arm.moves), 20)
        self.assertTrue(all(m.slow and m.kind == "L" for m in self.arm.moves))
        np.testing.assert_allclose(self.arm.m, self.origin)
        self.assertIn("重投影 RMS", self.out.getvalue())
        self.assertIn("验证 均值", self.out.getvalue())
        self.assertLess(r["metrics"]["validation"]["max_mm"], 3)
        self.store.assert_called_once()
        self.assertEqual(self.store.call_args.kwargs["hand"], r["T_flange_camera"])
        d, a = distance(self.x, np.array(r["T_flange_camera"]))
        self.assertLess(d, 3)
        self.assertLess(a, 0.5)
        self.assertEqual(r["camera_model"]["training_views"], 17)
        self.assertEqual(len(r["metrics"]["per_view_rotation_deg"]), 20)
        self.assertLess(r["metrics"]["validation"]["rotation"]["max_deg"], 3)
        grid = r["spatial_validation"]
        self.assertEqual(grid["depth_valid"], 27)
        self.assertLess(grid["rgbd_max_mm"], 1)
        self.assertLess(grid["summary"]["xy_mm"]["max_abs_mm"], 1)
        self.assertIn("深度有效 27/27", self.store.call_args.kwargs["grid_summary"])

    def test_independent_z_error_is_rejected(self):
        def measured(*args):
            original = self.fixed.copy()
            try:
                if len(self.arm.moves) == 18:
                    self.fixed[2, 3] += 6
                return self.measure(*args)
            finally:
                self.fixed = original

        with (
            patch("calibration.automatic.board", measured),
            self.assertRaisesRegex(RuntimeError, "验证最大误差"),
        ):
            self.run_task()
        r = self.report()
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["metrics"]["axes"], "XYZ")
        val = r["metrics"]["validation"]
        self.assertLess(val["xy"]["max_mm"], 0.001)
        self.assertAlmostEqual(val["z"]["max_mm"], 6, places=3)
        self.assertLess(val["rotation"]["max_deg"], 0.001)
        self.store.assert_not_called()

    def test_radial_correction_end_to_end(self):
        def measured(*args):
            m, _, _ = self.measure()
            from calibration.hand_eye import grid_points, solve_view

            grid = grid_points((11, 8), 10)
            pts = cv.projectPoints(
                grid, m[:3, :3], m[:3, 3], self.f.k, np.array([0.08, 0.0, 0.0, 0.0, 0.0])
            )[0]
            return solve_view(pts, self.f.k, self.f.dist, self.cfg)

        with patch("calibration.automatic.board", measured):
            self.run_task()
        r = self.report()
        self.assertTrue(r["camera_model"]["corrected"])
        self.assertAlmostEqual(r["distortion"][0], 0.08, places=4)
        self.assertLess(r["metrics"]["validation"]["max_mm"], 0.01)
        self.assertEqual(r["camera_model"], self.store.call_args.kwargs["camera_model"])
        self.assertIn("sdk_T_camera_board", r["return_view"])
        self.assertEqual(len(r["return_view"]["corners_px"]), 88)

    def test_signed_depth_diagnostic_after_last_view_recovery(self):
        self.with_depth(4)
        with self.missing(19):
            self.run_task()
        report = self.report()
        grid = report["spatial_validation"]
        self.assertEqual(len(self.arm.moves), 22)
        self.assertEqual(grid["scope"], "single_plane_relative")
        self.assertFalse(grid["absolute_xyz_verified"])
        self.assertTrue(grid["xy_passed"])
        self.assertEqual(grid["depth_status"], "complete")
        self.assertEqual(len(grid["rows"]), 27)
        self.assertEqual(len({tuple(r["reference_base_mm"]) for r in grid["rows"]}), 9)
        for i, row in enumerate(grid["rows"]):
            self.assertEqual((row["view"], row["point"]), (18 + i // 9, 1 + i % 9))
            self.assertLess(row["xy_mm"], 0.001)
            self.assertAlmostEqual(row["depth_delta_mm"], 4, delta=0.09)
            self.assertLess(row["rgbd_delta_base_mm"][2], -3.7)
            diff = np.subtract(row["rgbd_base_mm"], row["reference_base_mm"])
            np.testing.assert_allclose(row["rgbd_delta_base_mm"], diff)
            self.assertAlmostEqual(row["rgbd_distance_mm"], np.linalg.norm(diff))
        self.assertEqual(self.out.getvalue().count("  RGB ΔX "), 27)
        for j, axis in enumerate("xyz"):
            values = np.array([r["rgbd_delta_base_mm"][j] for r in grid["rows"]])
            stats = grid["summary"]["rgbd_d" + axis + "_mm"]
            self.assertAlmostEqual(stats["mean_mm"], values.mean())
            self.assertAlmostEqual(stats["rms_mm"], np.mean(values**2) ** 0.5)
            self.assertAlmostEqual(stats["max_abs_mm"], abs(values).max())
            self.assertIn(f"基座 Δ{axis.upper()}  均值 {values.mean():+.3f}", self.out.getvalue())
        self.assertIn("三维差超过", self.out.getvalue())
        self.store.assert_called_once()

    def test_bad_depth_is_never_filled_from_pnp(self):
        self.with_depth()
        capture = self.cam.capture

        def corrupt(n):
            frame = capture(n)
            if len(self.arm.moves) == 17:
                frame.z[:] = np.nan
            if len(self.arm.moves) == 18:
                frame.z[::2] += 12
            return frame

        self.cam.capture = corrupt
        with patch("calibration.automatic.board", self.measure):
            self.run_task()
        grid = self.report()["spatial_validation"]
        self.assertEqual(grid["depth_status"], "partial")
        self.assertEqual(grid["depth_valid"], 9)
        self.assertLess(grid["rgbd_max_mm"], 0.1)
        for row in grid["rows"][:18]:
            self.assertIsNone(row["depth_mm"])
            self.assertIsNone(row["rgbd_delta_base_mm"])
            self.assertIsNone(row["depth_delta_mm"])
            self.assertTrue(row["invalid_reason"])
        self.assertIn("深度有效 9/27", self.out.getvalue())

    def test_manual_grid_with_missing_depth_and_xy_error(self):
        records = []
        for i in range(18):
            m = self.origin @ pose([0, 0, 0, 5 * (i % 6) - 12, 10 * (i // 6) - 10, 0])
            self.arm.m = m
            c, points, err = self.measure()
            records.append((m, c, err, sample_grid(self.f, points, self.cfg["board"])))

        def solve():
            manual(
                records,
                self.f,
                self.cfg,
                lambda s: self.out.write(s + "\n"),
                self.store,
                self.cam.check,
                directory=self.path,
            )

        solve()
        report = self.report()
        self.assertEqual(report["status"], "passed")
        grid = report["spatial_validation"]
        self.assertEqual(grid["depth_status"], "unavailable")
        self.assertIsNone(grid["summary"]["rgbd_dz_mm"])
        self.assertIsNone(grid["rgbd_max_mm"])
        self.assertEqual([r["view"] for r in grid["rows"]], [16] * 9 + [17] * 9 + [18] * 9)
        self.assertIn("深度有效 0/27", self.out.getvalue())
        # 单点射线错误不能被拟合后的平面掩盖。保留诊断，不得应用结果。
        records[-1][3][1][0, 0] += 0.02
        self.path = self.path / "invalid"
        with self.assertRaisesRegex(RuntimeError, "XY 最大偏差"):
            solve()
        self.assertEqual(self.report()["status"], "failed")
        self.assertFalse(self.report()["spatial_validation"]["xy_passed"])
        self.store.assert_called_once()
        self.assertFalse(self.arm.moves)

    def test_manual_color_model_and_rotation_holdout(self):
        self.fixed = self.origin @ self.x @ pose([-50, -35, 370, 0, 0, 0])
        from calibration.hand_eye import grid_points, solve_view

        obj = grid_points(self.cfg["board"], self.cfg["square_mm"])
        records = []
        for i in range(18):
            g = self.origin @ pose([0, 0, 0, 5 * (i % 6) - 12, 10 * (i // 6) - 10, 0])
            target = self.fixed if i != 17 else self.fixed @ pose([0, 0, 0, 0, 0, 0.65])
            c = np.linalg.inv(g @ self.x) @ target
            pts = cv.projectPoints(
                obj, c[:3, :3], c[:3, 3], self.f.k, np.array([0.065, 0.0, 0.0, 0.0, 0.0])
            )[0]
            m, pts, err = solve_view(pts, self.f.k, self.f.dist, self.cfg)
            records.append((g, m, err, sample_grid(self.f, pts, self.cfg["board"]), pts, None))
        manual(
            records,
            self.f,
            self.cfg,
            lambda s: self.out.write(s + "\n"),
            self.store,
            self.cam.check,
            directory=self.path,
        )
        report = self.report()
        self.assertTrue(report["camera_model"]["corrected"])
        self.assertEqual(report["camera_model"]["training_views"], 15)
        self.assertAlmostEqual(report["distortion"][0], 0.065, places=4)
        self.assertAlmostEqual(
            report["metrics"]["validation"]["rotation"]["max_deg"], 0.65, places=3
        )
        self.assertLess(report["metrics"]["train"]["rotation"]["max_deg"], 0.001)

    def test_side_mount_replans_for_visibility(self):
        # 某些大倾角会把靠下的棋盘推出画面。用独立的齐次投影核对每次实际选点。
        self.x = pose([90, -30, 65, 0, 2, 120])
        self.fixed = self.origin @ self.x @ pose([-55, -5, 280, 0, 0, 0])
        checks = []
        check = self.arm.check

        def track(steps):
            checks.append((len(self.arm.moves), len(steps)))
            np.testing.assert_allclose(steps[-1].m, self.origin)
            return check(steps)

        def margin(m):
            c = np.linalg.inv(m @ self.x) @ self.fixed
            p = apply(c, perimeter(self.cfg)) @ self.f.k.T
            uv = p[:, :2] / p[:, 2:]
            return np.minimum(uv, [1279, 719] - uv).min()

        self.arm.check = track
        with patch("calibration.automatic.board", self.measure):
            self.run_task()
        r = self.report()
        self.assertEqual(checks, [(0, 20), (6, 14), (9, 11), (13, 7), (16, 4)])
        self.assertEqual([u["training_samples"] for u in r["updates"]], [7, 10, 14, 17])
        self.assertGreater(r["updates"][0]["outside_margin"], 0)
        pool = candidate_pool(self.origin)
        self.assertLess(min(margin(pool[i]) for i in r["initial_route"]), 0)
        for view in r["views"][7:]:
            actual = margin(np.array(view["T_base_flange"]))
            self.assertGreaterEqual(actual, 22)
            self.assertAlmostEqual(actual, view["predicted_margin_px"], places=2)
        self.assertEqual(len({v["candidate"] for v in r["views"]}), 20)

    def test_replacement_after_initial_estimate(self):
        check = self.arm.check
        refused = []

        def reject(steps):
            if len(self.arm.moves) == 6 and not refused:
                refused.append(steps[0].m)
                raise PathRejected(steps[0], "腕部奇异")
            return check(steps)

        self.arm.check = reject
        with patch("calibration.automatic.board", self.measure):
            self.run_task()
        self.assertEqual(len(self.report()["rejected"]), 1)
        self.assertTrue(all(not np.allclose(s.m, refused[0]) for s in self.arm.moves))
        self.assertEqual(len(self.arm.moves), 20)

    def test_disconnect_at_replan_does_not_use_old_path(self):
        check = self.arm.check

        def disconnected(steps):
            if len(self.arm.moves) == 6:
                raise ConnectionError("连接中断")
            return check(steps)

        self.arm.check = disconnected
        with patch("calibration.automatic.board", self.measure), self.assertRaises(ConnectionError):
            self.run_task()
        self.assertTrue(self.arm.stopped)
        self.assertEqual(len(self.arm.moves), 6)
        self.store.assert_not_called()

    def test_stationary_retry(self):
        failures = []

        def read(*args):
            if len(self.arm.moves) == 4 and not failures:
                failures.append(self.arm.m.copy())
                raise RuntimeError("棋盘反光")
            return self.measure()

        with patch("calibration.automatic.board", read):
            self.run_task()
        np.testing.assert_allclose(self.report()["views"][4]["T_base_flange"], failures[0])
        self.assertIn("保持原位复拍", self.out.getvalue())
        self.assertEqual(len(self.arm.moves), 20)

    def test_persist_only_passed(self):
        saved = []
        self.store = lambda **values: saved.append(values)
        with patch("calibration.automatic.board", self.measure):
            self.run_task()
            loaded, = saved
            self.assertTrue(Path(loaded["hand_report"]).exists())
            np.testing.assert_allclose(loaded["hand"], self.x, atol=0.01)
            self.assertEqual(loaded["camera_model"]["serial"], self.f.serial)
            self.assertIn("旋转", loaded["hand_summary"])
            self.arm = Arm()
            self.fail_at = 18
            with self.assertRaisesRegex(RuntimeError, "验证最大误差"):
                self.run_task()
            self.assertEqual(len(saved), 1)

    def test_view_margin(self):
        def near_edge(*args):
            m, p, e = self.measure()
            p[:, 0, 0] -= 400
            return m, p, e

        with (
            patch("calibration.automatic.board", near_edge),
            self.assertRaisesRegex(RuntimeError, "余量"),
        ):
            self.run_task()
        self.assertFalse(self.arm.moves)
        self.store.assert_not_called()

    def test_start_out_of_range(self):
        self.fixed = self.origin @ self.x @ pose([-50, -35, 370, 0, 0, 0])
        with (
            patch("calibration.automatic.board", self.measure),
            self.assertRaisesRegex(RuntimeError, "起点垂距"),
        ):
            self.run_task()
        self.assertFalse(self.arm.moves)
        self.store.assert_not_called()

    def test_validation_coverage_required_even_if_geometry_good(self):
        from calibration.heights import coverage

        def shifted(report, samples, x, cfg, message):
            # 仅改变分档诊断输入，保持其余计算结果不变。
            other = samples[:-1] + [samples[-2]]
            coverage(report, other, x, cfg, message)

        with (
            patch("calibration.automatic.board", self.measure),
            patch("calibration.automatic.coverage", shifted),
            self.assertRaisesRegex(RuntimeError, "未完整覆盖"),
        ):
            self.run_task()
        self.assertFalse(self.report()["height_coverage"]["complete"])
        self.store.assert_not_called()

    def test_no_motion_preview(self):
        with patch("calibration.automatic.board", self.measure):
            self.run_task(preview=True)
        self.assertFalse(self.arm.active or self.arm.moves)
        self.store.assert_not_called()
        self.assertFalse(list(self.path.iterdir()))

    def test_refuse_unsafe_start(self):
        with self.assertRaisesRegex(RuntimeError, "朝下"):
            candidate_pool(np.eye(4))
        self.arm.output = lambda: True
        with self.assertRaisesRegex(RuntimeError, "吸盘"):
            self.run_task()
        self.arm.output = lambda: False
        self.arm.check = Mock(side_effect=RuntimeError("不可达"))
        with (
            patch("calibration.automatic.board", self.measure),
            self.assertRaisesRegex(RuntimeError, "不可达"),
        ):
            self.run_task()
        self.assertFalse(self.arm.moves)
        self.store.assert_not_called()

    def test_seed_recovery_real_corners(self):
        self.render_board(hide_at=3)
        checks = []
        check = self.arm.check

        def track(steps):
            checks.append((len(self.arm.moves), len(steps)))
            return check(steps)

        self.arm.check = track
        self.run_task()
        report = self.report()
        self.assertEqual(checks[:3], [(0, 20), (3, 1), (4, 18)])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(len(self.arm.moves), 22)
        self.assertTrue(all(s.slow and s.kind == "L" for s in self.arm.moves))
        self.assertEqual(len(report["views"]), 20)
        self.assertEqual([v["index"] for v in report["views"]], list(range(1, 21)))
        self.assertEqual([u["training_samples"] for u in report["updates"]], [7, 10, 14, 17])
        (event,) = report["seed_recoveries"]
        self.assertEqual(event["previous_view"], 3)
        self.assertEqual(event["target_view"], 4)
        self.assertEqual(event["status"], "replanned")
        self.assertEqual(event["replacement"], report["views"][3]["candidate"])
        self.assertNotIn(event["failed_candidate"], [v["candidate"] for v in report["views"]])
        np.testing.assert_allclose(self.arm.moves[3].m, self.arm.moves[1].m)
        np.testing.assert_allclose(self.arm.moves[4].m, report["views"][3]["T_base_flange"])
        self.assertEqual(len({v["candidate"] for v in report["views"]}), 20)
        self.store.assert_called_once()

    def missing(self, *moves):
        def detect(*args):
            if len(self.arm.moves) in moves:
                raise BoardNotVisible("棋盘丢失")
            return self.measure()

        return patch("calibration.automatic.board", detect)

    def test_seed_boundaries(self):
        # 第 2 组失败时退回起点，第 7 组失败时仍可重新挑选小角度候选。
        with self.missing(1, 8):
            self.run_task()
        r = self.report()
        self.assertEqual([v["target_view"] for v in r["seed_recoveries"]], [2, 7])
        np.testing.assert_allclose(self.arm.moves[1].m, self.origin)
        np.testing.assert_allclose(self.arm.moves[8].m, r["views"][5]["T_base_flange"])
        self.assertEqual(len(self.arm.moves), 24)
        self.assertEqual(r["status"], "passed")

    def test_predicted_recovery_all_positions(self):
        root = self.path
        for targets in ((8, 14, 18), (9, 15, 19), (10, 16, 20), (11, 12, 13), (17,)):
            with self.subTest(targets=targets):
                self.arm = Arm()
                self.path = root / str(targets[0])
                failed_moves = [target - 1 + 2 * i for i, target in enumerate(targets)]
                with self.missing(*failed_moves):
                    self.run_task()
                r = self.report()
                self.assertEqual(r["status"], "passed")
                self.assertFalse(r["seed_recoveries"])
                self.assertEqual(len(self.arm.moves), 20 + 2 * len(targets))
                self.assertEqual([u["training_samples"] for u in r["updates"]], [7, 10, 14, 17])
                self.assertEqual([v["index"] for v in r["views"]], list(range(1, 21)))
                self.assertEqual(
                    [v["subset"] for v in r["views"]], ["train"] * 17 + ["validation"] * 3
                )
                self.assertEqual(
                    [e["target_view"] for e in r["predicted_recoveries"]], list(targets)
                )
                accepted = {v["candidate"] for v in r["views"]}
                self.assertEqual(len(accepted), 20)
                for event, move in zip(r["predicted_recoveries"], failed_moves):
                    target = event["target_view"]
                    self.assertEqual(event["status"], "replanned")
                    self.assertNotIn(event["failed_candidate"], accepted)
                    self.assertGreaterEqual(event["predicted_margin_px"], 22)
                    self.assertGreaterEqual(event["replacement_margin_px"], 22)
                    self.assertEqual(event["replacement"], r["views"][target - 1]["candidate"])
                    self.assertEqual(event["previous_view"], target - 1)
                    np.testing.assert_allclose(
                        self.arm.moves[move].m, r["views"][target - 2]["T_base_flange"]
                    )
                    np.testing.assert_allclose(
                        self.arm.moves[move + 1].m, r["views"][target - 1]["T_base_flange"]
                    )
                np.testing.assert_allclose(self.arm.current(), self.origin)

    def test_real_corner_loss_on_last_validation_rechecks_return(self):
        self.render_board(hide_at=19)
        checks = []
        check = self.arm.check

        def track(steps):
            checks.append((len(self.arm.moves), [s.m for s in steps]))
            return check(steps)

        self.arm.check = track
        self.run_task()
        r = self.report()
        (event,) = r["predicted_recoveries"]
        self.assertEqual(event["target_view"], 20)
        self.assertEqual(event["subset"], "validation")
        self.assertEqual([(n, len(path)) for n, path in checks[-2:]], [(19, 1), (20, 2)])
        np.testing.assert_allclose(checks[-2][1][0], r["views"][18]["T_base_flange"])
        np.testing.assert_allclose(checks[-1][1][0], r["views"][19]["T_base_flange"])
        np.testing.assert_allclose(checks[-1][1][1], self.origin)
        self.assertEqual(len(self.arm.moves), 22)
        self.assertEqual(r["status"], "passed")
        self.store.assert_called_once()

    def test_validation_error_after_replacement_is_not_retried(self):
        self.fail_at = 19  # 第 18 组原候选失去棋盘，退回后第 19 段运动到达替代点。
        with self.missing(17), self.assertRaisesRegex(RuntimeError, "验证最大误差"):
            self.run_task()
        r = self.report()
        self.assertEqual(len(r["predicted_recoveries"]), 1)
        self.assertEqual(r["status"], "failed")
        self.assertLess(r["metrics"]["train"]["max_mm"], 1e-5)
        self.assertGreater(r["metrics"]["validation"]["max_mm"], 7)
        self.store.assert_not_called()

    def test_global_retreat_limit_across_phases(self):
        with self.missing(1, 9, 20, 23), self.assertRaisesRegex(RuntimeError, "已自动退回"):
            self.run_task()
        r = self.report()
        self.assertEqual(len(r["seed_recoveries"]), 1)
        self.assertEqual(len(r["predicted_recoveries"]), 2)
        self.assertEqual(len(self.arm.moves), 23)
        self.assertEqual(len(r["views"]), 17)
        self.store.assert_not_called()

    def test_no_retreat_on_final_return(self):
        with self.missing(20), self.assertRaisesRegex(BoardNotVisible, "棋盘丢失"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 20)
        self.assertEqual(len(self.report()["views"]), 20)
        self.assertFalse(self.report()["predicted_recoveries"])
        self.assertTrue(self.arm.stopped)
        self.store.assert_not_called()

    def test_lost_start_or_recheck(self):
        with self.missing(0), self.assertRaisesRegex(RuntimeError, "棋盘丢失"):
            self.run_task()
        self.assertFalse(self.arm.moves)
        with self.missing(2, 3), self.assertRaisesRegex(RuntimeError, "棋盘丢失"):
            self.run_task()
        self.assertTrue(self.arm.stopped)
        self.assertEqual(len(self.arm.moves), 3)
        self.assertEqual(len(self.report()["views"]), 2)
        self.store.assert_not_called()

    def test_seed_max_recoveries(self):
        with self.missing(1, 3, 5, 7), self.assertRaisesRegex(RuntimeError, "已自动退回"):
            self.run_task()
        r = self.report()
        self.assertEqual(len(r["seed_recoveries"]), MAX_RETREATS)
        self.assertEqual(len(self.arm.moves), 7)
        self.assertEqual(len(r["views"]), 1)
        self.assertEqual(len({i["failed_candidate"] for i in r["seed_recoveries"]}), 3)
        self.store.assert_not_called()

    def test_retreat_refused(self):
        check = self.arm.check

        def reject(steps):
            if len(steps) == 1:
                raise PathRejected(steps[0], "退回不可达")
            return check(steps)

        self.arm.check = reject
        with self.missing(2), self.assertRaisesRegex(RuntimeError, "退回不可达"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 2)
        self.assertTrue(self.arm.stopped)
        self.store.assert_not_called()

    def test_different_joint_branch(self):
        check = self.arm.check

        def other_branch(steps):
            items = check(steps)
            if len(steps) == 1:
                items[0][2][5] += 2
            return items

        self.arm.check = other_branch
        with self.missing(2), self.assertRaisesRegex(RuntimeError, "退回逆解"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 2)
        self.store.assert_not_called()

    def test_recheck_drift(self):
        self.fail_at = 3
        with self.missing(2), self.assertRaisesRegex(RuntimeError, "退回复拍棋盘"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 3)
        self.assertGreater(self.report()["seed_recoveries"][0]["board_shift_mm"], 7)
        self.store.assert_not_called()

    def test_camera_disconnect_before_retreat(self):
        def check():
            if self.arm.moves:
                raise RuntimeError("相机断开")

        self.cam.check = check
        with self.missing(1), self.assertRaisesRegex(RuntimeError, "相机断开"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 1)
        self.assertTrue(self.arm.stopped)
        self.store.assert_not_called()

    def test_output_changed_before_retreat(self):
        self.arm.output = lambda: bool(self.arm.moves)
        with self.missing(1), self.assertRaisesRegex(RuntimeError, "吸盘输出异常"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 1)
        self.assertTrue(self.arm.stopped)
        self.store.assert_not_called()

    def test_stop_when_retreat_pending(self):
        check = self.arm.check

        def cancelled(steps):
            if len(steps) == 1:
                self.arm.stop("停止")
            return check(steps)

        self.arm.check = cancelled
        with self.missing(2), self.assertRaisesRegex(RuntimeError, "已停止"):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 2)
        self.store.assert_not_called()

    def test_unclassified_vision_error_does_not_move(self):
        def read(*args):
            if len(self.arm.moves) == 3:
                raise RuntimeError("角点质量异常")
            return self.measure()

        with (
            patch("calibration.automatic.board", read),
            self.assertRaisesRegex(RuntimeError, "角点质量异常"),
        ):
            self.run_task()
        self.assertTrue(self.arm.stopped)
        self.assertEqual(len(self.arm.moves), 3)
        self.assertEqual(self.report()["status"], "failed")
        self.store.assert_not_called()

    def test_interrupt(self):
        def capture(n):
            if self.arm.moves:
                self.arm.stop("已停止")
            return self.f

        self.cam.capture = capture
        with (
            patch("calibration.automatic.board", self.measure),
            self.assertRaisesRegex(RuntimeError, "已停止"),
        ):
            self.run_task()
        self.assertEqual(len(self.arm.moves), 1)
        self.store.assert_not_called()

    def test_validation_rejected(self):
        self.fail_at = 18
        with (
            patch("calibration.automatic.board", self.measure),
            self.assertRaisesRegex(RuntimeError, "验证最大误差"),
        ):
            self.run_task()
        self.store.assert_not_called()
        r = self.report()
        self.assertEqual(r["status"], "failed")
        self.assertLess(r["metrics"]["train"]["max_mm"], 1e-5)
        self.assertGreater(r["metrics"]["validation"]["max_mm"], 7)

    def test_return_drift(self):
        self.fail_at = 20
        with (
            patch("calibration.automatic.board", self.measure),
            self.assertRaisesRegex(RuntimeError, "回位偏差"),
        ):
            self.run_task()
        self.store.assert_not_called()
        self.assertGreater(self.report()["metrics"]["return_max_mm"], 7)

