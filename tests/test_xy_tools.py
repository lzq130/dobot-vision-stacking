"""离线模拟固定棋盘与腕装镜头。测试数据仅保存在临时目录。"""

import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import cv2 as cv
import yaml
from scipy.spatial.transform import Rotation

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from calibration import adaptive, exchange, xy, fixed_xy
from calibration.hand_eye import BoardNotVisible
from robot.robot_controller import PathRejected
from calibration.automatic import automatic
from calibration.hand_eye import solve_view, grid_points
from vision.coordinate import distance, pose, camera_pose, position_offset
from tests import test_automatic as sim
from tests.test_contact import arm
from robot.robot_controller import Robot
from planner import Step
from tests.test_system import frame, setup, K
from calibration import station
from utils import CONFIG, load_config


class XYRoute(unittest.TestCase):
    def setUp(self):
        t = self.t = sim.AutoCalibration()
        t.setUp()
        self.addCleanup(t.doCleanups)

    def simulate(self, preview=False, *, fixed=False, route_id=fixed_xy.ROUTE_ID):
        t = self.t
        with redirect_stdout(t.out):
            automatic(
                t.arm,
                t.cam,
                t.cfg,
                lambda s: None,
                lambda im: None,
                t.store,
                directory=t.path,
                wide=True,
                xy_fixed=fixed,
                xy_route_id=route_id,
                preview=preview,
            )

    def test_preview_no_motion(self):
        with patch("calibration.automatic.board", self.t.measure):
            self.simulate(True)
        self.assertFalse(self.t.arm.moves)
        self.t.store.assert_not_called()

    def fixed_setup(self):
        """使用实际预检和指令生成逻辑，只在控制器通信处提供模拟应答。"""
        t = self.t
        t.f.serial = fixed_xy.SERIAL
        t.origin = t.arm.m = fixed_xy.poses()[0]
        t.f.k = np.array([[911.787, 0, 636.307], [0, 911.899, 374.393], [0, 0, 1.0]])
        t.x = pose([-86.32, 33.75, 26.69, -0.36, 0.11, -89.39])
        t.fixed = t.origin @ t.x @ pose([51, 31, 306, 0, 0, 180])
        q = fixed_xy.START_JOINTS.copy()
        t.arm.guard = lambda idle: SimpleNamespace(queued=False, joints=q)
        t.commands = []

        def reply(cmd):
            t.commands.append(cmd)
            if cmd.startswith("InverseKin("):
                return q.tolist()
            self.assertTrue(cmd.startswith("CheckOddMovL("), cmd)
            return [0]

        t.arm.api = SimpleNamespace(call=reply)
        t.arm.check = lambda steps: Robot.check(t.arm, steps)
        return t

    def test_fixed_readonly_targets_reach_controller_preflight(self):
        t = self.fixed_setup()
        for route_id in (fixed_xy.ROUTE_ID, fixed_xy.PREVIOUS_ID):
            with self.subTest(route_id=route_id):
                t.commands.clear()
                planner = fixed_xy.FixedXYPlanner(t.origin, route_id)
                before = planner.pool.copy()
                self.assertFalse(planner.pool.flags.writeable)
                planner.plan(t.arm, [t.origin], lambda _: None)
                self.assertEqual(len(t.commands), 2 * xy.TOTAL)
                for i, expected in enumerate(np.roll(before, -1, axis=0)):
                    ik, check = t.commands[2 * i : 2 * i + 2]
                    self.assertTrue(ik.startswith("InverseKin("))
                    self.assertTrue(check.startswith("CheckOddMovL("))
                    fields = ik.split("(", 1)[1].split(",")[:6]
                    sent = pose([float(v) for v in fields])
                    np.testing.assert_allclose(sent, expected, atol=1e-6, rtol=0)
                self.assertFalse(planner.pool.flags.writeable)
                np.testing.assert_array_equal(planner.pool, before)
                self.assertFalse(t.arm.moves)

    def test_fixed_route_rechecks_without_reselection(self):
        t = self.fixed_setup()
        poses = fixed_xy.poses()
        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(t.arm, "check", wraps=t.arm.check) as check,
            patch("calibration.xy._pool", side_effect=AssertionError),
        ):
            self.simulate(True, fixed=True)
            self.assertFalse(t.arm.moves)
            self.assertEqual(len(check.call_args.args[0]), xy.TOTAL)
            t.fixed[0, 3] += 0.25
            self.simulate(fixed=True)
        self.assertEqual(
            [len(call.args[0]) for call in check.call_args_list], [31, 31, 25, 19, 13, 7]
        )
        expected = np.roll(poses, -1, axis=0)
        for call in check.call_args_list:
            steps = call.args[0]
            np.testing.assert_allclose([s.m for s in steps], expected[-len(steps) :])
        np.testing.assert_allclose([s.m for s in t.arm.moves], expected)
        report = t.report()
        self.assertEqual(report["fixed_route"]["id"], fixed_xy.ROUTE_ID)
        selection = report["position_fit"]["selection"]
        self.assertEqual([row["count"] for row in selection["history"]], [25, 24, 23, 22, 21, 20])
        selected = selection["selected_views"]
        self.assertEqual(selected, list(range(1, 26)))
        self.assertEqual(selection["method"], xy.SELECTION_METHOD)
        self.assertEqual(report["xy_validation"]["selection_method"], xy.SELECTION_METHOD)
        for row in selection["history"]:
            self.assertTrue(row["decision"])
            for key in xy.STABILITY_METRICS:
                self.assertTrue(np.isfinite(row[key]) and row[key] >= 0)
        self.assertEqual(report["xy_validation"]["fit_views"], selected)
        self.assertEqual([v["index"] for v in report["views"] if v["used_for_hand_fit"]], selected)
        self.assertEqual(report["camera_model"]["training_views"], 25)
        self.assertEqual([v["view"] for v in report["xy_validation"]["rows"]], list(range(26, 32)))
        self.assertEqual(report["position_fit"]["shape_weight"], xy.SHAPE_WEIGHT)
        self.assertEqual(report["status"], "passed")
        with self.assertRaisesRegex(RuntimeError, "导出"):
            exchange.publish(t.store.call_args.kwargs, t.path / "results")

    def test_fold_stability_checks_all_pairs_and_common_corner_predictions(self):
        hands = [np.eye(4) for _ in range(3)]
        hands[1][0, 3] = 1
        hands[2][:3, 3] = [3, 4, 0]
        hands[1][:3, :3] = Rotation.from_euler("z", 2, degrees=True).as_matrix()
        hands[2][:3, :3] = Rotation.from_euler("z", -1, degrees=True).as_matrix()
        cameras = [np.repeat(h[None], 2, axis=0) for h in hands]
        cameras[2][1, 0, 3] = 0
        plane = np.eye(4)
        plane[2, 3] = 300
        rays = np.array([[[0, 0, 1]], [[0, 0, 1]]])
        result = xy._fold_stability(hands, cameras, plane, rays, np.zeros((1, 3)))
        self.assertAlmostEqual(result["fold_hand_spread"]["translation_mm"], 5)
        self.assertAlmostEqual(result["fold_hand_spread"]["rotation_deg"], 3)
        spread = result["fold_spread_mm"]
        self.assertEqual(spread["worst_view"], 1)
        self.assertAlmostEqual(spread["p95"], np.percentile([5, np.sqrt(17)], 95))

    def test_selection_requires_stability_but_allows_twenty(self):
        def row(n, value):
            return dict(count=n, **dict.fromkeys(xy.STABILITY_METRICS, value))

        for key in xy.STABILITY_METRICS:
            worse = row(20, 0.2)
            worse[key] = 0.51
            history = [row(25, 0.5), row(24, 0.5), row(21, 0.4999999), worse]
            self.assertEqual(xy._select_stable(history), 0)
            worse[key] = float("nan")
            with self.assertRaisesRegex(RuntimeError, "指标异常"):
                xy._select_stable(history)
        history = [row(25, 0.5), row(23, 0.4), row(20, 0.4)]
        self.assertEqual(xy._select_stable(history), 1)
        history[-1]["xy_p95_mm"] = 0.3
        self.assertEqual(xy._select_stable(history), 2)

    def test_iterative_cv_retains_useful_views_and_rejects_invalid_indices(self):
        t = self.fixed_setup()
        poses = fixed_xy.poses()
        samples = [(g, np.eye(4)) for g in poses[:25]]
        errors = iter([0.4, 0.39, 0.32, 0.46, 0.41, 0.53])

        def trial(*args):
            metrics = dict(
                cv_rms_mm=next(errors),
                fold_spread_mm={"p95": 1.0},
                fold_hand_spread={"translation_mm": 1.0, "rotation_deg": 0.2},
            )
            return xy.TrainingFit(np.eye(4), np.eye(4), "test", None, metrics)

        with patch.object(xy, "_fit_subset", side_effect=trial):
            fit = xy.fit_training(samples, [None] * 25, t.f.k, t.f.dist, t.cfg, iterative=True)
        self.assertEqual(len(fit.diagnostic["selection"]["selected_views"]), 23)
        for ids in ([1, *range(8, 26)], [1, 1, *range(8, 26)], [1, 2, *range(8, 25), 26]):
            with self.assertRaisesRegex(RuntimeError, "选点编号"):
                xy.fit_indices(ids)
        with self.assertRaisesRegex(RuntimeError, "25"):
            xy.fit_training(
                samples + samples[:1], [None] * 26, t.f.k, t.f.dist, t.cfg, iterative=True
            )

    def test_adaptive_considers_first_and_late_views_and_checks_combinations(self):
        poses = fixed_xy.poses()[:25]
        samples = [(g, np.eye(4)) for g in poses]
        pixels = np.array([[[20, 20]] if i % 2 else [[80, 80]] for i in range(25)])
        tested = []

        def trial(*args, **kwargs):
            omitted = sorted(set(range(1, 26)) - set(args[6] + 1))
            tested.append(omitted)
            value = 0.5 - len(omitted) * 0.05 if set(omitted) <= {1, 24} else 0.7
            return xy.TrainingFit(
                np.eye(4),
                np.eye(4),
                "test",
                None,
                dict(
                    cv_rms_mm=value,
                    fold_spread_mm=dict(p95=value),
                    fold_hand_spread=dict(translation_mm=value, rotation_deg=value),
                ),
            )

        with patch.object(xy, "_fit_subset", side_effect=trial):
            f = xy.fit_training(
                samples, pixels, None, None, dict(image_size=(100, 100)), adaptive=True
            )
        sl = f.diagnostic["selection"]
        self.assertEqual(sl["method"], xy.ADAPTIVE_METHOD)
        self.assertEqual(sl["omitted_views"], [1, 24])
        self.assertIn([1, 24], tested)
        self.assertEqual(
            sorted(
                [row[0] for row in tested if len(row) == 1]
                + [row["omitted_views"][0] for row in sl["blocked"]]
            ),
            list(range(1, 26)),
        )
        xy.fit_indices(sl["selected_views"], xy.ADAPTIVE_METHOD)
        for bad in ([*range(2, 27)], [i for i in range(1, 26) if i not in [8, 9, 10]]):
            with self.assertRaisesRegex(RuntimeError, "选点编号"):
                xy.fit_indices(bad, xy.ADAPTIVE_METHOD)
        with self.assertRaisesRegex(RuntimeError, "选点编号"):
            xy.fit_indices(sl["selected_views"])

    def test_iterative_holdout_drift_stops_without_reselection(self):
        t = self.fixed_setup()
        t.fail_at = xy.TRAIN
        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(xy, "fit_training", wraps=xy.fit_training) as fitted,
            self.assertRaisesRegex(RuntimeError, "XY"),
        ):
            self.simulate(fixed=True)
        fitted.assert_called_once()
        self.assertEqual(len(fitted.call_args.args[0]), 25)
        self.assertTrue(fitted.call_args.kwargs["iterative"])
        report = t.report()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["xy_validation"]["passed"])
        self.assertEqual(report["xy_validation"]["rows"][0]["view"], 26)
        self.assertGreater(report["xy_validation"]["rows"][0]["max_mm"], 1.0)
        t.store.assert_not_called()

    def test_iterative_abort_before_next_motion(self):
        t = self.fixed_setup()

        def check():
            if len(t.arm.moves) == xy.TRAIN - 1 and xy._fit_subset.call_count:
                raise RuntimeError("模拟求解中断")

        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(xy, "_fit_subset", wraps=xy._fit_subset) as fits,
            patch.object(t.cam, "check", check),
            self.assertRaisesRegex(RuntimeError, "模拟求解中断"),
        ):
            self.simulate(fixed=True)
        fits.assert_called_once()
        self.assertTrue(t.arm.stopped)
        self.assertEqual(len(t.arm.moves), 24)
        t.store.assert_not_called()

    def test_fixed_preflight_rejects_unreachable_without_replacement(self):
        t = self.fixed_setup()

        def reject(steps):
            raise PathRejected(steps[19], "模拟不可达")

        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(t.arm, "check", side_effect=reject) as check,
            self.assertLogs("calibration", level="DEBUG") as logs,
        ):
            with self.assertRaisesRegex(RuntimeError, "固定路线预检未通过.*21/31"):
                self.simulate(fixed=True)
        check.assert_called_once()
        self.assertFalse(t.arm.active)
        self.assertFalse(t.arm.moves)
        t.store.assert_not_called()
        self.assertFalse(list(t.path.glob("*.yaml")))
        (path,) = (t.path / "preflight").glob("*.yaml")
        failure = yaml.safe_load(path.read_text(encoding="utf8"))
        self.assertEqual(failure["status"], "preflight_failed")
        self.assertFalse(failure["preview"])
        self.assertEqual(failure["route_id"], fixed_xy.ROUTE_ID)
        self.assertEqual(failure["stage"], "初始路径与回程预检")
        self.assertIn("21/31", failure["error"])
        self.assertIn("PathRejected", "\n".join(logs.output))

    def test_preview_diagnostic_does_not_hide_original_error(self):
        t = self.fixed_setup()
        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(t.arm.api, "call", side_effect=ValueError("模拟预检错误")),
        ):
            with self.assertLogs("calibration", level="DEBUG") as logs, self.assertRaisesRegex(ValueError, "模拟预检错误"):
                self.simulate(preview=True, fixed=True)
            (path,) = (t.path / "preflight").glob("*.yaml")
            failure = yaml.safe_load(path.read_text(encoding="utf8"))
            self.assertTrue(failure["preview"])
            self.assertIn("robot_controller.py", "\n".join(logs.output))
            with (
                patch("calibration.automatic._write", side_effect=OSError("无法写入")),
                self.assertRaisesRegex(ValueError, "模拟预检错误"),
            ):
                self.simulate(preview=True, fixed=True)
        self.assertFalse(t.arm.moves)
        t.store.assert_not_called()

    def test_fixed_start_and_visibility_guards(self):
        t = self.fixed_setup()
        with self.assertRaisesRegex(RuntimeError, "起点"):
            fixed_xy.FixedXYPlanner(t.origin @ pose([2, 0, 0, 0, 0, 0]))
        fp = fixed_xy.FixedXYPlanner(t.origin)
        pts = t.measure()[1]
        q = fixed_xy.START_JOINTS
        with self.assertRaisesRegex(RuntimeError, "起始关节"):
            fp.check_start(t.f, t.cfg, pts, q + 5)
        with self.assertRaisesRegex(RuntimeError, "四角"):
            fp.check_start(t.f, t.cfg, pts + 20, q)
        fp.prediction = SimpleNamespace(margins=np.zeros(xy.TOTAL), required=35)
        with self.assertRaisesRegex(RuntimeError, "固定第 8 组预计边距"):
            fp.select_ids(fp.pool[:7])
        t.f.serial = "different"
        with (
            patch("calibration.automatic.board", t.measure),
            self.assertRaisesRegex(RuntimeError, "D435i"),
        ):
            self.simulate(fixed=True)
        self.assertFalse(t.arm.moves)

    def test_fixed_does_not_move_to_substitute_when_board_lost(self):
        t = self.fixed_setup()

        def capture(*args):
            if len(t.arm.moves) == 7:
                raise BoardNotVisible("模拟棋盘出界")
            return t.measure()

        with (
            patch("calibration.automatic.board", capture),
            self.assertRaisesRegex(RuntimeError, "第 8 组.*不换点"),
        ):
            self.simulate(fixed=True)
        self.assertTrue(t.arm.stopped)
        self.assertEqual(len(t.arm.moves), 7)
        self.assertEqual(t.report()["status"], "failed")
        t.store.assert_not_called()

    def test_speed_bounds_and_controller_command(self):
        cfg = dict(self.t.cfg, speed=50, contact_speed=8)
        self.assertEqual(xy.travel_speed(dict(cfg, speed=16), 30), 16)
        for invalid in (0, 7, 31, 30.5, True):
            with self.assertRaisesRegex(RuntimeError, "长段速度"):
                xy.travel_speed(cfg, invalid)
        robot = arm()
        robot.cfg = cfg
        for slow, limit, actual in [(False, 20, 20), (False, 30, 30), (True, None, 8)]:
            step = Step("模拟运动", robot.m, slow=slow)
            Robot.move(robot, (step, np.zeros(6), np.zeros(6)), speed_limit=limit)
            self.assertIn(f"a=5,speed={actual},cp=0", robot.queued.call_args.args[0])

    def test_speed_classification(self):
        p = xy.XYPlanner(self.t.origin)
        travel = p.origin @ pose([50, 0, 0, 0, 0, 10])
        self.assertTrue(p.slow_segment(p.origin, travel))
        p.prediction = object()
        self.assertFalse(p.slow_segment(p.origin, travel))
        self.assertTrue(p.slow_segment(p.origin, p.origin @ pose([12, 0, 0, 0, 0, 0])))
        self.assertTrue(p.slow_segment(p.origin, p.origin @ pose([20, 0, 0, 0, 0, 18])))

    def test_joint_aware_route(self):
        # 模拟腕装偏心及外伸时多个关节对俯仰、升高的联动。测试矩阵不用于实机。
        t = self.t
        t.origin = t.arm.m = pose([261, -81, 330, 180, 0, 180])
        t.x = pose([-88, 41, 26, 0, 0, -90])
        t.fixed = t.origin @ t.x @ pose([51, 31, 306, 0, 0, 180])
        t.f.k = np.array([[912.0, 0, 636], [0, 912.0, 374], [0, 0, 1.0]])
        jac = np.array(
            [
                [0, -0.31, 0.31, -0.01, 0, 0],
                [0.22, 0.17, -0.24, 0.13, 0.02, 0.27],
                [0, -0.16, 0.58, -0.47, 0.01, 0],
                [-0.30, 0, -0.13, 0.22, 1.02, -0.22],
                [0.01, -0.57, 1.24, -1.69, -0.01, 0],
                [0, -0.02, 0.06, -0.06, 0, -1.01],
            ]
        )
        q0 = np.array([0, -2, -71, -16, 90, 90])

        def joints(m):
            angles = Rotation.from_matrix(m[:3, :3] @ t.origin[:3, :3].T).as_rotvec(degrees=True)
            return q0 + np.r_[m[:3, 3] - t.origin[:3, 3], angles] @ jac

        def check(steps):
            q = [joints(t.arm.m)] + [joints(s.m) for s in steps]
            return list(zip(steps, q, q[1:]))

        t.arm.guard = lambda idle: SimpleNamespace(queued=False, joints=joints(t.arm.m))
        t.arm.check = check
        with (
            patch("calibration.automatic.board", t.measure),
            patch.object(t.arm, "move", wraps=t.arm.move) as moves,
        ):
            self.simulate()
        report = t.report()
        self.assertEqual(report["travel_speed_mm_s"], 20)
        self.assertEqual(len(report["motions"]), xy.TOTAL)
        self.assertTrue(all(step.slow for step in t.arm.moves[:6]))
        self.assertTrue(any(not step.slow for step in t.arm.moves[6:]))
        for step, call, motion in zip(t.arm.moves, moves.call_args_list, report["motions"]):
            self.assertEqual(call.kwargs.get("speed_limit"), None if step.slow else 20)
            self.assertEqual(motion["speed_mm_s"], t.cfg["contact_speed"] if step.slow else 20)
            self.assertGreaterEqual(motion["move_elapsed_s"], 0)
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["rejected"])
        self.assertEqual(len(t.arm.moves), xy.TOTAL)
        self.assertFalse(any("局部逆解" in s.label for s in t.arm.moves))
        for update in report["updates"]:
            self.assertLessEqual(update["max_step_deg"], 25)
            self.assertLessEqual(update["max_from_origin_deg"], 35)
        self.assertTrue(report["xy_validation"]["validation"]["covered"])

    def test_probe_communication_failure_stops_before_eighth_view(self):
        t = self.t
        initial_check = t.arm.check

        def check(steps):
            if "局部逆解" in steps[0].label:
                raise RuntimeError("通信中断")
            return initial_check(steps)

        t.arm.check = check
        with patch("calibration.automatic.board", t.measure):
            with self.assertRaisesRegex(RuntimeError, "通信中断"):
                self.simulate()
        self.assertTrue(t.arm.stopped)
        self.assertEqual(len(t.arm.moves), 6)
        t.store.assert_not_called()

    def test_rendered_xy_and_holdout_isolation(self):
        t = self.t
        t.render_board()
        t.with_depth()
        self.simulate()
        r = t.report()
        self.assertEqual(r["status"], "passed")
        self.assertEqual(len(t.arm.moves), xy.TOTAL)
        self.assertEqual(len(list(t.path.glob("*/*.png"))), xy.TOTAL)
        self.assertEqual(r["source"], "simulation")
        with self.assertRaisesRegex(RuntimeError, "导出"):
            exchange.publish(t.store.call_args.kwargs, t.path / "results")
        self.assertLess(r["xy_validation"]["max_mm"], 0.3)
        self.assertEqual(sum(v["count"] for v in r["xy_validation"]["regions"]), 6 * 88)
        for part in ("train", "validation"):
            self.assertTrue(r["xy_validation"][part]["covered"])
        self.assertGreater(r["xy_validation"]["train"]["max_relative_deg"], 30)
        for step in t.arm.moves:
            self.assertLessEqual(distance(step.m, t.origin)[1], xy.ANGLE + 0.001)
            self.assertLessEqual(np.linalg.norm((step.m - t.origin)[:2, 3]), xy.RADIUS + 0.001)
            self.assertTrue(-60 <= step.m[2, 3] - t.origin[2, 3] <= 75)
        # 扰动全部留出图后走同一自适应求解器，入选组号和手眼必须不变。
        samples = [(np.asarray(v["T_base_flange"]), np.asarray(v["T_camera_board"]))
                   for v in r["views"]]
        pixels = np.asarray([v["corners_px"] for v in r["views"]])
        pixels[xy.TRAIN:, :, 0] += 8
        trained = xy.fit_training(samples[:xy.TRAIN], pixels[:xy.TRAIN], t.f.k, t.f.dist,
                                  dict(t.cfg, image_size=t.f.image.shape[1::-1]), adaptive=True)
        selection = trained.diagnostic["selection"]
        self.assertEqual(selection["selected_views"], r["xy_validation"]["fit_views"])
        np.testing.assert_allclose(trained.hand, r["T_flange_camera"], atol=1e-6)
        check = xy.audit(samples, pixels, trained.hand, r["camera_model"], t.cfg, selection=selection)
        self.assertFalse(check["passed"])

    def test_holdout_drift_is_not_replaced(self):
        t = self.t
        t.fail_at = xy.TRAIN
        with patch("calibration.automatic.board", t.measure):
            with self.assertRaisesRegex(RuntimeError, "XY"):
                self.simulate()
        r = t.report()
        self.assertEqual(r["status"], "failed")
        self.assertGreater(r["xy_validation"]["max_mm"], xy.LIMIT)
        t.store.assert_not_called()

    def test_position_fit_and_independent_audit(self):
        t = self.t
        gradient = np.array([[-0.013, -0.003], [0.029, 0.002], [0.012, -0.007]])
        obj = grid_points(t.cfg["board"], 10)

        def measured(image, k, dist, cfg):
            cam = t.arm.m @ t.x
            cam[:2, 3] += (t.arm.m[:3, 3] - t.origin[:3, 3]) @ gradient
            m = np.linalg.inv(cam) @ t.fixed
            pixels = cv.projectPoints(obj, m[:3, :3], m[:3, 3], k, dist)[0]
            return solve_view(pixels, k, dist, cfg)

        with (
            patch("calibration.automatic.board", measured),
            patch.object(xy, "fit_training", wraps=xy.fit_training) as fit,
        ):
            self.simulate()
        fit.assert_called_once()
        self.assertEqual(len(fit.call_args.args[0]), xy.TRAIN)
        r = t.report()
        self.assertTrue(r["position_fit"]["active"])
        self.assertEqual(r["xy_validation"]["selection_method"], xy.ADAPTIVE_METHOD)
        self.assertEqual(
            [v["index"] for v in r["views"] if v["used_for_hand_fit"]],
            r["xy_validation"]["fit_views"],
        )
        self.assertTrue(all(not v["used_for_hand_fit"] for v in r["views"][25:]))
        self.assertEqual(len(r["position_fit"]["folds"]), 3)
        model = r["camera_model"]
        np.testing.assert_allclose(model["position_xy"]["gradient"], gradient, atol=0.002)
        self.assertLess(r["xy_validation"]["max_mm"], 0.08)
        samples = [
            (np.array(v["T_base_flange"]), np.array(v["T_camera_board"])) for v in r["views"]
        ]
        pixels = np.array([v["corners_px"] for v in r["views"]])
        hand = np.array(r["T_flange_camera"])
        stable = xy.fit_training(samples[:25], pixels[:25], t.f.k, t.f.dist, t.cfg, stabilize=True)
        self.assertTrue(stable.diagnostic["active"])
        self.assertLess(stable.diagnostic["fold_spread_mm"]["maximum"], 0.1)
        np.testing.assert_allclose(stable.field["gradient"], gradient, atol=0.002)
        audited = xy.audit(samples, pixels, hand, model, t.cfg)
        self.assertAlmostEqual(audited["max_mm"], r["xy_validation"]["max_mm"])
        pixels[-1, :, 0] += 10
        self.assertFalse(xy.audit(samples, pixels, hand, model, t.cfg)["passed"])
        with self.assertRaisesRegex(RuntimeError, "25"):
            xy.fit_training(samples, pixels, t.f.k, t.f.dist, t.cfg)

    def test_bounded_fit_corrects_projection_only_and_keeps_pixel_gate(self):
        t = self.t
        obj = grid_points(t.cfg["board"], 10)
        rng = np.random.default_rng(25)
        steps = rng.uniform(-1, 1, (xy.TRAIN, 6)) * [32, 52, 42, 14, 14, 10]
        steps[0] = 0
        steps[-1] = [0, 62, 50, 6, 5, 2]
        poses = np.array([t.origin @ pose(s) for s in steps])
        cams = poses @ t.x
        gradient = np.array([[0.0, 0.0], [0.051, 0.0], [0.022, 0.0]])
        cams[:, :2, 3] += (poses[:, :3, 3] - t.origin[:3, 3]) @ gradient
        views = np.linalg.inv(cams) @ t.fixed
        pixels = np.array(
            [
                cv.projectPoints(obj, m[:3, :3], m[:3, 3], t.f.k, t.f.dist)[0].reshape(-1, 2)
                for m in views
            ]
        )
        samples = list(zip(poses, views))
        fit = xy.fit_training(samples, pixels, t.f.k, t.f.dist, t.cfg)
        self.assertTrue(fit.diagnostic["active"])
        self.assertTrue(fit.diagnostic["refit"])
        self.assertGreater(fit.diagnostic["initial_peak_mm"], 4)
        self.assertLessEqual(fit.diagnostic["peak_mm"], 4)
        self.assertLessEqual(fit.diagnostic["slope"], 0.06)
        planner = xy.XYPlanner(t.origin)
        planner.pool = poses.copy()

        def predict():
            return adaptive.forecast(
                planner.pool, samples, pixels, t.cfg, t.f, planner=planner, trained=fit
            )

        prediction = predict()
        np.testing.assert_array_equal(prediction.pool, poses)
        self.assertLess(prediction.error, 2)
        expected = adaptive.project(
            fit.for_projection(poses), fit.hand, fit.board, adaptive.perimeter(t.cfg), t.f
        )
        np.testing.assert_allclose(prediction.outlines, expected)
        pixels[12, 5, 0] += 12
        with self.assertRaisesRegex(RuntimeError, "第 13 组.*8 px"):
            predict()

    def test_radial_distortion_off_axis(self):
        t = self.t
        obj = grid_points(t.cfg["board"], 10)

        def measured(image, k, dist, cfg):
            m = np.linalg.inv(t.arm.m @ t.x) @ t.fixed
            uv = cv.projectPoints(
                obj, m[:3, :3], m[:3, 3], k, np.array([0.074, 0.0, 0.0, 0.0, 0.0])
            )[0]
            return solve_view(uv, k, dist, cfg, max_rms=cfg.get("_capture_rms", 0.8))

        with patch("calibration.automatic.board", measured):
            self.simulate()
        r = t.report()
        self.assertTrue(r["camera_model"]["corrected"])
        self.assertAlmostEqual(r["camera_model"]["color_distortion"][0], 0.074, places=4)
        self.assertLess(r["metrics"]["reprojection_max_px"], 0.8)
        self.assertNotIn("_capture_rms", t.cfg)


class IndependentApps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.c = setup()
        self.robot = SimpleNamespace(m=pose([261, -81.3, 330, 180, 0, 180]))
        self.c["hand"] = pose([-88, 41, 26, 0, 0, -90]).tolist()
        self.c["camera_model"] = dict(serial="test", camera_matrix=K.tolist(),
            image_size=[640, 480], sdk_distortion=[0] * 5, color_distortion=[0] * 5)
        self.cam = SimpleNamespace(last=frame([]))
        m = self.c["camera_model"]
        m["training_views"] = xy.TRAIN
        c = dict(
            self.c,
            hand_err=0.9,
            train_err=0.9,
            test_err=0.8,
            hand_summary="fixture",
            grid_summary="fixture",
            hand_report=str(self.root / "20260101.yaml"),
        )
        # 构造临时文件用于独立检查导出、加载及校验逻辑。无硬件调用。
        report = dict(
            strategy="xy",
            source="device",
            status="passed",
            created="fixture",
            metrics=dict(return_max_mm=0.1),
            height_coverage=dict(complete=True),
            spatial_validation=dict(xy_passed=True),
            T_flange_camera=c["hand"],
            camera_model=m,
            xy_validation=dict(
                passed=True,
                train=dict(covered=True),
                validation=dict(covered=True),
                rows=[{}] * 6,
                max_mm=0.4,
            ),
        )
        Path(c["hand_report"]).write_text(yaml.safe_dump(report), encoding="utf8")
        self.settings = c
        self.path = exchange.publish(c, self.root / "results")

    def test_publish_rejects_collisions_and_cancel(self):
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            exchange.publish(self.settings, self.path.parent)
        with self.assertRaisesRegex(RuntimeError, "指定"):
            exchange.publish(self.settings, self.path.parent, pinned=self.path)
        with self.assertRaisesRegex(RuntimeError, "相同"):
            exchange.publish(self.settings, self.root)
        def cancel():
            raise RuntimeError("取消发布")
        fresh = self.root / "新 结果"
        with self.assertRaisesRegex(RuntimeError, "取消"):
            exchange.publish(self.settings, fresh, check=cancel)
        with patch.object(exchange, "load_result", side_effect=RuntimeError("读回错误")):
            with self.assertRaisesRegex(RuntimeError, "读回"):
                exchange.publish(self.settings, fresh)
        self.assertFalse(list(fresh.iterdir()))
        self.assertEqual(self.path.read_bytes(), original)

    def contact_config_file(self):
        cfg_file = self.root / "config.yaml"
        data = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
        data.update(contact=None, contact_flange_z=None, stack_z_offset=-1.4)
        data["paths"] = dict(xy_results="results", xy_reports="报告 A", logs="记录", calibration_file=None)
        cfg_file.write_text(yaml.safe_dump(data), encoding="utf8")
        return cfg_file

    def test_tuning_preserves_recorded_contact_on_reload(self):
        file = self.contact_config_file()
        cfg = load_config(file)
        robot = arm()
        station.record_z(robot, station.load_station(cfg, lambda _: None), cfg, file)
        saved = yaml.safe_load(file.read_text(encoding="utf8"))
        saved.update(tool_radius=35.0, stack_z_offset=-1.4)
        tuning = dict(speed=32, contact_speed=5, clearance=60, lift=18, suction_s=0.9, release_s=0.4)
        for changes in [{key: value} for key, value in tuning.items()] + [tuning]:
            with self.subTest(changes=changes):
                file.write_text(yaml.safe_dump({**saved, **changes}), encoding="utf8")
                before = file.read_bytes()
                ready = station.load_station(load_config(file), lambda _: None)
                self.assertEqual({k: ready[k] for k in changes}, changes)
                self.assertEqual(ready["contact"], saved["contact"])
                self.assertEqual(ready["contact_flange_z"], robot.m[2, 3])
                self.assertEqual(ready["stack_z_offset"], -1.4)
                self.assertEqual(ready["tool_radius"], 35.0)
                self.assertFalse(ready.get("station_changed"))
                self.assertEqual(file.read_bytes(), before)

    def test_paths_contact_and_identity(self):
        cfg_file = self.contact_config_file()
        cfg = load_config(cfg_file)
        self.assertEqual(station.selected_file(cfg), self.path)
        self.assertEqual(cfg["paths"]["xy_reports"], self.root / "报告 A")
        c = station.load_station(cfg, lambda line: None)
        self.assertIsNone(c["contact_flange_z"])
        m = pose([100, 0, 98.5, 180, 0, 0])
        from unittest.mock import Mock
        robot = Mock()
        robot.output.return_value = False
        robot.current.return_value = m
        robot.guard.return_value = SimpleNamespace(flange=m, joints=np.zeros(6))
        before = cfg_file.read_bytes()
        with patch("utils.os.replace", side_effect=OSError("拒绝写入")):
            with self.assertRaises(OSError):
                station.record_z(robot, c, cfg, cfg_file)
        self.assertEqual(cfg_file.read_bytes(), before)
        self.assertIsNone(c["contact_flange_z"])
        station.record_z(robot, c, cfg, cfg_file)
        robot.move.assert_not_called()
        robot.queued.assert_not_called()
        cfg = load_config(cfg_file)
        self.assertEqual(cfg["stack_z_offset"], 0)
        self.assertEqual(cfg["contact_flange_z"], 98.5)
        cfg.update(tool_radius=46, stack_z_offset=0.2)
        cfg["paths"]["calibration_file"] = self.path
        restored = station.load_station(cfg, lambda line: None)
        self.assertEqual(restored["contact_flange_z"], 98.5)
        self.assertEqual(restored["tool_radius"], 46)
        self.assertEqual(restored["stack_z_offset"], 0.2)
        other_compression = 0.0 if cfg["station"]["compression"] else 1.0
        for key, value in (("ip", "other"), ("dashboard", cfg["dashboard"] + 1),
                           ("feedback", cfg["feedback"] + 1), ("output", 2), ("active", 1 - cfg["active"]),
                           ("station", dict(cfg["station"], compression=other_compression)),
                           ("contact", dict(cfg["contact"], contact_joints=[1] * 6))):
            with self.subTest(key=key):
                changed = station.load_station({**cfg, key: value}, lambda _: None)
                self.assertTrue(changed["station_changed"])
                self.assertIsNone(changed["contact_flange_z"])
                self.assertEqual(changed["tool_radius"], 0)
                self.assertEqual(changed["stack_z_offset"], 0)
        with self.assertRaisesRegex(RuntimeError, "接触 Z 与原姿态不一致"):
            station.load_station(dict(cfg, contact_flange_z=99.0), lambda _: None)
        second = self.path.with_name("20260102.yaml")
        data = yaml.safe_load(self.path.read_text(encoding="utf8"))["data"]
        data["id"] = second.stem
        params = data["parameters"]
        params["hand"][0][3] += 0.1
        second.write_text(yaml.safe_dump(dict(data=data, sha256=exchange.digest(data))), encoding="utf8")
        before = cfg_file.read_bytes()
        for pinned in (None, second):
            switched = dict(cfg, paths=dict(cfg["paths"], calibration_file=pinned))
            ready = station.load_station(switched, lambda line: None)
            self.assertEqual(ready["hand"], params["hand"])
            self.assertEqual(ready["contact_flange_z"], 98.5)
            self.assertEqual(ready["tool_radius"], 46)
            self.assertEqual(ready["stack_z_offset"], 0.2)
        self.assertEqual(cfg_file.read_bytes(), before)
        params["serial"] = params["camera_model"]["serial"] = "other"
        second.write_text(yaml.safe_dump(dict(data=data, sha256=exchange.digest(data))), encoding="utf8")
        self.assertIsNone(station.load_station(switched, lambda line: None)["contact_flange_z"])
        for key, value in (("stack_z_offset", -2.1), ("stack_z_offset", 0.15),
                           ("tool_radius", 501), ("tool_radius", -1), ("compression", None)):
            bad = dict(cfg, **{key: value}) if key != "compression" else dict(
                cfg, station=dict(cfg["station"], compression=None))
            with self.assertRaises(RuntimeError):
                station.load_station(bad, lambda line: None)

    def test_latest_does_not_skip_broken_and_pin_never_falls_back(self):
        newer = self.path.with_name("20261231.yaml")
        newer.write_text("broken", encoding="utf8")
        os.utime(newer, (100, 100))
        cfg = load_config()
        cfg["paths"].update(xy_results=self.path.parent, calibration_file=None)
        self.assertEqual(station.selected_file(cfg), newer)
        with self.assertRaises(RuntimeError):
            station.load_station(cfg, lambda line: None)
        cfg["paths"]["calibration_file"] = self.path
        station.load_station(cfg, lambda line: None)
        cfg["paths"]["calibration_file"] = self.root / "missing.yaml"
        with self.assertRaises(RuntimeError):
            station.load_station(cfg, lambda line: None)

    def test_invalid_output_locations(self):
        file = self.root / "config.yaml"
        data = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
        data["paths"]["xy_results"] = "results"
        for key, value in (("xy_reports", "./results"), ("logs", "../outside"),
                           ("calibration_file", "  ")):
            bad = dict(data, paths=dict(data["paths"], **{key: value}))
            file.write_text(yaml.safe_dump(bad), encoding="utf8")
            with self.assertRaises(RuntimeError):
                load_config(file)

    def test_tool_only_requests_adaptive_and_reports_post_commit_error(self):
        import threading
        from unittest.mock import Mock
        from PyQt5.QtWidgets import QMessageBox
        from PyQt5.QtTest import QSignalSpy
        from tool.auto_calibration import Calibrator

        cfg = load_config()
        cfg["paths"].update(xy_reports=self.root, xy_results=self.root / "合格 结果",
                            calibration_file=self.path)
        win = Calibrator(cfg)
        self.addCleanup(win.close)
        win.timer.stop()
        self.assertFalse(hasattr(win, "route"))
        self.assertIn("试采", win.preview_button.text())
        win.robot = Mock(abort=threading.Event(), active=False)
        win.camera = Mock()
        def capture(*args, **options):
            if not options["preview"]:
                args[5](**self.settings)
        original = exchange.load_result
        def check(path):
            if path.suffix == ".yaml":
                raise RuntimeError("提交后显示失败")
            return original(path)
        with patch("tool.auto_calibration.automatic", side_effect=capture) as auto, \
             patch.object(exchange, "load_result", side_effect=check), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            for preview in (True, False):
                done = QSignalSpy(win.finished)
                win.start(preview)
                self.assertTrue(done or done.wait(5000))
                self.app.processEvents()
                kw = auto.call_args.kwargs
                self.assertTrue(kw["wide"])
                self.assertFalse(kw["xy_fixed"] or kw["xy_route_id"])
                self.assertEqual(kw["directory"], self.root)
                self.assertEqual(kw["xy_speed"], cfg["xy_travel_speed"])
                if preview:
                    self.assertIsNone(win.published)
                    self.assertFalse(cfg["paths"]["xy_results"].exists())
        self.assertIn("文件已发布", win.result.text())
        self.assertIn("提交后显示失败", win.result.text())
        self.assertEqual(exchange.latest(cfg["paths"]["xy_results"]), win.published)
        self.assertEqual(station.selected_file(cfg), self.path)
        exchange.load_result(win.published)

    def test_file_validation(self):
        self.assertEqual(exchange.latest(self.path.parent), self.path)
        params, info = exchange.load_result(self.path, self.cam.last)
        self.assertTrue(info["check"]["passed"])
        self.assertNotIn("checked", params)
        self.cam.last.serial = "other"
        with self.assertRaisesRegex(RuntimeError, "序列号"):
            exchange.load_result(self.path, self.cam.last)
        self.path.write_text(
            self.path.read_text("utf8").replace("max_mm: 0.4", "max_mm: 0.1"), "utf8"
        )
        with self.assertRaisesRegex(RuntimeError, "校验"):
            exchange.load_result(self.path)

    def test_adaptive_export_pose_correction_and_limits(self):
        c, data = exchange.load_result(self.path)
        field = dict(
            origin_mm=[0, 0, 0],
            origin_rotation=np.eye(3).tolist(),
            gradient=np.zeros((3, 2)).tolist(),
            tilt_gradient=[[0.1, 0], [0, 0.1]],
        )
        m = c["camera_model"]
        m["position_xy"] = field
        data["check"].update(selection_method=xy.ADAPTIVE_METHOD, fit_views=list(range(2, 26)))
        with self.assertRaisesRegex(RuntimeError, "版本"):
            exchange.validate(data)
        source = self.root / "20260101.yaml"
        report = yaml.safe_load(source.read_text(encoding="utf8"))
        report.update(camera_model=m, xy_validation=data["check"])
        source.write_text(yaml.safe_dump(report), encoding="utf8")
        path = exchange.publish(dict(c, hand_report=str(source)), self.root / "v3")
        params, info = exchange.load_result(path, self.cam.last)
        self.assertEqual(info["format"], "dobot-xy-v3")
        g = pose([0, 0, 40, 10, 0, 0])
        delta, limited = position_offset(g[:3, 3], params["camera_model"], flange=g)
        np.testing.assert_allclose(delta, [0.5, 0], atol=1e-9)
        self.assertFalse(limited)
        g[2, 3] = 0
        np.testing.assert_allclose(position_offset(g[:3, 3], m, flange=g)[0], 0)
        g = pose([0, 0, 70, 20, 0, 0])
        delta, limited = position_offset(g[:3, 3], m, flange=g)
        self.assertTrue(limited)
        np.testing.assert_allclose(delta, [1, 0])
        info["parameters"]["camera_model"]["position_xy"]["tilt_gradient"][0][0] = 0.5
        with self.assertRaisesRegex(RuntimeError, "倾角"):
            exchange.validate(info)

    def test_position_file_and_bounded_projection(self):
        c, data = exchange.load_result(self.path)
        m = c["camera_model"]
        flange = self.robot.m.copy()
        origin = flange[:3, 3] - [0, 25, 0]
        m["position_xy"] = dict(origin_mm=origin.tolist(), gradient=[[0, 0], [0.04, 0], [0, 0]])
        with self.assertRaisesRegex(RuntimeError, "版本"):
            exchange.validate(data)
        data["format"] = "dobot-xy-v2"
        exchange.validate(data)
        source = self.root / "20260101.yaml"
        report = yaml.safe_load(source.read_text(encoding="utf8"))
        report["camera_model"] = m
        source.write_text(yaml.safe_dump(report), encoding="utf8")
        path = exchange.publish(dict(c, hand_report=str(source)), self.root / "v2")
        reloaded, info = exchange.load_result(path, self.cam.last)
        self.assertEqual(info["format"], "dobot-xy-v2")
        self.assertEqual(reloaded["camera_model"], m)
        expected = flange @ c["hand"]
        expected[0, 3] += 1
        np.testing.assert_allclose(camera_pose(flange, c), expected)
        np.testing.assert_array_equal(flange, self.robot.m)
        offset, limited = position_offset(origin + [0, 300, 0], m)
        self.assertTrue(limited)
        self.assertLessEqual(np.linalg.norm(offset), 4)
        m["position_xy"]["gradient"][1][0] = 0.5
        with self.assertRaisesRegex(RuntimeError, "位置修正"):
            exchange.validate(data)

