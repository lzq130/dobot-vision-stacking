"""走实际的 Robot.check 代码，使用模拟控制端应答，不建立 TCP 连接。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from calibration.adaptive import Planner, project, perimeter, select, Forecast
from robot.dobot_api import parse, ControllerError
from robot.robot_controller import Robot
from vision.coordinate import pose, distance


class TestPreflight(unittest.TestCase):
    def setUp(self):
        self.origin = pose([300, 20, 360, 175, 3, -32])
        self.planner = Planner(self.origin)
        self.robot = Robot.__new__(Robot)
        self.robot.guard = lambda idle: SimpleNamespace(queued=False, joints=np.zeros(6))
        self.robot.current = lambda: self.origin
        self.robot.api = Mock()
        self.n = 0
        self.robot.api.call.side_effect = self.reply
        self.ik = lambda n: [0] * 6
        self.line = lambda n: [0]
        self.messages = []

    def reply(self, command):
        if command.startswith("InverseKin("):
            self.assertIn("useJointNear=1,jointNear={", command)
            self.n += 1
            return self.ik(self.n)
        self.assertTrue(command.startswith("CheckOddMovL("), command)
        return self.line(self.n)

    def plan(self):
        return self.planner.plan(self.robot, [self.origin], self.messages.append)

    def test_rejected_ik_and_singular_path_replaced(self):
        self.ik = lambda n: parse("-1,{},InverseKin();", "InverseKin()") if n == 2 else [0] * 6
        self.line = lambda n: [26] if n == 4 else [0]
        route = self.plan()
        self.assertEqual(len(self.planner.rejected), 2)
        self.assertTrue(set(self.planner.rejected).isdisjoint({j for j, _ in route}))
        self.assertEqual(len(route), 20)
        self.assertIsNone(route[-1][0])

    def test_jump_or_bad_return_replaces_offending_target(self):
        self.ik = lambda n: [26 if n == 1 else (2 if n == 40 else 0)] + [0] * 5
        self.plan()
        self.assertIn("关节变化过大", self.messages[0])
        self.assertIn("回程", self.messages[1])
        self.assertEqual(len(self.planner.rejected), 2)

    def test_reverse_rechecked_against_last_sample_not_origin(self):
        self.ik = lambda n: [0 if n == 20 else n] * 6
        route = self.plan()
        last = route[1][1][0].m.copy()
        last[0, 3] += 0.1
        failed = route[2][1]
        self.robot.current = lambda: failed[0].m
        self.robot.guard = lambda idle: SimpleNamespace(queued=False, joints=failed[2])
        self.ik = lambda n: [2.05] * 6
        self.robot.api.call.reset_mock()
        step, start, end = self.planner.retreat(self.robot, failed, last, np.full(6, 2.05), 3)
        calls = self.robot.api.call.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].args[0].startswith("InverseKin("))
        self.assertTrue(calls[1].args[0].startswith("CheckOddMovL("))
        self.assertTrue(step.slow and step.kind == "L")
        np.testing.assert_allclose(step.m, last)
        np.testing.assert_allclose(start, failed[2])
        np.testing.assert_allclose(end, 2.05)
        np.testing.assert_allclose(self.planner.q0, np.zeros(6))

    def test_fatal_errors_are_not_retried(self):
        for code in (-1, 29, 999):
            self.line = lambda n: [code]
            with self.assertRaisesRegex(RuntimeError, "未能完成路径检查"):
                self.plan()
        for code in (-2, -3, -4, -10000):
            self.ik = lambda n: parse(f"{code},{{}},InverseKin();", "InverseKin()")
            with self.assertRaises(ControllerError):
                self.plan()
        self.ik = lambda n: []
        with self.assertRaisesRegex(RuntimeError, "逆解坐标无效"):
            self.plan()
        self.assertFalse(self.planner.rejected)

    def test_no_reachable_candidate(self):
        self.line = lambda n: [17]
        with self.assertRaisesRegex(RuntimeError, "请换起点|没有满足|初始采样"):
            self.plan()
        self.assertLessEqual(self.n, 24)

    def test_replan_preserves_initial_joint_reference(self):
        self.plan()
        self.robot.guard = lambda idle: SimpleNamespace(queued=False, joints=np.full(6, 23.0))
        self.ik = lambda n: [36] * 6
        with self.assertRaises(RuntimeError):
            self.plan()
        self.assertIn("关节变化过大", self.messages[0])
        np.testing.assert_allclose(self.planner.q0, np.zeros(6))

    def test_pool_in_envelope_and_small_seed(self):
        pool = self.planner.pool
        self.assertTrue(
            np.all(np.linalg.norm(pool[:, :2, 3] - self.origin[:2, 3], axis=1) <= 18 + 1e-8)
        )
        self.assertTrue(
            np.all((pool[:, 2, 3] >= self.origin[2, 3]) & (pool[:, 2, 3] <= self.origin[2, 3] + 18))
        )
        self.assertLess(max(distance(self.origin, p)[1] for p in pool), 11)
        route = self.plan()
        self.assertLess(max(distance(self.origin, s.m)[1] for _, (s, _, _) in route[:6]), 4.5)

    def test_behind_camera_and_no_visible_alternative(self):
        frame = SimpleNamespace(k=np.eye(3), dist=np.zeros(5))
        p = project(
            [np.eye(4)],
            np.eye(4),
            pose([0, 0, -1, 0, 0, 0]),
            perimeter(dict(board=[11, 8], square_mm=10)),
            frame,
        )
        self.assertTrue(np.isnan(p).all())
        pool = self.planner.pool
        with self.assertRaisesRegex(RuntimeError, "视野"):
            select(
                pool, self.origin, [self.origin], [], Forecast(np.zeros(len(pool)), None, 30, 1, "")
            )
