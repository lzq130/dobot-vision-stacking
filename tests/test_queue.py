"""用离线 1440 字节反馈包和模拟 29999 控制连接测试队列边界。"""

import struct
import threading
import time
import unittest
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from robot.feedback import Feedback, decode
from robot.robot_controller import Robot
from auto_stack import StackTask


def raw_packet(mode=5, command=12, queued=False, pause=False, running=False):
    data = bytearray(1440)
    struct.pack_into("<H", data, 0, 1440)
    struct.pack_into("<Q", data, 48, 0x0123456789ABCDEF)
    struct.pack_into("<Q", data, 1112, command)
    data[24], data[1031], data[1026] = mode, 150, 1
    data[1014], data[1015], data[1028] = queued, pause, running
    return bytes(data)


def packet(*args, **kwargs):
    return decode(raw_packet(*args, **kwargs))


class QueueBoundary(unittest.TestCase):
    def setUp(self):
        with patch("robot.robot_controller.Feedback") as feedback:
            self.robot = Robot(dict(ip="simulated", dashboard=29999, feedback=30004))
        self.fb = feedback.return_value
        self.robot.active = True
        self.fb.latest = packet()
        self.conflict = packet(7, queued=True, pause=True, running=True)
        self.robot.pending_command = 12
        self.fb.state.return_value = self.conflict
        network = patch("socket.create_connection")
        self.connect = network.start()
        self.addCleanup(network.stop)
        self.sock = self.connect.return_value
        self.addCleanup(self.robot.close)

    def test_fragmented_packets_are_recorded_in_order(self):
        first = raw_packet(mode=7, queued=True, running=True)
        self.sock.__enter__.return_value.recv.side_effect = [
            first[:30],
            first[30:],
            raw_packet(mode=10),
            raw_packet(),
            b"",
        ]
        fb = Feedback(dict(ip="simulated", feedback=30004))
        fb.thread.join(2)
        self.assertFalse(fb.thread.is_alive())
        self.assertEqual([s.mode for s in fb.recent], [7, 10, 5])
        self.assertTrue(fb.recent[0].running)
        self.assertIn("反馈端口断开", fb.error)
        with self.assertRaisesRegex(RuntimeError, "断开"):
            fb.state()

    def test_end_transition_in_queued(self):
        self.robot.pending_command = None
        self.sock.recv.return_value = b"0,{12},MovL();"
        self.fb.state.return_value = replace(packet(command=11), stamp=self.conflict.stamp - 0.008)
        self.fb.after.side_effect = [
            self.conflict,
            replace(packet(pause=True), stamp=self.conflict.stamp + 0.008),
        ]
        with patch("robot.robot_controller.time.perf_counter", return_value=self.conflict.stamp):
            self.robot.queued("MovL()")
        self.assertIn(12, self.robot.transitions)
        self.assertIsNone(self.robot.pending_command)
        self.sock.sendall.assert_called_once_with(b"MovL()")

    def test_pause_between_send_and_response_cannot_be_hidden_by_idle(self):
        self.robot.pending_command = None
        self.sock.recv.return_value = b"0,{12},MovL();"
        before = packet(command=11)
        fb = Feedback.__new__(Feedback)
        fb.error = ""
        fb.changed = threading.Condition()
        fb.recent = deque([before, packet(10), packet()])
        self.fb.state.return_value = before
        self.fb.after.side_effect = fb.after
        with self.assertRaisesRegex(RuntimeError, "RobotMode=10"):
            self.robot.queued("MovL()")
        self.assertIsNone(self.robot.pending_command)
        fb.recent.popleft()
        with self.assertRaisesRegex(RuntimeError, "覆盖"):
            fb.after(before.stamp, 0.01, ordered=True)

    def test_queue_clears_before_idle_mode(self):
        # 362 号反馈中下一帧间隔 9.1 ms，仍处于模式 7。其后的空闲帧在此模拟。
        self.robot.pending_command = None
        self.sock.recv.return_value = b"0,{362},MovL();"
        t = self.conflict.stamp
        before = replace(packet(command=361), stamp=t - 0.009)
        moving = replace(packet(7, 362, True), stamp=t - 0.0082)
        first = replace(packet(7, 362, True, True), stamp=t)
        lag = replace(packet(7, 362, False, True), stamp=t + 0.0091)
        end = replace(packet(5, 362, False, True), stamp=t + 0.017)
        fb = Feedback.__new__(Feedback)
        fb.error = ""
        fb.changed = threading.Condition()
        fb.recent = deque([before, moving, first, lag, end])
        self.fb.state.return_value = before
        self.fb.after.side_effect = fb.after
        with patch("robot.robot_controller.time.perf_counter", return_value=t):
            self.robot.queued("MovL()")
        self.assertEqual(
            self.robot.transitions[362], " → ".join(p.summary() for p in (first, lag, end))
        )
        self.assertIsNone(self.robot.pending_command)
        self.sock.sendall.assert_called_once_with(b"MovL()")

    def test_lag_must_not_hide_fault_pause_or_queue_restart(self):
        first = replace(self.conflict, running=False)
        t = first.stamp
        lag = replace(packet(7, pause=True), stamp=t + 0.0091)
        end = replace(packet(), stamp=t + 0.024)
        for invalid in (
            packet(10),
            packet(11),
            packet(6),
            packet(7, queued=True),
            packet(7, running=True),
            packet(command=13),
            replace(lag, collision=True),
            replace(lag, zero=False),
            replace(lag, enabled=False),
            replace(lag, fault=True),
        ):
            with (
                self.subTest(invalid=invalid),
                patch("robot.robot_controller.time.perf_counter", return_value=t),
            ):
                self.fb.after.side_effect = [lag, replace(invalid, stamp=t + 0.017), end]
                with self.assertRaises(RuntimeError):
                    self.robot._validate(first)
        self.assertFalse(self.robot.transitions)
        self.connect.assert_not_called()

    def test_queue_lag_shares_original_deadline_and_respects_cancellation(self):
        first = replace(self.conflict, running=False)
        t = first.stamp
        lag = replace(packet(7, pause=True), stamp=t + 0.0091)
        with patch("robot.robot_controller.time.perf_counter", return_value=t):
            self.fb.after.side_effect = [
                lag,
                replace(lag, stamp=t + 0.025),
                replace(packet(), stamp=t + 0.033),
            ]
            with self.assertRaises(RuntimeError):
                self.robot._validate(first)
            self.fb.after.side_effect = [lag, RuntimeError("等待下一帧反馈超时")]
            with self.assertRaisesRegex(RuntimeError, "超时"):
                self.robot._validate(first)

            def cancel(*args, **kwargs):
                self.robot.abort.set()
                return lag

            self.fb.after.side_effect = cancel
            with self.assertRaisesRegex(RuntimeError, "任务已停止"):
                self.robot._validate(first)
        self.assertFalse(self.robot.transitions)
        self.connect.assert_not_called()

    def test_explicit_pause_collision_or_unknown_command_do_not_wait(self):
        for state in (
            packet(10),
            packet(11),
            replace(self.conflict, fault=True),
            replace(self.conflict, command=13),
        ):
            self.fb.state.return_value = state
            with self.assertRaisesRegex(RuntimeError, "RobotMode="):
                self.robot.guard()
        self.fb.after.assert_not_called()
        self.connect.assert_not_called()

    def test_conflict_fails_closed(self):
        for state in (
            self.conflict,
            packet(10),
            packet(7, queued=True),
            packet(running=True),
            packet(command=13),
            replace(packet(), enabled=False),
            replace(packet(), fault=True),
        ):
            with self.subTest(state=state):
                self.fb.after.return_value = replace(state, stamp=self.conflict.stamp + 0.008)
                with self.assertRaises(RuntimeError):
                    self.robot.guard()
        for dt in (0, 0.05):
            self.fb.after.return_value = replace(packet(), stamp=self.conflict.stamp + dt)
            with self.assertRaises(RuntimeError):
                self.robot.guard()
        self.fb.after.side_effect = RuntimeError("反馈断开")
        with self.assertRaisesRegex(RuntimeError, "反馈断开"):
            self.robot.guard()
        self.connect.assert_not_called()

    def test_read_immediate_successor_not_latest(self):
        fb = Feedback.__new__(Feedback)
        fb.error = ""
        fb.changed = threading.Condition()
        fb.recent = deque([self.conflict, packet(10), packet()])
        self.assertEqual(fb.after(self.conflict.stamp, 0.01).mode, 10)
        with self.assertRaisesRegex(RuntimeError, "超时"):
            fb.after(time.perf_counter(), 0.001)

    def test_repeated_conflict_in_feedback_history(self):
        fb = Feedback.__new__(Feedback)
        fb.error = ""
        fb.changed = threading.Condition()
        end = packet()
        fb.recent = deque(
            [replace(self.conflict, stamp=self.conflict.stamp - 0.008), self.conflict, end]
        )
        with self.assertRaisesRegex(RuntimeError, "连续冲突"):
            fb.after(self.conflict.stamp, 0.01, adjacent=True)
        fb.recent[0] = replace(fb.recent[0], paused_flag=False)
        self.assertIs(fb.after(self.conflict.stamp, 0.01, adjacent=True), end)
        self.assertEqual(fb.trace()[-1]["offset_ms"], 0)
        self.assertIn("PauseCmdFlag=1", fb.trace()[1]["state"])

    def test_cancel_before_send_preserves_connection_for_stop(self):
        self.sock.recv.return_value = b"0,{},Stop();"
        self.fb.after.side_effect = lambda stamp, timeout: packet()
        self.robot.abort.set()
        with self.assertRaises(RuntimeError):
            self.robot.api.call("MovL()", self.robot.guard)
        self.robot.stop("停止")
        self.connect.assert_called_once()
        self.sock.sendall.assert_called_once_with(b"Stop()")

    def test_stop_uses_existing_connection_and_checks_feedback(self):
        self.sock.recv.side_effect = [b"0,{5},RobotMode();", b"0,{},Stop();"]
        self.robot.api.call("RobotMode()")
        self.fb.after.side_effect = lambda stamp, timeout: packet()
        self.robot.stop("队列暂停")
        self.robot.stop("重复停止")
        self.connect.assert_called_once()
        self.assertEqual(self.sock.sendall.call_args_list, [call(b"RobotMode()"), call(b"Stop()")])
        self.assertTrue(self.robot.stop_result["idle_feedback"])
        self.assertTrue(self.robot.abort.is_set())
        with self.assertRaises(RuntimeError):
            self.robot.guard()

    def test_stop_socket_loss_keeps_lock(self):
        self.sock.recv.return_value = b""
        self.robot.stop("停止")
        self.assertFalse(self.robot.stop_result["acknowledged"])
        self.assertIn("实体急停", self.robot.fault)
        self.sock.sendall.assert_called_once_with(b"Stop()")
        self.fb.after.assert_not_called()

    def test_stop_ack_does_not_accept_old_or_late_feedback(self):
        self.sock.recv.return_value = b"0,{},Stop();"
        self.fb.after.side_effect = lambda stamp, timeout: replace(packet(), stamp=stamp + 1.1)
        self.robot.stop("停止")
        self.assertTrue(self.robot.stop_result["acknowledged"])
        self.assertFalse(self.robot.stop_result["idle_feedback"])
        self.assertIn("停止未确认", self.robot.fault)
        self.assertTrue(self.robot.abort.is_set())

    def test_repeat_launch_after_fault(self):
        self.robot.abort.set()
        self.robot.fault = "队列暂停"
        win = SimpleNamespace(robot=self.robot, camera=Mock(), log=Mock(), run=Mock(),
                              pending_z=False, busy=False, stopping=None)
        StackTask.command(win, "s")
        self.assertIn("按 r 重连", win.log.call_args.args[0])
        win.run.assert_not_called()
        self.connect.assert_not_called()
