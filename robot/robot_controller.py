import time
import threading
import numpy as np
from .dobot_api import ControllerError, Dashboard, values
from .feedback import Feedback
from vision.coordinate import require, vector, pose, distance


class PathRejected(RuntimeError):
    """只表示该预检段未通过。运动、通信、报警及检查本身失败不使用此异常。"""

    def __init__(self, step, reason):
        self.step = step
        super().__init__(f"{step.label} {reason}")


# 本地 TCP/IP V4.6.6 第 149、151 页。-1 表示未能检查，29 表示参数错误。
PATH_ERRORS = {16: "肩部奇异", 17: "点位不可达", 18: "关节限位", 26: "腕部奇异", 27: "肘部奇异"}


def _check_segment(api, step, prev, target):
    args = f"joint={{{values(prev)}}},joint={{{values(target)}}}"
    opt = "a=5,v=5,cp=0" if step.kind == "J" else "user=0,tool=0,a=5,v=5,cp=0"
    ans = api.call(f"CheckOddMov{step.kind}({args},{opt})")
    if len(ans) == 1 and ans[0] in PATH_ERRORS:
        raise PathRejected(step, f"不可达或接近奇异位 {ans} {PATH_ERRORS[ans[0]]}")
    require(ans == [0], f"{step.label} 控制器未能完成路径检查 {ans}")


class Robot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.api = Dashboard(cfg)
        self.fb = Feedback(cfg)
        self.abort = threading.Event()
        self.watch = None
        self.active = False
        self.stop_lock = threading.Lock()
        self.fault = ""
        self.pending_command = None
        self.stop_result = {}
        self.transitions = {}
        self.fb.ready.wait(3)
        try:
            self.fb.state()
        except Exception:
            self.close()
            raise

    def close(self):
        self.fb.close()
        self.api.close()

    def guard(self, idle=False):
        require(not self.abort.is_set(), self.fault or "任务已停止，请检查并重连")
        return self._validate(self.fb.state(), idle)

    def _validate(self, s, idle=False):
        require(not self.abort.is_set(), self.fault or "任务已停止，请检查并重连")
        self._check_state(s)
        if s.paused_flag and s.queued:
            s = self._confirm_queue_end(s, idle)
        require(s.mode in ((5,) if idle else (5, 7)), f"机械臂模式 {s.mode}，需已使能且空闲")
        if idle:
            require(not s.queued and not s.running, f"机械臂仍在运行或队列非空。{s.summary()}")
        if self.watch:
            self.watch()
        return s

    def _confirm_queue_end(self, first, idle):
        """指令收尾时队列清空可能早于模式回到 5。只读逐帧复核，共用一个截止时间。"""
        cmd = getattr(self, "pending_command", None)
        why = f"队列暂停标志与运行标志同时置位，请现场确认。{first.summary()} 期望ID={cmd}"
        require(not idle and first.mode in (5, 7) and cmd == first.command, why)
        deadline = first.stamp + 0.032
        prev = first
        trace = [first.summary()]
        while True:
            require(not self.abort.is_set(), self.fault or "任务已停止")
            remaining = deadline - time.perf_counter()
            require(remaining > 0, f"{why}。队列收尾复核超时。末帧 {prev.summary()}")
            try:
                if prev is first:
                    frame = self.fb.after(prev.stamp, remaining, adjacent=True)
                else:
                    frame = self.fb.after(prev.stamp, remaining, ordered=True)
            except Exception as exc:
                raise RuntimeError(f"{why}。复核失败 {exc}。末帧 {prev.summary()}") from exc
            require(not self.abort.is_set(), self.fault or "任务已停止")
            self._check_state(frame)
            # 首个冲突之后不允许再有任何排队或运行标志。模式 7 本身不代表完成。
            require(
                prev.stamp < frame.stamp <= deadline
                and time.perf_counter() <= deadline
                and frame.command == cmd
                and not frame.queued
                and not frame.running
                and (frame.mode == 5 or (first.mode == frame.mode == 7 and not first.running)),
                f"{why}。复核帧 {frame.summary()}",
            )
            trace.append(frame.summary())
            if frame.mode == 5:
                self.transitions[cmd] = " → ".join(trace)
                return frame
            prev = frame

    @staticmethod
    def _check_state(s):
        if s.mode == 10:
            raise RuntimeError(f"控制器报告队列暂停，请现场确认。{s.summary()}")
        if s.fault or s.collision or not s.zero or not s.enabled or s.mode in (9, 11):
            raise RuntimeError(f"报警、碰撞、未使能或坐标系非零。{s.summary()}")

    def start(self, watch=None):
        self.watch = watch
        try:
            require(not self.guard(True).queued, "已有队列正在执行")
            require(self.api.call("RobotMode()") == [5], "控制器未就绪")
        except Exception:
            self.watch = None
            raise
        self.active = True
        self.transitions.clear()

        def monitor():
            try:
                while self.active and not self.abort.wait(0.03):
                    if self.active:
                        self.guard()
            except Exception as e:
                self.stop(str(e))

        self.monitor = threading.Thread(target=monitor, daemon=True)
        self.monitor.start()

    def finish(self):
        self.active = False
        if hasattr(self, "monitor"):
            self.monitor.join(2)
        self.watch = None

    def stop(self, reason="已按停止"):
        with self.stop_lock:
            if self.fault:
                return
            self._stop(reason)

    def _stop(self, reason):
        self.fault = reason
        self.abort.set()
        self.stop_result = dict(requested=self.active, acknowledged=False, idle_feedback=False)
        try:
            state = self.fb.latest
            if state is not None:
                self.stop_result["before"] = state.summary()
            self.stop_result["feedback_trace"] = self.fb.trace()
        except Exception as exc:
            self.stop_result["trace_error"] = str(exc)
        if self.active:
            try:
                # 29999 是单客户端端口。复用已有锁和连接，禁止另开并发连接争用控制权。
                self.api.call("Stop()")
                self.stop_result["acknowledged"] = True
                # Stop 的回包只代表已接受。另看应答之后的空闲反馈，不自动解除锁定。
                stamp = time.perf_counter()
                deadline = stamp + 1.0
                while time.perf_counter() < deadline:
                    s = self.fb.after(stamp, max(0, deadline - time.perf_counter()))
                    require(stamp < s.stamp <= deadline, "未在规定时间内收到新的停止反馈")
                    stamp = s.stamp
                    self.stop_result["after"] = s.summary()
                    if s.mode in (4, 5) and not (s.queued or s.running or s.fault):
                        self.stop_result["idle_feedback"] = True
                        self.fault += "。Stop 已应答，反馈为空闲或未使能。请现场确认并重连"
                        return
                raise RuntimeError("未收到空闲反馈")
            except Exception as e:
                self.stop_result["error"] = str(e)
                stage = (
                    "已应答，未确认空闲" if self.stop_result["acknowledged"] else "未收到成功应答"
                )
                self.fault += f"。Stop {stage}，停止未确认，请使用实体急停！{e}"

    def delay(self, sec):
        self.abort.wait(sec)
        self.guard(True)

    def current(self):
        p = self.api.call("GetPose(user=0,tool=0)")
        require(len(p) == 6, "法兰坐标应答无效")
        s = self.fb.state()
        d, a = distance(pose(p), s.flange)
        require(s.zero and d < 1 and a < 0.5, "反馈与 GetPose 不一致，请检查坐标系和静止状态")
        return pose(p)

    def output(self):
        ans = self.api.call(f"GetToolDO({self.cfg['output']})")
        require(ans in ([0], [1]), "无法读取吸盘输出")
        return ans[0] == self.cfg["active"]

    def queued(self, cmd, timeout=35):
        require(self.active, "未启动控制任务")
        before = self.guard(True)
        (q,) = self.api.call(cmd, lambda: self.guard(True))
        require(isinstance(q, int) and q != before.command, "无效队列编号")
        self.pending_command = q
        try:
            start = time.perf_counter()
            s = before
            while time.perf_counter() - start < timeout:
                # 顺序检查发指令以来的每个反馈包，包括等待 29999 应答期间收到的暂停。
                s = self._validate(self.fb.after(s.stamp, 0.30, ordered=True))
                if (
                    s.stamp > start
                    and s.command == q
                    and s.mode == 5
                    and not s.queued
                    and not s.running
                ):
                    return
            raise RuntimeError(f"{cmd.split('(')[0]} 执行超时，期望ID={q}。{s.summary()}")
        finally:
            self.pending_command = None

    def check(self, path):
        """预检全部轨迹，逐段保留与前段连续的关节解。"""
        prev = self.guard(True).joints
        result = []
        last = self.current()
        for step in (point for goal in path for point in (*goal.samples, goal)):
            self.guard(True)
            k = step.kind
            d, a = distance(last, step.m)
            last = step.m
            if d <= 0.05 and a <= 0.05:
                result.append((step, prev, prev))
                continue
            if k == "J":
                target = np.asarray(self.cfg["observe_q"])
            else:
                try:
                    target = np.array(
                        self.api.call(
                            f"InverseKin({values(vector(step.m))},useJointNear=1,jointNear={{{values(prev)}}},user=0,tool=0)"
                        )
                    )
                except ControllerError as exc:
                    # -1 只表示这次计算失败。仅对只读的逆解请求允许放弃候选点。
                    if exc.command != "InverseKin" or exc.code != -1:
                        raise
                    require(not self.guard(True).queued, "逆解失败且机械臂队列非空")
                    xyz = ", ".join(f"{v:.1f}" for v in step.m[:3, 3])
                    raise PathRejected(step, f"{exc}，法兰 XYZ [{xyz}] mm") from exc
            require(target.shape == (6,) and np.isfinite(target).all(), "逆解坐标无效")
            if np.max(np.abs(target - prev)) >= 100:
                raise PathRejected(step, "关节变化过大，请调整观察位或工件位置")
            _check_segment(self.api, step, prev, target)
            if step.samples:
                # 只合并本条直线的内部采样点，不跨越转向、变速、吸放或观察位。
                start = result[-len(step.samples)][1]
                if np.max(np.abs(target - start)) < 100:
                    self.guard(True)
                    _check_segment(self.api, step, start, target)
                    del result[-len(step.samples):]
                    prev = start
            result.append((step, prev, target))
            prev = target
        return result

    def move(self, item, *, speed_limit=None):
        step, prev, target = item
        require(np.max(abs(self.guard(True).joints - prev)) < 0.5, "起始关节与预检不一致")
        speed = self.cfg["contact_speed" if step.slow else "speed"]
        if step.quick_travel and not step.slow:
            speed = min(60, round(speed * 1.2))
        if speed_limit is not None:
            require(
                step.kind == "L"
                and (
                    (step.slow and 1 <= speed <= 10 and 1 <= speed_limit <= 3)
                    or (not step.slow and 1 <= speed <= 60 and 1 <= speed_limit <= 30)
                ),
                "直线限速配置无效",
            )
            speed = min(speed, speed_limit)
        rate = "v=5" if step.kind == "J" else f"speed={speed}"
        self.queued(f"Mov{step.kind}(joint={{{values(target)}}},user=0,tool=0,a=5,{rate},cp=0)")
        self.delay(0.18)
        d, ang = distance(self.current(), step.m)
        require(
            d < 1 and ang < 0.5 and np.max(abs(self.guard(True).joints - target)) < 0.5,
            f"{step.label} 到位误差 {d:.1f} mm / {ang:.1f}°",
        )
