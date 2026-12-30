"""E6 连续叠放。直接运行本文件，在 OpenCV 图像窗按键。"""
import signal
import sys
import threading
from time import monotonic

import cv2 as cv
import numpy as np

from calibration import station
from calibration.contact import direct, static_flange
from camera.realsense_camera import Camera, registered
from coordinate import require
from planner import clear, continuous, plan, route, stack_on
from robot.robot_controller import Robot
from stacking import (check_home_height, check_home_start, correct_flange_tilt,
                      execute, observe, return_home)
from utils import load_config, setup_logging, stop_detail
from vision.preview import label_image, render

WINDOW = "E6 - D435i"
KEYS = "p 静止预览 | r 重连 | q 退出 | s 启动"
HELP = f"""Esc 请求停止，软件停止不能替代实体急停。
按 s 或确认回原点前，核对 TCP 模式、User 0 / Tool 0、空载、吸气关闭、人员撤离、路径及线缆净空、实体急停可用。
视野不能证明路线安全。前段横移可能较低，抓顶块可能保留中层朝向。
预检后倒计时 3 秒开始真实运动，途中不复拍，无法识别空吸、掉落或移位。全程观察并目视验收。
请点击图像窗后按键，无需回车。{KEYS}
c 重记接触 Z | o 记录原点 | h 回原点"""


class StackTask:
    def __init__(self, cfg, log=print):
        self.log = log
        self.cfg = cfg
        self.c = station.load_station(cfg, log)
        self.robot = self.camera = self.stopping = self.worker = None
        self.selection = self.frozen = None
        self.stop_event = threading.Event()
        self.busy = self.switching = self.previewing = False
        self.pending = self.home_start = None
        self.home = None  # 本次运行的法兰位姿和关节角，独立于每轮叠放的观察位。
        self.first_connection = True
        self.last_error = self.last_mode = None
        self.task_id = 0
        self.result = ""
        self.parameters()

    def parameters(self):
        c = self.c
        self.log(f"接触 Z {c['contact_flange_z']} mm，补偿 {c['stack_z_offset']:+.1f} mm，"
                 f"末端半径 {c['tool_radius'] or '待测'} mm，基础速度 {c['speed']} mm/s，"
                 f"接触速度 {c['contact_speed']} mm/s")
        self.log("快捷直线段由驱动按基础速度的 1.2 倍取整，最高 60 mm/s。")
        if c["contact_flange_z"] is None:
            self.log("缺少有效接触记录，请按 c 记录桌面高度")

    def command(self, key):
        if key == "esc":
            self.stop()
            return
        if self.busy or (self.stopping and self.stopping.is_alive()):
            return  # 忙时不排队，尤其不能在任务结束后执行之前按下的 s。
        if self.pending:
            action, start = self.pending, self.home_start
            self.invalidate()
            if key != "y":
                self.log("已取消回原点" if action == "h" else "已取消记录桌面 Z")
            elif not self.robot or not self.camera or self.robot.abort.is_set():
                self.log("请检查设备状态，确认后按 r 重连")
            elif action == "h":
                self.run(self.go_home, start)
            else:
                self.run(self.record_z)
            return
        if key == "r":
            self.invalidate()
            self.run(self.connect_devices, switching=True)
        elif not self.robot or not self.camera or self.robot.abort.is_set():
            self.log("请检查设备状态，确认后按 r 重连")
        elif key == "o":
            self.invalidate()
            self.run(self.record_home)
        elif key == "h":
            self.invalidate()
            if self.home is None:
                self.log("没有有效原点，请先按 o 记录")
                return
            try:
                check_home_height(self.c, self.home[0])
                state = self.robot.guard(True)
            except RuntimeError as exc:
                self.log(f"不能回原点，{exc}")
                return
            # 保存按 h 时的独立快照，避免新反馈改写待确认的起点。
            self.home_start = state.flange.copy(), state.joints.copy()
            self.pending = "h"
            self.log(f"起点 XYZ {self.home_start[0][:3, 3].round(2)} → 原点 XYZ {self.home[0][:3, 3].round(2)} mm。"
                     "将真实运动，请保持静止，确认空载、吸气关闭，竖直和横移路径及转动范围净空。"
                     "按 y 确认，其他键取消。")
        elif key == "c":
            self.pending = "c"
            self.log("确认吸盘竖直轻触空桌面，空载且吸气关闭？记录当前法兰 Z 不会移动机械臂，"
                     "补偿将归零，末端半径保持 config.yaml 当前值。按 y 确认，其他键取消。")
        elif key in ("p", "s"):
            if self.c["contact_flange_z"] is None:
                self.invalidate()
                self.log("仅显示实时画面，请按 c 记录桌面高度")
            elif key == "p":
                self.invalidate()
                self.previewing = True
                self.run(self.preview)
            elif not self.c["tool_radius"]:
                self.log("缺少实测末端半径，禁止启动")
            else:
                self.run(self.motion)

    def invalidate(self):
        self.selection = self.frozen = None
        self.pending = self.home_start = None

    def disconnect(self):
        for name in ("robot", "camera"):
            device = getattr(self, name)
            if device:
                device.close()
                setattr(self, name, None)

    def connect_devices(self):
        self.disconnect()
        self.camera = Camera()
        try:
            self.robot = Robot(self.c)
            self.camera.check()
            registered(self.camera.last, self.c)
        except Exception:
            self.disconnect()
            raise
        if self.first_connection:
            self.first_connection = False
            try:
                self.log(self.record_home())
            except Exception as exc:
                self.log(f"启动原点未记录：{exc}。检查后可按 o 记录。")
        return f"已连接，标定相机 {self.c['serial']} 核对通过。\n{HELP}"

    def frame(self):
        if self.switching or not self.camera or not self.robot:
            return None
        try:
            state = self.home_feedback(self.home_start) if self.pending == "h" else self.robot.fb.state()
            self.camera.check_stream()
            if self.last_mode != state.mode:
                self.last_mode = state.mode
                self.log(f"控制器模式 {state.mode}，法兰 XYZ {state.flange[:3, 3].round(2)} mm")
            self.last_error = None
            return self.frozen if self.frozen is not None else self.camera.last.image
        except Exception as exc:
            self.invalidate()
            if str(exc) != self.last_error:
                self.last_error = str(exc)
                self.log(str(exc))
            return None

    def show_scene(self, scene, order, radius=None, *, quick=True):
        if radius is None:
            radius = self.c["tool_radius"]
        image, tags, details = render(scene, order, radius, quick=quick)
        if not self.stop_event.is_set():
            self.frozen = label_image(image, tags)
        for b in scene.blocks:
            self.log(f"#{b.id} {b.color} 边长 {b.side:.2f} mm，"
                     f"XY ({b.xy[0]:.2f}, {b.xy[1]:.2f}) mm，角度 {b.angle:.1f}°")
        if order:
            base = order[0]
            moved = base.relocate_xy is not None
            xy = base.relocate_xy if moved else base.xy
            self.log(f"{'移位' if moved else '原位'}底座 #{base.id}，目标 XY {xy} mm")
        if details:
            self.log(details)
        return details

    def record_z(self):
        result = station.record_z(self.robot, self.c, self.cfg)
        self.parameters()
        return result

    def record_home(self):
        try:
            pose, joints = static_flange(self.robot, self.c)
            require(joints.shape == (6,) and np.isfinite(joints).all(), "原点关节反馈无效")
            check_home_height(self.c, pose)
        except RuntimeError as exc:
            if self.home is not None and not self.stop_event.is_set():
                raise RuntimeError(f"{exc}。已保留旧原点 XYZ {self.home[0][:3, 3].round(2)} mm") from exc
            raise
        self.home = pose.copy(), joints.copy()
        return f"已记录本次原点 XYZ {pose[:3, 3].round(2)} mm，关节角 {joints.round(2)}°"

    def home_feedback(self, start):
        """等待确认时只读本地反馈，保持图像窗响应。"""
        try:
            state = self.robot.guard(True)
        except RuntimeError as exc:
            if self.stop_event.is_set():
                raise
            raise RuntimeError(f"{exc}。已取消回原点，请检查后重新按 h") from exc
        check_home_start(start, state.flange, state.joints)
        return state

    def go_home(self, start):
        self.home_feedback(start)
        return return_home(self.robot, self.camera, self.c, self.home, self.log, confirmed_start=start)

    def current(self):
        c = station.current_station(self.robot, self.camera, self.c)
        c["continuous"] = True
        require(direct(c) and continuous(c), "不满足快捷连续条件，禁止切换到其他模式")
        return c

    def preview(self):
        c = self.current()
        scene = observe(self.robot, self.camera, c)
        radius = c["tool_radius"]
        self.show_scene(scene, (), radius)
        if not radius:
            return f"识别 {len(scene.blocks)} 块，填实测末端半径后可规划叠放"
        if len(scene.blocks) < 3:
            require(any(clear(scene, b, c) for b in scene.blocks), "未找到独立且周围空旷的方块")
            return "自动叠放需要至少三块"
        order = plan(scene, c, self.robot, log=self.log)
        self.show_scene(scene, order, radius)
        base, middle, top = order
        for layer, (support, src) in enumerate(((base, middle), (stack_on(base, middle), top)), 2):
            path = route(support, src, c)
            self.log(f"第 {layer} 层 · 抓取 Z {path[2].m[2,3]:.2f} mm，放置 Z {path[8].m[2,3]:.2f} mm")
        self.selection = order
        return "预览从下到上 " + " → ".join(f"#{b.id} {b.color}" for b in order)

    def motion(self):
        order = self.selection
        self.invalidate()
        correct_flange_tilt(self.robot, self.camera, self.c, self.log)
        c = self.current()
        notice = execute(self.robot, self.camera, c, "quick", self.log, self.show_scene, order)
        self.robot.guard(True)
        return notice

    def run(self, job, *args, switching=False):
        self.task_id += 1
        names = {"connect_devices": "连接设备", "preview": "静止预览", "record_z": "记录接触 Z",
                 "record_home": "记录原点", "go_home": "回原点预检",
                 "motion": "已确认清场，开始识别与规划。途中不复拍，请全程观察。"}
        self.log(f"任务 {self.task_id} · {names.get(job.__name__, job.__name__)}")
        self.busy = True
        self.switching = switching
        self.stop_event.clear()
        self.outcome = (None, "任务线程异常退出")

        def work():
            value, err = None, ""
            try:
                value = job(*args)
                require(not self.stop_event.is_set(), "已请求停止，请检查设备后重连")
            except Exception as exc:
                err = str(exc) or repr(exc)
                if self.robot and self.robot.active:
                    self.robot.stop(err)
            finally:
                if self.robot and self.robot.active:
                    self.robot.finish()
                self.outcome = (value, err)

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def poll(self):
        if self.busy and not self.worker.is_alive():
            self.complete(*self.outcome)

    def complete(self, value, err):
        self.busy = self.switching = False
        previewing, self.previewing = self.previewing, False
        if self.stop_event.is_set() or err:
            self.selection = None
            if not previewing or self.stop_event.is_set():
                self.frozen = None
            self.result = err or "已请求停止，请检查设备后重连"
            if self.stop_event.is_set() and self.robot:
                self.robot.abort.set()
            fault = getattr(self.robot, "fault", "")
            if not self.stop_event.is_set() or (stop_detail(self.result) and self.result != fault):
                self.log(self.result)
            if self.robot and self.robot.abort.is_set() and not self.stop_event.is_set():
                if fault != self.result:
                    self.log(fault or "设备锁定，请检查后重连")
        else:
            self.result = str(value)
            self.log(self.result)
            if not previewing:
                self.frozen = None

    def stop(self):
        first = not self.stop_event.is_set()
        self.stop_event.set()
        self.invalidate()
        r = self.robot
        if r:
            r.abort.set()
            if not self.stopping or not self.stopping.is_alive():
                def request():
                    r.stop("已请求停止")
                    detail = stop_detail(getattr(r, "fault", ""))
                    if first and detail:
                        self.log(detail)
                self.stopping = threading.Thread(target=request, daemon=True)
                self.stopping.start()
        if first:
            self.log("已请求停止。若设备未停止请立即使用实体急停。检查后按 r 重连。")

    def close(self):
        # 退出也必须先走原停止流程。等待工作线程、Stop 应答和反馈处理结束再断开。
        if self.busy:
            self.stop()
            self.worker.join()
            self.poll()
        if self.stopping:
            self.stopping.join()
        self.disconnect()


def show_camera(task):
    """只有主线程调用 HighGUI，识别、规划和运动在工作线程执行。"""
    blank = np.zeros((540, 960, 3), np.uint8)
    interrupted = threading.Event()
    previous = signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    try:
        cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
        cv.resizeWindow(WINDOW, 960, 540)
        cv.imshow(WINDOW, blank)
        task.command("r")
        next_frame = last_start = float("-inf")
        while True:
            code = cv.waitKeyEx(15)
            if code in (ord("q"), ord("Q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            now = monotonic()
            if interrupted.is_set() or code == 27:
                interrupted.clear()
                task.stop()
            elif code >= 0:
                key = chr(code).lower() if code < 128 else ""
                # 长按 s 时系统会重复发送按键，不能触发下一轮搬运。
                if key != "s" or now - last_start > 0.7:
                    task.command(key)
                if key == "s":
                    last_start = now
            task.poll()
            if now >= next_frame:
                frame = task.frame()
                cv.imshow(WINDOW, blank if frame is None else frame)
                next_frame = now + 0.14
    finally:
        try:
            task.close()
        finally:
            signal.signal(signal.SIGINT, previous)
            cv.destroyAllWindows()


def main():
    cfg = load_config()
    logger, finish = setup_logging(cfg["paths"]["logs"], "grab")
    try:
        task = StackTask(cfg, logger.info)
        if "--check-ui" in sys.argv:
            # 离线检查标定加载和 OpenCV 标签绘制，不创建窗口、不连接设备。
            frame = np.zeros((240, 320, 3), np.uint8)
            box = np.int32([[80, 80], [140, 80], [140, 140], [80, 140]])
            require(label_image(frame, [(box, "#1 Base", (0, 255, 255))]).any(), "图像标注失败")
            return 0
        show_camera(task)
        return 0
    except Exception as exc:
        logger.error(str(exc))
        return 1
    finally:
        finish()


if __name__ == "__main__":
    sys.exit(main())
