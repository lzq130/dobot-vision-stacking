"""E6 自适应 XY 标定。用 python -m tool.auto_calibration 启动。"""
import os
import signal
import sys
import threading
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from PyQt5 import QtCore as Q, QtGui as G, QtWidgets as W

from coordinate import require
from utils import load_config, setup_logging
from calibration import exchange, xy
from calibration.automatic import automatic
from calibration.adaptive import MAX_RETREATS
from calibration.heights import Z_MIN, Z_MAX
from camera.realsense_camera import Camera
from robot.robot_controller import Robot

from calibration.guidance import assess, flange_tilt, measure


def display(widget, img):
    arr = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    pix = G.QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0], G.QImage.Format_RGB888)
    widget.setPixmap(
        G.QPixmap.fromImage(pix).scaled(
            widget.size(), Q.Qt.KeepAspectRatio, Q.Qt.SmoothTransformation
        )
    )


def _offset(value, size):
    px = round(value)
    return f"{px:+d} px ({px/size:+.1%})" if px else "0 px (0.0%)"


def overlay(image, measurement):
    """在本次识别的画面副本上标明画面中心、棋盘中心和外边格。"""
    out = image.copy()
    h, w = out.shape[:2]
    target = (w // 2, h // 2)
    dark = (38, 31, 13)
    if measurement is not None:
        m = measurement
        p = tuple(np.rint([w / 2 + m.dx_px, h / 2 + m.dy_px]).astype(int))
        color = (172, 236, 32) if m.margin_ok else (37, 141, 255)
        edges = [np.rint(m.outline).astype(np.int32)]
        for ink, width in [(dark, 6), (color, 3)]:
            cv.polylines(out, edges, True, ink, width, cv.LINE_AA)
        for ink, width in [(dark, 6), ((40, 194, 255), 3)]:
            cv.line(out, p, target, ink, width, cv.LINE_AA)
            cv.circle(out, p, 13, ink, width, cv.LINE_AA)
    for ink, width in [(dark, 7), ((255, 255, 255), 3)]:
        cv.drawMarker(out, target, ink, cv.MARKER_CROSS, 42, width, cv.LINE_AA)
    return out


class AlignmentPanel(W.QFrame):
    themes = {
        "good": ("姿态合适", "#006858", "#d9f4ea"),
        "adjust": ("建议调整", "#884700", "#fff1d7"),
        "blocked": ("暂不合适", "#ad2b36", "#fde9ea"),
        "unknown": ("待确认", "#36536c", "#e9f0f7"),
    }

    def __init__(self, *, max_height=None):
        super().__init__()
        self.max_height = max_height
        self.setObjectName("alignment")
        self.setStyleSheet(
            "QFrame#alignment {background:white;border:1px solid #ccdce9;border-radius:7px}"
            "QLabel {background:transparent;font-size:14px;color:#36536c}"
            "QLabel#number {color:#123855;font-size:20px;font-weight:600}"
        )
        body = W.QVBoxLayout(self)
        body.setContentsMargins(12, 10, 12, 10)
        body.setSpacing(6)
        values = W.QGridLayout()
        values.setVerticalSpacing(2)
        self.numbers = []
        for i, title in enumerate(("离板高度 · PnP", "中心深度 · D435i", "法兰偏离竖直")):
            values.addWidget(W.QLabel(title), 0, i)
            field = W.QLabel()
            field.setObjectName("number")
            values.addWidget(field, 1, i)
            values.setColumnStretch(i, 1)
            self.numbers.append(field)
        body.addLayout(values)
        self.ratios = W.QLabel()
        self.offset = W.QLabel()
        body.addWidget(self.ratios)
        body.addWidget(self.offset)
        status = W.QHBoxLayout()
        self.badge = W.QLabel()
        self.tip = W.QLabel()
        self.tip.setWordWrap(True)
        self.tip.setTextFormat(Q.Qt.PlainText)
        status.addWidget(self.badge, 0, Q.Qt.AlignVCenter)
        status.addWidget(self.tip, 1)
        body.addLayout(status)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkerboard")
        self.job = self.reading = None
        self.last_stamp = None
        self.level = None
        self.pause("请先连接 D435i。")

    def show_result(self, m, state, level, text):
        tilt = flange_tilt(state)
        self.numbers[0].setText(f"{m.height_mm:.1f} mm" if m else "—")
        self.numbers[1].setText(
            f"{m.depth_mm:.1f} mm" if m and m.depth_mm is not None else ("无效" if m else "—")
        )
        self.numbers[2].setText(f"{tilt:.1f}°" if tilt is not None else "—")
        if m:
            w, h = m.size
            self.ratios.setText(
                f"棋盘占比　宽 {m.width_pct:.1f}%　高 {m.height_pct:.1f}%　面积 {m.area_pct:.1f}%"
            )
            self.offset.setText(f"中心偏移　X {_offset(m.dx_px,w)}　Y {_offset(m.dy_px,h)}")
            self.setToolTip(
                f"角点重投影 RMS {m.rms_px:.3f} px　最小边距 {m.margin_px:.0f} px　"
                f"板面倾角 {m.board_tilt_deg:.1f}°\n"
                "高度为光心到板面的垂距。中心深度沿光轴。偏移向右、向下为正。"
            )
        else:
            self.ratios.setText("棋盘占比　宽 —　高 —　面积 —")
            self.offset.setText("中心偏移　X —　Y —")
            self.setToolTip("")
        if level != self.level:
            self.level = level
            title, ink, bg = self.themes[level]
            self.badge.setText(title)
            self.badge.setStyleSheet(
                f"color:{ink};background:{bg};padding:4px 8px;border-radius:4px;font-weight:600"
            )
        self.tip.setText(text)

    def pause(self, text):
        if self.job:
            self.job[1].cancel()
        self.job = self.reading = self.last_stamp = None
        self.show_result(None, None, "unknown", text)

    def shutdown(self):
        self.worker.shutdown(wait=False, cancel_futures=True)

    def preview(self, frame, cfg, state, locked=False):
        # 定时器只取已完成的结果。每次只提交一幅最新图，不让待处理的帧排队。
        if self.job and self.job[1].done():
            source, task = self.job
            self.job = None
            try:
                self.reading = (source, task.result(), "")
            except RuntimeError as exc:
                self.reading = (source, None, str(exc))
            except Exception:
                self.reading = (source, None, "棋盘识别异常，请检查图像和内参。")
        if not self.job and frame.stamp != self.last_stamp:
            self.last_stamp = frame.stamp
            self.job = (frame, self.worker.submit(measure, frame, cfg))

        if not self.reading:
            self.show_result(None, state, "unknown", "正在识别完整棋盘…")
            return overlay(frame.image, None)
        source, m, error = self.reading
        if source.serial != frame.serial or time.monotonic() - source.stamp > 0.6:
            m, error = None, "识别结果已过期，等待新画面。"
        if locked:
            level, text = "blocked", "机械臂已锁定，请检查后重连。"
        elif m is None:
            level, text = "unknown", error
        else:
            level, text = assess(m, state)
            if self.max_height and level != "blocked" and m.height_mm > self.max_height:
                level, text = "adjust", "起点距离过远，请调整至约 310 mm。"
        self.show_result(m, state, level, text)
        return overlay(source.image if m else frame.image, m)

STYLE = """
QWidget {background:#f3f6fa;color:#20344d}
QLabel#title {font-size:22px;font-weight:600}
QPushButton {background:white;border:1px solid #c7d4df;border-radius:5px;padding:8px 10px}
QPushButton:hover {background:#dceff7}
QPushButton#main {background:#007870;color:white;font-weight:bold}
QPushButton#stop {background:#b42e36;color:white;font-weight:bold;font-size:16px}
QPushButton:disabled,QPushButton#main:disabled {background:#dbe4ea;color:#647789}
QLabel#photo {background:#112638;color:#c7dfeb;border-radius:6px}
QProgressBar {background:#dde6ef;border:0;border-radius:4px}
QProgressBar::chunk {background:#007870;border-radius:4px}
"""


def label(s, name=""):
    widget = W.QLabel(s)
    widget.setObjectName(name)
    widget.setWordWrap(True)
    return widget



class ToolWindow(W.QMainWindow):
    photo = Q.pyqtSignal(object)
    finished = Q.pyqtSignal(object, str)

    def __init__(self, title, hint, cfg):
        super().__init__()
        self.setWindowTitle(title + "  /  E6 · D435i")
        self.resize(1160, 760)
        self.setStyleSheet(
            STYLE
            + """
            QLabel#section {color:#156157; font-size:16px;font-weight:bold;padding-top:8px}
            QLabel#result {background:#e0eeee;color:#104b50;padding:10px;border-radius:5px}
        """
        )
        self.c = cfg if cfg is not None else load_config()
        self.logger = logging.getLogger("calibration")
        self.published = None
        self.stopping = None
        self.robot = self.camera = self.frozen = self.panel = None
        self.busy = False
        self.controls = []
        self.stop_event = threading.Event()
        root = W.QWidget()
        self.setCentralWidget(root)
        layout = W.QVBoxLayout(root)
        layout.setContentsMargins(18, 14, 18, 16)
        head = W.QHBoxLayout()
        head.addWidget(label(title, "title"))
        self.status = label("设备未连接")
        head.addWidget(self.status, 1)
        stop = W.QPushButton("■  停止任务")
        stop.setObjectName("stop")
        stop.clicked.connect(self.stop)
        head.addWidget(stop)
        layout.addLayout(head)
        split = W.QSplitter()
        layout.addWidget(split, 1)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        body = W.QWidget()
        self.col = W.QVBoxLayout(body)
        self.col.setSpacing(10)
        self.col.setAlignment(Q.Qt.AlignTop)
        scroll.setWidget(body)
        split.addWidget(scroll)
        self.col.addWidget(label(hint))
        self.row(
            self.button("连接 / 重连设备", self.connect_devices),
            self.button("释放设备", self.release),
        )
        self.result = label("等待操作", "result")
        right = W.QWidget()
        view = W.QVBoxLayout(right)
        view.setContentsMargins(12, 0, 0, 0)
        self.image = label("连接相机后显示实时画面", "photo")
        self.image.setMinimumSize(310, 210)
        self.image.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.image.setAlignment(Q.Qt.AlignCenter)
        view.addWidget(self.image, 3)
        view.addWidget(self.result)
        split.addWidget(right)
        split.setSizes([470, 660])
        self.finished.connect(self.complete)
        self.photo.connect(self.freeze)
        self.timer = Q.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(140)

    def button(self, caption, fn, primary=False):
        b = W.QPushButton(caption)
        if primary:
            b.setObjectName("main")
        b.clicked.connect(lambda _: fn())
        self.controls.append(b)
        return b

    def row(self, *widgets):
        row = W.QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        self.col.addLayout(row)

    def freeze(self, image):
        if image is not None and self.panel:
            self.panel.pause("当前显示采集快照")
        self.frozen = image
        if image is not None:
            display(self.image, image)

    def tick(self):
        if self.busy and self.switching:
            return
        if self.robot is None or self.camera is None:
            self.status.setText("设备未连接")
            self.image.clear()
            self.panel.pause("等待连接设备")
            return
        try:
            state = self.robot.fb.state()
            self.camera.check_stream()
            frame = self.camera.last
            locked = self.robot.abort.is_set()
            mode = "锁定，需重连" if locked else f"模式 {state.mode}"
            self.status.setText(
                f"  {mode}   /   {frame.serial}   /   法兰 {state.flange[:3,3].round(2)}"
            )
            if self.frozen is None:
                img = frame.image
                if self.panel and not self.busy:
                    img = self.panel.preview(frame, self.c, state, locked)
                display(self.image, img)
        except Exception as exc:
            self.status.setText(str(exc))
            self.panel.pause("设备异常，请检查连接")

    def connect_devices(self):
        def connect():
            self.disconnect()
            self.camera = Camera()
            try:
                self.robot = Robot(self.c)
                self.camera.check()
            except Exception:
                self.disconnect()
                raise
            return "已连接设备。请核对 TCP 模式、空载及 User 0 / Tool 0。"

        self.invalidate()
        self.run(connect, switching=True)

    def disconnect(self):
        for name in ("robot", "camera"):
            device = getattr(self, name)
            if device:
                device.close()
                setattr(self, name, None)

    def release(self):
        self.invalidate()
        self.run(self.disconnect, switching=True)

    def invalidate(self):
        self.freeze(None)
        if self.panel:
            self.panel.pause("等待设备")

    def run(self, job, prompt=None, *, switching=False):
        if self.busy or (self.stopping and self.stopping.is_alive()):
            return
        if not switching and (
            self.robot is None or self.camera is None or self.robot.abort.is_set()
        ):
            self.result.setText("请检查设备状态并重新连接。")
            return
        if (
            prompt
            and W.QMessageBox.question(
                self,
                "确认真实运动",
                prompt + "\n\n确认空载、吸气关闭、人员撤离，路径和线缆净空充足，实体急停可用？",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.busy = True
        self.switching = switching
        self.published = None
        self.stop_event.clear()
        for w in self.controls:
            w.setEnabled(False)
        if self.panel:
            self.panel.pause("运行中，实时引导暂停")
        self.result.setText("正在连接或释放设备…" if switching else "任务进行中，请关注运行记录…")

        def work():
            value, err = None, ""
            try:
                value = job()
                require(not self.stop_event.is_set(), "已停止，请检查设备后重连")
            except Exception as exc:
                err = str(exc) or repr(exc)
                if self.robot and self.robot.active:
                    self.robot.stop(err)
                if self.robot and self.robot.abort.is_set():
                    self.logger.error(self.robot.fault or "设备已锁定，检查后重连")
            finally:
                if self.robot and self.robot.active:
                    self.robot.finish()
                self.finished.emit(value, err)

        threading.Thread(target=work, daemon=True).start()

    def complete(self, value, err):
        self.busy = False
        for w in self.controls:
            w.setEnabled(True)
        if self.stop_event.is_set() or err:
            if self.stop_event.is_set() and self.robot:
                self.robot.abort.set()
            self.invalidate()
            msg = err or "已请求停止，检查设备并重连"
        else:
            msg = value or "设备已释放"
        if not self.camera:
            self.image.setText("设备未连接")
        if (err or self.stop_event.is_set()) and self.published:
            msg += f" · 文件已发布 {self.published}"
        self.result.setText(str(msg))
        self.logger.info(str(msg))

    def stop(self):
        self.stop_event.set()
        self.invalidate()
        r = self.robot
        if r:
            r.abort.set()
            if not self.stopping or not self.stopping.is_alive():
                def request():
                    r.stop("已请求停止")
                    self.logger.warning(r.fault or "请检查后重连")
                self.stopping = threading.Thread(target=request, daemon=True)
                self.stopping.start()
        self.logger.warning("已请求停止。若设备未停止，请立即使用实体急停。检查后重连。")
        self.result.setText("已请求停止。若设备未停止，请立即使用实体急停。检查后重连。")

    def closeEvent(self, event):
        if self.busy:
            self.stop()
            event.ignore()
            return
        if self.stopping and self.stopping.is_alive():
            event.ignore()
            return
        self.timer.stop()
        if self.panel:
            self.panel.shutdown()
        self.disconnect()
        event.accept()


class Calibrator(ToolWindow):
    progress = Q.pyqtSignal(int, str)
    coverage = Q.pyqtSignal(object)

    def __init__(self, cfg=None):
        super().__init__(
            "自适应 XY 标定",
            "固定棋盘并居中，起点垂距 300～320 mm，法兰朝下。设备连接后先预检。", cfg,
        )
        self.panel = AlignmentPanel(max_height=320)
        self.col.addWidget(self.panel)
        self.col.addWidget(label("01   多轴采样与独立验证", "section"))
        cap = xy.travel_speed(self.c, self.c["xy_travel_speed"])
        self.speed_note = label(
            f"长段上限 {cap} mm/s，短段、试采和退回 {self.c['contact_speed']} mm/s。"
            "初始预检只覆盖试采与回程。后续路径在试采后另行预检。"
        )
        self.col.addWidget(self.speed_note)
        self.preview_button = self.button("预检试采与回程（不运动）", lambda: self.start(True))
        self.row(self.preview_button, self.button("开始自动标定", lambda: self.start(False), True))
        self.step = label("等待预检")
        self.col.addWidget(self.step)
        self.bar = W.QProgressBar()
        self.bar.setRange(0, xy.TOTAL)
        self.col.addWidget(self.bar)
        self.progress.connect(self.show_progress)
        self.col.addWidget(label("02   运动范围与输出", "section"))
        self.bounds = (
            f"相对起点，法兰目标水平偏移 ≤{xy.RADIUS} mm，姿态变化 ≤{xy.ANGLE}°，"
            f"Z 下移最多 {-Z_MIN} mm、上移最多 {Z_MAX} mm。"
            "相机、吸盘、支架和线缆扫过范围更大。预检不能发现外部障碍。"
        )
        self.col.addWidget(label(self.bounds))
        self.col.addWidget(
            label("25 组筛选拟合，另 6 组独立验证。结束后请释放设备。")
        )
        self.col.addWidget(label("03   留出角点 · 画面分区最大 XY 差（mm）", "section"))
        self.cells = [label("—", "result") for _ in range(9)]
        for i, cell in enumerate(self.cells):
            cell.setAlignment(Q.Qt.AlignCenter)
            if i % 3 == 0:
                self.row(*self.cells[i : i + 3])
        self.coverage.connect(self.show_coverage)

    def show_coverage(self, regions):
        for cell, region in zip(self.cells, regions):
            value = region["max_mm"]
            cell.setText("未覆盖" if value is None else f"{value:.3f}")
            cell.setStyleSheet(
                "background:#fce3db;color:#9a3218" if value is not None and value > xy.LIMIT else ""
            )
            cell.setToolTip(f"角点数 {region['count']}    平均 ΔXY {region['mean_xy_mm']}")

    def show_progress(self, n, stage):
        self.bar.setValue(n)
        self.step.setText(f"{n} / {xy.TOTAL}    {stage}")

        if n in (0, xy.TRAIN + 1, xy.TOTAL):
            self.logger.info(self.step.text())

    def detail(self, line):
        if any(word in line for word in ("失败", "停止", "未完成", "退回", "丢失", "超限")):
            self.logger.warning(line)
        elif line.startswith(("自适应采用", "三维  训练", "起点 RMS", "预检诊断文件", "诊断文件")):
            self.logger.info(line)
        else:
            self.logger.debug(line)

    def start(self, preview):
        paths = self.c["paths"]

        def check():
            self.robot.guard(True)
            require(not self.stop_event.is_set(), "任务已取消，不发布结果")

        def work():
            self.coverage.emit([dict(max_mm=None, count=0, mean_xy_mm=None)] * 9)
            self.progress.emit(0, "预检起点和试采路径")
            params = {}
            automatic(
                self.robot, self.camera, self.c, self.detail, self.photo.emit, params.update,
                preview=preview, wide=True, xy_fixed=False, xy_route_id=False,
                xy_speed=self.c["xy_travel_speed"], directory=paths["xy_reports"],
                results=paths["xy_results"], pinned=paths["calibration_file"],
                progress=self.progress.emit, show_regions=self.coverage.emit,
            )
            if preview:
                self.photo.emit(None)
                self.progress.emit(0, "试采与回程预检通过")
                return "试采和回程预检通过。大角度路径将在试采后另行预检。"
            check()
            self.published = exchange.publish(
                params, paths["xy_results"], check=check, pinned=paths["calibration_file"]
            )
            self.logger.debug("已发布 %s", self.published)
            _, info = exchange.load_result(self.published)
            self.progress.emit(xy.TOTAL, "已完成")
            pinned = paths["calibration_file"]
            hint = f"\n抓取仍固定读取 {pinned}" if pinned and pinned != self.published else ""
            return (f"内部验证通过，已导出 · 最大 XY 偏差 {info['check']['max_mm']:.3f} mm"
                    f"\n{self.published}{hint}")

        prompt = (
            f"自适应路线将执行 {xy.TOTAL} 段运动，含回程，最多额外退回换点 {MAX_RETREATS} 次。\n"
            + self.speed_note.text() + "\n" + self.bounds + "\n仅在允许的丢板情形且退路预检通过时退回换点。"
        )
        self.run(work, None if preview else prompt)


def main():
    check = "--check-ui" in sys.argv
    if check:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    cfg = load_config()
    logger, finish = setup_logging(cfg["paths"]["logs"], "calibration")
    try:
        app = W.QApplication(sys.argv)
        app.setFont(G.QFont("Microsoft YaHei UI", 10))
        win = Calibrator(cfg)
        win.show()
        if check:
            app.processEvents()
            win.close()
            return 0
        signal.signal(signal.SIGINT, lambda *_: Q.QTimer.singleShot(0, win.stop))
        return app.exec_()
    finally:
        finish()


if __name__ == "__main__":
    sys.exit(main())
