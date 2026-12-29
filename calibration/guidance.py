"""手眼标定起点的只读检查。建议范围不改变采样与运动预检的硬性条件。"""

from dataclasses import dataclass
from typing import Optional

import cv2 as cv
import numpy as np

from vision.coordinate import require
from .adaptive import MAX_FLANGE_TILT
from .hand_eye import board, view_geometry
from .spatial import local_depth


@dataclass(frozen=True)
class Measurement:
    height_mm: float
    depth_mm: Optional[float]
    center_z_mm: float
    board_tilt_deg: float
    width_pct: float
    height_pct: float
    area_pct: float
    dx_px: float
    dy_px: float
    size: tuple
    outline: np.ndarray
    margin_ok: bool
    margin_px: float
    rms_px: float


def measure(frame, cfg):
    """以棋盘图案中心为目标，不把玻璃板的白边计入占比。"""
    c, points, rms = board(frame.image, frame.k, frame.dist, cfg)
    outer, margin, required = view_geometry(frame, points, cfg)
    w, h = frame.image.shape[1::-1]
    # PnP 的平移指向第一个内角点。取法向投影才是光心到棋盘平面的垂距。
    height = abs(c[:3, 2] @ c[:3, 3])
    midpoint = (np.array(cfg["board"]) - 1) * (cfg["square_mm"] / 2)
    center = c[:3, :2] @ midpoint + c[:3, 3]
    require(height > 0 and center[2] > 0, "棋盘位姿无效")
    uv = cv.projectPoints(center.reshape(1, 3), np.zeros(3), np.zeros(3), frame.k, frame.dist)[
        0
    ].reshape(2)
    require(np.isfinite(uv).all(), "棋盘中心位置无效")
    dx, dy = uv - [w / 2, h / 2]
    z = getattr(frame, "z", None)
    depth, _ = local_depth(z if z is not None and z.shape == (h, w) else None, uv)
    width_pct, height_pct = np.ptp(outer, axis=0) * 100 / [w, h]
    return Measurement(
        height_mm=float(height),
        depth_mm=depth,
        center_z_mm=float(center[2]),
        board_tilt_deg=float(np.degrees(np.arccos(np.clip(abs(c[2, 2]), 0, 1)))),
        width_pct=float(width_pct),
        height_pct=float(height_pct),
        area_pct=100 * cv.contourArea(outer) / (w * h),
        dx_px=float(dx),
        dy_px=float(dy),
        size=(w, h),
        outline=outer,
        margin_ok=bool(np.all(margin > required)),
        margin_px=float(margin.min()),
        rms_px=rms,
    )


def flange_tilt(state):
    if state is None or not state.zero or not np.isfinite(state.flange[2, 2]):
        return None
    return float(np.degrees(np.arccos(np.clip(-state.flange[2, 2], -1, 1))))


def assess(m, state):
    """仅判断起点几何与可读的反馈状态。TCP、吸盘和路径仍由正式预检检查。"""
    tilt = flange_tilt(state)
    if state is not None:
        if state.fault:
            return "blocked", "机械臂报警，请先排查。"
        if tilt is None:
            return "blocked", "请核对 User 0、Tool 0 和法兰反馈。"
        if tilt > MAX_FLANGE_TILT + 1e-6:
            return "blocked", "法兰偏离竖直向下超过 15°，请调至朝下。"

    w, h = m.size
    directions = []
    if abs(m.dx_px) > w * 0.05:
        directions.append("左" if m.dx_px > 0 else "右")
    if abs(m.dy_px) > h * 0.05:
        directions.append("上" if m.dy_px > 0 else "下")
    tips = ["让棋盘在画面中向" + "".join(directions) + "移"] if directions else []
    if not m.margin_ok:
        return "blocked", "试采边距不足，" + (tips[0] if tips else "适当提高镜头") + "。"
    if m.height_mm < 300:
        tips.append("镜头偏近，建议提高至约 310 mm")
    elif m.height_mm > 330:
        tips.append("镜头偏远，建议约 310 mm")
    elif m.board_tilt_deg > 10:
        tips.append("棋盘倾斜较大，检查板面和镜头朝向")
    elif not (25 <= round(m.width_pct) <= 30 and 33 <= round(m.height_pct) <= 40):
        tips.append("占比偏离建议值，检查棋盘长边是否水平")
    if tilt is not None and tilt > 5:
        tips.append("法兰倾角建议 ≤5°")
    if tips:
        return "adjust", "，".join(tips) + "。"
    if state is None:
        return "unknown", "画面合适，等待机械臂反馈以核对法兰姿态。"
    if not state.enabled or state.mode != 5 or state.queued:
        return "unknown", "画面合适，等待机械臂使能并静止、队列清空。"
    if m.depth_mm is None or abs(m.depth_mm - m.center_z_mm) > 6:
        return "adjust", "姿态合适，中心深度异常。请检查玻璃反光或遮挡。"
    return "good", "可做起点与路径预检，仍需核实现场净空。"
