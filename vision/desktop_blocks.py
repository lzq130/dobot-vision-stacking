"""叠放场景共用的顶面检测。桌面高度由本次抓取场景给出。"""

from dataclasses import dataclass
from typing import Tuple

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Detection:
    box: Tuple[int, int, int, int]
    depth_mm: float
    outline_px: np.ndarray
    center_px: Tuple[float, float]
    angle_deg: float
    status: str = "top"


def _edges_visible(image, height, corners):
    """沿每条边跨界取样，排除在手掌、侧壁或遮挡处凭空拟合的边。"""
    edges = np.roll(corners, -1, axis=0) - corners
    mid = corners.mean(axis=0)
    points = corners[:, None] + np.linspace(0.1, 0.9, 25)[None, :, None] * edges[:, None]
    delta = mid - (corners + 0.5 * edges)
    delta /= np.linalg.norm(delta, axis=1)[:, None]

    # 跨窄缝直接取两侧会再次落到同色顶面，沿法线逐像素检查缝内变化。
    line = points[:, :, None, :] + np.arange(5, -6, -1)[:, None] * delta[:, None, None]
    x, y = np.moveaxis(np.rint(line).astype(int), -1, 0)
    colors, heights = image[y, x].astype(np.int16), height[y, x]
    color_edge = np.any(np.abs(colors - colors[:, :, :1]) >= 18, axis=(2, 3))
    depth_edge = np.any(np.abs(heights - heights[:, :, :1]) > 4, axis=2)
    return np.all((color_edge | depth_edge).sum(axis=1) >= 14)


def _fit_cube(smooth, z, height, k, contour, *, stacking=False):
    """从各自的平坦内区向外找边。相邻物块不共享膨胀后的掩膜。"""
    x, y, w, h = cv.boundingRect(contour)
    if min(x, y, z.shape[1] - x - w, z.shape[0] - y - h) < 3:
        return None
    pad = max(5, round(min(w, h) * 0.14))
    left, top = max(0, x - pad), max(0, y - pad)
    region = np.s_[top : y + h + pad, left : x + w + pad]
    patch, rise, depths = smooth[region], height[region], z[region]
    seed = np.zeros(rise.shape, np.uint8)
    cv.drawContours(seed, [contour], -1, 255, -1, offset=(-left, -top))
    valid = (seed > 0) & np.isfinite(rise)
    if valid.sum() < 0.6 * cv.contourArea(contour):
        return None
    level = np.median(rise[valid])
    flat = np.abs(rise - level) <= 3
    seed[~flat] = 0
    if cv.countNonZero(seed) < 0.78 * valid.sum():
        return None
    bgr = np.median(patch[::2, ::2][seed[::2, ::2] != 0], axis=0)
    tol = bgr.max() * 0.14
    same = cv.inRange(patch, bgr - tol, bgr + tol)
    # 空洞可借附近同色像素找边；已有侧面深度的位置只允许少量配准偏差。
    support = cv.dilate(seed, np.ones((2 * pad + 1,) * 2, np.uint8))
    # 同色小块放在大块上时，下层外露边缘不能算到上层顶面中。
    near = flat if stacking else cv.dilate(flat.astype(np.uint8), np.ones((7, 7), np.uint8))
    same[(support == 0) | (np.isfinite(rise) & (near == 0))] = 0
    mask = cv.morphologyEx(same, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    faces = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not faces:
        return None
    face = max(faces, key=cv.contourArea)
    rect = cv.minAreaRect(face)
    (u, v), (a, b), angle = rect
    if min(a, b) < max(18, 0.87 * max(a, b)) or cv.contourArea(face) < 0.86 * a * b:
        return None
    corners = cv.boxPoints(rect) + np.float32([left, top])
    if np.any(corners < 6) or np.any(corners >= np.array(z.shape[::-1]) - 6):
        return None

    # 原始深度和颜色复查整个顶面及中心，不能用补洞后的像素代替。
    yy, xx = np.ogrid[:rise.shape[0], :rise.shape[1]]
    disk = (xx - u) ** 2 + (yy - v) ** 2 <= (0.15 * min(a, b)) ** 2
    inside = np.zeros_like(seed)
    cv.fillConvexPoly(inside, np.rint(cv.boxPoints(rect)).astype(np.int32), 1)
    good = (same > 0) & flat & (inside > 0)
    cx, cy = round(u), round(v)
    if (
        good.sum() < 0.68 * inside.sum()
        or np.sum(good & disk) < 0.85 * disk.sum()
        or good[cy - 1 : cy + 2, cx - 1 : cx + 2].sum() < 7
    ):
        return None
    depth = float(np.median(depths[good & disk]))
    # 近俯视时，顶面两条相邻边的实长均应接近顶面离桌高度。
    sides = np.linalg.norm(np.diff(corners[:3], axis=0) * depth / k.diagonal()[:2], axis=1)
    if not stacking and np.max(np.abs(sides - level)) > max(3.0, 0.16 * level):
        return None
    if not _edges_visible(smooth, height, corners):
        return None
    return Detection(cv.boundingRect(corners), depth, corners, (left + u, top + v),
                     (angle + 45) % 90 - 45)



def top_faces(image, z, k, height, *, stacking=False):
    """共用完整顶面分割。叠放时由调用方用标定坐标和已放层高核对尺寸。"""
    height = np.asarray(height, dtype=np.float32).copy()
    height[~np.isfinite(z) | (z <= 0)] = np.nan
    smooth = cv.GaussianBlur(image, (5, 5), 0)
    kernel = np.ones((5, 5), np.uint8)
    # 先切开颜色接缝和深度台阶，再提取平坦区域，避免把靠近的同色块粘在一起。
    contrast = cv.morphologyEx(smooth, cv.MORPH_GRADIENT, kernel)
    core = cv.inRange(contrast, (0, 0, 0), (23, 23, 23))
    if not stacking:
        hsv = cv.cvtColor(smooth, cv.COLOR_BGR2HSV)
        core &= cv.inRange(hsv, (0, 18, 50), (179, 255, 255))
    core &= cv.inRange(height, 14, 305 if stacking else 100)
    high = cv.dilate(np.where(np.isfinite(height), height, -1000), kernel)
    low = cv.erode(np.where(np.isfinite(height), height, 1000), kernel)
    core[high - low > 5] = 0
    core = cv.morphologyEx(core, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    blocks = []
    for contour in cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(contour)
        if area < max(180, core.size * 0.0007):
            continue
        a, b = cv.minAreaRect(contour)[1]
        if min(a, b) < 0.60 * max(a, b) or area < 0.55 * a * b:
            continue
        cube = _fit_cube(smooth, z, height, k, contour, stacking=stacking)
        if cube is not None:
            blocks.append(cube)
    return sorted(blocks, key=lambda obj: obj.box[0])
