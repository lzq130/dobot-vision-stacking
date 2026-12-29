from dataclasses import dataclass
from typing import Optional
import cv2 as cv
import numpy as np
from vision.coordinate import delta, plane_xy
from .depth_processor import cloud, plane
from .desktop_blocks import top_faces


@dataclass
class Block:
    color: str
    xy: np.ndarray
    top: float
    angle: float
    layer: int
    box: np.ndarray
    id: int = 0
    side: float = 0.0       # 单块边长，mm
    below: float = 0.0      # 下方各层累计高度，mm
    bgr: tuple = ()         # 顶面实测颜色，用于复拍匹配
    relocate_xy: Optional[np.ndarray] = None  # 仅选中的底座可带空地落点
    face_local: Optional[np.ndarray] = None  # 顶面实测四角相对中心的局部坐标，mm

    @property
    def height(self):
        return self.below + self.side if self.below else self.layer * self.side


@dataclass
class Scene:
    blocks: list
    xyz: np.ndarray
    ok: np.ndarray
    table: np.ndarray
    image: np.ndarray
    projection: Optional[tuple] = None  # 本次采集的基座到相机变换、内参与畸变

    def near(self, xy, r):
        return self.ok & (np.sum((self.xyz[:, :, :2] - xy) ** 2, axis=2) < r * r)


def masks(image, cfg):
    h, s, v = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    bright = (s >= cfg["sat_min"]) & (v >= cfg["value_min"])
    for name, ranges in cfg["hsv"].items():
        hue = np.logical_or.reduce([(h >= lo) & (h <= hi) for lo, hi in ranges])
        yield name, hue & bright


def same_color(a, b):
    if a.bgr and b.bgr:
        return max(abs(x - y) for x, y in zip(a.bgr, b.bgr)) <= 55
    return a.color == b.color


def color_name(bgr):
    """名称仅用于显示，选块与排序不依赖色表。"""
    h, s, v = cv.cvtColor(np.uint8([[bgr]]), cv.COLOR_BGR2HSV)[0, 0]
    if v < 40:
        return "黑"
    if s < 30:
        return "白" if v > 185 else "灰"
    names = ("红", "橙", "黄", "绿", "青", "蓝", "紫", "粉", "红")
    return names[np.searchsorted([10, 18, 36, 80, 100, 130, 150, 170], h)]


def _face_height(rise, corners, center, box):
    """沿顶面角度向内缩，剔除边缘混深及中央小片异常深度。"""
    x, y, w, h = box
    inner = center + (corners - center) * 0.65
    mask = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(mask, np.rint(inner - (x, y)).astype(np.int32), 1)
    heights = rise[y:y+h, x:x+w][mask > 0]
    heights = heights[np.isfinite(heights)]
    mid = np.median(heights)
    heights = np.sort(heights[abs(heights - mid) <= 3])
    trim = len(heights) // 5
    return round(float(heights[trim:len(heights)-trim].mean()), 2)


def measure_scene(frame, world, cfg, previous=(), expected=None):
    """叠放用。初始方块都在桌上，放置后只在预计塔位扣除下层高度。"""
    xyz, ok = cloud(frame, world, cfg)
    table = plane(xyz, ok, cfg)
    rise = xyz[:, :, 2] - (xyz[:, :, :2] @ table[:2] + table[2])
    rise[~ok] = np.nan
    blocks = []
    for face in top_faces(frame.image, frame.z, frame.k, rise, stacking=True):
        corners = face.outline_px
        u, v = np.rint(face.center_px).astype(int)
        _, _, w, h = face.box
        # 中心区域核对平整度、顶面绝对 Z 和颜色。边长另用更大的内接区域测量。
        r = max(2, round(min(w, h) * 0.17))
        roi = np.s_[v-r:v+r+1, u-r:u+r+1]
        valid = ok[roi]
        if valid.mean() < 0.85:
            continue
        z = xyz[roi][:, :, 2][valid]
        top = float(np.median(z))
        if np.mean(abs(z - top) <= 3) < 0.9:
            continue
        rays = cv.undistortPoints(corners, frame.k, frame.dist).reshape(-1, 2)
        points = plane_xy(world, np.c_[rays, np.ones(4)], top)
        xy = points.mean(axis=0)
        edges = np.diff(points[:3], axis=0)
        widths = np.linalg.norm(edges, axis=1)
        layer, below, number = 1, 0.0, 0
        if expected is not None and np.linalg.norm(xy - expected.xy) < expected.side / 2:
            # 叠放后按源块尺寸复核轮廓。实测顶高独立保留给 placed 检查。
            layer, below, number = expected.layer, expected.below, expected.id
            side = expected.side
        else:
            side = _face_height(rise, corners, np.asarray(face.center_px), face.box)
        if not 20 <= side <= 100 or max(abs(widths - side)) > max(3, 0.14 * side):
            continue
        angle = float(delta(np.degrees(np.arctan2(edges[0, 1], edges[0, 0]))))
        a = np.radians(angle)
        face_local = (points - xy) @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        bgr = tuple(map(int, np.median(frame.image[roi][valid], axis=0)))
        blocks.append(Block(color_name(bgr), xy, top, angle, layer,
                            np.rint(corners).astype(np.int32), id=number, side=side, below=below, bgr=bgr,
                            face_local=face_local))
    scene = _scene(blocks, previous, xyz, ok, table, frame.image)
    scene.projection = (np.linalg.inv(world), frame.k, frame.dist)
    return scene


def detect(frame, world, cfg, previous=(), *, single_plane=None, marked=False):
    """固定边长用于单块标定和精度检查，自动叠放直接调用 measure_scene。"""
    if cfg.get("side") is None:
        return measure_scene(frame, world, cfg, previous)
    side = cfg["side"]
    xyz, ok = cloud(frame, world, cfg)
    table = plane(xyz, ok, cfg) if single_plane is None else single_plane
    height = xyz[:, :, 2] - (xyz[:, :, 0] * table[0] + xyz[:, :, 1] * table[1] + table[2])
    blocks = []
    for name, color in masks(frame.image, cfg):
        if marked:
            # 仅补合细十字对颜色掩膜的切割，深度仍需逐像素有效。
            color = (
                cv.morphologyEx(color.astype(np.uint8), cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                > 0
            )
        for layer in (1, 2, 3):
            valid = ok & color & (abs(height - layer * side) < min(side * 0.2, 5))
            bw = cv.morphologyEx(valid.astype("uint8"), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
            for contour in cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
                if cv.contourArea(contour) < 100:
                    continue
                x, y, w, h = cv.boundingRect(contour)
                if min(x, y) < 3 or x + w >= bw.shape[1] - 3 or y + h >= bw.shape[0] - 3:
                    continue
                region = np.zeros((h, w), np.uint8)
                cv.drawContours(region, [contour - (x, y)], -1, 1, -1)
                inside = (region > 0) & valid[y : y + h, x : x + w]
                p = xyz[y : y + h, x : x + w][inside]
                if len(p) < 90 or inside.sum() < region.sum() * 0.82:
                    continue
                # 从顶面中部估计平面，排除侧壁和轮廓处的离群深度。
                z = np.median(p[:, 2])
                inliers = abs(p[:, 2] - z) < 3
                p = p[inliers]
                if len(p) < 0.78 * inside.sum():
                    continue
                a = np.c_[p[:, :2] - p[:, :2].mean(0), np.ones(len(p))]
                fit = np.linalg.lstsq(a, p[:, 2], rcond=None)[0]
                if np.linalg.norm(fit[:2]) > 0.10:
                    continue
                # 深度仅筛选可信的彩色顶面像素并独立量高。中心和方向用已知顶面求交。
                rays = frame.rays[y : y + h, x : x + w][inside][inliers]
                if single_plane is None:
                    xy = plane_xy(world, rays, cfg["table_z"] + layer * side)
                else:
                    xy = plane_xy(world, rays, table[2] + layer * side, slope=table[:2])
                hull = cv.convexHull(np.ascontiguousarray(xy, dtype=np.float32))
                center, wh, ang = cv.minAreaRect(hull)
                if max(abs(np.array(wh) - side)) > 0.14 * side or cv.contourArea(
                    hull
                ) < 0.85 * np.prod(wh):
                    continue
                if cv.contourArea(contour) < 0.85 * cv.contourArea(cv.convexHull(contour)):
                    continue
                blocks.append(
                    Block(name, np.array(center), float(fit[2]), float(delta(ang)), layer, contour,
                          side=side, below=(layer - 1) * side)
                )
    return _scene(blocks, previous, xyz, ok, table, frame.image)


def _scene(blocks, previous, xyz, ok, table, image):
    blocks.sort(key=lambda b: (b.xy[0], b.xy[1]))
    previous = list(previous)
    number = max([b.id for b in previous] + [0]) + 1
    for obj in blocks:
        if obj.id:
            continue
        matches = [
            p for p in previous if p.layer == obj.layer and same_color(p, obj)
            and np.linalg.norm(p.xy - obj.xy) < obj.side / 3
        ]
        if len(matches) == 1:
            obj.id = matches[0].id
        else:
            obj.id = number
            number += 1
    return Scene(blocks, xyz, ok, table, image)
