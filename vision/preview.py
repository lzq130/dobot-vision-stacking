"""把独立叠放程序的取放点投影到本次识别快照，不操作设备。"""
from dataclasses import replace

import cv2 as cv
import numpy as np

from vision.layout import tower_clearance
from planner import stack_on
from vision.coordinate import apply


# OpenCV BGR
ORANGE = (35, 145, 255)
PINK = (185, 90, 255)
BLUE = (255, 205, 56)
GOLD = (45, 229, 255)
MINT = (185, 235, 164)
INK = (39, 31, 16)


def project(scene, xy, z):
    camera, k, dist = scene.projection
    points = np.atleast_2d(xy)
    xyz = np.column_stack((points, np.full(len(points), z)))
    pixels = cv.projectPoints(apply(camera, xyz), np.zeros(3), np.zeros(3), k, dist)[0]
    return np.rint(pixels.reshape(-1, 2)).astype(np.int32)


def ring(scene, xy, z, radius):
    angle = np.linspace(0, 2 * np.pi, 145)
    return project(scene, xy + radius * np.column_stack((np.cos(angle), np.sin(angle))), z)


def _stroke(image, points, color, width, dashed=False):
    lines = [points[i:i+4] for i in range(0, len(points)-1, 6)] if dashed else [points]
    cv.polylines(image, lines, False, INK, width + 2, cv.LINE_AA)
    cv.polylines(image, lines, False, color, width, cv.LINE_AA)


def label_image(image, tags):
    """用 OpenCV 标注编号、角色和尺寸。选遮挡方块最少的位置。"""
    h, w = image.shape[:2]
    scale = max(0.4, w / 1750)
    font = cv.FONT_HERSHEY_SIMPLEX
    occupied = [cv.boundingRect(box) for box, _, _ in tags]
    for box, text, color in tags:
        x, y, bw, bh = cv.boundingRect(box)
        (tw, th), baseline = cv.getTextSize(text, font, scale, 1)
        tw, th = tw + 10, th + baseline + 8
        cx, cy = x + (bw - tw) // 2, y + (bh - th) // 2
        options = [(cx, y - th - 5), (cx, y + bh + 5), (x + bw + 5, cy), (x - tw - 5, cy)]
        rects = [(max(0, min(a, w - tw)), max(0, min(b, h - th))) for a, b in options]

        def overlap(point):
            a, b = point
            return sum(max(0, min(a + tw, u + du) - max(a, u)) *
                       max(0, min(b + th, v + dv) - max(b, v)) for u, v, du, dv in occupied)

        a, b = min(rects, key=overlap)
        occupied.append((a, b, tw, th))
        cv.rectangle(image, (a, b), (a + tw, b + th), INK, -1)
        cv.putText(image, text, (a + 5, b + th - baseline - 4), font, scale, color, 1, cv.LINE_AA)
    return image


def render(scene, order, radius, *, quick=True):
    image = scene.image.copy()
    width = max(2, round(image.shape[1] / 390))
    tags = []
    details = ""
    selected = {b.id for b in order}
    # 半径是基坐标中的毫米量。取料圆画在实测顶面，空地目标画在拟合桌面。
    if radius and scene.projection:
        for block in order or scene.blocks:
            _stroke(image, ring(scene, block.xy, block.top, radius), ORANGE, width)
    if len(order) == 3:
        base, middle, top = order
        moved = base.relocate_xy is not None
        target = replace(base, xy=base.relocate_xy) if moved else base
        if radius and scene.projection and quick:
            gap, _, required = tower_clearance(top, [target, stack_on(target, middle)], radius)
            _stroke(image, ring(scene, top.xy, top.top, required), PINK, width, dashed=True)
            details = (f"末端 R {radius:g} mm · 第三块中心到预计塔边 {gap:.1f} mm"
                       f" · 要求 > {required:.1f} mm · 余量 {gap-required:.1f} mm")
        if moved:
            z = float(scene.table[:2] @ target.xy + scene.table[2])
            angle = np.radians(base.angle)
            u, v = np.cos(angle), np.sin(angle)
            corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * base.side / 2
            box = project(scene, target.xy + corners @ [[u, v], [-v, u]], z)
            if radius:
                _stroke(image, ring(scene, target.xy, z, radius), ORANGE, width)
            start, end = project(scene, base.xy, base.top)[0], project(scene, target.xy, z)[0]
            direction = end - start
            travel = np.linalg.norm(direction)
            if travel > 0:
                unit = direction / travel
                tail = start + unit * min(0.3 * travel, np.linalg.norm(base.box[0] - start))
                tip = end - unit * min(0.3 * travel, np.linalg.norm(box[0] - end))
                cv.arrowedLine(image, np.rint(tail).astype(np.int32), np.rint(tip).astype(np.int32),
                               GOLD, width, cv.LINE_AA, tipLength=0.25)
            cv.drawContours(image, [box], -1, GOLD, width + 1, cv.LINE_AA)
            tags.append((box, "Target", GOLD))
        else:
            end = project(scene, base.xy, base.top)[0]
        cv.drawMarker(image, end, INK, cv.MARKER_CROSS, width * 14, width + 3, cv.LINE_AA)
        cv.drawMarker(image, end, GOLD, cv.MARKER_CROSS, width * 14, width, cv.LINE_AA)

        roles = ("Base" if moved else "Base (fixed)", "Middle", "Top")
    else:
        roles = ()
    for index, (obj, role) in enumerate(zip(order, roles), 1):
        color = GOLD if index == 1 and len(order) == 3 else BLUE
        cv.drawContours(image, [obj.box], -1, color, width + 1, cv.LINE_AA)
        tags.append((obj.box, f"#{obj.id} {role}  {obj.side:.1f}", color))
    for obj in scene.blocks:
        if obj.id not in selected:
            cv.drawContours(image, [obj.box], -1, MINT, width, cv.LINE_AA)
            tags.append((obj.box, f"#{obj.id}  {obj.side:.1f} mm", MINT))
    return image, tags, details
