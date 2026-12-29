from dataclasses import replace
import cv2 as cv
import numpy as np
from .block_detector import masks, same_color
from .depth_processor import cloud
from .coordinate import require, delta


def check_tabletop(scene, supports=()):
    """检查可见桌面上未被方块轮廓解释的成片凸起，不用于判断人员安全。"""
    a, b, z = scene.table
    x, y, h = scene.xyz.transpose(2, 0, 1)
    raised = scene.ok & (h - (a * x + b * y + z) > 12)
    points = scene.xyz[raised]
    known = np.zeros(len(points), bool)
    for obj in (*scene.blocks, *supports):
        angle = np.radians(obj.angle)
        u, v = np.cos(angle), np.sin(angle)
        xy = (points[:, :2] - obj.xy) @ np.array([[u, -v], [v, u]])
        known |= (np.max(abs(xy), axis=1) <= obj.side / 2 + 5) & (points[:, 2] <= obj.top + 5)
    raised[raised] = ~known
    mask = cv.morphologyEx(raised.astype(np.uint8), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    stats = cv.connectedComponentsWithStats(mask)[2][1:]
    if len(stats):
        x, y, w, h, area = stats[stats[:, cv.CC_STAT_AREA].argmax()]
        require(area < 200, f"画面内有未识别的凸起（中心约 {x+w//2}, {y+h//2} px），请检查该处物体")


def local(xyz, obj):
    a = np.radians(obj.angle)
    u, v = np.cos(a), np.sin(a)
    return (xyz[:, :, :2] - obj.xy) @ np.array([[u, -v], [v, u]])


def appearance(image, source, cfg):
    if not source.bgr:
        return dict(masks(image, cfg))[source.color]
    tone = np.asarray(source.bgr, dtype=float)
    return cv.inRange(image, tone - 55, tone + 55) > 0


def carried(frame, world, source, cfg):
    """以实测吸盘中心和转角预测持物顶面。"""
    xyz, ok = cloud(frame, world, cfg)
    xy = local(xyz, source)
    side = source.side
    color = appearance(frame.image, source, cfg)
    inside = ok & (np.max(abs(xy), axis=2) < 0.46 * side)
    top = inside & color & (abs(xyz[:, :, 2] - source.top) < 3.5)
    require(
        top.sum() >= 80 and np.min(np.ptp(xy[top], axis=0)) > 0.48 * side,
        "未确认方块仍随吸盘移动，可能掉落或被遮挡",
    )


def trial(frame, world, source, cfg):
    """只接受试提高度处可辨识的同色顶面和原足迹中新露出的桌面。"""
    xyz, ok = cloud(frame, world, cfg)
    xy = local(xyz, source)
    side = source.side
    inside = ok & (np.max(abs(xy), axis=2) < 0.46 * side)
    color = appearance(frame.image, source, cfg)
    z = xyz[:, :, 2]
    expected = cfg["table_z"] + side
    lifted = inside & color & (abs(z - expected - cfg["lift"]) < 3.5)
    original = inside & color & (abs(z - source.top) < 3.5)
    floor = inside & ~color & (abs(z - cfg["table_z"]) < 4)
    require(
        lifted.sum() >= 80 and np.min(np.ptp(xy[lifted], axis=0)) > 0.48 * side,
        "试提未确认同色顶面随动，可能空吸、遮挡或处于深度盲区",
    )
    require(
        floor.sum() >= 25
        and np.ptp(xy[floor], axis=0).max() > side * 0.25
        and original.sum() < max(12, lifted.sum() * 0.08),
        "试提未确认原位露出桌面，停止搬运",
    )


class PlacementError(RuntimeError):
    """仅表示本次图像未能证实放置结果，不包含通信、控制器或运动故障。"""


def _verify(ok, message):
    if not ok:
        raise PlacementError(message)


def recover_top(scene, expected, cfg):
    """全图分割漏掉塔顶时，用目标附近的实测点云独立恢复顶面。"""
    side = expected.side
    if any(np.linalg.norm(o.xy - expected.xy) < side / 2 for o in scene.blocks):
        return False
    z = scene.xyz[:, :, 2]
    mask = (scene.near(expected.xy, side) &
            (abs(z - (cfg["table_z"] + expected.height)) <= 4) &
            appearance(scene.image, expected, cfg))
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return False
    index = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    pixels = labels == index
    if stats[index, cv.CC_STAT_AREA] < 80:
        return False
    p = scene.xyz[pixels]
    xy = np.ascontiguousarray(p[:, :2], dtype=np.float32)
    center, widths, angle = cv.minAreaRect(xy)
    if (np.linalg.norm(center - expected.xy) >= side / 2
            or max(abs(np.array(widths) - side)) > max(3, 0.14 * side)
            or cv.contourArea(cv.convexHull(xy)) < 0.85 * np.prod(widths)):
        return False
    # 既要有完整轮廓，也要有足够的内部实测点，不能用薄框或剩余边缘代替塔顶。
    uv = cv.findNonZero(pixels.astype(np.uint8))
    rect = cv.minAreaRect(uv)
    top = float(np.median(p[:, 2]))
    if (len(p) < 0.75 * np.prod(rect[1]) or np.mean(abs(p[:, 2] - top) <= 3) < 0.9):
        return False
    recovered = replace(expected, xy=np.asarray(center), angle=float(delta(angle)), top=top,
                        bgr=tuple(map(int, np.median(scene.image[pixels], axis=0))),
                        box=np.rint(cv.boxPoints(rect)).astype(np.int32))
    scene.blocks.append(recovered)
    return True


def placed(scene, source, base, cfg, *, center_limit=3):
    side = source.side
    area = scene.near(source.xy, side * 0.36)
    _verify(
        area.sum() > 60 and np.mean(abs(scene.xyz[area, 2] - cfg["table_z"]) < 4) > 0.9,
        "取料点未清空或不可见",
    )
    found = [
        o
        for o in scene.blocks
        if np.linalg.norm(o.xy - base.xy) <= center_limit
        and o.layer == base.layer + 1
        and same_color(o, source)
    ]
    if not found:
        label = f"未确认新增层（第 {base.layer + 1} 层）"
        if not scene.blocks:
            raise PlacementError(label + "，画面未识别到方块")
        near = min(scene.blocks, key=lambda o: np.linalg.norm(o.xy - base.xy))
        raise PlacementError(
            f"{label}，最近候选 #{near.id}{near.color}块第{near.layer}层，"
            f"中心差 {np.linalg.norm(near.xy - base.xy):.2f} mm（需 ≤{center_limit:g}），"
            f"颜色{'匹配' if same_color(near, source) else '不匹配'}"
        )
    _verify(len(found) == 1, f"新增层匹配到 {len(found)} 个候选")
    obj = found[0]
    height_error = abs(obj.top - (cfg["table_z"] + base.height + side))
    rise_error = abs(obj.top - base.top - side)
    angle_error = abs(delta(obj.angle - base.angle))
    _verify(
        height_error <= 3 and rise_error <= 4 and angle_error <= 5,
        f"新增层偏差超限，顶高差 {height_error:.2f} mm（需 ≤3），"
        f"层高差 {rise_error:.2f} mm（需 ≤4），角差 {angle_error:.2f}°（需 ≤5）",
    )
    return replace(obj, id=source.id, side=side, below=base.height)
