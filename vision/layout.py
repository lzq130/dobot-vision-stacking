"""快捷模式取放点的水平间距和空地选址。所有长度单位为 mm。"""
from dataclasses import replace

import cv2 as cv
import numpy as np

from vision.coordinate import camera_pose, require


class SelectionError(RuntimeError):
    """本次视觉观测不足以选块或匹配已选物块，可以在原位重新采图。"""


def local_xy(xy, block):
    a = np.radians(block.angle)
    u, v = np.cos(a), np.sin(a)
    return (xy - block.xy) @ np.array([[u, -v], [v, u]])


def edge_distance(xy, block):
    """点到旋转方块的最近距离，计入棱角和尺寸。"""
    local = local_xy(xy, block)
    return np.linalg.norm(np.maximum(abs(local) - block.side / 2, 0), axis=-1)


def footprint(side):
    return max(0.85 * side, side / np.sqrt(2) + 5)


def size_tolerance(largest):
    return min(4.0, 0.10 * largest)


def same_size(a, b):
    """仅用于快捷模式排序。尺寸档以档内最大边长为准，保留实测高度。"""
    return abs(a - b) <= size_tolerance(max(a, b)) + 1e-6


def size_order_ok(sides, c):
    if "visible_area" not in c:
        return sides[0] >= sides[1] >= sides[2]
    large, mid, small = sorted(sides, reverse=True)
    if same_size(large, small):
        return True
    if same_size(large, mid):
        return sides[2] == small
    return sides[0] == large and (sides[1] >= sides[2] or same_size(mid, small))


def crowded_base(order, c):
    # 只要任一方向的中心到外缘间距不足，二者都属于靠近的一对。
    base, mid, top = order
    for other in (mid, top):
        for a, b in ((base, other), (other, base)):
            if edge_distance(a.xy, b) <= max(footprint(a.side), c["tool_radius"] + 5):
                return True
    return False


def face_polygon(block):
    """同层用顶面四角，模拟搬运后按新中心和旋转角重建轮廓。"""
    if block.face_local is None:
        return cv.boxPoints((tuple(map(float, block.xy)), (float(block.side),) * 2, float(block.angle)))
    a = np.radians(block.angle)
    rot = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    return (block.xy + block.face_local @ rot).astype(np.float32)


def square_gap(a, b):
    """两个凸四边形的最近边缘距离，接触或相交时为零。"""
    pa, pb = face_polygon(a), face_polygon(b)
    if cv.intersectConvexConvex(pa, pb)[0] > 0:
        return 0.0
    gap = min(-cv.pointPolygonTest(poly, tuple(map(float, p)), True)
              for poly, vertices in ((pa, pb), (pb, pa)) for p in vertices)
    return max(0.0, gap)


def pickup_issue(block, z, others, c):
    """同高或较低的桌面邻块按实际朝向比较边缘。高出取放面的物体另查末端。"""
    contact = z + c["quick_z_offset"]
    for other in others:
        rise = max(other.height, other.top - c["table_z"]) - contact
        if other.layer == 1 and rise <= 3:
            if square_gap(block, other) <= 0:
                return f"与 #{other.id} 的方块轮廓接触或重叠"
            continue
        radius = max(footprint(block.side), c["tool_radius"] + 5)
        gap = edge_distance(block.xy, other)
        if gap <= radius:
            return (f"中心距 #{other.id} 第{other.layer}层外缘 {gap:.1f} mm，"
                    f"需要超过 {radius:.1f} mm（差 {radius-gap:.1f} mm）")
    return ""


def tower_clearance(src, tower, radius):
    """预览与执行共用同一套两层塔边距判据，单位 mm。"""
    gap, layer = min((edge_distance(src.xy, b), b.layer) for b in tower)
    return gap, layer, max(footprint(src.side), radius + 5)


def transfer_issue(scene, src, tower, c):
    """包含被塔顶遮住的下层。取料时全部算入，放置时排除支撑层。"""
    excluded = {src.id, *(b.id for b in tower)}
    rest = [b for b in scene.blocks if b.id not in excluded]
    rest_for_pick = rest
    if len(tower) >= 2:
        # 叠好两层后，无条件按整座塔的平面轮廓避让，包括被遮住的底座。
        gap, layer, required = tower_clearance(src, tower, c["tool_radius"])
        if gap <= required:
            return (f"抓取 #{src.id} 时距两层塔第{layer}层外缘 {gap:.1f} mm，"
                    f"需要超过 {required:.1f} mm")
    else:
        rest_for_pick = rest + list(tower)
    issue = pickup_issue(src, src.side, rest_for_pick, c)
    if issue:
        return f"抓取 #{src.id} 时{issue}"
    if tower:
        placed = replace(src, xy=tower[0].xy, angle=tower[0].angle)
        issue = pickup_issue(placed, tower[-1].height + src.side, rest, c)
        if issue:
            return f"放置 #{src.id} 时{issue}"
    return ""


def simulate(scene, order, c):
    base, mid, top = order
    if base.relocate_xy is not None:
        issue = transfer_issue(scene, base, [], c)
        if issue:
            return issue
        base = replace(base, xy=base.relocate_xy)
    issue = transfer_issue(scene, mid, [base], c)
    if issue:
        return issue
    stacked = replace(mid, xy=base.xy, angle=base.angle, layer=2,
                      below=base.side, top=base.top + mid.side)
    # 移走中层原位置的物块，把它加入模拟塔。
    return transfer_issue(scene, top, [base, stacked], c)


def table_room(scene, c):
    """2 mm 网格。没有实测桌面或者有凸起的格子不能承托底座。"""
    left, right, low, high = c["bounds"]
    origin = np.array([left, low])
    shape = (np.ceil(([right, high] - origin) / 2).astype(int) + 1)[::-1]
    grid = np.zeros(shape, np.uint8)
    p = scene.xyz[scene.ok]
    residual = p[:, 2] - (p[:, :2] @ scene.table[:2] + scene.table[2])
    i, j = np.rint((p[:, :2] - origin) / 2).astype(int).T
    grid[j, i] = 1
    off = abs(residual) > 3
    grid[j[off], i[off]] = 0
    grid[[0, -1], :] = 0
    grid[:, [0, -1]] = 0
    room = cv.distanceTransform(grid, cv.DIST_L2, cv.DIST_MASK_PRECISE) * 2
    return origin, room


def tower_view(scene, c, order):
    """塔顶高度处的相机视野。原位和空地方案都需要能够复拍完整塔顶。"""
    lens = camera_pose(np.asarray(c["observe"]), c)[:3, 3]
    area = c["visible_area"]
    depth = lens[2] - (area @ scene.table[:2] + scene.table[2])
    top_z = c["table_z"] + sum(b.side for b in order)
    if top_z >= lens[2]:
        return None
    return (lens[:2] + (area - lens[:2]) * ((lens[2] - top_z) / depth)[:, None]).astype(np.float32)


def empty_sites(scene, c, order, table):
    base = order[0]
    fixed = base.relocate_xy
    origin, room = table
    if fixed is None:
        sites = origin + 12 * np.argwhere(room[::6, ::6] > 0)[:, ::-1]
    else:
        sites = np.asarray([fixed])
    if not len(sites):
        return
    u, v = np.rint((sites - origin) / 2).astype(int).T
    if fixed is not None and not (0 <= u[0] < room.shape[1] and 0 <= v[0] < room.shape[0]):
        return
    required = max(footprint(base.side), c["tool_radius"] + 5)
    gap = np.minimum.reduce([edge_distance(sites, b) for b in scene.blocks])
    valid = (gap > required) & (room[v, u] > footprint(base.side) + 2)
    area = c["visible_area"]
    view = tower_view(scene, c, order)
    if view is None:
        return
    view_margin = footprint(max(b.side for b in order)) + 5
    # 先选有足够实测支撑、邻块余量充足的位置。余量达到 20 mm 后再优先短搬运。
    reserve = np.minimum(gap - required, room[v, u] - footprint(base.side) - 2)
    travel = np.linalg.norm(sites - base.xy, axis=1)
    if c.get("continuous"):
        # 底座送来一次，中层、顶层各往返一次，最后空载返回观察位。
        for src in order[1:]:
            travel += 2 * np.linalg.norm(sites - src.xy, axis=1)
        travel += np.linalg.norm(sites - np.asarray(c["observe"])[:2, 3], axis=1)
        travel /= 6
    score = np.minimum(reserve, 20) - 0.1 * travel
    for k in np.argsort(-score):
        xy = sites[k]
        point = tuple(map(float, xy))
        if (valid[k] and cv.pointPolygonTest(area, point, True) > required
                and cv.pointPolygonTest(view, point, True) > view_margin):
            yield xy


def layouts(scene, orders, c, locked, log=None):
    """优先在原位完成。仅当原位组合都无法执行时才增加一次搬运。"""
    require(c.get("tool_radius", 0) > 0, "请先填写实测末端半径")
    orders = list(orders)
    reason = ""
    first_base = None
    rejected = []
    for order in orders:
        if order[0].relocate_xy is not None:
            continue
        if not locked and crowded_base(order, c):
            reason = reason or "大尺寸档中没有独立底座，两层塔与邻块过近"
            continue
        view = tower_view(scene, c, order)
        if view is None or cv.pointPolygonTest(view, tuple(map(float, order[0].xy)), True) <= footprint(order[2].side):
            reason = reason or "原位塔顶靠近画面边缘，无法完整复拍"
            continue
        issue = simulate(scene, order, c)
        if not issue:
            yield order
        elif first_base is None or first_base.id == order[0].id:
            first_base = order[0]
            if issue not in rejected:
                rejected.append(issue)
            reason = f"原位底座候选 #{first_base.id}{first_base.color}块 · " + "；".join(rejected)
    if locked and orders[0][0].relocate_xy is None:
        require(not reason, reason + "，请重新预览")
        return
    if not locked and log and reason:
        log(f"原位方案不适用 · {reason}，尝试先搬底座")
    table = None
    found = False
    has_site = False
    relocation_issue = ""
    for base, mid, top in orders:
        issue = transfer_issue(scene, base, [], c)
        if issue:
            relocation_issue = relocation_issue or issue
            continue
        if table is None:
            table = table_room(scene, c)
        for xy in empty_sites(scene, c, (base, mid, top), table):
            has_site = True
            alt = (replace(base, relocate_xy=xy), mid, top)
            issue = simulate(scene, alt, c)
            if not issue:
                found = True
                yield alt
            else:
                reason = reason or issue
    if not found and (reason or relocation_issue or locked):
        details = [reason] if reason else []
        if relocation_issue and table is None:
            details.append("搬底座也太近，" + relocation_issue)
        elif has_site:
            details.append("有可用空地，但移位方案的取放间距仍不足")
        else:
            details.append("没有可用空地")
        raise SelectionError("。".join(details) + "，请分开放置")
