import random
import cv2 as cv
from calibration.contact import check_contact, direct, motion_xyz, origin
from dataclasses import dataclass, replace
from itertools import combinations, permutations
import numpy as np
from scipy.optimize import isotonic_regression
from vision.coordinate import require, flange, delta
from vision.block_detector import same_color
from robot.robot_controller import PathRejected
from vision.layout import edge_distance, footprint, layouts, local_xy, SelectionError
from vision.layout import pickup_issue, same_size, size_order_ok, size_tolerance


@dataclass
class Step:
    label: str
    m: np.ndarray
    action: str = ""
    slow: bool = False
    kind: str = "L"
    quick_travel: bool = False
    samples: tuple = ()  # 仅在当前直线内部用于逆解和连续性检查


def contact_z(c):
    """快捷抓放用带符号补偿，其余模式沿用工作台压缩量。"""
    return origin(c) + c.get("quick_z_offset", -c["compression"])


def validate(c):
    require(-2 <= c.get("quick_z_offset", 0) <= 2, "Z 补偿范围为 -2 到 +2 mm")
    require(c.get("hand") is not None, "请先完成三维手眼标定")
    extra = (
        ("contact_pose", "contact_flange_z", "contact_joints") if direct(c) else ("tcp", "tcp_err")
    )
    visual = "visible_area" in c
    for k in ("bounds", "table_z", "visible_area" if visual else "radius", "observe", "observe_q", "hand", *extra):
        require(c.get(k) is not None, f"缺少配置 {k}，请先完成标定和示教")
        require(np.isfinite(c[k]).all(), f"参数无效 {k}")
    require(
        15 <= c["lift"] <= 25
        and 0 <= c["compression"] <= 2
        and 25 <= c["clearance"] <= 100
        and 1 <= c["contact_speed"] <= 10
        and 1 <= c["speed"] <= 60
        and 0.1 <= c["suction_s"] <= 5
        and 0.1 <= c["release_s"] <= 5
        and (visual or c["radius"] >= 17)
        and c["active"] in (0, 1)
        and c["output"] == 1,
        "尺寸、速度、半径、吸盘或试提参数越界",
    )
    obs = np.array(c["observe"])
    if direct(c):
        check_contact(c, obs)
        require(
            c["table_z"] < origin(c) and c.get("vision_plane") is not None, "请重新记录空桌观察位"
        )
    else:
        require(c["tcp_err"] <= 2, "工具标定精度未达标")
    require(
        obs[2, 2] < -0.9998 and motion_xyz(obs, c)[2] >= origin(c) + 20 + c["clearance"],
        "观察位须竖直向下且留有净空余量",
    )
    require(c["hand_err"] <= 3, "标定精度未达标")
    require(inside(motion_xyz(obs, c)[:2], c), "观察位投影超出安全工作区")
    for key in ("hand", "observe"):
        m = np.asarray(c[key])
        require(
            m.shape == (4, 4)
            and np.allclose(m[3], [0, 0, 0, 1])
            and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(m[:3, :3]), 1),
            "标定变换矩阵损坏",
        )


def inside(xy, c, margin=0):
    if "visible_area" in c:
        return cv.pointPolygonTest(c["visible_area"], tuple(map(float, xy)), True) >= margin
    l, r, b, t = c["bounds"]
    x, y = xy
    return min(x - l, r - x, y - b, t - y) >= c["radius"]


def clearance_issue(scene, obj, c, supports=(), *, planning=False):
    if "visible_area" in c:
        # 快捷模式只看画面边界与已识别物块的几何间距，不扫描周边深度点。
        side = max(o.side for o in (*supports, obj))
        margin = footprint(side)
        if not inside(obj.xy, c, margin):
            return "靠近画面边缘"
        # 三块规划由 layouts 按实际搬运顺序检查邻块，原地底座无需取料。
        if planning:
            return ""
        if obj.layer == 1 and not supports:
            others = [o for o in scene.blocks if o.id != obj.id]
            return pickup_issue(obj, obj.side, others, c)
        for other in scene.blocks:
            if other.id == obj.id:
                continue
            if edge_distance(obj.xy, other) <= margin:
                return f"与 #{other.id}{other.color}块太近，请分开放"
        return ""

    radius = c["radius"]
    if not inside(obj.xy, c):
        return "超出工作区余量"
    if radius < 0.85 * obj.side:
        return "包络半径不足"
    p = scene.xyz[scene.near(obj.xy, radius)]
    # 小块下方可露出大块的边缘，只排除已知层轮廓内且不高于该层的点。
    outside = np.ones(len(p), bool)
    for block in (*supports, obj):
        inside_face = np.max(abs(local_xy(p[:, :2], block)), axis=1) <= block.side / 2 + 2
        outside &= ~(inside_face & (p[:, 2] <= block.top + 3))
    ring = p[outside]
    if len(ring) < 30:
        return "周围有效深度不足"
    rel = ring[:, :2] - obj.xy
    high = ring[:, 2] > c["table_z"] + 9
    if high.sum() >= 8:
        return "工具包络内有高点，请检查物块周围"
    sectors = np.floor((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) * 4 / np.pi).astype(int) % 8
    if np.count_nonzero(np.bincount(sectors, minlength=8) >= 4) < 6:
        return "周围桌面可见范围不足"
    return ""


def clear(scene, obj, c, supports=()):
    return not clearance_issue(scene, obj, c, supports)


def candidates(scene, c):
    validate(c)
    good, rejected = [], []
    for obj in scene.blocks:
        if obj.layer != 1 or abs(obj.top - c["table_z"] - obj.side) > 3:
            issue = "非单层或顶高不符"
        else:
            issue = clearance_issue(scene, obj, c, planning=True)
        if issue:
            rejected.append(f"#{obj.id}{obj.color}块{issue}")
        else:
            good.append(obj)
    if len(good) < 3:
        raise SelectionError(f"识别 {len(scene.blocks)} 块，可选 {len(good)} 块，不足 3 块" +
                             "".join(" · " + reason for reason in rejected))
    random.shuffle(good)
    if "visible_area" in c:
        nearest = {b.id: min(edge_distance(b.xy, x) for x in scene.blocks if x.id != b.id)
                   for b in good}
    # 洗牌后取三块。尺寸分档和孤立程度只改变组内顺序。
    for group in combinations(good, 3):
        orders = [o for o in permutations(group) if size_order_ok([b.side for b in o], c)]
        if "visible_area" in c:
            orders.sort(key=lambda o: (-nearest[o[0].id], -edge_distance(o[2].xy, o[0])))
        yield from orders


def stack_on(base, src):
    """预测新塔顶。规划、预览和落位复检共用同一组层高。"""
    return replace(src, xy=base.xy, angle=base.angle, layer=base.layer + 1,
                   below=base.height, top=base.top + src.side)


def empty_support(base, c):
    return replace(base, id=0, xy=base.relocate_xy, top=c["table_z"], layer=0,
                   below=0, relocate_xy=None)


def height_error(c):
    if "visible_area" in c:
        return "横移高度不足以容纳三层塔高和预留间距，请核对观察位"
    return "叠塔或搬运路径净空不足，请核对观察位"


def fits(order, c, scene):
    base, middle, top = order
    high = c.get("travel_z", motion_xyz(np.asarray(c["observe"]), c)[2])
    available = high - max(origin(c), contact_z(c)) - c["clearance"]
    if base.height + middle.side + top.side > available + 1e-6:
        return False
    if "visible_area" in c:
        return base.relocate_xy is None or 2 * base.side <= available + 1e-6
    highest = np.max(scene.xyz[scene.ok, 2], initial=c["table_z"]) - c["table_z"]
    return highest + middle.side <= available


def route(base, src, c, *, pick_yaw=0.0, keep_yaw=False, approach_z=None):
    obs = np.asarray(c["observe"])
    down = obs[:3, :3]
    tcp = [0, 0, 0] if direct(c) else c["tcp"]
    high = c.get("travel_z", motion_xyz(obs, c)[2])
    approach = high if approach_z is None else approach_z
    side = src.side
    # 物块只跟随吸住之后的相对转角，法兰朝向则相对于观察位。
    angle = pick_yaw + delta(base.angle - src.angle)
    require(src.layer == 1 and base.layer in (0, 1, 2), "取放层数无效")
    pick = contact_z(c) + side
    require(base.side >= side or ("visible_area" in c and same_size(base.side, side)),
            "支撑面小于待放物块，请重新选块")
    place = contact_z(c) + base.height + side
    require(
        abs(src.top - c["table_z"] - side) <= 3
        and abs(base.top - c["table_z"] - base.height) <= 3,
        "实测接触高度与桌高、边长不符，请检查深度与标定",
    )
    require(high + 1e-6 >= max(place, pick + side) + c["clearance"]
            and approach + 1e-6 >= pick + c["lift"], "观察位高度不足")
    require(inside(src.xy, c) and inside(base.xy, c), "目标超出工作区")

    def at(o, z, a=pick_yaw):
        return flange([*o.xy, z], down, tcp, a)

    steps = [
        Step("取料上方", at(src, approach)),
        Step("接近方块", at(src, pick + c["lift"])),
        Step("接触并吸气", at(src, pick), "on", True),
        Step("低速提起" if "quick_z_offset" in c else "低速试提", at(src, pick + c["lift"]), "verify", True),
        Step("垂直提升", at(src, high), "carry"),
        Step("调整朝向", at(src, high, angle)),
        Step("移至底座上方", at(base, high, angle), "carry"),
        Step("接近堆叠面", at(base, place + 15, angle)),
        Step("放置并释放", at(base, place, angle), "off", True),
        Step("低速撤离", at(base, place + 15, angle), slow=True),
        Step("退出堆叠区", at(base, high, angle)),
    ]
    if not keep_yaw:
        steps.append(Step("恢复观察朝向", at(base, high, 0)))
    steps.append(Step("返回观察位", obs))
    return steps


def join_routes(paths):
    """在横移高度连接各次搬运，只保留最后一次回观察位。"""
    joined = list(paths[0])
    for path in paths[1:]:
        # 前一段末尾已竖直退出，衔接横移不同时转动手腕。
        require(np.allclose(joined[-2].m[:3, :3], path[0].m[:3, :3])
                and abs(joined[-2].m[2, 3] - path[0].m[2, 3]) < 1e-6,
                "连续搬运衔接处的横移高度或朝向不一致")
        joined[-1] = replace(path[0], label="直达下一取料点上方")
        joined.extend(path[1:])
    return joined


def continuous(c):
    return "visible_area" in c and "quick_z_offset" in c and c.get("continuous", False)


def travel_floor(order, scene, c, *, before_top=False):
    """法兰横移下限。携块时同时留出预计塔高和其他桌面物块所需的净空。"""
    base, middle, top = order
    height = base.height + middle.side + (0 if before_top else top.side)
    if base.relocate_xy is not None:
        height = max(height, 2 * base.side)
    if continuous(c):
        tallest = max(max(b.height, b.top - c["table_z"]) for b in scene.blocks)
        carried = order if base.relocate_xy is not None else (middle, top)
        # 复拍融合后的中层边长可能比当前帧最高块略大。
        height = max(height, tallest + max(b.side for b in carried), 2 * middle.side)
    return max(origin(c), contact_z(c)) + height + c["clearance"]


def stack_routes(base, middle, top, c):
    """预览、倒计时后预检和连续执行共用同一条衔接路线。"""
    paths = []
    # 首次进场和最终退场仍用三层高度。只在吸住顶块后的竖直提升中切换横移面。
    early_z = c.get("early_z") if continuous(c) and direct(c) else None
    early = dict(c, travel_z=early_z) if early_z is not None else c
    entry = c.get("travel_z")
    if base.relocate_xy is not None:
        paths.append(route(empty_support(base, c), base, early, approach_z=entry))
        base = replace(base, xy=base.relocate_xy, relocate_xy=None)
        entry = early_z
    keep = continuous(c) and direct(c) and c.get("keep_yaw", False)
    top_pick = delta(base.angle - middle.angle) if keep else 0.0
    paths.append(route(base, middle, early, keep_yaw=keep, approach_z=entry))
    paths.append(route(stack_on(base, middle), top, c, pick_yaw=top_pick, approach_z=early_z))
    return [join_routes(paths)] if continuous(c) else paths


def motion_steps(path, c):
    """每个实际动作只生成一个目标，额外采样点留给控制器预检。"""
    if "travel_z" not in c:
        return path
    obs = np.asarray(c["observe"])
    via = obs.copy()
    via[2, 3] = c["travel_z"]
    # 仅空载首尾允许直线斜行，整段均不低于横移面。带块、取放和转向保持分离。
    if via[2, 3] < obs[2, 3] and not (continuous(c) and c.get("direct_ends", False)):
        path = [Step("竖直降至横移高度", via), *path[:-1], Step("水平回到观察点下方", via), path[-1]]
    steps = []
    prev = obs
    for step in path:
        delta_xyz = step.m[:3, 3] - prev[:3, 3]
        length = np.linalg.norm(delta_xyz)
        travel = not step.slow and length > 0.05
        n = int(np.ceil(length / 60)) if travel and step.kind == "L" else 1
        samples = []
        for i in range(1, n):
            mid = prev.copy()
            mid[:3, 3] += delta_xyz * (i / n)
            samples.append(Step(step.label + "（分段）", mid, quick_travel=True))
        steps.append(replace(step, quick_travel=travel, samples=tuple(samples)))
        prev = step.m
    return steps


def plan(scene, c, robot, *, selection=None, log=None, initial_scene=None):
    last = ""
    attempts = 0
    orders = [confirm_selection(scene, selection, c, initial_scene)] if selection else candidates(scene, c)
    if "visible_area" in c:
        orders = layouts(scene, orders, c, bool(selection), log)
    for base, a, b in orders:
        trial = c.copy()
        floor = travel_floor((base, a, b), scene, trial)
        if continuous(trial):
            ceiling = float(trial["observe"][2][3])
            if ceiling + 1e-6 < floor:
                last = height_error(trial)
                continue
            # 先试按塔高向上取整的横移面，预检不通过时仍能试原来的分段进出路线。
            trial["travel_z"] = min(ceiling, float(np.ceil(floor / 10) * 10))
            trial["early_z"] = None
            if direct(trial):
                early_floor = travel_floor((base, a, b), scene, trial, before_top=True)
                early_z = float(np.ceil(early_floor / 10) * 10)
                if early_z < trial["travel_z"]:
                    trial["early_z"] = early_z
            trial["direct_ends"] = True
            mid_turn, top_turn = delta(base.angle - a.angle), delta(base.angle - b.angle)
            # 反向时两次转角可抵消，累计偏转不超过原来的最大偏转。
            trial["keep_yaw"] = (direct(trial) and min(mid_turn, top_turn) < -0.05
                                 and max(mid_turn, top_turn) > 0.05)
        elif initial_scene is not None and "travel_z" in trial:
            # 倒计时复拍可能略微抬高原来恰好贴着下限的横移面。
            trial["travel_z"] = min(c["observe"][2][3], max(trial["travel_z"], floor))
        while attempts < 24:
            if not fits((base, a, b), trial, scene):
                last = height_error(trial)
                break
            attempts += 1
            paths = stack_routes(base, a, b, trial)
            try:
                robot.check([s for path in paths for s in motion_steps(path, trial)])
            except PathRejected as e:
                last = str(e)
                if "travel_z" not in trial:
                    break
                z = trial["travel_z"]
                if continuous(trial) and trial["early_z"] is not None:
                    trial["early_z"] = None
                    if log:
                        log(f"{last}，改试统一横移 Z {z:.1f} mm")
                    continue
                if continuous(trial) and trial["keep_yaw"]:
                    trial["keep_yaw"] = False
                    if log:
                        log(f"{last}，改试中层放置后恢复观察朝向")
                    continue
                if continuous(trial) and trial["direct_ends"]:
                    trial["direct_ends"] = False
                    if not e.step.label.startswith(("取料上方", "返回观察位")):
                        trial["travel_z"] = ceiling
                    if log:
                        log(f"{last}，改试分段进出，横移 Z {trial['travel_z']:.1f} mm")
                    continue
                if z <= floor + 0.05 or e.step.m[2, 3] < z - 0.05:
                    break
                trial["travel_z"] = max(floor, z - 10)
                if log:
                    log(f"{last}，改试横移 Z {trial['travel_z']:.1f} mm")
                continue
            if "travel_z" in trial:
                c["travel_z"] = trial["travel_z"]
                if continuous(trial):
                    c["early_z"] = trial["early_z"]
                    c["direct_ends"] = trial["direct_ends"]
                    c["keep_yaw"] = trial["keep_yaw"]
                    if log:
                        mode = "空载首尾直达" if c["direct_ends"] else "分段进出"
                        log(f"连续路径 · {mode}，顶层横移下限 {floor:.2f} mm，预留净空 {c['clearance']:g} mm")
                        if c["early_z"] is not None:
                            legs = 8 if base.relocate_xy is not None else 4
                            saved_mm = legs * (c["travel_z"] - c["early_z"])
                            log(f"分层横移 · 前段 Z {c['early_z']:.1f} mm，顶层 Z {c['travel_z']:.1f} mm，"
                                f"比统一高度少升降 {saved_mm:.1f} mm")
                        pick = mid_turn if c["keep_yaw"] else 0.0
                        saved = 2 * min(abs(mid_turn), abs(top_turn)) if c["keep_yaw"] else 0.0
                        log(f"转向计划 · 中层 {mid_turn:+.2f}°，顶层 {top_turn:+.2f}°，"
                            f"顶层取料朝向 {pick:+.2f}°，预计少转 {saved:.2f}°")
                if log:
                    if base.relocate_xy is not None:
                        x, y = base.relocate_xy
                        log(f"先搬底座 #{base.id} 至空地 XY ({x:.1f}, {y:.1f}) mm")
                    elif "visible_area" in c and selection is None:
                        largest = max(o.side for o in (base, a, b))
                        log(f"原位底座 #{base.id}{base.color} {base.side:.2f} mm，"
                            f"与最大块相差 {largest-base.side:.2f} mm，同档上限 {size_tolerance(largest):.2f} mm")
                    count = 3 if base.relocate_xy is not None else 2
                    label = "顶层横移" if c.get("early_z") is not None else "横移"
                    log(f"{count} 次搬运控制器预检通过，{label} Z {c['travel_z']:.1f} mm")
            return base, a, b
        if attempts >= 24:
            break
    raise RuntimeError("未找到可执行的组合 · " + last)


def _matched_blocks(scene, selection, c):
    # 只调整快捷叠放的待抓物块匹配，放置后的验收由 placed 单独判断。
    center_limit, angle_limit = (3, 6) if "quick_z_offset" in c else (2, 4)
    result = []
    for prev in selection:
        matches = [
            o
            for o in scene.blocks
            if same_color(o, prev)
            and abs(o.side - prev.side) < 2
            and np.linalg.norm(o.xy - prev.xy) < center_limit
            and abs(o.top - prev.top) < 3
            and abs(delta(o.angle - prev.angle)) < angle_limit
            and o.layer == 1
        ]
        label = f"预览后复核 #{prev.id}{prev.color}块"
        if not matches:
            if not scene.blocks:
                raise SelectionError(label + "失败，画面未识别到方块")
            near = min(scene.blocks, key=lambda o: np.linalg.norm(o.xy - prev.xy))
            raise SelectionError(
                f"{label}失败，最近候选 #{near.id}{near.color}块第{near.layer}层，"
                f"中心差 {np.linalg.norm(near.xy - prev.xy):.2f} mm（需 <{center_limit}），"
                f"边长差 {abs(near.side - prev.side):.2f} mm（需 <2），"
                f"顶高差 {abs(near.top - prev.top):.2f} mm（需 <3），"
                f"角差 {abs(delta(near.angle - prev.angle)):.2f}°（需 <{angle_limit}），"
                f"颜色{'匹配' if same_color(near, prev) else '不匹配'}"
            )
        if len(matches) != 1:
            raise SelectionError(f"{label}失败，匹配到 {len(matches)} 块")
        issue = clearance_issue(scene, matches[0], c, planning=len(selection) == 3)
        require(not issue, f"{label}失败，{issue}")
        result.append(replace(matches[0], id=prev.id, relocate_xy=prev.relocate_xy))
    return result


def confirm_selection(scene, selection, c, initial_scene=None):
    current = _matched_blocks(scene, selection, c)
    sides = [o.side for o in selection]
    if len(sides) == 3:
        require(size_order_ok(sides, c), "预选尺寸顺序无效")
    if initial_scene is not None:
        # 只在启动倒计时结束时融合两次实测。预览值不参与，抓取后不再改高度。
        initial = _matched_blocks(initial_scene, selection, c)
        averages = [(a.side + b.side) / 2 for a, b in zip(initial, current)]
        if "visible_area" in c:
            sides = np.round(averages, 2)
            if len(sides) == 3 and not size_order_ok(sides, c):
                raise SelectionError("复拍后尺寸超出同档范围，请重新预览")
        else:
            sides = isotonic_regression(averages, increasing=False).x.round(2)
    result = [replace(o, side=float(side)) for o, side in zip(current, sides)]
    if len(result) == 3 and initial_scene is None:
        require(fits(result, c, scene), height_error(c))
    return tuple(result)
