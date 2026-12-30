from time import perf_counter

import numpy as np
import cv2 as cv
from camera.realsense_camera import registered
from calibration.contact import direct, motion_xyz, origin, static_flange, vertical, visual_tip
from dataclasses import replace
from robot.suction import suction
from vision.coordinate import require, apply, distance, delta, camera_pose
from vision.block_detector import measure_scene
from vision.verification import trial, placed, carried, check_tabletop, PlacementError, recover_top
from planner import Step, validate, route, plan, confirm_selection, stack_on, clear, motion_steps
from planner import continuous, empty_support, SelectionError, stack_routes
from vision.layout import transfer_issue

AUTO_TILT_LIMIT_DEG = 25.0


def check_home_height(c, pose):
    """记录和回程采用同一高度下限，重记接触 Z 后也要重新核对。"""
    require(direct(c), "缺少有效接触 Z，请先按 c 记录桌面高度")
    require(25 <= c["clearance"] <= 100, "原点净空配置越界")
    minimum = origin(c) + 20 + c["clearance"]
    require(pose[2, 3] >= minimum,
            f"原点高度不足，法兰 Z {pose[2, 3]:.4f} mm，最低要求 {minimum:.4f} mm")


def check_home_start(reference, pose, joints):
    """等待确认和倒计时期间沿用相同的起点偏差判据。"""
    start, start_q = reference
    d, angle = distance(start, pose)
    require(d <= 0.05 and angle <= 0.05 and np.max(abs(joints - start_q)) < 0.5,
            "起始位姿或关节发生变化，已取消回原点，请重新按 h 核对")


def flange_tilt(m):
    """返回法兰 Z 轴偏离竖直向下的角度。"""
    return float(np.degrees(np.arccos(np.clip(-m[2, 2], -1.0, 1.0))))


def downward_rotation(m):
    """把法兰 Z 轴校正到向下，同时保留当前绕 Z 轴的旋转。"""
    rotation = np.asarray(m, dtype=float)[:3, :3]
    x = rotation[:, 0].copy()
    x[2] = 0.0
    length = np.linalg.norm(x)
    require(length > 1e-6, "无法保持当前绕 Z 轴的旋转")
    x /= length
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def home_flange(robot, cfg):
    """核对空载、静止和反馈，但允许回程起点有小角度倾斜。"""
    require(cfg.get("output") == 1 and cfg.get("active") in (0, 1), "请检查吸盘输出配置")
    robot.guard(True)
    require(not robot.output(), "请先确认空载并关闭吸气")
    before = robot.current()
    robot.delay(0.25)
    m = robot.current()
    require(not robot.output(), "吸盘状态发生变化")
    state = robot.guard(True)
    for other in (before, state.flange):
        d, a = distance(other, m)
        require(d <= 0.05 and a <= 0.05, "法兰未静止或反馈不一致")
    return m, state.joints


def correct_flange_tilt(robot, cam, c, log):
    """抓取启动时只校正法兰 Z 轴方向并保留绕 Z 轴旋转。"""
    actual = robot.current()
    tilt = flange_tilt(actual)
    if tilt <= 0.2:
        return False
    require(tilt <= AUTO_TILT_LIMIT_DEG,
            f"当前法兰倾斜 {tilt:.2f}°，超过自动校正上限 {AUTO_TILT_LIMIT_DEG:.1f}°，请手动校正后重新启动")
    target = actual.copy()
    target[:3, :3] = downward_rotation(actual)
    item, = robot.check([Step("自动校正法兰姿态", target)])
    start_q = robot.guard(True).joints.copy()
    already_active = robot.active
    if not already_active:
        robot.start(cam.check_stream)
    try:
        log(f"当前法兰倾斜 {tilt:.2f}°，自动校正法兰 Z 轴方向并保留绕 Z 轴旋转。3 秒后开始校正，按 Esc 停止。")
        robot.delay(3)
        now = robot.current()
        check_home_start((actual, start_q), now, robot.guard(True).joints)
        robot.move(item)
    finally:
        if not already_active:
            robot.finish()
    return True


def return_home(robot, cam, c, home, log, *, confirmed_start):
    """空载返回本次记录的高位原点。复用直线分段预检、运动监控和到位检查。"""
    require(home is not None, "缺少原点，禁止回原点")
    goal, goal_q = home
    vertical(goal)
    check_home_height(c, goal)
    require(1 <= c["speed"] <= 60 and 1 <= c["contact_speed"] <= 10, "速度配置越界")

    def read_start():
        cam.check_stream()
        require(registered(cam.last, c).serial == c["serial"], "标定相机不匹配")
        return home_flange(robot, c)

    # 复制反馈快照，避免倒计时期间设备更新同一块内存而掩盖位姿变化。
    start, start_q = (value.copy() for value in read_start())
    check_home_start(confirmed_start, start, start_q)
    tilt = flange_tilt(start)
    require(tilt <= AUTO_TILT_LIMIT_DEG,
            f"当前法兰倾斜 {tilt:.2f}°，超过自动校正上限 {AUTO_TILT_LIMIT_DEG:.1f}°，请手动校正后重新按 h")
    if tilt > 0.2:
        log(f"当前法兰倾斜 {tilt:.2f}°，在自动校正范围内，将在高位恢复原点姿态。")
    require(start[2, 3] >= origin(c) - 0.05, "当前位置低于接触 Z，请检查现场")
    # 不在低位斜行或转腕。先竖直撤离，再在两端较高处横移和调整朝向。
    high = max(start[2, 3], goal[2, 3])
    # 近桌面先低速撤离 15 mm。整段升高都用接触限速会超过驱动的单指令超时。
    retract = start.copy()
    if start[2, 3] < origin(c) + c["clearance"]:
        retract[2, 3] = min(start[2, 3] + 15, high)
    lift = start.copy()
    lift[2, 3] = high
    across = lift.copy()
    across[:2, 3] = goal[:2, 3]
    turn = goal.copy()
    turn[2, 3] = high
    path = []
    last = start
    for step in (Step("低速撤离", retract, slow=True), Step("竖直提升", lift),
                 Step("高位横移", across), Step("恢复原点朝向", turn), Step("竖直回原点", goal)):
        d, angle = distance(last, step.m)
        if d > 0.05 or angle > 0.05:
            path.append(step)
            last = step.m
    if not path:
        require(np.max(abs(start_q - goal_q)) < 0.5, "原点关节角不一致")
        return "已在原点，未发送运动指令"
    steps = motion_steps(path, dict(observe=start, travel_z=start[2, 3]))

    def preflight():
        items = robot.check(steps)
        require(len(items) >= len(steps) and items[-1][0] is steps[-1], "回程预检不完整")
        require(np.max(abs(items[0][1] - start_q)) < 0.5, "回程预检起始关节发生变化")
        require(np.max(abs(items[-1][2] - goal_q)) < 0.5, "回程预检未到达原点关节角")
        return items

    preflight()
    log(f"回原点预检通过，横移高度 {high:.2f} mm。3 秒后真实运动，按 Esc 停止。")
    robot.delay(3)
    now, joints = read_start()
    check_home_start((start, start_q), now, joints)
    items = preflight()
    robot.start(cam.check_stream)
    for item in items:
        robot.guard(True)
        require(not robot.output(), "回原点时吸气已开启")
        log(item[0].label)
        robot.move(item, speed_limit=3 if item[0].slow else 30)
    actual, joints = read_start()
    d, angle = distance(actual, goal)
    require(d < 1 and angle < 0.5 and np.max(abs(joints - goal_q)) < 0.5, "未到达记录的原点")
    return f"已回原点 XYZ {actual[:3, 3].round(2)} mm"


def stationary(robot, cam, cfg):
    before = robot.current()
    f = cam.capture()
    after = robot.current()
    d, a = distance(before, after)
    require(d < 0.3 and a < 0.12, "采集期间机械臂发生移动")
    require(f.serial == cfg["serial"], "相机序列号变化，请重新标定")
    return registered(f, cfg), after


def observe(robot, cam, c, prev=(), expected=None):
    validate(c)
    f, m = stationary(robot, cam, c)
    d, a = distance(m, np.array(c["observe"]))
    require(d < 1 and a < 0.5, "请先手动回到示教的观察位")
    sc = measure_scene(f, camera_pose(m, c), c, prev, expected)
    if "visible_area" not in c:
        tallest = max((o.height for o in sc.blocks), default=0)
        require(not np.any(sc.xyz[sc.ok, 2] > c["table_z"] + tallest + 8),
                "工作区存在高于已识别物块的障碍，请检查摆放和深度")
        require(motion_xyz(m, c)[2] >= origin(c) + tallest + c["clearance"], "观察位高度不足")
    return sc


class OutsideView(RuntimeError):
    """投影越界，区别于相机或标定无效。"""


def view_check(cam, step, src, c):
    # 只用于排除视野外目标。遮挡和深度盲区仍由真实试提验证。
    f = cam.last
    t = np.linalg.inv(camera_pose(step.m, c))
    r = src.side * 0.4
    a = np.radians(src.angle)
    corners = np.array([[-r, -r], [r, -r], [r, r], [-r, r]])
    footprint = corners @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + src.xy
    p = apply(t, np.c_[footprint, np.full(4, c["table_z"] + src.side + c["lift"])])
    require(np.all(p[:, 2] > 0), "吸盘位于相机后方，请核对标定及支架")
    u, v = cv.projectPoints(p, np.zeros(3), np.zeros(3), f.k, f.dist)[0].reshape(-1, 2).T
    require(np.isfinite([u, v]).all(), "试提投影无效")
    if min(u) <= 0 or min(v) <= 0 or max(u) >= f.z.shape[1] or max(v) >= f.z.shape[0]:
        raise OutsideView(
            f"试提顶面超出相机视野（预计中心 {u.mean():.0f}, {v.mean():.0f} px，"
            f"图像 {f.z.shape[1]}×{f.z.shape[0]}），无法确认吸附，停止搬运"
        )
    return np.rint(np.c_[u, v]).astype(np.int32), float(p[:, 2].mean())


def _quick_plan(robot, cam, c, scene, selection, log, show, initial=None):
    """只补拍一次，不重复运动，不更换预览时锁定的物块或空地。"""
    for attempt in range(2):
        try:
            order = plan(scene, c, robot, selection=selection, log=log, initial_scene=initial)
            return scene, order
        except SelectionError as exc:
            if attempt:
                raise
            log(f"{exc}，保持静止自动补拍一次")
            scene = observe(robot, cam, c, selection or ())
            show(scene, ())
            if "visible_area" not in c:
                check_tabletop(scene)
            require(all(o.layer == 1 for o in scene.blocks), "开始前请将所有方块单层摆放")


def _after_drop(robot, cam, c, previous, target, src, support, next_source, quick, log, show):
    expected = stack_on(target, src)
    for attempt in range(2 if quick else 1):
        sc = observe(robot, cam, c, previous, expected=expected)
        if quick and recover_top(sc, expected, c):
            log(f"第 {expected.layer} 层全图漏检，已用局部深度和颜色重新测量塔顶")
        show(sc, ())
        try:
            limit = 3
            if attempt and next_source is not None and "visible_area" in c:
                # 继续搬运的支撑条件与成品 3 mm 验收线分开，仍用实测轮廓复核下一取料点。
                limit = max(3, min(5, src.side * 0.1))
            measured = placed(sc, src, support, c, center_limit=limit)
            if next_source is not None:
                next_source = confirm_selection(sc, [next_source], c)[0]
            return sc, measured, next_source
        except (PlacementError, SelectionError) as exc:
            if not quick or attempt:
                raise
            log(f"{exc}，原位补拍一次，不重复抓放")


def execute(robot, cam, c, mode, log, show, selection=None):
    validate(c)
    quick = mode == "quick"
    require(mode in ("hover", "trial", "auto", "quick"), "运行模式无效")
    if quick:
        require(direct(c) and c.get("vision_plane") is not None, "快捷叠放需要接触 Z 和现场桌面")
    else:
        require(c.get("checked"), "请先完成吸盘输出、工作区与观察位核验")
    require(cam and c["serial"] == cam.last.serial, "请连接标定使用的相机")
    if mode == "trial":
        require(c.get("hover_ok"), "请先通过空载悬停测试")
    if mode == "auto":
        require(c.get("trial_ok"), "先在单块试提模式验证实物可见性")
    if not quick:
        robot.start(cam.check)
    require(not robot.output(), "当前吸盘已开启，不允许启动")
    obs = np.asarray(c["observe"])
    d, a = distance(robot.current(), obs)
    require(
        d <= 2 and a <= 1 and np.max(abs(robot.guard(True).joints - c["observe_q"])) < 1,
        "起点不在观察位附近，请手动回到示教姿态",
    )
    if quick:
        require(d <= 0.3 and a <= 0.15, "起始姿态发生变化，请重新开始")
    elif d > 0.3 or a > 0.15:
        require(d <= 1 and a <= 0.5, "请手动回到观察位，再预览工作区")
        observe(robot, cam, c)
        robot.move(robot.check([Step("观察位微调", obs, kind="J")])[0])
    sc = observe(robot, cam, c, selection or ())
    if quick:
        show(sc, ())
        log("叠放识别 " + str(len(sc.blocks)) + " 块" +
            "".join(f" · #{o.id}{o.color} {o.side:.1f} mm" for o in sc.blocks))
        if "visible_area" not in c:
            check_tabletop(sc)
    require(all(o.layer == 1 for o in sc.blocks), "开始前请将所有方块单层摆放")
    if mode in ("hover", "trial"):
        good = [o for o in sc.blocks if o.layer == 1 and clear(sc, o, c)]
        require(good, "无可测试目标")
        first = min(good, key=lambda o: np.linalg.norm(o.xy - motion_xyz(obs, c)[:2]))
        path = route(first, first, c)
        show(sc, (first,))
        log(f"测试目标 {first.color} #{first.id}，边长 {first.side:.1f} mm")
        if mode == "hover":
            path = [path[0], replace(path[1], action="hover"), path[0], path[-1]]
        else:
            path = path[:4] + [
                replace(path[2], label="原位放回", action="off"),
                path[1],
                path[0],
                path[-1],
            ]
            view_check(cam, path[3], first, c)
        transfer(robot, cam, c, path, first, log)
        again = observe(robot, cam, c, sc.blocks)
        confirm_selection(again, [first], c)
        show(again, ())
        return
    if quick:
        sc, chosen = _quick_plan(robot, cam, c, sc, selection, log, show)
    else:
        chosen = plan(sc, c, robot, selection=selection, log=log)
    base, first, second = chosen
    show(sc, chosen)
    log("从下到上  " + " → ".join(f"#{o.id} {o.side:.1f} mm" for o in chosen))
    if quick:
        inspection = "连续搬运，仅最后回观察位，人工验收" if continuous(c) else "放下后复检"
        log(f"按 Z 抓放 · 接触 Z {origin(c):.4f} mm，补偿 {c['quick_z_offset']:+.1f} mm，{inspection}")
        log("控制器预检通过，3 秒后开始真实运动，在图像窗按 Esc 取消或按 q 停止并退出")
        robot.delay(3)
        initial_scene = sc
        sc = observe(robot, cam, c, chosen)
        if "visible_area" not in c:
            check_tabletop(sc)
        sc, (base, first, second) = _quick_plan(robot, cam, c, sc, chosen, log, show, initial_scene)
        log("启动与复拍融合边长（从下到上） " +
            " → ".join(f"#{o.id} {o.side:.2f} mm" for o in (base, first, second)))
        del initial_scene
        robot.start(cam.check_stream)
        require(not robot.output(), "吸盘状态发生变化")
    else:
        for support, src in ((base, first), (stack_on(base, first), second)):
            view_check(cam, route(support, src, c)[3], src, c)
    if quick and continuous(c):
        # 倒计时后已按实际搬运顺序模拟全部取放，途中没有新的视觉测量。
        path, = stack_routes(base, first, second, c)
        xy = base.xy if base.relocate_xy is None else base.relocate_xy
        log(f"连续搬运 · 计划叠放 XY ({xy[0]:.2f}, {xy[1]:.2f}) mm，角度 {base.angle:.2f}°")
        sources = [first, second] if base.relocate_xy is None else [base, first, second]
        picks = [s.m[2, 3] for s in path if s.action == "on"]
        drops = [s.m[2, 3] for s in path if s.action == "off"]
        for obj, pick, drop in zip(sources, picks, drops):
            log(f"#{obj.id}{obj.color} 取/放法兰 Z {pick:.2f}/{drop:.2f} mm")
        transfer(robot, cam, c, path, None, log, quick=True)
        return "搬运动作已完成，已回观察位。未做逐层复检，请目视确认。"
    if base.relocate_xy is not None:
        empty = empty_support(base, c)
        log("搬运底座至空地，释放后重新测量基准")
        transfer(robot, cam, c, route(empty, base, c), base, log, quick=True)
        sc = observe(robot, cam, c, sc.blocks, expected=stack_on(empty, base))
        show(sc, ())
        base = placed(sc, base, empty, c)
        base, first, second = plan(sc, c, robot, selection=(base, first, second), log=log)
        log("底座移位通过复检")
    original = base
    log(f"两次放置基准 XY ({original.xy[0]:.2f}, {original.xy[1]:.2f}) mm，角度 {original.angle:.2f}°")
    supports = []
    warnings = []
    for idx in range(2):
        src = first if idx == 0 else second
        if "visible_area" in c:
            issue = transfer_issue(sc, src, [*supports, base], c)
            require(not issue, issue)
        # 高度取当前层累计值，XY 和朝向固定在首次抓取前的底座。实测层位单独用于复检。
        target = replace(base, xy=original.xy, angle=original.angle)
        path = route(target, src, c)
        log(
            f"实测源块/支撑顶高 {src.top:.2f}/{base.top:.2f} mm，"
            f"示教计算的取/放{'法兰' if direct(c) else 'TCP'} Z {motion_xyz(path[2].m,c)[2]:.2f}/{motion_xyz(path[8].m,c)[2]:.2f} mm"
        )
        if not quick:
            view_check(cam, path[3], src, c)
        transfer(robot, cam, c, path, src, log, quick=quick)
        old = base
        try:
            sc, base, second = _after_drop(robot, cam, c, sc.blocks, target, src, old,
                                           second if idx == 0 else None, quick, log, show)
        except PlacementError as exc:
            if not quick or idx == 0:
                raise
            warnings.append(f"第三层未通过视觉验收 · {exc}")
            break
        offset = base.xy - original.xy
        shift = np.linalg.norm(offset)
        turn = abs(delta(base.angle - original.angle))
        deviation = f"相对底座 {shift:.2f} mm / {turn:.2f}°"
        accepted = shift <= 3 and turn <= 5
        if not accepted:
            require(quick and (idx == 1 or turn <= 5), f"相对底座累计偏差超限，{deviation}")
            warnings.append(f"第 {idx+2} 层超出验收偏差，{deviation}")
        supports.append(old)
        if quick and "visible_area" not in c:
            check_tabletop(sc, supports)
        if not quick or idx == 0:
            require(clear(sc, base, c, supports), "叠放区周边出现障碍或不可见")
        log(
            f"第 {idx+2} 层{'通过复检' if accepted else '未达验收标准'}，层间偏差 {np.linalg.norm(base.xy-old.xy):.2f} mm，"
            f"角差 {abs(delta(base.angle-old.angle)):.2f}°，{deviation}，"
            f"ΔX {offset[0]:+.2f} mm，ΔY {offset[1]:+.2f} mm"
        )
    if warnings:
        return "搬运动作已完成，需目视确认 · " + " · ".join(warnings)


def transfer(robot, cam, c, path, src, log, *, quick=False):
    items = robot.check(motion_steps(path, c))
    previous = robot.current()
    started = perf_counter()
    moves = 0
    travel_mm = 0.0
    turn_deg = 0.0
    times = dict.fromkeys(("升降", "平移和进出", "转向", "低速和吸放"), 0.0)
    for step, prev, target in items:
        tick = perf_counter()
        robot.guard(True)
        log(step.label)
        d, a = distance(previous, step.m)
        dz = abs(previous[2, 3] - step.m[2, 3])
        if d > 0.05 or a > 0.05:
            robot.move((step, prev, target))
            moves += 1
            travel_mm += d
            turn_deg += a
        previous = step.m
        if step.action in ("on", "off"):
            suction(robot, step.action == "on")
        if quick:
            if step.slow:
                phase = "低速和吸放"
            elif d <= 0.05:
                phase = "转向"
            else:
                phase = "升降" if d - dz < 1e-6 else "平移和进出"
            times[phase] += perf_counter() - tick
        if step.action == "hover":
            log("悬停 3 秒，请从安全区外观察落点")
            robot.delay(3)
        if quick and step.action in ("verify", "carry"):
            require(robot.output(), "吸气输出中断")
            continue
        if step.action == "verify":
            for _ in range(2):
                f, m = stationary(robot, cam, c)
                trial(f, camera_pose(m, c), src, c)
            log("试提通过两组独立深度复核")
        if step.action == "carry":
            f, m = stationary(robot, cam, c)
            tip = visual_tip(m, c)
            yaw = m[:3, :3] @ np.asarray(c["observe"])[:3, :3].T
            obj = replace(
                src,
                xy=tip[:2],
                top=tip[2] + c["compression"],
                angle=src.angle + np.degrees(np.arctan2(yaw[1, 0], yaw[0, 0])),
            )
            carried(f, camera_pose(m, c), obj, c)
    if quick:
        log(f"本次搬运 {moves} 条运动指令，用时 {perf_counter() - started:.1f} 秒（含吸放）")
        log(f"指令平移总长 {travel_mm:.0f} mm · 累计转角 {turn_deg:.1f}° · " + "，".join(
            f"{name} {seconds:.1f} 秒" for name, seconds in times.items()))
