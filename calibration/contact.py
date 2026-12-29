"""竖直同轴吸盘的接触示教。运动基准为法兰，视觉基准为桌面。"""

from datetime import datetime
import numpy as np
from vision.coordinate import apply, require, distance, camera_pose
from vision.depth_processor import plane

STEPS = (0.1, 0.5, 1, 5)


def direct(c):
    return c.get("contact_flange_z") is not None


def origin(c):
    return c["contact_flange_z"] if direct(c) else c["table_z"]


def motion_xyz(m, c):
    return m[:3, 3].copy() if direct(c) else apply(m, c["tcp"])


def visual_tip(m, c):
    xyz = motion_xyz(m, c)
    if direct(c):
        xyz[2] += c["table_z"] - origin(c)
    return xyz


def vertical(m):
    require(
        m.shape == (4, 4)
        and np.isfinite(m).all()
        and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(m[:3, :3]), 1)
        and np.allclose(m[3], [0, 0, 0, 1])
        and m[2, 2] <= -np.cos(np.deg2rad(0.2)),
        "请将法兰 Z 轴竖直向下，倾角不超过 0.2°",
    )


def static_flange(r, cfg):
    """在当前位核对空载、竖直姿态和静止反馈，不下发运动。"""
    require(cfg.get("output") == 1 and cfg.get("active") in (0, 1), "请检查吸盘输出配置")
    r.guard(True)
    require(not r.output(), "请先确认空载并关闭吸气")
    before = r.current()
    r.delay(0.25)
    m = r.current()
    require(not r.output(), "吸盘状态发生变化")
    state = r.guard(True)
    for other in (before, state.flange):
        d, a = distance(other, m)
        require(d <= 0.05 and a <= 0.05, "法兰未静止或反馈不一致")
    vertical(m)
    return m, state.joints


def contact_record(m, q):
    vertical(m)
    require(q.shape == (6,) and np.isfinite(q).all(), "关节反馈无效")
    return dict(
        contact_flange_z=float(m[2, 3]),
        contact_pose=m.tolist(),
        contact_joints=q.tolist(),
        contact_at=datetime.now().isoformat(timespec="seconds"),
        tcp=None,
        tcp_err=None,
        table_z=None,
        vision_plane=None,
        observe=None,
        observe_q=None,
    )


def check_contact(c, obs):
    m = np.asarray(c["contact_pose"], float)
    vertical(m)
    vertical(obs)
    require(
        abs(m[2, 3] - origin(c)) < 1e-6 and c.get("tcp") is None, "接触记录不一致，请重新标定 Z"
    )
    require(obs[2, 3] > origin(c), "观察位须高于接触位置")


def empty_table(frame, obs, c):
    """空桌示教仍执行完整的水平度和边界检查。"""
    return table_reference(frame, obs, c, single=False)


def table_reference(frame, obs, c, *, single):
    """拟合中央主平面。仅作视觉参考，不反推法兰运动高度。"""
    check_contact(c, obs)
    result = fit_table(frame, obs, c, single=single)
    require(result["table_z"] < origin(c), "视觉桌高不低于接触法兰，请核对手眼标定和接触位置")
    return result


def fit_table(frame, obs, c, *, single):
    """仅使用手眼矩阵和当前深度，不依赖工具、工作区及接触示教。"""
    require(frame.serial == c["serial"], "相机序列号变化，请重新标定")
    xyz = apply(camera_pose(obs, c).astype(np.float32), frame.points())
    h, w = frame.z.shape
    roi = np.s_[h // 5 : h - h // 5, w // 5 : w - w // 5]
    p = xyz[roi]
    ok = (frame.z[roi] > 0) & np.isfinite(p).all(axis=2)
    require(ok.mean() >= 0.65, f"中央区域有效深度 {ok.mean():.1%}，要求 ≥65%，请检查遮挡和距离")
    x, y, z = p[ok].T
    bounds = [*np.percentile(x, [5, 95]), *np.percentile(y, [5, 95])]
    coef = plane(p, ok, dict(bounds=bounds, table_z=float(np.median(z))), single=single)
    residual = z - (coef[0] * x + coef[1] * y + coef[2])
    keep = np.abs(residual) < 2.5
    fraction = float(keep.sum() / ok.size)
    require(fraction >= 0.60, f"中央区域桌面内点覆盖率 {fraction:.1%}，要求 ≥60%，请移除其他物料")
    rms = float(np.sqrt(np.mean(residual[keep] ** 2)))
    if single:
        require(rms <= 1.0, f"中央区域桌面深度噪声较大，RMS {rms:.2f} mm，要求 ≤1 mm")
    height = float(coef @ [np.median(x[keep]), np.median(y[keep]), 1])
    return dict(
        table_z=height,
        vision_plane=dict(
            abc=coef.tolist(),
            rms_mm=rms,
            fraction=fraction,
        ),
    )


def jog(robot, c, axis, mm):
    """一次点击只发一段直线。由窗口的任务线程统一处理停止及 finish。"""
    from planner import Step

    require(axis in ("X", "Y", "Z") and abs(mm) in STEPS, "点动方向或步长无效")
    require(axis != "Z" or mm >= -1, "下降每步最多 1 mm，接近桌面请选 0.1 mm")
    require(c.get("output") == 1 and c.get("active") in (0, 1), "请检查吸盘输出配置")
    robot.guard(True)
    require(not robot.output(), "请先确认空载并关闭吸气")
    start = robot.current()
    d, a = distance(start, robot.guard(True).flange)
    require(d <= 0.05 and a <= 0.05, "点动起点与反馈不一致")
    vertical(start)
    target = start.copy()
    target["XYZ".index(axis), 3] += mm
    if direct(c) or (c.get("tcp") is not None and c.get("table_z") is not None):
        z = motion_xyz(target, c)[2] - origin(c)
        if axis != "Z":
            require(z >= 2, "距离已标定桌面不足 2 mm，请先上升")
        elif mm < 0:
            require(z >= -1e-6, "目标低于已标定桌面，禁止继续下降")
    step = Step(f"{axis} 点动 {mm:+g} mm", target, slow=True)
    (item,) = robot.check([step])
    change = np.max(np.abs(item[2] - item[1]))
    require(0 < change < 5, "关节解未变化或变化过大，请减小步长或调整姿态")
    require(not robot.output(), "吸盘状态发生变化")
    d, a = distance(start, robot.current())
    require(d < 0.03 and a < 0.03, "预检期间位置变化，请重新确认")
    robot.start()
    d, a = distance(start, robot.guard(True).flange)
    require(d <= 0.05 and a <= 0.05, "点动起点已变化")
    robot.move(item, speed_limit=1 if axis == "Z" and mm < 0 else 3)
    actual = robot.current()
    d, a = distance(target, actual)
    require(d <= 0.05 and a <= 0.05, f"点动到位偏差 {d:.3f} mm / {a:.3f}°，请检查")
    robot.guard(True)
    return actual
