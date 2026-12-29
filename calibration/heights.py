"""自动标定使用光心到棋盘平面的垂距，单位 mm。"""

import numpy as np

from .hand_eye import corner_deltas
from vision.coordinate import require

LEVELS = (270, 310, 350)
TOL = 6
# 试采之后先向近档过渡，再移至远档。最后三个位置只做验证。
TARGETS = (None,) * 7 + (310, 290, 270, 270, 290, 310, 330, 350, 350, 350, 350, 310, 270)
Z_MIN, Z_MAX = -60, 75


def heights(views):
    v = np.asarray(views)
    return np.abs(np.sum(v[..., :3, 2] * v[..., :3, 3], axis=-1))


def expanded_pool(pool, origin, x, board):
    """首次初估后扩展一次。保留原编号，后续预测刷新不改变已拒绝的目标。"""
    normal = board[:3, 2]
    require(abs(normal[2]) > 0.95, "棋盘倾斜或初估异常，无法分档")
    poses = pool[48:]  # 前两圈仅作试采
    signed = ((poses @ x)[:, :3, 3] - board[:3, 3]) @ normal
    layers = [pool]
    for target in (270, 274, 290, 310, 330, 346, 350):
        more = poses.copy()
        more[:, 2, 3] += (np.copysign(target, signed) - signed) / normal[2]
        dz = more[:, 2, 3] - origin[2, 3]
        layers.append(more[(dz >= Z_MIN) & (dz <= Z_MAX)])
    return np.concatenate(layers)


def coverage(report, samples, x, cfg, message, *, targets=TARGETS):
    """用最终成像模型重新核算档位，独立验证点不参与模型拟合。"""
    train = report["planned_train"]
    diff = corner_deltas(samples, x, train, cfg["board"], cfg["square_mm"])
    observed = heights([v for _, v in samples])
    groups = []
    for i, (view, h, delta) in enumerate(zip(report["views"], observed, diff)):
        signed = delta[np.argmax(np.abs(delta), axis=0), np.arange(3)]
        view.update(
            height_mm=float(h),
            target_height_mm=targets[i],
            worst_signed_xyz_mm=signed.tolist(),
            corner_deltas_mm=delta.tolist(),
        )
        message(
            f"第 {i+1:02d} 组 垂距 {h:.2f} mm  各轴最差角点 ΔX {signed[0]:+.3f}  ΔY {signed[1]:+.3f}  ΔZ {signed[2]:+.3f} mm"
        )
    for target in LEVELS:
        mask = np.abs(observed - target) <= TOL
        count = int(mask[:train].sum())
        valid = np.flatnonzero(mask[train:]) + train
        worst = float(np.max(np.linalg.norm(diff[valid], axis=2))) if valid.size else None
        group = dict(
            target_mm=target,
            train_count=count,
            validation_count=int(valid.size),
            views=(np.flatnonzero(mask) + 1).tolist(),
            validation_max_mm=worst,
            observed_mm=observed[mask].tolist(),
            covered=count >= 1 and valid.size == targets[train:].count(target),
        )
        groups.append(group)
        err = "缺失" if worst is None else f"{worst:.3f} mm"
        message(f"{target} mm 档  训练 {count}  验证 {valid.size}  验证最大三维偏差 {err}")
    report["height_coverage"] = dict(
        tolerance_mm=TOL,
        groups=groups,
        observed_range_mm=[float(observed.min()), float(observed.max())],
        complete=all(g["covered"] for g in groups),
    )
