import numpy as np
from vision.coordinate import apply, require


def cloud(frame, world, cfg):
    xyz = apply(world.astype(np.float32), frame.points())
    x, y, z = xyz.transpose(2, 0, 1)
    l, r, b, t = cfg["bounds"]
    ok = (frame.z > 0) & (x >= l) & (x <= r) & (y >= b) & (y <= t)
    return xyz, ok


def plane(xyz, ok, cfg, *, single=False):
    """以示教桌高限制平面内点，迭代截尾拟合 z=ax+by+c。"""
    p = xyz[ok & (abs(xyz[:, :, 2] - cfg["table_z"]) < 7)][::7].astype(float)
    for tol in (4, 3, 2.5):
        require(
            len(p) > 350 and np.ptp(p[:, 0]) > 60 and np.ptp(p[:, 1]) > 60,
            f"可见桌面不足或桌高不一致，筛选剩余 {len(p)} 点，需超过 350 点且 X/Y 跨度均超过 60 mm",
        )
        a = np.c_[p[:, :2], np.ones(len(p))]
        coef, _, rank, _ = np.linalg.lstsq(a, p[:, 2], rcond=None)
        require(rank == 3, "桌面点分布退化")
        p = p[abs(a @ coef - p[:, 2]) < tol]
    require(len(p) > 350, f"剔除噪声后桌面只剩 {len(p)} 点，要求超过 350 点")
    slope = float(np.linalg.norm(coef[:2]))
    limit = 0.03 if single else 0.02
    rms = np.sqrt(np.mean((p[:, 2] - p[:, :2] @ coef[:2] - coef[2]) ** 2))
    require(
        slope < limit,
        f"桌面拟合坡度 {slope:.2%}，要求 <{limit:.0%}，内点 {len(p)}，RMS {rms:.2f} mm。请核对基座、桌面和相机安装",
    )
    if single:
        # 单块只在目标周边校验高度。全视野角点不能代表目标处的桌高。
        return coef
    l, r, b, t = cfg["bounds"]
    diff = max(abs(coef @ [x, y, 1] - cfg["table_z"]) for x in (l, r) for y in (b, t))
    require(
        diff < 4,
        f"拟合平面与示教桌高不符，边界最大高度差 {diff:.2f} mm，要求 <4 mm",
    )
    return coef
