import numpy as np
from vision.coordinate import require, apply


def pivot(samples):
    """同一点的前 N-2 个姿态拟合，最后两个留出验证。"""
    require(len(samples) >= 7, "至少采集 7 个不同倾角，末两组留作独立验证")
    a = np.vstack([np.c_[p[:3, :3], -np.eye(3)] for p in samples[:-2]])
    b = -np.concatenate([p[:3, 3] for p in samples[:-2]])
    require(np.linalg.cond(a) < 50, "姿态变化不足，请绕两个轴改变倾角")
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    err = max(np.linalg.norm(apply(p, x[:3]) - x[3:]) for p in samples)
    require(err <= 2, f"吸盘定点最大偏差 {err:.2f} mm，请重新采集")
    return x[:3], float(err)
