import numpy as np
from scipy.spatial.transform import Rotation


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def matrix(r, t):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = np.ravel(t)
    require(np.isfinite(m).all(), "坐标包含无效数值")
    return m


def pose(p):
    return matrix(Rotation.from_euler("xyz", p[3:], degrees=True).as_matrix(), p[:3])


def vector(m):
    # 固定路线的目标保持只读。SciPy 1.13 的 from_matrix 需要可写缓冲区。
    rotation = Rotation.from_matrix(m[:3, :3].copy())
    return np.r_[m[:3, 3], rotation.as_euler("xyz", degrees=True)]


def apply(m, points):
    return np.asarray(points) @ m[:3, :3].T + m[:3, 3]


TILT_SLOPE_LIMIT = 0.15
TILT_LIMIT_MM = 1.0


def tilt_features(flange, origin, rotation):
    """仅作 XY 预测。相对倾角与相对高度的交互项，起点或平移到同高度时为零。"""
    rotation = np.asarray(rotation, float)
    require(
        rotation.shape == (3, 3)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and abs(np.linalg.det(rotation) - 1) < 1e-6,
        "XY 倾角参考姿态无效",
    )
    rel = flange[..., :3, :3] @ rotation.T
    tilt = Rotation.from_matrix(rel).as_rotvec(degrees=True)[..., :2]
    return tilt * ((flange[..., 2, 3] - origin[2]) / 80.0)[..., None]


def position_offset(position, model, *, flange=None):
    """仅修正相机的水平位置。基准为首个观察位，超出采样包络时限幅。"""
    field = (model or {}).get("position_xy")
    if field is None:
        return np.zeros(2), False
    origin = np.asarray(field["origin_mm"], float)
    gradient = np.asarray(field["gradient"], float)
    require(
        origin.shape == (3,)
        and gradient.shape == (3, 2)
        and np.isfinite(origin).all()
        and np.isfinite(gradient).all()
        and np.linalg.norm(gradient, 2) <= 0.06,
        "XY 位置修正参数异常",
    )
    dp = np.asarray(position, float) - origin
    raw = dp @ gradient
    clipped = False
    if "tilt_gradient" in field or "origin_rotation" in field:
        coeff = np.asarray(field.get("tilt_gradient"), float)
        require(
            flange is not None
            and coeff.shape == (2, 2)
            and np.isfinite(coeff).all()
            and np.linalg.norm(coeff, 2) <= TILT_SLOPE_LIMIT,
            "XY 倾角修正参数异常或缺少法兰姿态",
        )
        extra = tilt_features(np.asarray(flange), origin, field.get("origin_rotation")) @ coeff
        ratio = np.linalg.norm(extra, axis=-1) / TILT_LIMIT_MM
        clipped = bool(np.any(ratio > 1))
        raw += extra / np.maximum(1.0, ratio)[..., None]
    factor = np.maximum(1.0, np.linalg.norm(dp[..., :2], axis=-1) / 65)
    factor = np.maximum(factor, np.maximum(dp[..., 2] / 75, -dp[..., 2] / 60))
    factor = np.maximum(factor, np.linalg.norm(raw, axis=-1) / 4)
    return raw / factor[..., None], clipped or bool(np.any(factor > 1))


def observation_pose(flange, model):
    """只用于视觉计算，绝不作为机器人目标、到位反馈或工具坐标。"""
    result = np.array(flange, float, copy=True)
    result[..., :2, 3] += position_offset(result[..., :3, 3], model, flange=result)[0]
    return result


def camera_pose(flange, cfg):
    return observation_pose(flange, cfg.get("camera_model")) @ cfg["hand"]


def plane_xy(world, rays, height, *, slope=None):
    """与 Z = height + aX + bY 求交，默认水平。射线不乘单点深度读数。"""
    directions = np.asarray(rays, float) @ world[:3, :3].T
    denom = directions[:, 2]
    offset = height - world[2, 3]
    if slope is not None:
        denom = denom - directions[:, :2] @ slope
        offset += world[:2, 3] @ slope
    require(
        np.isfinite(directions).all()
        and np.all(directions[:, 2] < -1e-6)
        and np.all(denom < -1e-6),
        "顶面视线接近平行或未朝下",
    )
    scale = offset / denom
    require(np.isfinite(scale).all() and np.all(scale > 0), "目标顶面不在相机前方")
    return world[:2, 3] + directions[:, :2] * scale[:, None]


def distance(a, b):
    return np.linalg.norm(a[:3, 3] - b[:3, 3]), np.degrees(
        Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    )


def delta(deg):
    return (deg + 45) % 90 - 45


def flange(tip, down, offset, yaw=0):
    rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ down
    return matrix(rot, np.array(tip) - rot @ offset)
