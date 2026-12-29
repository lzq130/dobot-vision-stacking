import cv2 as cv
import numpy as np
from vision.coordinate import matrix, apply, require, distance
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


class BoardNotVisible(RuntimeError):
    """正常图像中没有完整棋盘。仅这种情况允许采样时退回换点。"""


def view_geometry(frame, points, cfg):
    """实时摆位和自动预检共用同一圈外边格、倾转余量和图像坐标。"""
    w, h = cfg["board"]
    grid = points.reshape(h, w, 2)
    corners = np.float32([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
    hom = cv.getPerspectiveTransform(
        np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), corners
    )
    outer = cv.perspectiveTransform(np.float32([[[-1, -1], [w, -1], [w, h], [-1, h]]]), hom)[0]
    size = np.array(frame.image.shape[1::-1]) - 1
    margin = np.min(np.minimum(outer, size - outer), axis=0)
    require(np.isfinite(margin).all(), "棋盘边界计算异常")
    required = np.diag(frame.k)[:2] * np.tan(np.deg2rad(5)) + 24
    return outer, margin, required


def board(image, k, dist, cfg):
    w, h = cfg["board"]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ok, pts = cv.findChessboardCornersSB(gray, (w, h), flags=cv.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        low, high = cv.minMaxLoc(gray)[:2]
        require(high > 8 and low < 247 and high > low, "彩色画面无有效亮度变化，请检查相机")
        raise BoardNotVisible("未找到完整棋盘格，请检查对焦、距离及视野")
    # 根据原点外侧格的黑白确定次序，避免转动相机后原点翻转。
    grid = pts.reshape(h, w, 2)

    def level(g):
        p = 2 * g[0, 0] - (g[0, 1] + g[1, 0]) / 2
        x, y = np.rint(p).astype(int)
        if not (3 <= x < gray.shape[1] - 3 and 3 <= y < gray.shape[0] - 3):
            raise BoardNotVisible("棋盘格太靠近边界")
        return gray[y - 2 : y + 3, x - 2 : x + 3].mean()

    a, b = level(grid), level(grid[::-1, ::-1])
    require(abs(a - b) > 40, "棋盘方向不明确")
    if a > b:
        pts = pts[::-1].copy()
    if cfg.get("refine_xy"):
        # 仅靠局部灰度梯度细化，不把检测结果吸附到模型预测的网格。
        refined = cv.cornerSubPix(
            gray,
            pts.copy(),
            (5, 5),
            (-1, -1),
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.001),
        )
        shift = np.linalg.norm(refined - pts, axis=2)
        require(np.isfinite(shift).all() and shift.max() < 5, "亚像素角点不稳定，请检查反光")
        pts = refined
    return solve_view(pts, k, dist, cfg, max_rms=cfg.get("_capture_rms", 0.8))


def solve_view(pts, k, dist, cfg, *, max_rms=0.8):
    pts = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    obj = grid_points(cfg["board"], cfg["square_mm"])
    ok, r, t = cv.solvePnP(obj, pts, k, dist)
    require(ok and t[2, 0] > 0, "棋盘位姿求解失败")
    err = np.sqrt(np.mean(np.sum((cv.projectPoints(obj, r, t, k, dist)[0] - pts) ** 2, axis=2)))
    require(err < max_rms, f"角点重投影误差过大 {err:.2f} px")
    return matrix(cv.Rodrigues(r)[0], t), pts, float(err)


def grid_points(shape, square_mm):
    obj = np.zeros((int(np.prod(shape)), 3))
    obj[:, :2] = np.mgrid[: shape[0], : shape[1]].T.reshape(-1, 2) * square_mm
    return obj


def rotation_spread(poses):
    rotations = [poses[0][:3, :3].T @ g[:3, :3] for g in poses]
    rot = Rotation.from_matrix(rotations).as_rotvec()
    return float(np.linalg.svd(rot, compute_uv=False)[1])


def _metrics(errors):
    return {
        "mean_mm": float(np.mean(errors)),
        "rms_mm": float(np.sqrt(np.mean(np.square(errors)))),
        "max_mm": float(np.max(errors)),
    }


def plane_residual(cam, board_pose, rays, obj):
    normal = board_pose[:3, 2]
    directions = rays @ cam[:, :3, :3].transpose(0, 2, 1)
    offset = board_pose[:3, 3] - cam[:, :3, 3]
    denom = directions @ normal
    require(np.all(np.abs(denom) > 1e-5), "角点射线与棋盘近乎平行")
    scale = (offset @ normal)[:, None] / denom
    require(np.all(scale > 0), "拟合棋盘在相机后方")
    hit = directions * scale[..., None] - offset[:, None, :]
    return hit @ board_pose[:3, :2] - obj[:, :2]


def _refine(
    x,
    fit,
    observations,
    k,
    dist,
    shape,
    square_mm,
    xy=False,
    *,
    offsets=None,
    shape_weight=0,
    ridge=None,
):
    """联合拟合固定棋盘与手眼外参，仅使用训练图像的角点。"""
    obj = grid_points(shape, square_mm)
    inverse = np.linalg.inv(np.array([g for g, _ in fit]))
    measured = np.asarray(observations).reshape(len(fit), -1, 2)

    def pack(m):
        return np.r_[Rotation.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]]

    def unpack(p):
        return matrix(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6])

    # XY 模式在同一固定棋盘平面上比较射线与已知角点，单位 mm。
    # 手眼和棋盘位姿一起拟合，远处与边缘角点不因像素比例小而被低估。
    if xy:
        uv = cv.undistortPoints(measured.reshape(-1, 1, 2).astype(float), k, dist)
        rays = np.c_[uv.reshape(-1, 2), np.ones(uv.size // 2)].reshape(len(fit), -1, 3)
        base = np.asarray([g for g, _ in fit])

    def residual(p):
        if xy:
            cam = base @ unpack(p)
            if offsets is not None:
                cam[:, :2, 3] += offsets @ p[12:].reshape(-1, 2)
            error = plane_residual(cam, unpack(p[6:]), rays, obj)
            delta = error.ravel()
            if shape_weight:
                # 同一幅图的整体平移不能提供棋盘形状信息。保留原始误差，
                # 再约束相对角点几何，减少整帧位置偏差对外参旋转的影响。
                local = error - error.mean(axis=1, keepdims=True)
                delta = np.r_[delta, shape_weight * local.ravel()]
            # 位置和倾角系数均向零收缩，不拟合常量偏置。
            if offsets is None:
                return delta
            return np.r_[delta, (50 if ridge is None else ridge) * p[12:]]

        views = np.linalg.inv(unpack(p)) @ inverse @ unpack(p[6:])
        projected = [cv.projectPoints(obj, v[:3, :3], v[:3, 3], k, dist)[0] for v in views]
        return (np.asarray(projected).reshape(measured.shape) - measured).ravel()

    seed = np.r_[pack(x), pack(fit[0][0] @ x @ fit[0][1])]
    if offsets is not None:
        seed = np.r_[seed, np.zeros(2 * offsets.shape[1])]

    def regularized_loss(z):
        # 角点误差沿用 soft_l1。系数惩罚必须保持二次型，不能被当作异常点降权。
        rho = np.array([2 * (np.sqrt(1 + z) - 1), (1 + z) ** (-0.5), -0.5 * (1 + z) ** (-1.5)])
        tail = slice(-(seed.size - 12), None)
        rho[0, tail] = z[tail]
        rho[1, tail] = 1.0
        rho[2, tail] = 0.0
        return rho

    opt = least_squares(
        residual,
        seed,
        x_scale="jac",
        loss=regularized_loss if ridge is not None and offsets is not None else "soft_l1",
        f_scale=0.15 if xy and ridge is None else 0.3,
        max_nfev=60,
    )
    require(opt.success and np.isfinite(opt.x).all(), "角点联合优化未收敛")
    return unpack(opt.x), unpack(opt.x[6:]), opt.x[12:].reshape(-1, 2)


def corner_deltas(samples, x, train_count, shape, square_mm):
    w, h = (np.asarray(shape) - 1) * square_mm
    corners = [[0, 0, 0], [w, 0, 0], [0, h, 0], [w, h, 0]]
    points = np.array([apply(g @ x @ c, corners) for g, c in samples])
    return points - points[:train_count].mean(axis=0)


def corner_errors(samples, x, train_count, shape, square_mm):
    delta = corner_deltas(samples, x, train_count, shape, square_mm)
    return np.linalg.norm(delta, axis=2)


def fit_model(
    fit, shape, square_mm, observations, k, dist, *, preliminary=False, xy_fit=False, shape_weight=0
):
    """只接收训练样本。小角度初估仅供可见性预测，不能直接写入标定设置。"""
    spread = rotation_spread([g for g, _ in fit])
    require(spread > (0.08 if preliminary else 0.35), "旋转方向过于集中，请绕不同轴增加倾角")
    args = [[s[i][:3, sl] for s in fit] for i in (0, 1) for sl in (slice(3), 3)]
    candidates = []
    methods = [("Park", cv.CALIB_HAND_EYE_PARK), ("Horaud", cv.CALIB_HAND_EYE_HORAUD)]
    if not preliminary:
        methods.append(("Tsai", cv.CALIB_HAND_EYE_TSAI))
    for name, alg in methods:
        try:
            r, t = cv.calibrateHandEye(*args, method=alg)
            if not np.isfinite(t).all() or not np.isclose(np.linalg.det(r), 1):
                continue
            x = matrix(r, t)
            errors = corner_errors(fit, x, len(fit), shape, square_mm)
            if np.isfinite(errors).all():
                candidates.append((name, x, errors.max()))
        except (cv.error, ValueError):
            continue
    require(candidates, "手眼求解失败")
    name, x, _ = min(candidates, key=lambda v: v[2])
    base_board = None
    if observations is not None:
        x, base_board, _ = _refine(
            x, fit, observations, k, dist, shape, square_mm, xy_fit, shape_weight=shape_weight
        )
        name += " + joint plane XY" if xy_fit else " + joint reprojection"
        if shape_weight:
            name += " + board shape"
    return x, base_board, name


def check_samples(samples, holdout):
    require(holdout >= 3 and len(samples) >= 12 + holdout, "训练或独立验证数量不足，至少采集 15 组")
    for i, (g, _) in enumerate(samples):
        require(
            all(d > 5 or ang > 3 for d, ang in (distance(g, b) for b, _ in samples[:i])),
            "存在重复位姿，请撤销重复样本",
        )


def evaluate(
    samples,
    shape=(11, 8),
    square_mm=10,
    *,
    observations=None,
    k=None,
    dist=None,
    holdout=3,
    xy_fit=False,
):
    """计算候选解及误差。即使超差，也保留诊断信息供报告使用。"""
    check_samples(samples, holdout)
    x, _, name = fit_model(
        samples[:-holdout],
        shape,
        square_mm,
        None if observations is None else observations[:-holdout],
        k,
        dist,
        xy_fit=xy_fit,
    )
    return x, error_metrics(samples, x, holdout, shape, square_mm, name)


def error_metrics(samples, x, holdout, shape, square_mm, name):
    delta = corner_deltas(samples, x, len(samples) - holdout, shape, square_mm)
    require(np.isfinite(delta).all(), "角点偏差无效")
    errors = np.linalg.norm(delta, axis=2)
    xy = np.linalg.norm(delta[..., :2], axis=2)
    z = np.abs(delta[..., 2])
    rotations = Rotation.from_matrix(np.array([(g @ x @ c)[:3, :3] for g, c in samples]))
    angles = np.rad2deg((rotations[:-holdout].mean().inv() * rotations).magnitude())
    require(np.isfinite(angles).all(), "棋盘方向偏差无效")

    def summary(sl):
        a = angles[sl]
        return dict(
            **_metrics(errors[sl]),
            xy=_metrics(xy[sl]),
            z=_metrics(z[sl]),
            rotation=dict(
                mean_deg=float(a.mean()),
                rms_deg=float(np.sqrt(np.mean(a * a))),
                max_deg=float(a.max()),
            ),
        )

    return {
        "method": name,
        "axes": "XYZ",
        "per_view_max_abs_mm": np.max(np.abs(delta), axis=1).tolist(),
        "per_view_max_xy_mm": xy.max(axis=1).tolist(),
        "per_view_max_z_mm": z.max(axis=1).tolist(),
        "per_view_rotation_deg": angles.tolist(),
        "train": summary(slice(None, -holdout)),
        "validation": summary(slice(-holdout, None)),
        "per_view_max_mm": errors.max(axis=1).tolist(),
    }


def check_errors(metrics):
    train, test = metrics["train"]["max_mm"], metrics["validation"]["max_mm"]
    axes = metrics["axes"]
    require(
        max(train, test) <= 3, f"{axes} 训练 / 验证最大误差 {train:.4f} / {test:.4f} mm，需重新采集"
    )


def solve(samples):
    x, metrics = evaluate(samples)
    check_errors(metrics)
    train, test = metrics["train"]["max_mm"], metrics["validation"]["max_mm"]
    return x, float(train), float(test)
