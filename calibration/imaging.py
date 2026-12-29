"""在彩色流原内参上校验一个径向畸变项。拟合和选择只接收训练角点。"""

import cv2 as cv
import numpy as np
from vision.coordinate import require
from .hand_eye import grid_points


def estimate_model(training, frame, cfg):
    k = np.asarray(frame.k, float)
    dist = np.asarray(frame.dist, float).reshape(-1)
    size = tuple(frame.image.shape[1::-1])
    model = dict(
        serial=frame.serial,
        image_size=list(size),
        camera_matrix=k.tolist(),
        sdk_distortion=dist.tolist(),
        color_distortion=dist.tolist(),
        training_views=len(training),
        corrected=False,
        folds=[],
    )
    # 修改单个径向项的前提是标准五参数模型。保留 SDK 的其他参数。
    if len(training) < 12 or dist.size != 5:
        model["reason"] = "训练角点不足或非五参数模型，保留 SDK 参数"
        return model
    obj = grid_points(cfg["board"], cfg["square_mm"]).astype(np.float32)
    images = [np.asarray(v, np.float32).reshape(-1, 2) for v in training]
    require(
        all(p.shape == (len(obj), 2) and np.isfinite(p).all() for p in images), "训练角点不完整"
    )
    flags = (
        cv.CALIB_USE_INTRINSIC_GUESS
        | cv.CALIB_FIX_FOCAL_LENGTH
        | cv.CALIB_FIX_PRINCIPAL_POINT
        | cv.CALIB_FIX_TANGENT_DIST
        | cv.CALIB_FIX_K2
        | cv.CALIB_FIX_K3
    )

    def fit(points):
        _, _, d, _, _ = cv.calibrateCamera(
            [obj] * len(points), points, size, k.copy(), dist.copy(), flags=flags
        )
        result = dist.copy()
        result[0] = d.ravel()[0]
        return result

    def score(points, d):
        errors = []
        for p in points:
            ok, r, t = cv.solvePnP(obj, p, k, d)
            if not ok or t[2, 0] <= 0:
                raise ValueError("分组投影检查未收敛")
            pred = cv.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2)
            errors.append(np.sum((pred - p) ** 2, axis=1))
        return float(np.sqrt(np.mean(errors)))

    # 两折交叉验证，外部留出的三组不参与模型选择。
    try:
        for i in (0, 1):
            candidate = fit(images[i::2])
            hold = images[1 - i :: 2]
            before, after = score(hold, dist), score(hold, candidate)
            if not np.isfinite([candidate[0], before, after]).all():
                raise ValueError("分组投影检查数值无效")
            model["folds"].append(
                dict(k1=float(candidate[0]), sdk_rms_px=before, corrected_rms_px=after)
            )
        d = fit(images)
    except (cv.error, ValueError):
        model["reason"] = "径向拟合未收敛，保留 SDK 参数"
        return model
    gains = [f["sdk_rms_px"] - f["corrected_rms_px"] for f in model["folds"]]
    slopes = np.array([f["k1"] for f in model["folds"]]) - dist[0]
    if not all(g >= max(0.015, 0.10 * f["sdk_rms_px"]) for g, f in zip(gains, model["folds"])):
        model["reason"] = "分组复测改善不足，保留 SDK 参数"
    elif (
        not np.isfinite(d[0])
        or abs(d[0] - dist[0]) > 0.2
        or np.any(slopes * (d[0] - dist[0]) <= 0)
        or np.ptp(slopes) > 0.04
    ):
        model["reason"] = "径向项不稳定或超出修正范围，保留 SDK 参数"
    else:
        model.update(
            corrected=True, color_distortion=d.tolist(), reason="两折复测通过，采用彩色径向修正"
        )
    return model
