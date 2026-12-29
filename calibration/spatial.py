"""平面棋盘的留出验证。坐标以毫米计，区分基座坐标和相机光轴。"""

import cv2 as cv
import numpy as np

from vision.coordinate import apply, require
from .hand_eye import grid_points


def grid_indices(shape):
    w, h = shape
    require(w >= 3 and h >= 3, "九点检查要求至少 3×3 个内角点")
    return [r * w + c for r in (0, (h - 1) // 2, h - 1) for c in (0, (w - 1) // 2, w - 1)]


def local_depth(z, pixel):
    # 只对同一帧的对齐深度取局部中值。玻璃反光或局部空洞不能用 PnP 值补齐。
    if z is None:
        return None, "无对齐深度"
    u, v = np.rint(pixel).astype(int)
    if not (2 <= u < z.shape[1] - 2 and 2 <= v < z.shape[0] - 2):
        return None, "深度邻域越界"
    patch = z[v - 2 : v + 3, u - 2 : u + 3]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if len(valid) < 15:
        return None, "有效深度不足"
    median = float(np.median(valid))
    if np.count_nonzero(abs(valid - median) <= 3) < max(15, 0.8 * len(valid)):
        return None, "深度分散"
    return median, None


def sample_grid(frame, points, shape, color_dist=None):
    """立即取值，避免后续运动或画面刷新使图像和深度错配。"""
    pixels = np.asarray(points, float).reshape(-1, 2)[grid_indices(shape)]
    d = frame.dist if color_dist is None else color_dist
    rays = cv.undistortPoints(pixels.reshape(-1, 1, 2), frame.k, d)
    rays = np.column_stack((rays.reshape(-1, 2), np.ones(len(pixels))))
    require(np.isfinite(rays).all(), "九点检查的角点射线无效")
    z = getattr(frame, "z", None)
    if z is not None and z.shape != frame.image.shape[:2]:
        z = None
    # 原始 RGB 角点先按修正模型反投影，再投到 rs.align 使用的 SDK 像素网格。
    lookup = cv.projectPoints(rays, np.zeros(3), np.zeros(3), frame.k, frame.dist)[0].reshape(-1, 2)
    return pixels, rays, [local_depth(z, p) for p in lookup]


def _stats(values):
    if not values:
        return None
    a = np.asarray(values, float)
    require(np.isfinite(a).all(), "空间验证出现非有限偏差")
    return dict(
        mean_mm=float(a.mean()),
        rms_mm=float(np.sqrt(np.mean(a**2))),
        max_abs_mm=float(np.max(np.abs(a))),
    )


def verify_grid(samples, observations, hand, cfg, *, holdout=3):
    """各点参考仅由训练姿态的 RGB 棋盘几何得到，不使用留出图像或深度。"""
    require(len(observations) == holdout and len(samples) >= 12 + holdout, "独立验证观测不完整")
    shape = cfg["board"]
    indices = grid_indices(shape)
    obj = grid_points(shape, cfg["square_mm"])[indices]
    reference = np.mean([apply(g @ hand @ c, obj) for g, c in samples[:-holdout]], axis=0)
    rows = []
    for view, ((g, c), (pixels, rays, depths)) in enumerate(
        zip(samples[-holdout:], observations), start=len(samples) - holdout + 1
    ):
        # 用实拍亚像素射线和该幅图的 PnP 平面求交，保留角点自身的定位残差。
        normal = c[:3, 2]
        den = rays @ normal
        require(np.all(abs(den) > 1e-6), "验证视线与棋盘平面平行")
        expected_z = (normal @ c[:3, 3]) / den
        require(np.all(expected_z > 0), "棋盘几何深度无效")
        world = g @ hand
        rgb_xyz = apply(world, rays * expected_z[:, None])
        for i, (depth, reason) in enumerate(depths):
            delta = rgb_xyz[i] - reference[i]
            row = dict(
                view=view,
                point=i + 1,
                corner_index=indices[i],
                pixel=pixels[i].tolist(),
                reference_base_mm=reference[i].tolist(),
                rgb_base_mm=rgb_xyz[i].tolist(),
                dx_mm=float(delta[0]),
                dy_mm=float(delta[1]),
                xy_mm=float(np.linalg.norm(delta[:2])),
                pnp_camera_z_mm=float(expected_z[i]),
                depth_mm=depth,
                invalid_reason=reason,
                depth_delta_mm=None,
                rgbd_base_mm=None,
                rgbd_delta_base_mm=None,
                rgbd_distance_mm=None,
            )
            if depth is not None:
                measured = apply(world, rays[i] * depth)
                diff = measured - reference[i]
                row.update(
                    depth_delta_mm=float(depth - expected_z[i]),
                    rgbd_base_mm=measured.tolist(),
                    rgbd_delta_base_mm=diff.tolist(),
                    rgbd_distance_mm=float(np.linalg.norm(diff)),
                )
            rows.append(row)
    require(len(rows) == 9 * holdout, "平面验证观测不完整")
    valid = [r for r in rows if r["depth_mm"] is not None]
    summary = {k: _stats([r[k] for r in rows]) for k in ("dx_mm", "dy_mm", "xy_mm")}
    for j, axis in enumerate("xyz"):
        summary["rgbd_d" + axis + "_mm"] = _stats([r["rgbd_delta_base_mm"][j] for r in valid])
    for k in ("depth_delta_mm", "rgbd_distance_mm"):
        summary[k] = _stats([r[k] for r in valid])
    worst_xy = summary["xy_mm"]["max_abs_mm"]
    worst_depth = max((r["rgbd_distance_mm"] for r in valid), default=None)
    return dict(
        scope="single_plane_relative",
        reference="training_rgb_pnp_mean",
        absolute_xyz_verified=False,
        physical_points=9,
        views=holdout,
        error_sign="measured_minus_reference",
        depth_valid=len(valid),
        xy_max_allowed_mm=3.0,
        xy_passed=worst_xy <= 3.0,
        depth_diagnostic_only=True,
        rgbd_max_mm=worst_depth,
        depth_status=(
            "complete" if len(valid) == len(rows) else ("partial" if valid else "unavailable")
        ),
        rows=rows,
        summary=summary,
    )


def brief(result):
    xy = result["summary"]["xy_mm"]["max_abs_mm"]
    n = result["depth_valid"]
    rgbd = result["rgbd_max_mm"]
    detail = f"  三维差最大 {rgbd:.3f} mm" if rgbd is not None else ""
    return f"单平面 XY 最大 {xy:.3f} mm  深度有效 {n}/{9 * result['views']}{detail}"


def print_grid(result, message):
    message(
        f"单平面 9 点 × {result['views']} 个留出视角，观测减训练参考，单位 mm。未验证三层绝对精度。"
    )
    for row in result["rows"]:
        line = (
            f"第 {row['view']:02d} 组 P{row['point']}  "
            f"RGB ΔX {row['dx_mm']:+.3f}  ΔY {row['dy_mm']:+.3f}  XY {row['xy_mm']:.3f}"
        )
        if row["rgbd_delta_base_mm"] is None:
            message(line + "  深度无效 · " + row["invalid_reason"])
        else:
            dx, dy, dz = row["rgbd_delta_base_mm"]
            message(
                line + f"  RGB-D 基座 ΔX {dx:+.3f}  ΔY {dy:+.3f}  ΔZ {dz:+.3f}"
                f"  三维差 {row['rgbd_distance_mm']:.3f}  光轴深度差 {row['depth_delta_mm']:+.3f}"
            )
    for key, name in (
        ("dx_mm", "RGB ΔX"),
        ("dy_mm", "RGB ΔY"),
        ("xy_mm", "RGB XY"),
        ("rgbd_dx_mm", "RGB-D 基座 ΔX"),
        ("rgbd_dy_mm", "RGB-D 基座 ΔY"),
        ("rgbd_dz_mm", "RGB-D 基座 ΔZ"),
        ("rgbd_distance_mm", "RGB-D 三维差"),
        ("depth_delta_mm", "相机光轴深度差"),
    ):
        m = result["summary"][key]
        if m:
            message(
                f"{name}  均值 {m['mean_mm']:+.3f}  RMS {m['rms_mm']:.3f}  "
                f"最大绝对值 {m['max_abs_mm']:.3f} mm"
            )
    message(brief(result) + "。深度仅作诊断，不参与手眼求解或验收。")
    if result["depth_valid"] < 9 * result["views"]:
        message("深度观测不完整，仅统计有效点。请检查反光、距离和遮挡。")
    if (result["rgbd_max_mm"] or 0) > 3:
        message("单平面 RGB-D 三维差超过 3 mm，请在抓取前核查深度与对齐情况。")
