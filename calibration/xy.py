"""独立 XY 模式。候选由目标成像位置反算，预检、退回、停止沿用原控制器。"""

from dataclasses import dataclass
import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from .adaptive import Planner, SEED
from .heights import Z_MIN, Z_MAX
from .hand_eye import grid_points, rotation_spread, fit_model, _refine, plane_residual
from robot.robot_controller import PathRejected
from planner import Step
from vision.coordinate import (
    apply,
    require,
    observation_pose,
    distance,
    tilt_features,
    TILT_SLOPE_LIMIT,
    TILT_LIMIT_MM,
)

# 每一圈按相邻区域走，换高度时从上一圈的结束方向进入。
# (目标中心偏移 / 图像尺寸)，仅用于选点，不当作实测覆盖。
_RING = np.array(
    [(-0.22, 0), (-0.15, -0.16), (0.15, -0.16), (0.22, 0), (0.15, 0.16), (-0.15, 0.16)]
)
_VALID = np.array(
    [(-0.20, -0.12), (0.09, -0.18), (0.21, -0.04), (0.18, 0.13), (-0.08, 0.17), (-0.21, 0.06)]
)
GOALS = np.vstack([_RING, _RING[::-1], _RING, _VALID])
TARGETS = (None,) * SEED + (270,) * 6 + (310,) * 6 + (350,) * 6 + (350, 310, 270, 270, 310, 350)
TRAIN = SEED + 18
TOTAL = len(TARGETS)
RADIUS = 65
ANGLE = 21
LIMIT = 1.0
SHAPE_WEIGHT = 4.0
DEFAULT_TRAVEL_SPEED = 20
MAX_TRAVEL_SPEED = 30


def travel_speed(cfg, requested):
    """独立标定空载长段限速，不写入全局配置或修改控制器倍率。"""
    require(
        type(requested) is int and 8 <= requested <= MAX_TRAVEL_SPEED,
        "XY 标定长段速度应为 8～30 mm/s 的整数",
    )
    require(1 <= cfg["speed"] <= 60, "常规直线速度应为 1～60 mm/s")
    return min(requested, cfg["speed"])


def _pool(origin, x, board, cfg, frame):
    """沿目标像素反投影，联动平移和旋转。围绕光心转动时补偿腕装偏心。"""
    size = np.array(frame.image.shape[1::-1])
    centre = apply(board, grid_points(cfg["board"], cfg["square_mm"]).mean(axis=0))
    normal = board[:3, 2]
    require(abs(normal[2]) > 0.95, "初估棋盘倾角异常，请检查起点和支架")
    initial = origin @ x
    signed = (initial[:3, 3] - centre) @ normal
    layers = []
    for i, goal in enumerate(GOALS):
        # 每个位置保留不同转轴、偏移量和绕光轴转角，允许路径预检剔除候选。
        uv = (0.5 + goal * np.array([[1.0], [0.85], [0.68]])) * size
        ray = cv.undistortPoints(uv[:, None], frame.k, frame.dist).reshape(-1, 2)
        ang = np.rad2deg(np.arctan(ray[0]))
        offsets = (
            np.array(np.meshgrid([-7, -3, 0, 3, 7], [-6, 0, 6], [-9, -4, 0, 4, 9])).reshape(3, -1).T
        )
        rv = offsets + [ang[1], -ang[0], 0]
        rv = rv[np.linalg.norm(rv, axis=1) <= ANGLE]
        rot = initial[:3, :3] @ Rotation.from_rotvec(rv, degrees=True).as_matrix()
        flange = rot @ x[:3, :3].T
        for u, v in ray:
            direction = rot @ [u, v, 1.0]
            distance = -np.copysign(TARGETS[i + SEED], signed) / (direction @ normal)
            pos = centre - distance[:, None] * direction - flange @ x[:3, 3]
            dp = pos - origin[:3, 3]
            valid = (
                (distance > 0)
                & (np.linalg.norm(dp[:, :2], axis=1) <= RADIUS)
                & (dp[:, 2] >= Z_MIN)
                & (dp[:, 2] <= Z_MAX)
            )
            poses = np.repeat(origin[None], valid.sum(), axis=0)
            poses[:, :3, :3] = flange[valid]
            poses[:, :3, 3] = pos[valid]
            layers.append(poses)
    return np.concatenate(layers)


def _features(origin, poses):
    """以基座轴表示相对起点的位移和旋转，单位 mm、度。"""
    rot = Rotation.from_matrix(poses[:, :3, :3] @ origin[:3, :3].T)
    return np.column_stack((poses[:, :3, 3] - origin[:3, 3], rot.as_rotvec(degrees=True)))


def _joint_map(robot, origin, q0):
    """仅做只读逆解和路径查询，差分估算局部关节变化。探测点绝不交给运动队列。"""
    radii = np.array([5.0, 5.0, 5.0, 2.0, 2.0, 2.0])
    probes = []
    for axis, radius in enumerate(radii):
        for sign in (-1, 1):
            m = origin.copy()
            if axis < 3:
                m[axis, 3] += sign * radius
            else:
                v = np.eye(3)[axis - 3] * sign * radius
                m[:3, :3] = Rotation.from_rotvec(v, degrees=True).as_matrix() @ origin[:3, :3]
            probes.append(Step(f"起点局部逆解 {axis + 1}/{sign:+}", m, slow=True))
    try:
        items = robot.check(probes)
    except PathRejected as exc:
        raise RuntimeError(f"起点附近关节预检失败，请调整起点。{exc}") from exc
    require(len(items) == len(probes), "局部逆解预检不完整")
    joints = np.array([target for _, _, target in items])
    require(np.max(abs(joints - q0)) < 25, "起点附近关节解跳变，请调整起点")
    return (joints[1::2] - joints[::2]) / (2 * radii[:, None])


def _transition(dq):
    # 为局部线性近似误差留余量。实际放行始终由完整路径预检决定。
    return 0.04 * dq + 0.75 * np.maximum(0, dq - 16) ** 1.5


class XYBasePlanner(Planner):
    train, total = TRAIN, TOTAL
    updates = (SEED, 13, 19, TRAIN)

    def slow_segment(self, start, end):
        if self.prediction is None:
            return True
        # 短段和以转姿为主的段不提速。丢板退回另由 Planner.retreat 固定为慢速。
        mm, degrees = distance(start, end)
        return mm < 15 or mm < 1.5 * degrees


class XYPlanner(XYBasePlanner):
    joint_map = None

    def plan(self, robot, accepted, message):
        if self.prediction is not None:
            require(not robot.guard(True).queued, "预检期间队列非空")
            if self.joint_map is None:
                message("试采完成，正在只读查询起点附近的关节变化，规划剩余路线及回程")
                self.joint_map = _joint_map(robot, self.origin, self.q0)
            self.current_delta = robot.guard(True).joints - self.q0
        return super().plan(robot, accepted, message)

    def candidates(self, n, x, board, cfg, frame):
        self.size = np.array(frame.image.shape[1::-1])
        if n != SEED:
            return self.pool
        return np.concatenate([self.pool, _pool(self.origin, x, board, cfg, frame)])

    def select_ids(self, accepted):
        p = self.prediction
        if p is None:
            # 第一次只预检试采和回程，不能用未标定的相机预测大角度路径。
            return super().select_ids(accepted)[: SEED - len(accepted)]
        features = _features(self.origin, self.pool)
        rot = features[:, 3:]
        joints = (
            features @ self.joint_map if self.joint_map is not None else np.zeros_like(features)
        )
        peak = np.max(abs(joints), axis=1)
        penalty = 0.07 * peak + 1.1 * np.maximum(0, peak - 22) ** 1.5
        if self.rejected:
            # 同一区域、近似角度的候选点可能再次触发相同的逆解失败。
            scale = np.array([15, 15, 15, 5, 5, 5])
            nearby = cdist(features / scale, features[list(self.rejected)] / scale)
            penalty += 12 * np.maximum(0, 1 - nearby.min(axis=1))
        prev = np.asarray(accepted)
        rv = _features(self.origin, prev)[:, 3:]
        positions = prev[:, :3, 3]
        centres = p.outlines.mean(axis=1) / self.size - 0.5
        available = (p.margins >= p.required) & (np.linalg.norm(rot, axis=1) > 6)
        available[list(self.rejected) + list(self.missed)] = False
        # 从回程倒推，防止贪心选点后跨区或换高度时无路可走。
        reachable = {}
        next_pos, next_rot = self.origin[None, :3, 3], np.zeros((1, 3))
        next_q, cost = np.zeros((1, 6)), np.zeros(1)
        for i in reversed(range(len(accepted), TOTAL)):
            gaps = np.linalg.norm(centres - GOALS[i - SEED], axis=1)
            mask = available & (abs(p.distances - TARGETS[i]) <= 5) & (gaps < 0.13)
            ids = np.flatnonzero(mask)
            t = self.pool[ids, :3, 3]
            a = rot[ids]
            dp, da = cdist(t, next_pos), cdist(a, next_rot)
            valid = (dp < 85) & (da < 23) & ((dp > 7) | (da > 4))
            ok = valid.any(axis=1)
            require(ok.any(), f"第 {i+1} 组无可接续候选，请居中棋盘并让起点垂距接近 310 mm")
            dq = cdist(joints[ids], next_q, metric="chebyshev")
            links = cost + _transition(dq) + 0.03 * dp + 0.09 * da
            future = np.where(valid, links, np.inf).min(axis=1)[ok]
            ids = ids[ok]
            reachable[i] = ids, future
            cost = future + penalty[ids] + 55 * gaps[ids] - 0.3 * np.linalg.norm(rot[ids], axis=1)
            next_q = joints[ids]
            next_pos, next_rot = t[ok], a[ok]
        indices = []
        last_q = self.current_delta if self.joint_map is not None else np.zeros(6)
        for i in range(len(accepted), TOTAL):
            goal = GOALS[i - SEED]
            idx, future = reachable[i]
            a = rot[idx]
            t = self.pool[idx, :3, 3]
            da = np.linalg.norm(a[:, None] - rv, axis=2)
            dp = np.linalg.norm(t[:, None] - positions, axis=2)
            gap = np.linalg.norm(centres[idx] - goal, axis=1)
            keep = (
                (gap < 0.13)
                & (dp[:, -1] < 85)
                & (da[:, -1] < 23)
                & ((dp > 7) | (da > 4)).all(axis=1)
            )
            require(keep.any(), f"第 {i+1} 组无合适姿态，请居中棋盘并让起点垂距接近 310 mm")
            # 沿当前最弱的两个旋转方向补充信息，同时限制相邻运动量。
            scatter = rv.T @ rv + a[:, :, None] * a[:, None, :]
            spread = np.sqrt(np.maximum(0, np.linalg.eigvalsh(scatter)))
            score = (
                spread[:, 1]
                + 0.4 * spread[:, 0]
                + 0.38 * np.linalg.norm(a, axis=1)
                + 0.72 * np.minimum(da.min(axis=1), 14)
                + 0.09 * np.minimum(dp.min(axis=1), 35)
                - 60 * gap
                - 0.25 * da[:, -1]
                - 0.065 * dp[:, -1]
                - 0.5 * abs(p.distances[idx] - TARGETS[i])
                - penalty[idx]
                - future
                - _transition(np.max(abs(joints[idx] - last_q), axis=1))
            )
            if i > TRAIN:
                # 验证组单独计算第二旋转轴，训练集的丰富姿态不能替代验证覆盖。
                anchor = rv[TRAIN]
                past = rv[TRAIN:] - anchor
                delta = a - anchor
                axes = past.T @ past + delta[:, :, None] * delta[:, None, :]
                second = np.sqrt(np.maximum(0, np.linalg.eigvalsh(axes)[:, 1]))
                score += 1.6 * np.minimum(second, 22)
                score += 0.7 * np.minimum(da[:, TRAIN:].max(axis=1), 30)
            if self.missed:
                near = centres[list(self.missed)]
                score -= 6 * np.maximum(
                    0, 1 - np.linalg.norm(centres[idx, None] - near, axis=2).min(axis=1) / 0.06
                )
            j = int(idx[np.argmax(np.where(keep, score, -np.inf))])
            indices.append(j)
            last_q = joints[j]
            available[j] = False
            rv = np.vstack([rv, rot[j]])
            positions = np.vstack([positions, self.pool[j, :3, 3]])
        return indices


@dataclass(frozen=True)
class TrainingFit:
    hand: np.ndarray
    board: np.ndarray
    method: str
    field: dict
    diagnostic: dict

    def for_projection(self, poses):
        return observation_pose(poses, {"position_xy": self.field})


MIN_FIT = 20
SELECTION_METHOD = "geometry_stability_v2"
ADAPTIVE_METHOD = "adaptive_all_views_v1"
ADAPTIVE_RIDGE = np.array([200.0] * 6 + [300.0] * 4)
STABILITY_METRICS = ("cv_rms_mm", "xy_p95_mm", "translation_mm", "rotation_deg")
METRIC_LABELS = ("折外 RMS", "折间 XY P95", "手眼平移差", "手眼转角差")


def _eligible(history):
    """全量拟合是基准。各项独立比较，避免把角度、毫米相加或用一项抵消另一项。"""
    baseline = np.array([history[0][key] for key in STABILITY_METRICS])
    require(history[0]["count"] == TRAIN, "选点缺少全量基准")
    candidates = []
    for i, row in enumerate(history):
        values = np.array([row[key] for key in STABILITY_METRICS])
        require(np.isfinite(values).all() and (values >= 0).all(), "选点稳定性指标异常")
        worse = [label for label, diff in zip(METRIC_LABELS, values - baseline) if diff > 0]
        if i == 0:
            row["decision"] = "全量基准"
        elif worse:
            row["decision"] = "、".join(worse) + "高于全量基准"
            continue
        elif not np.any(baseline - values >= 0.001):
            # 0.001 mm 或 0.001° 是日志的显示精度，过滤浮点噪声导致的删点。
            row["decision"] = "改善不足显示精度"
            continue
        else:
            row["decision"] = "通过稳定性比较"
        candidates.append(i)
    return candidates


def _select_stable(history):
    candidates = _eligible(history)
    # 同等指标保留较多观测。决策不使用第 26～31 组。
    chosen = min(
        candidates,
        key=lambda i: (*(history[i][key] for key in STABILITY_METRICS), -history[i]["count"]),
    )
    history[chosen]["decision"] = "采用精简方案" if chosen else "保留全量基准"
    return chosen


def _removal(poses, ids):
    """保留起点和三档的 18 幅观测，逐步删除对六维位姿分布贡献最小的试采。"""
    features = np.c_[np.ones(TRAIN), _features(poses[0], poses) / [60, 60, 60, 20, 20, 20]]
    options = []
    for j in ids[(ids > 0) & (ids < SEED)]:
        f = features[ids[ids != j]]
        sign, volume = np.linalg.slogdet(f.T @ f + np.eye(7) * 1e-8)
        require(sign > 0 and np.isfinite(volume), "自动选点的位姿分布异常")
        options.append((float(volume), int(j)))
    return max(options)[1]


def _adaptive_layout(ids):
    # 首组仍定义坐标原点，但其棋盘观测和其他帧一样可以不参与拟合。
    return (
        np.count_nonzero(ids < SEED) >= 3
        and all(
            np.count_nonzero((ids >= start) & (ids < start + 6)) >= 4
            for start in range(SEED, TRAIN, 6)
        )
        and np.bincount(ids % 3, minlength=3).min() >= 4
    )


def _adaptive_fit(training, pixels, k, dist, cfg, poses, notify):
    """逐一试删全部训练观测，然后合并单独有益的删点。验证帧不进入筛选。"""
    all_ids = np.arange(TRAIN)
    centers = np.asarray(pixels).reshape(TRAIN, -1, 2).mean(axis=1)
    size = np.asarray(cfg.get("image_size", ()))
    require(size.shape == (2,) and (size > 0).all(), "自适应选点缺少图像尺寸")
    history, fits, blocked = [], [], []

    def attempt(omit):
        ids = np.delete(all_ids, omit)
        numbers = [int(j) + 1 for j in sorted(omit)]
        if notify:
            notify("自适应选点 · " + (f"试排除 {numbers}，三折复测" if omit else "拟合 25 组基准"))
        if omit:
            kept = poses[ids]
            rot = kept[:, :3, :3]
            pairs = rot[:, None].transpose(0, 1, 3, 2) @ rot[None, :]
            # 运行端传入实际分辨率，复算沿用同一设置。
            if not (
                _adaptive_layout(ids)
                and rotation_spread(kept) >= 0.50
                and Rotation.from_matrix(pairs.reshape(-1, 3, 3)).magnitude().max()
                >= np.deg2rad(25)
                and np.linalg.svd(kept[:, :3, 3] - poses[0, :3, 3], compute_uv=False)[-1] >= 25
                and (centers[ids].min(axis=0) <= size * [0.38, 0.41]).all()
                and (centers[ids].max(axis=0) >= size * [0.62, 0.59]).all()
            ):
                blocked.append(dict(omitted_views=numbers, decision="几何覆盖不足"))
                if notify:
                    notify(f"排除 {numbers} 后几何覆盖不足，跳过该组合")
                return
        fit = _fit_subset(training, pixels, k, dist, cfg, poses, ids, True, True, adaptive=True)
        dg = fit.diagnostic
        history.append(
            dict(
                count=len(ids),
                omitted_views=numbers,
                cv_rms_mm=dg["cv_rms_mm"],
                xy_p95_mm=dg["fold_spread_mm"]["p95"],
                **dg["fold_hand_spread"],
                position_active=fit.field is not None,
            )
        )
        fits.append(fit)
        if notify:
            row = history[-1]
            notify(
                f"{len(ids)} 组 RMS {row['cv_rms_mm']:.3f} mm，折间 P95 {row['xy_p95_mm']:.3f} mm，"
                f"平移差 {row['translation_mm']:.3f} mm，转角差 {row['rotation_deg']:.3f}°"
            )

    attempt([])
    for j in range(TRAIN):
        attempt([j])
    # 只合并单独删除时通过四项比较的候选，组合也必须重新完整求解。
    useful = sorted(
        [history[i] for i in _eligible(history) if i],
        key=lambda row: tuple(row[key] for key in STABILITY_METRICS),
    )
    for n in range(2, min(len(useful), TRAIN - MIN_FIT) + 1):
        attempt([row["omitted_views"][0] - 1 for row in useful[:n]])
    chosen = _select_stable(history)
    result = fits[chosen]
    omitted = history[chosen]["omitted_views"]
    selected = [i for i in range(1, TRAIN + 1) if i not in omitted]
    reason = "精简后四项指标均不变差" if omitted else "精简未同时满足精度和稳定性条件"
    result.diagnostic["selection"] = dict(
        method=ADAPTIVE_METHOD,
        selected_views=selected,
        omitted_views=omitted,
        chosen_count=len(selected),
        history=history,
        blocked=blocked,
        reason=reason,
        best_cv_mm=min(row["cv_rms_mm"] for row in history),
    )
    if notify:
        notify(f"自适应采用 {len(selected)} 组，排除 {omitted}。{reason}，仍检查全部 25 组投影")
    return result


def fit_training(
    training, pixels, k, dist, cfg, *, stabilize=False, iterative=False, adaptive=False, notify=None
):
    """仅在训练内比较刚体与局部线性模型，按原始帧号固定三折。"""
    require(len(training) == len(pixels) == TRAIN, "位置模型只接受 25 组训练观测")
    poses = np.array([g for g, _ in training])
    if adaptive:
        return _adaptive_fit(training, pixels, k, dist, cfg, poses, notify)
    ids = np.arange(TRAIN)
    if not iterative:
        return _fit_subset(training, pixels, k, dist, cfg, poses, ids, stabilize, False)

    # 选点只见到前 25 组。所有候选均在同一批 25 个折外观测上评分，
    # 被精简的图片仍参与检查，不允许靠删除误差大的帧降低评价难度。
    history = []
    fits = []
    dropped = None
    while True:
        if notify:
            notify(f"自动选点 · {len(ids)} 组拟合，原 25 组分三折复测")
        fit = _fit_subset(training, pixels, k, dist, cfg, poses, ids, True, True)
        score = fit.diagnostic["cv_rms_mm"]
        p95 = fit.diagnostic["fold_spread_mm"]["p95"]
        hand_spread = fit.diagnostic["fold_hand_spread"]
        d, a = distance(fits[-1].hand, fit.hand) if fits else (0.0, 0.0)
        history.append(
            dict(
                count=len(ids),
                removed_view=dropped,
                cv_rms_mm=score,
                xy_p95_mm=p95,
                translation_mm=hand_spread["translation_mm"],
                rotation_deg=hand_spread["rotation_deg"],
                position_active=fit.field is not None,
                hand_step_mm=float(d),
                hand_step_deg=float(a),
            )
        )
        fits.append(fit)
        if notify:
            notify(
                f"{len(ids)} 组折外 RMS {score:.3f} mm，折间 XY P95 {p95:.3f} mm，"
                f"手眼平移差 {hand_spread['translation_mm']:.3f} mm、转角差 {hand_spread['rotation_deg']:.3f}°"
            )
        if len(ids) == MIN_FIT:
            break
        index = _removal(poses, ids)
        candidate = ids[ids != index]
        if rotation_spread(poses[candidate]) < 0.50:
            break
        ids = candidate
        dropped = index + 1
    chosen = _select_stable(history)
    result = fits[chosen]
    omitted = sorted(row["removed_view"] for row in history[1 : chosen + 1])
    selected = [i for i in range(1, TRAIN + 1) if i not in omitted]
    result.diagnostic["selection"] = dict(
        method=SELECTION_METHOD,
        selected_views=selected,
        omitted_views=omitted,
        history=history,
        best_cv_mm=min(row["cv_rms_mm"] for row in history),
        chosen_count=len(selected),
        reason=(
            "四项指标均不劣于全量，按折外 RMS 和稳定性择优"
            if chosen
            else "没有精简方案同时满足稳定性要求，保留全量"
        ),
    )
    if notify:
        notify(
            f"手眼采用 {len(selected)} 组。{result.diagnostic['selection']['reason']}。全部 25 组仍检查投影"
        )
    return result


def _fold_stability(hands, cameras, plane, rays, obj):
    """三折手眼两两比较，在同一个训练参考面上比较同一像素的落点。"""
    require(len(hands) == len(cameras) == 3, "训练三折模型不完整")
    pairs = [distance(hands[i], hands[i - 1]) for i in range(3)]
    hits = np.array([plane_residual(cam, plane, rays, obj) for cam in cameras])
    spread = np.linalg.norm(hits - np.roll(hits, 1, axis=0), axis=-1).max(axis=0)
    require(np.isfinite(pairs).all() and np.isfinite(spread).all(), "训练稳定性指标无效")
    return dict(
        fold_hand_spread=dict(
            translation_mm=float(max(d for d, _ in pairs)),
            rotation_deg=float(max(a for _, a in pairs)),
        ),
        fold_spread_mm=dict(
            median=float(np.median(spread)),
            p95=float(np.percentile(spread, 95)),
            maximum=float(spread.max()),
            worst_view=int(spread.max(axis=1).argmax()) + 1,
        ),
    )


def _fit_subset(training, pixels, k, dist, cfg, poses, ids, stabilize, compare, *, adaptive=False):
    origin = poses[0, :3, 3]
    dp = poses[:, :3, 3] - origin
    weight = SHAPE_WEIGHT if stabilize else 0.0
    offsets = dp
    if adaptive:
        weight = 3.0
        offsets = np.c_[dp, tilt_features(poses, origin, poses[0, :3, :3])]
    diagnostic = dict(active=False, folds=[], shape_weight=weight)
    if adaptive:
        diagnostic["ridge_weights"] = ADAPTIVE_RIDGE.tolist()
    shape, square = cfg["board"], cfg["square_mm"]
    pixels = np.asarray(pixels, float)
    hand, reference, method = fit_model(
        [training[i] for i in ids],
        shape,
        square,
        pixels[ids],
        k,
        dist,
        xy_fit=True,
        shape_weight=weight,
    )
    rigid = TrainingFit(hand, reference, method, None, diagnostic)
    sufficient = np.linalg.svd(dp[ids], compute_uv=False)[-1] >= 25
    if not sufficient and not compare:
        diagnostic["reason"] = "训练位置变化不足，保留刚体模型"
        return rigid
    obj = grid_points(shape, square)
    uv = cv.undistortPoints(pixels.reshape(-1, 1, 2), k, dist)
    rays = np.c_[uv.reshape(-1, 2), np.ones(len(uv))].reshape(TRAIN, -1, 3)

    def bounded_fit(base, fit, *, final=False):
        subset = [training[i] for i in fit]
        parameters = pixels[fit], k, dist, shape, square, True
        options = dict(shape_weight=weight, ridge=ADAPTIVE_RIDGE if adaptive else None)
        x, plane, gradient = _refine(base, subset, *parameters, offsets=offsets[fit], **options)
        # 折内只使用拟合帧。最终参数还需覆盖未入选的训练帧。
        bounds = offsets if adaptive and final else offsets[fit]
        peak = float(np.linalg.norm(bounds @ gradient, axis=1).max())
        slope = float(np.linalg.norm(gradient[:3], 2))
        # 以同一比例收缩整个梯度，再用全部拟合帧重求外参及平面，不能只截断超限帧。
        scale = max(1.0, peak / 4.0, slope / 0.06)
        if adaptive:
            scale = max(
                scale,
                np.linalg.norm(gradient[3:], 2) / TILT_SLOPE_LIMIT,
                np.linalg.norm(bounds[:, 3:] @ gradient[3:], axis=1).max() / TILT_LIMIT_MM,
            )
        if scale > 1:
            gradient = gradient / (scale * (1 + 1e-12))
            adjusted = poses[fit].copy()
            adjusted[:, :2, 3] += offsets[fit] @ gradient
            shifted = [(g, sample[1]) for g, sample in zip(adjusted, subset)]
            x, plane, _ = _refine(x, shifted, *parameters, **options)
        field = dict(origin_mm=origin.tolist(), gradient=gradient[:3].tolist())
        if adaptive:
            field.update(
                origin_rotation=poses[0, :3, :3].tolist(), tilt_gradient=gradient[3:].tolist()
            )
        return (
            x,
            plane,
            field,
            dict(initial_peak_mm=peak, initial_slope=slope, refit=bool(scale > 1)),
        )

    rigid_hands, position_hands, fold_cameras = [], [], []
    scores = np.zeros((2, TRAIN))
    improved = True
    for fold in range(3):
        fit, val = ids[ids % 3 != fold], np.arange(fold, TRAIN, 3)
        subset = [training[i] for i in fit]
        base, board, _ = fit_model(
            subset,
            shape,
            square,
            pixels[fit],
            k,
            dist,
            preliminary=True,
            xy_fit=True,
            shape_weight=weight,
        )
        rigid_hands.append(base)
        before = plane_residual(poses[val] @ base, board, rays[val], obj)
        scores[0, val] = np.mean(np.sum(before**2, axis=2), axis=1)
        if not sufficient:
            continue
        candidate, plane, field, stats = bounded_fit(base, fit)
        cam = observation_pose(poses, {"position_xy": field}) @ candidate
        position_hands.append(candidate)
        fold_cameras.append(cam)
        after = plane_residual(cam[val], plane, rays[val], obj)
        scores[1, val] = np.mean(np.sum(after**2, axis=2), axis=1)
        rms = [float(np.sqrt(np.mean(np.sum(v**2, axis=2)))) for v in (before, after)]
        diagnostic["folds"].append(dict(rigid_mm=rms[0], position_mm=rms[1], **stats))
        if rms[0] - rms[1] < max(0.05, 0.15 * rms[0]):
            improved = False
            if not compare:
                break
    if compare:
        require(np.isfinite(scores).all(), "训练分折复测无效")
        diagnostic["cv_rms_mm"] = float(np.sqrt(scores[0].mean()))
        diagnostic.update(
            _fold_stability(rigid_hands, [poses @ h for h in rigid_hands], reference, rays, obj)
        )
    if not sufficient or not improved:
        diagnostic["reason"] = (
            "训练分折改善不足" if sufficient else "训练位置变化不足"
        ) + "，保留刚体模型"
        return rigid
    candidate, plane, field, stats = bounded_fit(hand, ids, final=True)
    gradient = np.array(field["gradient"])
    correction = dp @ gradient
    if adaptive:
        extra = offsets[:, 3:] @ field["tilt_gradient"]
        correction += extra
        diagnostic["tilt_peak_mm"] = float(np.linalg.norm(extra, axis=1).max())
    diagnostic.update(
        **stats,
        peak_mm=float(np.linalg.norm(correction, axis=1).max()),
        slope=float(np.linalg.norm(gradient, 2)),
    )
    if diagnostic["slope"] > 0.06 or diagnostic["peak_mm"] > 4:
        diagnostic["reason"] = "训练位置修正超出范围，保留刚体模型"
        return rigid
    if compare:
        diagnostic["cv_rms_mm"] = float(np.sqrt(scores[1].mean()))
    if stabilize:
        diagnostic.update(_fold_stability(position_hands, fold_cameras, plane, rays, obj))
    diagnostic.update(
        active=True, rigid_hand=hand.tolist(), reason="训练内三折均改善，采用局部 XY 位置修正"
    )
    return TrainingFit(candidate, plane, method + " + position XY", field, diagnostic)


def fit_indices(numbers, method=None):
    """报告组号从 1 开始，验证组不允许进入手眼参考面。"""
    require(isinstance(numbers, list) and all(type(v) is int for v in numbers), "手眼选点编号无效")
    ids = np.asarray(numbers, dtype=int) - 1
    require(
        MIN_FIT <= len(ids) <= TRAIN
        and np.all(np.diff(ids) > 0)
        and ids[0] >= 0
        and ids[-1] < TRAIN
        and (
            _adaptive_layout(ids)
            if method == ADAPTIVE_METHOD
            else ids[0] == 0 and np.array_equal(ids[-(TRAIN - SEED) :], np.arange(SEED, TRAIN))
        ),
        "手眼选点编号不完整或越界",
    )
    return ids


def audit(samples, observations, hand, model, cfg, *, selection=None):
    """传入未修正的实测法兰位姿。参考平面仅由训练数据建立。"""
    require(len(samples) == len(observations) == TOTAL, "XY 观测数量不完整")
    poses = [observation_pose(g, model) for g, _ in samples]
    pixels = np.asarray(observations, float).reshape(TOTAL, -1, 2)
    size = np.asarray(model["image_size"])
    obj = grid_points(cfg["board"], cfg["square_mm"])
    ids = (
        np.arange(TRAIN)
        if selection is None
        else fit_indices(selection["selected_views"], selection.get("method"))
    )
    refs = np.asarray([poses[i] @ hand @ samples[i][1] for i in ids])
    reference = np.mean([apply(r, obj) for r in refs], axis=0)
    normal = Rotation.from_matrix(refs[:, :3, :3]).mean().as_matrix()[:, 2]
    uv = pixels[TRAIN:].reshape(-1, 1, 2)
    xy = cv.undistortPoints(
        uv, np.array(model["camera_matrix"]), np.array(model["color_distortion"])
    )
    rays = np.c_[xy.reshape(-1, 2), np.ones(len(uv))].reshape(TOTAL - TRAIN, -1, 3)
    cameras = np.asarray(poses[TRAIN:]) @ hand
    directions = rays @ cameras[:, :3, :3].transpose(0, 2, 1)
    scale = ((reference.mean(axis=0) - cameras[:, :3, 3]) @ normal)[:, None] / (directions @ normal)
    require(np.isfinite(scale).all() and (scale > 0).all(), "XY 复测射线不正确")
    hits = cameras[:, None, :3, 3] + directions * scale[..., None]
    delta = (hits - reference)[..., :2]
    error = np.linalg.norm(delta, axis=2)
    groups = {}
    for name, sl in (("train", ids), ("validation", np.arange(TRAIN, TOTAL))):
        centres = pixels[sl].mean(axis=1) / size
        low, high = centres.min(axis=0), centres.max(axis=0)
        group_poses = np.asarray(poses)[sl]
        rotations = group_poses[:, :3, :3]
        pairs = rotations[:, None].transpose(0, 1, 3, 2) @ rotations[None]
        angles = np.degrees(Rotation.from_matrix(pairs.reshape(-1, 3, 3)).magnitude())
        spread = rotation_spread(group_poses)
        groups[name] = dict(
            centre_min=low.tolist(),
            centre_max=high.tolist(),
            max_relative_deg=float(angles.max()),
            second_axis_rad=spread,
            pairs_over_20=int((angles > 20).sum() // 2),
            covered=bool(
                (low <= [0.38, 0.41]).all()
                and (high >= [0.62, 0.59]).all()
                and angles.max() >= 25
                and spread >= (0.50 if name == "train" else 0.28)
            ),
        )
    rows = []
    for i, e in enumerate(error):
        rows.append(
            dict(
                view=TRAIN + i + 1,
                centre_px=pixels[TRAIN + i].mean(axis=0).tolist(),
                mean_xy_mm=delta[i].mean(axis=0).tolist(),
                max_mm=float(e.max()),
                worst_xy_mm=delta[i, e.argmax()].tolist(),
                delta_xy_mm=delta[i].tolist(),
            )
        )
    worst = float(error.max())
    bins = np.clip((pixels[TRAIN:] * 3 / size).astype(int), 0, 2)
    regions = []
    for cell in range(9):
        mask = bins[..., 1] * 3 + bins[..., 0] == cell
        values = delta[mask]
        regions.append(
            dict(
                cell=cell,
                count=len(values),
                mean_xy_mm=values.mean(axis=0).tolist() if len(values) else None,
                max_mm=float(error[mask].max()) if len(values) else None,
            )
        )
    return dict(
        **groups,
        fit_views=(ids + 1).tolist(),
        rows=rows,
        regions=regions,
        reference="training_plane",
        absolute_xy_verified=False,
        max_mm=worst,
        limit_mm=LIMIT,
        rms_mm=float(np.sqrt(np.mean(error**2))),
        passed=worst <= LIMIT and all(part["covered"] for part in groups.values()),
    )
