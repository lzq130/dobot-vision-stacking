"""在起点附近选择手眼采样姿态。此模块只计算和预检，不下发运动。"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist

from robot.robot_controller import PathRejected
from planner import Step
from vision.coordinate import distance, matrix, require
from .heights import expanded_pool, heights, TARGETS
from .hand_eye import fit_model, grid_points, rotation_spread


SEED = 7
TRAIN = 17
TOTAL = 20
UPDATES = (SEED, 10, 14, TRAIN)
MAX_REJECTIONS = 24
MAX_RETREATS = 3
MAX_FLANGE_TILT = 15


def candidate_pool(origin):
    """候选点均以同一法兰起点为基准，不叠加前次偏移。"""
    require(
        origin[2, 2] <= -np.cos(np.deg2rad(MAX_FLANGE_TILT)),
        "请先使法兰 Z 轴朝下，偏离竖直不超过 15°",
    )
    poses = []
    # 倾角、绕轴转角、上移、水平补偿。前两圈用于没有外参时的试采。
    for ring, (tilt, yaw, dz, offset) in enumerate(
        (
            (4, 2, 7, 5),
            (3.5, 1.5, 10, 3),
            (10, 4, 16, 18),
            (10, 3, 8, 12),
            (9, 5, 12, -9),
            (8, 7, 15, 6),
            (7, 8, 6, 14),
            (6, 6, 18, -5),
            (5, 4, 12, 10),
        )
    ):
        for i in range(12):
            theta = np.deg2rad(i * 30 + (ring % 2) * 15)
            axis = np.array([np.cos(theta), np.sin(theta), 0.0])
            turn = Rotation.from_rotvec(tilt * axis, degrees=True)
            shift = origin[:3, :3] @ np.array([-axis[1], axis[0], 0.0]) * offset
            shift[2] = dz
            for z in (yaw, -yaw):
                roll = Rotation.from_euler("z", z, degrees=True)
                r = origin[:3, :3] @ (turn * roll).as_matrix()
                poses.append(matrix(r, origin[:3, 3] + shift))
    return np.asarray(poses)


def project(poses, x, base_board, points, frame):
    """将同一静止棋盘投影到各候选相机坐标系，保留彩色相机畸变。"""
    views = np.linalg.inv(np.asarray(poses) @ x) @ base_board
    xyz = points @ views[:, :3, :3].transpose(0, 2, 1) + views[:, None, :3, 3]
    valid = np.isfinite(xyz).all(axis=(1, 2)) & (xyz[:, :, 2].min(axis=1) > 0)
    pixels = np.full((*xyz.shape[:2], 2), np.nan)
    if valid.any():
        uv = cv.projectPoints(
            xyz[valid].reshape(-1, 3), np.zeros(3), np.zeros(3), frame.k, frame.dist
        )[0]
        pixels[valid] = uv.reshape(-1, len(points), 2)
    return pixels


def perimeter(cfg):
    # 外圈黑白格的完整边界，不仅是 11×8 个内角点。
    w, h = cfg["board"]
    outline = np.array([[-1, -1], [w, -1], [w, h], [-1, h]], float)
    sides = np.linspace(outline, np.roll(outline, -1, axis=0), 12, endpoint=False, axis=1)
    xy = sides.reshape(-1, 2) * cfg["square_mm"]
    return np.c_[xy, np.zeros(len(xy))]


@dataclass
class Forecast:
    margins: np.ndarray
    outlines: np.ndarray
    required: float
    error: float
    method: str
    distances: np.ndarray = None
    pool: np.ndarray = None


def forecast(pool, samples, observations, cfg, frame, *, planner=None, trained=None):
    """初步估计手眼变换，按训练点的像素残差为预测视野留出余量。"""
    n = len(samples)
    require(
        n in (planner.updates if planner else UPDATES) and len(observations) == n,
        "预测只允许使用本轮的训练样本",
    )
    shape, mm = cfg["board"], cfg["square_mm"]
    poses = np.asarray([g for g, _ in samples])
    require(
        (trained is not None) == (planner is not None and n == planner.train),
        "XY 训练模型与预测阶段不匹配",
    )
    if trained is not None:
        x, base_board, method = trained.hand, trained.board, trained.method
        poses = trained.for_projection(poses)
    else:
        x, base_board, method = fit_model(
            samples,
            shape,
            mm,
            observations,
            frame.k,
            frame.dist,
            preliminary=n < (planner.train if planner else TRAIN),
        )
    training = project(poses, x, base_board, grid_points(shape, mm), frame)
    errors = np.linalg.norm(training - np.asarray(observations).reshape(training.shape), axis=2)
    error = float(errors.max())
    worst = int(errors.max(axis=1).argmax()) + 1
    if trained is not None:
        trained.diagnostic.update(worst_view=worst, max_prediction_error_px=error)
    require(
        np.isfinite(error) and error <= 8,
        f"初估投影与实拍不符，第 {worst} 组最大角点偏差 {error:.2f} px（上限 8 px），请检查棋盘或支架是否移动",
    )
    if planner is not None:
        pool = planner.candidates(n, x, base_board, cfg, frame)
    elif n == SEED:
        pool = expanded_pool(pool, samples[0][0], x, base_board)
    # 视觉投影使用修正后的相机位置。控制器预检和实际运动必须使用原始法兰目标。
    projected_pool = trained.for_projection(pool) if trained is not None else pool
    distances = heights(np.linalg.inv(projected_pool @ x) @ base_board)
    outlines = project(projected_pool, x, base_board, perimeter(cfg), frame)
    size = np.array(frame.image.shape[1::-1]) - 1
    margins = np.minimum(outlines, size - outlines).min(axis=(1, 2))
    margins[~np.isfinite(margins)] = -np.inf
    reserve = (32 if n == SEED else 22) + 2 * error
    return Forecast(margins, outlines, reserve, error, method, distances, pool)


def select(pool, origin, accepted, rejected, prediction, *, missed=()):
    """综合非平行旋转、与既有样本的差异、视野余量及连续运动距离选点。"""
    available = np.ones(len(pool), dtype=bool)
    available[list(rejected)] = False
    bonus = np.zeros(len(pool))
    if prediction is not None:
        available &= prediction.margins >= prediction.required
        bonus = np.clip((prediction.margins - prediction.required) / 50, 0, 2)

    def vectors(m):
        return Rotation.from_matrix(origin[:3, :3].T @ m[:, :3, :3]).as_rotvec(degrees=True)

    angles = vectors(pool)
    small = np.linalg.norm(angles, axis=1) < 4.5
    if missed:
        available[list(missed)] = False
        # 试采时优先换倾斜方向。有预测后，还要避开预计成像位置几乎相同的候选。
        gap = np.linalg.norm(angles[:, None, :2] - angles[list(missed), :2], axis=2).min(axis=1)
        bonus[small] -= 2 * np.maximum(0, 4 - gap[small])
        if prediction is not None:
            failed = [j for j in missed if not small[j] and np.isfinite(prediction.margins[j])]
            if failed:
                centers = prediction.outlines.mean(axis=1)
                delta = centers[available, None, :] - centers[failed]
                separation = np.linalg.norm(delta, axis=2).min(axis=1)
                bonus[available] -= np.clip((60 - separation) / 10, 0, 6)
                bonus[available] += np.clip(
                    (prediction.margins[available] - prediction.required) / 80, 0, 2
                )
    rv = vectors(np.asarray(accepted))
    pos = np.asarray(accepted)[:, :3, 3]
    # 两个相邻验证档相隔 40 mm，法兰步长仍限制为 34 mm。
    # 从末档倒推有后继的候选，防止贪心选到无法跨档的位置。
    reachable = {}
    if prediction is not None and prediction.distances is not None:
        for k in reversed(range(max(len(accepted), TRAIN), TOTAL)):
            ids = np.flatnonzero(available & ~small & (abs(prediction.distances - TARGETS[k]) <= 5))
            if k + 1 in reachable:
                nxt = reachable[k + 1]
                links = (cdist(pool[ids, :3, 3], pool[nxt, :3, 3]) <= 34) & (
                    cdist(angles[ids], angles[nxt]) <= 14
                )
                ids = ids[links.any(axis=1)]
            reachable[k] = ids
    indices = []
    for index in range(len(accepted), TOTAL):
        da = np.linalg.norm(angles[:, None] - rv, axis=2)
        dp = np.linalg.norm(pool[:, None, :3, 3] - pos, axis=2)
        # 为实际到位误差留下空间，避免采到几乎重复的样本。
        different = ((da > 3.8) | (dp > 6.5)).all(axis=1)
        keep = available & different & (da[:, -1] <= 14) & (dp[:, -1] <= 34)
        keep &= small if index < SEED else ~small
        penalty = 0
        if prediction is not None and prediction.distances is not None and index >= SEED:
            gap_mm = np.abs(prediction.distances - TARGETS[index])
            keep &= gap_mm <= 5
            penalty = 0.8 * gap_mm
            if index in reachable:
                keep &= np.isin(np.arange(len(pool)), reachable[index])
        require(keep.any(), f"第 {index+1} 组没有满足视野与姿态要求的候选点，请调整起点、居中棋盘")
        scatter = rv.T @ rv + angles[:, :, None] * angles[:, None, :]
        spread = np.sqrt(np.maximum(0, np.linalg.eigvalsh(scatter)))
        # 第二奇异值衡量绕另一个轴运动的幅度，验证点另优先覆盖未采过的方向。
        score = (
            2 * np.minimum(spread[:, 1], 23)
            + 0.5 * spread[:, 2]
            + 0.4 * spread[:, 0]
            + (0.85 if index < TRAIN else 1.5) * np.minimum(da.min(axis=1), 10)
            + 0.17 * np.minimum(dp.min(axis=1), 15)
            - 0.23 * da[:, -1]
            - 0.07 * dp[:, -1]
            + bonus
            - penalty
        )
        best = int(np.argmax(np.where(keep, score, -np.inf)))
        indices.append(best)
        available[best] = False
        rv = np.vstack((rv, angles[best]))
        pos = np.vstack((pos, pool[best, :3, 3]))
    planned = list(accepted) + [pool[j] for j in indices]
    require(rotation_spread(planned[:SEED]) > 0.08, "初始采样缺少第二旋转轴")
    require(
        rotation_spread(planned[:TRAIN]) > 0.35,
        "可见且可达的姿态缺少足够的多轴倾角，请让棋盘居中并增加视野余量",
    )
    return indices


def _check(robot, steps, q0, *, end_joints=None):
    items = robot.check(steps)
    require(len(items) == len(steps), "路径预检不完整")
    if q0 is None:
        q0 = items[0][1].copy()
    for step, prev, target in items:
        if np.max(abs(target - prev)) > 25 or np.max(abs(target - q0)) > 35:
            raise PathRejected(step, "关节变化过大")
    if end_joints is None:
        if np.max(abs(items[-1][2] - q0)) >= 1:
            raise PathRejected(steps[-1], "回程关节解与起点不一致")
    else:
        require(
            np.max(abs(items[-1][2] - end_joints)) < 0.5, "退回逆解与上一有效位置的关节角不一致"
        )
    return items, q0


class Planner:
    total = TOTAL
    allow_replacement = True

    def __init__(self, origin, *, pool=None):
        self.origin = origin.copy()
        self.pool = candidate_pool(origin) if pool is None else pool
        self.q0 = None
        self.rejected = {}
        self.missed = set()
        self.prediction = None

    def retreat(self, robot, item, pose, joints, count):
        """从实测关节重新检查唯一的反向直线段，禁止用其他候选点替代退回位置。"""
        step, start, end = item
        require(
            self.q0 is not None
            and 1 <= count < self.total
            and (self.prediction is not None) == (count >= SEED),
            "当前阶段禁止自动退回",
        )
        d, a = distance(robot.current(), step.m)
        require(d < 1 and a < 0.5, "已偏离丢失棋盘的位置，禁止自动退回")
        require(np.max(abs(start - joints)) < 1, "上一有效位置与去程起始关节不一致")
        back = Step(f"退回第 {count} 组有效位置", pose.copy(), slow=True)
        items, _ = _check(robot, [back], self.q0, end_joints=joints)
        require(np.max(abs(items[0][1] - end)) < 0.5, "退回起始关节与去程终点不一致")
        return items[0]

    def select_ids(self, accepted):
        return select(
            self.pool, self.origin, accepted, self.rejected, self.prediction, missed=self.missed
        )

    def slow_segment(self, start, end):
        # 原工作台的 20 组标定始终走接触速度。
        return True

    def plan(self, robot, accepted, message):
        """始终从当前实际关节出发，连同回程一起预检。一次只交付完整通过的路径。"""
        while True:
            require(not robot.guard(True).queued, "预检期间队列非空")
            d, a = distance(robot.current(), accepted[-1])
            require(d < 1 and a < 0.5, "预检时机械臂已偏离采样位置")
            ids = self.select_ids(accepted)
            steps = []
            start = accepted[-1]
            for i, j in enumerate(ids + [None], len(accepted) + 1):
                end = self.origin.copy() if j is None else self.pool[j]
                label = "标定回初始位" if j is None else f"手眼采样 {i}/{self.total}"
                steps.append(Step(label, end, slow=self.slow_segment(start, end)))
                start = end
            try:
                items, self.q0 = _check(robot, steps, self.q0)
                require(not robot.guard(True).queued, "预检结束时队列非空")
                return list(zip(ids + [None], items))
            except PathRejected as exc:
                # 回程不可达时替换最后一个采样点。绝不把通讯、报警或未知错误当成换点理由。
                i = next(i for i, s in enumerate(steps) if s is exc.step)
                bad = ids[min(i, len(ids) - 1)]
                self.rejected[bad] = str(exc)
                if not self.allow_replacement:
                    raise RuntimeError(f"固定路线预检未通过，{exc}，停止且不换点") from exc
                message(f"排除候选 #{bad}，{exc}，重新规划")
                require(
                    len(self.rejected) < MAX_REJECTIONS,
                    f"已排除 {MAX_REJECTIONS} 个候选点，请换起点并检查控制器。最后原因 {exc}",
                )
