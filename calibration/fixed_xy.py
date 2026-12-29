"""本机固定 XY 路线。只存储观测位姿，控制器每次重新做逆解和整段预检。"""

import hashlib
import numpy as np

from . import xy
from .adaptive import SEED
from .heights import Z_MAX, Z_MIN
from vision.coordinate import distance, pose, require


# User 0 / Tool 0，mm 和度。第 1 组仅核对实际起点，禁止自动移至此处。
# 20261226_194933_589743 的实测法兰位姿。第 9 组改用 20261226_200859_620729
# 的同组实测姿态，给上缘多留空间。这里没有引用两轮的任何求解结果。
PREVIOUS_WAYPOINTS = (
    (260.9999, -81.3, 330, 180, 0, 180),
    (256.6697, -83.7999, 337.0003, 177.8779, 3.3915, 177.9372),
    (263.4999, -85.6299, 336.9999, 176.6062, -2.1185, 178.0628),
    (265.3299, -78.8001, 336.9999, -177.8779, -3.3914, 177.9371),
    (258.5, -76.9701, 336.9998, -176.6062, 2.1184, 178.0627),
    (256.6696, -78.8002, 337, -177.8779, 3.3914, -177.9373),
    (258.4998, -85.6302, 337.0001, 176.6063, 2.1185, -178.0628),
    (287.7664, -93.3685, 313.2971, -168.4467, -6.8271, 170.1252),
    (299.3221, -89.0404, 319.3413, -169.4078, -12.3402, -172.322),
    (287.1644, -74.7957, 303.7369, 172.6858, -10.7329, -170.7345),
    (300.2739, -92.6248, 291.0287, 162.4234, -7.5496, -179.3081),
    (294.531, -81.1159, 286.4054, 168.0497, -1.1238, 170.927),
    (284.1758, -100.207, 299.4923, -174.2213, -0.029, 171.038),
    (247.7699, -100.4584, 328.903, -174.608, 6.9259, 171.5984),
    (263.7501, -42.2929, 319.0374, 173.5833, 6.2242, 170.7866),
    (248.364, -54.5397, 321.2482, 168.6564, 2.2716, 179.716),
    (229.0995, -72.5014, 330.6269, 173.6855, -0.8001, -171.0604),
    (241.1841, -94.0428, 346.803, -168.6292, -2.4933, -171.1265),
    (239.0591, -89.507, 340.3914, -162.6535, 4.0025, -169.9138),
    (220.0798, -72.4776, 377.7333, -162.8723, 5.6504, -178.7399),
    (223.9852, -73.8433, 385.115, -168.3512, -1.2917, 179.9649),
    (227.2404, -26.6962, 370.7524, 174.0559, -1.1449, 170.9492),
    (248.2864, -72.3945, 358.4127, 162.6275, 1.2954, 170.6102),
    (243.4181, -59.5803, 354.8682, 174.6493, 9.5348, -171.1729),
    (233.0207, -129.1481, 361.7354, -173.0601, 12.3191, -169.6828),
    (226.6706, -105.246, 375.3825, -168.7555, 5.3059, -175.1266),
    (255.0974, -69.3277, 341.4794, 177.8811, -6.1018, -171.1065),
    (304.1608, -61.6335, 300.4444, 170.0153, -10.0023, 171.3762),
    (298.9435, -51.1174, 290.3145, 171.8342, -2.2298, 170.9818),
    (253.1293, -68.5124, 327.4841, -174.1184, 7.3971, 171.6711),
    (231.3649, -62.6826, 366.7902, -168.6947, 10.1989, 172.4232),
)
SERIAL = "244222072253"
START_TOLERANCE_PX = 12
START_JOINTS = np.array([-0.00001, -1.99528, -71.51511, -16.48842, 89.99863, 89.99794])
START_CORNERS = np.array(
    [[789.487, 468.022], [490.861, 467.098], [790.356, 258.823], [491.508, 258.013]]
)
# 第二版只替换第 8～25 组。按三档垂距和画面分区联合选择位置与转角，
# 降低 X 与 Z 相关性，并筛查估计的关节跨度。所有目标仍须控制器全程预检。
WAYPOINTS = (
    PREVIOUS_WAYPOINTS[:SEED]
    + (
        (289.79175, -93.20483, 310.8477, -168.53002, -7.07716, 170.26729),
        (300.58194, -80.28083, 317.33445, -169.26805, -11.98114, -172.04911),
        (285.79023, -73.59799, 305.48816, 172.87014, -10.44652, -170.32729),
        (281.6393, -101.97507, 294.12, 163.81644, -6.73495, 171.85083),
        (280.62026, -47.93032, 287.40932, 171.55533, 1.36859, 170.86515),
        (249.97032, -56.73047, 289.99663, -168.75148, 7.02782, 171.67944),
        (216.76898, -106.85491, 317.20294, -174.58207, 13.40868, 176.63237),
        (224.79248, -99.56961, 306.40865, 168.90941, 14.21221, -172.33382),
        (225.11368, -104.21729, 312.86214, 163.20465, 7.49752, -172.0655),
        (224.03649, -100.65971, 330.71951, 166.77237, -2.84551, 171.25884),
        (216.77062, -91.52299, 339.0283, -174.28817, -0.67352, 170.97043),
        (274.05435, -57.7596, 346.65284, -163.28686, -2.37247, -171.24723),
        (267.46295, -55.97508, 382.45203, -163.78261, 0.34505, -170.85525),
        (214.86364, -54.92849, 381.5, -168.3085, -0.26224, 170.9661),
        (254.71445, -31.61515, 379.38691, 174.28865, -5.45237, 171.24342),
        (268.84674, -76.54415, 366.69358, 162.82586, -2.05968, 171.20492),
        (281.8773, -96.8661, 360.79935, 168.22556, 4.31515, -171.43367),
        (275.74588, -126.60564, 369.27646, -173.82533, 5.74931, -170.65939),
    )
    + PREVIOUS_WAYPOINTS[xy.TRAIN :]
)


def _identifier(version, targets):
    digest = hashlib.sha256(np.array(targets, dtype="<f8").tobytes()).hexdigest()[:8]
    return f"E6-XY-{version:02d}-{digest}"


PREVIOUS_ID = _identifier(1, PREVIOUS_WAYPOINTS)
ROUTE_ID = _identifier(2, WAYPOINTS)


def poses(route_id=ROUTE_ID):
    require(route_id in (ROUTE_ID, PREVIOUS_ID), "固定路线版本不匹配")
    targets = WAYPOINTS if route_id == ROUTE_ID else PREVIOUS_WAYPOINTS
    return np.array([pose(v) for v in targets])


class FixedXYPlanner(xy.XYBasePlanner):
    allow_replacement = False

    def __init__(self, origin, route_id=ROUTE_ID):
        super().__init__(origin, pool=poses(route_id))
        self.route_id = route_id
        require(len(self.pool) == self.total, "固定路线组数不符")
        d, a = distance(origin, self.pool[0])
        require(
            d < 0.5 and a < 0.2,
            f"当前位置与固定路线起点相差 {d:.2f} mm、{a:.2f}°，请核对原标定起点，程序不会自动前往",
        )
        dp = self.pool[:, :3, 3] - origin[:3, 3]
        require(
            np.all(np.linalg.norm(dp[:, :2], axis=1) <= xy.RADIUS)
            and np.all((dp[:, 2] >= Z_MIN) & (dp[:, 2] <= Z_MAX))
            and all(distance(origin, g)[1] <= xy.ANGLE for g in self.pool),
            "固定路线超出起点运动范围",
        )
        for start, end in zip(self.pool, [*self.pool[1:], origin]):
            mm, angle = distance(start, end)
            require(mm < 85 and angle < 23, "固定路线相邻位姿跨度异常")
        self.pool.setflags(write=False)

    def check_start(self, frame, cfg, corners, joints):
        require(
            frame.serial == SERIAL
            and frame.image.shape[:2] == (720, 1280)
            and tuple(cfg["board"]) == (11, 8)
            and cfg["square_mm"] == 10,
            "固定路线仅适用于原 D435i、1280×720 彩色流和 11×8 内角点、10 mm 棋盘",
        )
        require(np.max(abs(joints - START_JOINTS)) < 1, "固定路线起始关节解不符，请核对原标定起点")
        actual = np.asarray(corners).reshape(-1, 2)[[0, 10, -11, -1]]
        err = np.linalg.norm(actual - START_CORNERS, axis=1).max()
        require(
            err <= START_TOLERANCE_PX,
            f"棋盘四角偏离固定路线参考位置 {err:.1f} px，上限 {START_TOLERANCE_PX} px，请核对棋盘位置和方向",
        )
        return float(err)

    def candidates(self, n, x, board, cfg, frame):
        self.size = np.array(frame.image.shape[1::-1])
        return self.pool

    def select_ids(self, accepted):
        # 下标 0 是静止起点。失败时不能以另一姿态凑足 31 组。
        n = len(accepted)
        require(not self.rejected and not self.missed, "固定路线不允许替换采样点")
        require(1 <= n < self.total, "固定路线进度异常")
        for j, actual in enumerate(accepted):
            mm, angle = distance(actual, self.pool[j])
            require(mm < 1 and angle < 0.5, f"实测第 {j+1} 组偏离固定路线")
        ids = list(range(n, self.total))
        p = self.prediction
        if p is None:
            require(n == 1, "固定路线缺少视野预测")
            return ids
        require(n in self.updates, "固定路线复检阶段异常")
        for j in ids:
            require(
                p.margins[j] >= p.required,
                f"固定第 {j+1} 组预计边距 {p.margins[j]:.1f} px，要求至少 {p.required:.1f} px，请核对起点与棋盘摆位",
            )
            require(
                abs(p.distances[j] - xy.TARGETS[j]) <= 5,
                f"固定第 {j+1} 组预计垂距 {p.distances[j]:.1f} mm 偏离目标，请核对起点和板面高度",
            )
            centre = p.outlines[j].mean(axis=0) / self.size - 0.5
            require(
                np.linalg.norm(centre - xy.GOALS[j - SEED]) < 0.13,
                f"固定第 {j+1} 组预计成像位置偏离目标，请核对棋盘方向",
            )
        return ids
