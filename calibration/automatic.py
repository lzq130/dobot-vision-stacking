"""以当前静止的法兰位姿为中心，执行眼在手上标定。单位为毫米和度。"""

from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import logging
from time import perf_counter

import cv2 as cv
import numpy as np
import yaml
from vision.coordinate import apply, distance, require, observation_pose, position_offset
from . import xy, fixed_xy
from .adaptive import Planner, MAX_RETREATS, SEED, TRAIN, TOTAL, UPDATES, forecast
from .hand_eye import (
    BoardNotVisible,
    board,
    evaluate,
    check_samples,
    error_metrics,
    check_errors,
    grid_points,
    solve_view,
    view_geometry,
)
from .heights import heights, coverage, TARGETS, Z_MIN, Z_MAX
from .imaging import estimate_model
from .spatial import brief, print_grid, sample_grid, verify_grid


def inspect_view(frame, points, cfg, initial):
    _, margin, required = view_geometry(frame, points, cfg)
    if not np.all(margin > 6):
        raise BoardNotVisible("棋盘外边缘超出视野或太靠边")
    if initial:
        require(
            np.all(margin > required),
            "小角度试采的视野余量不足，请将棋盘居中，适当提高起点后再试",
        )
    return float(margin.min())


def _sample(robot, camera, cfg, target, serial, message, initial=False):
    missing = False
    for attempt in range(2):
        robot.delay(0.35)
        before = robot.current()
        frame = camera.capture(n=3)
        robot.guard(True)
        actual = robot.current()
        require(frame.serial == serial, "相机序列号改变")
        d, a = distance(before, actual)
        require(d < 0.3 and a < 0.12, "采样时法兰未静止")
        d, a = distance(target, actual)
        require(d < 1 and a < 0.5, "实际采样位置偏离规划点")
        try:
            camera_board, points, err = board(frame.image, frame.k, frame.dist, cfg)
            margin = inspect_view(frame, points, cfg, initial)
            break
        except RuntimeError as exc:
            if attempt:
                if isinstance(exc, BoardNotVisible) and not missing:
                    raise RuntimeError("两次识别失败原因不同，禁止自动退回") from exc
                raise
            missing = isinstance(exc, BoardNotVisible)
            message(f"识别未通过，保持原位复拍一次。{exc}")
    image = frame.image.copy()
    cv.drawChessboardCorners(image, tuple(cfg["board"]), points, True)
    return actual, camera_board, err, image, points, margin, frame


def _recover(robot, camera, cfg, planner, item, anchor, serial, event, message, move):
    """只返回上一有效采样点。此处的任何失败都直接终止本轮，不再递归退回。"""

    def ready():
        camera.check()
        require(camera.last.serial == serial, "相机序列号改变")
        require(robot.active and not robot.guard(True).queued, "设备不空闲，禁止自动退回")
        require(not robot.output(), "吸盘输出异常，禁止自动退回")

    ready()
    pose = np.asarray(anchor["T_base_flange"])
    joints = np.asarray(anchor["joints_deg"])
    back = planner.retreat(robot, item, pose, joints, anchor["index"])
    ready()
    message(f"反向路径预检通过，低速{back[0].label}")
    move(back, event["failed_candidate"])
    event["status"] = "returned"
    shot = _sample(robot, camera, cfg, pose, serial, message)
    ready()
    require(np.max(abs(robot.guard(True).joints - joints)) < 1, "退回后关节位置与记录不符")
    # 同一法兰位置可直接在相机坐标系比较全部内角点，无需手眼矩阵。
    points = grid_points(cfg["board"], cfg["square_mm"])
    previous = apply(np.asarray(anchor["T_camera_board"]), points)
    drift = float(np.linalg.norm(apply(shot[1], points) - previous, axis=1).max())
    event.update(board_shift_mm=drift, reprojection_rms_px=shot[2])
    require(drift <= 3, f"退回复拍棋盘最大偏移 {drift:.2f} mm，请核对标定板和支架")
    event["status"] = "verified"
    return shot[3]


def _write(report, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(yaml.safe_dump(report, allow_unicode=True, sort_keys=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _summary(metrics):
    return "  ".join(
        f"{title} 均值 {m['mean_mm']:.3f} / RMS {m['rms_mm']:.3f} / 最大 {m['max_mm']:.3f} mm"
        for title, m in (("训练", metrics["train"]), ("验证", metrics["validation"]))
    )


def _message(log, line):
    log(line)


def _correct_samples(samples, observations, frame, d, cfg):
    results = [solve_view(p, frame.k, d, cfg) for p in observations]
    return [(g, v[0]) for (g, _), v in zip(samples, results)], [v[2] for v in results]


def solve_calibration(
    report, samples, probes, frame, cfg, message, *, observations=None, trained=None
):
    """留出组不参与相机模型选择、手眼求解和训练参考值计算。"""
    wide = report.get("strategy") == "xy"
    holdout = xy.TOTAL - xy.TRAIN if wide else 3
    require(len(samples) >= 15, "至少采集 15 组，末 3 组为独立验证")
    model = report.get("camera_model")
    if model is None:
        model = estimate_model([] if observations is None else observations[:-holdout], frame, cfg)
    report.update(camera_model=model, calibration_axes="XYZ", max_allowed_mm=3.0)
    dist = np.asarray(model["color_distortion"])
    report["distortion"] = dist.tolist()
    message(f"成像模型  {model['reason']}。k1 {model['sdk_distortion'][0]:.6f} → {dist[0]:.6f}")
    for i, fold in enumerate(model["folds"], 1):
        message(
            f"第 {i} 折交叉复测 RMS {fold['sdk_rms_px']:.3f} → {fold['corrected_rms_px']:.3f} px"
        )
    views = report["views"]
    sdk_errors = [v["reprojection_rms_px"] for v in views]
    require(
        np.isfinite(sdk_errors).all() and max(sdk_errors) < (1.6 if wide else 0.8),
        "原始角点重投影误差过大",
    )

    def correct(view, m, err):
        view.update(
            sdk_T_camera_board=view["T_camera_board"],
            sdk_reprojection_rms_px=view["reprojection_rms_px"],
            T_camera_board=m.tolist(),
            reprojection_rms_px=err,
        )

    if model["corrected"]:
        samples, errs = _correct_samples(samples, observations, frame, dist, cfg)
        for view, (_, m), err in zip(views, samples, errs):
            correct(view, m, err)
    if wide:
        require(
            max(v["reprojection_rms_px"] for v in views) < 0.8,
            "最终模型角点重投影误差过大，不能发布",
        )
        check_samples(samples, holdout)
        raw_samples = samples
        model.pop("position_xy", None)
        if trained is None:  # 离线复算同样只用前 25 组。
            trained = xy.fit_training(
                samples[:-holdout],
                observations[:-holdout],
                frame.k,
                dist,
                dict(cfg, image_size=frame.image.shape[1::-1]),
                stabilize="fixed_route" in report,
                iterative=report.get("fixed_route", {}).get("id") == fixed_xy.ROUTE_ID,
                adaptive="fixed_route" not in report,
            )
        x = trained.hand
        report["position_fit"] = trained.diagnostic
        message(trained.diagnostic["reason"])
        if trained.field is not None:
            model["position_xy"] = trained.field
            for view, (g, _) in zip(views, samples):
                delta, limited = position_offset(g[:3, 3], model, flange=g)
                view.update(position_xy_mm=delta.tolist(), position_limited=limited)
            samples = [(observation_pose(g, model), c) for g, c in samples]
        metrics = error_metrics(samples, x, holdout, cfg["board"], cfg["square_mm"], trained.method)
    else:
        x, metrics = evaluate(
            samples,
            cfg["board"],
            cfg["square_mm"],
            observations=observations,
            k=frame.k,
            dist=dist,
            holdout=holdout,
        )
    errors = [v["reprojection_rms_px"] for v in views]
    metrics.update(
        sdk_reprojection_rms_px=float(np.sqrt(np.mean(np.square(sdk_errors)))),
        reprojection_rms_px=float(np.sqrt(np.mean(np.square(errors)))),
        reprojection_max_px=max(errors),
    )
    report.update(metrics=metrics, T_flange_camera=x.tolist())
    message(
        f"{metrics['method']}  重投影 RMS {metrics['sdk_reprojection_rms_px']:.3f} → {metrics['reprojection_rms_px']:.3f} px"
    )
    message("三维  " + _summary(metrics))
    for name, key in (("训练", "train"), ("验证", "validation")):
        part = metrics[key]
        message(
            f"{name}最大偏差  XY {part['xy']['max_mm']:.3f} mm  |Z| {part['z']['max_mm']:.3f} mm  棋盘旋转 {part['rotation']['max_deg']:.3f}°"
        )
    if "return_view" in report:
        ret = report["return_view"]
        if model["corrected"]:
            require("corners_px" in ret, "缺少回位角点，无法按新模型验证回位")
            m, _, err = solve_view(np.array(ret["corners_px"]), frame.k, dist, cfg)
            correct(ret, m, err)
        require(ret["reprojection_rms_px"] < 0.8, "回位角点重投影误差过大")
        g, c = np.asarray(ret["T_base_flange"]), np.asarray(ret["T_camera_board"])
        if wide:
            g = observation_pose(g, model)
        obj = grid_points(cfg["board"], cfg["square_mm"])
        corners = obj[[0, cfg["board"][0] - 1, -cfg["board"][0], -1]]
        first = samples[0][0] @ x @ samples[0][1]
        last = g @ x @ c
        diff = apply(last, corners) - apply(first, corners)
        metrics.update(
            return_max_mm=float(np.linalg.norm(diff, axis=1).max()),
            return_xy_mm=float(np.linalg.norm(diff[:, :2], axis=1).max()),
            return_z_mm=float(np.abs(diff[:, 2]).max()),
            return_rotation_deg=float(distance(first, last)[1]),
        )
        message(
            f"回位最大偏差 {metrics['return_max_mm']:.3f} mm  XY {metrics['return_xy_mm']:.3f} mm  |Z| {metrics['return_z_mm']:.3f} mm  旋转 {metrics['return_rotation_deg']:.3f}°"
        )
    grid = verify_grid(samples, probes, x, cfg, holdout=holdout)
    report["spatial_validation"] = grid
    print_grid(grid, message)
    if wide:
        audit = xy.audit(
            raw_samples, observations, x, model, cfg, selection=trained.diagnostic.get("selection")
        )
        if "fixed_route" in report:
            audit["route_id"] = report["fixed_route"]["id"]
        if trained.diagnostic.get("selection"):
            audit["selection_method"] = trained.diagnostic["selection"]["method"]
        report["xy_validation"] = audit
        for key in ("train", "validation"):
            item = audit[key]
            message(
                f"{key} 最大相对转角 {item['max_relative_deg']:.1f}°，覆盖通过 {item['covered']}"
            )
        message(f"固定平面留出 XY 最大 {audit['max_mm']:.3f} mm，RMS {audit['rms_mm']:.3f} mm")
        coverage(report, samples, x, cfg, message, targets=xy.TARGETS)
        require(
            audit["train"]["covered"] and audit["validation"]["covered"],
            "XY 实拍覆盖不足，详见 xy_validation",
        )
        worst = max(audit["rows"], key=lambda row: row["max_mm"])
        require(
            audit["passed"],
            f"第 {worst['view']} 组留出 XY 最大偏差 {audit['max_mm']:.3f} mm 超过 1 mm，详见 xy_validation",
        )
    elif report.get("strategy") == "adaptive":
        coverage(report, samples, x, cfg, message)
    check_errors(metrics)
    if wide or report.get("strategy") == "adaptive":
        require(report["height_coverage"]["complete"], "近、中、远三档未完整覆盖，保留旧标定")
    require(grid["xy_passed"], "单平面验证 XY 最大偏差超过 3 mm")
    require(metrics.get("return_max_mm", 0) <= 3, "回位偏差超过 3 mm，请检查棋盘和相机支架是否移动")


def _save_result(report, path, store, check, message):
    require(report["strategy"] in ("manual", "adaptive", "xy"), "离线诊断不能用于实机控制")
    if report["strategy"] == "xy":
        require(report["xy_validation"]["passed"], "XY 独立验证未通过")
    if report["strategy"] in ("adaptive", "xy"):
        require("return_max_mm" in report["metrics"], "自动回位校验缺失")
        require(report.get("height_coverage", {}).get("complete"), "缺少完整的三档高度验证")
    check()
    report["status"] = "passed"
    _write(report, path)
    check()
    metrics = report["metrics"]
    tr, te = metrics["train"]["max_mm"], metrics["validation"]["max_mm"]
    store(
        hand=report["T_flange_camera"],
        camera_model=report["camera_model"],
        serial=report["serial"],
        train_err=tr,
        test_err=te,
        hand_err=max(tr, te),
        hand_report=path.as_posix(),
        grid_summary=brief(report["spatial_validation"]),
        hand_summary="  ".join(
            f"{label} {max(metrics[key][kind][field] for key in ('train','validation')):.3f}{unit}"
            for label, kind, field, unit in (
                ("XY", "xy", "max_mm", " mm"),
                ("|Z|", "z", "max_mm", " mm"),
                ("旋转", "rotation", "max_deg", "°"),
            )
        ),
    )
    message(
        "相机到法兰 T_flange_camera（mm）\n"
        + np.array2string(np.asarray(report["T_flange_camera"]), precision=7)
    )
    message(
        ("已保存 XY 标定报告  " if report["strategy"] == "xy" else "已保存并应用标定  ")
        + str(path.resolve())
    )


def manual(records, frame, cfg, log, store, check, directory=Path("data/hand_eye")):
    """手动示教也使用末三次实际采样的深度，不要求回位或启动运动。"""

    def message(line):
        _message(log, line)

    samples = [(row[0], row[1]) for row in records]
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = directory / now.strftime("%Y%m%d_%H%M%S_%f.yaml")
    report = dict(
        strategy="manual",
        created=now.isoformat(),
        serial=frame.serial,
        camera_matrix=frame.k.tolist(),
        distortion=frame.dist.tolist(),
        board=cfg["board"],
        square_mm=cfg["square_mm"],
        translation_unit="mm",
        views=[
            dict(
                index=i,
                subset="train" if i <= len(records) - 3 else "validation",
                T_base_flange=g.tolist(),
                T_camera_board=c.tolist(),
                reprojection_rms_px=err,
            )
            for i, (g, c, err, *_) in enumerate(records, 1)
        ],
    )
    try:
        require(len(samples) >= 15, "至少采集 15 组，末 3 组为独立验证")
        probes = [v[3] for v in records[-3:]]
        observations = None
        if all(len(v) >= 6 for v in records):
            observations = [v[4] for v in records]
            for view, pts in zip(report["views"], observations):
                view["corners_px"] = pts.reshape(-1, 2).tolist()
            model = estimate_model(observations[:-3], frame, cfg)
            report["camera_model"] = model
            report["image_size"] = model["image_size"]
            dist = np.array(model["color_distortion"])
            probes = [
                sample_grid(
                    SimpleNamespace(k=frame.k, dist=frame.dist, image=frame.image, z=v[5]),
                    v[4],
                    cfg["board"],
                    dist,
                )
                for v in records[-3:]
            ]
        solve_calibration(report, samples, probes, frame, cfg, message, observations=observations)
        _save_result(report, path, store, check, message)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        _write(report, path)
        message(f"未应用标定，诊断文件 {path.resolve()}")
        raise


def automatic(
    robot,
    camera,
    cfg,
    log,
    snapshot,
    store,
    *,
    preview=False,
    directory=Path("data/hand_eye"),
    progress=None,
    wide=False,
    show_regions=None,
    xy_speed=xy.DEFAULT_TRAVEL_SPEED,
    xy_fixed=True,
    xy_route_id=fixed_xy.ROUTE_ID,
    results=None,
    pinned=None,
):
    """调用方在工作线程中负责异常时 Stop、最后 finish，与叠放任务一致。"""

    def message(line):
        _message(log, line)

    fixed = wide and xy_fixed
    iterative = fixed and xy_route_id == fixed_xy.ROUTE_ID
    adaptive_fit = wide and not fixed
    if wide:
        cfg = dict(cfg, refine_xy=True)
    train, total, targets, updates = (
        (xy.TRAIN, xy.TOTAL, xy.TARGETS, xy.XYPlanner.updates)
        if wide
        else (TRAIN, TOTAL, TARGETS, UPDATES)
    )
    report = {"status": "running", "views": [], "calibration_axes": "XYZ"}
    path = None
    stage = "设备状态检查"
    try:
        camera.check()
        require(cfg["output"] == 1 and cfg["active"] in (0, 1), "请核对吸盘端口与极性")
        require(1 <= cfg["contact_speed"] <= 10, "标定速度应为 1～10 mm/s")
        if wide:
            travel = xy.travel_speed(cfg, xy_speed)
            report.update(
                travel_speed_mm_s=travel, slow_speed_mm_s=cfg["contact_speed"], motions=[]
            )
            message(
                f"空载长段 {travel} mm/s，试采、短段、转姿为主及退回 {cfg['contact_speed']} mm/s"
            )
        require(not robot.guard(True).queued, "机械臂队列非空")
        require(not robot.output(), "请先安全卸载并关闭吸盘")
        f = camera.last
        origin = robot.current()
        stage = "起点与棋盘检查"
        if fixed:
            planner = fixed_xy.FixedXYPlanner(origin, xy_route_id)
            report["fixed_route"] = dict(
                id=planner.route_id,
                targets=planner.pool.tolist(),
                return_target=origin.tolist(),
            )
            message(f"固定路线 {planner.route_id}，核对起点并预检 30 段采样及回程")
            if iterative:
                message(
                    "新版固定路线，第 8～25 组已调整。第 25 组后自动选点并迭代，验证组不参与选点。"
                )
        else:
            planner = xy.XYPlanner(origin) if wide else Planner(origin)
            if adaptive_fit:
                message("自适应路线，采完 25 组后逐组筛选，另 6 组独立验证")
            message(
                f"法兰起点 XYZ {origin[:3, 3].round(2)} mm，从 {len(planner.pool)} 个候选点规划初始路线"
            )
        first = _sample(robot, camera, cfg, origin, f.serial, message, True)
        start_h = heights(first[1])
        lo, hi = (300, 320) if wide else (280, 330)
        require(
            lo - 1e-6 <= start_h <= hi + 1e-6,
            f"起点垂距 {start_h:.1f} mm，自动标定请调整到约 310 mm（{lo}～{hi} mm）",
        )
        snapshot(first[3])
        if fixed:
            planner.check_start(first[-1], cfg, first[4], robot.guard(True).joints)
            message(f"起点垂距 {start_h:.1f} mm，固定 270 / 310 / 350 mm 三档，含下降。")
        else:
            message(f"起点垂距 {start_h:.1f} mm。试采后按 270 / 310 / 350 mm 重新选点，含下降。")
        stage = "初始路径与回程预检"
        route = planner.plan(robot, [origin], message)
        camera.check()
        robot.guard(True)
        message(
            f"起点 RMS {first[2]:.3f} px，棋盘边距 {first[5]:.0f} px。初始路线含回程已预检。"
            + ("试采后复检固定视野和路径，不换点。" if fixed else "试采后将重选点并复检。")
            + "当前无法确认后续视野或排除外部碰撞。"
        )
        if preview:
            return

        stage = "正式采集前复核起点"
        robot.start(camera.check)
        # 预检用时可能较长，在正式运动前重新读取实际位姿及起点图像。
        first = _sample(robot, camera, cfg, origin, f.serial, message, True)
        if fixed:
            report["fixed_route"]["start_corner_error_px"] = planner.check_start(
                first[-1], cfg, first[4], robot.guard(True).joints
            )
        require(
            lo - 1e-6 <= heights(first[1]) <= hi + 1e-6 and abs(heights(first[1]) - start_h) < 3,
            "预检后起点垂距发生变化，请检查棋盘",
        )
        directory.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        candidate = directory / now.strftime("%Y%m%d_%H%M%S_%f.yaml")
        require(not candidate.exists() and not candidate.with_suffix("").exists(), "已有同名标定报告")
        if results is not None:
            target = results / candidate.name
            require(directory.resolve() != results.resolve(), "报告和结果目录不能相同")
            require(not target.exists(), "已有同名标定结果")
            if pinned:
                require(pinned.resolve() not in (target.resolve(), candidate.resolve()),
                        "标定输出与指定读取文件冲突")
        path = candidate
        if wide:
            from camera.realsense_camera import Camera
            from robot.robot_controller import Robot

            report["source"] = (
                "device" if type(camera) is Camera and type(robot) is Robot else "simulation"
            )
        report.update(
            created=now.isoformat(),
            serial=f.serial,
            board=cfg["board"],
            square_mm=cfg["square_mm"],
            camera_matrix=f.k.tolist(),
            distortion=f.dist.tolist(),
            image_size=list(f.image.shape[1::-1]),
            translation_unit="mm",
            planned_train=train,
            planned_validation=total - train,
            strategy="xy" if wide else "adaptive",
            pool_size=len(planner.pool),
            initial_route=[j for j, _ in route if j is not None],
            rejected=planner.rejected,
            seed_recoveries=[],
            predicted_recoveries=[],
            updates=[],
            max_allowed_mm=3.0,
        )
        _write(report, path)
        message(f"采集报告 {path}")
        samples = []
        observations = []
        probes = []
        trained = None

        def record(sample, candidate=None):
            g, c, err, image, points, margin, frame = sample
            joints = robot.guard(True).joints.copy()
            require(
                all(d > 5 or a > 3 for d, a in (distance(g, prev) for prev, _ in samples)),
                "实测姿态重复，停止采集",
            )
            samples.append((g, c))
            observations.append(points)
            i = len(samples)
            if i > train:
                probes.append(
                    sample_grid(
                        frame,
                        points,
                        cfg["board"],
                        np.asarray(report["camera_model"]["color_distortion"]),
                    )
                )
            if i <= SEED:
                phase = "小角度试采"
            elif i <= train:
                phase = "固定采集" if fixed else "自适应采集"
            else:
                phase = "独立验证"
            predicted = None
            if planner.prediction is not None:
                predicted = float(planner.prediction.margins[candidate])
                boundary = np.rint(planner.prediction.outlines[candidate]).astype(np.int32)
                cv.polylines(image, [boundary], True, (0, 165, 255), 2, cv.LINE_AA)
            report["views"].append(
                dict(
                    index=i,
                    subset="train" if i <= train else "validation",
                    candidate=candidate,
                    predicted_margin_px=predicted,
                    target_height_mm=targets[i - 1],
                    height_mm=float(heights(c)),
                    predicted_height_mm=(
                        float(planner.prediction.distances[candidate])
                        if predicted is not None
                        else None
                    ),
                    actual_margin_px=margin,
                    joints_deg=joints.tolist(),
                    T_base_flange=g.tolist(),
                    T_camera_board=c.tolist(),
                    reprojection_rms_px=err,
                    corners_px=points.reshape(-1, 2).tolist(),
                )
            )
            if wide:
                if (iterative or adaptive_fit) and i > train:
                    report["views"][-1]["used_for_hand_fit"] = False
                if fixed:
                    d, a = distance(g, planner.pool[i - 1])
                    require(d < 1 and a < 0.5, f"第 {i} 组实测位姿偏离固定路线")
                    report["views"][-1].update(target_error_mm=float(d), target_error_deg=float(a))
                folder = path.with_suffix("")
                folder.mkdir(exist_ok=True)
                ok, buf = cv.imencode(".png", frame.image)
                require(ok, "保存标定原图失败")
                buf.tofile(str(folder / f"{i:02d}.png"))
            snapshot(image)
            if progress:
                progress(i, phase)
            expected = "" if predicted is None else f"预测边距 {predicted:.0f} px，"
            message(
                f"{i:02d}/{total} {phase}  垂距 {heights(c):.1f} mm  {expected}实测边距 {margin:.0f} px，重投影 RMS {err:.3f} px"
            )

        record(first)
        logged_transitions = set()

        def move(item, candidate):
            report["current_motion"] = dict(
                label=item[0].label,
                candidate=candidate,
                start_joints_deg=item[1].tolist(),
                target_joints_deg=item[2].tolist(),
            )
            if wide:
                step = item[0]
                speed = cfg["contact_speed"] if step.slow else travel
                motion = report["current_motion"]
                motion.update(speed_mm_s=speed, slow=bool(step.slow))
                message(f"{step.label}  目标速度 {speed} mm/s")
                started = perf_counter()
                if step.slow:
                    robot.move(item)
                else:
                    robot.move(item, speed_limit=travel)
                motion["move_elapsed_s"] = round(perf_counter() - started, 3)
                report["motions"].append(motion)
            else:
                robot.move(item)
            report.pop("current_motion")
            for command, details in getattr(robot, "transitions", {}).copy().items():
                if command not in logged_transitions:
                    message(f"队列标志短暂重叠，紧邻下一帧已确认同一指令结束。{details}")
                    logged_transitions.add(command)

        while route:
            require(not robot.guard(True).queued, "采样前队列非空")
            require(not robot.output(), "吸盘输出异常")
            candidate, item = route.pop(0)
            if candidate is None and progress:
                progress(total, "回起点复拍并求解")
            snapshot(None)
            if not wide:
                message(item[0].label)
            move(item, candidate)
            try:
                shot = _sample(robot, camera, cfg, item[0].m, f.serial, message)
            except BoardNotVisible as exc:
                n = len(samples)
                if candidate is None or not 1 <= n < total:
                    raise
                if fixed:
                    raise RuntimeError(
                        f"固定第 {n+1} 组原位复拍仍未看全棋盘，停止且不换点。{exc}"
                    ) from exc
                require(
                    len(planner.missed) < MAX_RETREATS,
                    f"已自动退回 {MAX_RETREATS} 次，仍无法看全棋盘，请重新调整起点",
                )
                planner.missed.add(candidate)
                event = dict(
                    failed_candidate=candidate,
                    target_view=n + 1,
                    previous_view=n,
                    subset="train" if n < train else "validation",
                    reason=str(exc),
                    status="checking",
                )
                prediction = planner.prediction
                if prediction is None:
                    report["seed_recoveries"].append(event)
                else:
                    event["predicted_margin_px"] = float(prediction.margins[candidate])
                    report["predicted_recoveries"].append(event)
                message(
                    f"第 {n+1} 组未看全棋盘，排除候选 #{candidate}，保留已采 {n} 组。"
                    f"检查退回路径（{len(planner.missed)}/{MAX_RETREATS}）"
                )
                if progress:
                    progress(n, f"检查退回第 {n} 组的路径（{len(planner.missed)}/{MAX_RETREATS}）")
                image = _recover(
                    robot,
                    camera,
                    cfg,
                    planner,
                    item,
                    report["views"][-1],
                    f.serial,
                    event,
                    message,
                    move,
                )
                snapshot(image)
                if progress:
                    progress(n, "退回复拍通过，重新选点和预检")
                # 沿用最近一轮训练得到的预测。已采法兰姿态用于去重和路径预检，
                # 不用验证图像、退回复拍或失败帧更新外参。
                route = planner.plan(robot, [g for g, _ in samples], message)
                event.update(status="replanned", replacement=route[0][0])
                if prediction is not None:
                    event["replacement_margin_px"] = float(prediction.margins[route[0][0]])
                    message(
                        f"候选预测边距 {event['predicted_margin_px']:.1f} px，"
                        f"替代点预测边距 {event['replacement_margin_px']:.1f} px"
                    )
                message(
                    f"退回复拍偏移 {event['board_shift_mm']:.2f} mm，剩余路径和回程预检通过。"
                    f"第 {n+1} 组改用候选 #{route[0][0]}"
                )
                continue
            if candidate is None:
                # 返回起点再观测一次，仅用于检查棋盘是否移动，不计入求解和验证。
                snapshot(shot[3])
                report["return_view"] = dict(
                    T_base_flange=shot[0].tolist(),
                    T_camera_board=shot[1].tolist(),
                    reprojection_rms_px=shot[2],
                    corners_px=shot[4].reshape(-1, 2).tolist(),
                )
                break
            record(shot, candidate)
            n = len(samples)
            if n in updates:
                message(f"以 {n} 组训练样本更新手眼估计，重新投影棋盘并预检剩余路线")
                if progress:
                    progress(n, "预测视野并复检路径")
                projection, geometry = f, samples
                if wide and n == SEED:
                    # 画面边缘的原始 SDK 几何尚未校正。只暂存，最终仍须逐帧通过 0.8 px。
                    cfg["_capture_rms"] = 1.6
                if n == train or (wide and n >= 13):
                    model = estimate_model(observations, f, cfg)
                    if n == train:
                        report["camera_model"] = model
                    if model["corrected"]:
                        d = np.asarray(model["color_distortion"])
                        geometry, _ = _correct_samples(samples, observations, f, d, cfg)
                        projection = SimpleNamespace(k=f.k, dist=d, image=f.image)
                if wide and n == train:
                    message("正在用前 25 组做三折复测，确定视野预测及最终验证使用的同一模型")

                    def notify_fit(line):
                        require(not robot.guard(True).queued, "求解期间队列非空")
                        camera.check()
                        message(line)
                        if progress:
                            progress(n, line)

                    trained = xy.fit_training(
                        tuple(geometry),
                        tuple(observations),
                        projection.k,
                        projection.dist,
                        dict(cfg, image_size=projection.image.shape[1::-1]),
                        stabilize=fixed,
                        iterative=iterative,
                        adaptive=adaptive_fit,
                        notify=notify_fit if iterative or adaptive_fit else None,
                    )
                    report["position_fit"] = trained.diagnostic
                    if iterative or adaptive_fit:
                        selected = trained.diagnostic["selection"]["selected_views"]
                        for v in report["views"]:
                            v["used_for_hand_fit"] = v["index"] in selected
                    message(trained.diagnostic["reason"])
                    stability = trained.diagnostic.get("fold_spread_mm")
                    if stability:
                        message(
                            f"训练三折坐标差 P95 {stability['p95']:.3f} mm，最大 {stability['maximum']:.3f} mm"
                            f"（第 {stability['worst_view']} 组）"
                            + ("，P95 已参与选点" if iterative or adaptive_fit else "，仅供诊断")
                        )
                    if trained.diagnostic.get("refit"):
                        message(
                            f"位置修正重新拟合，训练峰值 {trained.diagnostic['initial_peak_mm']:.3f}"
                            f" → {trained.diagnostic['peak_mm']:.3f} mm"
                        )
                p = forecast(
                    planner.pool,
                    geometry,
                    observations,
                    cfg,
                    projection,
                    **({"planner": planner, "trained": trained} if wide else {}),
                )
                if trained is not None:
                    message(f"第 25 组后训练投影最大偏差 {p.error:.2f} px（上限 8 px）")
                dz = p.pool[:, 2, 3] - origin[2, 3]
                p.margins[(dz < Z_MIN) | (dz > Z_MAX)] = -np.inf
                planner.pool = p.pool
                report["pool_size"] = len(p.pool)
                planner.prediction = p
                update = dict(
                    training_samples=n,
                    method=p.method,
                    max_prediction_error_px=p.error,
                    required_margin_px=p.required,
                    outside_margin=int(np.count_nonzero(p.margins < p.required)),
                )
                report["updates"].append(update)
                route = planner.plan(robot, [g for g, _ in samples], message)
                update["route"] = [j for j, _ in route if j is not None]
                if wide:
                    # 记录逐段预检的控制器关节解，和选点时的局部估算分开。
                    update["max_step_deg"] = float(
                        max(np.max(abs(end - start)) for _, (_, start, end) in route)
                    )
                    update["max_from_origin_deg"] = float(
                        max(np.max(abs(end - planner.q0)) for _, (_, _, end) in route)
                    )
                    message(
                        f"关节预检最大变化：单段 {update['max_step_deg']:.1f}°，"
                        f"相对起点 {update['max_from_origin_deg']:.1f}°"
                    )
                if fixed:
                    update["min_remaining_margin_px"] = float(p.margins[n:].min())
                    message(
                        f"固定路线剩余点最小预测边距 {p.margins[n:].min():.1f} px，要求 ≥{p.required:.1f} px。"
                    )
                else:
                    message(
                        f"视野筛除 {update['outside_margin']} 个候选点，保留边距 ≥{p.required:.1f} px。"
                    )
                message(f"剩余 {len(route)} 段含回程预检通过")
        report["queue_transitions"] = getattr(robot, "transitions", {}).copy()
        require(len(samples) == total and "return_view" in report, "采样或回位复测不完整")
        robot.guard(True)
        if progress:
            progress(total, "三维手眼求解与独立验证")
        try:
            solve_calibration(
                report, samples, probes, f, cfg, message, observations=observations, trained=trained
            )
        finally:
            if show_regions and "xy_validation" in report:
                show_regions(report["xy_validation"]["regions"])
        _save_result(report, path, store, lambda: robot.guard(True), message)
    except Exception as exc:
        if robot.active and not preview:
            robot.stop(str(exc))
        logging.getLogger("calibration").debug("标定异常 · %s", stage, exc_info=True)
        message(f"未完成  {exc}")
        if wide and path is None:
            # 预检诊断不参与运行文件选择。
            now = datetime.now()
            diagnostic = directory / "preflight" / now.strftime("%Y%m%d_%H%M%S_%f.yaml")
            try:
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                if diagnostic.exists() or (pinned and diagnostic.resolve() == pinned.resolve()):
                    raise FileExistsError(diagnostic)
                _write(
                    dict(
                        status="preflight_failed",
                        created=now.isoformat(),
                        preview=preview,
                        route_id=xy_route_id if fixed else "adaptive",
                        stage=stage,
                        travel_speed_mm_s=report.get("travel_speed_mm_s"),
                        error=str(exc),
                    ),
                    diagnostic,
                )
            except (OSError, yaml.YAMLError) as write_error:
                message(f"预检诊断保存失败  {write_error}")
            else:
                message(f"预检诊断文件 {diagnostic.resolve()}")
        if path is not None:
            report.update(status="failed", error=str(exc))
            report["queue_transitions"] = getattr(robot, "transitions", {}).copy()
            report["stop_result"] = getattr(robot, "stop_result", {}).copy()
            if getattr(robot, "fault", ""):
                report["stop_reason"] = robot.fault
                message(f"停止结果  {robot.fault}")
            try:
                _write(report, path)
            except (OSError, yaml.YAMLError) as write_error:
                message(f"诊断保存失败  {write_error}")
            else:
                message(f"诊断文件 {path.resolve()}")
        raise
