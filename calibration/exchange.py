"""XY 标定结果是独立、带版本的文件。运行参数仅从白名单生成。"""

from pathlib import Path
import hashlib
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

from camera.realsense_camera import registered
from vision.coordinate import require, position_offset
from .xy import LIMIT, TRAIN, TOTAL, ADAPTIVE_METHOD, fit_indices

ROOT = Path("data/xy")
REPORTS = ROOT / "reports"
EXPORTS = ROOT / "results"
FIELDS = (
    "hand",
    "camera_model",
    "serial",
    "train_err",
    "test_err",
    "hand_err",
    "grid_summary",
    "hand_summary",
)


def _model(c):
    require(
        c.get("hand") is not None
        and c.get("camera_model")
        and c.get("serial")
        and c.get("hand_err") is not None
        and 0 <= c["hand_err"] <= 3,
        "请先完成带相机模型的三维手眼标定",
    )
    hand = np.asarray(c["hand"], float)
    require(
        hand.shape == (4, 4)
        and np.isfinite(hand).all()
        and np.allclose(hand[3], [0, 0, 0, 1])
        and np.allclose(hand[:3, :3].T @ hand[:3, :3], np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(hand[:3, :3]), 1),
        "手眼矩阵损坏，请重新标定",
    )
    return hand


def digest(data):
    # 用于发现文件损坏或误改，不代替来源核验。
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _format(model):
    if "position_xy" not in model:
        return "dobot-xy-v1"
    field = model["position_xy"]
    require(isinstance(field, dict), "XY 位置模型缺失")
    return (
        "dobot-xy-v3" if "tilt_gradient" in field or "origin_rotation" in field else "dobot-xy-v2"
    )


def publish(settings, directory=EXPORTS, *, check=None, pinned=None):
    path = Path(settings["hand_report"])
    report = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(
        report["status"] == "passed"
        and report["strategy"] == "xy"
        and report.get("source") == "device"
        and report["metrics"]["return_max_mm"] <= 3
        and report["height_coverage"]["complete"]
        and report["spatial_validation"]["xy_passed"]
        and settings["hand"] == report["T_flange_camera"]
        and settings["camera_model"] == report["camera_model"],
        "报告不满足 XY 导出要求",
    )
    data = dict(
        format=_format(settings["camera_model"]),
        source="device",
        id=path.stem,
        created=report["created"],
        check=report["xy_validation"],
        parameters={key: settings[key] for key in FIELDS},
    )
    validate(data)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / path.name
    require(directory.resolve() != path.resolve().parent, "结果目录和报告目录相同")
    require(pinned is None or dest.resolve() != Path(pinned).resolve(), "禁止覆盖指定标定文件")
    # 临时文件不匹配 latest 的 *.yaml。同目录提交，目标存在时绝不覆盖。
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(yaml.safe_dump(dict(data=data, sha256=digest(data)),
                                      allow_unicode=True, sort_keys=False), encoding="utf-8")
        _, verified = load_result(tmp)
        require(verified == data, "发布前读回结果不一致")
        if check:
            check()
        if os.name == "nt":
            os.rename(tmp, dest)  # Windows 的 rename 在目标已存在时失败
        else:
            os.link(tmp, dest)  # POSIX 的 rename 可能覆盖旧结果
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def validate(data):
    check, c = data["check"], data["parameters"]
    require(
        data["source"] == "device" and set(c) == set(FIELDS),
        "仅支持独立工具导出的实机 XY 文件",
    )
    require(
        check["passed"] is True
        and check["train"]["covered"] is True
        and check["validation"]["covered"] is True
        and len(check["rows"]) == TOTAL - TRAIN
        and 0 <= check["max_mm"] <= LIMIT,
        "XY 覆盖或留出偏差不合格",
    )
    model = c["camera_model"]
    method = check.get("selection_method")
    if method == ADAPTIVE_METHOD:
        require("route_id" not in check, "自适应选点不能带固定路线编号")
    if "fit_views" in check or "route_id" in check or method is not None:
        fit_indices(check.get("fit_views"), method)
    has_position = "position_xy" in model
    require(
        data["format"] == _format(model)
        and (data["format"] != "dobot-xy-v3" or method == ADAPTIVE_METHOD),
        "XY 结果版本与模型不符",
    )
    if has_position:
        require(isinstance(model["position_xy"], dict), "XY 位置模型缺失")
        position_offset(np.zeros(3), model, flange=np.eye(4))
    require(
        c["serial"] and model["serial"] == c["serial"] and model["training_views"] == TRAIN,
        "设备或训练组数不符",
    )
    require(
        min(c["train_err"], c["test_err"]) >= 0
        and max(c["train_err"], c["test_err"]) == c["hand_err"] <= 3,
        "手眼误差不合格",
    )
    _model(c)
    return c


def load_result(path, frame=None):
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = payload["data"]
        require(payload["sha256"] == digest(data), "标定文件校验不一致，请重新导出")
        c = validate(data)
        if frame is not None:
            registered(frame, c)
        return dict(c, hand_report=path.as_posix()), data
    except (
        OSError,
        ValueError,
        AttributeError,
        IndexError,
        TypeError,
        KeyError,
        yaml.YAMLError,
    ) as exc:
        raise RuntimeError(f"标定结果无法读取：{path.name}，{exc}") from exc


def latest(directory=EXPORTS):
    paths = sorted(directory.glob("*.yaml"))
    require(paths, "尚无合格 XY 标定，请先运行 python -m tool.auto_calibration")
    return paths[-1]
