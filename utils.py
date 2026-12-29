"""两个入口共享的配置、相对路径和日志。导入模块不会连接硬件。"""
import logging
import logging.handlers
import math
import os
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile

import yaml

from coordinate import require

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.yaml"


def load_config(file=CONFIG):
    file = Path(file).resolve()
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    require(isinstance(data, dict), "配置格式错误")
    # 场景、规划策略和通过标记不能由配置文件注入。
    keys = set("""paths ip dashboard feedback board square_mm xy_travel_speed
                  contact_flange_z stack_z_offset tool_radius speed contact_speed
                  clearance lift output active suction_s release_s station contact""".split())
    extra = data.keys() - keys
    require(not extra, f"不支持的配置字段 {extra}，请核对原有现场限制")
    paths = data["paths"].copy()
    for key in ("xy_results", "xy_reports", "logs", "calibration_file"):
        value = paths.get(key)
        if key == "calibration_file" and value is None:
            paths[key] = None
            continue
        require(isinstance(value, str) and value.strip(), f"路径无效：{key}")
        path = (file.parent / value).resolve()
        if key != "calibration_file":
            require(file.parent in path.parents, f"输出目录须位于副本内：{path}")
            require(not path.exists() or path.is_dir(), f"目录不可用：{path}")
        paths[key] = path
    require(paths["xy_results"] != paths["xy_reports"], "结果和报告目录不能相同")
    require(paths["xy_results"] != paths["xy_reports"] / "preflight", "结果目录不能放在预检诊断目录")
    require(paths["calibration_file"] not in (paths["logs"] / "grab.log", paths["logs"] / "calibration.log"),
            "日志文件与指定标定文件相同")
    data["paths"] = paths
    return data


def save_contact(file, snapshot, record):
    """按需更新现场记录或 XY 确认信息，保留其余配置和注释。"""
    file = Path(file)
    raw = file.read_text(encoding="utf-8")
    require(load_config(file) == snapshot, "配置已被修改，请重启后再记录")
    data = yaml.safe_load(raw)
    data.update(record)
    # 只替换现有顶层键的值，保留其余 YAML 文本。
    nodes = {key.value: value for key, value in yaml.compose(raw).value}
    changes = []
    for key, value in record.items():
        node = nodes[key]
        text = yaml.safe_dump(value, default_flow_style=True, width=10000).split("\n...")[0].strip()
        # 块状映射的结束位置可能已经指向下一个顶层键。
        if raw[node.start_mark.index:node.end_mark.index].endswith("\n"):
            text += "\n"
        changes.append((node.start_mark.index, node.end_mark.index, text))
    for start, end, text in sorted(changes, reverse=True):
        raw = raw[:start] + text + raw[end:]
    require(yaml.safe_load(raw) == data, "配置回读失败，原文件保持不变")
    with NamedTemporaryFile(dir=file.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(raw)
    try:
        require(yaml.safe_load(Path(tmp.name).read_text(encoding="utf-8")) == data, "接触记录保存失败")
        os.replace(tmp.name, file)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    snapshot.update(record)


def stop_detail(reason):
    """只去掉已显示的停止请求，保留 Stop 应答、后续反馈和故障原文。"""
    if reason in ("已请求停止", "已请求停止，请检查设备后重连", "任务已停止",
                  "已停止，请检查设备后重连", "任务已停止，请检查并重连"):
        return ""
    return reason.removeprefix("已请求停止。")


def decimal_field(value, low, high, name):
    require(type(value) in (float, int) and math.isfinite(value)
            and low <= value <= high and round(value, 1) == value,
            f"{name} 须为 {low} 至 {high} mm，最多一位小数")
    return float(value)


class ConsolePrint(logging.Handler):
    """普通 print 输出。由后台队列调用，避免控制台卡住时影响停止操作。"""
    def emit(self, record):
        try:
            print(self.format(record), flush=True)
        except (OSError, ValueError):
            self.handleError(record)


def setup_logging(folder, name):
    """文件与终端分队列，避免终端输出阻塞运动线程和窗口。"""
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    listeners = []
    file = logging.FileHandler(folder / (name + ".log"), encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s"))
    for handler in (file, ConsolePrint()):
        queue = SimpleQueue()
        sender = logging.handlers.QueueHandler(queue)
        sender.setLevel(logging.DEBUG if handler is file else logging.INFO)
        logger.addHandler(sender)
        worker = logging.handlers.QueueListener(queue, handler)
        worker.start()
        listeners.append(worker)

    def finish():
        for worker in listeners:
            worker.stop()
        logger.handlers.clear()
        file.close()

    return logger, finish
