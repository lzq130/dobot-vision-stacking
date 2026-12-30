"""独立叠放的同轴接触记录和临时观察位。"""
import numpy as np

from calibration import exchange
from calibration.contact import static_flange, table_reference, contact_record, vertical
from camera.realsense_camera import registered
from coordinate import camera_pose, distance, plane_xy, require
from planner import validate
from utils import CONFIG, decimal_field, save_contact


def selected_file(cfg):
    paths = cfg["paths"]
    return paths["calibration_file"] or exchange.latest(paths["xy_results"])


def contact_signature(cfg, serial, contact):
    """只绑定设备、工具和接触记录。速度、高度和等待时间由运动流程单独校验。"""
    keys = ("ip", "dashboard", "feedback", "output", "active")
    device = {key: cfg[key] for key in keys}
    return exchange.digest([device, serial, cfg["station"]["geometry"],
                            cfg["station"]["compression"], contact])


def load_station(cfg, log):
    source = selected_file(cfg)
    mode = "固定" if cfg["paths"]["calibration_file"] else "自动"
    log(f"读取标定（{mode}） {source}")
    params, info = exchange.load_result(source)
    log(f"文件校验通过 · XY {info['id']} · 等待核对相机")
    require(cfg.get("bounds") is None and cfg.get("radius") is None and cfg.get("tcp") is None,
            "检测到旧工作区、包络或偏心工具参数，不能自动改为连续模式")
    require(not all(cfg.get(k) for k in ("checked", "hover_ok", "trial_ok")),
            "旧配置已完成常规联调，不能自动切换快捷模式")
    require(cfg["station"]["geometry"] == "measured_v1", "叠放几何版本不匹配")
    compression = cfg["station"]["compression"]
    require(type(compression) in (int, float) and 0 <= compression <= 2, "原压缩量无效")
    radius = cfg["tool_radius"]
    radius = 0 if radius is None else decimal_field(radius, 0, 500, "实测末端半径")
    offset = decimal_field(cfg["stack_z_offset"], -2, 2, "Z 补偿")
    c = dict(cfg, **params, compression=compression, tool_radius=radius, stack_z_offset=offset)
    record = cfg["contact"]
    z = cfg["contact_flange_z"]
    c["contact_flange_z"] = None
    if record is not None and z is not None:
        contact = {k: record[k] for k in ("contact_pose", "contact_joints", "contact_at")}
        pose = np.asarray(contact["contact_pose"], dtype=float)
        joints = np.asarray(contact["contact_joints"], dtype=float)
        vertical(pose)
        require(joints.shape == (6,) and np.isfinite(joints).all(), "接触关节记录无效")
        require(abs(pose[2, 3] - z) < 1e-6, "接触 Z 与原姿态不一致，请恢复记录")
        if record["signature"] == contact_signature(cfg, params["serial"], contact):
            c.update(contact, contact_flange_z=z)
        else:
            c.update(tool_radius=0.0, stack_z_offset=0.0, station_changed=True)
            log("设备、工具配置或接触记录不匹配，请先核对控制器、相机、吸盘端口和极性。"
                "如需重记，请按 c，完成后核对半径和补偿。")
    return c


def record_z(robot, cfg, original, file=CONFIG):
    """操作者先手动触桌。与原记录流程相同，仅核对并读取静止法兰。"""
    pose, joints = static_flange(robot, cfg)
    record = contact_record(pose, joints)
    record.update(checked=False, hover_ok=False, trial_ok=False, stack_z_offset=0.0)
    robot.guard(True)
    contact = {k: record[k] for k in ("contact_pose", "contact_joints", "contact_at")}
    contact["signature"] = contact_signature(original, cfg["serial"], contact)
    changes = dict(contact_flange_z=record["contact_flange_z"], contact=contact, stack_z_offset=0.0)
    if cfg.get("station_changed"):
        changes["tool_radius"] = None
    save_contact(file, original, changes)
    cfg.pop("station_changed", None)
    cfg.update(record, contact=contact)
    if "tool_radius" in changes:
        cfg["tool_radius"] = 0.0
    return f"已记录桌面接触 Z {pose[2,3]:.4f} mm，补偿已归零。请核对半径和补偿，再返回观察位。"


def current_station(robot, camera, cfg):
    """独立窗口的一次性观察参数。已有工作区限制始终保留，不写入示教文件。"""
    require(cfg.get("contact_flange_z") is not None, "缺少同轴吸盘接触 Z")
    before, _ = static_flange(robot, cfg)
    frame = registered(camera.capture(), cfg)
    m, joints = static_flange(robot, cfg)
    d, angle = distance(before, m)
    require(d < 0.3 and angle < 0.12, "采集期间位姿改变，请保持静止")
    require(frame.serial == cfg["serial"], "相机序列号与标定不一致")
    table = table_reference(frame, m, cfg, single=False)
    if cfg.get("table_z") is not None:
        require(abs(table["table_z"] - cfg["table_z"]) < 4, "桌高与记录不一致，请核对接触 Z")
    c = dict(cfg, **table, observe=m.tolist(), observe_q=joints.tolist(), travel_z=float(m[2, 3]),
             quick_z_offset=cfg.get("stack_z_offset", 0.0))
    if c.get("bounds") is None and c.get("radius") is None:
        # 这里的四边形仅限制视觉取放点。不能推断线缆、相机支架或视野外的净空。
        abc = table["vision_plane"]["abc"]
        rays = frame.rays[[0, 0, -1, -1], [0, -1, -1, 0]]
        area = plane_xy(camera_pose(m, c), rays, abc[2], slope=abc[:2])
        lo, hi = area.min(axis=0), area.max(axis=0)
        c.update(visible_area=area.astype(np.float32), bounds=[lo[0], hi[0], lo[1], hi[1]])
    validate(c)
    return c
