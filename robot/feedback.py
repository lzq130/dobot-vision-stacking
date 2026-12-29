import struct
import socket
import time
import threading
from collections import deque
from dataclasses import dataclass
import numpy as np
from vision.coordinate import require, pose


@dataclass
class State:
    stamp: float
    mode: int
    joints: np.ndarray
    command: int
    fault: bool
    zero: bool
    flange: np.ndarray
    paused_flag: bool
    queued: bool
    enabled: bool
    running: bool = False
    collision: bool = False
    currents: tuple = ()
    tcp_force: tuple = ()

    def load_sample(self):
        """保留实测姿态以便对照空吸和带块样本。此记录不参与动作判定。"""
        return (f"关节角={np.round(self.joints, 2).tolist()} "
                f"IActual={np.round(self.currents, 4).tolist()} "
                f"TCPForce={np.round(self.tcp_force, 4).tolist()}")

    def summary(self):
        return (
            f"RobotMode={self.mode} RunQueuedCmd={int(self.queued)} "
            f"PauseCmdFlag={int(self.paused_flag)} RunningStatus={int(self.running)} "
            f"CurrentCommandId={self.command} CollisionState={int(self.collision)} "
            f"故障={int(self.fault)} 使能={int(self.enabled)}"
        )


def decode(data):
    def read(fmt, off):
        return struct.unpack_from("<" + fmt, data, off)

    require(
        len(data) == 1440 and read("H", 0)[0] == 1440 and read("Q", 48)[0] == 0x0123456789ABCDEF,
        "反馈协议不匹配",
    )
    require(data[1031] == 150, "连接的设备不是 Magician E6")
    joints = np.array(read("6d", 432))
    require(np.isfinite(joints).all(), "关节反馈无效")
    return State(
        time.perf_counter(),
        read("Q", 24)[0],
        joints,
        read("Q", 1112)[0],
        bool(data[1029] or data[1038]),
        not any(data[1012:1014]) and np.allclose(read("12d", 1200), 0),
        pose(read("6d", 624)),
        bool(data[1015]),
        bool(data[1014]),
        bool(data[1026]),
        bool(data[1028]),
        bool(data[1038]),
        read("6d", 528),  # IActual，协议 V4.6.6 第 153 页
        read("6d", 720),  # TCPForce 为电流估算值，不能直接判断吸附
    )


class Feedback:
    def __init__(self, cfg):
        self.addr = cfg["ip"], cfg["feedback"]
        self.latest = None
        self.error = ""
        self.done = threading.Event()
        self.ready = threading.Event()
        self.changed = threading.Condition()
        self.recent = deque(maxlen=32)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            with socket.create_connection(self.addr, timeout=2) as sock:
                sock.settimeout(0.5)
                data = bytearray()
                while not self.done.is_set():
                    buf = sock.recv(1440 - len(data))
                    require(buf, "反馈端口断开")
                    data.extend(buf)
                    if len(data) == 1440:
                        packet = decode(data)
                        with self.changed:
                            self.latest = packet
                            self.recent.append(packet)
                            self.changed.notify_all()
                        data.clear()
                        self.ready.set()
        except Exception as e:
            with self.changed:
                self.error = str(e)
                self.changed.notify_all()
            self.ready.set()

    def after(self, stamp, timeout, *, adjacent=False, ordered=False):
        """按接收顺序读紧邻的下一帧，避免轮询 latest 跳过中间的暂停帧。"""
        deadline = time.perf_counter() + timeout
        with self.changed:
            while True:
                require(not self.error, self.error)
                if ordered:
                    require(
                        self.recent and self.recent[0].stamp <= stamp,
                        "队列反馈历史已覆盖，无法逐帧确认",
                    )
                if adjacent:
                    # 多帧可能被一次轮询跳过，不能把连续冲突的最后一帧当成单帧切换。
                    index = next((i for i, p in enumerate(self.recent) if p.stamp == stamp), -1)
                    require(index > 0, "缺少相邻反馈，无法确认队列切换")
                    prev = self.recent[index - 1]
                    require(
                        prev.mode in (5, 7)
                        and not prev.fault
                        and prev.enabled
                        and prev.zero
                        and not (prev.queued and prev.paused_flag),
                        f"前一帧状态异常或队列标志连续冲突。{prev.summary()}",
                    )
                for packet in self.recent:
                    if packet.stamp > stamp:
                        return packet
                remaining = deadline - time.perf_counter()
                require(remaining > 0, "等待下一帧反馈超时")
                self.changed.wait(remaining)

    def trace(self):
        """保留停止请求前最近的反馈，时间相对最后一帧，单位 ms。"""
        with self.changed:
            packets = list(self.recent)
        return [
            dict(offset_ms=round(1000 * (p.stamp - packets[-1].stamp), 3), state=p.summary())
            for p in packets
        ]

    def state(self):
        require(not self.error, self.error)
        require(self.latest and time.perf_counter() - self.latest.stamp < 0.30, "反馈过期，请重连")
        return self.latest

    def close(self):
        self.done.set()
        self.thread.join(1)
