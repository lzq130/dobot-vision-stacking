import re
import socket
import threading
import time
import numpy as np
from vision.coordinate import require


class ControllerError(RuntimeError):
    """带指令名称和 ErrorID，调用方不得把通信或报警异常当作无解。"""

    def __init__(self, command, code):
        self.command, self.code = command, code
        super().__init__(f"{command} 控制器错误 {code}")


def values(x):
    x = np.asarray(x, float)
    require(x.shape == (6,) and np.isfinite(x).all(), "六轴坐标格式错误")
    return ",".join(f"{v:.6f}" for v in x)


def parse(reply, cmd):
    m = re.fullmatch(r"\s*(-?\d+),\s*\{(.*?)\},\s*(\w+)\(.*\);\s*", reply, re.S)
    require(m and m[3].lower() == cmd.split("(")[0].lower(), f"控制器应答异常 {reply[:160]}")
    if int(m[1]) != 0:
        raise ControllerError(cmd.split("(")[0], int(m[1]))
    return [
        float(s) if "." in s or "e" in s.lower() else int(s)
        for s in m[2].strip("{} ").split(",")
        if s.strip()
    ]


class Dashboard:
    def __init__(self, cfg):
        self.addr = cfg["ip"], cfg["dashboard"]
        self.lock = threading.Lock()
        self.sock = None

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None

    def call(self, cmd, guard=None):
        with self.lock:
            if self.sock is None:
                self.sock = socket.create_connection(self.addr, timeout=1.5)
            # 发包前的本地拦截没有破坏协议帧。保留此连接给排队中的 Stop()。
            if guard:
                guard()
            try:
                self.sock.sendall(cmd.encode("ascii"))
                data = b""
                deadline = time.monotonic() + 1.5
                while b";" not in data:
                    remaining = deadline - time.monotonic()
                    require(remaining > 0, "控制端口响应超时")
                    self.sock.settimeout(remaining)
                    part = self.sock.recv(4096)
                    require(part, "控制端口断开")
                    data += part
                    require(len(data) <= 8192, "控制端口响应超长")
                    require(b"not tcp" not in data.lower(), "请在示教软件中切换到 TCP 控制模式")
                self.sock.settimeout(1.5)
                return parse(data.decode("ascii").strip(), cmd)
            except ControllerError:
                # 回包完整，控制器拒绝指令时仍保留唯一控制连接。
                raise
            except Exception:
                self.close()
                raise
