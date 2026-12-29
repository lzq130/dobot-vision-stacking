import time
import threading
import warnings
from functools import lru_cache
from dataclasses import dataclass, replace
import numpy as np
import cv2 as cv
from vision.coordinate import require


@dataclass
class Frame:
    image: np.ndarray
    z: np.ndarray
    rays: np.ndarray
    k: np.ndarray
    dist: np.ndarray
    stamp: float
    serial: str

    def points(self):
        return self.rays * self.z[:, :, None]

    @property
    def has_depth(self):
        return np.count_nonzero(self.z[::8, ::8] > 0) > 50


def rays_for(size, k, dist):
    w, h = size
    uv = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    xy = cv.undistortPoints(uv.reshape(-1, 1, 2), k, dist).reshape(h, w, 2)
    return np.dstack([xy, np.ones((h, w), np.float32)])


@lru_cache(maxsize=1)
def _color_map(size, intrinsics, sdk_dist, dk):
    # rs.align 已用 SDK 内参将深度投到彩色网格。只把原始彩色图采样到这张网格。
    k = np.asarray(intrinsics).reshape(3, 3)
    rays = rays_for(size, k, np.asarray(sdk_dist))
    x, y = rays[:, :, 0], rays[:, :, 1]
    factor = dk * (x * x + y * y)
    v, u = np.indices(size[::-1], dtype=np.float32)
    return (u + k[0, 0] * x * factor).astype(np.float32), (v + k[1, 1] * y * factor).astype(
        np.float32
    )


def registered(frame, cfg):
    """工作流的原始帧只修正一次。SDK 深度、相机射线和像素坐标系保持一致。"""
    model = cfg.get("camera_model")
    if model is None:
        return frame
    size = tuple(frame.image.shape[1::-1])
    sdk = np.ravel(model["sdk_distortion"])
    corrected = np.ravel(model["color_distortion"])
    require(
        frame.serial == model["serial"]
        and list(size) == model["image_size"]
        and np.allclose(frame.k, model["camera_matrix"])
        and np.allclose(np.ravel(frame.dist), sdk),
        "相机序列号、分辨率或内参改变，请重新标定",
    )
    dk = float(corrected[0] - sdk[0])
    require(abs(dk) <= 0.2 and np.array_equal(sdk[1:], corrected[1:]), "相机修正参数异常")
    if dk == 0:
        return frame
    maps = _color_map(size, tuple(frame.k.ravel()), tuple(sdk), dk)
    return replace(frame, image=cv.remap(frame.image, *maps, cv.INTER_LINEAR))


class Camera:
    def __init__(self):
        self.last = None
        self.error = ""
        self.done = threading.Event()
        self.opened = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        if not self.opened.wait(10) or self.error:
            self.close()
            raise RuntimeError(self.error or "相机启动超时")

    def _loop(self):
        pipe = None
        try:
            import pyrealsense2 as rs

            cfg = rs.config()
            cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
            pipe = rs.pipeline()
            profile = pipe.start(cfg)
            device = profile.get_device()
            require("D435I" in device.get_info(rs.camera_info.name).upper(), "连接的相机不是 D435i")
            serial = device.get_info(rs.camera_info.serial_number)
            scale = 1000 * device.first_depth_sensor().get_depth_scale()
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
            k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
            dist = np.asarray(intr.coeffs, float)
            require(
                not dist.any()
                or intr.model
                in (rs.distortion.brown_conrady, rs.distortion.modified_brown_conrady),
                "相机畸变模型不兼容",
            )
            rays = rays_for((1280, 720), k, dist)
            align = rs.align(rs.stream.color)
            while not self.done.is_set():
                pair = align.process(pipe.wait_for_frames(2000))
                rgb, dep = pair.get_color_frame(), pair.get_depth_frame()
                if not rgb or not dep:
                    continue
                z = np.asarray(dep.get_data()).astype(np.float32) * scale
                # 近距离可能整帧无有效深度，继续采流。定位和自动任务仍由 check() 检查深度。
                self.last = Frame(
                    np.asarray(rgb.get_data()).copy(), z, rays, k, dist, time.monotonic(), serial
                )
                self.opened.set()
        except Exception as e:
            self.error = f"相机异常 {e}"
            self.opened.set()
        finally:
            if pipe:
                try:
                    pipe.stop()
                except RuntimeError:
                    pass

    def check_stream(self):
        """只检查新鲜帧，供不依赖近景深度的人工确认单块实验使用。"""
        require(not self.error, self.error)
        require(self.last and time.monotonic() - self.last.stamp < 0.6, "相机画面过期")

    def check(self):
        self.check_stream()
        require(self.last.has_depth, "相机深度数据大面积丢失，请检查距离和遮挡")

    def capture(self, n=7):
        frames = []
        last = time.monotonic()
        end = last + 3
        while len(frames) < n:
            self.check()
            require(time.monotonic() < end, "相机采样超时")
            f = self.last
            if f.stamp > last:
                frames.append(f)
                last = f.stamp
            time.sleep(0.006)
        zs = np.stack([f.z for f in frames])
        zs[zs <= 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(zs, axis=0)
        median[(np.sum(abs(zs - median) < 4, axis=0) <= n // 2) | ~np.isfinite(median)] = 0
        return replace(frames[n // 2], z=median)

    def close(self):
        self.done.set()
        self.thread.join(3)
