"""视频 / RTSP 帧源读写与可视化视频落盘工具（Step 6 抽取为共享模块）。

为什么需要本模块
----------------
OpenCV 的 FFmpeg 后端在 Windows 下**不识别非 ASCII 路径**（中文用户名 / 中文目录
极常见），直接 ``cv2.VideoCapture("D:/巡检/视频.mp4")`` 会静默失败。本模块统一处理：

* **读**：本地视频若路径含非 ASCII 字符，先复制到纯 ASCII 临时目录再打开；
* **写**：可视化视频先写 ASCII 临时 ``.mp4``，关闭后再搬运到目标路径；
* **流**：``rtsp://`` / ``rtsps://`` / ``http(s)://`` 直接交给 ``VideoCapture``。

对外接口
--------
``open_frame_source`` / ``iter_capture_frames`` / ``iter_injected_frames``
由 ``scripts/infer_tracking.py`` 与 ``scripts/run_pipeline.py`` 共用；
``VideoSink`` 供主调度器可选生成巡检可视化视频。

本模块只做 IO，不加载权重、不联网、不实现任何算法。
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "STREAM_PREFIXES",
    "VIDEO_SUFFIXES",
    "is_stream_source",
    "ascii_temp_dir",
    "is_ascii_path",
    "open_frame_source",
    "iter_capture_frames",
    "iter_injected_frames",
    "VideoSink",
    "read_image",
    "write_image",
]

STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


# --------------------------------------------------------------------------- #
# 路径与临时目录
# --------------------------------------------------------------------------- #
def is_stream_source(source: Union[str, Path]) -> bool:
    """判断输入是否为 RTSP / 网络流地址（而非本地文件）。"""
    return str(source).lower().startswith(STREAM_PREFIXES)


def is_ascii_path(text: str) -> bool:
    """判断路径字符串是否全为 ASCII（决定是否需要临时文件中转）。"""
    try:
        return text.isascii()
    except AttributeError:  # pragma: no cover - 兼容极老版本 Python
        return all(ord(ch) < 128 for ch in text)


def ascii_temp_dir() -> Optional[Path]:
    """寻找一个纯 ASCII 且可写的临时目录；找不到返回 ``None``（退化为直连）。"""
    candidates: List[Path] = []
    if os.name == "nt":
        candidates.append(Path("C:/Temp"))
        tmp_env = os.environ.get("TMP", "")
        if tmp_env:
            candidates.append(Path(tmp_env))
    else:
        candidates.append(Path("/tmp"))
    candidates.append(Path(tempfile.gettempdir()))
    for candidate in candidates:
        if not str(candidate) or not is_ascii_path(str(candidate)):
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".wb_write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- #
# 帧源读取
# --------------------------------------------------------------------------- #
def open_frame_source(
    source: Union[str, Path],
) -> Tuple[Any, Optional[Path]]:
    """打开本地视频或 RTSP 流，返回 ``(cv2.VideoCapture, 临时中转文件)``。

    本地视频路径含非 ASCII 字符时先复制到纯 ASCII 临时文件再打开，避免
    Windows 下 FFmpeg 后端读不到中文路径；调用方负责 ``release()`` 与清理临时文件。
    """
    import cv2  # lazy import：仅在真正读视频时才要求 OpenCV

    text = str(source)
    if not is_stream_source(text):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"视频文件不存在：{path}")
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"不支持的视频格式：{path.suffix}")
        target: Union[str, Path] = path
        temp_copy: Optional[Path] = None
        if not is_ascii_path(text):
            temp_dir = ascii_temp_dir()
            if temp_dir is not None:
                temp_copy = temp_dir / f"wb_video_{os.getpid()}_{id(path)}{path.suffix}"
                shutil.copyfile(path, temp_copy)
                target = temp_copy
        capture = cv2.VideoCapture(str(target))
        if not capture.isOpened():
            capture.release()
            if temp_copy is not None:
                temp_copy.unlink(missing_ok=True)
            raise RuntimeError(
                f"无法打开视频：{path}。若为 RTSP 流请检查网络与账号；"
                "若为本地文件请确认编码受 OpenCV / FFmpeg 支持。"
            )
        return capture, temp_copy

    capture = cv2.VideoCapture(text)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法连接 RTSP / 网络流：{text}")
    return capture, None


def iter_capture_frames(
    capture: Any,
    frame_stride: int = 1,
    max_frames: int = 0,
) -> Iterator[Tuple[int, np.ndarray]]:
    """按抽帧步长遍历 ``VideoCapture``，产出 ``(原始帧序号, BGR 帧)``。

    ``max_frames`` 为**实际产出帧数**上限（``0`` / 负数表示不限制）。
    """
    stride = max(1, int(frame_stride))
    limit = max(0, int(max_frames))
    source_index = 0
    produced = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if source_index % stride == 0:
            yield source_index, frame
            produced += 1
            if limit > 0 and produced >= limit:
                break
        source_index += 1


def iter_injected_frames(
    frames: Sequence[np.ndarray],
    frame_stride: int = 1,
    max_frames: int = 0,
) -> Iterator[Tuple[int, np.ndarray]]:
    """离线注入帧序列（测试 / 内存推理用），接口与 :func:`iter_capture_frames` 一致。"""
    stride = max(1, int(frame_stride))
    limit = max(0, int(max_frames))
    produced = 0
    for index in range(0, len(frames), stride):
        yield index, np.asarray(frames[index])
        produced += 1
        if limit > 0 and produced >= limit:
            break


# --------------------------------------------------------------------------- #
# 单张图像读写（中文路径安全）
# --------------------------------------------------------------------------- #
def read_image(
    path: Union[str, Path],
    flags: Optional[int] = None,
) -> Optional[np.ndarray]:
    """读取图像，失败返回 ``None``。

    统一走 ``np.frombuffer + imdecode``，规避 Windows 下 ``cv2.imread``
    对非 ASCII 路径静默返回 ``None`` 的问题。
    """
    import cv2  # lazy import

    target = Path(path)
    if not target.is_file():
        return None
    buffer = np.frombuffer(target.read_bytes(), dtype=np.uint8)
    if buffer.size == 0:
        return None
    code = cv2.IMREAD_COLOR if flags is None else int(flags)
    return cv2.imdecode(buffer, code)


def write_image(
    path: Union[str, Path],
    image: np.ndarray,
    ext: Optional[str] = None,
) -> Path:
    """写图像（``imencode`` + ``Path.write_bytes``），兼容 Windows 中文路径。"""
    import cv2  # lazy import

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = ext or (target.suffix.lower() or ".png")
    ok, buffer = cv2.imencode(suffix, np.asarray(image))
    if not ok:
        raise RuntimeError(f"图像编码失败：{target}")
    target.write_bytes(buffer.tobytes())
    return target


# --------------------------------------------------------------------------- #
# 可视化视频写出
# --------------------------------------------------------------------------- #
class VideoSink:
    """可视化视频写入器：自动规避中文路径，并在不可用时安全降级。

    用法::

        sink = VideoSink(out_dir / "tracking_vis.mp4", size=(w, h), fps=25.0)
        if sink.opened:
            sink.write(frame)
        path = sink.close()      # 成功返回最终路径，失败返回 None

    设计要点
    --------
    * 目标路径含非 ASCII 字符时先写 ASCII 临时文件，``close()`` 时搬运；
    * ``VideoWriter`` 不可用（缺少 FFmpeg 编码器）时不抛异常，仅返回 ``None``，
      保证「视频失败不影响 JSON / PNG 产物」。
    """

    def __init__(
        self,
        path: Union[str, Path],
        size: Tuple[int, int],
        fps: float = 25.0,
        fourcc: str = "mp4v",
    ) -> None:
        import cv2  # lazy import

        self._cv2 = cv2
        self.path = Path(path)
        self.size = (int(size[0]), int(size[1]))
        self.fps = max(1.0, float(fps))
        self._temp_path: Optional[Path] = None
        self._closed = False

        target: Union[str, Path] = self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not is_ascii_path(str(self.path)):
            temp_dir = ascii_temp_dir()
            if temp_dir is not None:
                self._temp_path = temp_dir / (
                    f"wb_vis_{os.getpid()}_{id(self)}{self.path.suffix or '.mp4'}"
                )
                target = self._temp_path

        self._writer = cv2.VideoWriter(
            str(target),
            cv2.VideoWriter_fourcc(*fourcc),
            self.fps,
            self.size,
        )
        if not self._writer.isOpened():
            self._writer.release()
            self._writer = None
            if self._temp_path is not None:
                self._temp_path.unlink(missing_ok=True)
                self._temp_path = None

    @property
    def opened(self) -> bool:
        """``VideoWriter`` 是否成功打开。"""
        return self._writer is not None

    def write(self, frame: np.ndarray) -> None:
        """写入一帧；尺寸不一致时自动最近邻缩放，写入失败静默忽略。"""
        if self._writer is None or self._closed:
            return
        image = np.asarray(frame)
        if image.ndim == 2:
            image = self._cv2.cvtColor(image, self._cv2.COLOR_GRAY2BGR)
        w, h = self.size
        if image.shape[1] != w or image.shape[0] != h:
            image = self._cv2.resize(image, (w, h), interpolation=self._cv2.INTER_NEAREST)
        try:
            self._writer.write(image)
        except Exception:  # pragma: no cover - OpenCV 底层异常不应中断主流程
            pass

    def close(self) -> Optional[Path]:
        """关闭并搬运到目标路径；写入器不可用或搬运失败时返回 ``None``。"""
        if self._closed:
            return self.path if self.path.is_file() else None
        self._closed = True
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._temp_path is not None:
            try:
                shutil.move(str(self._temp_path), str(self.path))
            except OSError:
                self._temp_path.unlink(missing_ok=True)
                return None
            self._temp_path = None
        return self.path if self.path.is_file() else None
