"""上游感知层共享的「双通道掩码读取」工具（Step 3）。

分支 1 -> 分支 2 / 遮挡初估之间的前景交接统一走本模块，保证：

* ``InstanceMask.mask``（运行时二值数组）优先，零损耗同进程直交；
* ``mask is None``（如经 JSON 往返恢复）时按 ``InstanceMask.polygon`` 归一化
  轮廓点 + 原图 ``(H, W)`` 光栅化重建；
* 两者皆无时回退到 ``bbox_xyxy`` 矩形，任何合法契约实例都能安全出结果。

只依赖 NumPy / OpenCV，不触碰权重与网络。
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "感知层掩码读取需要 opencv-python：`py -3.10 -m pip install opencv-python`"
    ) from exc

__all__ = ["resize_binary", "rasterize_polygon", "resolve_foreground"]


def resize_binary(binary: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """把二值掩码以最近邻插值还原到 ``(H, W)`` 原图分辨率。"""
    h, w = int(shape[0]), int(shape[1])
    arr = np.asarray(binary, dtype=bool)
    if arr.ndim != 2:
        arr = arr.reshape(h, w) if arr.size == h * w else np.zeros((h, w), dtype=bool)
    if arr.shape[:2] == (h, w):
        return arr
    resized = cv2.resize(
        arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def rasterize_polygon(
    polygon: Sequence[Sequence[float]],
    frame_shape: Tuple[int, ...],
) -> np.ndarray:
    """把归一化 0~1 轮廓点光栅化为 ``(H, W)`` 二值掩码。

    坐标还原采用 ``round(x * W) / round(y * H)`` 并裁剪到 ``[0, W-1] / [0, H-1]``，
    与分支 1 ``_normalized_polygon`` 的 ``points / [W, H]`` 互逆，因此运行时
    ``mask`` 通道与持久化 ``polygon`` 通道对同一轮廓得到完全一致的像素集合。
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    canvas = np.zeros((h, w), dtype=np.uint8)
    if polygon is None or len(polygon) < 3:
        return canvas.astype(bool)
    points = np.array(
        [[int(round(float(x) * w)), int(round(float(y) * h))] for x, y in polygon],
        dtype=np.int32,
    )
    points[:, 0] = np.clip(points[:, 0], 0, max(0, w - 1))
    points[:, 1] = np.clip(points[:, 1], 0, max(0, h - 1))
    cv2.fillPoly(canvas, [points], 1)
    return canvas.astype(bool)


def resolve_foreground(
    mask: Any,
    frame_shape: Tuple[int, ...],
    mask_binary_threshold: float = 0.5,
) -> Tuple[np.ndarray, str]:
    """读取单果前景，返回 ``(二值掩码 (H,W), 来源标签)``。

    来源标签为 ``mask`` / ``polygon`` / ``bbox``，便于诊断与消融统计。
    掩码尺寸与原图不符时自动最近邻还原（对应 ``retina_masks`` 异常兜底）。
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    runtime = getattr(mask, "mask", None)
    if runtime is not None:
        arr = np.asarray(runtime)
        if arr.ndim == 3:
            arr = arr[..., 0]
        binary = resize_binary(arr >= mask_binary_threshold, (h, w))
        return binary, "mask"

    if getattr(mask, "polygon", None):
        return rasterize_polygon(mask.polygon, (h, w)), "polygon"

    canvas = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = (int(round(float(v))) for v in mask.bbox_xyxy)
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1, min(w - 1, x2)), max(y1, min(h - 1, y2))
    if x2 > x1 and y2 > y1:
        canvas[y1:y2 + 1, x1:x2 + 1] = 1
    return canvas.astype(bool), "bbox"
