"""单帧几何遮挡初估（Step 3）。

背景：植物工厂密集挂果与叶片遮挡会让掩码面积系统性低估，需要为每个
``FrameDetection`` 产出可解释的 ``occlusion_ratio`` ∈ [0, 1]，服务于后续
「最佳观测帧筛选」与「遮挡补全估重」。

纯几何轻量实现（无额外深度学习依赖），综合三个直观信号并截断到 [0, 1]：

1. **邻果边界接触率**：当前掩码的内边界环像素中，落入「画面内其他草莓掩码
   膨胀 ``neighbor_dilate_px`` 像素后的区域」的比例 —— 反映果簇重叠遮挡；
2. **凸包完整度亏损（Solidity）**：``1 - contour_area / convex_hull_area``
   （面积与凸包面积统一用 ``cv2.contourArea`` 口径，并扣除像素离散化噪声基线），
   正常草莓接近凸多边形 / 心形，被叶片「咬缺」形成的凹陷会显著拉低 solidity；
3. **画面边界截断补偿**：``is_truncated=True`` 时给予 ``truncated_penalty`` 的
   基础遮挡下限（下限取 max，而非简单叠加，避免过度惩罚）。

设计约定
--------
* 只消费 ``InstanceMask``，通过共享的 ``mask_utils.resolve_foreground`` 支持
  ``mask`` / ``polygon`` / ``bbox`` 三种前景来源；
* 输出与输入 ``masks`` **顺序严格一致**的 ``List[float]``，由
  ``SingleFramePerceptor`` 回填到 ``FrameDetection.occlusion_ratio``；
* 本模块不产生任何新契约类型，不改动 schema。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "遮挡初估需要 opencv-python：`py -3.10 -m pip install opencv-python`"
    ) from exc

from src.perception.mask_utils import resolve_foreground
from src.perception.segmenter import load_pipeline_config
from src.schemas import InstanceMask

__all__ = ["GeometricOcclusionEstimator", "OcclusionFeatures"]


@dataclass(frozen=True)
class OcclusionFeatures:
    """单果遮挡初估的中间量，便于调参、消融与异常复核（非上下游 JSON 契约）。"""

    occlusion_ratio: float
    neighbor_contact: float       # 邻果边界接触率 0~1
    solidity_deficit: float       # 归一化凸包完整度亏损 0~1
    is_truncated: bool
    foreground_pixels: int

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典（用于 JSON 摘要 / 日志）。"""
        return {
            "occlusion_ratio": round(self.occlusion_ratio, 6),
            "neighbor_contact": round(self.neighbor_contact, 6),
            "solidity_deficit": round(self.solidity_deficit, 6),
            "is_truncated": self.is_truncated,
            "foreground_pixels": self.foreground_pixels,
        }


class GeometricOcclusionEstimator:
    """三信号加权融合的单帧几何遮挡估计器。

    参数
    ----
    config: 全局配置字典，读取 ``perception.occlusion`` 段；
            缺省 ``{}`` 时使用代码内默认值，便于离线单测与消融实验。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        self.config: dict = dict(config or {})
        perception = self.config.get("perception") or {}
        cfg: Mapping[str, Any] = perception.get("occlusion") or {}
        seg_cfg: Mapping[str, Any] = perception.get("segmentation") or {}

        self.neighbor_dilate_px = max(0, int(cfg.get("neighbor_dilate_px", 3)))
        self.solidity_deficit_scale = max(
            1e-6, float(cfg.get("solidity_deficit_scale", 0.25))
        )
        self.solidity_noise_floor = min(
            1.0, max(0.0, float(cfg.get("solidity_noise_floor", 0.02)))
        )
        self.w_neighbor_contact = max(0.0, float(cfg.get("w_neighbor_contact", 0.85)))
        self.w_solidity_deficit = max(0.0, float(cfg.get("w_solidity_deficit", 0.85)))
        self.truncated_penalty = min(1.0, max(0.0, float(cfg.get("truncated_penalty", 0.30))))
        self.boundary_kernel_px = max(3, int(cfg.get("boundary_kernel_px", 3)))
        self.mask_binary_threshold = float(seg_cfg.get("mask_binary_threshold", 0.5))

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
    ) -> "GeometricOcclusionEstimator":
        """由 ``pipeline.yaml`` 构造（只读配置，不加载任何权重）。"""
        return cls(load_pipeline_config(config_path))

    # ------------------------------------------------------------------ #
    # 内部几何算子
    # ------------------------------------------------------------------ #
    @staticmethod
    def _odd_kernel(size: int) -> np.ndarray:
        """生成奇数尺寸全 1 结构元（偶数升为奇数，保证锚点居中、腐蚀对称）。"""
        k = max(1, int(size))
        if k % 2 == 0:
            k += 1
        return np.ones((k, k), dtype=np.uint8)

    def _solidity_deficit(self, binary: np.ndarray, area: int) -> float:
        """计算 ``1 - contour_area / convex_hull_area`` 并按尺度归一化到 0~1。

        关键：面积与凸包面积**统一使用 ``cv2.contourArea`` 口径**。若混用
        ``count_nonzero``（像素计数）与 contourArea（像素中心多边形），
        两者的系统性偏差会把真实凹陷抵消掉。另外扣除 ``solidity_noise_floor``
        —— 即便完全凸的形状，光栅化离散也会带来约 1~2% 的固有亏损。
        """
        if area <= 0:
            return 0.0
        contours, _ = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return 0.0
        contour_area = float(sum(cv2.contourArea(c) for c in contours))
        hull_area = float(
            sum(cv2.contourArea(cv2.convexHull(c)) for c in contours)
        )
        if hull_area <= 0.0:
            return 0.0
        solidity = min(1.0, contour_area / hull_area)
        deficit = (
            max(0.0, 1.0 - solidity - self.solidity_noise_floor)
            / self.solidity_deficit_scale
        )
        return float(np.clip(deficit, 0.0, 1.0))

    @staticmethod
    def _infer_frame_shape(
        masks: Sequence[InstanceMask],
        frame_shape: Optional[Tuple[int, ...]],
    ) -> Tuple[int, int]:
        """未显式给出帧尺寸时，从运行时掩码或 bbox 推断一个安全尺寸。"""
        if frame_shape is not None and len(frame_shape) >= 2:
            return int(frame_shape[0]), int(frame_shape[1])
        for item in masks:
            runtime = getattr(item, "mask", None)
            if runtime is not None:
                arr = np.asarray(runtime)
                if arr.ndim >= 2:
                    return int(arr.shape[0]), int(arr.shape[1])
        if masks:
            h = max(int(m.bbox_xyxy[3]) for m in masks) + 1
            w = max(int(m.bbox_xyxy[2]) for m in masks) + 1
            return max(1, h), max(1, w)
        return 1, 1

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def analyze(
        self,
        masks: Sequence[InstanceMask],
        frame_shape: Optional[Tuple[int, ...]] = None,
    ) -> List[OcclusionFeatures]:
        """逐果计算三个几何信号并返回完整中间量（顺序与 ``masks`` 一致）。"""
        if not masks:
            return []
        shape = self._infer_frame_shape(masks, frame_shape)
        binaries = [
            resolve_foreground(item, shape, self.mask_binary_threshold)[0]
            for item in masks
        ]

        dilate_kernel = self._odd_kernel(2 * self.neighbor_dilate_px + 1)
        dilated = [
            cv2.dilate(b.astype(np.uint8), dilate_kernel).astype(bool)
            for b in binaries
        ]
        boundary_kernel = self._odd_kernel(self.boundary_kernel_px)

        results: List[OcclusionFeatures] = []
        for i, binary in enumerate(binaries):
            area = int(np.count_nonzero(binary))
            truncated = bool(masks[i].is_truncated)
            if area == 0:
                # 空掩码不除零；被截断时仍保留基础遮挡下限
                ratio = self.truncated_penalty if truncated else 0.0
                results.append(OcclusionFeatures(ratio, 0.0, 0.0, truncated, 0))
                continue

            # 信号 1：邻果边界接触率
            others = np.zeros(binary.shape, dtype=bool)
            for j, other in enumerate(dilated):
                if j != i:
                    others |= other
            inner = cv2.erode(
                binary.astype(np.uint8), boundary_kernel
            ).astype(bool)
            boundary = binary & ~inner
            boundary_count = int(np.count_nonzero(boundary))
            contact = (
                float(np.count_nonzero(boundary & others)) / boundary_count
                if boundary_count > 0 else 0.0
            )

            # 信号 2：凸包完整度亏损
            deficit = self._solidity_deficit(binary, area)

            # 信号 3：截断基础下限（取 max，不重复叠加）
            raw = (
                self.w_neighbor_contact * contact
                + self.w_solidity_deficit * deficit
            )
            if truncated:
                raw = max(raw, self.truncated_penalty)
            ratio = float(np.clip(raw, 0.0, 1.0))
            results.append(
                OcclusionFeatures(ratio, contact, deficit, truncated, area)
            )
        return results

    def estimate(
        self,
        masks: Sequence[InstanceMask],
        frame_shape: Optional[Tuple[int, ...]] = None,
    ) -> List[float]:
        """返回与 ``masks`` 顺序一致的 ``occlusion_ratio`` 列表（0.0~1.0）。"""
        return [item.occlusion_ratio for item in self.analyze(masks, frame_shape)]
