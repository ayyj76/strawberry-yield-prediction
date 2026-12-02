"""单帧联合感知装配入口（Step 3）——路线 A 上游的完整闭环。

数据流（严格解耦，各段都可独立替换 / Mock）
--------------------------------------------
    image_bgr + frame_idx
        │
        ├─ 分支 1  BaseSegmenter.segment()            -> List[InstanceMask]
        │            （只出轮廓 / 面积，不含成熟度）
        ├─ 分支 2  BaseRipenessEstimator.estimate()   -> List[FrameDetection]
        │            （抗反光成熟度三档标签 + 连续分数）
        └─ 遮挡初估 GeometricOcclusionEstimator       -> List[float]
                     （回填 FrameDetection.occlusion_ratio）
        │
        └─> List[FrameDetection]  ← 本步骤最终产物，供跨帧追踪消费

本模块不实现任何新算法，只做编排与契约校验；不加载权重、不联网。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.perception.occlusion import GeometricOcclusionEstimator
from src.perception.ripeness import AntiGlareRipenessEstimator, BaseRipenessEstimator
from src.perception.segmenter import (
    BaseSegmenter,
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.schemas import FrameDetection, InstanceMask

__all__ = ["SingleFramePerceptor", "perceive_frame"]


class SingleFramePerceptor:
    """单帧感知装配器：串联分支 1 -> 分支 2 + 遮挡初估。

    参数
    ----
    segmenter: 分支 1 实例（必须提供；测试中可注入 Mock 分割器）。
    ripeness: 分支 2 实例，缺省按 ``config`` 构造 ``AntiGlareRipenessEstimator``。
    occlusion: 遮挡初估器，缺省按 ``config`` 构造 ``GeometricOcclusionEstimator``。
    config: 全局配置字典，用于缺省构造后两个模块。
    """

    def __init__(
        self,
        segmenter: BaseSegmenter,
        ripeness: Optional[BaseRipenessEstimator] = None,
        occlusion: Optional[GeometricOcclusionEstimator] = None,
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if segmenter is None:
            raise ValueError("SingleFramePerceptor 需要分支 1 的 segmenter 实例")
        self.config: dict = dict(config or {})
        self.segmenter = segmenter
        self.ripeness = ripeness or AntiGlareRipenessEstimator(self.config)
        self.occlusion = occlusion or GeometricOcclusionEstimator(self.config)

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
        *,
        model: Optional[Any] = None,
        weights: Optional[Union[str, Path]] = None,
        segmenter: Optional[BaseSegmenter] = None,
        ripeness: Optional[BaseRipenessEstimator] = None,
        occlusion: Optional[GeometricOcclusionEstimator] = None,
    ) -> "SingleFramePerceptor":
        """由 ``pipeline.yaml`` 构造完整单帧感知器。

        ``model=`` 可注入 Mock 模型（离线测试用）；``weights`` 必须是使用者
        自行准备的本地文件，不存在时直接拒绝，杜绝 Ultralytics 隐式下载。
        """
        config = load_pipeline_config(config_path)
        if segmenter is None:
            segmenter = YoloClassAgnosticSegmenter(config, model=model)
            if weights is not None:
                path = Path(weights)
                if not path.is_file():
                    raise SystemExit(
                        f"权重文件不存在：{path}。本流程不自动下载任何权重，请先自行准备。"
                    )
                segmenter.load_weights(path)
        return cls(
            segmenter,
            ripeness=ripeness or AntiGlareRipenessEstimator(config),
            occlusion=occlusion or GeometricOcclusionEstimator(config),
            config=config,
        )

    # ------------------------------------------------------------------ #
    # 单帧装配
    # ------------------------------------------------------------------ #
    def perceive_with_masks(
        self,
        image_bgr: np.ndarray,
        frame_idx: int = 0,
    ) -> Tuple[List[FrameDetection], List[InstanceMask]]:
        """执行完整单帧感知，同时返回检测结果与分支 1 掩码（供可视化绘制轮廓）。

        返回的两个列表**顺序严格一一对应**，长度一致。
        """
        frame = np.asarray(image_bgr)
        masks: List[InstanceMask] = list(self.segmenter.segment(frame, int(frame_idx)))

        detections = self.ripeness.estimate(frame, masks)
        occlusions = self.occlusion.estimate(masks, frame.shape)
        if len(detections) != len(masks) or len(occlusions) != len(masks):
            raise RuntimeError(
                "单帧装配结果长度不一致："
                f"masks={len(masks)}, detections={len(detections)}, "
                f"occlusions={len(occlusions)}"
            )

        merged: List[FrameDetection] = [
            replace(item, occlusion_ratio=float(ratio))
            for item, ratio in zip(detections, occlusions)
        ]
        # 逐条触发 FrameDetection 全部字段校验（replace 会重新 __post_init__）
        for item in merged:
            if not isinstance(item, FrameDetection):
                raise TypeError("装配结果必须是 FrameDetection")
        return merged, masks

    def perceive(
        self,
        image_bgr: np.ndarray,
        frame_idx: int = 0,
    ) -> List[FrameDetection]:
        """单帧感知主入口：输入 BGR 帧，输出完整 ``List[FrameDetection]``。"""
        detections, _ = self.perceive_with_masks(image_bgr, frame_idx)
        return detections

    def perceive_frames(
        self,
        frames: Sequence[np.ndarray],
        start_frame_idx: int = 0,
    ) -> List[List[FrameDetection]]:
        """逐帧调用单帧装配（仅做顺序遍历，跨帧追踪 / 去重不在本步骤范围）。"""
        return [
            self.perceive(frame, int(start_frame_idx) + offset)
            for offset, frame in enumerate(frames)
        ]


def perceive_frame(
    image_bgr: np.ndarray,
    frame_idx: int,
    segmenter: BaseSegmenter,
    ripeness: Optional[BaseRipenessEstimator] = None,
    occlusion: Optional[GeometricOcclusionEstimator] = None,
) -> List[FrameDetection]:
    """函数式便捷入口：一次性组装并输出单帧 ``List[FrameDetection]``。"""
    return SingleFramePerceptor(segmenter, ripeness, occlusion).perceive(
        image_bgr, frame_idx
    )
