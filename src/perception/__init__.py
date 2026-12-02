"""上游视觉感知层：分支 1 类无关分割 + 分支 2 抗反光成熟度 + 单帧联合装配。

    InstanceMask  --分支1-->  InstanceMask  --分支2+遮挡初估-->  FrameDetection

对外暴露各模块基类与 Step 2 / Step 3 具体实现，便于脚本与测试直接导入。
"""

from src.perception.mask_utils import rasterize_polygon, resolve_foreground
from src.perception.segmenter import (
    BaseSegmenter,
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.perception.ripeness import (
    AntiGlareRipenessEstimator,
    BaseRipenessEstimator,
    RipenessFeatures,
)
from src.perception.occlusion import GeometricOcclusionEstimator, OcclusionFeatures
from src.perception.perceptor import SingleFramePerceptor, perceive_frame

__all__ = [
    "BaseSegmenter",
    "YoloClassAgnosticSegmenter",
    "load_pipeline_config",
    "BaseRipenessEstimator",
    "AntiGlareRipenessEstimator",
    "RipenessFeatures",
    "GeometricOcclusionEstimator",
    "OcclusionFeatures",
    "SingleFramePerceptor",
    "perceive_frame",
    "resolve_foreground",
    "rasterize_polygon",
]
