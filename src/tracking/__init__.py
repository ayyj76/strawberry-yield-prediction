"""跨帧追踪、相机运动补偿去重与最佳观测帧筛选（Step 4）。

对外只暴露 ``BaseTracker`` 抽象契约与 ``CmcBestFrameTracker`` 实现，
以及一组纯函数工具（IoU / bbox 投影 / 最小代价分配）与诊断结构。
"""

from src.tracking.tracker import (
    BaseTracker,
    BestFrameSummary,
    CmcBestFrameTracker,
    FrameTrackingResult,
    TrackState,
    compute_iou,
    hungarian_min_cost,
    load_tracking_config,
    min_cost_matches,
    transform_bbox,
)

__all__ = [
    "BaseTracker",
    "CmcBestFrameTracker",
    "TrackState",
    "BestFrameSummary",
    "FrameTrackingResult",
    "compute_iou",
    "transform_bbox",
    "hungarian_min_cost",
    "min_cost_matches",
    "load_tracking_config",
]
