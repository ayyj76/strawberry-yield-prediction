"""数据契约包：全系统唯一的结构化接口来源。

推荐导入方式::

    from src.schemas import FrameDetection, FruitRecord, InspectionReport
"""

from .fruit_schema import (
    DailyForecast,
    FrameDetection,
    FruitRecord,
    InspectionReport,
    InstanceMask,
    LayerSummary,
    RipenessStage,
)

__all__ = [
    "RipenessStage",
    "InstanceMask",
    "FrameDetection",
    "FruitRecord",
    "DailyForecast",
    "LayerSummary",
    "InspectionReport",
]
