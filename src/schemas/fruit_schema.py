"""
核心解耦数据接口（路线 A）——标准化果实状态清单
====================================================

本模块是全系统上下游唯一的「数据契约」来源，各模块只依赖这里定义的结构通信：

    分支1 分割  -->  InstanceMask        （只含轮廓/面积，不含成熟度）
    分支2 成熟  -->  FrameDetection     （InstanceMask + 成熟度标签与分数）
    跨帧追踪    -->  FruitRecord        （标准化果实状态清单，重量字段留 None）
    异常复核    -->  FruitRecord        （回填 needs_review / review_reasons）
    下游估重    -->  FruitRecord        （回填 weight_low_g / weight_high_g）
    时序预测    -->  DailyForecast      （未来 0~14 天逐日产量）
    汇总导出    -->  InspectionReport  （清单 + 按层摘要 + 预测 + JSON）

Step 1 设计约束
---------------
* 仅使用 Python 标准库（dataclasses / enum / json / pathlib），零第三方运行时依赖，
  便于在 8GB 显存的边缘环境与纯 CPU 测试环境中直接使用。
* 所有字段带完整类型注解；构造与反序列化时都会触发范围 / 类型 / 区间一致性校验。
* 契约内不承载图像、掩码数组等大对象，跨模块只传递可 JSON 化的轻量结构；
  Step 2 起 ``InstanceMask`` 可通过**运行时专用字段**在同进程内携带二值掩码，
  该字段不参与 JSON 序列化（详见 ``InstanceMask`` 文档）。
* 后续如需声明式校验，可平滑替换为 Pydantic v2 BaseModel，字段名保持不变。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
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


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #
class RipenessStage(str, Enum):
    """成熟度三档离散标签（继承自 str，JSON 中直接序列化为字符串值）。"""

    GREEN = "green"      # 青果
    TURNING = "turning"  # 转色果
    RIPE = "ripe"        # 成熟果


# --------------------------------------------------------------------------- #
# 字段校验辅助（统一抛 ValueError，便于调用方与测试捕获）
# --------------------------------------------------------------------------- #
def _check_number(
    name: str,
    value: Any,
    low: float,
    high: float,
    *,
    allow_none: bool = False,
    integer: bool = False,
) -> None:
    """校验数值字段的类型与取值范围；``integer=True`` 时额外要求为整数。"""
    if value is None:
        if allow_none:
            return
        raise ValueError(f"{name} 不能为 None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值，实际为 {type(value).__name__}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数，实际为 {value!r}")
    if not (low <= float(value) <= high):
        raise ValueError(f"{name} 必须落在 [{low}, {high}] 区间内，实际为 {value!r}")


def _check_str(name: str, value: Any, *, allow_none: bool = False) -> None:
    """校验字符串字段。"""
    if value is None and allow_none:
        return
    if not isinstance(value, str):
        raise ValueError(f"{name} 必须是字符串，实际为 {type(value).__name__}")


def _check_bool(name: str, value: Any) -> None:
    """校验布尔字段（拒绝 0/1 等隐式转换）。"""
    if not isinstance(value, bool):
        raise ValueError(f"{name} 必须是 bool，实际为 {type(value).__name__}")


def _check_bbox(name: str, value: Any) -> Tuple[float, float, float, float]:
    """校验并规范化 ``(x1, y1, x2, y2)`` 边界框。"""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须是长度为 4 的 (x1, y1, x2, y2) 序列")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} 的元素必须全部为数值，实际为 {value!r}")
    if value[2] < value[0] or value[3] < value[1]:
        raise ValueError(f"{name} 必须满足 x2 >= x1 且 y2 >= y1，实际为 {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _normalize_stage(name: str, value: Any) -> RipenessStage:
    """允许以枚举或字符串形式传入成熟度标签，统一规范化为枚举。"""
    if isinstance(value, RipenessStage):
        return value
    if isinstance(value, str):
        try:
            return RipenessStage(value)
        except ValueError as exc:
            raise ValueError(
                f"{name} 非法取值 {value!r}，可选："
                f"{[s.value for s in RipenessStage]}"
            ) from exc
    raise ValueError(f"{name} 必须是 RipenessStage 或其字符串值")


def _check_str_list(name: str, value: Any) -> None:
    """校验字符串列表字段。"""
    if not isinstance(value, list):
        raise ValueError(f"{name} 必须是 list[str]，实际为 {type(value).__name__}")
    for item in value:
        _check_str(f"{name}[]", item)


def _normalize_polygon(value: Any) -> List[Tuple[float, float]]:
    """校验并规范化归一化多边形轮廓点（至少 3 点，坐标落在 0.0~1.0）。

    Step 2 新增：用于以轻量、可 JSON 化的形式持久化单个草莓的前景轮廓，
    供落盘回放、跨进程传递与分段测试。
    """
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError("polygon 必须至少包含 3 个轮廓点")
    points: List[Tuple[float, float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("polygon 的每个点必须是 (x, y) 二元组")
        x, y = point
        _check_number("polygon.x", x, 0.0, 1.0)
        _check_number("polygon.y", y, 0.0, 1.0)
        points.append((float(x), float(y)))
    return points


# --------------------------------------------------------------------------- #
# JSON 序列化 / 反序列化 Mixin
# --------------------------------------------------------------------------- #
_RUNTIME_ONLY_KEY = "runtime_only"


def _json_fields(obj_or_cls: Any):
    """返回参与 JSON 契约的 dataclass 字段（跳过运行时专用字段）。

    以 ``field(metadata={"runtime_only": True})`` 标记的字段（如二值掩码数组）
    只在同一进程内传递，不进入 ``to_dict / to_json``，从而保证 JSON 契约轻量，
    且不会因为 numpy 数组等对象导致序列化失败。
    """
    return tuple(
        f for f in fields(obj_or_cls)
        if not f.metadata.get(_RUNTIME_ONLY_KEY, False)
    )


def _encode(value: Any) -> Any:
    """把 dataclass / Enum / tuple / Path 递归编码为可 JSON 化的原生对象。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in _json_fields(value)}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _decode(annotation: Any, value: Any) -> Any:
    """依据类型注解把 JSON 原生对象递归还原为 dataclass / Enum / tuple。"""
    if value is None:
        return None
    origin = get_origin(annotation)

    if origin is Union:  # 主要覆盖 Optional[X]
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _decode(args[0], value) if args else value

    if origin in (list, List):
        item_type = (get_args(annotation) or (Any,))[0]
        return [_decode(item_type, item) for item in value]

    if origin in (dict, Dict):
        args = get_args(annotation) or (Any, Any)
        return {_decode(args[0], k): _decode(args[1], v) for k, v in value.items()}

    if origin in (tuple, Tuple):
        args = get_args(annotation)
        if args and len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], item) for item in value)
        return tuple(_decode(t, item) for t, item in zip(args, value))

    if isinstance(annotation, type):
        if issubclass(annotation, Enum):
            return annotation(value)
        if is_dataclass(annotation) and isinstance(value, dict):
            return annotation.from_dict(value)

    return value


class _JsonMixin:
    """为所有数据契约提供 ``to_dict / from_dict / to_json / from_json``。"""

    def to_dict(self) -> Dict[str, Any]:
        """导出为纯 Python 字典（Enum 转字符串值，tuple 转 list；跳过运行时字段）。"""
        return {f.name: _encode(getattr(self, f.name)) for f in _json_fields(self)}

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """导出为 JSON 字符串（``ensure_ascii=False``，中文可读）。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        """从字典还原实例；会重新触发 ``__post_init__`` 中的全部字段校验。

        运行时专用字段（``mask`` 等）不参与反序列化，还原后的实例该字段为 None，
        这是设计预期：需要精确前景时请使用 ``polygon`` 或 ``mask_ref`` 重建。
        """
        if not isinstance(data, dict):
            raise ValueError(f"{cls.__name__} 反序列化需要 dict，实际为 {type(data).__name__}")
        hints = get_type_hints(cls)
        kwargs = {
            f.name: _decode(hints[f.name], data[f.name])
            for f in _json_fields(cls)
            if f.name in data
        }
        return cls(**kwargs)

    @classmethod
    def from_json(cls, text: str):
        """从 JSON 字符串还原实例。"""
        return cls.from_dict(json.loads(text))


# --------------------------------------------------------------------------- #
# 感知层契约
# --------------------------------------------------------------------------- #
@dataclass
class InstanceMask(_JsonMixin):
    """分支 1 输出 / 分支 2 输入的中间契约：单个草莓实例的类无关分割结果。

    只描述轮廓与像素面积，**不携带任何成熟度信息**，从而保证「分割」与
    「成熟度判别」两阶段彻底解耦。

    向分支 2 交付前景掩码的双通道设计（Step 2）
    ---------------------------------------------
    * ``mask``：**运行时通道**，原图分辨率的二值前景掩码（``numpy.ndarray``,
      形状 ``(H, W)``、取值 0/1）。以 ``runtime_only`` 元数据标记，不参与
      ``repr`` / 相等比较 / JSON 序列化，仅在同一进程内由分支 1 直接交给分支 2，
      避免轮廓解码损失与重复 I/O。
    * ``polygon``：**持久化通道**，归一化多边形轮廓点 ``[(x, y), ...]``
      （坐标 0.0~1.0），可 JSON 化且体积轻量，供落盘回放 / 跨进程 / 分段测试。
    * ``mask_ref``：可选的外部掩码存储引用（npz / RLE 相对路径）。

    三者互不冲突：分支 2 优先使用 ``mask``；实例若经过 JSON 往返（``mask``
    必然丢失），则回退到 ``polygon`` 或 ``mask_ref`` 重建前景。
    类型注解刻意使用 ``Optional[Any]`` 而非 ``numpy.ndarray``，使本模块保持
    零第三方依赖。
    """

    frame_idx: int                                   # 帧序号，>= 0
    bbox_xyxy: Tuple[float, float, float, float]     # (x1, y1, x2, y2)
    pixel_area: float                                # 掩码前景像素面积，>= 0
    seg_conf: float                                  # 分割置信度，0.0~1.0
    occlusion_ratio: float                           # 遮挡比例，0.0~1.0
    is_truncated: bool                               # 是否触及图像边界 / 被裁切
    mask_ref: Optional[str] = None                   # 掩码数据引用（可选）
    polygon: Optional[List[Tuple[float, float]]] = None  # 归一化轮廓点（可序列化）
    mask: Optional[Any] = field(
        default=None,
        repr=False,
        compare=False,
        metadata={_RUNTIME_ONLY_KEY: True},
    )                                                # 运行时二值掩码（不进 JSON）

    def __post_init__(self) -> None:
        _check_number("frame_idx", self.frame_idx, 0, 2**31 - 1, integer=True)
        self.bbox_xyxy = _check_bbox("bbox_xyxy", self.bbox_xyxy)
        _check_number("pixel_area", self.pixel_area, 0, float("inf"))
        _check_number("seg_conf", self.seg_conf, 0.0, 1.0)
        _check_number("occlusion_ratio", self.occlusion_ratio, 0.0, 1.0)
        _check_bool("is_truncated", self.is_truncated)
        if self.mask_ref is not None:
            _check_str("mask_ref", self.mask_ref)
        if self.polygon is not None:
            self.polygon = _normalize_polygon(self.polygon)
        # mask 为运行时二进制数组，刻意不做类型/数值校验，保持 schema 零第三方依赖


@dataclass
class FrameDetection(_JsonMixin):
    """单帧单果的完整感知结果 = ``InstanceMask`` + 分支 2 成熟度判别结果。

    ``ripeness_stage`` 为三档离散标签，``ripeness_score`` 为 0.0~1.0 的连续
    成熟度分数（青 -> 熟）。二者由分支 2 依据高光抑制后的前景区域计算。
    """

    frame_idx: int
    bbox_xyxy: Tuple[float, float, float, float]
    pixel_area: float
    seg_conf: float                 # 0.0~1.0
    ripeness_stage: RipenessStage   # GREEN / TURNING / RIPE
    ripeness_score: float           # 0.0~1.0
    occlusion_ratio: float          # 0.0~1.0
    is_truncated: bool

    def __post_init__(self) -> None:
        _check_number("frame_idx", self.frame_idx, 0, 2**31 - 1, integer=True)
        self.bbox_xyxy = _check_bbox("bbox_xyxy", self.bbox_xyxy)
        _check_number("pixel_area", self.pixel_area, 0, float("inf"))
        _check_number("seg_conf", self.seg_conf, 0.0, 1.0)
        self.ripeness_stage = _normalize_stage("ripeness_stage", self.ripeness_stage)
        _check_number("ripeness_score", self.ripeness_score, 0.0, 1.0)
        _check_number("occlusion_ratio", self.occlusion_ratio, 0.0, 1.0)
        _check_bool("is_truncated", self.is_truncated)


# --------------------------------------------------------------------------- #
# 核心解耦接口：标准化果实状态清单
# --------------------------------------------------------------------------- #
@dataclass
class FruitRecord(_JsonMixin):
    """追踪去重后的「标准化果实状态清单」单条记录，代表一颗唯一草莓。

    生命周期（体现上下游解耦）：
      1. 追踪层产出：``weight_*`` 为 None、``needs_review`` 为 False；
      2. 异常复核层：回填 ``needs_review`` 与 ``review_reasons``；
      3. 下游估重层：回填 ``weight_low_g`` / ``weight_high_g`` 区间。
    因此所有阶段共用同一个结构，无需为中间态另建类型。
    """

    track_id: int                  # 巡检批次内唯一轨迹 ID，>= 0
    room_id: str                   # 温室/房间编号
    layer_id: str                  # 层编号（用于按层统计）
    zone_id: str                   # 区内分区编号
    best_frame_idx: int            # 最佳观测帧序号，>= 0
    pixel_area: float              # 最佳帧中的掩码像素面积，>= 0
    occlusion_ratio: float         # 0.0~1.0
    ripeness_stage: RipenessStage
    ripeness_score: float          # 0.0~1.0
    weight_low_g: Optional[float] = None    # 估重区间下界（g），上游留空
    weight_high_g: Optional[float] = None   # 估重区间上界（g），上游留空
    needs_review: bool = False              # 是否需人工/二次复核
    review_reasons: List[str] = field(default_factory=list)  # 复核原因标签

    def __post_init__(self) -> None:
        _check_number("track_id", self.track_id, 0, 2**31 - 1, integer=True)
        _check_str("room_id", self.room_id)
        _check_str("layer_id", self.layer_id)
        _check_str("zone_id", self.zone_id)
        _check_number("best_frame_idx", self.best_frame_idx, 0, 2**31 - 1, integer=True)
        _check_number("pixel_area", self.pixel_area, 0, float("inf"))
        _check_number("occlusion_ratio", self.occlusion_ratio, 0.0, 1.0)
        self.ripeness_stage = _normalize_stage("ripeness_stage", self.ripeness_stage)
        _check_number("ripeness_score", self.ripeness_score, 0.0, 1.0)
        _check_number("weight_low_g", self.weight_low_g, 0, float("inf"), allow_none=True)
        _check_number("weight_high_g", self.weight_high_g, 0, float("inf"), allow_none=True)
        if (
            self.weight_low_g is not None
            and self.weight_high_g is not None
            and self.weight_low_g > self.weight_high_g
        ):
            raise ValueError(
                f"weight_low_g ({self.weight_low_g}) 不能大于 "
                f"weight_high_g ({self.weight_high_g})"
            )
        _check_bool("needs_review", self.needs_review)
        _check_str_list("review_reasons", self.review_reasons)


# --------------------------------------------------------------------------- #
# 下游预测与汇总契约
# --------------------------------------------------------------------------- #
@dataclass
class DailyForecast(_JsonMixin):
    """单日产量预测：第 ``day_offset`` 天的成熟果数与产量区间。"""

    day_offset: int       # 0~14（相对巡检日）
    ripe_count: int       # 预计成熟果数，>= 0
    yield_low_g: float    # 产量区间下界（g），>= 0
    yield_high_g: float   # 产量区间上界（g），>= low

    def __post_init__(self) -> None:
        _check_number("day_offset", self.day_offset, 0, 14, integer=True)
        _check_number("ripe_count", self.ripe_count, 0, 2**31 - 1, integer=True)
        _check_number("yield_low_g", self.yield_low_g, 0, float("inf"))
        _check_number("yield_high_g", self.yield_high_g, 0, float("inf"))
        if self.yield_low_g > self.yield_high_g:
            raise ValueError(
                f"yield_low_g ({self.yield_low_g}) 不能大于 "
                f"yield_high_g ({self.yield_high_g})"
            )


@dataclass
class LayerSummary(_JsonMixin):
    """按 ``layer_id`` 聚合的单层统计摘要。"""

    layer_id: str
    fruit_count: int
    green_count: int
    turning_count: int
    ripe_count: int
    yield_low_g: float
    yield_high_g: float
    needs_review_count: int

    def __post_init__(self) -> None:
        _check_str("layer_id", self.layer_id)
        for name in (
            "fruit_count", "green_count", "turning_count",
            "ripe_count", "needs_review_count",
        ):
            _check_number(name, getattr(self, name), 0, 2**31 - 1, integer=True)
        _check_number("yield_low_g", self.yield_low_g, 0, float("inf"))
        _check_number("yield_high_g", self.yield_high_g, 0, float("inf"))
        if self.yield_low_g > self.yield_high_g:
            raise ValueError("yield_low_g 不能大于 yield_high_g")


@dataclass
class InspectionReport(_JsonMixin):
    """单次巡检汇总报告 —— 路线 A 的最终产物，支持直接导出 / 载入 JSON。

    包含：全部 ``FruitRecord`` 清单、按层统计摘要（缺省时自动聚合）、
    以及 0~14 天的 ``DailyForecast`` 序列。
    """

    inspection_id: str                                   # 巡检批次唯一标识
    room_id: str
    created_at: str                                      # ISO 8601 时间字符串
    fruits: List[FruitRecord] = field(default_factory=list)
    layer_summaries: Dict[str, LayerSummary] = field(default_factory=dict)
    forecasts: List[DailyForecast] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        _check_str("inspection_id", self.inspection_id)
        _check_str("room_id", self.room_id)
        _check_str("created_at", self.created_at)
        _check_str("notes", self.notes)
        for item in self.fruits:
            if not isinstance(item, FruitRecord):
                raise ValueError("fruits 的元素必须是 FruitRecord")
        for item in self.forecasts:
            if not isinstance(item, DailyForecast):
                raise ValueError("forecasts 的元素必须是 DailyForecast")
        for key, value in self.layer_summaries.items():
            _check_str("layer_summaries.key", key)
            if not isinstance(value, LayerSummary):
                raise ValueError("layer_summaries 的值必须是 LayerSummary")
        # 未显式提供摘要时，按 fruits 自动聚合，保证报告构造完成即自洽
        if not self.layer_summaries and self.fruits:
            self.build_layer_summaries()

    def build_layer_summaries(self) -> Dict[str, LayerSummary]:
        """依据当前 ``fruits`` 重新聚合按层摘要并写回 ``layer_summaries``。

        仅做确定性统计汇总（计数与估重区间求和），不涉及任何预测算法。
        """
        groups: Dict[str, List[FruitRecord]] = {}
        for record in self.fruits:
            groups.setdefault(record.layer_id, []).append(record)

        summaries: Dict[str, LayerSummary] = {}
        for layer_id in sorted(groups):
            items = groups[layer_id]
            summaries[layer_id] = LayerSummary(
                layer_id=layer_id,
                fruit_count=len(items),
                green_count=sum(1 for r in items if r.ripeness_stage is RipenessStage.GREEN),
                turning_count=sum(1 for r in items if r.ripeness_stage is RipenessStage.TURNING),
                ripe_count=sum(1 for r in items if r.ripeness_stage is RipenessStage.RIPE),
                yield_low_g=float(sum(r.weight_low_g or 0.0 for r in items)),
                yield_high_g=float(sum(r.weight_high_g or 0.0 for r in items)),
                needs_review_count=sum(1 for r in items if r.needs_review),
            )
        self.layer_summaries = summaries
        return summaries

    def save_json(self, path: Union[str, Path]) -> Path:
        """导出报告到 JSON 文件（使用 pathlib，Windows / Linux 通用），返回实际路径。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "InspectionReport":
        """从 JSON 文件载入报告，载入时同样执行完整字段校验。"""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
