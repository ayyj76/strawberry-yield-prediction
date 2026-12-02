"""异常复核（漏检 / 误检 / 高遮挡）自动标定与农艺员复核队列。

设计原则
--------
* **只标记、不删除**：异常样本一律保留在清单中，只回填
  ``needs_review`` 与 ``review_reasons``，保证检测结果可追溯、可复盘；
* **可解释**：每条规则对应一个标准原因编码（``low_seg_conf`` /
  ``high_occlusion`` / ``weight_out_of_range`` / ``unstable_track`` /
  ``mid_screen_track_drop`` / ``frequent_track_loss``）；
* **零额外重依赖**：仅 NumPy + OpenCV + 标准库，帧级检测全部是轻量算子；
* **可消融**：所有阈值来自 ``configs/pipeline.yaml`` 的 ``review`` 段。

三层规则
--------
1. **果级（FP / 低可靠度）**：轨迹平均分割置信度、最佳帧遮挡、估重中值是否
   落在草莓物理合理区间、命中帧数是否刚踩 ``min_hits`` 边缘；
2. **轨迹级（疑似 FN）**：直接消费 Step 4 预留的
   ``tracker.get_track_diagnostics()`` —— 画面中央非边缘突然中断
   （``ended_mid_screen``）、追踪期间反复丢帧（``max_missed_streak``）；
3. **帧级（疑似漏检 / 画质失效）**：拉普拉斯方差过低（运动模糊）、强过曝
   像素占比超标、以及**掩码之外出现较大面积高饱和红色连通块**——这是
   密集遮挡区漏检成熟草莓最直观的物理证据，输出外接框供人工复核。

Step 6 新增；Step 1 的 ``BaseAnomalyDetector`` 抽象签名保持向后兼容
（新增参数全部带默认值）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.perception.mask_utils import resolve_foreground
from src.schemas import FrameDetection, FruitRecord, InstanceMask
from src.video_io import write_image

__all__ = [
    "BaseAnomalyDetector",
    "FrameAnomaly",
    "RuleBasedAnomalyDetector",
    "load_review_config",
]

# 原因编码（写入 FruitRecord.review_reasons，顺序即输出顺序，保证可复现）
REASON_LOW_SEG_CONF = "low_seg_conf"
REASON_HIGH_OCCLUSION = "high_occlusion"
REASON_WEIGHT_OUT_OF_RANGE = "weight_out_of_range"
REASON_UNSTABLE_TRACK = "unstable_track"
REASON_MID_SCREEN_DROP = "mid_screen_track_drop"
REASON_FREQUENT_TRACK_LOSS = "frequent_track_loss"

# 帧级异常类型
ANOMALY_BLUR = "blur"
ANOMALY_GLARE = "glare"
ANOMALY_SUSPECTED_MISS = "suspected_miss"

_REASON_ORDER: Tuple[str, ...] = (
    REASON_LOW_SEG_CONF,
    REASON_HIGH_OCCLUSION,
    REASON_WEIGHT_OUT_OF_RANGE,
    REASON_UNSTABLE_TRACK,
    REASON_MID_SCREEN_DROP,
    REASON_FREQUENT_TRACK_LOSS,
)

_DEFAULTS: Dict[str, Any] = {
    "min_mean_seg_conf": 0.45,
    "max_occlusion_ratio": 0.45,
    "min_weight_g": 3.0,
    "max_weight_g": 65.0,
    "min_stable_hits": 4,
    "flag_mid_screen_drop": True,
    "max_missed_streak_warn": 3,
    "enable_frame_anomaly": True,
    "blur_laplacian_min": 45.0,
    "frame_glare_ratio_max": 0.25,
    "glare_v_min": 235,
    "glare_s_max": 45,
    "unsegmented_red_min_area_px": 180,
    "unsegmented_red_h_low": 12,
    "unsegmented_red_h_high": 165,
    "unsegmented_red_s_min": 60,
    "unsegmented_red_v_min": 40,
    "unsegmented_red_exclude_dilate_px": 3,
    "review_card_padding_px": 12,
    "max_frame_anomalies": 500,
    "max_review_cards": 200,
    "enable_false_positive_check": True,
    "enable_missing_detection_check": True,
}

_KNOWN_KEYS = tuple(_DEFAULTS) + ("reason_labels",)


# --------------------------------------------------------------------------- #
# 配置与工具
# --------------------------------------------------------------------------- #
def load_review_config(
    config_path: Union[str, Path] = "configs/pipeline.yaml",
) -> Dict[str, Any]:
    """读取全局配置（复用主调度器的路径回退逻辑，便于脚本单独使用）。"""
    from src.pipeline import StrawberryYieldPipeline  # 延迟导入避免循环依赖

    return StrawberryYieldPipeline.load_config(config_path)


def _split_review_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """从全局配置中取出 ``review`` 段；也接受「直接传入 review 段」的写法。"""
    if not config:
        return {}
    section = config.get("review")
    if isinstance(section, Mapping):
        return dict(section)
    if any(key in config for key in _KNOWN_KEYS):
        return dict(config)
    return {}


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(value, (int, float)):
        return bool(value)
    return bool(default)


# --------------------------------------------------------------------------- #
# 帧级异常结构
# --------------------------------------------------------------------------- #
@dataclass
class FrameAnomaly:
    """单帧级别的异常记录（画质失效或疑似漏检），供复核队列与标框图使用。

    字段
    ----
    frame_idx: 异常发生的帧序号。
    anomaly_type: ``blur`` / ``glare`` / ``suspected_miss``。
    bbox_xyxy: 可疑区域外接框（``suspected_miss`` 必有；整帧级异常为 ``None``）。
    score: 异常强度 0.0~1.0（越大越可疑），仅用于排序与展示。
    reason: 人类可读的原因说明（含关键量化指标）。
    area_px: 可疑连通块像素面积（整帧级异常为 0）。
    """

    frame_idx: int
    anomaly_type: str
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
    score: float = 0.0
    reason: str = ""
    area_px: float = 0.0

    def __post_init__(self) -> None:
        if int(self.frame_idx) < 0:
            raise ValueError(f"frame_idx 必须 >= 0，实际为 {self.frame_idx!r}")
        if not isinstance(self.anomaly_type, str) or not self.anomaly_type:
            raise ValueError("anomaly_type 必须是非空字符串")
        if self.bbox_xyxy is not None:
            if len(self.bbox_xyxy) != 4:
                raise ValueError("bbox_xyxy 必须是 (x1, y1, x2, y2)")
            x1, y1, x2, y2 = (float(v) for v in self.bbox_xyxy)
            if x2 < x1 or y2 < y1:
                raise ValueError("bbox_xyxy 必须满足 x2 >= x1 且 y2 >= y1")
            self.bbox_xyxy = (x1, y1, x2, y2)
        self.score = float(min(1.0, max(0.0, float(self.score))))
        self.area_px = max(0.0, float(self.area_px))

    def to_dict(self) -> Dict[str, Any]:
        """导出为纯 Python 字典（可直接 JSON 序列化）。"""
        return {
            "frame_idx": int(self.frame_idx),
            "anomaly_type": self.anomaly_type,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy is not None else None,
            "score": round(float(self.score), 6),
            "reason": self.reason,
            "area_px": round(float(self.area_px), 3),
        }


# --------------------------------------------------------------------------- #
# 抽象基类（Step 1 契约，Step 6 扩展默认参数）
# --------------------------------------------------------------------------- #
class BaseAnomalyDetector(ABC):
    """异常复核器抽象基类（横切模块，作用于标准化果实状态清单）。

    职责边界
    --------
    * 自动标记**疑似漏检**（高遮挡区域、轨迹突然消失）、**疑似误检**
      （低分割置信、轨迹过短、面积异常）与**高遮挡**样本；
    * 仅回填 ``FruitRecord.needs_review`` 与 ``FruitRecord.review_reasons``，
      不删除、不修改任何检测结果，保证清单可追溯；
    * 原因标签取值遵循 ``review.reason_labels`` 配置。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本（含 ``review`` 段各阈值与原因标签）。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def detect(
        self,
        records: Sequence[FruitRecord],
        detections: Optional[Sequence[FrameDetection]] = None,
        track_lengths: Optional[Mapping[int, int]] = None,
        track_diagnostics: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> List[FruitRecord]:
        """扫描清单并回填复核标记，返回新的 ``FruitRecord`` 列表。

        参数
        ----
        records: 已完成估重的标准化果实状态清单。
        detections: 原始逐帧感知结果，缺省时仅靠清单字段判定。
        track_lengths: ``track_id -> 观测帧数``，用于识别不稳定短轨迹。
        track_diagnostics: Step 4 ``tracker.get_track_diagnostics()`` 的只读副本，
            提供 ``mean_seg_conf`` / ``ended_mid_screen`` / ``max_missed_streak``。

        返回
        ----
        List[FruitRecord]: 与输入等长、顺序一致；异常样本
        ``needs_review=True`` 且 ``review_reasons`` 非空。
        """
        raise NotImplementedError("Step 6 实现：漏检 / 误检 / 高遮挡判定与标记")

    @abstractmethod
    def summarize(self, records: Sequence[FruitRecord]) -> Mapping[str, int]:
        """按原因标签统计需复核样本数量，供巡检报告附注使用。

        返回
        ----
        Mapping[str, int]: ``{原因标签: 数量}``，另含 ``"total"`` 合计项。
        """
        raise NotImplementedError("Step 6 实现：复核项分类汇总")


# --------------------------------------------------------------------------- #
# 规则实现
# --------------------------------------------------------------------------- #
class RuleBasedAnomalyDetector(BaseAnomalyDetector):
    """基于可解释阈值的规则复核器（果级 + 轨迹级 + 帧级）。"""

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(config)
        section = _split_review_config(config)

        def get(key: str) -> Any:
            if key in section:
                return section[key]
            # 兼容 Step 1 旧字段名
            legacy = {
                "min_mean_seg_conf": "low_conf_threshold",
                "max_occlusion_ratio": "high_occlusion_threshold",
                "min_stable_hits": "min_track_hits",
            }
            old = legacy.get(key)
            if old and old in section:
                return section[old]
            return _DEFAULTS[key]

        self.min_mean_seg_conf = _as_float(get("min_mean_seg_conf"), 0.45)
        self.max_occlusion_ratio = _as_float(get("max_occlusion_ratio"), 0.45)
        self.min_weight_g = _as_float(get("min_weight_g"), 3.0)
        self.max_weight_g = _as_float(get("max_weight_g"), 65.0)
        self.min_stable_hits = _as_int(get("min_stable_hits"), 4)
        self.flag_mid_screen_drop = _as_bool(get("flag_mid_screen_drop"), True)
        self.max_missed_streak_warn = _as_int(get("max_missed_streak_warn"), 3)

        self.enable_frame_anomaly = _as_bool(get("enable_frame_anomaly"), True)
        self.blur_laplacian_min = max(1e-6, _as_float(get("blur_laplacian_min"), 45.0))
        self.frame_glare_ratio_max = _as_float(get("frame_glare_ratio_max"), 0.25)
        self.glare_v_min = _as_int(get("glare_v_min"), 235)
        self.glare_s_max = _as_int(get("glare_s_max"), 45)
        self.unsegmented_red_min_area_px = _as_float(
            get("unsegmented_red_min_area_px"), 180.0
        )
        self.red_h_low = _as_int(get("unsegmented_red_h_low"), 12)
        self.red_h_high = _as_int(get("unsegmented_red_h_high"), 165)
        self.red_s_min = _as_int(get("unsegmented_red_s_min"), 60)
        self.red_v_min = _as_int(get("unsegmented_red_v_min"), 40)
        self.exclude_dilate_px = _as_int(get("unsegmented_red_exclude_dilate_px"), 3)

        self.review_card_padding_px = _as_int(get("review_card_padding_px"), 12)
        self.max_frame_anomalies = _as_int(get("max_frame_anomalies"), 500)
        self.max_review_cards = _as_int(get("max_review_cards"), 200)
        self.enable_false_positive_check = _as_bool(
            get("enable_false_positive_check"), True
        )
        self.enable_missing_detection_check = _as_bool(
            get("enable_missing_detection_check"), True
        )
        self.reason_labels = list(
            section.get("reason_labels") or list(_REASON_ORDER)
        )

        # 分支 2 的掩码二值化阈值（保持全链路同口径）
        ripeness = (self.config.get("perception") or {}).get("ripeness") or {}
        self.mask_binary_threshold = _as_float(
            (self.config.get("perception") or {})
            .get("segmentation", {})
            .get("mask_binary_threshold"),
            0.5,
        )
        # 红色判据若未显式配置，复用分支 2 的 HSV 红区间
        if "unsegmented_red_h_low" not in section and "hsv_red_h_low" in ripeness:
            self.red_h_low = _as_int(ripeness.get("hsv_red_h_low"), self.red_h_low)
        if "unsegmented_red_h_high" not in section and "hsv_red_h_high" in ripeness:
            self.red_h_high = _as_int(ripeness.get("hsv_red_h_high"), self.red_h_high)

        self.last_flags: Dict[int, List[str]] = {}
        self.last_frame_anomalies: List[FrameAnomaly] = []

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    @staticmethod
    def _weight_mid(record: FruitRecord) -> Optional[float]:
        """取单果估重区间中值；未估重（上游清单）时返回 ``None``。"""
        if record.weight_low_g is None or record.weight_high_g is None:
            return None
        return 0.5 * (float(record.weight_low_g) + float(record.weight_high_g))

    @staticmethod
    def _mean_conf_from_detections(
        record: FruitRecord,
        detections: Optional[Sequence[FrameDetection]],
    ) -> Optional[float]:
        """无诊断元数据时，用最佳帧里面积最接近的检测框近似该果置信度。"""
        if not detections:
            return None
        best: Optional[FrameDetection] = None
        best_delta = float("inf")
        for item in detections:
            if int(item.frame_idx) != int(record.best_frame_idx):
                continue
            delta = abs(float(item.pixel_area) - float(record.pixel_area))
            if delta < best_delta:
                best_delta, best = delta, item
        return float(best.seg_conf) if best is not None else None

    # ------------------------------------------------------------------ #
    # 果级 / 轨迹级规则
    # ------------------------------------------------------------------ #
    def detect(
        self,
        records: Sequence[FruitRecord],
        detections: Optional[Sequence[FrameDetection]] = None,
        track_lengths: Optional[Mapping[int, int]] = None,
        track_diagnostics: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> List[FruitRecord]:
        """逐果评估 FP / FN 规则，返回**新的**清单（不原地修改输入）。"""
        items = list(records or [])
        diagnostics: Dict[int, Mapping[str, Any]] = {}
        for entry in track_diagnostics or []:
            try:
                diagnostics[int(entry["track_id"])] = entry
            except (KeyError, TypeError, ValueError):
                continue
        lengths: Dict[int, int] = {}
        for key, value in dict(track_lengths or {}).items():
            try:
                lengths[int(key)] = int(value)
            except (TypeError, ValueError):
                continue

        flags: Dict[int, List[str]] = {}
        for record in items:
            diag = diagnostics.get(int(record.track_id), {})
            reasons: List[str] = []

            if self.enable_false_positive_check:
                mean_conf = diag.get("mean_seg_conf")
                if mean_conf is None:
                    mean_conf = self._mean_conf_from_detections(record, detections)
                if mean_conf is not None and float(mean_conf) < self.min_mean_seg_conf:
                    reasons.append(REASON_LOW_SEG_CONF)

                if float(record.occlusion_ratio) > self.max_occlusion_ratio:
                    reasons.append(REASON_HIGH_OCCLUSION)

                mid = self._weight_mid(record)
                if mid is not None and not (
                    self.min_weight_g <= mid <= self.max_weight_g
                ):
                    reasons.append(REASON_WEIGHT_OUT_OF_RANGE)

                hits = diag.get("hit_count", lengths.get(int(record.track_id)))
                if hits is not None and int(hits) < self.min_stable_hits:
                    reasons.append(REASON_UNSTABLE_TRACK)

            if self.enable_missing_detection_check:
                if self.flag_mid_screen_drop and bool(
                    diag.get("ended_mid_screen", False)
                ):
                    reasons.append(REASON_MID_SCREEN_DROP)
                if int(diag.get("max_missed_streak", 0) or 0) >= self.max_missed_streak_warn:
                    reasons.append(REASON_FREQUENT_TRACK_LOSS)

            # 去重并按固定顺序输出，保证同一输入结果可复现
            if reasons:
                unique = [r for r in _REASON_ORDER if r in set(reasons)]
                flags[int(record.track_id)] = unique

        self.last_flags = flags
        result: List[FruitRecord] = []
        for record in items:
            reasons = flags.get(int(record.track_id))
            if reasons:
                result.append(
                    replace(
                        record,
                        needs_review=True,
                        review_reasons=list(reasons),
                    )
                )
            else:
                result.append(replace(record, needs_review=False, review_reasons=[]))
        return result

    def summarize(self, records: Sequence[FruitRecord]) -> Mapping[str, int]:
        """按原因标签统计需复核样本数量（``total`` 为需复核果数）。"""
        counts: Dict[str, int] = {}
        total = 0
        for record in records or []:
            if not record.needs_review:
                continue
            total += 1
            for reason in record.review_reasons:
                counts[reason] = counts.get(reason, 0) + 1
        summary = {reason: counts[reason] for reason in _REASON_ORDER if reason in counts}
        for reason in sorted(counts):
            if reason not in summary:
                summary[reason] = counts[reason]
        summary["total"] = total
        return summary

    # ------------------------------------------------------------------ #
    # 帧级规则
    # ------------------------------------------------------------------ #
    def inspect_frame(
        self,
        frame_idx: int,
        image_bgr: np.ndarray,
        instance_masks: Optional[Sequence[InstanceMask]] = None,
    ) -> List[FrameAnomaly]:
        """检测单帧的运动模糊、大面积强反光与掩码外疑似漏检红色果簇。

        全部为轻量 OpenCV 算子，无额外依赖；单帧耗时与分辨率线性相关。
        """
        if not self.enable_frame_anomaly:
            return []
        import cv2  # lazy import

        frame = np.asarray(image_bgr)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3 or frame.shape[2] < 3:
            return []
        h, w = int(frame.shape[0]), int(frame.shape[1])
        if h == 0 or w == 0:
            return []

        anomalies: List[FrameAnomaly] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # --- 1) 运动模糊 ---
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < self.blur_laplacian_min:
            anomalies.append(
                FrameAnomaly(
                    frame_idx=int(frame_idx),
                    anomaly_type=ANOMALY_BLUR,
                    bbox_xyxy=None,
                    score=1.0 - lap_var / self.blur_laplacian_min,
                    reason=(
                        f"laplacian_var={lap_var:.2f} < {self.blur_laplacian_min:.2f}"
                        "（疑似巡检运动模糊 / 失焦）"
                    ),
                )
            )

        # --- 2) 大面积强过曝反光 ---
        saturation = hsv[..., 1]
        value = hsv[..., 2]
        glare = (value >= self.glare_v_min) & (saturation <= self.glare_s_max)
        glare_ratio = float(np.count_nonzero(glare)) / float(h * w)
        if glare_ratio > self.frame_glare_ratio_max:
            anomalies.append(
                FrameAnomaly(
                    frame_idx=int(frame_idx),
                    anomaly_type=ANOMALY_GLARE,
                    bbox_xyxy=None,
                    score=glare_ratio,
                    reason=(
                        f"glare_ratio={glare_ratio:.3f} > "
                        f"{self.frame_glare_ratio_max:.3f}（画面反光过曝）"
                    ),
                )
            )

        # --- 3) 掩码外疑似漏检成熟草莓 ---
        if self.unsegmented_red_min_area_px > 0:
            anomalies.extend(
                self._detect_unsegmented_red(
                    frame_idx, hsv, instance_masks, (h, w), cv2
                )
            )

        self.last_frame_anomalies = anomalies
        return anomalies

    def _detect_unsegmented_red(
        self,
        frame_idx: int,
        hsv: np.ndarray,
        instance_masks: Optional[Sequence[InstanceMask]],
        shape: Tuple[int, int],
        cv2: Any,
    ) -> List[FrameAnomaly]:
        """在「已分割掩码之外」寻找高饱和红色连通块，作为疑似漏检证据。"""
        h, w = shape
        hue = hsv[..., 0]
        saturation = hsv[..., 1]
        value = hsv[..., 2]
        red = (
            ((hue <= self.red_h_low) | (hue >= self.red_h_high))
            & (saturation >= self.red_s_min)
            & (value >= self.red_v_min)
        )
        if not np.any(red):
            return []

        covered = np.zeros((h, w), dtype=np.uint8)
        for mask in instance_masks or []:
            try:
                fg, _ = resolve_foreground(mask, (h, w), self.mask_binary_threshold)
            except (TypeError, ValueError):
                continue
            covered |= fg.astype(np.uint8)
        if covered.any() and self.exclude_dilate_px > 0:
            k = 2 * int(self.exclude_dilate_px) + 1
            covered = cv2.dilate(covered, np.ones((k, k), dtype=np.uint8))

        candidate = (red & (covered == 0)).astype(np.uint8)
        if not candidate.any():
            return []

        num, _, stats, _ = cv2.connectedComponentsWithStats(
            candidate, connectivity=8
        )
        found: List[FrameAnomaly] = []
        for label in range(1, int(num)):
            x, y, bw, bh, area = (
                int(stats[label, 0]),
                int(stats[label, 1]),
                int(stats[label, 2]),
                int(stats[label, 3]),
                int(stats[label, 4]),
            )
            if area < self.unsegmented_red_min_area_px:
                continue
            # 只保留紧凑团块（排除红色管线 / 边缘细条）
            extent = area / float(max(1, bw * bh))
            if extent < 0.25:
                continue
            found.append(
                FrameAnomaly(
                    frame_idx=int(frame_idx),
                    anomaly_type=ANOMALY_SUSPECTED_MISS,
                    bbox_xyxy=(
                        float(x),
                        float(y),
                        float(x + bw - 1),
                        float(y + bh - 1),
                    ),
                    score=min(
                        1.0, area / max(1.0, 3.0 * self.unsegmented_red_min_area_px)
                    ),
                    reason=(
                        f"unsegmented_red_area={area}px, extent={extent:.2f}"
                        "（掩码外红色果簇，疑似密集遮挡漏检）"
                    ),
                    area_px=float(area),
                )
            )
        # 面积从大到小，便于人工优先处理最可疑的大团块
        found.sort(key=lambda item: (-item.area_px, item.frame_idx))
        return found

    # ------------------------------------------------------------------ #
    # 复核队列汇总
    # ------------------------------------------------------------------ #
    def build_review_summary(
        self,
        records: Sequence[FruitRecord],
        frame_anomalies: Optional[Sequence[FrameAnomaly]] = None,
        track_diagnostics: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """生成标准化复核清单（含总果数、复核占比、原因分布、帧级漏检列表）。"""
        items = list(records or [])
        anomalies = list(frame_anomalies or [])
        total = len(items)
        review = [r for r in items if r.needs_review]

        reason_counts: Dict[str, int] = {}
        for record in review:
            for reason in record.review_reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        ordered_reasons = {
            reason: reason_counts[reason]
            for reason in _REASON_ORDER
            if reason in reason_counts
        }
        for reason in sorted(reason_counts):
            ordered_reasons.setdefault(reason, reason_counts[reason])

        layer_distribution: Dict[str, Dict[str, int]] = {}
        for layer in sorted({r.layer_id for r in items}):
            layer_items = [r for r in items if r.layer_id == layer]
            layer_distribution[layer] = {
                "fruit_count": len(layer_items),
                "needs_review_count": sum(1 for r in layer_items if r.needs_review),
            }

        anomaly_distribution: Dict[str, int] = {}
        for anomaly in anomalies:
            anomaly_distribution[anomaly.anomaly_type] = (
                anomaly_distribution.get(anomaly.anomaly_type, 0) + 1
            )
        miss_frames = sorted(
            {int(a.frame_idx) for a in anomalies if a.anomaly_type == ANOMALY_SUSPECTED_MISS}
        )

        cleared = total - len(review)
        return {
            "total_fruits": total,
            "needs_review_count": len(review),
            "review_ratio": round(len(review) / total, 6) if total else 0.0,
            "auto_cleared_count": cleared,
            "auto_clear_ratio": round(cleared / total, 6) if total else 1.0,
            "reason_distribution": ordered_reasons,
            "layer_distribution": layer_distribution,
            "review_track_ids": [int(r.track_id) for r in review],
            "frame_anomaly_count": len(anomalies),
            "frame_anomaly_distribution": anomaly_distribution,
            "suspected_miss_frames": miss_frames,
            "frame_anomalies": [a.to_dict() for a in anomalies],
            "diagnostics_available": bool(track_diagnostics),
        }

    # ------------------------------------------------------------------ #
    # 复核卡片
    # ------------------------------------------------------------------ #
    def save_review_cards(
        self,
        records: Sequence[FruitRecord],
        frame_lookup: Mapping[int, np.ndarray],
        output_dir: Union[str, Path],
        frame_anomalies: Optional[Sequence[FrameAnomaly]] = None,
        bbox_lookup: Optional[Mapping[int, Tuple[float, float, float, float]]] = None,
    ) -> Dict[str, List[Path]]:
        """把需复核的果实与帧级异常裁成带标注的小图，供农艺员逐张确认。

        参数
        ----
        records: 已回填 ``needs_review`` 的清单。
        frame_lookup: ``frame_idx -> BGR 帧``（主调度器只保留关键帧以控内存）。
        output_dir: 输出根目录，卡片写入 ``review_cards/`` 子目录。
        frame_anomalies: 帧级异常列表（可选）。
        bbox_lookup: ``track_id -> bbox``，缺省时使用整帧裁图。

        返回
        ----
        ``{"fruits": [...], "frames": [...]}`` 路径字典；无可用帧时为空列表。
        """
        out_dir = Path(output_dir)
        cards_dir = out_dir / "review_cards"
        saved: Dict[str, List[Path]] = {"fruits": [], "frames": []}
        if not frame_lookup:
            return saved

        cards_dir.mkdir(parents=True, exist_ok=True)
        bboxes = dict(bbox_lookup or {})

        count = 0
        for record in records or []:
            if not record.needs_review or count >= self.max_review_cards:
                continue
            frame = frame_lookup.get(int(record.best_frame_idx))
            if frame is None:
                continue
            bbox = bboxes.get(int(record.track_id))
            card = self._make_card(
                frame,
                bbox,
                title=(
                    f"ID {record.track_id} {record.ripeness_stage.value} "
                    f"score={record.ripeness_score:.2f} occ={record.occlusion_ratio:.2f}"
                ),
                subtitle=", ".join(record.review_reasons),
            )
            path = cards_dir / (
                f"fruit_track_{int(record.track_id):04d}"
                f"_f{int(record.best_frame_idx):06d}.jpg"
            )
            saved["fruits"].append(write_image(path, card))
            count += 1

        count = 0
        for anomaly in frame_anomalies or []:
            if count >= self.max_review_cards:
                break
            frame = frame_lookup.get(int(anomaly.frame_idx))
            if frame is None:
                continue
            card = self._make_card(
                frame,
                anomaly.bbox_xyxy,
                title=f"frame {anomaly.frame_idx} {anomaly.anomaly_type}",
                subtitle=f"score={anomaly.score:.2f} {anomaly.reason}",
            )
            path = cards_dir / (
                f"frame_{int(anomaly.frame_idx):06d}_{anomaly.anomaly_type}.jpg"
            )
            saved["frames"].append(write_image(path, card))
            count += 1

        return saved

    @staticmethod
    def _ascii_text(text: str) -> str:
        """OpenCV Hershey 字体不含中文字形，绘制前过滤非 ASCII 字符。

        JSON（``review_queue.json`` / ``FrameAnomaly.reason``）保留完整中文说明，
        只有写进图片的标题/副标题走这里，避免出现一串 ``?``。
        """
        cleaned = "".join(ch if ord(ch) < 128 else " " for ch in str(text))
        return " ".join(cleaned.split())

    def _make_card(
        self,
        frame: np.ndarray,
        bbox: Optional[Sequence[float]],
        *,
        title: str,
        subtitle: str,
    ) -> np.ndarray:
        """裁出局部区域并叠加标注（含完整帧指针，避免只看局部丢失上下文）。"""
        import cv2  # lazy import

        image = np.asarray(frame)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        pad = max(0, int(self.review_card_padding_px))
        title = self._ascii_text(title)
        subtitle = self._ascii_text(subtitle)[:90]

        if bbox is not None and len(bbox) == 4:
            x1 = int(max(0, np.floor(float(bbox[0]))) - pad)
            y1 = int(max(0, np.floor(float(bbox[1]))) - pad)
            x2 = int(min(w - 1, np.ceil(float(bbox[2]))) + pad)
            y2 = int(min(h - 1, np.ceil(float(bbox[3]))) + pad)
            if x2 <= x1 or y2 <= y1:
                x1, y1, x2, y2 = 0, 0, w - 1, h - 1
        else:
            x1, y1, x2, y2 = 0, 0, w - 1, h - 1

        card = image[y1:y2 + 1, x1:x2 + 1].copy()
        if card.size == 0:
            card = image.copy()
            x1, y1 = 0, 0
        if bbox is not None and len(bbox) == 4:
            bx1 = int(float(bbox[0])) - x1
            by1 = int(float(bbox[1])) - y1
            bx2 = int(float(bbox[2])) - x1
            by2 = int(float(bbox[3])) - y1
            cv2.rectangle(card, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

        # 尺寸过小的卡片放大到便于查看的尺寸
        min_side = 180
        scale = max(1.0, min_side / max(1, min(card.shape[0], card.shape[1])))
        if scale > 1.0:
            card = cv2.resize(
                card,
                (int(card.shape[1] * scale), int(card.shape[0] * scale)),
                interpolation=cv2.INTER_NEAREST,
            )

        # 顶部信息条（宽度按文字实际尺寸扩展，避免长原因被裁切）
        bar_h = 42
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_size = cv2.getTextSize(title, font, 0.45, 1)[0][0]
        subtitle_size = cv2.getTextSize(subtitle[:80], font, 0.37, 1)[0][0]
        canvas_w = min(1000, max(card.shape[1], title_size + 14, subtitle_size + 14))
        canvas = np.zeros((card.shape[0] + bar_h, canvas_w, 3), dtype=np.uint8)
        canvas[:] = (32, 32, 32)
        # 缩略图居中摆放，左右留白对称，看起来像「带说明的取景框」
        offset_x = max(0, (canvas_w - card.shape[1]) // 2)
        canvas[bar_h:bar_h + card.shape[0], offset_x:offset_x + card.shape[1]] = card
        cv2.rectangle(
            canvas,
            (offset_x, bar_h),
            (offset_x + card.shape[1] - 1, bar_h + card.shape[0] - 1),
            (110, 110, 110),
            1,
        )
        cv2.putText(
            canvas, title, (6, 17),
            font, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, subtitle[:80], (6, 34),
            font, 0.37, (0, 220, 255), 1, cv2.LINE_AA,
        )
        return canvas
