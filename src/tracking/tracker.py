"""跨帧追踪、相机运动补偿去重与最佳观测帧筛选（Step 4）。

路线 A 上游的最后一段：把逐帧的 ``List[FrameDetection]`` 聚合为唯一草莓的
**标准化果实状态清单** ``List[FruitRecord]``，也是上下游唯一的解耦接口。

数据流
------
    frames[k] + FrameDetection(k, ...)
        │
        ├─ 相机运动补偿 CMC：goodFeaturesToTrack + calcOpticalFlowPyrLK
        │   + 中位光流预筛 + estimateAffinePartial2D(RANSAC) -> 2x3 仿射
        │   把上一条活跃轨迹的预测 bbox 前向投影到当前帧，抵消巡检平移
        ├─ 两阶段关联：高置信检测先匹配，低置信检测再「挽救」被遮挡活跃轨迹
        ├─ 生命周期：TENTATIVE / CONFIRMED / LOST / CLOSED
        │   （min_hits 过滤幽灵，max_age 容忍叶片短暂遮挡）
        ├─ 最佳观测帧：Top-K 质量分取中位数聚合，禁止全周期平均
        └─ 空间归属：layer_y_splits -> L1/L2/L3，zone_frame_span -> Z01/Z02...
        │
        └─> List[FruitRecord]（weight_* / needs_review 留空，交下游回填）

设计约束
--------
* ``BaseTracker`` 的四个抽象方法签名**原样保留**，实现类严格兼容 Step 1 契约；
* 只依赖 ``numpy`` / ``opencv-python`` / 标准库；最小代价分配**内置纯 NumPy
  匈牙利实现**，``scipy`` 仅作为可选加速（延迟导入、缺失自动回退），零额外依赖；
* 未传图像帧、纹理特征不足、RANSAC 不可靠或 ``enable_cmc=False`` 时退化为
  单位矩阵，绝不让 CMC 成为运行的前置条件；
* 不加载任何权重、不联网、不读取外部视频；全部逻辑可在内存合成帧上离线测试；
* ``get_track_diagnostics()`` 提供只读生命周期元数据，供 Step 6 异常复核直接消费，
  无需回头修改追踪器。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # OpenCV 用于 CMC 光流与仿射估计；缺失时给出可操作提示
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "跨帧追踪的相机运动补偿需要 opencv-python："
        "`py -3.10 -m pip install opencv-python`"
    ) from exc

from src.schemas import FrameDetection, FruitRecord, RipenessStage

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

# src/tracking/tracker.py -> 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_tracking_config(
    config_path: Union[str, Path] = "configs/pipeline.yaml",
) -> Dict[str, Any]:
    """读取全局 YAML 配置（延迟导入 PyYAML，路径使用 pathlib，跨平台通用）。

    追踪层刻意不 import ``src.perception``，保持上游各阶段之间零耦合。
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "读取 pipeline.yaml 需要 PyYAML：`py -3.10 -m pip install PyYAML`"
        ) from exc
    path = Path(config_path)
    if not path.is_absolute() and not path.is_file():
        path = _PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"未找到配置文件：{config_path}（解析为 {path}）")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射结构：{path}")
    return data


# --------------------------------------------------------------------------- #
# 通用几何 / 分配工具（纯函数，独立可测）
# --------------------------------------------------------------------------- #
def compute_iou(
    a: Sequence[float],
    b: Sequence[float],
) -> float:
    """计算两个 ``(x1, y1, x2, y2)`` 边界框的连续坐标 IoU（无 +1 偏移）。"""
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def transform_bbox(
    bbox_xyxy: Sequence[float],
    affine: np.ndarray,
) -> Tuple[float, float, float, float]:
    """用 ``2x3`` 仿射矩阵把 bbox 四角前向投影，返回投影后的外接矩形。

    用于把 ``prev`` 帧的轨迹预测框变换到 ``curr`` 帧坐标系，再做 IoU 关联。
    """
    m = np.asarray(affine, dtype=float).reshape(2, 3)
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    corners = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float
    )
    projected = corners @ m[:, :2].T + m[:, 2]
    return (
        float(projected[:, 0].min()),
        float(projected[:, 1].min()),
        float(projected[:, 0].max()),
        float(projected[:, 1].max()),
    )


def hungarian_min_cost(cost: np.ndarray) -> List[Tuple[int, int]]:
    """纯 NumPy / Python 的矩形最小代价分配（Kuhn–Munkres，O(N^3)）。

    不需 ``scipy``：把 ``(n, m)`` 代价矩阵补成 ``N x N`` 方阵，填充值取
    ``max(cost) + 1``，再用对偶势的经典匈牙利算法求最小权完美匹配。
    """
    arr = np.asarray(cost, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return []
    n, m = arr.shape
    size = max(n, m)
    pad = float(np.max(arr)) + 1.0
    a = np.full((size, size), pad, dtype=float)
    a[:n, :m] = arr

    inf = float("inf")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = inf, 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [
        (p[j] - 1, j - 1)
        for j in range(1, size + 1)
        if 0 < p[j] <= n and j <= m
    ]


def min_cost_matches(
    cost: np.ndarray,
    cost_threshold: float,
    *,
    prefer_scipy: bool = True,
) -> List[Tuple[int, int]]:
    """在 ``cost <= cost_threshold`` 的约束下求最小代价一对一匹配。

    ``prefer_scipy=True`` 时**延迟尝试** ``scipy.optimize.linear_sum_assignment``；
    未安装 scipy 或 ``prefer_scipy=False`` 时回退到 :func:`hungarian_min_cost`，
    保证零额外依赖。超过阈值的候选在求解前被置为极大代价，事后二次过滤。
    """
    arr = np.asarray(cost, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return []
    n, m = arr.shape
    big = float(np.max(arr)) * 10.0 + 1.0
    masked = np.where(arr <= float(cost_threshold), arr, big)
    pairs: List[Tuple[int, int]]
    if prefer_scipy:
        try:
            from scipy.optimize import linear_sum_assignment  # lazy import
        except ImportError:  # pragma: no cover - 无 scipy 环境
            pairs = hungarian_min_cost(masked)
        else:
            rows, cols = linear_sum_assignment(masked)
            pairs = [(int(r), int(c)) for r, c in zip(rows, cols)]
    else:
        pairs = hungarian_min_cost(masked)
    return [
        (r, c)
        for r, c in pairs
        if 0 <= r < n and 0 <= c < m and arr[r, c] <= float(cost_threshold)
    ]


# --------------------------------------------------------------------------- #
# Step 1 抽象基类（签名原样保留，仅更新实现阶段说明）
# --------------------------------------------------------------------------- #
class BaseTracker(ABC):
    """跨帧追踪器抽象基类。

    职责边界
    --------
    * 消费逐帧 ``FrameDetection``，通过数据关联把同一颗草莓的多次观测聚合为轨迹；
    * 结合**相机运动补偿**区分「相机移动导致的重复观测」与「真实新果实」，去重计数；
    * 为每条轨迹筛选**最佳观测帧**（面积大、清晰、置信高、遮挡少），
      最终产出「标准化果实状态清单」``List[FruitRecord]``。

    重要
    ----
    本层产出的 ``FruitRecord`` 中 ``weight_low_g`` / ``weight_high_g`` 保持 ``None``，
    ``needs_review`` 保持 ``False``，分别由下游估重层与异常复核层回填。
    ``room_id`` / ``layer_id`` / ``zone_id`` 由 ``context`` 注入或按几何自动归属。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本（含 ``tracking`` 段阈值与最佳帧打分权重）。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def compensate_camera_motion(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
    ) -> np.ndarray:
        """估计相邻帧间的相机运动，返回 ``2x3`` 仿射变换（prev -> curr）。

        Step 4 采用下采样灰度稀疏光流 + RANSAC 部分仿射估计；图像缺失 /
        特征不足 / 估计不可靠时返回单位矩阵。
        """
        raise NotImplementedError("Step 4 实现：相机运动估计与帧间坐标对齐")

    @abstractmethod
    def associate(
        self,
        detections: Sequence[FrameDetection],
        frames: Sequence[np.ndarray],
    ) -> Dict[int, List[FrameDetection]]:
        """把逐帧检测关联为轨迹，返回 ``track_id -> 观测列表`` 的映射。

        关联须使用 ``compensate_camera_motion`` 的补偿结果做去重计数，
        避免相机运动引起的重复计数。返回包含全部曾关联过的轨迹（含短命轨迹），
        是否进入最终清单由 ``track()`` 按 ``min_hits`` 过滤。
        """
        raise NotImplementedError("Step 4 实现：跨帧数据关联与去重计数")

    @abstractmethod
    def select_best_frame(
        self,
        track_detections: Sequence[FrameDetection],
    ) -> FrameDetection:
        """从单条轨迹的全部观测中筛选最佳观测帧的检测结果。

        打分因素与权重取自 ``tracking.best_frame.weights``；
        选中帧的 ``frame_idx`` 写入 ``FruitRecord.best_frame_idx``。
        """
        raise NotImplementedError("Step 4 实现：最佳观测帧打分与筛选")

    @abstractmethod
    def track(
        self,
        detections: Sequence[FrameDetection],
        frames: Sequence[np.ndarray],
        context: Mapping[str, str],
    ) -> List[FruitRecord]:
        """端到端产出「标准化果实状态清单」。

        参数
        ----
        detections: 视频流全部帧的感知结果（扁平序列，按帧序排列）。
        frames: 对应的原始帧序列，用于相机运动补偿。
        context: 空间上下文；``room_id`` 可覆盖配置，``layer_id`` / ``zone_id``
                 若显式给出则作为静态覆盖（调试用），否则按几何自动归属。

        返回
        ----
        List[FruitRecord]: 每颗唯一草莓一条记录，重量与复核字段留待下游回填。
        """
        raise NotImplementedError("Step 4 实现：追踪 -> 去重 -> 最佳帧 -> 清单装配")


# --------------------------------------------------------------------------- #
# 轨迹状态与诊断结构（不属于上下游 JSON 契约）
# --------------------------------------------------------------------------- #
class TrackState(str, Enum):
    """轨迹生命周期四态。"""

    TENTATIVE = "tentative"   # 新建、命中数不足 min_hits
    CONFIRMED = "confirmed"   # 已确认为真实果实
    LOST = "lost"             # 已确认但本帧未匹配（叶片短暂遮挡）
    CLOSED = "closed"         # 超过 max_age 或短命终止，不再参与关联


@dataclass(frozen=True)
class BestFrameSummary:
    """单条轨迹的 Top-K 最佳帧聚合结果（供结算与诊断使用）。"""

    best_detection: FrameDetection
    best_frame_idx: int
    pixel_area: float
    occlusion_ratio: float
    ripeness_score: float
    ripeness_stage: RipenessStage
    top_k_frame_indices: Tuple[int, ...]
    top_k_quality_scores: Tuple[float, ...]
    all_frame_quality_scores: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典（用于 JSON 摘要 / 消融对比）。"""
        return {
            "best_frame_idx": self.best_frame_idx,
            "pixel_area": round(self.pixel_area, 4),
            "occlusion_ratio": round(self.occlusion_ratio, 6),
            "ripeness_score": round(self.ripeness_score, 6),
            "ripeness_stage": self.ripeness_stage.value,
            "top_k_frame_indices": list(self.top_k_frame_indices),
            "top_k_quality_scores": [round(v, 6) for v in self.top_k_quality_scores],
            "all_frame_quality_scores": [
                round(v, 6) for v in self.all_frame_quality_scores
            ],
        }


@dataclass(frozen=True)
class FrameTrackingResult:
    """单帧 ``update()`` 的轻量返回，供可视化脚本绘制 ID 与统计。"""

    frame_idx: int
    track_ids: Tuple[Optional[int], ...]   # 与输入 detections 一一对应
    cmc_applied: bool
    matched_high: int
    matched_low: int
    new_track_ids: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典。"""
        return {
            "frame_idx": self.frame_idx,
            "track_ids": list(self.track_ids),
            "cmc_applied": self.cmc_applied,
            "matched_high": self.matched_high,
            "matched_low": self.matched_low,
            "new_track_ids": list(self.new_track_ids),
        }


@dataclass
class _Track:
    """内部轨迹状态（不进入任何 JSON 契约）。"""

    track_id: int
    first_frame_idx: int
    predicted_bbox: Tuple[float, float, float, float]
    state: TrackState = TrackState.TENTATIVE
    hit_count: int = 0
    consecutive_hits: int = 0
    missed_count: int = 0
    max_missed_streak: int = 0
    last_frame_idx: int = 0
    last_bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_truncated: bool = False
    confirmed: bool = False
    observations: List[FrameDetection] = field(default_factory=list)

    def push(self, detection: FrameDetection, min_hits: int) -> None:
        """本帧命中：记录观测、刷新预测框与生命周期。"""
        self.observations.append(detection)
        self.hit_count += 1
        self.consecutive_hits += 1
        self.missed_count = 0
        self.last_frame_idx = int(detection.frame_idx)
        self.last_bbox_xyxy = tuple(float(v) for v in detection.bbox_xyxy)
        self.last_truncated = bool(detection.is_truncated)
        self.predicted_bbox = self.last_bbox_xyxy
        if self.hit_count >= max(1, int(min_hits)):
            self.confirmed = True
            self.state = TrackState.CONFIRMED
        else:
            self.state = TrackState.TENTATIVE

    def miss(self, max_age: int) -> None:
        """本帧未命中：累计丢失帧数，按状态决定是否关闭。"""
        self.consecutive_hits = 0
        self.missed_count += 1
        self.max_missed_streak = max(self.max_missed_streak, self.missed_count)
        if not self.confirmed:
            # 未确认的短命轨迹一次漏检即终止（幽灵过滤）
            self.state = TrackState.CLOSED
        elif self.missed_count > max(0, int(max_age)):
            self.state = TrackState.CLOSED
        else:
            self.state = TrackState.LOST

    @property
    def active(self) -> bool:
        """是否仍可参与数据关联。"""
        return self.state in (
            TrackState.TENTATIVE, TrackState.CONFIRMED, TrackState.LOST
        )

    @property
    def mean_seg_conf(self) -> float:
        """该轨迹全部观测的平均分割置信度。"""
        if not self.observations:
            return 0.0
        return float(sum(d.seg_conf for d in self.observations) / len(self.observations))


# --------------------------------------------------------------------------- #
# Step 4 具体实现
# --------------------------------------------------------------------------- #
class CmcBestFrameTracker(BaseTracker):
    """相机运动补偿 + 两阶段关联 + Top-K 最佳帧的跨帧追踪器。

    参数
    ----
    config: 全局配置字典，通常经 :meth:`from_config` 从 ``pipeline.yaml`` 载入；
            只读取 ``tracking`` 与 ``perception.ripeness`` 段。传入 ``{}`` 时
            全部使用代码内默认值，便于离线单测与消融实验。

    典型用法
    --------
    * 批量：``records = tracker.track(detections, frames, {"room_id": "R01"})``；
    * 流式：逐帧 ``result = tracker.update(dets, frame_bgr, frame_idx)``，
      结束调用 ``records = tracker.finalize(context)``；
    * 诊断：``tracker.get_track_diagnostics()`` 只读返回每条轨迹生命周期。
    """

    _IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(config)
        cfg: Mapping[str, Any] = self.config.get("tracking") or {}
        rip: Mapping[str, Any] = (
            (self.config.get("perception") or {}).get("ripeness") or {}
        )

        # --- CMC ---
        self.enable_cmc = bool(cfg.get("enable_cmc", True))
        self.cmc_downscale = float(np.clip(float(cfg.get("cmc_downscale", 0.5)), 0.05, 1.0))
        self.cmc_max_corners = max(4, int(cfg.get("cmc_max_corners", 200)))
        self.cmc_quality_level = float(cfg.get("cmc_quality_level", 0.01))
        self.cmc_min_distance = float(cfg.get("cmc_min_distance", 7))
        self.cmc_win_size = max(5, int(cfg.get("cmc_win_size", 21)))
        self.cmc_max_level = max(0, int(cfg.get("cmc_max_level", 3)))
        self.cmc_flow_residual_px = float(cfg.get("cmc_flow_residual_px", 2.5))
        self.cmc_min_points = max(4, int(cfg.get("cmc_min_points", 6)))
        self.cmc_min_inlier_ratio = float(cfg.get("cmc_min_inlier_ratio", 0.55))
        self.cmc_reproj_threshold = float(cfg.get("cmc_reproj_threshold", 2.5))
        self.cmc_max_translation_px = float(cfg.get("cmc_max_translation_px", 200.0))

        # --- 两阶段关联与生命周期 ---
        self.high_conf_thresh = float(cfg.get("high_conf_thresh", 0.5))
        self.low_conf_thresh = float(cfg.get("low_conf_thresh", 0.15))
        self.iou_match_thresh = float(np.clip(float(cfg.get("iou_match_thresh", 0.3)), 0.0, 1.0))
        self.low_conf_iou_thresh = float(
            np.clip(float(cfg.get("low_conf_iou_thresh", 0.2)), 0.0, 1.0)
        )
        self.min_hits = max(1, int(cfg.get("min_hits", 3)))
        self.max_age = max(0, int(cfg.get("max_age", 15)))

        # --- 最佳观测帧 Top-K 打分 ---
        best: Mapping[str, Any] = cfg.get("best_frame") or {}
        self.best_frame_top_k = max(1, int(best.get("top_k", 3)))
        weights: Mapping[str, Any] = best.get("weights") or {}
        self.w_not_truncated = max(0.0, float(weights.get("not_truncated", 0.35)))
        self.w_low_occlusion = max(0.0, float(weights.get("low_occlusion", 0.30)))
        self.w_center = max(0.0, float(weights.get("center", 0.15)))
        self.w_seg_conf = max(0.0, float(weights.get("seg_conf", 0.20)))
        self._quality_weight_sum = (
            self.w_not_truncated + self.w_low_occlusion
            + self.w_center + self.w_seg_conf
        )

        # --- 空间归属 ---
        self.room_id = str(cfg.get("room_id", "R01"))
        self.layer_y_splits: Tuple[float, ...] = tuple(
            float(v) for v in (cfg.get("layer_y_splits", (0.33, 0.67)))
        )
        self.zone_frame_span = max(1, int(cfg.get("zone_frame_span", 150)))
        shape = cfg.get("default_frame_shape", (480, 640))
        self.default_frame_hw: Tuple[float, float] = (
            float(shape[0]), float(shape[1])
        )
        self.mid_screen_margin = float(np.clip(float(cfg.get("mid_screen_margin", 0.10)), 0.0, 0.49))
        self.green_max = float(rip.get("green_max", 0.35))
        self.turning_max = float(rip.get("turning_max", 0.75))

        self.reset()

    # ------------------------------------------------------------------ #
    # 构造 / 状态
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
    ) -> "CmcBestFrameTracker":
        """由 ``pipeline.yaml`` 构造追踪器（只读配置，不加载任何权重）。"""
        return cls(load_tracking_config(config_path))

    def reset(self) -> None:
        """清空全部轨迹与帧间状态，使实例可复用于新视频流。"""
        self._tracks: Dict[int, _Track] = {}
        self._next_track_id = 1
        self._prev_frame: Optional[np.ndarray] = None
        self._frame_hw: Optional[Tuple[float, float]] = None
        self._last_frame_idx = -1
        self._records: List[FruitRecord] = []
        self.last_cmc_matrix: np.ndarray = self._IDENTITY.copy()
        self.cmc_applied_frames = 0
        self.cmc_estimated_frames = 0
        self.frames_processed = 0
        self._cumulative_dx = 0.0

    def set_frame_shape(self, shape: Sequence[int]) -> None:
        """显式注入帧尺寸 ``(H, W)`` / ``(H, W, C)``（无图像帧的离线序列可用）。"""
        arr = tuple(int(v) for v in shape[:2])
        if len(arr) < 2 or arr[0] <= 0 or arr[1] <= 0:
            raise ValueError(f"非法帧尺寸：{shape}")
        self._frame_hw = (float(arr[0]), float(arr[1]))

    def frame_hw(self) -> Tuple[float, float]:
        """返回当前帧 ``(H, W)``；无图像帧时回退到配置默认尺寸。"""
        return self._frame_hw or self.default_frame_hw

    # ------------------------------------------------------------------ #
    # 1. 相机运动补偿 CMC
    # ------------------------------------------------------------------ #
    @staticmethod
    def _identity() -> np.ndarray:
        """返回新的单位 ``2x3`` 仿射矩阵（避免共享可变数组）。"""
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    @staticmethod
    def _as_gray(frame: np.ndarray) -> Optional[np.ndarray]:
        """把 BGR / BGRA / 灰度帧统一为 ``(H, W)`` uint8 灰度图。"""
        if frame is None:
            return None
        arr = np.asarray(frame)
        if arr.ndim == 2:
            gray = arr
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            gray = cv2.cvtColor(np.ascontiguousarray(arr[..., :3]), cv2.COLOR_BGR2GRAY)
        else:
            return None
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(gray)

    def compensate_camera_motion(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
    ) -> np.ndarray:
        """估计 ``prev -> curr`` 的相机运动，返回原图分辨率下的 ``2x3`` 仿射矩阵。

        流水线
        ------
        1. 灰度化 + ``cmc_downscale`` 下采样（降低 8GB 边缘设备上的 CPU 开销）；
        2. ``goodFeaturesToTrack`` 取强角点，``calcOpticalFlowPyrLK`` 做稀疏跟踪；
        3. ``estimateAffinePartial2D(RANSAC)`` 在**全部**跟踪点上估计平移 + 旋转
           + 各向同性缩放（平移场景中 LK 误匹配较多，先筛中位数反而可能把正确点
           剔掉，因此必须先让 RANSAC 找出一致性最大的位移簇）；
        4. 用 RANSAC 内点 + 中位光流残差做**二次精修**，得到更干净的仿射矩阵；
        5. 平移量按下采样比例还原到原图分辨率，并通过内点比例、缩放因子与
           最大平移量三重合理性检查。

        任何一步失败（无图像 / 纹理不足 / 内点太少 / 数值异常）都返回单位矩阵，
        即「无补偿」，保证追踪流程永不因 CMC 中断。
        """
        identity = self._identity()
        if not self.enable_cmc:
            return identity
        prev_gray = self._as_gray(prev_frame)
        curr_gray = self._as_gray(curr_frame)
        if prev_gray is None or curr_gray is None or prev_gray.shape != curr_gray.shape:
            return identity

        scale = self.cmc_downscale
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        small_prev = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=interp)
        small_curr = cv2.resize(curr_gray, None, fx=scale, fy=scale, interpolation=interp)

        corners = cv2.goodFeaturesToTrack(
            small_prev,
            maxCorners=self.cmc_max_corners,
            qualityLevel=self.cmc_quality_level,
            minDistance=self.cmc_min_distance,
            blockSize=7,
        )
        if corners is None:
            return identity
        p0 = np.ascontiguousarray(corners, dtype=np.float32).reshape(-1, 1, 2)
        if len(p0) < self.cmc_min_points:
            return identity

        win = self.cmc_win_size if self.cmc_win_size % 2 == 1 else self.cmc_win_size + 1
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            small_prev,
            small_curr,
            p0,
            None,
            winSize=(win, win),
            maxLevel=self.cmc_max_level,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01
            ),
        )
        if p1 is None or status is None:
            return identity
        good = status.reshape(-1).astype(bool)
        src = np.ascontiguousarray(p0.reshape(-1, 2)[good], dtype=np.float32)
        dst = np.ascontiguousarray(p1.reshape(-1, 2)[good], dtype=np.float32)
        if len(src) < self.cmc_min_points:
            return identity

        # 先在全部跟踪点上 RANSAC：找出一致性最大的全局运动簇
        src_all = np.ascontiguousarray(src, dtype=np.float32).reshape(-1, 1, 2)
        dst_all = np.ascontiguousarray(dst, dtype=np.float32).reshape(-1, 1, 2)
        affine, inliers = cv2.estimateAffinePartial2D(
            src_all,
            dst_all,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.cmc_reproj_threshold,
            maxIters=2000,
            confidence=0.995,
        )
        if affine is None or inliers is None:
            return identity
        ratio = float(np.count_nonzero(inliers)) / max(1, len(src_all))
        if ratio < self.cmc_min_inlier_ratio:
            return identity

        # 内点 + 中位光流残差二次精修，进一步压掉残余误匹配
        mask = inliers.reshape(-1).astype(bool)
        src_ok = np.ascontiguousarray(src[mask], dtype=np.float32)
        dst_ok = np.ascontiguousarray(dst[mask], dtype=np.float32)
        if len(src_ok) >= 4:
            flow = dst_ok - src_ok
            median_flow = np.median(flow, axis=0)
            keep = np.all(
                np.abs(flow - median_flow) <= self.cmc_flow_residual_px, axis=1
            )
            src2 = np.ascontiguousarray(src_ok[keep], dtype=np.float32).reshape(-1, 1, 2)
            dst2 = np.ascontiguousarray(dst_ok[keep], dtype=np.float32).reshape(-1, 1, 2)
            if len(src2) >= 4:
                refined, refined_inliers = cv2.estimateAffinePartial2D(
                    src2,
                    dst2,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.cmc_reproj_threshold,
                    maxIters=2000,
                    confidence=0.995,
                )
                if refined is not None and refined_inliers is not None:
                    if float(np.count_nonzero(refined_inliers)) / len(src2) >= 0.6:
                        affine = refined

        matrix = np.asarray(affine, dtype=np.float64).reshape(2, 3)
        matrix[:, 2] /= scale  # 平移还原到原图分辨率
        if not np.all(np.isfinite(matrix)):
            return identity
        det = float(np.linalg.det(matrix[:, :2]))
        if not (0.5 <= det <= 2.0):
            return identity
        if (
            abs(float(matrix[0, 2])) > self.cmc_max_translation_px
            or abs(float(matrix[1, 2])) > self.cmc_max_translation_px
        ):
            return identity
        return matrix

    def _cmc_for_frame(self, frame_bgr: Optional[np.ndarray]) -> np.ndarray:
        """单帧 CMC：与上一帧比较，保存当前帧供下次使用，返回补偿矩阵。"""
        matrix = self._identity()
        if frame_bgr is not None:
            self._frame_hw = (
                float(np.asarray(frame_bgr).shape[0]),
                float(np.asarray(frame_bgr).shape[1]),
            )
            if self.enable_cmc and self._prev_frame is not None:
                self.cmc_estimated_frames += 1
                matrix = self.compensate_camera_motion(self._prev_frame, frame_bgr)
            self._prev_frame = np.asarray(frame_bgr).copy()
        else:
            # 缺帧不能推断运动，断链以免跨过空洞误估计
            self._prev_frame = None
        self.last_cmc_matrix = matrix.copy()
        if not np.allclose(matrix, self._IDENTITY):
            self.cmc_applied_frames += 1
            self._cumulative_dx += float(matrix[0, 2])
        return matrix

    # ------------------------------------------------------------------ #
    # 2. 两阶段关联
    # ------------------------------------------------------------------ #
    @staticmethod
    def _match_cost(
        tracks: Sequence[_Track],
        detections: Sequence[FrameDetection],
    ) -> np.ndarray:
        """构造 ``1 - IoU`` 代价矩阵（行=轨迹，列=检测）。"""
        cost = np.ones((len(tracks), len(detections)), dtype=float)
        for r, track in enumerate(tracks):
            for c, det in enumerate(detections):
                cost[r, c] = 1.0 - compute_iou(track.predicted_bbox, det.bbox_xyxy)
        return cost

    def _new_track(self, detection: FrameDetection) -> _Track:
        """为未匹配的高置信检测创建 TENTATIVE 轨迹并立即记一次命中。"""
        track = _Track(
            track_id=self._next_track_id,
            first_frame_idx=int(detection.frame_idx),
            predicted_bbox=tuple(float(v) for v in detection.bbox_xyxy),
        )
        self._next_track_id += 1
        track.push(detection, self.min_hits)
        self._tracks[track.track_id] = track
        return track

    def update(
        self,
        detections: Sequence[FrameDetection],
        frame_bgr: Optional[np.ndarray] = None,
        frame_idx: Optional[int] = None,
    ) -> FrameTrackingResult:
        """流式处理单帧：CMC 前向投影 -> 两阶段关联 -> 生命周期更新。

        返回 :class:`FrameTrackingResult`，其中 ``track_ids`` 与输入 ``detections``
        **顺序一一对应**（``None`` 表示被忽略的低置信 / 未匹配检测）。
        """
        dets = list(detections or [])
        fidx = int(
            frame_idx
            if frame_idx is not None
            else (dets[0].frame_idx if dets else self._last_frame_idx + 1)
        )
        matrix = self._cmc_for_frame(frame_bgr)
        cmc_applied = not np.allclose(matrix, self._IDENTITY)

        # 所有活跃轨迹的预测框随相机运动前向投影（含 LOST 轨迹，便于遮挡后重现）
        for track in self._tracks.values():
            if track.active:
                track.predicted_bbox = transform_bbox(track.predicted_bbox, matrix)

        active = [t for t in self._tracks.values() if t.active]
        high = [
            (i, d) for i, d in enumerate(dets)
            if float(d.seg_conf) >= self.high_conf_thresh
        ]
        low = [
            (i, d) for i, d in enumerate(dets)
            if self.low_conf_thresh <= float(d.seg_conf) < self.high_conf_thresh
        ]

        track_ids: List[Optional[int]] = [None] * len(dets)
        matched_track_ids: set = set()
        matched_high = 0

        # 第一阶段：高置信检测 <-> 全部活跃轨迹
        if active and high:
            cost = self._match_cost(active, [d for _, d in high])
            pairs = min_cost_matches(cost, 1.0 - self.iou_match_thresh)
            for r, c in pairs:
                track = active[r]
                orig_index, det = high[c]
                track.push(det, self.min_hits)
                track_ids[orig_index] = track.track_id
                matched_track_ids.add(track.track_id)
                matched_high += 1
        remaining_high = [(i, d) for i, d in high if track_ids[i] is None]

        # 第二阶段：低置信检测「挽救」已确认但本帧未匹配的活跃轨迹
        matched_low = 0
        if low:
            candidates = [
                t for t in active
                if t.confirmed and t.track_id not in matched_track_ids
            ]
            if candidates:
                cost = self._match_cost(candidates, [d for _, d in low])
                pairs = min_cost_matches(cost, 1.0 - self.low_conf_iou_thresh)
                for r, c in pairs:
                    track = candidates[r]
                    orig_index, det = low[c]
                    track.push(det, self.min_hits)
                    track_ids[orig_index] = track.track_id
                    matched_track_ids.add(track.track_id)
                    matched_low += 1

        # 未匹配的高置信检测 -> 新轨迹；低置信检测不单独建轨迹
        new_ids: List[int] = []
        for orig_index, det in remaining_high:
            track = self._new_track(det)
            track_ids[orig_index] = track.track_id
            new_ids.append(track.track_id)

        # 未命中的活跃轨迹累计丢失帧数
        for track in active:
            if track.track_id not in matched_track_ids and track.track_id not in new_ids:
                track.miss(self.max_age)

        self._last_frame_idx = max(self._last_frame_idx, fidx)
        self.frames_processed += 1
        return FrameTrackingResult(
            frame_idx=fidx,
            track_ids=tuple(track_ids),
            cmc_applied=cmc_applied,
            matched_high=matched_high,
            matched_low=matched_low,
            new_track_ids=tuple(new_ids),
        )

    @staticmethod
    def _group_by_frame(
        detections: Sequence[FrameDetection],
    ) -> Dict[int, List[FrameDetection]]:
        """把扁平检测序列按 ``frame_idx`` 分组，组内保持原始顺序。"""
        groups: Dict[int, List[FrameDetection]] = {}
        for item in detections:
            if not isinstance(item, FrameDetection):
                raise TypeError(f"detections 元素必须是 FrameDetection，实际为 {type(item).__name__}")
            groups.setdefault(int(item.frame_idx), []).append(item)
        return groups

    def _run_frames(
        self,
        groups: Dict[int, List[FrameDetection]],
        frames: Sequence[np.ndarray],
    ) -> None:
        """把 ``frames[i]`` 与第 ``start + i`` 帧的检测对齐后逐帧 ``update()``。"""
        images = list(frames or [])
        start = min(groups) if groups else 0
        det_span = (max(groups) - start + 1) if groups else 0
        count = max(len(images), det_span)
        for offset in range(count):
            fidx = start + offset
            image = images[offset] if offset < len(images) else None
            self.update(groups.get(fidx, []), image, fidx)

    def associate(
        self,
        detections: Sequence[FrameDetection],
        frames: Sequence[np.ndarray],
    ) -> Dict[int, List[FrameDetection]]:
        """批量关联，返回 ``track_id -> 观测列表``（含短命轨迹，供消融统计）。"""
        self.reset()
        self._run_frames(self._group_by_frame(detections), frames)
        return {
            tid: list(track.observations)
            for tid, track in sorted(self._tracks.items())
            if track.observations
        }

    # ------------------------------------------------------------------ #
    # 3. 最佳观测帧（Top-K 质量分 + 中位数聚合）
    # ------------------------------------------------------------------ #
    def quality_score(self, detection: FrameDetection) -> float:
        """单帧观测质量分：无截断 + 低遮挡 + 近画面水平中心 + 高分割置信度。

        分数恒落在 ``0.0~1.0``（四项权重归一化后加权和）。
        """
        _, w = self.frame_hw()
        x1, _, x2, _ = (float(v) for v in detection.bbox_xyxy)
        cx = (x1 + x2) / 2.0
        center_score = 1.0 - min(1.0, abs(cx - w / 2.0) / max(1e-6, w / 2.0))
        raw = (
            self.w_not_truncated * (0.0 if detection.is_truncated else 1.0)
            + self.w_low_occlusion * (1.0 - float(detection.occlusion_ratio))
            + self.w_center * center_score
            + self.w_seg_conf * float(detection.seg_conf)
        )
        if self._quality_weight_sum <= 0.0:
            return 0.0
        return float(np.clip(raw / self._quality_weight_sum, 0.0, 1.0))

    def _rank(self, track_detections: Sequence[FrameDetection]) -> List[FrameDetection]:
        """按质量分降序排列（同分按帧序升序，保证结果确定）。"""
        return sorted(
            track_detections,
            key=lambda d: (-self.quality_score(d), int(d.frame_idx)),
        )

    def select_best_frame(
        self,
        track_detections: Sequence[FrameDetection],
    ) -> FrameDetection:
        """返回质量分最高的单帧观测；空轨迹时给出明确错误。"""
        if not track_detections:
            raise ValueError("select_best_frame 需要至少一条观测")
        return self._rank(track_detections)[0]

    def stage_from_score(self, score: float) -> RipenessStage:
        """按 ``perception.ripeness`` 阈值把聚合后的连续分数重算为三档标签。"""
        value = float(np.clip(float(score), 0.0, 1.0))
        if value < self.green_max:
            return RipenessStage.GREEN
        if value < self.turning_max:
            return RipenessStage.TURNING
        return RipenessStage.RIPE

    def summarize(
        self,
        track_detections: Sequence[FrameDetection],
        top_k: Optional[int] = None,
    ) -> BestFrameSummary:
        """Top-K 最佳帧聚合：只取质量分最高的 K 帧，取**中位数**得到最终状态。

        明确禁止对全周期所有帧直接取平均 —— 入画 / 离画时的残缺与高遮挡帧
        会严重拉低面积与成熟度。``best_frame_idx`` 取质量分最高的那一帧。
        """
        if not track_detections:
            raise ValueError("summarize 需要至少一条观测")
        ranked = self._rank(track_detections)
        k = min(max(1, int(top_k if top_k is not None else self.best_frame_top_k)), len(ranked))
        top = ranked[:k]
        all_scores = tuple(self.quality_score(d) for d in track_detections)
        top_scores = tuple(self.quality_score(d) for d in top)
        pixel_area = float(np.median([d.pixel_area for d in top]))
        occlusion = float(np.median([d.occlusion_ratio for d in top]))
        score = float(np.median([d.ripeness_score for d in top]))
        best = ranked[0]
        return BestFrameSummary(
            best_detection=best,
            best_frame_idx=int(best.frame_idx),
            pixel_area=float(np.clip(pixel_area, 0.0, float("inf"))),
            occlusion_ratio=float(np.clip(occlusion, 0.0, 1.0)),
            ripeness_score=float(np.clip(score, 0.0, 1.0)),
            ripeness_stage=self.stage_from_score(score),
            top_k_frame_indices=tuple(int(d.frame_idx) for d in top),
            top_k_quality_scores=top_scores,
            all_frame_quality_scores=all_scores,
        )

    # ------------------------------------------------------------------ #
    # 4. 空间归属与清单结算
    # ------------------------------------------------------------------ #
    def layer_id_for_bbox(self, bbox_xyxy: Sequence[float]) -> str:
        """按最佳帧 bbox 中心的归一化纵坐标归属栽培层 ``L1 / L2 / L3 ...``。"""
        h, _ = self.frame_hw()
        y1, y2 = float(bbox_xyxy[1]), float(bbox_xyxy[3])
        yc = ((y1 + y2) / 2.0) / max(1.0, h)
        index = 1 + sum(1 for split in self.layer_y_splits if yc >= split)
        return f"L{index}"

    def zone_id_for_frame(self, frame_idx: int) -> str:
        """按巡检帧段划分区段 ``Z01 / Z02 ...``。"""
        index = max(0, int(frame_idx) // self.zone_frame_span) + 1
        return f"Z{index:02d}"

    def finalize(
        self,
        context: Optional[Mapping[str, str]] = None,
    ) -> List[FruitRecord]:
        """结算全部 ``CONFIRMED`` 轨迹，产出标准化 ``List[FruitRecord]``。

        下游字段 ``weight_low_g`` / ``weight_high_g`` 留 ``None``，
        ``needs_review=False`` / ``review_reasons=[]``，交由 Step 5 / Step 6 回填。
        ``context`` 中的 ``room_id`` 覆盖配置；显式给出 ``layer_id`` / ``zone_id``
        时作为静态覆盖（仅调试用），否则按最佳帧几何自动归属。
        """
        ctx = dict(context or {})
        room_id = str(ctx.get("room_id") or self.room_id)
        records: List[FruitRecord] = []
        for tid, track in sorted(self._tracks.items()):
            if not track.confirmed or track.hit_count < self.min_hits:
                continue  # 幽灵轨迹 / 短命误检不进入清单
            if not track.observations:
                continue
            summary = self.summarize(track.observations)
            bbox = summary.best_detection.bbox_xyxy
            layer_id = str(ctx.get("layer_id") or self.layer_id_for_bbox(bbox))
            zone_id = str(ctx.get("zone_id") or self.zone_id_for_frame(summary.best_frame_idx))
            records.append(
                FruitRecord(
                    track_id=int(tid),
                    room_id=room_id,
                    layer_id=layer_id,
                    zone_id=zone_id,
                    best_frame_idx=int(summary.best_frame_idx),
                    pixel_area=summary.pixel_area,
                    occlusion_ratio=summary.occlusion_ratio,
                    ripeness_stage=summary.ripeness_stage,
                    ripeness_score=summary.ripeness_score,
                    # 以下四个字段刻意保持上游留空
                    weight_low_g=None,
                    weight_high_g=None,
                    needs_review=False,
                    review_reasons=[],
                )
            )
        self._records = records
        return list(records)

    def track(
        self,
        detections: Sequence[FrameDetection],
        frames: Sequence[np.ndarray],
        context: Mapping[str, str],
    ) -> List[FruitRecord]:
        """端到端：批量关联 -> Top-K 最佳帧 -> 空间归属 -> 标准化清单。"""
        self.associate(detections, frames)
        return self.finalize(context)

    @property
    def records(self) -> List[FruitRecord]:
        """最近一次 ``finalize()`` / ``track()`` 的清单副本。"""
        return list(self._records)

    def get_best_frame_bboxes(self) -> Dict[int, Tuple[float, float, float, float]]:
        """返回 ``track_id -> 最佳观测帧检测框``（只读副本）。

        ``FruitRecord`` 契约刻意不携带 bbox（保持轻量），而 ``get_track_diagnostics``
        只给轨迹**末帧** bbox；相机平移场景下末帧位置与最佳帧完全不同。
        Step 6 的复核卡片需要「对准最佳帧那颗果」裁剪，故在此单独暴露。
        """
        result: Dict[int, Tuple[float, float, float, float]] = {}
        for track_id, track in sorted(self._tracks.items()):
            if not track.confirmed or not track.observations:
                continue
            summary = self.summarize(track.observations)
            result[int(track_id)] = tuple(
                float(v) for v in summary.best_detection.bbox_xyxy
            )
        return result

    # ------------------------------------------------------------------ #
    # 5. Step 6 预留：只读诊断元数据
    # ------------------------------------------------------------------ #
    def get_track_diagnostics(self) -> List[Dict[str, Any]]:
        """返回每条轨迹的轻量生命周期记录（**只读副本**，改它不会影响内部状态）。

        关键字段
        --------
        * ``track_id / state / confirmed / hit_count / missed_count``
        * ``max_missed_streak``：最长连续漏检帧数（疑似叶片遮挡 / 检测抖动）
        * ``first_frame_idx / last_frame_idx / last_bbox_xyxy / mean_seg_conf``
        * ``ended_mid_screen``：轨迹在画面中心区域提前消失（疑似漏检 / 异常中断），
          Step 6 的异常复核模块可直接据此标记，无需回头改追踪器。
        """
        h, w = self.frame_hw()
        margin = self.mid_screen_margin
        result: List[Dict[str, Any]] = []
        for tid, track in sorted(self._tracks.items()):
            x1, y1, x2, y2 = track.last_bbox_xyxy
            cx = ((x1 + x2) / 2.0) / max(1.0, w)
            cy = ((y1 + y2) / 2.0) / max(1.0, h)
            in_mid = (
                margin <= cx <= (1.0 - margin)
                and margin <= cy <= (1.0 - margin)
            )
            ended_early = track.last_frame_idx < self._last_frame_idx
            result.append(
                {
                    "track_id": int(tid),
                    "state": track.state.value,
                    "confirmed": bool(track.confirmed),
                    "hit_count": int(track.hit_count),
                    "missed_count": int(track.missed_count),
                    "max_missed_streak": int(track.max_missed_streak),
                    "first_frame_idx": int(track.first_frame_idx),
                    "last_frame_idx": int(track.last_frame_idx),
                    "last_bbox_xyxy": tuple(float(v) for v in track.last_bbox_xyxy),
                    "ended_mid_screen": bool(in_mid and ended_early and not track.last_truncated),
                    "mean_seg_conf": round(track.mean_seg_conf, 6),
                    "observation_count": len(track.observations),
                }
            )
        return result

    def get_tracking_statistics(self) -> Dict[str, Any]:
        """汇总本次追踪的运行统计（供消融对比与脚本摘要）。"""
        diagnostics = self.get_track_diagnostics()
        return {
            "frames_processed": int(self.frames_processed),
            "total_tracks": len(self._tracks),
            "confirmed_tracks": sum(1 for d in diagnostics if d["confirmed"]),
            "records_count": len(self._records),
            "cmc_estimated_frames": int(self.cmc_estimated_frames),
            "cmc_applied_frames": int(self.cmc_applied_frames),
            "cumulative_camera_dx": round(self._cumulative_dx, 3),
            "last_cmc_matrix": [
                [round(float(v), 4) for v in row] for row in self.last_cmc_matrix
            ],
        }
