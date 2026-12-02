"""主串联调度器（路线 A：两阶段解耦）——Step 6 全链路收官。

编排顺序::

    视频 / RTSP / 内存帧
      -> [分支1] BaseSegmenter.segment            -> List[InstanceMask]
      -> [分支2] BaseRipenessEstimator.estimate   -> List[FrameDetection]
      -> 遮挡初估 GeometricOcclusionEstimator      -> 回填 occlusion_ratio
      -> 帧级异常检查 RuleBasedAnomalyDetector      -> List[FrameAnomaly]（旁路）
      -> BaseTracker.update / finalize            -> List[FruitRecord] ★核心解耦接口
      -> BaseWeightEstimator.estimate             -> 回填 weight_low_g/high_g
      -> BaseAnomalyDetector.detect               -> 回填 needs_review/review_reasons
      -> BaseForecaster.forecast                  -> List[DailyForecast]
      -> build_yield_heatmap                      -> layer × zone 热力矩阵
      -> InspectionReport                         -> JSON + PNG + 复核卡片

设计约定
--------
* 上下游**只通过 ``src/schemas`` 定义的数据结构**通信，便于分段测试与模块替换；
* 六个模块均可依赖注入；未注入时按 ``configs/pipeline.yaml`` 自动装配默认实现，
  因此离线测试只需注入一个 Mock 分割器，其余五段跑真实代码；
* ``run()`` 返回 :class:`InspectionReport`，结构化附带产物（清单、热力图、
  复核队列、帧级异常、路径表）保留在 ``self.last_artifacts``；
* 所有路径使用 ``pathlib`` 解析，Windows / Linux 通用，中文路径由
  ``src.video_io`` 统一兜底。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from src import __version__
from src.downstream.forecaster import BaseForecaster, LogisticGrowthForecaster
from src.downstream.plotting import draw_yield_curve, draw_yield_heatmap, save_image
from src.downstream.weight_estimator import BaseWeightEstimator, PowerLawWeightEstimator
from src.perception.occlusion import GeometricOcclusionEstimator
from src.perception.perceptor import SingleFramePerceptor
from src.perception.ripeness import AntiGlareRipenessEstimator, BaseRipenessEstimator
from src.perception.segmenter import BaseSegmenter, YoloClassAgnosticSegmenter
from src.review.anomaly_detector import (
    BaseAnomalyDetector,
    FrameAnomaly,
    RuleBasedAnomalyDetector,
)
from src.schemas import (
    DailyForecast,
    FrameDetection,
    FruitRecord,
    InspectionReport,
    RipenessStage,
)
from src.tracking.tracker import BaseTracker, CmcBestFrameTracker
from src.video_io import (
    VideoSink,
    iter_capture_frames,
    iter_injected_frames,
    open_frame_source,
)

# 项目根目录：保证从任意工作目录调用都能用相对路径定位 configs/
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 成熟度 -> 绘制颜色（BGR）：绿 / 橙 / 红
_STAGE_BGR: Dict[RipenessStage, Tuple[int, int, int]] = {
    RipenessStage.GREEN: (0, 180, 0),
    RipenessStage.TURNING: (0, 165, 255),
    RipenessStage.RIPE: (0, 0, 220),
}


class StrawberryYieldPipeline:
    """路线 A 全流程调度器（Step 6 完整实现）。"""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        segmenter: Optional[BaseSegmenter] = None,
        ripeness_estimator: Optional[BaseRipenessEstimator] = None,
        occlusion_estimator: Optional[GeometricOcclusionEstimator] = None,
        tracker: Optional[BaseTracker] = None,
        anomaly_detector: Optional[BaseAnomalyDetector] = None,
        weight_estimator: Optional[BaseWeightEstimator] = None,
        forecaster: Optional[BaseForecaster] = None,
        perceptor: Optional[SingleFramePerceptor] = None,
    ) -> None:
        self.config: Dict[str, Any] = dict(config or {})
        self.segmenter = segmenter
        self.ripeness_estimator = ripeness_estimator
        self.occlusion_estimator = occlusion_estimator
        self.tracker = tracker
        self.anomaly_detector = anomaly_detector
        self.weight_estimator = weight_estimator
        self.forecaster = forecaster
        self.perceptor = perceptor

        #: 最近一次 ``run()`` / ``run_from_manifest()`` 的结构化附带产物
        self.last_artifacts: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # 配置与装配
    # ------------------------------------------------------------------ #
    @staticmethod
    def load_config(config_path: Union[str, Path] = "configs/pipeline.yaml") -> Dict[str, Any]:
        """读取并解析全局 YAML 配置。

        相对路径优先按当前工作目录解析，找不到时回退到项目根目录，
        避免 cwd 差异导致失败。
        """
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

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
        *,
        weights: Optional[Union[str, Path]] = None,
        model: Optional[Any] = None,
        segmenter: Optional[BaseSegmenter] = None,
        ripeness_estimator: Optional[BaseRipenessEstimator] = None,
        occlusion_estimator: Optional[GeometricOcclusionEstimator] = None,
        tracker: Optional[BaseTracker] = None,
        anomaly_detector: Optional[BaseAnomalyDetector] = None,
        weight_estimator: Optional[BaseWeightEstimator] = None,
        forecaster: Optional[BaseForecaster] = None,
    ) -> "StrawberryYieldPipeline":
        """由配置文件装配全套 6 个默认模块。

        参数
        ----
        weights: 本地分割权重路径。**不存在时直接拒绝**，杜绝 Ultralytics 隐式下载。
        model: 可注入的 Mock 模型（离线测试用，跳过权重加载）。
        其余关键字用于覆盖默认实现（依赖注入）。

        说明
        ----
        未传 ``weights`` / ``model`` 时只构造分割器而不加载权重，
        适用于 ``run_from_manifest()`` 这类只跑下游的场景。
        """
        config = cls.load_config(config_path)

        if segmenter is None:
            segmenter = YoloClassAgnosticSegmenter(config, model=model)
            if weights is not None:
                path = Path(weights)
                if not path.is_file():
                    raise SystemExit(
                        f"权重文件不存在：{path}。"
                        "本流程不自动下载任何权重，请先自行准备。"
                    )
                segmenter.load_weights(path)

        return cls(
            config,
            segmenter=segmenter,
            ripeness_estimator=ripeness_estimator or AntiGlareRipenessEstimator(config),
            occlusion_estimator=occlusion_estimator or GeometricOcclusionEstimator(config),
            tracker=tracker or CmcBestFrameTracker(config),
            anomaly_detector=anomaly_detector or RuleBasedAnomalyDetector(config),
            weight_estimator=weight_estimator or PowerLawWeightEstimator(config),
            forecaster=forecaster or LogisticGrowthForecaster(config),
        )

    # --- 懒加载：未注入时按配置构造默认实现（离线测试只需注入分割器）---
    def _ensure_tracker(self) -> BaseTracker:
        if self.tracker is None:
            self.tracker = CmcBestFrameTracker(self.config)
        return self.tracker

    def _ensure_anomaly_detector(self) -> BaseAnomalyDetector:
        if self.anomaly_detector is None:
            self.anomaly_detector = RuleBasedAnomalyDetector(self.config)
        return self.anomaly_detector

    def _ensure_weight_estimator(self) -> BaseWeightEstimator:
        if self.weight_estimator is None:
            self.weight_estimator = PowerLawWeightEstimator(self.config)
        return self.weight_estimator

    def _ensure_forecaster(self) -> BaseForecaster:
        if self.forecaster is None:
            self.forecaster = LogisticGrowthForecaster(self.config)
        return self.forecaster

    def _ensure_perceptor(self) -> SingleFramePerceptor:
        """构造单帧感知装配器；缺少分支 1 时给出可操作的报错。"""
        if self.perceptor is not None:
            return self.perceptor
        if self.segmenter is None:
            raise RuntimeError(
                "StrawberryYieldPipeline 缺少分支 1 分割器：请通过 segmenter= 注入，"
                "或使用 StrawberryYieldPipeline.from_config(weights=...) 装配。"
            )
        self.perceptor = SingleFramePerceptor(
            self.segmenter,
            ripeness=self.ripeness_estimator,
            occlusion=self.occlusion_estimator,
            config=self.config,
        )
        return self.perceptor

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    @property
    def _pipeline_section(self) -> Dict[str, Any]:
        section = self.config.get("pipeline")
        return dict(section) if isinstance(section, Mapping) else {}

    def _default_room_id(self) -> str:
        tracking = self.config.get("tracking") or {}
        return str(tracking.get("room_id") or "R01")

    def _iter_frames(
        self,
        video_source: Optional[Union[str, Path]],
        frames: Optional[Sequence[np.ndarray]],
        frame_stride: int,
        max_frames: int,
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """统一帧源：内存帧序列优先，其次本地视频 / RTSP。"""
        if frames is not None:
            yield from iter_injected_frames(frames, frame_stride, max_frames)
            return
        if video_source is None:
            raise ValueError("必须提供 video_source 或 frames 之一")
        capture, temp_copy = open_frame_source(video_source)
        try:
            yield from iter_capture_frames(capture, frame_stride, max_frames)
        finally:
            capture.release()
            if temp_copy is not None:
                temp_copy.unlink(missing_ok=True)

    def _build_manifest(
        self,
        records: Sequence[FruitRecord],
        *,
        room_id: str,
        created_at: str,
        frames_processed: int,
        tracking_stats: Mapping[str, Any],
        diagnostics: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """构造标准化 ``fruits_manifest.json``（上游接口，重量字段留空）。"""
        return {
            "pipeline_version": __version__,
            "room_id": room_id,
            "created_at": created_at,
            "frames_processed": int(frames_processed),
            "fruit_count": len(records),
            "fruits": [record.to_dict() for record in records],
            "tracking_statistics": dict(tracking_stats),
            "track_diagnostics": [dict(item) for item in diagnostics],
        }

    @staticmethod
    def _records_from_manifest(manifest: Mapping[str, Any]) -> List[FruitRecord]:
        """把清单 ``fruits`` 还原为 ``FruitRecord``（重新触发全部字段校验）。"""
        raw = manifest.get("fruits") or []
        if not isinstance(raw, (list, tuple)):
            raise ValueError("manifest.fruits 必须是列表")
        records: List[FruitRecord] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise ValueError(f"manifest.fruits[{index}] 必须是对象")
            try:
                records.append(FruitRecord.from_dict(dict(item)))
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"manifest.fruits[{index}] 字段不合法：{exc}"
                ) from exc
        return records

    def _track_lengths(
        self, diagnostics: Sequence[Mapping[str, Any]]
    ) -> Dict[int, int]:
        lengths: Dict[int, int] = {}
        for entry in diagnostics:
            try:
                lengths[int(entry["track_id"])] = int(entry.get("hit_count", 0))
            except (KeyError, TypeError, ValueError):
                continue
        return lengths

    @staticmethod
    def _best_frame_bboxes(
        records: Sequence[FruitRecord],
        detections: Sequence[FrameDetection],
    ) -> Dict[int, Tuple[float, float, float, float]]:
        """为每条记录找回**最佳帧**中的检测框（供复核卡片精准裁剪）。

        ``FruitRecord`` 不携带 bbox（保持契约轻量），而 ``get_track_diagnostics``
        只给轨迹末帧 bbox —— 相机平移时二者位置完全不同。这里用
        ``best_frame_idx + pixel_area`` 在同一帧的检测中反查，保证裁图对准果实。
        """
        by_frame: Dict[int, List[FrameDetection]] = {}
        for item in detections:
            by_frame.setdefault(int(item.frame_idx), []).append(item)

        lookup: Dict[int, Tuple[float, float, float, float]] = {}
        for record in records:
            best: Optional[FrameDetection] = None
            best_delta = float("inf")
            for item in by_frame.get(int(record.best_frame_idx), []):
                delta = abs(float(item.pixel_area) - float(record.pixel_area))
                if delta < best_delta:
                    best_delta, best = delta, item
            if best is not None:
                lookup[int(record.track_id)] = tuple(
                    float(v) for v in best.bbox_xyxy
                )
        return lookup

    # ------------------------------------------------------------------ #
    # 下游装配（估重 -> 复核 -> 预测 -> 报告）
    # ------------------------------------------------------------------ #
    def _assemble(
        self,
        records: Sequence[FruitRecord],
        *,
        room_id: str,
        inspection_id: Optional[str],
        created_at: Optional[str],
        frame_anomalies: Sequence[FrameAnomaly],
        manifest: Mapping[str, Any],
        tracking_stats: Mapping[str, Any],
        diagnostics: Sequence[Mapping[str, Any]],
        frame_store: Optional[Mapping[int, np.ndarray]] = None,
        fruit_bboxes: Optional[Mapping[int, Tuple[float, float, float, float]]] = None,
    ) -> Dict[str, Any]:
        """统一的下游装配流程，``run`` 与 ``run_from_manifest`` 共用。"""
        estimator = self._ensure_weight_estimator()
        forecaster = self._ensure_forecaster()
        detector = self._ensure_anomaly_detector()

        # 1) 物理估重（遮挡补全 + 分层尺度 + 幂律 + 区间）
        weighted = estimator.estimate(list(records))
        # 2) 异常复核（此时重量已回填，可评估 weight_out_of_range）
        reviewed = detector.detect(
            weighted,
            track_lengths=self._track_lengths(diagnostics),
            track_diagnostics=diagnostics,
        )
        # 3) 7~14 天物候推演与空间热力分布
        forecasts = list(forecaster.forecast(reviewed))
        heatmap = forecaster.build_yield_heatmap(reviewed, forecasts)
        # 4) 复核队列汇总
        review_summary = detector.build_review_summary(
            reviewed, frame_anomalies, diagnostics
        )

        stamp = created_at or datetime.now().isoformat(timespec="seconds")
        identifier = inspection_id or (
            f"{self._pipeline_section.get('inspection_id_prefix', 'INSP')}-{room_id}-"
            f"{datetime.now().strftime('%Y%m%dT%H%M%S')}"
        )
        tracking_ok = "enabled" if tracking_stats else "manifest-mode"
        notes = (
            f"version={__version__}; "
            f"weight_model=PowerLawWeightEstimator(alpha={estimator.alpha:.4f}, "
            f"beta={estimator.beta:.4f}, "
            f"occlusion_correction={estimator.enable_occlusion_correction}); "
            f"forecast_model=LogisticGrowthForecaster("
            f"horizon={forecaster.horizon_days}, "
            f"thresh={forecaster.harvest_ripeness_thresh:.2f}); "
            f"tracking={tracking_ok}; "
            f"review={review_summary['needs_review_count']}/{review_summary['total_fruits']}"
            f" ({review_summary['review_ratio']:.1%}); "
            f"frame_anomalies={review_summary['frame_anomaly_count']}"
        )
        report = InspectionReport(
            inspection_id=identifier,
            room_id=room_id,
            created_at=stamp,
            fruits=reviewed,
            forecasts=forecasts,
            notes=notes,
        )

        return {
            "report": report,
            "manifest": dict(manifest),
            "records": list(records),
            "reviewed": reviewed,
            "forecasts": forecasts,
            "heatmap": heatmap,
            "review_summary": review_summary,
            "frame_anomalies": list(frame_anomalies),
            "frame_store": dict(frame_store or {}),
            "fruit_bboxes": dict(fruit_bboxes or {}),
            "totals": dict(getattr(forecaster, "last_totals", {}) or {}),
            "details": [
                item.to_dict() for item in getattr(estimator, "last_details", []) or []
            ],
            "schedule": [
                item.to_dict() for item in getattr(forecaster, "last_schedule", []) or []
            ],
            "diagnostics": [dict(item) for item in diagnostics],
            "tracking_stats": dict(tracking_stats),
            "paths": {},
        }

    def _store_artifacts(self, artifacts: Dict[str, Any]) -> InspectionReport:
        self.last_artifacts = artifacts
        return artifacts["report"]

    # ------------------------------------------------------------------ #
    # 主入口 1：视频 / RTSP / 内存帧
    # ------------------------------------------------------------------ #
    def run(
        self,
        video_source: Optional[Union[str, Path]] = None,
        *,
        frames: Optional[Sequence[np.ndarray]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        frame_stride: int = 1,
        max_frames: int = 0,
        room_id: Optional[str] = None,
        inspection_id: Optional[str] = None,
        created_at: Optional[str] = None,
        write_plots: Optional[bool] = None,
        write_review_cards: Optional[bool] = None,
        write_vis_video: Optional[bool] = None,
        retain_frames: Optional[bool] = None,
        max_retained_frames: Optional[int] = None,
        fps: Optional[float] = None,
        progress: Optional[Any] = None,
    ) -> InspectionReport:
        """对一次巡检视频流执行全链路推理，产出汇总报告。

        参数
        ----
        video_source: 本地视频路径或 RTSP / 网络流地址。
        frames: 内存帧序列（优先级高于 ``video_source``，离线测试用）。
        output_dir: 产物目录；``None`` 表示只在内存中返回，不落盘。
        frame_stride / max_frames: 抽帧步长与最大处理帧数。
        write_plots / write_review_cards / write_vis_video / retain_frames /
        max_retained_frames / fps: 缺省从 ``pipeline`` 配置段读取。
        progress: 可选回调 ``progress(frame_idx, detections, result)``。

        返回
        ----
        InspectionReport: 含果实清单、按层摘要与 0~14 天逐日产量预测；
        结构化附带产物见 ``self.last_artifacts``。
        """
        section = self._pipeline_section
        write_plots = (
            bool(section.get("write_plots", True)) if write_plots is None else bool(write_plots)
        )
        write_review_cards = (
            bool(section.get("write_review_cards", True))
            if write_review_cards is None
            else bool(write_review_cards)
        )
        write_vis_video = (
            bool(section.get("write_vis_video", False))
            if write_vis_video is None
            else bool(write_vis_video)
        )
        retain_frames = (
            bool(section.get("retain_frames", False))
            if retain_frames is None
            else bool(retain_frames)
        )
        if max_retained_frames is None:
            max_retained_frames = int(section.get("max_retained_frames", 200))
        if fps is None:
            fps = float(section.get("fps", 25.0))
        if write_vis_video and output_dir is None:
            raise ValueError("write_vis_video=True 需要同时提供 output_dir")

        perceptor = self._ensure_perceptor()
        tracker = self._ensure_tracker()
        detector = self._ensure_anomaly_detector()
        tracker.reset()

        out_dir = Path(output_dir) if output_dir is not None else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        resolved_room = room_id or self._default_room_id()
        all_detections: List[FrameDetection] = []
        frame_anomalies: List[FrameAnomaly] = []
        frame_store: Dict[int, np.ndarray] = {}
        seen_stage: Dict[int, RipenessStage] = {}
        frames_processed = 0

        sink: Optional[VideoSink] = None
        vis_path: Optional[Path] = None
        can_inspect_frame = hasattr(detector, "inspect_frame")
        max_anomalies = int(getattr(detector, "max_frame_anomalies", 500))

        try:
            for frame_idx, frame in self._iter_frames(
                video_source, frames, frame_stride, max_frames
            ):
                image = np.asarray(frame)
                tracker.set_frame_shape(image.shape[:2])
                detections, masks = perceptor.perceive_with_masks(image, int(frame_idx))
                result = tracker.update(detections, image, int(frame_idx))
                all_detections.extend(detections)
                frames_processed += 1

                for det, track_id in zip(detections, result.track_ids):
                    if track_id is not None:
                        seen_stage[int(track_id)] = det.ripeness_stage

                # 帧级异常检查（旁路，不影响追踪主流程）
                if can_inspect_frame and getattr(detector, "enable_frame_anomaly", True):
                    if len(frame_anomalies) < max_anomalies:
                        found = detector.inspect_frame(int(frame_idx), image, masks)
                        if found:
                            frame_anomalies.extend(found[: max(0, max_anomalies - len(frame_anomalies))])
                            if retain_frames or write_review_cards:
                                frame_store[int(frame_idx)] = image.copy()

                if retain_frames and len(frame_store) < max_retained_frames:
                    frame_store.setdefault(int(frame_idx), image.copy())

                if write_vis_video and out_dir is not None:
                    if sink is None:
                        h, w = image.shape[:2]
                        sink = VideoSink(out_dir / "tracking_vis.mp4", (w, h), fps=fps)
                    if sink.opened:
                        sink.write(
                            self._draw_overlay(
                                image, tracker, detections, result.track_ids, seen_stage
                            )
                        )

                if progress is not None:
                    progress(int(frame_idx), detections, result)
        finally:
            if sink is not None:
                vis_path = sink.close()

        # 轨迹结算 -> 标准化清单
        records = tracker.finalize({"room_id": resolved_room})
        diagnostics = tracker.get_track_diagnostics()
        stats = tracker.get_tracking_statistics()
        # 最佳帧定位框：优先问追踪器（唯一权威来源），否则按面积反查兜底
        if hasattr(tracker, "get_best_frame_bboxes"):
            fruit_bboxes = tracker.get_best_frame_bboxes()
        else:
            fruit_bboxes = self._best_frame_bboxes(records, all_detections)

        stamp = created_at or datetime.now().isoformat(timespec="seconds")
        manifest = self._build_manifest(
            records,
            room_id=resolved_room,
            created_at=stamp,
            frames_processed=frames_processed,
            tracking_stats=stats,
            diagnostics=diagnostics,
        )

        artifacts = self._assemble(
            records,
            room_id=resolved_room,
            inspection_id=inspection_id,
            created_at=stamp,
            frame_anomalies=frame_anomalies,
            manifest=manifest,
            tracking_stats=stats,
            diagnostics=diagnostics,
            frame_store=frame_store,
            fruit_bboxes=fruit_bboxes,
        )
        if vis_path is not None:
            artifacts["paths"]["vis_video"] = vis_path
        self._store_artifacts(artifacts)

        if out_dir is not None:
            self.export_artifacts(
                out_dir,
                write_plots=write_plots,
                write_review_cards=write_review_cards,
            )
        return artifacts["report"]

    def run_with_artifacts(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """与 :meth:`run` 相同，但返回完整产物字典（含 ``report`` 与热力图等）。"""
        self.run(*args, **kwargs)
        return dict(self.last_artifacts)

    # ------------------------------------------------------------------ #
    # 主入口 2：从核心解耦接口 fruits_manifest.json 起跑
    # ------------------------------------------------------------------ #
    def run_from_manifest(
        self,
        manifest_path: Union[str, Path, Mapping[str, Any]],
        *,
        output_dir: Optional[Union[str, Path]] = None,
        room_id: Optional[str] = None,
        inspection_id: Optional[str] = None,
        created_at: Optional[str] = None,
        write_plots: Optional[bool] = None,
        write_review_cards: Optional[bool] = None,
    ) -> InspectionReport:
        """从 ``fruits_manifest.json`` 直接起跑下游（估重 → 复核 → 预测 → 报告）。

        这是路线 A「上下游解耦」最直接的体现：完全可以只拿到上游清单，
        在没有视频、没有权重、没有 GPU 的机器上完成下游全部计算与出图。
        """
        if isinstance(manifest_path, Mapping):
            manifest = dict(manifest_path)
        else:
            path = Path(manifest_path)
            if not path.is_file():
                raise FileNotFoundError(f"未找到果实清单：{path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"果实清单顶层必须是对象：{path}")
            manifest = data

        records = self._records_from_manifest(manifest)
        resolved_room = (
            room_id
            or str(manifest.get("room_id") or "")
            or self._default_room_id()
        )
        diagnostics = [
            dict(item)
            for item in (manifest.get("track_diagnostics") or [])
            if isinstance(item, Mapping)
        ]
        tracking_stats = dict(manifest.get("tracking_statistics") or {})

        artifacts = self._assemble(
            records,
            room_id=resolved_room,
            inspection_id=inspection_id,
            created_at=created_at,
            frame_anomalies=[],
            manifest=manifest,
            tracking_stats=tracking_stats,
            diagnostics=diagnostics,
            frame_store={},
        )
        self._store_artifacts(artifacts)

        if output_dir is not None:
            self.export_artifacts(
                output_dir,
                write_plots=True if write_plots is None else bool(write_plots),
                write_review_cards=(
                    False if write_review_cards is None else bool(write_review_cards)
                ),
            )
        return artifacts["report"]

    # ------------------------------------------------------------------ #
    # 产物归档
    # ------------------------------------------------------------------ #
    def export_artifacts(
        self,
        output_dir: Union[str, Path],
        *,
        write_plots: bool = True,
        write_review_cards: bool = True,
    ) -> Dict[str, Any]:
        """把本次巡检的全部产物统一归档到 ``output_dir``。

        产出
        ----
        * ``fruits_manifest.json``：上游标准化清单（核心解耦接口）；
        * ``inspection_report.json``：完整巡检报告；
        * ``review_queue.json``：农艺员复核队列（含帧级疑似漏检列表）；
        * ``yield_forecast_curve.png`` / ``yield_heatmap.png``：两张报表图；
        * ``review_cards/*.jpg``：需复核果与帧级异常的标框裁图；
        * ``tracking_vis.mp4``：可选巡检可视化视频（``write_vis_video=True``）。
        """
        if not self.last_artifacts:
            raise RuntimeError("尚无巡检产物：请先调用 run() / run_from_manifest()")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = self.last_artifacts
        paths: Dict[str, Any] = dict(artifacts.get("paths") or {})

        indent = int(
            ((self.config.get("io") or {}).get("export") or {}).get(
                "report_json_indent", 2
            )
        )
        manifest_path = out_dir / "fruits_manifest.json"
        manifest_path.write_text(
            json.dumps(artifacts["manifest"], ensure_ascii=False, indent=indent),
            encoding="utf-8",
        )
        paths["manifest"] = manifest_path

        report: InspectionReport = artifacts["report"]
        paths["report"] = report.save_json(out_dir / "inspection_report.json")

        review_path = out_dir / "review_queue.json"
        review_path.write_text(
            json.dumps(artifacts["review_summary"], ensure_ascii=False, indent=indent),
            encoding="utf-8",
        )
        paths["review_queue"] = review_path

        if write_plots:
            paths["curve"] = save_image(
                out_dir / "yield_forecast_curve.png",
                draw_yield_curve(artifacts["forecasts"], artifacts["totals"]),
            )
            paths["heatmap"] = save_image(
                out_dir / "yield_heatmap.png",
                draw_yield_heatmap(artifacts["heatmap"]),
            )

        if write_review_cards:
            detector = self._ensure_anomaly_detector()
            if hasattr(detector, "save_review_cards"):
                # 优先用「最佳帧 bbox」精准裁剪；缺失时退回轨迹末帧 bbox
                bbox_lookup = {
                    int(key): tuple(value)
                    for key, value in (artifacts.get("fruit_bboxes") or {}).items()
                }
                for item in artifacts.get("diagnostics") or []:
                    track_id = int(item["track_id"])
                    if track_id not in bbox_lookup and item.get("last_bbox_xyxy"):
                        bbox_lookup[track_id] = tuple(item["last_bbox_xyxy"])
                cards = detector.save_review_cards(
                    artifacts["reviewed"],
                    artifacts.get("frame_store") or {},
                    out_dir,
                    frame_anomalies=artifacts.get("frame_anomalies") or [],
                    bbox_lookup=bbox_lookup,
                )
                paths["review_cards"] = list(cards["fruits"]) + list(cards["frames"])

        artifacts["paths"] = paths
        return paths

    # ------------------------------------------------------------------ #
    # 可视化叠层
    # ------------------------------------------------------------------ #
    def _draw_overlay(
        self,
        image: np.ndarray,
        tracker: BaseTracker,
        detections: Sequence[FrameDetection],
        track_ids: Sequence[Optional[int]],
        seen_stage: Mapping[int, RipenessStage],
    ) -> np.ndarray:
        """绘制栽培层分割线、逐目标标签与角落累计去重果数（纯 OpenCV）。"""
        import cv2  # lazy import

        canvas = np.asarray(image).copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        h, w = canvas.shape[:2]

        splits = getattr(tracker, "layer_y_splits", []) or []
        boundaries = [0.0] + [float(v) for v in splits] + [1.0]
        for index in range(1, len(boundaries) - 1):
            y = int(boundaries[index] * h)
            cv2.line(canvas, (0, y), (w - 1, y), (180, 180, 0), 1)
        for index in range(len(boundaries) - 1):
            y_mid = int((boundaries[index] + boundaries[index + 1]) / 2.0 * h)
            cv2.putText(
                canvas, f"L{index + 1}", (4, max(14, min(h - 4, y_mid))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA,
            )

        placed: List[Tuple[int, int, int, int]] = []

        def _place(text: str, x: int, y: int) -> Optional[Tuple[int, int]]:
            """把标签夹进画布并避开已放置的标签；无处可放时返回 None。"""
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
            )
            tx = min(max(0, x), max(0, w - tw - 2))
            ty = max(th + 2, y)
            rect = (tx, ty - th, tx + tw, ty + 2)
            for other in placed:
                if (rect[0] < other[2] and rect[2] > other[0]
                        and rect[1] < other[3] and rect[3] > other[1]):
                    return None
            placed.append(rect)
            return tx, ty

        pending: List[Tuple[str, Tuple[int, int, int], int, int]] = []
        for det, track_id in zip(detections, track_ids):
            if track_id is None:
                continue
            color = _STAGE_BGR.get(det.ripeness_stage, (0, 200, 0))
            x1, y1, x2, y2 = (int(round(float(v))) for v in det.bbox_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            full = (
                f"ID{int(track_id)} {det.ripeness_stage.value[:3]} "
                f"{float(det.ripeness_score):.2f} {int(det.pixel_area)}px"
            )
            pending.append((full, color, x1, y1))

        # 两遍绘制：先画完全部框，再统一写字。单遍「画框-写字」会让后续果实的
        # 边框压在前面果实的标签上，字被切成两截。
        for full, color, x1, y1 in pending:
            # 密集小果区域标签会互相压字：优先画完整标签，放不下退化为
            # 「IDxx」，仍冲突就跳过（边框颜色已编码成熟度阶段）。
            spot = _place(full, x1, max(12, y1 - 6))
            text = full
            if spot is None:
                text = f"ID{full.split(' ')[0][2:]}"
                spot = _place(text, x1, max(12, y1 - 6))
            if spot is None:
                continue
            tx, ty = spot
            cv2.putText(
                canvas, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
            )

        lines = [f"unique fruits: {len(seen_stage)}"]
        for stage in RipenessStage:
            count = sum(1 for value in seen_stage.values() if value is stage)
            lines.append(f"{stage.value}: {count}")
        box_h = 18 * len(lines) + 10
        cv2.rectangle(canvas, (6, 6), (168, 6 + box_h), (28, 28, 28), -1)
        for index, line in enumerate(lines):
            cv2.putText(
                canvas, line, (12, 24 + 18 * index),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA,
            )
        return canvas


def build_pipeline(
    config_path: Union[str, Path] = "configs/pipeline.yaml",
    **kwargs: Any,
) -> StrawberryYieldPipeline:
    """便捷函数：按配置装配完整流水线（等价于 ``StrawberryYieldPipeline.from_config``）。"""
    return StrawberryYieldPipeline.from_config(config_path, **kwargs)
