"""Step 6 离线单元测试：异常复核 + 全链路主调度器。

覆盖范围
--------
1. **果级 FP / 低可靠度规则**：低置信度、高遮挡、估重越界、短命轨迹；
2. **轨迹级疑似漏检规则**：画面中央断轨、反复丢帧；
3. **帧级异常**：运动模糊、大面积过曝反光、掩码外红色果簇（疑似漏检）；
4. **C2 复核减负消融**：25 正常 + 5 注入缺陷，量化复核占比与异常召回；
5. **路线 A 全链路大闭环**：内存合成平移巡检视频 + Mock 分支 1，其余五段
   全部跑真实代码，落盘全部 JSON / PNG 并回读校验；
6. **`run_from_manifest` 解耦模式 + 中文路径**；
7. **统一 CLI**：两种模式、权重缺失拒绝、摘要排版。

全部使用内存合成数据，零外部文件、零权重、零网络。
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# 允许 `py -3.10 tests/test_review_and_pipeline.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_pipeline import build_parser, format_summary, main  # noqa: E402
from src.perception.segmenter import BaseSegmenter, load_pipeline_config  # noqa: E402
from src.pipeline import StrawberryYieldPipeline  # noqa: E402
from src.review.anomaly_detector import (  # noqa: E402
    ANOMALY_BLUR,
    ANOMALY_GLARE,
    ANOMALY_SUSPECTED_MISS,
    FrameAnomaly,
    RuleBasedAnomalyDetector,
)
from src.schemas import (  # noqa: E402
    FrameDetection,
    FruitRecord,
    InspectionReport,
    InstanceMask,
    RipenessStage,
)

# --------------------------------------------------------------------------- #
# 公共合成参数
# --------------------------------------------------------------------------- #
H, W = 300, 480
PAN = 36
N_FRAMES = 8
RADIUS = 38
RED_BGR = (20, 25, 160)
GREEN_BGR = (40, 130, 60)
PALE_BGR = (200, 200, 230)

#: ``(世界坐标 x, y, 成熟度)`` —— 三层各一颗，X 相同便于平移跟踪
WORLD_FRUITS: Tuple[Tuple[float, float, RipenessStage], ...] = (
    (380.0, 50.0, RipenessStage.GREEN),
    (380.0, 150.0, RipenessStage.TURNING),
    (380.0, 250.0, RipenessStage.RIPE),
)
#: 未分割的红色果簇（世界坐标 x, y, w, h）—— 用于触发帧级疑似漏检
RED_BLOB = (300, 250, 18, 18)


# --------------------------------------------------------------------------- #
# 合成世界与 Mock 分割器
# --------------------------------------------------------------------------- #
def build_world(width: int, height: int = H, seed: int = 2026) -> np.ndarray:
    """构造带**非周期**纹理的巡检世界图，并在其中烘焙三层草莓与红色漏检区。"""
    rng = np.random.default_rng(seed)
    gray = np.full((height, width), 90, dtype=np.uint8)
    for _ in range(1600):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        color = int(rng.integers(20, 235))
        size = int(rng.integers(2, 11))
        if rng.random() < 0.5:
            cv2.rectangle(gray, (x, y), (x + size, y + size), color, -1)
        else:
            cv2.circle(gray, (x, y), max(1, size // 2), color, -1)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    world = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for world_x, world_y, stage in WORLD_FRUITS:
        cx, cy = int(world_x), int(world_y)
        if stage is RipenessStage.GREEN:
            cv2.circle(world, (cx, cy), RADIUS, GREEN_BGR, -1)
        elif stage is RipenessStage.TURNING:
            # 圆形 ROI 内「左半粉白 + 右半深红」，模拟半红半白的转色果；
            # 直接在 world 的视图上写，避免回填背景时误擦其它果实。
            y0, y1 = cy - RADIUS, cy + RADIUS + 1
            x0, x1 = cx - RADIUS, cx + RADIUS + 1
            roi = world[y0:y1, x0:x1]
            circle = np.zeros(roi.shape[:2], np.uint8)
            cv2.circle(circle, (RADIUS, RADIUS), RADIUS, 1, -1)
            body = circle.astype(bool)
            roi[body] = RED_BGR
            half = np.zeros_like(circle)
            half[:, :RADIUS] = 1
            roi[(circle & half).astype(bool)] = PALE_BGR
        else:
            cv2.circle(world, (cx, cy), RADIUS, RED_BGR, -1)

    bx, by, bw, bh = RED_BLOB
    cv2.rectangle(world, (bx, by), (bx + bw, by + bh), RED_BGR, -1)
    return world


def make_frames(n: int = N_FRAMES, pan: int = PAN) -> List[np.ndarray]:
    """按巡检相机水平平移模拟一段合成视频帧序列。"""
    world = build_world(W + pan * n + 80)
    return [world[:, k * pan:k * pan + W].copy() for k in range(n)]


class PanningMockSegmenter(BaseSegmenter):
    """Mock 分支 1：按世界坐标 + 相机平移解析出每帧的草莓掩码（不含成熟度）。

    只替代 YOLO 推理这一步，输出与真实分割器完全同构的 ``List[InstanceMask]``，
    使分支 2 / 遮挡初估 / 追踪 / 估重 / 预测 / 复核全部跑真实代码。
    """

    def __init__(self, pan: int = PAN, radius: int = RADIUS, conf: float = 0.9) -> None:
        super().__init__({})
        self.pan = int(pan)
        self.radius = int(radius)
        self.conf = float(conf)

    def load_weights(self, weight_path: Any) -> None:  # pragma: no cover - 不需要
        """Mock 分割器无需权重。"""

    def segment(self, frame: np.ndarray, frame_idx: int = 0) -> List[InstanceMask]:
        image = np.asarray(frame)
        h, w = image.shape[:2]
        offset = int(frame_idx) * self.pan
        results: List[InstanceMask] = []
        for world_x, world_y, _ in WORLD_FRUITS:
            cx = int(world_x) - offset
            if cx + self.radius < 0 or cx - self.radius >= w:
                continue
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (cx, int(world_y)), self.radius, 1, -1)
            binary = mask.astype(bool)
            if not binary.any():
                continue
            ys, xs = np.where(binary)
            x1, y1 = float(xs.min()), float(ys.min())
            x2, y2 = float(xs.max()), float(ys.max())
            truncated = x1 <= 3 or y1 <= 3 or x2 >= (w - 4) or y2 >= (h - 4)
            results.append(
                InstanceMask(
                    frame_idx=int(frame_idx),
                    bbox_xyxy=(x1, y1, x2, y2),
                    pixel_area=float(binary.sum()),
                    seg_conf=self.conf,
                    occlusion_ratio=0.0,
                    is_truncated=bool(truncated),
                    mask=binary,
                )
            )
        return results

    def segment_batch(
        self, frames: Sequence[np.ndarray], start_frame_idx: int = 0
    ) -> List[List[InstanceMask]]:
        return [
            self.segment(frame, int(start_frame_idx) + index)
            for index, frame in enumerate(frames)
        ]


# --------------------------------------------------------------------------- #
# 记录 / 诊断构造
# --------------------------------------------------------------------------- #
def make_record(
    track_id: int,
    *,
    layer: str = "L2",
    zone: str = "Z01",
    area: float = 4500.0,
    occlusion: float = 0.10,
    stage: RipenessStage = RipenessStage.RIPE,
    score: float = 0.90,
    weight_low: Optional[float] = 11.0,
    weight_high: Optional[float] = 12.5,
    needs_review: bool = False,
    reasons: Optional[Sequence[str]] = None,
) -> FruitRecord:
    """构造一条合法 ``FruitRecord``（默认是「健康果」）。"""
    return FruitRecord(
        track_id=track_id,
        room_id="R01",
        layer_id=layer,
        zone_id=zone,
        best_frame_idx=track_id,
        pixel_area=area,
        occlusion_ratio=occlusion,
        ripeness_stage=stage,
        ripeness_score=score,
        weight_low_g=weight_low,
        weight_high_g=weight_high,
        needs_review=needs_review,
        review_reasons=list(reasons or []),
    )


def make_diag(
    track_id: int,
    *,
    mean_conf: float = 0.90,
    hits: int = 8,
    missed: int = 0,
    ended_mid: bool = False,
) -> Dict[str, Any]:
    """构造一条与 :meth:`CmcBestFrameTracker.get_track_diagnostics` 同构的诊断记录。"""
    return {
        "track_id": int(track_id),
        "state": "CONFIRMED",
        "confirmed": True,
        "hit_count": int(hits),
        "missed_count": int(missed),
        "max_missed_streak": int(missed),
        "first_frame_idx": 0,
        "last_frame_idx": 20,
        "last_bbox_xyxy": (100.0, 100.0, 140.0, 140.0),
        "ended_mid_screen": bool(ended_mid),
        "mean_seg_conf": float(mean_conf),
        "observation_count": int(hits),
    }


def textured_frame(height: int = H, width: int = W, seed: int = 7) -> np.ndarray:
    """构造一张「清晰、无过曝、无红色」的健康纹理帧。"""
    rng = np.random.default_rng(seed)
    gray = rng.integers(30, 220, (height, width), dtype=np.uint8)
    return cv2.GaussianBlur(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (3, 3), 0)


def detector(**overrides: Any) -> RuleBasedAnomalyDetector:
    """构造带默认配置的规则复核器，``overrides`` 直接覆盖 ``review`` 段字段。"""
    config = load_pipeline_config()
    section = dict(config.get("review") or {})
    section.update(overrides)
    config["review"] = section
    return RuleBasedAnomalyDetector(config)


# --------------------------------------------------------------------------- #
# 1. 果级 FP / 低可靠度规则
# --------------------------------------------------------------------------- #
class FruitLevelRuleTest(unittest.TestCase):
    def test_low_seg_conf(self):
        det = detector()
        records = [make_record(1), make_record(2)]
        out = det.detect(records, track_diagnostics=[make_diag(1), make_diag(2, mean_conf=0.22)])
        self.assertFalse(out[0].needs_review)
        self.assertTrue(out[1].needs_review)
        self.assertEqual(out[1].review_reasons, ["low_seg_conf"])

    def test_high_occlusion(self):
        det = detector()
        out = det.detect(
            [make_record(1, occlusion=0.62)], track_diagnostics=[make_diag(1)]
        )
        self.assertTrue(out[0].needs_review)
        self.assertIn("high_occlusion", out[0].review_reasons)

    def test_weight_out_of_range_both_extremes(self):
        det = detector()
        records = [
            make_record(1, weight_low=0.4, weight_high=0.9),    # 过轻
            make_record(2, weight_low=78.0, weight_high=86.0),  # 过重
            make_record(3, weight_low=11.0, weight_high=12.5),  # 正常
        ]
        out = det.detect(
            records, track_diagnostics=[make_diag(i) for i in (1, 2, 3)]
        )
        self.assertIn("weight_out_of_range", out[0].review_reasons)
        self.assertIn("weight_out_of_range", out[1].review_reasons)
        self.assertFalse(out[2].needs_review)

    def test_weight_rule_skipped_when_not_estimated(self):
        det = detector()
        out = det.detect(
            [make_record(1, weight_low=None, weight_high=None)],
            track_diagnostics=[make_diag(1)],
        )
        self.assertFalse(out[0].needs_review)

    def test_unstable_track(self):
        det = detector()
        out = det.detect(
            [make_record(1), make_record(2)],
            track_diagnostics=[make_diag(1, hits=2), make_diag(2, hits=8)],
        )
        self.assertEqual(out[0].review_reasons, ["unstable_track"])
        self.assertFalse(out[1].needs_review)

    def test_mid_screen_drop(self):
        det = detector()
        out = det.detect(
            [make_record(1)], track_diagnostics=[make_diag(1, ended_mid=True)]
        )
        self.assertTrue(out[0].needs_review)
        self.assertIn("mid_screen_track_drop", out[0].review_reasons)

    def test_frequent_track_loss(self):
        det = detector()
        out = det.detect(
            [make_record(1)], track_diagnostics=[make_diag(1, missed=4)]
        )
        self.assertTrue(out[0].needs_review)
        self.assertIn("frequent_track_loss", out[0].review_reasons)

    def test_mid_screen_drop_can_be_disabled(self):
        det = detector(flag_mid_screen_drop=False)
        out = det.detect(
            [make_record(1)], track_diagnostics=[make_diag(1, ended_mid=True)]
        )
        self.assertFalse(out[0].needs_review)

    def test_healthy_fruits_untouched_and_input_immutable(self):
        det = detector()
        records = [make_record(i) for i in range(1, 6)]
        snapshot = [r.to_dict() for r in records]
        out = det.detect(records, track_diagnostics=[make_diag(i) for i in range(1, 6)])
        self.assertTrue(all(not r.needs_review for r in out))
        self.assertTrue(all(r.review_reasons == [] for r in out))
        self.assertEqual([r.to_dict() for r in records], snapshot)  # 未原地修改
        self.assertIsNot(out[0], records[0])

    def test_detections_fallback_without_diagnostics(self):
        det = detector()
        record = make_record(7, area=4000.0)
        detection = FrameDetection(
            frame_idx=record.best_frame_idx,
            bbox_xyxy=(10.0, 10.0, 80.0, 80.0),
            pixel_area=4000.0,
            seg_conf=0.30,
            ripeness_stage=RipenessStage.RIPE,
            ripeness_score=0.9,
            occlusion_ratio=0.1,
            is_truncated=False,
        )
        out = det.detect([record], detections=[detection])
        self.assertIn("low_seg_conf", out[0].review_reasons)

    def test_multiple_reasons_are_ordered_and_deduplicated(self):
        det = detector()
        out = det.detect(
            [make_record(1, occlusion=0.70, weight_low=90.0, weight_high=95.0)],
            track_diagnostics=[make_diag(1, mean_conf=0.10, hits=1, ended_mid=True, missed=5)],
        )
        self.assertTrue(out[0].needs_review)
        self.assertEqual(out[0].review_reasons, list(dict.fromkeys(out[0].review_reasons)))
        self.assertEqual(
            out[0].review_reasons,
            [
                "low_seg_conf",
                "high_occlusion",
                "weight_out_of_range",
                "unstable_track",
                "mid_screen_track_drop",
                "frequent_track_loss",
            ],
        )

    def test_summarize_counts(self):
        det = detector()
        out = det.detect(
            [make_record(1, occlusion=0.8), make_record(2), make_record(3)],
            track_diagnostics=[make_diag(1), make_diag(2, hits=1), make_diag(3)],
        )
        summary = det.summarize(out)
        self.assertEqual(summary["high_occlusion"], 1)
        self.assertEqual(summary["unstable_track"], 1)
        self.assertEqual(summary["total"], 2)


# --------------------------------------------------------------------------- #
# 2. 帧级异常
# --------------------------------------------------------------------------- #
class FrameLevelAnomalyTest(unittest.TestCase):
    def test_blur_frame(self):
        det = detector()
        blur = np.full((H, W, 3), 128, dtype=np.uint8)
        anomalies = det.inspect_frame(3, blur, [])
        types = [a.anomaly_type for a in anomalies]
        self.assertIn(ANOMALY_BLUR, types)
        self.assertIsNone(anomalies[0].bbox_xyxy)
        self.assertGreater(anomalies[0].score, 0.9)

    def test_glare_frame(self):
        det = detector()
        frame = textured_frame()
        frame[0:200, :] = 255  # 覆盖 66% 画面的强过曝
        anomalies = det.inspect_frame(5, frame, [])
        types = [a.anomaly_type for a in anomalies]
        self.assertIn(ANOMALY_GLARE, types)
        glare = [a for a in anomalies if a.anomaly_type == ANOMALY_GLARE][0]
        self.assertGreater(glare.score, 0.25)

    def test_unsegmented_red_blob(self):
        det = detector()
        frame = textured_frame()
        cv2.rectangle(frame, (300, 100), (317, 117), RED_BGR, -1)
        anomalies = det.inspect_frame(7, frame, [])
        misses = [a for a in anomalies if a.anomaly_type == ANOMALY_SUSPECTED_MISS]
        self.assertEqual(len(misses), 1)
        x1, y1, x2, y2 = misses[0].bbox_xyxy
        self.assertLessEqual(abs(x1 - 300), 2)
        self.assertLessEqual(abs(y1 - 100), 2)
        self.assertLessEqual(abs(x2 - 317), 2)
        self.assertLessEqual(abs(y2 - 117), 2)
        self.assertGreaterEqual(misses[0].area_px, 300)

    def test_red_blob_inside_mask_is_not_flagged(self):
        det = detector()
        frame = textured_frame()
        cv2.rectangle(frame, (300, 100), (317, 117), RED_BGR, -1)
        mask = np.zeros((H, W), np.uint8)
        cv2.rectangle(mask, (280, 80), (340, 140), 1, -1)
        instance = InstanceMask(
            frame_idx=0,
            bbox_xyxy=(280.0, 80.0, 340.0, 140.0),
            pixel_area=float(mask.sum()),
            seg_conf=0.9,
            occlusion_ratio=0.0,
            is_truncated=False,
            mask=mask.astype(bool),
        )
        anomalies = det.inspect_frame(7, frame, [instance])
        self.assertEqual(
            [a for a in anomalies if a.anomaly_type == ANOMALY_SUSPECTED_MISS], []
        )

    def test_tiny_red_patch_below_threshold_ignored(self):
        det = detector()
        frame = textured_frame()
        cv2.rectangle(frame, (300, 100), (305, 105), RED_BGR, -1)  # 36 px < 180
        anomalies = det.inspect_frame(7, frame, [])
        self.assertEqual(
            [a for a in anomalies if a.anomaly_type == ANOMALY_SUSPECTED_MISS], []
        )

    def test_clean_frame_has_no_anomaly(self):
        det = detector()
        anomalies = det.inspect_frame(9, textured_frame(), [])
        self.assertEqual(anomalies, [])

    def test_frame_anomaly_can_be_disabled(self):
        det = detector(enable_frame_anomaly=False)
        blank = np.zeros((H, W, 3), dtype=np.uint8)
        self.assertEqual(det.inspect_frame(0, blank, []), [])

    def test_frame_anomaly_contract_and_json(self):
        anomaly = FrameAnomaly(2, ANOMALY_SUSPECTED_MISS, (10.0, 20.0, 30.0, 40.0), 0.5, "r", 400.0)
        data = anomaly.to_dict()
        self.assertEqual(data["frame_idx"], 2)
        self.assertEqual(data["bbox_xyxy"], [10.0, 20.0, 30.0, 40.0])
        json.dumps(data, ensure_ascii=False)  # 必须可序列化
        with self.assertRaises(ValueError):
            FrameAnomaly(-1, ANOMALY_BLUR)
        with self.assertRaises(ValueError):
            FrameAnomaly(1, "")


# --------------------------------------------------------------------------- #
# 3. C2 复核减负消融
# --------------------------------------------------------------------------- #
def build_c2_cases() -> Tuple[List[FruitRecord], List[Dict[str, Any]], set]:
    """25 颗健康果 + 5 颗各注入一种缺陷，返回 ``(records, diagnostics, 缺陷 id)``。"""
    records: List[FruitRecord] = []
    diagnostics: List[Dict[str, Any]] = []
    for track_id in range(1, 26):
        records.append(make_record(track_id))
        diagnostics.append(make_diag(track_id))

    defective = {101, 102, 103, 104, 105}
    records.append(make_record(101))                       # 低分割置信度
    diagnostics.append(make_diag(101, mean_conf=0.24))
    records.append(make_record(102, weight_low=82.0, weight_high=90.0))  # 重量异常
    diagnostics.append(make_diag(102))
    records.append(make_record(103, occlusion=0.66))       # 高遮挡
    diagnostics.append(make_diag(103))
    records.append(make_record(104))                       # 画面中央断轨
    diagnostics.append(make_diag(104, ended_mid=True))
    records.append(make_record(105))                       # 短命不稳定轨迹
    diagnostics.append(make_diag(105, hits=2))
    return records, diagnostics, defective


class C2ReviewAblationTest(unittest.TestCase):
    def test_c2_review_workload_reduction(self):
        det = detector()
        records, diagnostics, defective = build_c2_cases()
        out = det.detect(records, track_diagnostics=diagnostics)

        flagged = {r.track_id for r in out if r.needs_review}
        self.assertEqual(flagged, defective)            # 100% 召回、零误报
        self.assertLessEqual(len(flagged) / len(out), 0.20)
        self.assertGreaterEqual(len(flagged) / len(out), 0.10)

        summary = det.build_review_summary(out, [], diagnostics)
        self.assertEqual(summary["total_fruits"], 30)
        self.assertEqual(summary["needs_review_count"], 5)
        self.assertAlmostEqual(summary["review_ratio"], 5 / 30, places=6)
        self.assertAlmostEqual(summary["auto_clear_ratio"], 25 / 30, places=6)
        self.assertEqual(sum(summary["reason_distribution"].values()), 5)
        self.assertEqual(summary["layer_distribution"]["L2"]["needs_review_count"], 5)

    def test_run_through_full_pipeline_marks_same_records(self):
        """复核结果必须能穿过 InspectionReport 的 JSON 往返而不丢失。"""
        det = detector()
        records, diagnostics, defective = build_c2_cases()
        reviewed = det.detect(records, track_diagnostics=diagnostics)
        report = InspectionReport(
            inspection_id="INSP-C2",
            room_id="R01",
            created_at="2026-11-29T00:00:00",
            fruits=reviewed,
        )
        restored = InspectionReport.from_json(report.to_json())
        flagged = {r.track_id for r in restored.fruits if r.needs_review}
        self.assertEqual(flagged, defective)
        for record in restored.fruits:
            if record.track_id in defective:
                self.assertTrue(record.review_reasons)


# --------------------------------------------------------------------------- #
# 4. 全链路大闭环
# --------------------------------------------------------------------------- #
class PipelineEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_pipeline_config()
        cls.frames = make_frames()

    def _run(self, out_dir: Path, **kwargs: Any) -> Tuple[InspectionReport, Dict[str, Any]]:
        pipeline = StrawberryYieldPipeline(
            self.config, segmenter=PanningMockSegmenter()
        )
        report = pipeline.run(frames=self.frames, output_dir=out_dir, **kwargs)
        return report, pipeline.last_artifacts

    def test_full_chain_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "巡检产物"
            report, artifacts = self._run(out, retain_frames=True)

            # --- 追踪去重：三层各一颗，共 3 条记录 ---
            self.assertEqual(len(report.fruits), 3)
            self.assertEqual(
                {r.layer_id for r in report.fruits}, {"L1", "L2", "L3"}
            )
            self.assertEqual(
                {r.ripeness_stage for r in report.fruits},
                {RipenessStage.GREEN, RipenessStage.TURNING, RipenessStage.RIPE},
            )
            self.assertEqual(len({r.track_id for r in report.fruits}), 3)

            # --- 估重已回填且区间合法 ---
            for record in report.fruits:
                self.assertIsNotNone(record.weight_low_g)
                self.assertIsNotNone(record.weight_high_g)
                self.assertLessEqual(record.weight_low_g, record.weight_high_g)
                self.assertGreater(record.weight_high_g, 3.0)

            # --- 预测：15 天、每果最多计一次、成熟果在 Day 0 ---
            self.assertEqual(len(report.forecasts), 15)
            self.assertEqual([f.day_offset for f in report.forecasts], list(range(15)))
            self.assertLessEqual(
                sum(f.ripe_count for f in report.forecasts), len(report.fruits)
            )
            self.assertEqual(report.forecasts[0].ripe_count, 1)   # 唯一成熟果
            scheduled = [
                f.day_offset for f in report.forecasts if f.ripe_count > 0
            ]
            self.assertEqual(scheduled[0], 0)
            self.assertGreaterEqual(len(scheduled), 2)            # 转色果也应排上
            self.assertTrue(all(f.ripe_count <= 1 for f in report.forecasts))

            # --- 帧级疑似漏检：掩码外的红色果簇应被逐帧捕获 ---
            summary = artifacts["review_summary"]
            self.assertGreaterEqual(summary["frame_anomaly_count"], 1)
            self.assertTrue(summary["suspected_miss_frames"])
            self.assertIn("suspected_miss", summary["frame_anomaly_distribution"])

            # --- 产物落盘 ---
            for name in (
                "fruits_manifest.json",
                "inspection_report.json",
                "review_queue.json",
                "yield_forecast_curve.png",
                "yield_heatmap.png",
            ):
                path = out / name
                self.assertTrue(path.is_file(), f"缺少产物 {name}")
                self.assertGreater(path.stat().st_size, 0)
            self.assertTrue((out / "review_cards").is_dir())

            # --- 清单保持上游契约（重量留空）---
            manifest = json.loads(
                (out / "fruits_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["fruit_count"], 3)
            self.assertTrue(
                all(item["weight_low_g"] is None for item in manifest["fruits"])
            )
            self.assertIn("track_diagnostics", manifest)

            # --- 报告无损回读 ---
            restored = InspectionReport.load_json(out / "inspection_report.json")
            self.assertEqual(len(restored.fruits), 3)
            self.assertEqual(len(restored.forecasts), 15)
            self.assertEqual(
                {k: v.fruit_count for k, v in restored.layer_summaries.items()},
                {"L1": 1, "L2": 1, "L3": 1},
            )
            self.assertAlmostEqual(
                sum(r.weight_low_g for r in restored.fruits),
                sum(r.weight_low_g for r in report.fruits),
                places=6,
            )

    def test_run_returns_report_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = StrawberryYieldPipeline(
                self.config, segmenter=PanningMockSegmenter()
            )
            report = pipeline.run(frames=self.frames)
            self.assertIsInstance(report, InspectionReport)
            self.assertEqual(len(pipeline.last_artifacts["forecasts"]), 15)
            self.assertIn("heatmap", pipeline.last_artifacts)
            self.assertIn("review_summary", pipeline.last_artifacts)
            self.assertEqual(pipeline.last_artifacts["paths"], {})

            artifacts = pipeline.run_with_artifacts(frames=self.frames)
            self.assertIs(artifacts["report"], pipeline.last_artifacts["report"])

    def test_max_frames_and_stride(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = StrawberryYieldPipeline(
                self.config, segmenter=PanningMockSegmenter()
            )
            report = pipeline.run(
                frames=self.frames, max_frames=4, output_dir=Path(tmp)
            )
            self.assertEqual(len(report.fruits), 3)

            # 抽帧步长只改变处理帧数，不改变产物结构
            sparse = pipeline.run(frames=self.frames, frame_stride=2, max_frames=2)
            self.assertLessEqual(len(sparse.fruits), 3)
            self.assertEqual(len(sparse.forecasts), 15)

    def test_manifest_mode_produces_identical_downstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "第一段"
            report, artifacts = self._run(out, retain_frames=False)
            downstream = StrawberryYieldPipeline(self.config)
            report2 = downstream.run_from_manifest(
                out / "fruits_manifest.json", output_dir=Path(tmp) / "第二段"
            )
            self.assertEqual(len(report.fruits), len(report2.fruits))
            self.assertEqual(len(report.forecasts), len(report2.forecasts))
            for left, right in zip(report.fruits, report2.fruits):
                self.assertEqual(left.track_id, right.track_id)
                self.assertAlmostEqual(left.weight_low_g, right.weight_low_g, places=6)
                self.assertAlmostEqual(left.weight_high_g, right.weight_high_g, places=6)
            # 清单里带着 track_diagnostics，复核结论应完全复现
            self.assertEqual(
                {r.track_id: r.needs_review for r in report.fruits},
                {r.track_id: r.needs_review for r in report2.fruits},
            )
            self.assertTrue((Path(tmp) / "第二段" / "yield_heatmap.png").is_file())

    def test_missing_segmenter_raises(self):
        pipeline = StrawberryYieldPipeline(self.config)
        with self.assertRaises(RuntimeError):
            pipeline.run(frames=self.frames)

    def test_missing_source_raises(self):
        pipeline = StrawberryYieldPipeline(self.config, segmenter=PanningMockSegmenter())
        with self.assertRaises(ValueError):
            pipeline.run()

    def test_vis_video_requires_output_dir(self):
        pipeline = StrawberryYieldPipeline(self.config, segmenter=PanningMockSegmenter())
        with self.assertRaises(ValueError):
            pipeline.run(frames=self.frames[:2], write_vis_video=True)

    def test_export_before_run_raises(self):
        pipeline = StrawberryYieldPipeline(self.config)
        with self.assertRaises(RuntimeError):
            pipeline.export_artifacts("outputs/_never")

    def test_vis_video_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "带视频"
            pipeline = StrawberryYieldPipeline(
                self.config, segmenter=PanningMockSegmenter()
            )
            report = pipeline.run(
                frames=self.frames, output_dir=out, write_vis_video=True, retain_frames=True
            )
            self.assertEqual(len(report.fruits), 3)
            vis = pipeline.last_artifacts["paths"].get("vis_video")
            self.assertIsNotNone(vis)
            self.assertTrue(Path(vis).is_file())


# --------------------------------------------------------------------------- #
# 5. 清单解耦模式 + 中文路径
# --------------------------------------------------------------------------- #
class ManifestModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_pipeline_config()

    def _write_manifest(self, root: Path) -> Path:
        records = [
            make_record(11, layer="L1", area=4200.0, occlusion=0.05, score=0.88),
            make_record(
                12, layer="L1", area=3600.0, occlusion=0.20, score=0.55,
                stage=RipenessStage.TURNING,
            ),
            make_record(
                13, layer="L2", area=3300.0, occlusion=0.10, score=0.18,
                stage=RipenessStage.GREEN,
            ),
            make_record(14, layer="L3", area=6100.0, occlusion=0.48, score=0.62),
        ]
        manifest = {
            "pipeline_version": "0.6.0-step6",
            "room_id": "R01",
            "created_at": "2026-11-29T12:00:00",
            "frames_processed": 120,
            "fruit_count": len(records),
            "fruits": [r.to_dict() for r in records],
            "tracking_statistics": {"frames_processed": 120, "records_count": len(records)},
            "track_diagnostics": [
                make_diag(11),
                make_diag(12),
                make_diag(13, hits=2),
                make_diag(14, ended_mid=True),
            ],
        }
        root.mkdir(parents=True, exist_ok=True)
        path = root / "果实清单.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def test_run_from_manifest_chinese_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "中文目录"
            manifest_path = self._write_manifest(root)
            out = root / "下游产物"
            pipeline = StrawberryYieldPipeline(self.config)
            report = pipeline.run_from_manifest(manifest_path, output_dir=out)

            self.assertEqual(len(report.fruits), 4)
            self.assertEqual(len(report.forecasts), 15)
            for name in (
                "fruits_manifest.json",
                "inspection_report.json",
                "review_queue.json",
                "yield_forecast_curve.png",
                "yield_heatmap.png",
            ):
                self.assertTrue((out / name).is_file(), f"缺少产物 {name}")

            summary = pipeline.last_artifacts["review_summary"]
            self.assertEqual(summary["total_fruits"], 4)
            # 13 短命轨迹 + 14 画面中央断轨 + 14 高遮挡
            self.assertGreaterEqual(summary["needs_review_count"], 2)
            self.assertIn("unstable_track", summary["reason_distribution"])
            self.assertIn("mid_screen_track_drop", summary["reason_distribution"])

            restored = InspectionReport.load_json(out / "inspection_report.json")
            self.assertEqual(len(restored.fruits), 4)
            self.assertEqual(sum(1 for r in restored.fruits if r.needs_review), summary["needs_review_count"])

    def test_run_from_manifest_accepts_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = self._write_manifest(Path(tmp))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pipeline = StrawberryYieldPipeline(self.config)
            report = pipeline.run_from_manifest(manifest)
            self.assertEqual(len(report.fruits), 4)

    def test_missing_manifest_raises(self):
        pipeline = StrawberryYieldPipeline(self.config)
        with self.assertRaises(FileNotFoundError):
            pipeline.run_from_manifest("不存在的清单.json")

    def test_bad_manifest_row_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(
                json.dumps({"fruits": [{"track_id": -1}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            pipeline = StrawberryYieldPipeline(self.config)
            with self.assertRaises(ValueError):
                pipeline.run_from_manifest(path)


# --------------------------------------------------------------------------- #
# 6. 统一 CLI
# --------------------------------------------------------------------------- #
class CliTest(unittest.TestCase):
    def test_parser_requires_exactly_one_mode(self):
        # argparse 会把 usage 打到 stderr，测试里屏蔽掉避免干扰输出
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_parser().parse_args([])
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["--source", "a.mp4", "--manifest", "b.json"])

    def test_video_mode_requires_weights(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["--source", "demo.mp4", "--output-dir", "outputs/_never"])
        self.assertIn("--weights", str(ctx.exception))

    def test_video_mode_rejects_missing_weights(self):
        with self.assertRaises(SystemExit) as ctx:
            main(
                [
                    "--source", "demo.mp4",
                    "--weights", "weights/不存在.pt",
                    "--output-dir", "outputs/_never",
                ]
            )
        self.assertIn("不自动下载", str(ctx.exception))

    def test_manifest_mode_runs_and_prints_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "命令行"
            manifest = ManifestModeTest()._write_manifest(root)
            out = root / "产物"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    ["--manifest", str(manifest), "--output-dir", str(out), "--no-cards"]
                )
            self.assertEqual(code, 0)
            text = buffer.getvalue()
            self.assertIn("路线 A 巡检摘要", text)
            self.assertIn("去重果数", text)
            self.assertIn("成熟度分布", text)
            self.assertIn("需农艺员复核", text)
            self.assertIn("疑似漏检帧", text)
            self.assertTrue((out / "inspection_report.json").is_file())

    def test_format_summary_handles_empty(self):
        report = InspectionReport(
            inspection_id="INSP-EMPTY", room_id="R01", created_at="2026-11-29T00:00:00"
        )
        text = format_summary(report, {})
        self.assertIn("去重果数        : 0 颗", text)
        self.assertIn("0.0-0.0 g", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
