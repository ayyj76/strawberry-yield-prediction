"""Step 4 离线单元测试：跨帧追踪 / CMC 消融 / Top-K 最佳帧 / 空间归属。

所有帧与检测均在内存中用 NumPy + OpenCV 合成，零外部视频、零权重、零联网；
追踪器本身只依赖 numpy / cv2 / 标准库。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

# 允许以 `py -3.10 tests/test_tracker.py` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.segmenter import load_pipeline_config
from src.schemas import FrameDetection, FruitRecord, RipenessStage
from src.tracking import (
    BaseTracker,
    CmcBestFrameTracker,
    TrackState,
    compute_iou,
    hungarian_min_cost,
    min_cost_matches,
    transform_bbox,
)
from scripts.infer_tracking import (
    build_manifest,
    build_parser,
    cumulative_counts,
    draw_layer_lines,
    draw_tracking_overlay,
    iter_injected_frames,
    open_frame_source,
    run_tracking,
    summarize_records,
)

# --------------------------------------------------------------------------- #
# 通用测试夹具
# --------------------------------------------------------------------------- #
def make_config(**tracking_overrides: Any) -> Dict[str, Any]:
    """取真实 pipeline.yaml，逐项覆盖 tracking 段参数（便于消融）。"""
    config = load_pipeline_config()
    tracking = dict(config["tracking"])
    for key, value in tracking_overrides.items():
        if key == "top_k":
            tracking["best_frame"] = dict(tracking["best_frame"])
            tracking["best_frame"]["top_k"] = value
        elif key == "weights":
            tracking["best_frame"] = dict(tracking["best_frame"])
            tracking["best_frame"]["weights"] = dict(value)
        else:
            tracking[key] = value
    config["tracking"] = tracking
    return config


def make_tracker(**tracking_overrides: Any) -> CmcBestFrameTracker:
    """按覆盖参数构造追踪器。"""
    return CmcBestFrameTracker(make_config(**tracking_overrides))


def make_detection(
    frame_idx: int,
    bbox: Sequence[float],
    *,
    area: float = 400.0,
    conf: float = 0.90,
    occ: float = 0.02,
    truncated: bool = False,
    score: float = 0.90,
    stage: RipenessStage = RipenessStage.RIPE,
) -> FrameDetection:
    """构造一条合法的 FrameDetection（全部字段触发契约校验）。"""
    return FrameDetection(
        frame_idx=int(frame_idx),
        bbox_xyxy=tuple(float(v) for v in bbox),
        pixel_area=float(area),
        seg_conf=float(conf),
        ripeness_stage=stage,
        ripeness_score=float(score),
        occlusion_ratio=float(occ),
        is_truncated=bool(truncated),
    )


def centered_box(cx: float, cy: float, half: float = 20.0) -> Tuple[float, ...]:
    """以中心点构造方形 bbox。"""
    return (cx - half, cy - half, cx + half, cy + half)


def blank_frames(count: int, h: int = 300, w: int = 400) -> List[np.ndarray]:
    """无纹理空白帧（CMC 应安全退化为单位矩阵）。"""
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(count)]


def make_pan_frames(
    n: int = 8,
    pan: int = 36,
    w: int = 480,
    h: int = 240,
    fruit_x0: int = 380,
    seed: int = 11,
) -> Tuple[List[np.ndarray], List[Tuple[float, ...]]]:
    """构造「带非周期纹理背景 + 巡检水平平移」的合成视频帧。

    相机每帧右移 ``pan`` px，世界坐标固定的草莓在画面中每帧左移 ``pan`` px。
    返回 ``(frames, boxes)``，boxes 为每帧草莓的真实 bbox。
    使用非周期随机块纹理，避免 LK 把 36px 平移误锁到周期性混叠位置。
    """
    rng = np.random.default_rng(seed)
    # 世界纹理宽度固定，保证 n 取不同值时前缀纹理完全一致（测试可复现）
    world_w = w + pan * 16 + 80
    if n > 16:
        raise ValueError("合成序列过长，请增大 world_w 的基准帧数")
    base = np.full((h, world_w), 90, dtype=np.uint8)
    for _ in range(1400):
        x = int(rng.integers(0, world_w))
        y = int(rng.integers(0, h))
        color = int(rng.integers(20, 235))
        size = int(rng.integers(2, 11))
        if rng.random() < 0.5:
            cv2.rectangle(base, (x, y), (x + size, y + size), color, -1)
        else:
            cv2.circle(base, (x, y), max(1, size // 2), color, -1)
    base = cv2.GaussianBlur(base, (3, 3), 0)

    frames: List[np.ndarray] = []
    boxes: List[Tuple[float, ...]] = []
    for k in range(n):
        frame = cv2.cvtColor(base[:, k * pan: k * pan + w], cv2.COLOR_GRAY2BGR)
        cx = fruit_x0 - k * pan
        cv2.circle(frame, (cx, h // 2), 18, (20, 25, 170), -1)
        frames.append(frame)
        boxes.append(centered_box(float(cx), float(h // 2), 20.0))
    return frames, boxes


# =========================================================================== #
# 1. 配置与接口契约
# =========================================================================== #
class TestStep4Config(unittest.TestCase):
    def test_version_and_tracking_tunables_present(self):
        config = load_pipeline_config()
        self.assertTrue(config["version"].startswith("0."))
        self.assertGreaterEqual(int(config["version"].split("-step")[-1]), 4)
        tracking = config["tracking"]
        for key in (
            "enable_cmc", "cmc_downscale", "cmc_max_corners",
            "high_conf_thresh", "low_conf_thresh", "iou_match_thresh",
            "min_hits", "max_age", "room_id", "layer_y_splits",
            "zone_frame_span",
        ):
            self.assertIn(key, tracking, f"缺少可调参数 {key}")
        self.assertTrue(tracking["enable_cmc"])
        self.assertAlmostEqual(tracking["cmc_downscale"], 0.5)
        self.assertEqual(tracking["cmc_max_corners"], 200)
        self.assertAlmostEqual(tracking["high_conf_thresh"], 0.5)
        self.assertAlmostEqual(tracking["low_conf_thresh"], 0.15)
        self.assertAlmostEqual(tracking["iou_match_thresh"], 0.3)
        self.assertEqual(tracking["min_hits"], 3)
        self.assertEqual(tracking["max_age"], 15)
        self.assertEqual(tracking["room_id"], "R01")
        self.assertEqual(tracking["layer_y_splits"], [0.33, 0.67])
        self.assertEqual(tracking["zone_frame_span"], 150)

    def test_best_frame_top_k_and_quality_weights(self):
        best = load_pipeline_config()["tracking"]["best_frame"]
        self.assertEqual(best["top_k"], 3)
        weights = best["weights"]
        for key in ("not_truncated", "low_occlusion", "center", "seg_conf"):
            self.assertIn(key, weights)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_previous_sections_untouched(self):
        """Step 1~3 的配置与阈值不得被本步骤破坏。"""
        config = load_pipeline_config()
        rip = config["perception"]["ripeness"]
        self.assertAlmostEqual(rip["green_max"], 0.35)
        self.assertAlmostEqual(rip["turning_max"], 0.75)
        self.assertTrue(rip["enable_anti_glare"])
        self.assertAlmostEqual(rip["w_hsv_red"] + rip["w_lab_a"], 1.0)
        self.assertEqual(config["runtime"]["imgsz"], 640)
        self.assertEqual(config["train"]["batch"], 8)
        # Step 5 起下游占位段被真实实现段替换，此处只校验接口契约仍可用
        self.assertIn("weight_estimator", config["downstream"])
        self.assertIn("forecaster", config["downstream"])

    def test_tracker_satisfies_base_interface(self):
        self.assertTrue(issubclass(CmcBestFrameTracker, BaseTracker))
        tracker = CmcBestFrameTracker.from_config()
        for method in (
            "compensate_camera_motion", "associate", "select_best_frame", "track"
        ):
            self.assertTrue(callable(getattr(tracker, method)))
        self.assertEqual(tracker.min_hits, 3)
        self.assertEqual(tracker.max_age, 15)
        self.assertEqual(tracker.best_frame_top_k, 3)

    def test_base_tracker_still_abstract(self):
        with self.assertRaises(TypeError):
            BaseTracker()

    def test_fruit_record_downstream_fields_still_optional(self):
        record = FruitRecord(
            track_id=1, room_id="R01", layer_id="L1", zone_id="Z01",
            best_frame_idx=0, pixel_area=100.0, occlusion_ratio=0.0,
            ripeness_stage=RipenessStage.RIPE, ripeness_score=0.9,
        )
        self.assertIsNone(record.weight_low_g)
        self.assertIsNone(record.weight_high_g)
        self.assertFalse(record.needs_review)
        self.assertEqual(record.review_reasons, [])


# =========================================================================== #
# 2. 几何工具与最小代价分配（纯函数）
# =========================================================================== #
class TestGeometryAndAssignment(unittest.TestCase):
    def test_iou_values(self):
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        # 40px 宽的框平移 36px：交 4px / 并 76px，近似 0
        self.assertLess(compute_iou((0, 0, 40, 40), (36, 0, 76, 40)), 0.06)
        self.assertAlmostEqual(compute_iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)

    def test_transform_bbox_translation_and_scale(self):
        bbox = (10.0, 20.0, 50.0, 60.0)
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(transform_bbox(bbox, identity), bbox)
        shift = np.array([[1.0, 0.0, -36.0], [0.0, 1.0, 5.0]])
        self.assertEqual(transform_bbox(bbox, shift), (-26.0, 25.0, 14.0, 65.0))
        zoom = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        self.assertEqual(transform_bbox((1, 1, 3, 3), zoom), (2.0, 2.0, 6.0, 6.0))

    def test_hungarian_optimal_on_square_and_rectangular(self):
        cost = np.array([[0.1, 0.9, 0.8], [0.8, 0.2, 0.7], [0.7, 0.6, 0.3]])
        self.assertEqual(hungarian_min_cost(cost), [(0, 0), (1, 1), (2, 2)])
        # 行多于列 / 列多于行
        self.assertEqual(len(hungarian_min_cost(np.ones((4, 2)))), 2)
        self.assertEqual(len(hungarian_min_cost(np.ones((2, 4)))), 2)
        self.assertEqual(hungarian_min_cost(np.zeros((0, 3))), [])

    def test_min_cost_matches_scipy_and_pure_agree(self):
        cost = np.array([[0.1, 0.9], [0.8, 0.2]])
        scipy_pairs = min_cost_matches(cost, 0.5, prefer_scipy=True)
        pure_pairs = min_cost_matches(cost, 0.5, prefer_scipy=False)
        self.assertEqual(scipy_pairs, [(0, 0), (1, 1)])
        self.assertEqual(pure_pairs, scipy_pairs)

    def test_min_cost_matches_threshold_gate(self):
        # 所有候选 IoU 不达标（cost 全 > 0.7）时不应产生任何匹配
        cost = np.full((2, 2), 0.95)
        self.assertEqual(min_cost_matches(cost, 0.7, prefer_scipy=False), [])
        self.assertEqual(min_cost_matches(cost, 0.7, prefer_scipy=True), [])
        self.assertEqual(min_cost_matches(np.zeros((0, 0)), 0.7), [])


# =========================================================================== #
# 3. 相机运动补偿 CMC
# =========================================================================== #
class TestCameraMotionCompensation(unittest.TestCase):
    def test_identity_when_disabled_or_no_frame_or_blank(self):
        frames, _ = make_pan_frames(n=3)
        disabled = make_tracker(enable_cmc=False)
        matrix = disabled.compensate_camera_motion(frames[0], frames[1])
        np.testing.assert_allclose(matrix, np.array([[1, 0, 0], [0, 1, 0]]))
        enabled = make_tracker(enable_cmc=True)
        for prev, curr in ((None, frames[0]), (frames[0], None), (None, None)):
            np.testing.assert_allclose(
                enabled.compensate_camera_motion(prev, curr),
                np.array([[1, 0, 0], [0, 1, 0]]),
            )
        blank_a, blank_b = blank_frames(2, h=120, w=160)
        np.testing.assert_allclose(
            enabled.compensate_camera_motion(blank_a, blank_b),
            np.array([[1, 0, 0], [0, 1, 0]]),
        )

    def test_identical_frames_give_identity(self):
        frames, _ = make_pan_frames(n=2)
        tracker = make_tracker()
        matrix = tracker.compensate_camera_motion(frames[0], frames[0])
        np.testing.assert_allclose(matrix[:, :2], np.eye(2), atol=1e-2)
        self.assertLess(abs(float(matrix[0, 2])), 1.0)

    def test_panning_estimated_as_negative_translation(self):
        frames, _ = make_pan_frames(n=8, pan=36)
        tracker = make_tracker()
        for k in range(1, len(frames)):
            matrix = tracker.compensate_camera_motion(frames[k - 1], frames[k])
            self.assertAlmostEqual(float(matrix[0, 2]), -36.0, delta=3.0,
                                   msg=f"帧 {k} 水平位移估计偏差过大")
            self.assertLess(abs(float(matrix[1, 2])), 2.0)
            np.testing.assert_allclose(matrix[:, :2], np.eye(2), atol=0.05)

    def test_cmc_propagates_track_prediction(self):
        frames, boxes = make_pan_frames(n=3)
        tracker = make_tracker(enable_cmc=False)
        tracker.update([make_detection(0, boxes[0])], frames[0], 0)
        predicted = tracker._tracks[1].predicted_bbox
        self.assertEqual(predicted, boxes[0])

        tracker_on = make_tracker(enable_cmc=True)
        tracker_on.update([make_detection(0, boxes[0])], frames[0], 0)
        result = tracker_on.update([], frames[1], 1)
        projected = tracker_on._tracks[1].predicted_bbox
        self.assertTrue(result.cmc_applied)
        self.assertAlmostEqual(projected[0], boxes[1][0], delta=3.0)


# =========================================================================== #
# 4. CMC 消融（核心亮点）
# =========================================================================== #
class TestCmcAblation(unittest.TestCase):
    def setUp(self):
        self.frames, self.boxes = make_pan_frames(n=8, pan=36)
        self.dets = [make_detection(k, b) for k, b in enumerate(self.boxes)]

    def test_raw_adjacent_iou_near_zero(self):
        """前置条件：不补偿时相邻帧原始 IoU 几乎为 0。"""
        for k in range(1, len(self.boxes)):
            self.assertLess(compute_iou(self.boxes[k - 1], self.boxes[k]), 0.06)

    def _run(self, cmc: bool, min_hits: int):
        tracker = make_tracker(enable_cmc=cmc, min_hits=min_hits)
        assoc = tracker.associate(self.dets, self.frames)
        records = tracker.finalize({"room_id": "R01"})
        return tracker, assoc, records

    def test_cmc_on_keeps_single_id_and_zero_count_error(self):
        tracker, assoc, records = self._run(True, 3)
        self.assertEqual(len(assoc), 1, "开启 CMC 时 8 帧应归为同一条轨迹")
        self.assertEqual(len(records), 1)
        self.assertEqual(tracker.cmc_applied_frames, 7)
        self.assertEqual(tracker.cmc_estimated_frames, 7)
        self.assertEqual(tracker.get_tracking_statistics()["records_count"], 1)
        record = records[0]
        self.assertEqual(record.track_id, 1)
        self.assertEqual(record.room_id, "R01")
        self.assertIsNone(record.weight_low_g)
        # 唯一轨迹 = IDSW 0，计数误差 0%
        id_switch = len(assoc) - 1
        count_error = abs(len(records) - 1) / 1.0
        self.assertEqual(id_switch, 0)
        self.assertEqual(count_error, 0.0)
        self.assertEqual(tracker.get_track_diagnostics()[0]["hit_count"], 8)

    def test_cmc_off_causes_id_breaks_and_duplicate_count(self):
        """关闭 CMC 且 min_hits=1 时，每帧都新建 ID -> 重复计数。"""
        _, assoc, records = self._run(False, 1)
        self.assertEqual(len(assoc), len(self.frames))
        self.assertEqual(len(records), len(self.frames))
        self.assertEqual(len({r.track_id for r in records}), len(self.frames))
        id_switch = len(assoc) - 1
        self.assertEqual(id_switch, 7)
        self.assertAlmostEqual((len(records) - 1) / 1.0, 7.0)

    def test_cmc_off_with_default_min_hits_is_undercounted(self):
        """默认 min_hits=3 下，ID 断裂使每条短命轨迹被幽灵过滤 -> 全部漏计。"""
        _, assoc, records = self._run(False, 3)
        self.assertEqual(len(assoc), 8)
        self.assertEqual(len(records), 0)
        self.assertAlmostEqual(abs(len(records) - 1) / 1.0, 1.0)

    def test_cmc_disabled_flag_in_statistics(self):
        tracker, _, _ = self._run(False, 1)
        stats = tracker.get_tracking_statistics()
        self.assertEqual(stats["cmc_applied_frames"], 0)
        self.assertEqual(stats["cmc_estimated_frames"], 0)


# =========================================================================== #
# 5. 两阶段关联、生命周期与幽灵过滤
# =========================================================================== #
class TestAssociationLifecycle(unittest.TestCase):
    def test_short_occlusion_keeps_same_track_id(self):
        """连续消失 4 帧（< max_age=15）后重现，仍为同一 ID，只输出 1 条记录。"""
        bbox = centered_box(200, 150)
        dets = [make_detection(k, bbox) for k in (0, 1, 2, 3, 8, 9, 10, 11)]
        tracker = make_tracker()
        assoc = tracker.associate(dets, [])
        records = tracker.finalize({})
        self.assertEqual(len(assoc), 1)
        self.assertEqual(len(records), 1)
        diag = tracker.get_track_diagnostics()[0]
        self.assertEqual(diag["hit_count"], 8)
        self.assertEqual(diag["max_missed_streak"], 4)
        self.assertEqual(diag["missed_count"], 0)
        self.assertEqual(diag["state"], TrackState.CONFIRMED.value)
        self.assertEqual(records[0].track_id, 1)

    def test_disappearance_longer_than_max_age_creates_new_track(self):
        bbox = centered_box(200, 150)
        dets = [make_detection(k, bbox) for k in (0, 1, 2, 9, 10, 11)]
        tracker = make_tracker(max_age=2)
        assoc = tracker.associate(dets, [])
        records = tracker.finalize({})
        self.assertEqual(len(assoc), 2)
        self.assertEqual(len(records), 2)
        self.assertEqual({r.track_id for r in records}, {1, 2})

    def test_ghost_tracks_below_min_hits_are_dropped(self):
        real = centered_box(100, 150)
        ghost = centered_box(320, 150)
        dets = [make_detection(k, real) for k in range(5)]
        dets += [make_detection(k, ghost, conf=0.8) for k in (2, 3)]
        tracker = make_tracker()
        assoc = tracker.associate(dets, [])
        records = tracker.finalize({})
        self.assertEqual(len(assoc), 2)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].track_id, 1)
        diag = {d["track_id"]: d for d in tracker.get_track_diagnostics()}
        self.assertTrue(diag[1]["confirmed"])
        self.assertFalse(diag[2]["confirmed"])
        self.assertEqual(diag[2]["hit_count"], 2)
        self.assertEqual(diag[2]["state"], TrackState.CLOSED.value)

    def test_low_confidence_second_stage_rescues_track(self):
        bbox = centered_box(200, 150)
        seq = [
            make_detection(0, bbox, conf=0.9),
            make_detection(1, bbox, conf=0.9),
            make_detection(2, bbox, conf=0.9),
            make_detection(3, bbox, conf=0.30, area=350.0),  # 低置信被遮挡观测
            make_detection(4, bbox, conf=0.9),
        ]
        tracker = make_tracker()
        frame_results = [
            tracker.update([d], None, d.frame_idx) for d in seq
        ]
        records = tracker.finalize({})
        self.assertEqual(frame_results[3].matched_low, 1)
        self.assertEqual(frame_results[3].track_ids, (1,))
        self.assertEqual(len(records), 1)
        self.assertEqual(len(tracker.associate(seq, [])), 1)
        self.assertEqual(len(tracker._tracks), 1)

    def test_low_conf_detection_alone_never_creates_track(self):
        bbox = centered_box(200, 150)
        low = [make_detection(k, bbox, conf=0.30) for k in range(5)]
        tracker = make_tracker()
        self.assertEqual(tracker.associate(low, []), {})
        self.assertEqual(tracker.finalize({}), [])

    def test_detection_below_low_conf_thresh_is_ignored(self):
        bbox = centered_box(200, 150)
        noise = [make_detection(k, bbox, conf=0.05) for k in range(5)]
        tracker = make_tracker()
        result = tracker.update(noise[:1], None, 0)
        self.assertEqual(result.track_ids, (None,))
        self.assertEqual(tracker.finalize({}), [])

    def test_track_state_transitions(self):
        tracker = make_tracker(max_age=2)
        bbox = centered_box(200, 150)
        tracker.update([make_detection(0, bbox)], None, 0)
        self.assertEqual(tracker._tracks[1].state, TrackState.TENTATIVE)
        tracker.update([make_detection(1, bbox)], None, 1)
        self.assertEqual(tracker._tracks[1].state, TrackState.TENTATIVE)
        tracker.update([make_detection(2, bbox)], None, 2)
        self.assertEqual(tracker._tracks[1].state, TrackState.CONFIRMED)
        tracker.update([], None, 3)
        self.assertEqual(tracker._tracks[1].state, TrackState.LOST)
        tracker.update([], None, 4)
        tracker.update([], None, 5)
        self.assertEqual(tracker._tracks[1].state, TrackState.CLOSED)

    def test_update_result_track_ids_align_with_detections(self):
        tracker = make_tracker(min_hits=1)
        a, b = centered_box(80, 150), centered_box(300, 150)
        result = tracker.update(
            [make_detection(0, a), make_detection(0, b, conf=0.05)], None, 0
        )
        self.assertEqual(result.frame_idx, 0)
        self.assertEqual(result.track_ids, (1, None))
        self.assertEqual(result.new_track_ids, (1,))
        self.assertEqual(result.matched_high, 0)
        self.assertEqual(result.to_dict()["frame_idx"], 0)

    def test_associate_empty_inputs(self):
        tracker = make_tracker()
        self.assertEqual(tracker.associate([], []), {})
        self.assertEqual(tracker.finalize({}), [])
        self.assertEqual(tracker.get_track_diagnostics(), [])

    def test_reset_makes_tracker_reusable(self):
        tracker = make_tracker()
        bbox = centered_box(200, 150)
        tracker.track([make_detection(k, bbox) for k in range(4)], [], {})
        self.assertEqual(len(tracker.records), 1)
        tracker.reset()
        self.assertEqual(tracker._tracks, {})
        self.assertEqual(tracker.records, [])
        self.assertEqual(len(tracker.track([make_detection(k, bbox) for k in range(4)], [], {})), 1)
        self.assertEqual(next(iter(tracker._tracks)), 1)


# =========================================================================== #
# 6. Top-K 最佳观测帧
# =========================================================================== #
class TestBestFrameSelection(unittest.TestCase):
    H, W = 300, 400

    def _sequence(self) -> Tuple[List[FrameDetection], List[np.ndarray]]:
        """入画残缺(0-2) -> 中心完整(3-5) -> 离画遮挡(6-8)。

        bbox 缓慢右移 25px/帧，保证相邻 IoU 约 0.73，可在无 CMC 时正常关联。
        """
        dets: List[FrameDetection] = []
        for k in range(9):
            x1 = 25.0 * k
            bbox = (x1, 70.0, x1 + 160.0, 230.0)
            if k <= 2:
                dets.append(make_detection(
                    k, bbox, area=180.0, conf=0.70, occ=0.45,
                    truncated=True, score=0.55, stage=RipenessStage.TURNING,
                ))
            elif k <= 5:
                dets.append(make_detection(
                    k, bbox, area=520.0, conf=0.95, occ=0.02,
                    truncated=False, score=0.92, stage=RipenessStage.RIPE,
                ))
            else:
                dets.append(make_detection(
                    k, bbox, area=220.0, conf=0.65, occ=0.50,
                    truncated=True, score=0.60, stage=RipenessStage.TURNING,
                ))
        return dets, blank_frames(9, self.H, self.W)

    def test_quality_prefers_untruncated_low_occlusion_center_frame(self):
        tracker = make_tracker()
        tracker.set_frame_shape((self.H, self.W))
        dets, _ = self._sequence()
        scores = [tracker.quality_score(d) for d in dets]
        self.assertGreater(min(scores[3:6]), max(scores[:3] + scores[6:]))
        best = tracker.select_best_frame(dets)
        self.assertEqual(best.frame_idx, 5)
        self.assertAlmostEqual(best.pixel_area, 520.0)

    def test_top_k_median_locks_center_frames_not_all_frame_average(self):
        dets, frames = self._sequence()
        tracker = make_tracker(top_k=3)
        records = tracker.track(dets, frames, {"room_id": "R01"})
        self.assertEqual(len(records), 1)
        record = records[0]
        summary = tracker.summarize(tracker._tracks[1].observations)
        self.assertEqual(sorted(summary.top_k_frame_indices), [3, 4, 5])
        self.assertAlmostEqual(record.pixel_area, 520.0, places=4)
        self.assertAlmostEqual(record.occlusion_ratio, 0.02, places=4)
        self.assertAlmostEqual(record.ripeness_score, 0.92, places=4)
        self.assertIs(record.ripeness_stage, RipenessStage.RIPE)
        self.assertEqual(record.best_frame_idx, 5)
        naive_mean = sum(d.pixel_area for d in dets) / len(dets)
        self.assertLess(naive_mean, 320.0)
        self.assertGreater(record.pixel_area, naive_mean * 1.6)
        # 三档标签由聚合分数重算，而非照抄单帧
        self.assertIs(record.ripeness_stage, tracker.stage_from_score(record.ripeness_score))

    def test_top_k_one_locks_single_best_frame_on_short_track(self):
        dets, frames = self._sequence()
        short = [dets[0], dets[4], dets[8]]
        tracker = make_tracker(top_k=1)
        records = tracker.track(short, blank_frames(9, self.H, self.W), {})
        # 三帧间隔大，IoU 不足，会断成 3 条短命轨迹 -> 用单轨迹 summarize 验证
        self.assertEqual(len(records), 0)
        summary = tracker.summarize(short)
        self.assertEqual(summary.top_k_frame_indices, (4,))
        self.assertAlmostEqual(summary.pixel_area, 520.0)
        self.assertAlmostEqual(summary.occlusion_ratio, 0.02)
        self.assertEqual(summary.best_frame_idx, 4)
        self.assertEqual(len(summary.all_frame_quality_scores), 3)
        self.assertIsInstance(summary.to_dict(), dict)

    def test_quality_weights_configurable_and_stage_thresholds(self):
        dets, _ = self._sequence()
        only_center = make_tracker(weights={
            "not_truncated": 0.0, "low_occlusion": 0.0,
            "center": 1.0, "seg_conf": 0.0,
        })
        only_center.set_frame_shape((self.H, self.W))
        self.assertGreater(
            only_center.quality_score(dets[5]), only_center.quality_score(dets[0])
        )
        tracker = make_tracker()
        self.assertIs(tracker.stage_from_score(0.10), RipenessStage.GREEN)
        self.assertIs(tracker.stage_from_score(0.50), RipenessStage.TURNING)
        self.assertIs(tracker.stage_from_score(0.90), RipenessStage.RIPE)

    def test_select_best_frame_rejects_empty(self):
        with self.assertRaises(ValueError):
            make_tracker().select_best_frame([])
        with self.assertRaises(ValueError):
            make_tracker().summarize([])


# =========================================================================== #
# 7. 空间归属、诊断元数据与 JSON 往返
# =========================================================================== #
class TestSpatialDiagnosticsAndJson(unittest.TestCase):
    H, W = 300, 400

    def _layer_sequence(self):
        specs = [
            (0, 60.0, 45.0),    # 上层，帧 0~3
            (12, 200.0, 150.0), # 中层，帧 12~15
            (25, 340.0, 255.0), # 下层，帧 25~28
        ]
        dets: List[FrameDetection] = []
        for start, x, y in specs:
            for k in range(start, start + 4):
                dets.append(make_detection(k, centered_box(x, y)))
        return dets, blank_frames(29, self.H, self.W)

    def test_layer_and_zone_assignment(self):
        dets, frames = self._layer_sequence()
        tracker = make_tracker(zone_frame_span=10)
        records = tracker.track(dets, frames, {"room_id": "R01"})
        self.assertEqual(len(records), 3)
        by_layer = {r.layer_id: r for r in records}
        self.assertEqual(set(by_layer), {"L1", "L2", "L3"})
        self.assertEqual(by_layer["L1"].zone_id, "Z01")
        self.assertEqual(by_layer["L2"].zone_id, "Z02")
        self.assertEqual(by_layer["L3"].zone_id, "Z03")
        self.assertTrue(all(r.room_id == "R01" for r in records))
        self.assertEqual(sorted(r.track_id for r in records), [1, 2, 3])

    def test_layer_boundaries_and_zone_span(self):
        tracker = make_tracker(zone_frame_span=150)
        tracker.set_frame_shape((self.H, self.W))
        self.assertEqual(tracker.layer_id_for_bbox((0, 0, 10, 95)), "L1")
        self.assertEqual(tracker.layer_id_for_bbox((0, 100, 10, 200)), "L2")
        self.assertEqual(tracker.layer_id_for_bbox((0, 205, 10, 295)), "L3")
        self.assertEqual(tracker.zone_id_for_frame(0), "Z01")
        self.assertEqual(tracker.zone_id_for_frame(149), "Z01")
        self.assertEqual(tracker.zone_id_for_frame(150), "Z02")
        self.assertEqual(tracker.zone_id_for_frame(300), "Z03")

    def test_context_static_override(self):
        dets, frames = self._layer_sequence()
        tracker = make_tracker()
        records = tracker.track(
            dets, frames, {"room_id": "R99", "layer_id": "LX", "zone_id": "ZX"}
        )
        self.assertTrue(all(r.room_id == "R99" for r in records))
        self.assertTrue(all(r.layer_id == "LX" and r.zone_id == "ZX" for r in records))

    def test_diagnostics_marks_mid_screen_disappearance(self):
        bbox = centered_box(200, 150)
        dets = [make_detection(k, bbox) for k in range(4)]
        tracker = make_tracker()
        tracker.track(dets, blank_frames(11, self.H, self.W), {})
        diag = tracker.get_track_diagnostics()
        self.assertEqual(len(diag), 1)
        item = diag[0]
        self.assertTrue(item["ended_mid_screen"])
        self.assertEqual(item["first_frame_idx"], 0)
        self.assertEqual(item["last_frame_idx"], 3)
        self.assertEqual(item["hit_count"], 4)
        self.assertGreaterEqual(item["missed_count"], 1)
        self.assertAlmostEqual(item["mean_seg_conf"], 0.9)
        self.assertIsInstance(item["last_bbox_xyxy"], tuple)
        # 只读：修改返回副本不得影响内部状态
        item["hit_count"] = 999
        self.assertEqual(tracker.get_track_diagnostics()[0]["hit_count"], 4)

    def test_diagnostics_occlusion_gap_exposes_missed_streak(self):
        bbox = centered_box(200, 150)
        dets = [make_detection(k, bbox) for k in (0, 1, 2, 3, 8, 9, 10, 11)]
        tracker = make_tracker()
        tracker.track(dets, blank_frames(12, self.H, self.W), {})
        item = tracker.get_track_diagnostics()[0]
        self.assertEqual(item["max_missed_streak"], 4)
        self.assertFalse(item["ended_mid_screen"])
        self.assertEqual(item["last_frame_idx"], 11)

    def test_fruit_record_list_json_roundtrip(self):
        dets, frames = self._layer_sequence()
        records = make_tracker().track(dets, frames, {"room_id": "R01"})
        payload = json.loads(json.dumps([r.to_dict() for r in records], ensure_ascii=False))
        restored = [FruitRecord.from_dict(item) for item in payload]
        self.assertEqual(restored, records)
        self.assertEqual(
            FruitRecord.from_json(records[0].to_json()), records[0]
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "中文清单.json"
            target.write_text(
                json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            back = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual([FruitRecord.from_dict(x) for x in back], records)

    def test_records_leave_downstream_fields_empty(self):
        dets, frames = self._layer_sequence()
        for record in make_tracker().track(dets, frames, {}):
            self.assertIsNone(record.weight_low_g)
            self.assertIsNone(record.weight_high_g)
            self.assertFalse(record.needs_review)
            self.assertEqual(record.review_reasons, [])
            self.assertGreaterEqual(record.pixel_area, 0.0)
            self.assertTrue(0.0 <= record.occlusion_ratio <= 1.0)
            self.assertTrue(0.0 <= record.ripeness_score <= 1.0)

    def test_statistics_summary(self):
        dets, frames = self._layer_sequence()
        tracker = make_tracker()
        tracker.track(dets, frames, {})
        stats = tracker.get_tracking_statistics()
        self.assertEqual(stats["frames_processed"], 29)
        self.assertEqual(stats["confirmed_tracks"], 3)
        self.assertEqual(stats["records_count"], 3)
        self.assertEqual(stats["cmc_applied_frames"], 0)
        self.assertEqual(len(stats["last_cmc_matrix"]), 2)


# =========================================================================== #
# 8. 视频 / RTSP 追踪脚本（离线注入帧，零 VideoCapture / 零权重）
# =========================================================================== #
class _StubPerceptor:
    """按帧序号返回预设检测，模拟 SingleFramePerceptor 的输出契约。"""

    def __init__(self, script: Dict[int, List[FrameDetection]]):
        self.script = script

    def perceive(self, image_bgr: np.ndarray, frame_idx: int = 0) -> List[FrameDetection]:
        return list(self.script.get(int(frame_idx), []))


class TestTrackingScript(unittest.TestCase):
    H, W = 300, 400

    def _two_fruit_script(self, last_frame: int = 8) -> Dict[int, List[FrameDetection]]:
        upper = centered_box(100, 45)
        lower = centered_box(300, 255)
        script: Dict[int, List[FrameDetection]] = {}
        for k in range(last_frame + 1):
            script[k] = [
                make_detection(k, upper, conf=0.92, score=0.90, stage=RipenessStage.RIPE),
                make_detection(k, lower, conf=0.88, score=0.10, stage=RipenessStage.GREEN),
            ]
        return script

    def test_run_tracking_exports_manifest_and_layered_counts(self):
        frames = blank_frames(12, self.H, self.W)
        script = self._two_fruit_script()
        tracker = make_tracker(min_hits=3, zone_frame_span=10)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs"
            result = run_tracking(
                "dummy.mp4", out,
                perceptor=_StubPerceptor(script),
                tracker=tracker,
                frames=frames,
                write_video=False,
            )
            self.assertEqual(result["frames_processed"], 12)
            self.assertEqual(len(result["records"]), 2)
            self.assertTrue(result["json_path"].is_file())
            self.assertIsNone(result["video_path"])
            manifest = json.loads(result["json_path"].read_text(encoding="utf-8"))
            self.assertGreaterEqual(
                int(manifest["pipeline_version"].split("-step")[-1]), 4
            )
            self.assertEqual(manifest["fruit_count"], 2)
            self.assertEqual(manifest["summary"]["by_layer"], {"L1": 1, "L3": 1})
            self.assertEqual(manifest["summary"]["by_stage"]["ripe"], 1)
            self.assertEqual(manifest["summary"]["by_stage"]["green"], 1)
            self.assertEqual(manifest["room_id"], "R01")
            self.assertEqual(len(manifest["fruits"]), 2)
            self.assertEqual(len(manifest["frame_results"]), 12)
            self.assertEqual(len(manifest["track_diagnostics"]), 2)
            restored = [FruitRecord.from_dict(item) for item in manifest["fruits"]]
            self.assertEqual(restored, result["records"])
            self.assertTrue(all(r.weight_low_g is None for r in restored))
            self.assertEqual(len(result["track_meta"]), 2)
            self.assertEqual(result["frame_results"][0].frame_idx, 0)
            self.assertEqual(len(result["frame_results"][0].track_ids), 2)
            self.assertIn("去重草莓数", result["summary"])

    def test_frame_stride_and_max_frames(self):
        frames = blank_frames(20, self.H, self.W)
        bbox = centered_box(200, 150)
        script = {k: [make_detection(k, bbox)] for k in (0, 2, 4)}
        tracker = make_tracker(min_hits=2)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_tracking(
                "dummy.mp4", Path(tmp) / "out",
                perceptor=_StubPerceptor(script),
                tracker=tracker,
                frames=frames,
                frame_stride=2,
                max_frames=3,
                write_video=False,
            )
            self.assertEqual(result["frames_processed"], 3)
            self.assertEqual(
                [item.frame_idx for item in result["frame_results"]], [0, 2, 4]
            )
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["manifest"]["frame_stride"], 2)
            self.assertEqual(result["manifest"]["max_frames"], 3)

    def test_chinese_output_path_and_video_writing_tolerant(self):
        frames = blank_frames(5, 120, 160)
        bbox = centered_box(80, 60, 12.0)
        script = {k: [make_detection(k, bbox)] for k in range(5)}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "中文输出目录"
            result = run_tracking(
                "巡检视频.mp4", out,
                perceptor=_StubPerceptor(script),
                tracker=make_tracker(min_hits=3),
                frames=frames,
                write_video=True,
            )
            self.assertTrue(result["json_path"].is_file())
            manifest = json.loads(result["json_path"].read_text(encoding="utf-8"))
            self.assertEqual(manifest["source"], "巡检视频.mp4")
            self.assertEqual(manifest["fruit_count"], 1)
            video = result["video_path"]
            # VideoWriter 可能受本机编码器限制而跳过，两种结果都属合法
            self.assertTrue(video is None or Path(video).is_file())

    def test_run_tracking_refuses_missing_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                run_tracking(
                    "dummy.mp4", Path(tmp) / "out",
                    frames=blank_frames(3, self.H, self.W),
                    weights=Path(tmp) / "不存在的权重.pt",
                    write_video=False,
                )

    def test_open_frame_source_validation(self):
        with self.assertRaises(FileNotFoundError):
            open_frame_source("this_video_does_not_exist.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "note.txt"
            bad.write_text("not a video", encoding="utf-8")
            with self.assertRaises(ValueError):
                open_frame_source(bad)

    def test_iter_injected_frames_stride_and_limit(self):
        frames = blank_frames(10, 40, 40)
        self.assertEqual(
            [i for i, _ in iter_injected_frames(frames, 3, 2)], [0, 3]
        )
        self.assertEqual(
            [i for i, _ in iter_injected_frames(frames, 1, 0)],
            list(range(10)),
        )

    def test_overlay_drawing_and_cumulative_counts(self):
        tracker = make_tracker()
        tracker.set_frame_shape((self.H, self.W))
        frame = blank_frames(1, self.H, self.W)[0]
        lined = draw_layer_lines(frame, tracker)
        self.assertEqual(lined.shape, frame.shape)
        self.assertTrue(np.any(lined != frame))

        dets = [make_detection(0, centered_box(100, 45))]
        ids: List[Optional[int]] = [1]
        meta = {1: ("L1", RipenessStage.RIPE)}
        canvas = draw_tracking_overlay(frame, dets, ids, tracker, meta)
        self.assertEqual(canvas.shape, frame.shape)
        self.assertTrue(np.any(canvas != frame))
        by_layer, by_stage = cumulative_counts(meta)
        self.assertEqual(by_layer, {"L1": 1})
        self.assertEqual(by_stage, {"green": 0, "turning": 0, "ripe": 1})

    def test_summarize_and_build_manifest_with_empty_records(self):
        config = make_config()
        tracker = make_tracker()
        manifest = build_manifest(
            config, "demo.mp4", [], tracker,
            frame_stride=1, max_frames=0, frames_processed=0, frame_results=[],
        )
        self.assertEqual(manifest["fruit_count"], 0)
        self.assertEqual(manifest["fruits"], [])
        self.assertEqual(manifest["summary"]["by_layer"], {})
        self.assertGreaterEqual(
            int(manifest["pipeline_version"].split("-step")[-1]), 4
        )
        self.assertEqual(manifest["architecture"], "route_A_two_stage_decoupled")
        self.assertEqual(summarize_records([])["mean_pixel_area"], 0.0)

    def test_cli_parser_defaults_and_overrides(self):
        args = build_parser().parse_args(
            ["--source", "rtsp://127.0.0.1/live", "--frame-stride", "3",
             "--max-frames", "90", "--no-video", "--room-id", "R77"]
        )
        self.assertEqual(args.frame_stride, 3)
        self.assertEqual(args.max_frames, 90)
        self.assertTrue(args.no_video)
        self.assertEqual(args.room_id, "R77")
        defaults = build_parser().parse_args(["--source", "demo.mp4"])
        self.assertEqual(defaults.frame_stride, 1)
        self.assertEqual(defaults.max_frames, 0)
        self.assertFalse(defaults.no_video)


if __name__ == "__main__":
    unittest.main(verbosity=2)
