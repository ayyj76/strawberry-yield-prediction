"""Step 1 冒烟测试：核心解耦数据接口的字段校验与 JSON 序列化 / 反序列化。

仅依赖 Python 标准库，三种运行方式均可：

    py -3.10 tests/test_schemas.py
    py -3.10 -m unittest discover -s tests -v
    py -3.10 -m pytest tests/test_schemas.py -v      # 需额外安装 pytest
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

# 保证「直接执行脚本」时也能导入项目根下的 src 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas import (  # noqa: E402
    DailyForecast,
    FrameDetection,
    FruitRecord,
    InspectionReport,
    InstanceMask,
    LayerSummary,
    RipenessStage,
)


# --------------------------------------------------------------------------- #
# 测试数据工厂
# --------------------------------------------------------------------------- #
def make_detection(**overrides) -> FrameDetection:
    """构造一个合法的模拟单帧单果感知结果。"""
    kwargs = dict(
        frame_idx=12,
        bbox_xyxy=(10.0, 20.0, 80.0, 95.0),
        pixel_area=1832.5,
        seg_conf=0.91,
        ripeness_stage=RipenessStage.TURNING,
        ripeness_score=0.58,
        occlusion_ratio=0.12,
        is_truncated=False,
    )
    kwargs.update(overrides)
    return FrameDetection(**kwargs)


def make_record(**overrides) -> FruitRecord:
    """构造一个合法的模拟标准化果实状态清单记录。"""
    kwargs = dict(
        track_id=7,
        room_id="room_A",
        layer_id="L1",
        zone_id="Z1",
        best_frame_idx=12,
        pixel_area=1832.5,
        occlusion_ratio=0.12,
        ripeness_stage=RipenessStage.TURNING,
        ripeness_score=0.58,
        weight_low_g=14.2,
        weight_high_g=19.8,
        needs_review=False,
        review_reasons=[],
    )
    kwargs.update(overrides)
    return FruitRecord(**kwargs)


def make_report() -> InspectionReport:
    """构造一个含两层果实与两条预测的完整模拟巡检报告。"""
    fruits = [
        make_record(track_id=1, layer_id="L1", ripeness_stage=RipenessStage.GREEN,
                    ripeness_score=0.20, weight_low_g=10.0, weight_high_g=14.0),
        make_record(track_id=2, layer_id="L1", ripeness_stage=RipenessStage.RIPE,
                    ripeness_score=0.88, weight_low_g=20.0, weight_high_g=26.0,
                    needs_review=True, review_reasons=["high_occlusion"]),
        make_record(track_id=3, layer_id="L2", ripeness_stage=RipenessStage.TURNING,
                    ripeness_score=0.55, weight_low_g=15.0, weight_high_g=21.0),
    ]
    forecasts = [
        DailyForecast(day_offset=0, ripe_count=1, yield_low_g=20.0, yield_high_g=26.0),
        DailyForecast(day_offset=7, ripe_count=2, yield_low_g=35.0, yield_high_g=47.0),
        DailyForecast(day_offset=14, ripe_count=3, yield_low_g=45.0, yield_high_g=61.0),
    ]
    return InspectionReport(
        inspection_id="insp_20261129_001",
        room_id="room_A",
        created_at="2026-11-29T15:00:00+08:00",
        fruits=fruits,
        forecasts=forecasts,
        notes="Step 1 模拟数据",
    )


# --------------------------------------------------------------------------- #
# FrameDetection
# --------------------------------------------------------------------------- #
class TestFrameDetection(unittest.TestCase):
    def test_valid_construction(self):
        det = make_detection()
        self.assertEqual(det.frame_idx, 12)
        self.assertEqual(det.ripeness_stage, RipenessStage.TURNING)
        self.assertIsInstance(det.bbox_xyxy, tuple)
        self.assertEqual(det.pixel_area, 1832.5)

    def test_bbox_normalized_from_list(self):
        det = make_detection(bbox_xyxy=[1, 2, 30, 40])
        self.assertEqual(det.bbox_xyxy, (1.0, 2.0, 30.0, 40.0))
        self.assertIsInstance(det.bbox_xyxy, tuple)

    def test_stage_accepts_string_value(self):
        det = make_detection(ripeness_stage="ripe")
        self.assertIs(det.ripeness_stage, RipenessStage.RIPE)
        with self.assertRaises(ValueError):
            make_detection(ripeness_stage="half_ripe")

    def test_score_and_ratio_range_validation(self):
        for field in ("ripeness_score", "seg_conf", "occlusion_ratio"):
            for bad in (-0.01, 1.01, 2.0):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    make_detection(**{field: bad})
        # 边界值合法
        make_detection(ripeness_score=0.0, seg_conf=1.0, occlusion_ratio=1.0)

    def test_bbox_validation(self):
        with self.assertRaises(ValueError):
            make_detection(bbox_xyxy=(1, 2, 3))            # 长度不足
        with self.assertRaises(ValueError):
            make_detection(bbox_xyxy=(10, 20, 5, 95))      # x2 < x1
        with self.assertRaises(ValueError):
            make_detection(bbox_xyxy=(10, 20, 80, 5))      # y2 < y1
        with self.assertRaises(ValueError):
            make_detection(bbox_xyxy=(10, 20, "x", 95))    # 非数值

    def test_type_validation(self):
        with self.assertRaises(ValueError):
            make_detection(seg_conf=True)                   # bool 不算数值
        with self.assertRaises(ValueError):
            make_detection(is_truncated=1)                  # 必须严格 bool
        with self.assertRaises(ValueError):
            make_detection(frame_idx=-1)
        with self.assertRaises(ValueError):
            make_detection(pixel_area=-5.0)

    def test_json_roundtrip(self):
        det = make_detection()
        text = det.to_json()
        self.assertIn('"ripeness_stage": "turning"', text)
        self.assertEqual(json.loads(text)["bbox_xyxy"], [10.0, 20.0, 80.0, 95.0])
        restored = FrameDetection.from_json(text)
        self.assertEqual(restored, det)
        self.assertIs(restored.ripeness_stage, RipenessStage.TURNING)
        self.assertIsInstance(restored.bbox_xyxy, tuple)

    def test_from_dict_revalidates(self):
        data = make_detection().to_dict()
        data["ripeness_score"] = 1.8
        with self.assertRaises(ValueError):
            FrameDetection.from_dict(data)


# --------------------------------------------------------------------------- #
# InstanceMask（分支 1 中间契约）
# --------------------------------------------------------------------------- #
class TestInstanceMask(unittest.TestCase):
    def test_valid_and_roundtrip(self):
        mask = InstanceMask(
            frame_idx=3,
            bbox_xyxy=(0.0, 0.0, 64.0, 64.0),
            pixel_area=900.0,
            seg_conf=0.8,
            occlusion_ratio=0.3,
            is_truncated=True,
            mask_ref="masks/0003_0001.npz",
        )
        self.assertEqual(InstanceMask.from_json(mask.to_json()), mask)
        self.assertNotIn("ripeness", mask.to_json())  # 分支1 不含成熟度信息

    def test_optional_mask_ref(self):
        mask = InstanceMask(0, (0, 0, 10, 10), 100.0, 0.5, 0.0, False)
        self.assertIsNone(mask.mask_ref)
        self.assertEqual(InstanceMask.from_json(mask.to_json()), mask)


# --------------------------------------------------------------------------- #
# FruitRecord（标准化果实状态清单）
# --------------------------------------------------------------------------- #
class TestFruitRecord(unittest.TestCase):
    def test_upstream_optional_fields(self):
        upstream = FruitRecord(
            track_id=1, room_id="room_A", layer_id="L1", zone_id="Z1",
            best_frame_idx=5, pixel_area=800.0, occlusion_ratio=0.2,
            ripeness_stage=RipenessStage.GREEN, ripeness_score=0.1,
        )
        self.assertIsNone(upstream.weight_low_g)
        self.assertIsNone(upstream.weight_high_g)
        self.assertFalse(upstream.needs_review)
        self.assertEqual(upstream.review_reasons, [])

    def test_weight_interval_validation(self):
        with self.assertRaises(ValueError):
            make_record(weight_low_g=30.0, weight_high_g=20.0)
        with self.assertRaises(ValueError):
            make_record(weight_low_g=-1.0)
        make_record(weight_low_g=18.0, weight_high_g=18.0)  # 等值合法

    def test_ratio_and_score_validation(self):
        with self.assertRaises(ValueError):
            make_record(occlusion_ratio=1.5)
        with self.assertRaises(ValueError):
            make_record(ripeness_score=-0.2)
        with self.assertRaises(ValueError):
            make_record(review_reasons=[123])

    def test_review_fields_roundtrip(self):
        rec = make_record(needs_review=True,
                          review_reasons=["suspected_miss", "high_occlusion"])
        restored = FruitRecord.from_json(rec.to_json())
        self.assertEqual(restored, rec)
        self.assertEqual(restored.review_reasons, ["suspected_miss", "high_occlusion"])

    def test_from_dict_revalidates(self):
        data = make_record().to_dict()
        data["track_id"] = -9
        with self.assertRaises(ValueError):
            FruitRecord.from_dict(data)


# --------------------------------------------------------------------------- #
# DailyForecast
# --------------------------------------------------------------------------- #
class TestDailyForecast(unittest.TestCase):
    def test_day_offset_bounds(self):
        for day in (0, 7, 14):
            fc = DailyForecast(day_offset=day, ripe_count=2,
                               yield_low_g=10.0, yield_high_g=20.0)
            self.assertEqual(fc.day_offset, day)
        for bad in (-1, 15, 100):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                DailyForecast(day_offset=bad, ripe_count=0,
                              yield_low_g=0.0, yield_high_g=0.0)
        with self.assertRaises(ValueError):
            DailyForecast(day_offset=3.5, ripe_count=0,
                          yield_low_g=0.0, yield_high_g=0.0)

    def test_yield_interval(self):
        with self.assertRaises(ValueError):
            DailyForecast(day_offset=1, ripe_count=1,
                          yield_low_g=50.0, yield_high_g=20.0)
        with self.assertRaises(ValueError):
            DailyForecast(day_offset=1, ripe_count=-1,
                          yield_low_g=0.0, yield_high_g=20.0)

    def test_json_roundtrip(self):
        fc = DailyForecast(day_offset=7, ripe_count=4,
                           yield_low_g=35.5, yield_high_g=48.2)
        self.assertEqual(DailyForecast.from_json(fc.to_json()), fc)


# --------------------------------------------------------------------------- #
# InspectionReport
# --------------------------------------------------------------------------- #
class TestInspectionReport(unittest.TestCase):
    def test_auto_layer_summaries(self):
        report = make_report()
        self.assertEqual(set(report.layer_summaries), {"L1", "L2"})
        self.assertIsInstance(report.layer_summaries["L1"], LayerSummary)
        l1 = report.layer_summaries["L1"]
        self.assertEqual(l1.fruit_count, 2)
        self.assertEqual(l1.green_count, 1)
        self.assertEqual(l1.turning_count, 0)
        self.assertEqual(l1.ripe_count, 1)
        self.assertEqual(l1.needs_review_count, 1)
        self.assertAlmostEqual(l1.yield_low_g, 30.0)
        self.assertAlmostEqual(l1.yield_high_g, 40.0)
        self.assertEqual(report.layer_summaries["L2"].fruit_count, 1)

    def test_rebuild_after_change(self):
        report = make_report()
        report.fruits.append(make_record(track_id=4, layer_id="L2"))
        summaries = report.build_layer_summaries()
        self.assertEqual(summaries["L2"].fruit_count, 2)
        self.assertIs(report.layer_summaries, summaries)

    def test_element_type_validation(self):
        with self.assertRaises(ValueError):
            InspectionReport(inspection_id="x", room_id="r", created_at="t",
                             fruits=["not_a_record"])
        with self.assertRaises(ValueError):
            InspectionReport(inspection_id="x", room_id="r", created_at="t",
                             forecasts=[{"day_offset": 1}])

    def test_to_dict_is_json_serializable(self):
        data = make_report().to_dict()
        self.assertIsInstance(data["fruits"], list)
        self.assertEqual(data["fruits"][0]["ripeness_stage"], "green")
        self.assertEqual(data["layer_summaries"]["L1"]["fruit_count"], 2)
        self.assertEqual(data["forecasts"][2]["day_offset"], 14)
        json.dumps(data, ensure_ascii=False)  # 不应抛异常

    def test_json_roundtrip(self):
        report = make_report()
        text = report.to_json()
        self.assertIn('"inspection_id": "insp_20261129_001"', text)
        restored = InspectionReport.from_json(text)
        self.assertEqual(restored, report)
        self.assertIsInstance(restored.fruits[0], FruitRecord)
        self.assertIsInstance(restored.layer_summaries["L1"], LayerSummary)
        self.assertIsInstance(restored.forecasts[0], DailyForecast)
        self.assertEqual(restored.fruits[1].review_reasons, ["high_occlusion"])

    def test_save_and_load_json(self):
        report = make_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.json"
            returned = report.save_json(path)
            self.assertEqual(returned, path)
            self.assertTrue(path.is_file())
            self.assertIn("inspection_id", path.read_text(encoding="utf-8"))
            loaded = InspectionReport.load_json(path)
            self.assertEqual(loaded, report)

    def test_from_json_revalidates_nested(self):
        data = json.loads(make_report().to_json())
        data["fruits"][0]["occlusion_ratio"] = 3.0
        with self.assertRaises(ValueError):
            InspectionReport.from_dict(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
