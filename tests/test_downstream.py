"""Step 5 下游估重与生长预测离线单元测试。

全部使用内存合成数据：
* 不读取任何真实数据集 / 视频 / 模型权重；
* 不访问网络；
* 图表绘制使用 OpenCV 在内存中完成，仅写临时目录校验落盘与回读。

覆盖重点
--------
1. C0（不做遮挡补全）vs C1（遮挡补全）的 MAE / 系统性低估 / 区间覆盖率消融；
2. 小样本闭式校准（故意偏离 35% 的 alpha + 20 颗带噪声抽检样本）；
3. 单果重区间随遮挡单调变宽；
4. 7~14 天物候规律（成熟果 Day0、转色先于青果、L1 早于 L3）与「每果只计一次」守恒；
5. 空间热力矩阵与逐日预测的一致性；
6. 端到端：manifest JSON -> InspectionReport + 两张 PNG -> 无损回读。
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from scripts.infer_downstream import (
    build_inspection_report,
    build_parser,
    draw_yield_curve,
    draw_yield_heatmap,
    load_manifest,
    records_from_manifest,
    run_downstream,
    save_image,
)
from src.downstream import (
    BaseForecaster,
    BaseWeightEstimator,
    HarvestEvent,
    LogisticGrowthForecaster,
    PowerLawWeightEstimator,
    WeightEstimateDetail,
    load_downstream_config,
)
from src.schemas import (
    DailyForecast,
    FruitRecord,
    InspectionReport,
    RipenessStage,
)

# 合成真值参数：与默认配置一致，便于验证「无偏估计」
ALPHA_TRUE = 1.45
BETA_TRUE = 1.50
GAMMA_TRUE = 0.12
MM_PER_PX = 0.25


# --------------------------------------------------------------------------- #
# 合成数据工具
# --------------------------------------------------------------------------- #
def stage_for(score: float, green_max: float = 0.35, turning_max: float = 0.75) -> RipenessStage:
    """按与运行期一致的阈值把分数映射为三档标签。"""
    if score >= turning_max:
        return RipenessStage.RIPE
    if score >= green_max:
        return RipenessStage.TURNING
    return RipenessStage.GREEN


def make_record(
    track_id: int = 1,
    *,
    layer: str = "L2",
    zone: str = "Z01",
    pixel_area: float = 3000.0,
    occlusion: float = 0.0,
    score: float = 0.5,
    stage: Optional[RipenessStage] = None,
    weight_low: Optional[float] = None,
    weight_high: Optional[float] = None,
    room: str = "R01",
) -> FruitRecord:
    """构造一条合法的合成 ``FruitRecord``。"""
    return FruitRecord(
        track_id=track_id,
        room_id=room,
        layer_id=layer,
        zone_id=zone,
        best_frame_idx=track_id,
        pixel_area=float(pixel_area),
        occlusion_ratio=float(occlusion),
        ripeness_stage=stage or stage_for(float(score)),
        ripeness_score=float(score),
        weight_low_g=weight_low,
        weight_high_g=weight_high,
    )


def true_weight(
    full_area_px: float,
    score: float,
    *,
    alpha: float = ALPHA_TRUE,
    beta: float = BETA_TRUE,
    gamma: float = GAMMA_TRUE,
    mm_per_px: float = MM_PER_PX,
) -> float:
    """按幂律真值模型生成「整果」真实重量（g）。"""
    area_cm2 = float(full_area_px) * (mm_per_px ** 2) / 100.0
    return float(alpha * (area_cm2 ** beta) * (1.0 + gamma * float(score)))


def make_estimator(enable_occlusion: bool = True, **overrides: Any) -> PowerLawWeightEstimator:
    """构造使用默认先验的估重器（可切换 C0 / C1）。"""
    section: Dict[str, Any] = {"enable_occlusion_correction": bool(enable_occlusion)}
    section.update(overrides)
    return PowerLawWeightEstimator(
        {
            "downstream": {
                "weight_estimator": section,
                "calibration": {
                    "default_mm_per_pixel": MM_PER_PX,
                    "layer_mm_per_pixel": {"L1": MM_PER_PX, "L2": MM_PER_PX, "L3": MM_PER_PX},
                },
            }
        }
    )


def make_forecaster(**overrides: Any) -> LogisticGrowthForecaster:
    """构造使用默认物候参数的预测器。"""
    section: Dict[str, Any] = {}
    section.update(overrides)
    return LogisticGrowthForecaster(
        {
            "downstream": {"forecaster": section},
            "perception": {"ripeness": {"green_max": 0.35, "turning_max": 0.75}},
        }
    )


def build_ablation_samples() -> List[Tuple[int, float, float, float, float, float]]:
    """生成 C0/C1 消融样本：``(id, 可见面积, 遮挡率, 分数, 真值重量, 整果面积)``。"""
    rng = random.Random(20261129)
    samples: List[Tuple[int, float, float, float, float, float]] = []
    for index in range(12):
        occlusion = round(0.05 * index, 2)          # 0.00 ~ 0.55
        full_area = rng.uniform(2600.0, 9000.0)
        score = rng.uniform(0.15, 0.95)
        visible = full_area * (1.0 - occlusion)
        samples.append(
            (
                index + 1,
                visible,
                occlusion,
                score,
                true_weight(full_area, score),
                full_area,
            )
        )
    return samples


def evaluate(
    estimator: PowerLawWeightEstimator,
    samples: Sequence[Tuple[int, float, float, float, float, float]],
) -> Dict[str, float]:
    """在一批样本上计算 MAE / MAPE / 总重偏差 / 区间覆盖率（PICP）。"""
    records = [
        make_record(tid, pixel_area=visible, occlusion=occ, score=score)
        for tid, visible, occ, score, _, _ in samples
    ]
    outputs = estimator.estimate(records)
    mids = [0.5 * (r.weight_low_g + r.weight_high_g) for r in outputs]
    truths = [item[4] for item in samples]
    count = len(truths)
    mae = sum(abs(m - t) for m, t in zip(mids, truths)) / count
    mape = sum(abs(m - t) / t for m, t in zip(mids, truths)) / count
    bias = (sum(mids) - sum(truths)) / sum(truths)
    coverage = sum(
        1 for r, t in zip(outputs, truths) if r.weight_low_g <= t <= r.weight_high_g
    ) / count
    return {
        "mae": mae,
        "mape": mape,
        "bias": bias,
        "picp": coverage,
        "total_pred": sum(mids),
        "total_true": sum(truths),
    }


# =========================================================================== #
# 1. 配置与接口契约
# =========================================================================== #
class TestStep5Config(unittest.TestCase):
    def test_version_and_downstream_sections(self):
        config = load_downstream_config()
        self.assertTrue(config["version"].startswith("0."))
        self.assertGreaterEqual(int(config["version"].split("-step")[-1]), 5)
        downstream = config["downstream"]
        for key in ("calibration", "weight_estimator", "forecaster"):
            self.assertIn(key, downstream, f"缺少 downstream.{key} 段")

        weight = downstream["weight_estimator"]
        for key in (
            "enable_occlusion_correction", "occlusion_recovery_gain",
            "min_visible_ratio", "alpha", "beta", "gamma_ripeness",
            "base_rel_uncertainty", "occlusion_rel_uncertainty",
        ):
            self.assertIn(key, weight, f"缺少估重参数 {key}")
        self.assertTrue(weight["enable_occlusion_correction"])
        self.assertAlmostEqual(weight["occlusion_recovery_gain"], 0.85)
        self.assertAlmostEqual(weight["min_visible_ratio"], 0.35)
        self.assertAlmostEqual(weight["alpha"], 1.45)
        self.assertAlmostEqual(weight["beta"], 1.50)
        self.assertAlmostEqual(weight["gamma_ripeness"], 0.12)
        self.assertAlmostEqual(weight["base_rel_uncertainty"], 0.08)
        self.assertAlmostEqual(weight["occlusion_rel_uncertainty"], 0.28)

        forecast = downstream["forecaster"]
        for key in (
            "horizon_days", "harvest_ripeness_thresh", "base_logistic_rate",
            "layer_rate_multipliers", "weight_growth_gain", "harvest_loss_rate",
            "horizon_uncertainty_per_day",
        ):
            self.assertIn(key, forecast, f"缺少预测参数 {key}")
        self.assertEqual(forecast["horizon_days"], 14)
        self.assertAlmostEqual(forecast["harvest_ripeness_thresh"], 0.75)
        self.assertAlmostEqual(forecast["base_logistic_rate"], 0.32)
        self.assertEqual(forecast["layer_rate_multipliers"], {"L1": 1.15, "L2": 1.00, "L3": 0.85})
        self.assertAlmostEqual(forecast["weight_growth_gain"], 0.45)
        self.assertAlmostEqual(forecast["harvest_loss_rate"], 0.03)
        self.assertAlmostEqual(forecast["horizon_uncertainty_per_day"], 0.008)

    def test_calibration_section(self):
        calibration = load_downstream_config()["downstream"]["calibration"]
        self.assertAlmostEqual(calibration["default_mm_per_pixel"], 0.25)
        self.assertEqual(set(calibration["layer_mm_per_pixel"]), {"L1", "L2", "L3"})

    def test_upstream_sections_untouched(self):
        config = load_downstream_config()
        self.assertAlmostEqual(config["perception"]["ripeness"]["green_max"], 0.35)
        self.assertAlmostEqual(config["perception"]["ripeness"]["turning_max"], 0.75)
        self.assertAlmostEqual(config["perception"]["occlusion"]["truncated_penalty"], 0.30)
        self.assertEqual(config["tracking"]["min_hits"], 3)
        self.assertEqual(config["tracking"]["best_frame"]["top_k"], 3)
        self.assertEqual(config["runtime"]["imgsz"], 640)

    def test_base_classes_still_abstract(self):
        with self.assertRaises(TypeError):
            BaseWeightEstimator()
        with self.assertRaises(TypeError):
            BaseForecaster()

    def test_implementations_satisfy_contracts(self):
        self.assertTrue(issubclass(PowerLawWeightEstimator, BaseWeightEstimator))
        self.assertTrue(issubclass(LogisticGrowthForecaster, BaseForecaster))
        estimator = PowerLawWeightEstimator.from_config()
        forecaster = LogisticGrowthForecaster.from_config()
        for method in ("calibrate", "complete_occlusion", "estimate"):
            self.assertTrue(callable(getattr(estimator, method)))
        for method in ("predict_transition", "forecast", "build_yield_heatmap"):
            self.assertTrue(callable(getattr(forecaster, method)))


# =========================================================================== #
# 2. 物理估重器
# =========================================================================== #
class TestPowerLawWeightEstimator(unittest.TestCase):
    def test_occlusion_correction_formula(self):
        c1 = make_estimator(True)
        c0 = make_estimator(False)
        self.assertAlmostEqual(c1.visible_ratio(0.0), 1.0)
        self.assertAlmostEqual(c1.visible_ratio(0.55), 1.0 - 0.85 * 0.55)
        self.assertAlmostEqual(c1.visible_ratio(1.0), 0.35)   # min_visible_ratio 兜底
        self.assertAlmostEqual(c1.corrected_area_px(4000.0, 0.55), 4000.0 / 0.5325)
        self.assertAlmostEqual(c0.corrected_area_px(4000.0, 0.55), 4000.0)
        self.assertAlmostEqual(c0.visible_ratio(0.55), 1.0)

    def test_layer_scale_conversion(self):
        estimator = PowerLawWeightEstimator(
            {
                "downstream": {
                    "weight_estimator": {},
                    "calibration": {
                        "default_mm_per_pixel": 0.25,
                        "layer_mm_per_pixel": {"L1": 0.20, "L3": 0.30},
                    },
                }
            }
        )
        self.assertAlmostEqual(estimator.mm_per_pixel_for("L1"), 0.20)
        self.assertAlmostEqual(estimator.mm_per_pixel_for("L3"), 0.30)
        self.assertAlmostEqual(estimator.mm_per_pixel_for("L9"), 0.25)   # 回退默认
        area_l1 = estimator.area_cm2(4000.0, 0.0, "L1")
        area_l3 = estimator.area_cm2(4000.0, 0.0, "L3")
        self.assertAlmostEqual(area_l1 / area_l3, (0.20 / 0.30) ** 2)

    def test_estimate_returns_new_records_and_legal_intervals(self):
        records = [
            make_record(1, pixel_area=4200.0, occlusion=0.10, score=0.90),
            make_record(2, pixel_area=2600.0, occlusion=0.45, score=0.30),
        ]
        estimator = make_estimator(True)
        outputs = estimator.estimate(records)
        self.assertEqual(len(outputs), len(records))
        for source, updated in zip(records, outputs):
            self.assertIsNot(source, updated)
            self.assertIsNone(source.weight_low_g)          # 输入不被原地修改
            self.assertIsNotNone(updated.weight_low_g)
            self.assertIsNotNone(updated.weight_high_g)
            self.assertGreater(updated.weight_low_g, 0.0)
            self.assertLessEqual(updated.weight_low_g, updated.weight_high_g)
            self.assertEqual(updated.track_id, source.track_id)
            self.assertEqual(updated.pixel_area, source.pixel_area)  # 保留原始观测
        self.assertEqual(len(estimator.last_details), 2)
        self.assertTrue(all(isinstance(d, WeightEstimateDetail) for d in estimator.last_details))

    def test_ripeness_gamma_increases_weight(self):
        estimator = make_estimator(True)
        green = estimator.estimate([make_record(1, score=0.1)])[0]
        ripe = estimator.estimate([make_record(1, score=0.95)])[0]
        self.assertGreater(ripe.weight_high_g, green.weight_high_g)

    def test_interval_width_monotonic_in_occlusion(self):
        estimator = make_estimator(True)
        widths = []
        for occlusion in (0.0, 0.2, 0.4, 0.55):
            record = estimator.estimate(
                [make_record(1, pixel_area=4000.0, occlusion=occlusion, score=0.5)]
            )[0]
            mid = 0.5 * (record.weight_low_g + record.weight_high_g)
            widths.append((record.weight_high_g - record.weight_low_g) / mid)
        for previous, current in zip(widths, widths[1:]):
            self.assertLess(previous, current)
        # 相对半宽 = base + occlusion_rel * occlusion
        self.assertAlmostEqual(widths[0], 2 * 0.08, places=4)
        self.assertAlmostEqual(widths[-1], 2 * (0.08 + 0.28 * 0.55), places=4)

    def test_zero_area_and_extreme_inputs_are_safe(self):
        estimator = make_estimator(True)
        zero = estimator.estimate([make_record(1, pixel_area=0.0, occlusion=0.0)])[0]
        self.assertEqual((zero.weight_low_g, zero.weight_high_g), (0.0, 0.0))
        self.assertTrue(estimator.last_details[0].zero_area)

        extreme = estimator.estimate(
            [make_record(2, pixel_area=1200.0, occlusion=1.0, score=1.0)]
        )[0]
        self.assertTrue(math.isfinite(extreme.weight_low_g))
        self.assertTrue(math.isfinite(extreme.weight_high_g))
        self.assertLessEqual(extreme.weight_low_g, extreme.weight_high_g)

    def test_complete_occlusion_returns_new_record(self):
        estimator = make_estimator(True)
        source = make_record(1, pixel_area=4000.0, occlusion=0.55)
        completed = estimator.complete_occlusion(source)
        self.assertIsNot(completed, source)
        self.assertAlmostEqual(completed.pixel_area, 4000.0 / 0.5325, places=3)
        self.assertEqual(source.pixel_area, 4000.0)

        baseline = make_estimator(False).complete_occlusion(source)
        self.assertAlmostEqual(baseline.pixel_area, 4000.0)

    def test_calibrate_scale_from_reference(self):
        self.assertAlmostEqual(
            PowerLawWeightEstimator.calibrate_scale_from_reference(50.0, 200.0), 0.25
        )
        with self.assertRaises(ValueError):
            PowerLawWeightEstimator.calibrate_scale_from_reference(0.0, 200.0)
        with self.assertRaises(ValueError):
            PowerLawWeightEstimator.calibrate_scale_from_reference(50.0, -1.0)

        estimator = make_estimator(True)
        result = estimator.calibrate(
            [
                {"ref_mm": 50.0, "ref_px": 200.0},
                {"reference_object_mm": 30.0, "reference_object_px": 100.0},
                {"ref_mm": -1.0, "ref_px": 100.0},   # 非法，跳过
            ]
        )
        self.assertAlmostEqual(result["mm_per_px"], 0.275)
        self.assertAlmostEqual(estimator.default_mm_per_pixel, 0.275)
        with self.assertRaises(ValueError):
            estimator.calibrate([{"ref_mm": 0.0, "ref_px": 0.0}])

    # ---------------------------------------------------------------- #
    # 核心消融：C0 vs C1
    # ---------------------------------------------------------------- #
    def test_c0_vs_c1_occlusion_ablation(self):
        samples = build_ablation_samples()
        c0 = evaluate(make_estimator(False), samples)
        c1 = evaluate(make_estimator(True), samples)

        # C1 的单果 MAE 至少比 C0 降低 60%
        self.assertLess(c1["mae"], c0["mae"] * 0.4, f"C0={c0} C1={c1}")
        # C1 的 MAPE 也显著更低
        self.assertLess(c1["mape"], c0["mape"] * 0.4, f"C0={c0} C1={c1}")
        # C0 存在严重系统性低估，C1 把偏差压到 12% 内
        self.assertLess(c0["bias"], -0.30)
        self.assertGreater(c1["bias"], -0.15)
        self.assertLess(abs(c1["bias"]), abs(c0["bias"]) * 0.4)
        # 区间覆盖率（PICP）明显提升
        self.assertGreaterEqual(c1["picp"], c0["picp"] + 0.40)
        self.assertGreaterEqual(c1["picp"], 0.75)
        # 总重不再系统性少算一半
        self.assertGreater(c1["total_pred"], c0["total_pred"] * 1.4)

    # ---------------------------------------------------------------- #
    # 小样本校准
    # ---------------------------------------------------------------- #
    def test_fit_calibration_converges_with_noisy_samples(self):
        biased = make_estimator(True, alpha=ALPHA_TRUE * 0.65)
        rng = random.Random(7)
        samples: List[Dict[str, Any]] = []
        for _ in range(20):
            full_area = rng.uniform(3000.0, 9000.0)
            occlusion = rng.uniform(0.0, 0.25)
            score = rng.uniform(0.2, 0.9)
            noisy = true_weight(full_area, score) * (1.0 + rng.gauss(0.0, 0.03))
            samples.append(
                {
                    "pixel_area": full_area * (1.0 - occlusion),
                    "occlusion_ratio": occlusion,
                    "ripeness_score": score,
                    "layer_id": "L2",
                    "true_weight_g": noisy,
                }
            )

        report = biased.fit_calibration(samples)
        self.assertTrue(report["applied"])
        self.assertEqual(report["n_samples"], 20)
        self.assertLess(report["mae_after"], report["mae_before"] * 0.25)
        self.assertLess(report["rmse_after"], report["rmse_before"] * 0.25)
        self.assertAlmostEqual(report["alpha_after"], ALPHA_TRUE, delta=ALPHA_TRUE * 0.06)
        self.assertAlmostEqual(biased.alpha, report["alpha_after"])

        # 校准后重新估重，误差同样显著下降
        calibrated = evaluate(biased, build_ablation_samples())
        self.assertLess(calibrated["mape"], 0.15)

    def test_fit_calibration_rejects_small_sample(self):
        estimator = make_estimator(True)
        report = estimator.fit_calibration(
            [{"pixel_area": 3000.0, "true_weight_g": 12.0}]
        )
        self.assertFalse(report["applied"])
        self.assertIn("reason", report)
        self.assertAlmostEqual(estimator.alpha, ALPHA_TRUE)

    def test_fit_calibration_can_fit_beta(self):
        estimator = make_estimator(True, alpha=ALPHA_TRUE, beta=1.20)
        rng = random.Random(11)
        samples = []
        for _ in range(30):
            full_area = rng.uniform(2500.0, 10000.0)
            score = rng.uniform(0.2, 0.9)
            samples.append(
                {
                    "pixel_area": full_area,
                    "occlusion_ratio": 0.0,
                    "ripeness_score": score,
                    "true_weight_g": true_weight(full_area, score),
                }
            )
        report = estimator.fit_calibration(samples, fit_beta=True)
        self.assertTrue(report["applied"])
        self.assertAlmostEqual(report["beta_after"], BETA_TRUE, delta=0.10)
        self.assertLess(report["mae_after"], report["mae_before"])

    def test_invalid_calibration_samples_are_skipped(self):
        estimator = make_estimator(True)
        samples = [
            {"pixel_area": 3000.0, "true_weight_g": 12.0},
            {"pixel_area": 0.0, "true_weight_g": 12.0},
            {"pixel_area": 3000.0, "true_weight_g": -1.0},
            {"pixel_area": 3000.0},                      # 缺真值
            {"true_weight_g": 12.0},                     # 缺面积
        ]
        report = estimator.fit_calibration(samples)
        self.assertFalse(report["applied"])
        self.assertEqual(report["n_samples"], 1)
        self.assertEqual(report["skipped"], 4)


# =========================================================================== #
# 3. 生长状态转移预测器
# =========================================================================== #
class TestLogisticGrowthForecaster(unittest.TestCase):
    def test_stage_thresholds_match_ripeness_config(self):
        forecaster = make_forecaster()
        self.assertIs(forecaster.stage_for_score(0.10), RipenessStage.GREEN)
        self.assertIs(forecaster.stage_for_score(0.35), RipenessStage.TURNING)
        self.assertIs(forecaster.stage_for_score(0.60), RipenessStage.TURNING)
        self.assertIs(forecaster.stage_for_score(0.75), RipenessStage.RIPE)
        self.assertIs(forecaster.stage_for_score(0.99), RipenessStage.RIPE)

    def test_phenology_days_by_stage_and_layer(self):
        forecaster = make_forecaster()
        self.assertEqual(forecaster.days_to_harvest(make_record(1, score=0.90)), 0)
        turning = forecaster.days_to_harvest(make_record(2, score=0.55))
        green = forecaster.days_to_harvest(make_record(3, score=0.20))
        self.assertIsNotNone(turning)
        self.assertIsNotNone(green)
        self.assertLessEqual(turning, 4, "转色果应在 2~4 天内成熟")
        self.assertGreaterEqual(turning, 2)
        self.assertGreaterEqual(green, 7, "青果应在 7~10 天成熟")
        self.assertLessEqual(green, 11)

        l1 = forecaster.days_to_harvest(make_record(4, layer="L1", score=0.20))
        l3 = forecaster.days_to_harvest(make_record(5, layer="L3", score=0.20))
        self.assertLess(l1, green)
        self.assertGreater(l3, green)
        self.assertLess(l1, l3)

    def test_predict_transition_is_monotonic(self):
        forecaster = make_forecaster()
        record = make_record(1, score=0.20, weight_low=4.0, weight_high=5.0)
        scores = [forecaster.predict_transition(record, day).ripeness_score for day in range(15)]
        for previous, current in zip(scores, scores[1:]):
            self.assertLess(previous, current)
        stages = [forecaster.predict_transition(record, day).ripeness_stage for day in range(15)]
        self.assertIs(stages[0], RipenessStage.GREEN)
        self.assertIs(stages[-1], RipenessStage.RIPE)
        with self.assertRaises(ValueError):
            forecaster.predict_transition(record, -1)
        with self.assertRaises(ValueError):
            forecaster.predict_transition(record, 15)

    def test_predict_transition_widens_interval_and_preserves_input(self):
        forecaster = make_forecaster()
        record = make_record(1, score=0.30, weight_low=4.0, weight_high=5.0)
        day0 = forecaster.predict_transition(record, 0)
        day10 = forecaster.predict_transition(record, 10)
        self.assertEqual(record.ripeness_score, 0.30)
        self.assertLessEqual(day10.weight_low_g, day10.weight_high_g)
        width0 = day0.weight_high_g - day0.weight_low_g
        width10 = day10.weight_high_g - day10.weight_low_g
        self.assertGreater(width10, width0)

    def test_ripe_records_all_go_to_day_zero(self):
        forecaster = make_forecaster()
        records = [
            make_record(1, score=0.80, weight_low=8.0, weight_high=9.0),
            make_record(2, score=0.92, weight_low=10.0, weight_high=12.0),
            make_record(3, score=0.20, weight_low=3.0, weight_high=4.0),
        ]
        forecasts = forecaster.forecast(records, 14)
        self.assertEqual(forecasts[0].ripe_count, 2)
        self.assertGreater(forecasts[0].yield_low_g, 0.0)

    def test_turning_harvests_before_green(self):
        forecaster = make_forecaster()
        records = [
            make_record(1, score=0.60, weight_low=5.0, weight_high=6.0),
            make_record(2, score=0.15, weight_low=3.0, weight_high=4.0),
        ]
        schedule = forecaster.build_schedule(records)
        days = {event.track_id: event.harvest_day for event in schedule}
        self.assertLess(days[1], days[2])

    def test_conservation_each_fruit_counted_once(self):
        forecaster = make_forecaster()
        scores = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.90]
        records = [
            make_record(index + 1, score=score, weight_low=3.0 + index, weight_high=4.0 + index)
            for index, score in enumerate(scores)
        ]
        forecasts = forecaster.forecast(records, 14)
        self.assertEqual(len(forecasts), 15)
        self.assertEqual([item.day_offset for item in forecasts], list(range(15)))
        total_count = sum(item.ripe_count for item in forecasts)
        self.assertLessEqual(total_count, len(records))
        schedule = forecaster.last_schedule
        self.assertEqual(len(schedule), total_count)
        self.assertEqual(len({event.track_id for event in schedule}), len(schedule))
        self.assertEqual(
            total_count + len(forecaster.last_unharvested), len(records)
        )
        for previous, current in zip(forecasts, forecasts[1:]):
            self.assertLessEqual(previous.yield_low_g, previous.yield_high_g)
            self.assertLessEqual(current.yield_low_g, current.yield_high_g)

    def test_unharvested_and_unweighted_are_excluded(self):
        forecaster = make_forecaster()
        very_green = make_record(1, score=0.0, weight_low=2.0, weight_high=3.0)
        unweighted = make_record(2, score=0.90)
        forecasts = forecaster.forecast([very_green, unweighted], 14)
        self.assertEqual(sum(item.ripe_count for item in forecasts), 0)
        self.assertEqual(forecaster.last_unharvested, [1])
        self.assertEqual(forecaster.last_unweighted, [2])
        self.assertEqual(forecaster.last_totals["scheduled_fruit"], 0)

    def test_harvest_weight_growth_and_loss(self):
        forecaster = make_forecaster()
        record = make_record(
            1, score=0.30, weight_low=4.0, weight_high=6.0, layer="L2"
        )
        schedule = forecaster.build_schedule([record])
        event = schedule[0]
        current_mid = 5.0
        self.assertGreater(event.growth_factor, 1.0)
        self.assertLessEqual(event.growth_factor, 1.0 + forecaster.weight_growth_gain + 1e-9)
        # 采收重应扣除 harvest_loss_rate
        expected_mid = current_mid * event.growth_factor * (1.0 - forecaster.harvest_loss_rate)
        self.assertAlmostEqual(event.weight_mid_g, expected_mid, places=4)
        self.assertLessEqual(event.weight_low_g, event.weight_high_g)
        # 区间随预测天数变宽
        self.assertGreater(event.weight_high_g - event.weight_low_g, 2.0)

    def test_horizon_variants(self):
        forecaster = make_forecaster()
        records = [
            make_record(1, score=0.10, weight_low=3.0, weight_high=4.0),
            make_record(2, score=0.60, weight_low=5.0, weight_high=6.0),
        ]
        short = forecaster.forecast(records, 7)
        full = forecaster.forecast(records, 14)
        self.assertEqual(len(short), 8)
        self.assertEqual([item.day_offset for item in short], list(range(8)))
        self.assertEqual(len(full), 15)
        self.assertLessEqual(
            sum(item.ripe_count for item in short),
            sum(item.ripe_count for item in full),
        )
        # 超出契约范围自动裁剪到 14，避免 DailyForecast 校验失败
        clipped = forecaster.forecast(records, 30)
        self.assertEqual(len(clipped), 15)

    # ---------------------------------------------------------------- #
    # 空间热力分布
    # ---------------------------------------------------------------- #
    def test_yield_heatmap_structure_and_totals(self):
        forecaster = make_forecaster()
        records = [
            make_record(1, layer="L1", zone="Z01", score=0.85, weight_low=8.0, weight_high=9.0),
            make_record(2, layer="L1", zone="Z02", score=0.40, weight_low=5.0, weight_high=6.0),
            make_record(3, layer="L2", zone="Z01", score=0.20, weight_low=3.0, weight_high=4.0),
            make_record(4, layer="L3", zone="Z02", score=0.60, weight_low=6.0, weight_high=7.0),
        ]
        forecasts = forecaster.forecast(records, 14)
        heatmap = forecaster.build_yield_heatmap(records, forecasts)

        self.assertEqual(heatmap["layers"], ["L1", "L2", "L3"])
        self.assertEqual(heatmap["zones"], ["Z01", "Z02"])
        matrix = heatmap["matrices"]["yield_next14_mid_g"]
        counts = heatmap["matrices"]["fruit_count"]
        self.assertEqual(len(matrix), 3)
        self.assertEqual(len(matrix[0]), 2)
        self.assertEqual(counts[0], [1, 1])
        self.assertEqual(sum(sum(row) for row in counts), len(records))

        total_low = sum(cell["yield_total_low_g"] for cell in heatmap["cells"].values())
        total_high = sum(cell["yield_total_high_g"] for cell in heatmap["cells"].values())
        self.assertAlmostEqual(heatmap["totals"]["yield_total_low_g"], total_low, places=3)
        self.assertAlmostEqual(heatmap["totals"]["yield_total_high_g"], total_high, places=3)
        self.assertAlmostEqual(
            heatmap["totals"]["yield_next14_low_g"],
            forecaster.last_totals["next_14_days"]["yield_low_g"],
            places=3,
        )
        self.assertGreater(heatmap["max_yield_14d_g"], 0.0)
        # 当日可采收的成熟果应落在 L1/Z01
        self.assertEqual(heatmap["cells"]["L1/Z01"]["harvest_today_count"], 1)

    def test_empty_heatmap_is_safe(self):
        forecaster = make_forecaster()
        heatmap = forecaster.build_yield_heatmap([], forecaster.forecast([], 14))
        self.assertEqual(heatmap["layers"], ["L1"])
        self.assertEqual(heatmap["zones"], ["Z01"])
        self.assertEqual(heatmap["matrices"]["fruit_count"], [[0]])
        self.assertEqual(heatmap["totals"]["yield_total_low_g"], 0.0)

    # ---------------------------------------------------------------- #
    # 在线速率校准
    # ---------------------------------------------------------------- #
    def test_calibrate_growth_rate_updates_layer_multiplier(self):
        forecaster = make_forecaster()
        before = forecaster.layer_rate_multipliers["L1"]
        report = forecaster.calibrate_growth_rate(
            [
                {"layer_id": "L1", "score_day0": 0.40, "score_day1": 0.60},
                {"layer_id": "L1", "score_day0": 0.42, "score_day1": 0.62},
                {"layer_id": "L2", "score_day0": 0.50, "score_day1": 0.50},   # 无变化，跳过
            ]
        )
        self.assertEqual(report["observations_used"], 2)
        self.assertEqual(report["skipped"], 1)
        self.assertIn("L1", report["updates"])
        self.assertGreater(forecaster.layer_rate_multipliers["L1"], before)
        self.assertGreater(report["updates"]["L1"]["rate_per_day"], 0.0)
        # 校准后 L1 更早成熟
        self.assertLessEqual(
            forecaster.days_to_harvest(make_record(1, layer="L1", score=0.20)),
            make_forecaster().days_to_harvest(make_record(1, layer="L1", score=0.20)),
        )

    def test_calibrate_growth_rate_clamps_extremes(self):
        forecaster = make_forecaster()
        forecaster.calibrate_growth_rate(
            [{"layer_id": "L3", "score_day0": 0.02, "score_day1": 0.98, "interval_days": 0.5}]
        )
        self.assertLessEqual(
            forecaster.layer_rate_multipliers["L3"], forecaster.max_rate_multiplier
        )
        self.assertGreaterEqual(
            forecaster.layer_rate_multipliers["L3"], forecaster.min_rate_multiplier
        )


# =========================================================================== #
# 4. 报告装配与脚本端到端
# =========================================================================== #
class TestDownstreamScript(unittest.TestCase):
    @staticmethod
    def _manifest(count: int = 6) -> Dict[str, Any]:
        specs = [
            ("L1", "Z01", 4200.0, 0.05, 0.88, 3),
            ("L1", "Z02", 3600.0, 0.20, 0.55, 4),
            ("L2", "Z01", 3300.0, 0.10, 0.18, 5),
            ("L2", "Z02", 5200.0, 0.35, 0.42, 6),
            ("L3", "Z01", 2900.0, 0.15, 0.12, 7),
            ("L3", "Z02", 6100.0, 0.45, 0.62, 8),
        ]
        records = [
            make_record(tid, layer=layer, zone=zone, pixel_area=area, occlusion=occ, score=score)
            for layer, zone, area, occ, score, tid in specs[:count]
        ]
        return {
            "pipeline_version": "0.5.0-step5",
            "room_id": "R01",
            "fruit_count": len(records),
            "fruits": [record.to_dict() for record in records],
        }

    def test_build_inspection_report_structure(self):
        records = records_from_manifest(self._manifest())
        result = build_inspection_report(
            records,
            room_id="R01",
            inspection_id="INSP-UNIT",
            created_at="2026-11-29T18:00:00",
        )
        report: InspectionReport = result["report"]
        self.assertEqual(report.inspection_id, "INSP-UNIT")
        self.assertEqual(report.created_at, "2026-11-29T18:00:00")
        self.assertEqual(len(report.fruits), len(records))
        self.assertEqual(len(report.forecasts), 15)
        self.assertEqual(set(report.layer_summaries), {"L1", "L2", "L3"})
        self.assertEqual(len(result["details"]), len(records))
        self.assertEqual(len(result["schedule"]), sum(f.ripe_count for f in report.forecasts))
        for fruit in report.fruits:
            self.assertIsNotNone(fruit.weight_low_g)
            self.assertIsNotNone(fruit.weight_high_g)
        for summary in report.layer_summaries.values():
            layer_fruits = [r for r in report.fruits if r.layer_id == summary.layer_id]
            self.assertAlmostEqual(
                summary.yield_low_g, sum(r.weight_low_g for r in layer_fruits), places=4
            )

    def test_end_to_end_with_chinese_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "中文输出"
            root.mkdir(parents=True, exist_ok=True)
            manifest_path = root / "果实清单.json"
            manifest_path.write_text(
                json.dumps(self._manifest(), ensure_ascii=False, indent=2), encoding="utf-8"
            )

            result = run_downstream(
                manifest_path,
                root,
                created_at="2026-11-29T18:30:00",
                inspection_id="INSP-E2E",
            )

            self.assertTrue(result["report_path"].is_file())
            self.assertTrue(result["curve_path"].is_file())
            self.assertTrue(result["heatmap_path"].is_file())
            self.assertGreater(result["curve_path"].stat().st_size, 2000)
            self.assertGreater(result["heatmap_path"].stat().st_size, 2000)

            # PNG 可解码且尺寸符合设计
            for path, expected in (
                (result["curve_path"], (1140, 560)),
                (result["heatmap_path"], None),
            ):
                image = cv2.imdecode(
                    np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                self.assertIsNotNone(image, f"无法解码 {path}")
                if expected is not None:
                    self.assertEqual(image.shape[1], expected[0])
                    self.assertEqual(image.shape[0], expected[1])

            loaded = InspectionReport.load_json(result["report_path"])
            self.assertEqual(len(loaded.fruits), 6)
            self.assertEqual(len(loaded.forecasts), 15)
            self.assertEqual(sorted(loaded.layer_summaries), ["L1", "L2", "L3"])
            self.assertAlmostEqual(
                loaded.layer_summaries["L2"].yield_low_g,
                round(
                    sum(
                        r.weight_low_g
                        for r in loaded.fruits
                        if r.layer_id == "L2"
                    ),
                    6,
                ),
                places=4,
            )
            self.assertLessEqual(
                sum(item.ripe_count for item in loaded.forecasts), len(loaded.fruits)
            )

    def test_empty_manifest_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "empty.json"
            manifest_path.write_text(
                json.dumps({"room_id": "R01", "fruits": []}), encoding="utf-8"
            )
            result = run_downstream(manifest_path, root, created_at="2026-11-29T19:00:00")
            self.assertEqual(len(result["report"].fruits), 0)
            self.assertEqual(len(result["forecasts"]), 15)
            self.assertTrue(all(item.ripe_count == 0 for item in result["forecasts"]))
            self.assertTrue(all(item.yield_high_g == 0.0 for item in result["forecasts"]))
            self.assertTrue(result["curve_path"].is_file())
            self.assertTrue(result["heatmap_path"].is_file())
            self.assertEqual(result["heatmap"]["matrices"]["fruit_count"], [[0]])

    def test_load_manifest_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text(json.dumps(self._manifest()), encoding="utf-8")
            manifest = load_manifest(path)
            self.assertEqual(manifest["room_id"], "R01")
            self.assertEqual(len(records_from_manifest(manifest)), 6)
            with self.assertRaises(FileNotFoundError):
                load_manifest(root / "missing.json")
            with self.assertRaises(ValueError):
                records_from_manifest({"fruits": "not-a-list"})
            with self.assertRaises(ValueError):
                records_from_manifest({"fruits": [{"track_id": 1}]})

    def test_draw_helpers_are_deterministic_and_non_empty(self):
        forecaster = make_forecaster()
        records = [make_record(1, score=0.6, weight_low=5.0, weight_high=6.0)]
        forecasts = forecaster.forecast(records)
        curve = draw_yield_curve(forecasts, forecaster.last_totals)
        self.assertEqual(curve.shape, (560, 1140, 3))
        self.assertGreater(int(np.count_nonzero(curve != 250)), 1000)

        heatmap = draw_yield_heatmap(forecaster.build_yield_heatmap(records, forecasts))
        self.assertEqual(heatmap.ndim, 3)
        self.assertGreater(int(np.count_nonzero(heatmap != 250)), 1000)

        empty_curve = draw_yield_curve([])
        self.assertEqual(empty_curve.shape, (560, 1140, 3))

    def test_save_image_supports_chinese_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文目录" / "图.png"
            image = np.full((40, 60, 3), 200, dtype=np.uint8)
            saved = save_image(path, image)
            self.assertTrue(saved.is_file())
            decoded = cv2.imdecode(
                np.frombuffer(saved.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape[:2], (40, 60))

    def test_cli_parser_defaults_and_overrides(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.manifest, "outputs/fruits_manifest.json")
        self.assertEqual(args.output, "outputs")
        self.assertFalse(args.no_plots)
        args = build_parser().parse_args(
            ["--manifest", "m.json", "--output", "out", "--inspection-id", "X", "--no-plots"]
        )
        self.assertEqual(args.manifest, "m.json")
        self.assertEqual(args.output, "out")
        self.assertEqual(args.inspection_id, "X")
        self.assertTrue(args.no_plots)

    def test_forecast_weights_roundtrip_through_json(self):
        records = records_from_manifest(self._manifest())
        result = build_inspection_report(records)
        text = result["report"].to_json()
        restored = InspectionReport.from_json(text)
        self.assertEqual(len(restored.fruits), len(result["report"].fruits))
        for original, copy in zip(result["report"].fruits, restored.fruits):
            self.assertAlmostEqual(original.weight_low_g, copy.weight_low_g)
            self.assertAlmostEqual(original.weight_high_g, copy.weight_high_g)
        for original, copy in zip(result["report"].forecasts, restored.forecasts):
            self.assertEqual(original.day_offset, copy.day_offset)
            self.assertAlmostEqual(original.yield_low_g, copy.yield_low_g)


# =========================================================================== #
# 5. 数学与边界假设
# =========================================================================== #
class TestDownstreamMath(unittest.TestCase):
    def test_power_law_matches_manual_formula(self):
        estimator = make_estimator(True)
        record = make_record(1, pixel_area=4000.0, occlusion=0.0, score=0.5)
        updated = estimator.estimate([record])[0]
        area_cm2 = 4000.0 * (MM_PER_PX ** 2) / 100.0
        expected_mid = ALPHA_TRUE * area_cm2 ** BETA_TRUE * (1.0 + GAMMA_TRUE * 0.5)
        mid = 0.5 * (updated.weight_low_g + updated.weight_high_g)
        self.assertAlmostEqual(mid, expected_mid, places=3)

    def test_logistic_score_is_bounded(self):
        forecaster = make_forecaster()
        for score in (0.0, 0.01, 0.5, 0.99, 1.0):
            for day in range(15):
                value = forecaster.score_at(score, day)
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
                self.assertTrue(math.isfinite(value))

    def test_daily_forecast_contract_bounds(self):
        forecaster = make_forecaster()
        forecasts = forecaster.forecast([], 14)
        for item in forecasts:
            self.assertIsInstance(item, DailyForecast)
            self.assertGreaterEqual(item.day_offset, 0)
            self.assertLessEqual(item.day_offset, 14)
            self.assertLessEqual(item.yield_low_g, item.yield_high_g)

    def test_harvest_event_to_dict(self):
        forecaster = make_forecaster()
        schedule = forecaster.build_schedule(
            [make_record(1, score=0.8, weight_low=8.0, weight_high=9.0)]
        )
        self.assertEqual(len(schedule), 1)
        payload = schedule[0].to_dict()
        self.assertIsInstance(schedule[0], HarvestEvent)
        json.dumps(payload)  # 必须可 JSON 化
        self.assertEqual(payload["track_id"], 1)
        self.assertEqual(payload["harvest_day"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
