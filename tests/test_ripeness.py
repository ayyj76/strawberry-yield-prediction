"""Step 3 单元测试：抗反光成熟度判别 + 单帧几何遮挡初估 + 单帧联合装配。

全部图像由 OpenCV / NumPy 在内存中合成，**零外部图片、零权重、零网络依赖**。

    py -3.10 tests/test_ripeness.py
    py -3.10 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

# 保证「直接执行脚本」时也能导入项目根下的 src / scripts 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.infer_perception import (  # noqa: E402
    build_parser,
    draw_perception_overlay,
    read_image,
    run_perception,
    summarize_perception,
    write_image,
)
from src.perception.mask_utils import rasterize_polygon, resolve_foreground  # noqa: E402
from src.perception.occlusion import (  # noqa: E402
    GeometricOcclusionEstimator,
    OcclusionFeatures,
)
from src.perception.perceptor import SingleFramePerceptor, perceive_frame  # noqa: E402
from src.perception.ripeness import (  # noqa: E402
    AntiGlareRipenessEstimator,
    BaseRipenessEstimator,
    RipenessFeatures,
)
from src.perception.segmenter import BaseSegmenter, load_pipeline_config  # noqa: E402
from src.schemas import FrameDetection, InstanceMask, RipenessStage  # noqa: E402

# --------------------------------------------------------------------------- #
# 合成图像工具（全部内存态）
# --------------------------------------------------------------------------- #
H = W = 120
GREEN_BGR = (40, 130, 60)     # 纯青果：HSV H=53、Lab a*=88
PALE_BGR = (200, 200, 230)    # 粉白转色：V=230 < 235，不属于镜面高光
RED_BGR = (20, 25, 160)       # 深红成熟：HSV H=1、Lab a*=180
WHITE_BGR = (255, 255, 255)   # 纯白强高光：V=255 且 S=0
LEAF_BGR = (30, 120, 40)      # 绿叶渗色


def disk_mask(cx: int = 60, cy: int = 60, r: int = 28) -> np.ndarray:
    """合成圆形果实二值掩码。"""
    canvas = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(canvas, (cx, cy), r, 1, -1)
    return canvas.astype(bool)


def ellipse_mask(cx: int, cy: int, rx: int, ry: int) -> np.ndarray:
    """合成椭圆果实二值掩码。"""
    canvas = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
    return canvas.astype(bool)


def paint(
    mask: np.ndarray,
    color: tuple,
    overrides: list | None = None,
) -> np.ndarray:
    """按掩码填充 BGR 颜色；``overrides`` 为 [(子区域布尔掩码, 颜色), ...]。"""
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[mask] = color
    for region, region_color in overrides or []:
        image[region & mask] = region_color
    return image


def make_mask(
    binary: np.ndarray,
    *,
    use_runtime_mask: bool = True,
    polygon=None,
    truncated: bool = False,
    frame_idx: int = 0,
) -> InstanceMask:
    """由二值掩码构造合法 ``InstanceMask`` 契约实例。"""
    ys, xs = np.where(binary)
    bbox = (
        (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        if len(xs) else (0.0, 0.0, 0.0, 0.0)
    )
    kwargs = {"mask": binary} if use_runtime_mask else {}
    if polygon is not None:
        kwargs["polygon"] = polygon
    return InstanceMask(
        frame_idx=frame_idx,
        bbox_xyxy=bbox,
        pixel_area=float(binary.sum()),
        seg_conf=0.9,
        occlusion_ratio=0.0,
        is_truncated=truncated,
        **kwargs,
    )


def estimator(**ripeness_overrides) -> AntiGlareRipenessEstimator:
    """构造判别器，可逐项覆盖 ``perception.ripeness`` 参数做消融实验。"""
    return AntiGlareRipenessEstimator(
        {"perception": {"ripeness": ripeness_overrides}} if ripeness_overrides else {}
    )


# =========================================================================== #
# 1. 配置与契约
# =========================================================================== #
class TestStep3Config(unittest.TestCase):
    def test_version_upgraded_and_all_tunables_present(self):
        config = load_pipeline_config()
        # 版本号逐步递增：旧用例改为前缀 + step 下界校验，避免每步反复改断言
        self.assertTrue(config["version"].startswith("0."), config["version"])
        self.assertGreaterEqual(int(config["version"].split("-step")[-1]), 3)
        rip = config["perception"]["ripeness"]
        for key in (
            "erode_kernel_px", "enable_anti_glare", "glare_v_min", "glare_s_max",
            "min_valid_pixel_ratio", "w_hsv_red", "w_lab_a", "green_max", "turning_max",
            "hsv_red_h_low", "hsv_red_h_high", "lab_a_low", "lab_a_high",
        ):
            self.assertIn(key, rip, f"缺少可调参数 {key}")
        self.assertEqual(rip["green_max"], 0.35)
        self.assertEqual(rip["turning_max"], 0.75)
        self.assertAlmostEqual(rip["w_hsv_red"] + rip["w_lab_a"], 1.0)
        self.assertTrue(rip["enable_anti_glare"])
        self.assertFalse(rip["classifier_fusion"]["enabled"])
        occ = config["perception"]["occlusion"]
        for key in (
            "neighbor_dilate_px", "w_neighbor_contact", "w_solidity_deficit",
            "truncated_penalty",
        ):
            self.assertIn(key, occ)

    def test_estimator_satisfies_base_interface(self):
        self.assertTrue(issubclass(AntiGlareRipenessEstimator, BaseRipenessEstimator))
        est = AntiGlareRipenessEstimator.from_config()
        self.assertAlmostEqual(est.green_max, 0.35)
        self.assertAlmostEqual(est.turning_max, 0.75)
        self.assertTrue(est.enable_anti_glare)
        self.assertEqual(est.erode_kernel_px, 2)
        self.assertIsInstance(est, BaseRipenessEstimator)

    def test_stage_mapping_uses_config_thresholds(self):
        est = estimator(green_max=0.5, turning_max=0.9)
        self.assertIs(est.stage_from_score(0.49), RipenessStage.GREEN)
        self.assertIs(est.stage_from_score(0.50), RipenessStage.TURNING)
        self.assertIs(est.stage_from_score(0.89), RipenessStage.TURNING)
        self.assertIs(est.stage_from_score(0.90), RipenessStage.RIPE)
        # 越界输入被安全裁剪，不会抛异常
        self.assertIs(est.stage_from_score(-3.0), RipenessStage.GREEN)
        self.assertIs(est.stage_from_score(3.0), RipenessStage.RIPE)


# =========================================================================== #
# 2. 三档单调性
# =========================================================================== #
class TestThreeStageMonotonicity(unittest.TestCase):
    def test_green_turning_ripe_scores_strictly_increasing(self):
        est = estimator()
        mask = disk_mask()
        half = np.zeros((H, W), dtype=bool)
        half[:, :60] = True

        green = est.analyze(paint(mask, GREEN_BGR), make_mask(mask))
        turning_img = paint(mask, RED_BGR, [(half, PALE_BGR)])
        turning = est.analyze(turning_img, make_mask(mask))
        ripe = est.analyze(paint(mask, RED_BGR), make_mask(mask))

        self.assertIs(est.stage_from_score(green.ripeness_score), RipenessStage.GREEN)
        self.assertIs(est.stage_from_score(turning.ripeness_score), RipenessStage.TURNING)
        self.assertIs(est.stage_from_score(ripe.ripeness_score), RipenessStage.RIPE)
        self.assertLess(green.ripeness_score, turning.ripeness_score)
        self.assertLess(turning.ripeness_score, ripe.ripeness_score)
        self.assertLess(green.hsv_red_ratio, turning.hsv_red_ratio)
        self.assertLess(turning.hsv_red_ratio, ripe.hsv_red_ratio)
        self.assertLess(green.lab_a_score, turning.lab_a_score)
        self.assertLess(turning.lab_a_score, ripe.lab_a_score)
        for features in (green, turning, ripe):
            self.assertTrue(0.0 <= features.ripeness_score <= 1.0)
            self.assertEqual(features.mask_source, "mask")

    def test_hsv_red_wraps_across_zero_and_180(self):
        """OpenCV 中红色跨 0°/180° 两端，两段都应计入转红面积。"""
        est = estimator()
        mask = disk_mask()
        # 低 H 端深红 + 高 H 端品红（H≈175），均满足饱和度阈值
        low_red = np.zeros((H, W), dtype=bool)
        low_red[:, :60] = True
        image = paint(mask, (20, 25, 160))          # H≈1
        image[low_red & mask] = (25, 20, 160)       # H≈177（B 略大于 G）
        features = est.analyze(image, make_mask(mask))
        self.assertGreater(features.hsv_red_ratio, 0.95)
        self.assertIs(est.stage_from_score(features.ripeness_score), RipenessStage.RIPE)

    def test_features_to_dict_is_serializable(self):
        est = estimator()
        features = est.analyze(paint(disk_mask(), RED_BGR), make_mask(disk_mask()))
        self.assertIsInstance(features, RipenessFeatures)
        payload = features.to_dict()
        json.dumps(payload)  # 不抛异常
        self.assertIn("hsv_red_ratio", payload)
        self.assertIn("mask_source", payload)


# =========================================================================== #
# 3. 抗反光消融（核心亮点）
# =========================================================================== #
class TestAntiGlareAblation(unittest.TestCase):
    def setUp(self):
        self.mask = disk_mask()
        self.glare = np.zeros((H, W), dtype=bool)
        self.glare[46:74, 46:74] = True            # 28x28 = 784 px
        self.ratio = float((self.glare & self.mask).sum()) / float(self.mask.sum())
        self.image = paint(self.mask, RED_BGR, [(self.glare, WHITE_BGR)])

    def test_glare_patch_is_25_to_35_percent(self):
        self.assertTrue(0.25 <= self.ratio <= 0.35, f"高光占比 {self.ratio:.3f}")

    def test_anti_glare_keeps_ripe_and_score_significantly_higher(self):
        on = estimator().analyze(self.image, make_mask(self.mask))
        off = estimator(enable_anti_glare=False).analyze(self.image, make_mask(self.mask))
        est = estimator()

        self.assertIs(est.stage_from_score(on.ripeness_score), RipenessStage.RIPE)
        self.assertGreater(on.ripeness_score, off.ripeness_score + 0.20)
        self.assertGreater(on.hsv_red_ratio, off.hsv_red_ratio)
        self.assertGreater(on.lab_a_score, off.lab_a_score)
        # 高光像素确实被从有效集合中剔除，而非仅事后调分
        self.assertLess(on.valid_pixel_count, off.valid_pixel_count)
        self.assertFalse(on.glare_fallback)
        self.assertTrue(on.anti_glare_enabled)
        self.assertFalse(off.anti_glare_enabled)
        # 关闭抗反光时 30% 白斑会把熟果误拉到转色档
        self.assertIs(est.stage_from_score(off.ripeness_score), RipenessStage.TURNING)

    def test_suppress_highlight_roi_channel_marks_valid_pixels(self):
        est = estimator()
        roi = est.suppress_highlight(self.image, make_mask(self.mask))
        self.assertEqual(roi.shape, (H, W, 4))
        valid = roi[..., 3] > 0
        self.assertFalse(valid[self.glare & self.mask].any(), "高光像素不应参与打分")
        self.assertTrue(valid[self.mask & ~self.glare].any())
        self.assertAlmostEqual(est.predict_score(roi), est.analyze(
            self.image, make_mask(self.mask)
        ).ripeness_score, places=6)

    def test_glare_thresholds_are_configurable(self):
        # 把 V 阈值抬高到 256，等于不剔除任何高光，效果应与关闭开关一致
        loose = estimator(glare_v_min=256).analyze(self.image, make_mask(self.mask))
        off = estimator(enable_anti_glare=False).analyze(self.image, make_mask(self.mask))
        self.assertAlmostEqual(loose.ripeness_score, off.ripeness_score, places=6)


# =========================================================================== #
# 4. 边界微腐蚀去渗色
# =========================================================================== #
class TestBoundaryErosion(unittest.TestCase):
    def test_erosion_removes_green_bleeding_and_recovers_true_score(self):
        mask = disk_mask()
        ring = mask & ~cv2.erode(
            mask.astype(np.uint8), np.ones((3, 3), np.uint8)
        ).astype(bool)
        contaminated = paint(mask, RED_BGR, [(ring, LEAF_BGR)])
        pure = paint(mask, RED_BGR)
        item = make_mask(mask)

        with_erode = estimator().analyze(contaminated, item)
        without_erode = estimator(erode_kernel_px=0).analyze(contaminated, item)
        truth = estimator().analyze(pure, item)

        self.assertTrue(with_erode.erosion_applied)
        self.assertFalse(without_erode.erosion_applied)
        self.assertGreater(with_erode.ripeness_score, without_erode.ripeness_score)
        self.assertLess(
            abs(with_erode.ripeness_score - truth.ripeness_score),
            abs(without_erode.ripeness_score - truth.ripeness_score),
        )
        self.assertLess(with_erode.valid_pixel_count, without_erode.valid_pixel_count)

    def test_even_kernel_is_promoted_to_symmetric_odd_kernel(self):
        # 2 -> 3x3，腐蚀结果应与显式 3 完全一致
        mask = disk_mask()
        image = paint(mask, RED_BGR)
        a = estimator(erode_kernel_px=2).analyze(image, make_mask(mask))
        b = estimator(erode_kernel_px=3).analyze(image, make_mask(mask))
        self.assertEqual(a.valid_pixel_count, b.valid_pixel_count)


# =========================================================================== #
# 5. 双通道掩码读取与回退
# =========================================================================== #
class TestDualChannelMaskFallback(unittest.TestCase):
    def test_polygon_rasterization_reconstructs_identical_binary_mask(self):
        rect = np.zeros((H, W), dtype=bool)
        rect[40:60, 40:60] = True
        polygon = [
            (40 / W, 40 / H), (59 / W, 40 / H),
            (59 / W, 59 / H), (40 / W, 59 / H),
        ]
        recovered = rasterize_polygon(polygon, (H, W))
        self.assertTrue(np.array_equal(recovered, rect))
        self.assertEqual(int(recovered.sum()), 400)

    def test_json_roundtrip_mask_none_falls_back_to_polygon_with_same_score(self):
        rect = np.zeros((H, W), dtype=bool)
        rect[40:60, 40:60] = True
        polygon = [
            (40 / W, 40 / H), (59 / W, 40 / H),
            (59 / W, 59 / H), (40 / W, 59 / H),
        ]
        image = paint(rect, RED_BGR)
        runtime = make_mask(rect)
        persisted = make_mask(rect, use_runtime_mask=False, polygon=polygon)
        self.assertIsNone(persisted.mask)

        # 模拟分支 1 -> JSON 落盘 -> 分支 2 反序列化（运行时 mask 必然丢失）
        restored = InstanceMask.from_json(persisted.to_json())
        self.assertIsNone(restored.mask)
        self.assertEqual(restored.polygon, persisted.polygon)

        est = estimator()
        binary, source = est.resolve_foreground(restored, (H, W))
        self.assertEqual(source, "polygon")
        self.assertTrue(np.array_equal(binary, rect))
        self.assertAlmostEqual(
            est.analyze(image, runtime).ripeness_score,
            est.analyze(image, restored).ripeness_score,
            places=6,
        )

    def test_bbox_fallback_when_both_channels_absent(self):
        binary, source = resolve_foreground(
            InstanceMask(0, (10.0, 20.0, 30.0, 40.0), 100.0, 0.8, 0.0, False),
            (H, W),
        )
        self.assertEqual(source, "bbox")
        self.assertEqual(int(binary.sum()), 21 * 21)

    def test_mask_resolution_is_shared_by_occlusion_and_ripeness(self):
        rect = np.zeros((H, W), dtype=bool)
        rect[30:50, 30:50] = True
        item = make_mask(rect)
        a = estimator().resolve_foreground(item, (H, W))[0]
        b = resolve_foreground(item, (H, W))[0]
        self.assertTrue(np.array_equal(a, b))


# =========================================================================== #
# 6. 极端兜底：不除零、不抛异常
# =========================================================================== #
class TestExtremeFallback(unittest.TestCase):
    def test_all_glare_fruit_falls_back_safely(self):
        est = estimator()
        mask = disk_mask()
        image = paint(mask, WHITE_BGR)
        features = est.analyze(image, make_mask(mask))
        self.assertTrue(features.glare_fallback)
        self.assertGreater(features.valid_pixel_count, 0)
        self.assertTrue(0.0 <= features.ripeness_score <= 1.0)
        self.assertIs(est.stage_from_score(features.ripeness_score), RipenessStage.GREEN)

    def test_tiny_target_skips_erosion_without_losing_mask(self):
        est = estimator()
        tiny = np.zeros((H, W), dtype=bool)
        tiny[60, 60] = True
        features = est.analyze(paint(tiny, RED_BGR), make_mask(tiny))
        self.assertFalse(features.erosion_applied)
        self.assertEqual(features.valid_pixel_count, 1)
        self.assertAlmostEqual(features.ripeness_score, 1.0, places=5)

    def test_empty_mask_never_divides_by_zero(self):
        est = estimator()
        empty = np.zeros((H, W), dtype=bool)
        image = np.zeros((H, W, 3), dtype=np.uint8)
        features = est.analyze(image, make_mask(empty))
        self.assertEqual(features.valid_pixel_count, 0)
        self.assertAlmostEqual(features.ripeness_score, 0.0)
        self.assertFalse(np.isnan(features.ripeness_score))

    def test_empty_roi_and_3channel_roi(self):
        est = estimator()
        roi = np.zeros((H, W, 4), dtype=np.uint8)
        self.assertAlmostEqual(est.predict_score(roi), 0.0)
        bgr = paint(disk_mask(), RED_BGR)
        # 3 通道 ROI 无有效像素通道，全图（含黑色背景）参与统计，分数被稀释
        unmasked = est.predict_score(bgr)
        self.assertGreater(unmasked, 0.0)
        masked = est.predict_score(est.suppress_highlight(bgr, make_mask(disk_mask())))
        self.assertGreater(masked, unmasked)

    def test_estimate_with_empty_masks(self):
        self.assertEqual(estimator().estimate(np.zeros((H, W, 3), np.uint8), []), [])

    def test_estimate_rejects_wrong_type(self):
        with self.assertRaises(TypeError):
            estimator().estimate(np.zeros((H, W, 3), np.uint8), [object()])


# =========================================================================== #
# 7. 分类器融合预留接口
# =========================================================================== #
class TestClassifierFusionHook(unittest.TestCase):
    def test_default_disabled_ignores_external_probability(self):
        est = estimator()
        image = paint(disk_mask(), GREEN_BGR)
        item = make_mask(disk_mask())
        base = est.analyze(image, item)
        fused = est.analyze(image, item, external_prob=1.0)
        self.assertFalse(fused.classifier_fused)
        self.assertAlmostEqual(base.ripeness_score, fused.ripeness_score)
        dets = est.estimate(image, [item], external_probs=[1.0])
        self.assertAlmostEqual(dets[0].ripeness_score, base.ripeness_score)

    def test_enabled_fusion_blends_physical_and_external_scores(self):
        est = estimator(classifier_fusion={"enabled": True, "weight": 0.5})
        image = paint(disk_mask(), GREEN_BGR)
        item = make_mask(disk_mask())
        features = est.analyze(image, item, external_prob=1.0)
        self.assertTrue(features.classifier_fused)
        self.assertAlmostEqual(features.physical_score, 0.0, places=5)
        self.assertAlmostEqual(features.ripeness_score, 0.5, places=5)
        dets = est.estimate(image, [item], external_probs=[0.8])
        self.assertAlmostEqual(dets[0].ripeness_score, 0.4, places=5)
        self.assertIs(dets[0].ripeness_stage, RipenessStage.TURNING)

    def test_probability_out_of_range_is_clipped(self):
        est = estimator(classifier_fusion={"enabled": True, "weight": 1.0})
        self.assertAlmostEqual(est.fuse_external_probability(0.2, 5.0), 1.0)
        self.assertAlmostEqual(est.fuse_external_probability(0.2, -1.0), 0.0)
        self.assertAlmostEqual(est.fuse_external_probability(0.2, None), 0.2)


# =========================================================================== #
# 8. 单帧几何遮挡初估
# =========================================================================== #
class TestGeometricOcclusion(unittest.TestCase):
    def setUp(self):
        self.occ = GeometricOcclusionEstimator.from_config()
        self.solo = ellipse_mask(60, 60, 28, 28)
        bite_img = np.zeros((H, W), dtype=np.uint8)
        bite_img[self.solo] = 1
        cv2.fillPoly(bite_img, [np.array([[60, 20], [45, 60], [75, 60]], np.int32)], 0)
        self.bite = bite_img.astype(bool)
        self.near_a = ellipse_mask(35, 60, 18, 22)
        self.near_b = ellipse_mask(71, 60, 18, 22)

    def test_isolated_convex_fruit_has_near_zero_occlusion(self):
        features = self.occ.analyze([make_mask(self.solo)], (H, W))[0]
        self.assertIsInstance(features, OcclusionFeatures)
        self.assertAlmostEqual(features.occlusion_ratio, 0.0, places=4)
        self.assertAlmostEqual(features.neighbor_contact, 0.0)
        self.assertAlmostEqual(features.solidity_deficit, 0.0)

    def test_leaf_bite_concavity_raises_occlusion(self):
        features = self.occ.analyze([make_mask(self.bite)], (H, W))[0]
        self.assertGreater(features.solidity_deficit, 0.8)
        self.assertGreater(features.occlusion_ratio, 0.5)

    def test_touching_neighbor_raises_occlusion(self):
        features = self.occ.analyze(
            [make_mask(self.near_a), make_mask(self.near_b)], (H, W)
        )[0]
        self.assertGreater(features.neighbor_contact, 0.10)
        self.assertGreater(features.occlusion_ratio, 0.08)

    def test_solo_strictly_lower_than_bite_and_neighbor(self):
        solo = self.occ.estimate([make_mask(self.solo)], (H, W))[0]
        bite = self.occ.estimate([make_mask(self.bite)], (H, W))[0]
        near = self.occ.estimate(
            [make_mask(self.near_a), make_mask(self.near_b)], (H, W)
        )[0]
        self.assertLess(solo, near)
        self.assertLess(solo, bite)
        self.assertLess(near, bite)

    def test_truncation_gives_occlusion_floor(self):
        item = make_mask(self.solo, truncated=True)
        features = self.occ.analyze([item], (H, W))[0]
        self.assertGreaterEqual(features.occlusion_ratio, 0.30)
        self.assertTrue(features.is_truncated)

    def test_empty_and_zero_area_inputs(self):
        self.assertEqual(self.occ.estimate([], (H, W)), [])
        empty = np.zeros((H, W), dtype=bool)
        features = self.occ.analyze([make_mask(empty)], (H, W))[0]
        self.assertAlmostEqual(features.occlusion_ratio, 0.0)
        self.assertEqual(features.foreground_pixels, 0)

    def test_output_order_range_and_shape_inference(self):
        items = [make_mask(self.near_b), make_mask(self.solo)]
        values = self.occ.estimate(items)   # 不传 frame_shape，从运行时 mask 推断
        self.assertEqual(len(values), 2)
        for value in values:
            self.assertTrue(0.0 <= value <= 1.0)
        self.assertGreater(values[0], values[1])   # 第一个是贴邻果

    def test_features_to_dict(self):
        payload = self.occ.analyze([make_mask(self.solo)], (H, W))[0].to_dict()
        json.dumps(payload)
        self.assertIn("neighbor_contact", payload)
        self.assertIn("solidity_deficit", payload)


# =========================================================================== #
# 9. 单帧联合感知装配（端到端）
# =========================================================================== #
class _StubSegmenter(BaseSegmenter):
    """Mock 分支 1：只返回预置掩码，并把 frame_idx 写到掩码上（模拟真实分割器）。"""

    def __init__(self, masks):
        super().__init__({})
        self.masks = list(masks)
        self.calls = []

    def load_weights(self, weight_path):
        return None

    def segment(self, frame, frame_idx=0):
        self.calls.append(frame_idx)
        return [replace(item, frame_idx=int(frame_idx)) for item in self.masks]

    def segment_batch(self, frames, start_frame_idx=0):
        return [self.segment(f, start_frame_idx + i) for i, f in enumerate(frames)]


class TestSingleFramePerceptor(unittest.TestCase):
    def setUp(self):
        self.config = load_pipeline_config()
        self.green_mask = ellipse_mask(32, 60, 20, 24)
        self.ripe_mask = ellipse_mask(85, 60, 20, 24)
        bite_img = np.zeros((H, W), dtype=np.uint8)
        bite_img[self.ripe_mask] = 1
        cv2.fillPoly(bite_img, [np.array([[85, 36], [72, 60], [98, 60]], np.int32)], 0)
        self.ripe_mask = bite_img.astype(bool)

        self.image = np.zeros((H, W, 3), dtype=np.uint8)
        self.image[self.green_mask] = GREEN_BGR
        self.image[self.ripe_mask] = RED_BGR

        self.masks = [
            make_mask(self.green_mask),
            make_mask(self.ripe_mask, truncated=True),
        ]

    def _build(self):
        segmenter = _StubSegmenter(self.masks)
        return SingleFramePerceptor(
            segmenter,
            ripeness=AntiGlareRipenessEstimator(self.config),
            occlusion=GeometricOcclusionEstimator(self.config),
            config=self.config,
        ), segmenter

    def test_end_to_end_outputs_valid_frame_detections(self):
        perceptor, segmenter = self._build()
        detections = perceptor.perceive(self.image, frame_idx=7)

        self.assertEqual(len(detections), 2)
        self.assertEqual(segmenter.calls, [7])
        for det in detections:
            self.assertIsInstance(det, FrameDetection)
            self.assertEqual(det.frame_idx, 7)
            self.assertTrue(0.0 <= det.ripeness_score <= 1.0)
            self.assertTrue(0.0 <= det.occlusion_ratio <= 1.0)
            # 完整 JSON 往返，反向验证全部字段校验通过
            restored = FrameDetection.from_json(det.to_json())
            self.assertEqual(restored.ripeness_stage, det.ripeness_stage)
            self.assertAlmostEqual(restored.occlusion_ratio, det.occlusion_ratio)

        self.assertIs(detections[0].ripeness_stage, RipenessStage.GREEN)
        self.assertIs(detections[1].ripeness_stage, RipenessStage.RIPE)
        self.assertLess(detections[0].ripeness_score, detections[1].ripeness_score)

    def test_occlusion_is_backfilled_not_left_at_branch1_default(self):
        perceptor, _ = self._build()
        detections, masks = perceptor.perceive_with_masks(self.image, 0)
        self.assertEqual(len(masks), len(detections))
        for mask in masks:
            self.assertAlmostEqual(mask.occlusion_ratio, 0.0)   # 分支 1 默认 0
        self.assertGreater(detections[1].occlusion_ratio, 0.30)  # 咬缺 + 截断
        self.assertLess(detections[0].occlusion_ratio, 0.10)

    def test_detection_carries_branch1_geometry_and_confidence(self):
        perceptor, _ = self._build()
        det = perceptor.perceive(self.image, 0)[0]
        self.assertAlmostEqual(det.seg_conf, 0.9)
        self.assertAlmostEqual(det.pixel_area, float(self.green_mask.sum()))
        self.assertEqual(tuple(det.bbox_xyxy), tuple(self.masks[0].bbox_xyxy))
        self.assertFalse(det.is_truncated)
        self.assertTrue(perceptor.perceive(self.image, 0)[1].is_truncated)

    def test_functional_entry_and_multi_frame_helper(self):
        perceptor, _ = self._build()
        functional = perceive_frame(
            self.image, 3, _StubSegmenter(self.masks),
            ripeness=AntiGlareRipenessEstimator(self.config),
            occlusion=GeometricOcclusionEstimator(self.config),
        )
        self.assertEqual([d.frame_idx for d in functional], [3, 3])
        batches = perceptor.perceive_frames([self.image, self.image], start_frame_idx=10)
        self.assertEqual([len(b) for b in batches], [2, 2])
        self.assertEqual([d.frame_idx for d in batches[1]], [11, 11])

    def test_from_config_rejects_missing_weights(self):
        with self.assertRaises(SystemExit) as ctx:
            SingleFramePerceptor.from_config(weights="definitely_missing_weights.pt")
        self.assertIn("不自动下载", str(ctx.exception))

    def test_empty_segmentation_returns_empty_list(self):
        perceptor, _ = self._build()
        perceptor.segmenter = _StubSegmenter([])
        self.assertEqual(perceptor.perceive(self.image, 0), [])


# =========================================================================== #
# 10. 联合可视化脚本（纯函数 + Mock 端到端）
# =========================================================================== #
class _StubPerceptor:
    """Mock 单帧感知器：不触碰任何权重，返回一果一掩码。"""

    def perceive_with_masks(self, image, frame_idx=0):
        det = FrameDetection(
            frame_idx=frame_idx, bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
            pixel_area=1600.0, seg_conf=0.91,
            ripeness_stage=RipenessStage.RIPE, ripeness_score=0.93,
            occlusion_ratio=0.12, is_truncated=False,
        )
        mask = InstanceMask(
            frame_idx=frame_idx, bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
            pixel_area=1600.0, seg_conf=0.91, occlusion_ratio=0.0,
            is_truncated=False,
            polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
        )
        return [det], [mask]


class TestInferPerception(unittest.TestCase):
    def test_draw_overlay_changes_pixels_and_uses_stage_colors(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        dets, masks = _StubPerceptor().perceive_with_masks(image, 0)
        canvas = draw_perception_overlay(image, dets, masks)
        self.assertEqual(canvas.shape, image.shape)
        self.assertTrue(np.any(canvas != image))

    def test_summarize_counts_stages(self):
        dets, _ = _StubPerceptor().perceive_with_masks(
            np.zeros((100, 100, 3), np.uint8), 0
        )
        text, stats = summarize_perception([(Path("demo.jpg"), dets)])
        self.assertEqual(stats["fruit_count"], 1)
        self.assertEqual(stats["stage_counts"]["ripe"], 1)
        self.assertIn("青果 / 转色 / 熟", text)

    def test_run_perception_writes_visualization_and_json_with_chinese_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "中文测试图.jpg"
            ok, buffer = cv2.imencode(
                ".jpg", np.zeros((100, 100, 3), dtype=np.uint8)
            )
            self.assertTrue(ok)
            image_path.write_bytes(buffer.tobytes())
            out = root / "outputs"

            result = run_perception(
                root, out, perceptor=_StubPerceptor(), frame_idx=5
            )
            self.assertEqual(len(result["saved"]), 1)
            self.assertTrue((out / "中文测试图_perception.jpg").is_file())
            self.assertTrue(result["json_path"].is_file())
            report = json.loads(result["json_path"].read_text(encoding="utf-8"))
            self.assertTrue(report["pipeline_version"].startswith("0."))
            self.assertGreaterEqual(
                int(report["pipeline_version"].split("-step")[-1]), 3
            )
            self.assertEqual(report["summary"]["fruit_count"], 1)
            self.assertEqual(report["images"][0]["frame_idx"], 5)
            self.assertEqual(
                report["images"][0]["detections"][0]["ripeness_stage"], "ripe"
            )
            # 写出的可视化图仍可被 imdecode 正确读回
            self.assertIsNotNone(read_image(result["saved"][0]))

    def test_run_perception_with_real_perceptor_and_mock_segmenter(self):
        """真实分支2 + 遮挡初估 + 可视化脚本全链路，仅分支1 用 Mock。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (60, 100)
            green = np.zeros(shape, dtype=np.uint8)
            red = np.zeros(shape, dtype=np.uint8)
            cv2.ellipse(green, (30, 30), (12, 14), 0, 0, 360, 1, -1)
            cv2.ellipse(red, (75, 30), (12, 14), 0, 0, 360, 1, -1)
            green, red = green.astype(bool), red.astype(bool)
            image = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
            image[green] = GREEN_BGR
            image[red] = RED_BGR
            ok, buffer = cv2.imencode(".jpg", image)
            self.assertTrue(ok)
            (root / "frame.jpg").write_bytes(buffer.tobytes())

            config = load_pipeline_config()
            perceptor = SingleFramePerceptor(
                _StubSegmenter([make_mask(green), make_mask(red)]),
                ripeness=AntiGlareRipenessEstimator(config),
                occlusion=GeometricOcclusionEstimator(config),
                config=config,
            )
            result = run_perception(root, root / "out", perceptor=perceptor)
            self.assertEqual(len(result["saved"]), 1)
            report = json.loads(result["json_path"].read_text(encoding="utf-8"))
            stages = [
                d["ripeness_stage"]
                for d in report["images"][0]["detections"]
            ]
            self.assertEqual(stages, ["green", "ripe"])
            self.assertEqual(
                report["summary"]["stage_counts"],
                {"green": 1, "turning": 0, "ripe": 1},
            )

    def test_run_perception_refuses_nonexistent_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok, buffer = cv2.imencode(
                ".jpg", np.zeros((60, 60, 3), dtype=np.uint8)
            )
            (root / "a.jpg").write_bytes(buffer.tobytes())
            with self.assertRaises(SystemExit) as ctx:
                run_perception(root, root / "out", weights="no_such_weights.pt")
            self.assertIn("不自动下载", str(ctx.exception))

    def test_read_write_image_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "测试.png"
            image = np.full((20, 30, 3), 127, dtype=np.uint8)
            self.assertTrue(write_image(path, image, ".png"))
            loaded = read_image(path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, image.shape)

    def test_parser_defaults(self):
        args = build_parser().parse_args(["--source", "data/samples/demo.jpg"])
        self.assertEqual(args.output, "outputs")
        self.assertEqual(args.frame_idx, 0)
        self.assertEqual(args.config, "configs/pipeline.yaml")


if __name__ == "__main__":
    unittest.main(verbosity=2)
