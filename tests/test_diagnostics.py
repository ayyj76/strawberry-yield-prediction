"""Step 7 离线单元测试：数据拉取转换 + 三个诊断脚本 + 下载器纯函数。

约束
----
* **100% 离线**：不发起任何网络请求（下载器的连通性逻辑只测纯函数与本地复用）；
* 全部使用内存合成图 + Mock 分割器，不依赖真实数据集与权重；
* 覆盖 Windows 中文路径写盘；
* 直接运行：``py -3.10 tests/test_diagnostics.py``。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.perception.segmenter import BaseSegmenter, load_pipeline_config  # noqa: E402
from src.schemas import InstanceMask  # noqa: E402
from src.utils.downloader import detect_proxy, parallel_download, plan_chunks  # noqa: E402
from src.video_io import write_image  # noqa: E402


def load_script(name: str):
    """按文件路径加载 ``scripts/*.py``（脚本不在包内，需显式加载）。

    必须先把模块注册进 ``sys.modules``，否则 ``@dataclass`` 在解析类型注解时
    找不到 ``cls.__module__`` 对应的模块对象（dataclasses 的内部实现依赖）。
    """
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fetch_ds = load_script("fetch_and_prepare_dataset")
inspect_ds = load_script("inspect_dataset")
diagnose_rip = load_script("diagnose_ripeness")
diagnose_vid = load_script("diagnose_video")
setup_env = load_script("setup_environment")


# --------------------------------------------------------------------------- #
# 合成数据工具
# --------------------------------------------------------------------------- #
def make_scene(width: int = 160, height: int = 120, offset: int = 0, glare: bool = False) -> np.ndarray:
    """合成一张「绿背景 + 红色果实 + 可选白色高光」的 BGR 图。"""
    image = np.full((height, width, 3), 30, dtype=np.uint8)
    image[:, :, 1] = 120  # 绿叶背景
    cx = 40 + offset
    image[30:90, cx:cx + 50] = (20, 20, 205)  # 红色果实
    if glare:
        image[36:52, cx + 8:cx + 26] = (245, 245, 245)
    return image


def make_mask(width: int, height: int, offset: int = 0, frame_idx: int = 0) -> InstanceMask:
    """与 :func:`make_scene` 对齐的合成实例掩码。"""
    x1, y1, x2, y2 = 40 + offset, 30, 90 + offset, 90
    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True
    polygon = [
        (x1 / width, y1 / height),
        (x2 / width, y1 / height),
        (x2 / width, y2 / height),
        (x1 / width, y2 / height),
    ]
    return InstanceMask(
        frame_idx=frame_idx,
        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        pixel_area=float(mask.sum()),
        seg_conf=0.9,
        occlusion_ratio=0.0,
        is_truncated=False,
        mask_ref=None,
        polygon=polygon,
        mask=mask,
    )


class MockSegmenter(BaseSegmenter):
    """离线 Mock 分割器：按帧序号平移一个固定尺寸的实例。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None, detect: bool = True) -> None:
        super().__init__(config)
        self.detect = detect
        self.calls = 0

    def load_weights(self, weight_path: Any) -> None:  # noqa: D401 - 测试桩
        return None

    def segment(self, frame: np.ndarray, frame_idx: int = 0) -> List[InstanceMask]:
        self.calls += 1
        if not self.detect:
            return []
        height, width = frame.shape[:2]
        return [make_mask(width, height, offset=int(frame_idx) * 3, frame_idx=int(frame_idx))]

    def segment_batch(
        self, frames: Sequence[np.ndarray], start_frame_idx: int = 0
    ) -> List[List[InstanceMask]]:
        return [
            self.segment(frame, int(start_frame_idx) + offset)
            for offset, frame in enumerate(frames)
        ]


class TempDirMixin:
    """创建含中文的临时目录，验证中文路径兼容。"""

    def setUp(self) -> None:  # noqa: D401 - unittest 钩子
        self._temp = tempfile.mkdtemp(prefix="strawberry_diag_")
        self.root = Path(self._temp) / "中文目录"
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:  # noqa: D401
        shutil.rmtree(self._temp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 1. 多边形与标签工具
# --------------------------------------------------------------------------- #
class TestPolygonAndLabels(unittest.TestCase):
    def test_normalize_polygon_clips_and_normalizes(self):
        flat = fetch_ds.normalize_polygon(
            [[-10, -10], [200, -5], [200, 200], [-10, 200]], 100, 100
        )
        self.assertIsNotNone(flat)
        assert flat is not None
        self.assertTrue(all(0.0 <= value <= 1.0 for value in flat))
        self.assertAlmostEqual(fetch_ds.polygon_area_ratio(flat), 1.0, places=3)

    def test_normalize_polygon_rejects_degenerate(self):
        # 共线三点 -> 面积为 0
        self.assertIsNone(
            fetch_ds.normalize_polygon([[0, 0], [10, 10], [20, 20]], 100, 100)
        )
        # 少于 3 点
        self.assertIsNone(fetch_ds.normalize_polygon([[0, 0], [10, 10]], 100, 100))
        # 非法尺寸
        self.assertIsNone(fetch_ds.normalize_polygon([[0, 0], [5, 0], [5, 5]], 0, 100))

    def test_canonical_stage_mapping(self):
        cases = {
            "Mature": "ripe",
            "Semi-Mature": "turning",
            "Green": "green",
            "strawberry": "fruit",
            "Pipe": None,
            "Old-Leaf": None,
            "Flower": None,
            "strawberry-green": "green",
        }
        for label, expected in cases.items():
            self.assertEqual(
                fetch_ds.canonical_stage(label), expected, msg=f"label={label}"
            )

    def test_extra_fruit_labels(self):
        self.assertIsNone(fetch_ds.canonical_stage("berry-01"))
        self.assertEqual(
            fetch_ds.canonical_stage("berry-01", extra_fruit_labels=["berry-01"]), "fruit"
        )


# --------------------------------------------------------------------------- #
# 2. 三种格式转换（含中文路径）
# --------------------------------------------------------------------------- #
class TestFormatConversion(TempDirMixin, unittest.TestCase):
    def _write_image(self, path: Path, offset: int = 0) -> np.ndarray:
        image = make_scene(offset=offset)
        write_image(path, image)
        return image

    def test_labelme_conversion(self):
        root = self.root / "labelme"
        root.mkdir()
        image_path = root / "frame_0001.png"
        self._write_image(image_path)
        payload = {
            "version": "5.0",
            "imagePath": "frame_0001.png",
            "imageWidth": 160,
            "imageHeight": 120,
            "shapes": [
                {"label": "Mature", "shape_type": "polygon",
                 "points": [[40, 30], [90, 30], [90, 90], [40, 90]]},
                {"label": "Green", "shape_type": "polygon",
                 "points": [[100, 20], [140, 20], [140, 70], [100, 70]]},
                {"label": "Pipe", "shape_type": "polygon",
                 "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            ],
        }
        (root / "frame_0001.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        self.assertEqual(fetch_ds.detect_annotation_format(root), "labelme")
        samples, stats, fmt = fetch_ds.load_samples(root)
        self.assertEqual(fmt, "labelme")
        self.assertEqual(stats.images_kept, 1)
        self.assertEqual(stats.instances, 2)          # Pipe 被正确过滤
        self.assertEqual(len(samples[0].instances), 2)
        self.assertEqual(samples[0].class_hist, {"ripe": 1, "green": 1})
        self.assertEqual(samples[0].width, 160)

    def test_labelme_rescaled_polygon(self):
        root = self.root / "labelme_scaled"
        root.mkdir()
        self._write_image(root / "a.png")
        payload = {
            "imagePath": "a.png",
            "imageWidth": 80,   # 标注坐标基于 80x60，实际图 160x120
            "imageHeight": 60,
            "shapes": [
                {"label": "Mature", "shape_type": "polygon",
                 "points": [[20, 15], [45, 15], [45, 45], [20, 45]]},
            ],
        }
        (root / "a.json").write_text(json.dumps(payload), encoding="utf-8")
        samples, stats, _ = fetch_ds.load_samples(root)
        self.assertEqual(stats.images_kept, 1)
        flat = samples[0].instances[0][1]
        # 归一化后 x 范围约 0.25~0.56
        xs = flat[0::2]
        self.assertGreater(min(xs), 0.2)
        self.assertLess(max(xs), 0.6)

    def test_coco_conversion_and_rle_counting(self):
        root = self.root / "coco"
        (root / "images").mkdir(parents=True)
        self._write_image(root / "images" / "img1.jpg")
        payload = {
            "images": [{"id": 1, "file_name": "img1.jpg", "width": 160, "height": 120}],
            "categories": [
                {"id": 1, "name": "ripe strawberry"},
                {"id": 2, "name": "green"},
                {"id": 3, "name": "pipe"},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
                 "segmentation": [[40, 30, 90, 30, 90, 90, 40, 90]]},
                {"id": 2, "image_id": 1, "category_id": 2, "iscrowd": 0,
                 "segmentation": [[100, 20, 140, 20, 140, 70, 100, 70]]},
                {"id": 3, "image_id": 1, "category_id": 3, "iscrowd": 0,
                 "segmentation": [[0, 0, 10, 0, 10, 10]]},
                {"id": 4, "image_id": 1, "category_id": 1, "iscrowd": 0,
                 "segmentation": {"counts": "abc", "size": [120, 160]}},
            ],
        }
        (root / "instances.json").write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(fetch_ds.detect_annotation_format(root), "coco")
        samples, stats, fmt = fetch_ds.load_samples(root)
        self.assertEqual(fmt, "coco")
        self.assertEqual(stats.images_kept, 1)
        self.assertEqual(stats.instances, 2)
        self.assertEqual(stats.rle_annotations, 1)
        self.assertEqual(samples[0].class_hist, {"ripe": 1, "green": 1})

    def test_mask_png_conversion(self):
        import cv2

        root = self.root / "masks_ds"
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir()
        self._write_image(root / "images" / "img1.png")
        mask = np.zeros((120, 160), dtype=np.uint8)
        mask[30:90, 40:90] = 1
        mask[20:70, 100:140] = 2
        self.assertTrue(cv2.imwrite(str(root / "masks" / "img1.png"), mask))
        self.assertEqual(fetch_ds.detect_annotation_format(root), "mask_png")
        samples, stats, fmt = fetch_ds.load_samples(root, fmt="mask_png")
        self.assertEqual(fmt, "mask_png")
        self.assertEqual(stats.images_seen, 1)
        self.assertEqual(stats.instances, 2)
        self.assertEqual(len(samples[0].instances), 2)
        # 多边形应为一个矩形（4 点，approxPolyDP 后不会退化）
        self.assertGreaterEqual(len(samples[0].instances[0][1]) // 2, 3)

    def test_mask_png_groundtruth_split_layout(self):
        """StrawDI 风格：<split>/images + <split>/groundtruth，test 划分需独立保留。"""
        import cv2

        root = self.root / "strawdi_like"
        for split in ("train", "test"):
            (root / split / "images").mkdir(parents=True)
            (root / split / "groundtruth").mkdir()
        self._write_image(root / "train" / "images" / "a.png")
        self._write_image(root / "test" / "images" / "b.png", offset=10)

        train_mask = np.zeros((120, 160), dtype=np.uint8)
        train_mask[30:90, 40:90] = 1
        train_mask[20:70, 100:140] = 2
        test_mask = np.zeros((120, 160), dtype=np.uint8)
        test_mask[30:90, 50:100] = 1
        write_image(root / "train" / "groundtruth" / "a.png", train_mask)
        write_image(root / "test" / "groundtruth" / "b.png", test_mask)

        self.assertEqual(fetch_ds.detect_annotation_format(root), "mask_png")
        samples, stats, _ = fetch_ds.load_samples(root)
        self.assertEqual(stats.images_kept, 2)
        self.assertEqual(stats.instances, 3)  # 2 + 1
        # 掩码目录里的 PNG 不能被当成原图重复计数
        self.assertEqual(stats.images_seen, 2)

        by_split = {item.split: item for item in samples}
        self.assertEqual(set(by_split), {"train", "test"})
        # test 必须原样保留，不能被 assign_splits 重新划分
        assigned = fetch_ds.assign_splits(samples, val_ratio=0.2, seed=0)
        self.assertEqual(sum(1 for item in assigned if item.split == "test"), 1)
        self.assertEqual(sum(1 for item in assigned if item.split == "train"), 1)

    def test_yolo_conversion_validates_lines(self):
        root = self.root / "yolo"
        (root / "images" / "train").mkdir(parents=True)
        (root / "labels" / "train").mkdir(parents=True)
        self._write_image(root / "images" / "train" / "a.png")
        (root / "labels" / "train" / "a.txt").write_text(
            "0 0.25 0.25 0.55 0.25 0.55 0.75 0.25 0.75\n"
            "0 0.1 0.1 0.2\n"                       # 点数不足 -> 非法
            "0 0.1 0.1 0.2 1.5 0.3 0.4\n",          # 越界 -> 非法
            encoding="utf-8",
        )
        samples, stats, fmt = fetch_ds.load_samples(root)
        self.assertEqual(fmt, "yolo")
        self.assertEqual(stats.invalid_lines, 2)
        self.assertEqual(stats.instances, 1)
        self.assertEqual(samples[0].class_hist, {"fruit": 1})


# --------------------------------------------------------------------------- #
# 3. 抽样 / 划分 / 去重 / 写盘
# --------------------------------------------------------------------------- #
class TestSamplingAndSplit(TempDirMixin, unittest.TestCase):
    def _sample(self, name: str, stages: List[str], split: str = "") -> Any:
        hist: Dict[str, int] = {}
        for stage in stages:
            hist[stage] = hist.get(stage, 0) + 1
        return fetch_ds.Sample(
            image_path=self.root / f"{name}.png",
            split=split,
            instances=[(fetch_ds.STAGE_CLASS_ID[stages[0]], [0.1, 0.1, 0.2, 0.1, 0.2, 0.2])],
            class_hist=hist,
            width=100,
            height=100,
        )

    def test_stratified_sample_keeps_all_stages(self):
        samples = [self._sample(f"g{i}", ["green"]) for i in range(30)]
        samples += [self._sample(f"t{i}", ["turning"]) for i in range(10)]
        samples += [self._sample(f"r{i}", ["ripe", "green"]) for i in range(10)]
        kept = fetch_ds.stratified_sample(samples, max_images=25, seed=42)
        self.assertEqual(len(kept), 25)
        stages = set()
        for sample in kept:
            stages.update(sample.class_hist)
        self.assertEqual(stages, {"green", "turning", "ripe"})
        # 同一种子结果可复现
        again = fetch_ds.stratified_sample(samples, max_images=25, seed=42)
        self.assertEqual([str(s.image_path) for s in kept], [str(s.image_path) for s in again])

    def test_stratified_sample_no_limit(self):
        samples = [self._sample(f"g{i}", ["green"]) for i in range(5)]
        self.assertEqual(len(fetch_ds.stratified_sample(samples, 0)), 5)
        self.assertEqual(len(fetch_ds.stratified_sample(samples, 600)), 5)

    def test_assign_splits_ratio_and_non_empty(self):
        samples = [self._sample(f"a{i}", ["green"]) for i in range(20)]
        assigned = fetch_ds.assign_splits(samples, val_ratio=0.2, seed=0)
        train = sum(1 for item in assigned if item.split == "train")
        val = sum(1 for item in assigned if item.split == "val")
        self.assertEqual((train, val), (16, 4))

    def test_assign_splits_preserves_source(self):
        samples = [self._sample(f"a{i}", ["green"], split="train") for i in range(6)]
        samples += [self._sample(f"b{i}", ["green"], split="val") for i in range(2)]
        assigned = fetch_ds.assign_splits(samples)
        self.assertEqual(sum(1 for item in assigned if item.split == "val"), 2)

    def test_dedupe_detects_cross_split_duplicates(self):
        image = make_scene()
        first = self.root / "train_a.png"
        second = self.root / "val_a.png"
        write_image(first, image)
        write_image(second, image)
        samples = [
            fetch_ds.Sample(image_path=first, split="train", instances=[(2, [0.1, 0.1, 0.2, 0.1, 0.2, 0.2])]),
            fetch_ds.Sample(image_path=second, split="val", instances=[(2, [0.1, 0.1, 0.2, 0.1, 0.2, 0.2])]),
        ]
        kept, stats = fetch_ds.dedupe_samples(samples)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["duplicates_removed"], 1)
        self.assertEqual(stats["cross_split_groups"], 1)

    def test_write_yolo_dataset_and_single_class_merge(self):
        image = make_scene()
        image_path = self.root / "src_img.png"
        write_image(image_path, image)
        samples = [
            fetch_ds.Sample(
                image_path=image_path,
                split="train",
                instances=[(2, [0.25, 0.25, 0.55, 0.25, 0.55, 0.75, 0.25, 0.75])],
                class_hist={"ripe": 1},
                width=160,
                height=120,
            )
        ]
        work = self.root / "中间数据集"
        written = fetch_ds.write_yolo_dataset(samples, work)
        self.assertEqual(written["splits"]["train"]["images"], 1)
        dst = self.root / "单类数据集"
        stats = fetch_ds.prepare_dataset(work, dst)
        self.assertEqual(stats.images_copied, 1)
        self.assertEqual(stats.lines_kept, 1)
        self.assertEqual(stats.original_class_counts, {"2": 1})
        label = dst / "labels" / "train" / "src_img.txt"
        self.assertTrue(label.is_file())
        self.assertTrue(label.read_text(encoding="utf-8").startswith("0 "))
        self.assertTrue((dst / "data.yaml").is_file())


# --------------------------------------------------------------------------- #
# 4. 数据集质检脚本
# --------------------------------------------------------------------------- #
class TestDatasetInspection(TempDirMixin, unittest.TestCase):
    def _make_dataset(self, name: str = "qa_set") -> Path:
        root = self.root / name
        (root / "images" / "train").mkdir(parents=True)
        (root / "images" / "val").mkdir(parents=True)
        (root / "labels" / "train").mkdir(parents=True)
        (root / "labels" / "val").mkdir(parents=True)
        write_image(root / "images" / "train" / "a.png", make_scene())
        write_image(root / "images" / "train" / "b.png", make_scene(offset=10))
        write_image(root / "images" / "val" / "c.png", make_scene())
        # a：两个小目标（面积 < 1%）；b：一个中等目标；c：空标注
        (root / "labels" / "train" / "a.txt").write_text(
            "0 0.05 0.05 0.13 0.05 0.13 0.13 0.05 0.13\n"
            "0 0.05 0.05 0.14 0.05 0.14 0.14 0.05 0.14\n",   # 与上一行高度重叠
            encoding="utf-8",
        )
        (root / "labels" / "train" / "b.txt").write_text(
            "0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8"
        )
        (root / "labels" / "val" / "c.txt").write_text("", encoding="utf-8")
        return root

    def test_parse_label_text_reports_invalid(self):
        instances, invalid = inspect_ds.parse_label_text(
            "0 0.1 0.1 0.2 0.1 0.2 0.2\n"
            "0 0.1 0.1 0.2\n"
            "abc 0.1 0.1 0.2 0.2 0.3 0.3\n"
            "0 0.1 0.1 0.1 0.1 0.1 0.1\n"
        )
        self.assertEqual(len(instances), 1)
        self.assertEqual(invalid, 3)

    def test_analyze_records_metrics(self):
        root = self._make_dataset()
        records = inspect_ds.collect_records(root)
        self.assertEqual(len(records), 3)
        report = inspect_ds.analyze_records(records)
        self.assertEqual(report["images_total"], 3)
        self.assertEqual(report["instances_total"], 3)
        self.assertEqual(report["empty_label_images"], 1)
        self.assertEqual(report["missing_label_images"], 0)
        self.assertEqual(report["size_distribution"]["counts"], {"small": 2, "medium": 1, "large": 0})
        self.assertEqual(report["overlap"]["pairs"], 1)
        self.assertEqual(report["splits"]["train"]["images"], 2)
        # 空标注占比 1/3 > 20% -> 必须有告警
        self.assertTrue(any("标注为空" in warning for warning in report["warnings"]))

    def test_render_grid_chinese_path(self):
        root = self._make_dataset("质检数据集")
        records = inspect_ds.collect_records(root)
        target = self.root / "输出目录" / "dataset_qa_grid.png"
        inspect_ds.render_grid(records, target, sample=3, seed=0, columns=2)
        self.assertTrue(target.is_file())
        self.assertGreater(target.stat().st_size, 1000)

    def test_collect_records_from_data_yaml(self):
        root = self._make_dataset("yaml_set")
        yaml_path = root / "data.yaml"
        yaml_path.write_text(
            f"path: {json.dumps(str(root.resolve()))}\ntrain: images/train\nval: images/val\n",
            encoding="utf-8",
        )
        records = inspect_ds.collect_records(yaml_path)
        self.assertEqual(len(records), 3)
        self.assertEqual({record.split for record in records}, {"train", "val"})


# --------------------------------------------------------------------------- #
# 5. 抗反光诊断
# --------------------------------------------------------------------------- #
class TestRipenessDiagnostics(TempDirMixin, unittest.TestCase):
    def _config(self) -> Dict[str, Any]:
        return load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")

    def test_build_statistics_suggestions(self):
        results = [
            {
                "image": "a.png",
                "instances": [
                    {
                        "index": 0,
                        "bbox": [0, 0, 10, 10],
                        "glare_ratio": 0.35,
                        "off": {"stage": "green", "score": 0.30, "hsv_red_ratio": 0.1,
                                "lab_a_score": 0.2, "valid_pixel_ratio": 0.9},
                        "on": {"stage": "ripe", "score": 0.79, "hsv_red_ratio": 0.6,
                               "lab_a_score": 0.8, "valid_pixel_ratio": 0.7,
                               "glare_fallback": False, "erosion_fallback": False},
                        "delta": 0.49,
                        "stage_changed": True,
                    }
                ],
            }
        ]
        stats = diagnose_rip.build_statistics(results, {"green_max": 0.35, "turning_max": 0.75}, band=0.05)
        self.assertEqual(stats["instances"], 1)
        self.assertEqual(stats["stage_changed"]["count"], 1)
        self.assertEqual(stats["glare_ratio_quantiles"]["p50"], 0.35)
        parameters = {item["parameter"] for item in stats["suggestions"]}
        self.assertIn("perception.ripeness.enable_anti_glare", parameters)
        self.assertIn("perception.ripeness.glare_v_min", parameters)

    def test_build_statistics_empty(self):
        stats = diagnose_rip.build_statistics([], {"green_max": 0.35, "turning_max": 0.75})
        self.assertEqual(stats["instances"], 0)
        self.assertTrue(stats["suggestions"])

    def test_suggest_threshold_finds_valley(self):
        # 双峰中间留空 -> 低谷应落在 0.35 附近
        scores = [0.26 + i * 0.002 for i in range(15)] + [0.44 + i * 0.002 for i in range(15)]
        candidate = diagnose_rip.suggest_threshold(scores, 0.35, band=0.12)
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertTrue(0.28 <= candidate <= 0.42)

    def test_diagnose_ripeness_end_to_end(self):
        config = self._config()
        for index in range(2):
            write_image(
                self.root / f"图_{index}.png",
                make_scene(offset=index * 5, glare=index % 2 == 1),
            )
        output = self.root / "诊断输出"
        stats = diagnose_rip.diagnose_ripeness(
            self.root,
            MockSegmenter(config),
            config,
            output,
            max_images=2,
        )
        self.assertEqual(stats["images"], 2)
        self.assertEqual(stats["instances"], 2)
        self.assertTrue((output / "ripeness_calibration_stats.json").is_file())
        self.assertTrue((output / "ripeness_ablation.png").is_file())
        payload = json.loads(
            (output / "ripeness_calibration_stats.json").read_text(encoding="utf-8")
        )
        self.assertIn("suggestions", payload)
        self.assertIn("glare_ratio_quantiles", payload)
        # 高光图的高光占比应大于无高光图
        per_image = {item["image"]: item for item in payload["per_image"]}
        self.assertGreater(
            per_image["图_1.png"]["instances"][0]["glare_ratio"],
            per_image["图_0.png"]["instances"][0]["glare_ratio"],
        )

    def test_diagnose_ripeness_no_detection(self):
        config = self._config()
        write_image(self.root / "empty.png", make_scene())
        stats = diagnose_rip.diagnose_ripeness(
            self.root, MockSegmenter(config, detect=False), config, self.root / "out"
        )
        self.assertEqual(stats["instances"], 0)
        self.assertEqual(stats["outputs"]["ablation_image"], None)


# --------------------------------------------------------------------------- #
# 6. 视频诊断
# --------------------------------------------------------------------------- #
class TestVideoDiagnostics(TempDirMixin, unittest.TestCase):
    def _config(self) -> Dict[str, Any]:
        return load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")

    def test_diagnose_frames_with_memory_iterator(self):
        config = self._config()
        frames = [make_scene(offset=index * 3) for index in range(8)]
        result = diagnose_vid.diagnose_frames(
            iter(frames), MockSegmenter(config), config, collect_frames=True
        )
        self.assertEqual(result["frames_processed"], 8)
        self.assertGreater(result["detections_total"], 0)
        self.assertIn("on", result["cmc"])
        self.assertIn("off", result["cmc"])
        self.assertIn("review.blur_laplacian_min", result["recommendations"])
        self.assertIn("review.frame_glare_ratio_max", result["recommendations"])
        self.assertEqual(len(result["frames"]), 8)

    def test_diagnose_frames_no_detection_warning(self):
        config = self._config()
        frames = [make_scene() for _ in range(5)]
        result = diagnose_vid.diagnose_frames(frames, MockSegmenter(config, detect=False), config)
        self.assertTrue(any("未检测到任何实例" in warning for warning in result["warnings"]))

    def test_recommend_blur_threshold(self):
        values = [10.0] * 8 + [200.0] * 92   # p05=10，当前 45 会标记 8%
        item = diagnose_vid.recommend_blur_threshold(values, 45.0)
        self.assertEqual(item["flagged_ratio_current"], 0.08)
        self.assertLessEqual(item["recommended"], 45.0)
        flagged = diagnose_vid.recommend_blur_threshold([5.0] * 60 + [100.0] * 40, 45.0)
        self.assertGreater(flagged["flagged_ratio_current"], 0.5)
        self.assertLess(flagged["recommended"], 45.0)

    def test_recommend_glare_threshold(self):
        values = [0.4] * 30 + [0.05] * 70
        item = diagnose_vid.recommend_glare_threshold(values, 0.25)
        self.assertGreater(item["flagged_ratio_current"], 0.2)
        self.assertGreater(item["recommended"], 0.25)

    def test_render_curves(self):
        frames = [
            {"frame_idx": i, "sharpness": 50.0 + i, "glare_ratio": 0.01 * i, "detections": 1}
            for i in range(10)
        ]
        target = self.root / "曲线.png"
        path = diagnose_vid.render_curves({"frames": frames}, target)
        self.assertIsNotNone(path)
        self.assertTrue(target.is_file())

    def test_json_written_with_chinese_path(self):
        config = self._config()
        output = self.root / "视频诊断"
        result = diagnose_vid.diagnose_frames(
            [make_scene(offset=i * 2) for i in range(6)], MockSegmenter(config), config
        )
        output.mkdir(parents=True, exist_ok=True)
        (output / "video_diagnostics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        payload = json.loads((output / "video_diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["frames_processed"], 6)


# --------------------------------------------------------------------------- #
# 7. 下载器与权重自检
# --------------------------------------------------------------------------- #
class TestDownloaderAndEnv(TempDirMixin, unittest.TestCase):
    def test_plan_chunks_covers_range(self):
        chunks = plan_chunks(10 * 1024 * 1024, 8)
        self.assertEqual(len(chunks), 8)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], 10 * 1024 * 1024 - 1)
        for index in range(1, len(chunks)):
            self.assertEqual(chunks[index][0], chunks[index - 1][1] + 1)
        self.assertEqual(plan_chunks(0, 8), [(0, -1)])
        # 小文件自动降为单线程
        self.assertEqual(len(plan_chunks(512 * 1024, 8)), 1)

    def test_detect_proxy_explicit(self):
        self.assertIsNone(detect_proxy("none"))
        self.assertEqual(detect_proxy("127.0.0.1:7890"), "http://127.0.0.1:7890")
        self.assertEqual(detect_proxy("http://127.0.0.1:8080"), "http://127.0.0.1:8080")

    def test_parallel_download_reuses_local_file(self):
        target = self.root / "已有文件.bin"
        target.write_bytes(b"x" * 1024)
        result = parallel_download(
            "https://example.invalid/never.used",
            target,
            expected_bytes=1024,
            quiet=True,
            progress=False,
        )
        self.assertTrue(result.reused)
        self.assertEqual(result.total_bytes, 1024)
        self.assertEqual(len(result.sha256 or ""), 64)

    def test_sequential_download_resumes_from_state(self):
        """单流下载：已有 part + state 时从断点续传，不重下开头。"""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from src.utils.downloader import sequential_download

        payload = bytes(range(256)) * 64  # 16 KB
        seen_offsets: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server 约定
                rng = self.headers.get("Range", "")
                start = int(rng.split("=")[1].split("-")[0]) if rng.startswith("bytes=") else 0
                seen_offsets.append(start)
                body = payload[start:]
                self.send_response(206 if start else 200)
                if start:
                    self.send_header(
                        "Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}"
                    )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # 静音，避免污染测试输出
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            target = self.root / "续传.bin"
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(payload[:4096])
            target.with_suffix(target.suffix + ".state.json").write_text(
                json.dumps({"offset": 4096, "total": len(payload)}), encoding="utf-8"
            )
            result = sequential_download(
                lambda: f"http://127.0.0.1:{port}/file.bin",
                target,
                expected_bytes=len(payload),
                proxy="",  # 空串 = 直连，避免测试环境代理干扰
                progress=False,
                compute_sha256=False,
                retries=2,
            )
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(result.resumed_bytes, 4096)
            self.assertIn(4096, seen_offsets)  # 确实从断点处发起请求
            self.assertFalse(part.exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_chunked_download_writes_exact_bytes_and_resumes(self):
        """分块下载：内容逐字节正确；已完成块不重下；中途断流只损失单块。"""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from src.utils.downloader import chunked_download

        payload = bytes((i * 37) % 256 for i in range(120_000))
        requested: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server 约定
                rng = self.headers.get("Range", "")
                start, end = (int(x) for x in rng[6:].split("-"))
                requested.append(start)
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            url_factory = lambda: f"http://127.0.0.1:{port}/f.bin"  # noqa: E731
            target = self.root / "分块.bin"
            chunk = 20_000
            first = chunked_download(
                url_factory,
                target,
                expected_bytes=len(payload),
                proxy="",
                threads=3,
                chunk_size=chunk,
                progress=False,
                retries=2,
            )
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(first.total_bytes, len(payload))

            # 第二轮：预置「前两块已完成」的记录，验证不会重新请求这些块
            target.unlink()
            manifest = target.with_suffix(target.suffix + ".chunks.json")
            manifest.write_text(
                json.dumps({"total": len(payload), "chunk_size": chunk, "done": [0, 1]}),
                encoding="utf-8",
            )
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(payload[: chunk * 2] + b"\x00" * (len(payload) - chunk * 2))
            requested.clear()
            chunked_download(
                url_factory,
                target,
                expected_bytes=len(payload),
                proxy="",
                threads=2,
                chunk_size=chunk,
                progress=False,
                retries=2,
            )
            self.assertEqual(target.read_bytes(), payload)
            self.assertNotIn(0, requested)
            self.assertNotIn(chunk, requested)
            self.assertIn(chunk * 2, requested)
            self.assertFalse(manifest.exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_verify_weight_rejects_small_file(self):
        fake = self.root / "tiny.pt"
        fake.write_bytes(b"0" * 100)
        info = setup_env.verify_weight(fake)
        self.assertFalse(info["ok"])
        self.assertIn("过小", info["error"])

    def test_setup_environment_collects_without_gpu(self):
        env = setup_env.collect_environment()
        self.assertIn("gpu", env)
        self.assertIn("libraries", env)
        self.assertIsInstance(env["warnings"], list)


# --------------------------------------------------------------------------- #
# 8. CLI 帮助
# --------------------------------------------------------------------------- #
class TestCliHelp(unittest.TestCase):
    def test_all_step7_scripts_help(self):
        for name in (
            "setup_environment",
            "fetch_and_prepare_dataset",
            "inspect_dataset",
            "diagnose_ripeness",
            "diagnose_video",
        ):
            script = PROJECT_ROOT / "scripts" / f"{name}.py"
            with self.subTest(script=name):
                completed = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                )
                self.assertEqual(completed.returncode, 0, msg=completed.stderr[-800:])
                self.assertIn("usage", (completed.stdout or "").lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
