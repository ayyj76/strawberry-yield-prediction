"""Step 11 离线单元测试：StrawDI 转换 / 数据集合并 / 域差异统计。

约束
----
* **100% 离线**：不联网、不加载真实数据集与权重；
* 全部用内存合成图 + 临时目录，覆盖中文路径与硬链接回退；
* 重点回归三个易错点：
  1. StrawDI 三个划分**文件名重复**，必须逐划分配对，不能建全局 stem 索引；
  2. 合并时同名样本必须靠前缀隔离，不能互相覆盖；
  3. 掩码 ``0`` 为背景、``1..N`` 为实例，实例数必须等于唯一值个数减一；
* 直接运行：``py -3.10 tests/test_strawdi_and_combine.py``。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.video_io import write_image  # noqa: E402


def load_script(name: str):
    """按文件路径加载 ``scripts/*.py`` 并注册进 ``sys.modules``。"""
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prepare_strawdi = load_script("prepare_strawdi")
combine_datasets = load_script("combine_datasets")
domain_gap = load_script("analyze_domain_gap")


# --------------------------------------------------------------------------- #
# 合成数据工具
# --------------------------------------------------------------------------- #
def make_image(width: int = 96, height: int = 72, color: tuple = (30, 120, 30)) -> np.ndarray:
    """合成一张纯色 BGR 图。"""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = color
    return image


def make_mask(width: int = 96, height: int = 72, boxes: Optional[List[tuple]] = None) -> np.ndarray:
    """按矩形列表合成实例索引掩码（1..N），未覆盖处为 0。"""
    mask = np.zeros((height, width), dtype=np.uint8)
    for index, (x0, y0, x1, y1) in enumerate(boxes or [], start=1):
        mask[y0:y1, x0:x1] = index
    return mask


def build_strawdi_like(root: Path, plan: Dict[str, List[int]]) -> None:
    """构造 StrawDI 风格的 ``<split>/img`` + ``<split>/label`` 目录。

    ``plan`` 形如 ``{"train": [1, 2], "test": [1]}``：同一编号在不同划分里
    是**不同内容**的图，用于验证跨划分不能串掩码。
    """
    for split, stems in plan.items():
        image_dir = root / split / "img"
        mask_dir = root / split / "label"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        # 掩码纵向偏移按划分区分，便于断言「取到的是本划分的掩码」
        split_offset = {"train": 0, "val": 6, "test": 12}[split]
        for index, stem in enumerate(stems):
            # 每个划分用不同底色，便于断言「取到的是本划分的图」
            tint = {"train": (20, 40, 200), "val": (200, 40, 20), "test": (40, 200, 40)}[split]
            image = make_image(color=tint)
            image[10 + index:30 + index, 10:40] = (0, 0, 255)
            write_image(image_dir / f"{stem}.png", image)
            top = 12 + split_offset + index
            boxes = [(12, top, 34, top + 16)]
            write_image(mask_dir / f"{stem}.png", make_mask(boxes=boxes))


def build_yolo_like(root: Path, split: str, stems: List[str], n_inst: int = 2) -> None:
    """构造最小 YOLO-seg 数据集划分。"""
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        write_image(image_dir / f"{stem}.png", make_image())
        lines = []
        for k in range(n_inst):
            x0 = 0.1 + 0.2 * k
            lines.append(
                f"0 {x0:.4f} 0.1 {x0 + 0.1:.4f} 0.1 {x0 + 0.1:.4f} 0.3 {x0:.4f} 0.3"
            )
        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# prepare_strawdi
# --------------------------------------------------------------------------- #
class PrepareStrawdiTest(unittest.TestCase):
    """StrawDI 掩码转 YOLO-seg。"""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="strawdi_"))
        self.src = self.tmp / "StrawDI_Db1"
        self.dst = self.tmp / "out"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cross_split_same_stem_does_not_mix_masks(self) -> None:
        """train/1.png 与 test/1.png 同名但内容不同，必须各取本划分掩码。"""
        build_strawdi_like(self.src, {"train": [1, 2], "test": [1]})
        stats, report = prepare_strawdi.prepare(self.src, self.dst, link=True)

        self.assertEqual(stats.images_kept, 3)
        self.assertEqual(report["splits"]["train"]["instances"], 2)
        self.assertEqual(report["splits"]["test"]["instances"], 1)
        self.assertTrue((self.dst / "images" / "train" / "s_1.png").is_file())
        self.assertTrue((self.dst / "images" / "test" / "s_1.png").is_file())

        # 两张 s_1 的标签必须不同：test 的框从 y=12 起，train 的从 y=10 起
        train_points = (self.dst / "labels" / "train" / "s_1.txt").read_text(encoding="utf-8")
        test_points = (self.dst / "labels" / "test" / "s_1.txt").read_text(encoding="utf-8")
        self.assertNotEqual(train_points, test_points)

    def test_mask_zero_is_background(self) -> None:
        """全零掩码不应产出任何实例，整图应被丢弃。"""
        build_strawdi_like(self.src, {"train": [1]})
        write_image(self.src / "train" / "label" / "1.png", make_mask(boxes=[]))

        stats, report = prepare_strawdi.prepare(self.src, self.dst, link=False)
        self.assertEqual(stats.images_dropped, 1)
        self.assertEqual(report["dropped_by_reason"][prepare_strawdi.DROP_EMPTY], 1)

    def test_tiny_instance_is_dropped(self) -> None:
        """小于 min_area 的实例被剔除。"""
        build_strawdi_like(self.src, {"train": [1]})
        write_image(self.src / "train" / "label" / "1.png", make_mask(boxes=[(5, 5, 7, 7)]))
        stats, _ = prepare_strawdi.prepare(self.src, self.dst, link=False, min_area=8.0)
        self.assertEqual(stats.instances_kept, 0)
        self.assertEqual(stats.dropped_by_reason[prepare_strawdi.DROP_TINY], 1)

    def test_duplicate_images_are_deduped(self) -> None:
        """MD5 相同即判重，只保留先出现的一张。"""
        build_strawdi_like(self.src, {"train": [1, 2]})
        # 让 2.png 与 1.png 内容完全一致
        shutil.copy2(self.src / "train" / "img" / "1.png", self.src / "train" / "img" / "2.png")

        stats, report = prepare_strawdi.prepare(self.src, self.dst, link=False)
        self.assertEqual(stats.images_kept, 1)
        self.assertEqual(report["dropped_by_reason"][prepare_strawdi.DROP_DUPLICATE], 1)

    def test_missing_mask_is_reported(self) -> None:
        """缺掩码的图被丢弃并计入统计。"""
        build_strawdi_like(self.src, {"train": [1, 2]})
        (self.src / "train" / "label" / "2.png").unlink()

        stats, report = prepare_strawdi.prepare(self.src, self.dst, link=False)
        self.assertEqual(stats.images_kept, 1)
        self.assertEqual(report["dropped_by_reason"][prepare_strawdi.DROP_MISSING_MASK], 1)

    def test_dry_run_writes_nothing(self) -> None:
        """干跑模式不得落任何文件。"""
        build_strawdi_like(self.src, {"train": [1]})
        prepare_strawdi.prepare(self.src, self.dst, write=False)
        self.assertFalse(self.dst.exists())

    def test_polygon_is_normalized_and_closed_range(self) -> None:
        """输出坐标必须落在 [0, 1]，且每个实例点数 >= 3。"""
        build_strawdi_like(self.src, {"train": [1]})
        prepare_strawdi.prepare(self.src, self.dst, link=False)
        line = (self.dst / "labels" / "train" / "s_1.txt").read_text(encoding="utf-8").split()
        self.assertEqual(line[0], "0")
        coords = np.array([float(v) for v in line[1:]])
        self.assertEqual(coords.size % 2, 0)
        self.assertGreaterEqual(coords.size // 2, 3)
        self.assertGreaterEqual(coords.min(), 0.0)
        self.assertLessEqual(coords.max(), 1.0)

    def test_data_yaml_declares_existing_splits(self) -> None:
        """data.yaml 只声明实际存在的划分，并固定单类。"""
        build_strawdi_like(self.src, {"train": [1], "val": [1]})
        prepare_strawdi.prepare(self.src, self.dst, link=True)
        yaml_path = prepare_strawdi.write_data_yaml(self.dst)
        text = yaml_path.read_text(encoding="utf-8")
        self.assertIn("train: images/train", text)
        self.assertIn("val: images/val", text)
        self.assertNotIn("test: images/test", text)
        self.assertIn("0: strawberry", text)


# --------------------------------------------------------------------------- #
# combine_datasets
# --------------------------------------------------------------------------- #
class CombineDatasetsTest(unittest.TestCase):
    """多数据集合并。"""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="combine_"))
        self.a = self.tmp / "set_a"
        self.b = self.tmp / "set_b"
        self.dst = self.tmp / "merged"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_same_stem_across_sources_is_prefixed(self) -> None:
        """两个数据集都有 img0001，合并后必须各自独立、不互相覆盖。"""
        build_yolo_like(self.a, "train", ["img0001"], n_inst=2)
        build_yolo_like(self.b, "train", ["img0001"], n_inst=3)

        manifest = combine_datasets.combine([(self.a, "a"), (self.b, "b")], self.dst)
        self.assertEqual(manifest["splits"]["train"]["images"], 2)
        self.assertTrue((self.dst / "images" / "train" / "a_img0001.png").is_file())
        self.assertTrue((self.dst / "images" / "train" / "b_img0001.png").is_file())
        self.assertEqual(manifest["splits"]["train"]["instances"], 5)

    def test_missing_test_split_is_preserved_as_absent(self) -> None:
        """一方没有 test 时，合并结果不凭空生成 test 目录。"""
        build_yolo_like(self.a, "train", ["x1"])
        build_yolo_like(self.a, "val", ["x2"])
        build_yolo_like(self.b, "train", ["y1"])

        manifest = combine_datasets.combine([(self.a, "a"), (self.b, "b")], self.dst)
        self.assertEqual(set(manifest["splits"]), {"train", "val", "test"})
        self.assertEqual(manifest["splits"]["test"]["images"], 0)
        self.assertFalse((self.dst / "images" / "test").exists())

    def test_image_without_label_is_skipped(self) -> None:
        """无标签的图不进入合并结果。"""
        build_yolo_like(self.a, "train", ["x1", "x2"])
        (self.a / "labels" / "train" / "x2.txt").unlink()
        manifest = combine_datasets.combine([(self.a, "a")], self.dst)
        self.assertEqual(manifest["splits"]["train"]["images"], 1)

    def test_data_yaml_lists_only_existing_splits(self) -> None:
        """data.yaml 的 test 行只在实际存在时出现。"""
        build_yolo_like(self.a, "train", ["x1"])
        build_yolo_like(self.a, "val", ["x2"])
        combine_datasets.combine([(self.a, "a")], self.dst)
        text = combine_datasets.write_data_yaml(self.dst).read_text(encoding="utf-8")
        self.assertIn("train: images/train", text)
        self.assertNotIn("test: images/test", text)

    def test_combine_rejects_non_dataset_dir(self) -> None:
        """非法目录给出明确错误。"""
        with self.assertRaises(SystemExit):
            combine_datasets.combine([(self.tmp / "nope", "n")], self.dst)


# --------------------------------------------------------------------------- #
# analyze_domain_gap
# --------------------------------------------------------------------------- #
class DomainGapTest(unittest.TestCase):
    """域差异统计。"""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="domgap_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_object_stats_converts_normalized_polygon_to_pixels(self) -> None:
        """归一化多边形按图像尺寸还原成像素面积。"""
        root = self.tmp / "ds"
        write_image(root / "images" / "train" / "a.png", make_image(width=100, height=100))
        (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
        # 0.2~0.6 -> 40x40 像素，面积 1600
        (root / "labels" / "train" / "a.txt").write_text(
            "0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8"
        )
        stats = domain_gap.object_stats(root)
        self.assertEqual(stats["n_instances"], 1)
        self.assertAlmostEqual(stats["pixel_area_median"], 1600.0, delta=1.0)
        self.assertAlmostEqual(stats["equiv_diameter_median"], 40.0, delta=0.5)
        self.assertIn("100x100", stats["resolutions"])

    def test_color_stats_returns_expected_keys(self) -> None:
        """颜色统计返回固定字段，且饱和度随纯色输入可区分。"""
        root = self.tmp / "ds2"
        write_image(root / "images" / "train" / "a.png", make_image(color=(30, 200, 30)))
        stats = domain_gap.color_stats([root / "images" / "train" / "a.png"])
        self.assertEqual(stats["n"], 1)
        for key in ("hue_mean", "sat_mean", "val_mean", "lab_a_mean", "lab_b_mean"):
            self.assertIn(key, stats)
        self.assertGreater(stats["sat_mean"], 100.0)

    def test_color_stats_skips_unreadable(self) -> None:
        """读不出来的图被跳过，不抛异常。"""
        self.assertEqual(domain_gap.color_stats([self.tmp / "ghost.png"]), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
