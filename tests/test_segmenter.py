"""Step 2 单元测试：单类数据集预处理 + 类无关实例分割器。

全部用例离线运行：不依赖真实权重、外部图片或网络。
分割器通过 ``model=`` 注入 Mock，``ultralytics`` 的缺失分支用
``patch.dict(sys.modules, ...)`` 模拟，因此与本机是否安装 ultralytics 无关。

    py -3.10 tests/test_segmenter.py
    py -3.10 -m unittest discover -s tests -v
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

# 保证「直接执行脚本」时也能导入项目根下的 src / scripts 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.infer_segmenter import (  # noqa: E402
    collect_images,
    draw_overlay,
    summarize,
)
from scripts.prepare_agnostic_dataset import (  # noqa: E402
    DROP_BLANK,
    DROP_CLASS,
    DROP_NUMERIC,
    DROP_ODD,
    DROP_POINTS,
    DROP_RANGE,
    clean_line,
    main as prepare_main,
    prepare_dataset,
)
from scripts.train_segmenter import (  # noqa: E402
    build_train_kwargs,
    main as train_main,
)
from src.perception.segmenter import (  # noqa: E402
    BaseSegmenter,
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.schemas import InstanceMask  # noqa: E402


# =========================================================================== #
# 1. 数据集单类合并工具
# =========================================================================== #
class TestPrepareAgnosticDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "raw_seg"
        self.dst = self.root / "agnostic_seg"
        for sub in ("labels/train", "labels/val", "images/train", "images/val"):
            (self.src / sub).mkdir(parents=True, exist_ok=True)

        # img001: 2 条合法多类标注 + 2 条非法 + 1 条空行
        (self.src / "labels/train/img001.txt").write_text(
            "1 0.10 0.10 0.20 0.10 0.20 0.20 0.10 0.20\n"   # class 1, 4 点，合法
            "2 0.30 0.30 0.40 0.30 0.40 0.40\n"              # class 2, 3 点，合法
            "0 0.50 0.50 0.60 0.50\n"                        # 仅 2 点 -> 丢弃
            "1 1.50 0.10 0.20 0.10 0.20 0.20\n"              # 坐标越界 -> 丢弃
            "\n",                                             # 空行 -> 丢弃
            encoding="utf-8",
        )
        (self.src / "labels/train/img002.txt").write_text(
            "0 0.10 0.10 0.20 0.10 0.30 0.30\n", encoding="utf-8"
        )
        (self.src / "labels/val/img003.txt").write_text(
            "2 0.20 0.20 0.30 0.20 0.30 0.30 0.20 0.30\n", encoding="utf-8"
        )
        (self.src / "labels/train/broken.txt").write_text("", encoding="utf-8")  # 空文件

        for rel in (
            "images/train/img001.jpg",
            "images/train/img002.jpg",
            "images/val/img003.jpg",
        ):
            (self.src / rel).write_bytes(b"fake-jpeg-bytes")
        (self.src / "data.yaml").write_text(
            "nc: 3\nnames:\n  0: green\n  1: turning\n  2: ripe\n",
            encoding="utf-8",
        )

    def _run(self):
        return prepare_dataset(self.src, self.dst)

    def test_all_classes_merged_to_zero(self):
        stats = self._run()
        output_files = sorted(self.dst.rglob("*.txt"))
        self.assertEqual(len(output_files), 3)
        lines = [line for p in output_files for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertEqual(line.split()[0], "0")
        self.assertEqual(stats.lines_kept, 4)
        self.assertEqual(stats.original_class_counts, {"0": 1, "1": 1, "2": 2})

    def test_polygon_coordinates_preserved_verbatim(self):
        self._run()
        lines = (self.dst / "labels/train/img001.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "0 0.10 0.10 0.20 0.10 0.20 0.20 0.10 0.20")
        self.assertEqual(lines[1], "0 0.30 0.30 0.40 0.30 0.40 0.40")

    def test_invalid_lines_filtered_with_reasons(self):
        stats = self._run()
        self.assertEqual(stats.lines_total, 7)
        self.assertEqual(stats.lines_dropped, 3)
        self.assertEqual(stats.dropped_by_reason.get(DROP_POINTS), 1)
        self.assertEqual(stats.dropped_by_reason.get(DROP_RANGE), 1)
        self.assertEqual(stats.dropped_by_reason.get(DROP_BLANK), 1)
        self.assertIn("丢弃原因明细", stats.summary())

    def test_empty_file_not_written(self):
        stats = self._run()
        self.assertFalse((self.dst / "labels/train/broken.txt").exists())
        self.assertEqual(stats.empty_files, 1)
        self.assertEqual(stats.output_files, 3)
        self.assertEqual(stats.source_files, 4)

    def test_generated_data_yaml_is_single_class(self):
        self._run()
        data = yaml.safe_load((self.dst / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["nc"], 1)
        self.assertEqual(data["names"], {0: "strawberry"})
        self.assertEqual(data["train"], "images/train")
        self.assertEqual(data["val"], "images/val")
        text = (self.dst / "data.yaml").read_text(encoding="utf-8")
        for old in ("green", "turning", "ripe"):
            self.assertNotIn(f": {old}", text)

    def test_source_dataset_unchanged(self):
        self._run()
        original = (self.src / "labels/train/img001.txt").read_text(encoding="utf-8")
        self.assertTrue(original.startswith("1 "))
        self.assertIn("\n2 ", original)
        self.assertIn("nc: 3", (self.src / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual((self.src / "images/train/img001.jpg").read_bytes(), b"fake-jpeg-bytes")

    def test_images_copied(self):
        stats = self._run()
        self.assertEqual(stats.images_copied, 3)
        self.assertEqual(
            (self.dst / "images/train/img001.jpg").read_bytes(), b"fake-jpeg-bytes"
        )

    def test_same_src_dst_rejected(self):
        with self.assertRaises(ValueError):
            prepare_dataset(self.src, self.src)

    def test_missing_src_raises(self):
        with self.assertRaises(FileNotFoundError):
            prepare_dataset(self.root / "not_exist", self.dst)

    def test_cli_main(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            stats = prepare_main(["--src", str(self.src), "--dst", str(self.dst)])
        self.assertEqual(stats.output_files, 3)
        self.assertIn("全部归并为 0: strawberry", buffer.getvalue())
        self.assertTrue((self.dst / "data.yaml").is_file())

    def test_clean_line_edge_cases(self):
        # 合法：3 点以上、坐标在 [0,1]
        out, cls, reason = clean_line("7 0.1 0.1 0.2 0.1 0.2 0.2")
        self.assertEqual(out, "0 0.1 0.1 0.2 0.1 0.2 0.2")
        self.assertEqual(cls, "7")
        self.assertIsNone(reason)
        cases = {
            "": DROP_BLANK,
            "   ": DROP_BLANK,
            "abc 0.1 0.1 0.2 0.1 0.2 0.2": DROP_CLASS,
            "-1 0.1 0.1 0.2 0.1 0.2 0.2": DROP_CLASS,
            "0 0.1 0.1 0.2 0.2": DROP_POINTS,
            "0 0.1 0.1 0.2 0.1 0.2": DROP_ODD,
            "0 1.2 0.1 0.2 0.1 0.2 0.2": DROP_RANGE,
            "0 nan 0.1 0.2 0.1 0.2 0.2": DROP_RANGE,
            "0 xx 0.1 0.2 0.1 0.2 0.2": DROP_NUMERIC,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                out, _, reason = clean_line(raw)
                self.assertIsNone(out)
                self.assertEqual(reason, expected)


# =========================================================================== #
# 2. 分割器 Mock 与测试数据
# =========================================================================== #
class _FakeMasks:
    def __init__(self, data, xy=None):
        self.data = data
        self.xy = xy


class _FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = xyxy
        self.conf = conf


class _FakeResult:
    def __init__(self, boxes, masks):
        self.boxes = boxes
        self.masks = masks


class _FakeModel:
    """模拟 ultralytics YOLO：记录 predict 参数并返回预置 Results。"""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.results)


def make_frame_and_result():
    """构造 100x100 帧：中心完整果(400px) + 贴左边界截断果(80px)。"""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mask_a = np.zeros((100, 100), dtype=np.float32)
    mask_a[40:60, 40:60] = 1.0            # 20 x 20 = 400 px
    mask_b = np.zeros((100, 100), dtype=np.float32)
    mask_b[10:20, 0:8] = 1.0             # 10 x 8 = 80 px，贴左边界
    result = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=np.array([[40.0, 40.0, 59.0, 59.0], [0.0, 10.0, 7.0, 19.0]], dtype=np.float32),
            conf=np.array([0.91, 0.85], dtype=np.float32),
        ),
        masks=_FakeMasks(
            data=np.stack([mask_a, mask_b]),
            xy=[
                np.array([[40, 40], [59, 40], [59, 59], [40, 59]], dtype=float),
                np.array([[0, 10], [7, 10], [7, 19], [0, 19]], dtype=float),
            ],
        ),
    )
    return frame, result


def make_segmenter(result, *, from_yaml=True):
    """构造注入 Mock 模型的分割器。"""
    model = _FakeModel([result])
    if from_yaml:
        segmenter = YoloClassAgnosticSegmenter.from_config(model=model)
    else:
        segmenter = YoloClassAgnosticSegmenter(model=model)
    return segmenter, model


# =========================================================================== #
# 3. 类无关分割器
# =========================================================================== #
class TestYoloClassAgnosticSegmenter(unittest.TestCase):
    def test_inherits_base_segmenter(self):
        self.assertTrue(issubclass(YoloClassAgnosticSegmenter, BaseSegmenter))

    def test_config_loaded_from_pipeline_yaml(self):
        config = load_pipeline_config()
        # 版本号逐步递增：旧用例改为前缀 + step 下界校验，避免每步反复改断言
        self.assertTrue(config["version"].startswith("0."), config["version"])
        self.assertGreaterEqual(int(config["version"].split("-step")[-1]), 2)
        seg, _ = make_segmenter(make_frame_and_result()[1])
        self.assertAlmostEqual(seg.conf_threshold, 0.25)
        self.assertAlmostEqual(seg.iou_threshold, 0.45)
        self.assertEqual(seg.border_margin_px, 3)
        self.assertIs(seg.retina_masks, True)
        self.assertEqual(seg.imgsz, 640)
        self.assertEqual(seg.batch, 8)
        self.assertEqual(seg.device, 0)

    def test_segment_returns_instance_mask_contract(self):
        frame, result = make_frame_and_result()
        seg, _ = make_segmenter(result)
        masks = seg.segment(frame, frame_idx=7)

        self.assertIsInstance(masks, list)
        self.assertEqual(len(masks), 2)
        for item in masks:
            self.assertIsInstance(item, InstanceMask)
            self.assertEqual(item.frame_idx, 7)
            self.assertAlmostEqual(item.occlusion_ratio, 0.0)

        self.assertAlmostEqual(masks[0].pixel_area, 400.0)
        self.assertAlmostEqual(masks[1].pixel_area, 80.0)
        self.assertAlmostEqual(masks[0].seg_conf, 0.91, places=5)
        self.assertAlmostEqual(masks[1].seg_conf, 0.85, places=5)
        self.assertEqual(masks[0].bbox_xyxy, (40.0, 40.0, 59.0, 59.0))
        self.assertEqual(masks[1].bbox_xyxy, (0.0, 10.0, 7.0, 19.0))

    def test_truncation_center_vs_border(self):
        frame, result = make_frame_and_result()
        seg, _ = make_segmenter(result)
        masks = seg.segment(frame, 0)
        self.assertIs(masks[0].is_truncated, False)   # 画面中心完整果
        self.assertIs(masks[1].is_truncated, True)    # 贴左边界截断果

    def test_retina_masks_and_infer_params_forced(self):
        frame, result = make_frame_and_result()
        seg, model = make_segmenter(result)
        seg.segment(frame, 0)
        self.assertEqual(len(model.calls), 1)
        kwargs = model.calls[0]
        self.assertIs(kwargs["retina_masks"], True)
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertAlmostEqual(kwargs["conf"], 0.25)
        self.assertAlmostEqual(kwargs["iou"], 0.45)
        self.assertEqual(kwargs["max_det"], 300)
        self.assertEqual(kwargs["device"], 0)
        self.assertEqual(len(kwargs["source"]), 1)

    def test_runtime_mask_and_lightweight_json(self):
        frame, result = make_frame_and_result()
        seg, _ = make_segmenter(result)
        item = seg.segment(frame, 3)[0]

        # 运行时通道：原图分辨率二值掩码，可直接交给分支 2
        self.assertIsInstance(item.mask, np.ndarray)
        self.assertEqual(item.mask.shape, (100, 100))
        self.assertEqual(int(item.mask.sum()), 400)

        # 持久化通道：归一化多边形轮廓
        self.assertIsNotNone(item.polygon)
        self.assertEqual(len(item.polygon), 4)
        for x, y in item.polygon:
            self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

        # JSON 轻量：不含 numpy 数组，但保留 polygon
        payload = json.loads(item.to_json())
        self.assertNotIn("mask", payload)
        self.assertIn("polygon", payload)
        self.assertIn("mask_ref", payload)

        restored = InstanceMask.from_json(item.to_json())
        self.assertIsNone(restored.mask)                 # 运行时字段不反序列化
        self.assertEqual(restored.polygon, item.polygon)
        self.assertEqual(restored.pixel_area, item.pixel_area)
        self.assertEqual(restored.bbox_xyxy, item.bbox_xyxy)

    def test_is_truncated_edge_cases(self):
        frame, result = make_frame_and_result()
        seg, _ = make_segmenter(result)
        shape = (100, 100)
        empty = np.zeros(shape, dtype=bool)

        self.assertTrue(seg.is_truncated((2, 30, 20, 40), empty, shape))    # 贴左
        self.assertTrue(seg.is_truncated((50, 2, 60, 40), empty, shape))    # 贴上
        self.assertTrue(seg.is_truncated((50, 30, 97, 40), empty, shape))   # 贴右
        self.assertTrue(seg.is_truncated((30, 30, 40, 99), empty, shape))   # 贴下
        self.assertFalse(seg.is_truncated((10, 10, 50, 50), empty, shape))  # 完整

        # bbox 未贴边，但掩码像素落入边缘条带 -> 仍判为截断
        edge_mask = np.zeros(shape, dtype=bool)
        edge_mask[50:55, 2:6] = True
        self.assertTrue(seg.is_truncated((10, 45, 20, 60), edge_mask, shape))

        # margin=0 时距边界 1px 不再算截断
        self.assertFalse(seg.is_truncated((1, 1, 20, 20), empty, shape, margin=0))

    def test_segment_batch_frame_indices(self):
        frame, result = make_frame_and_result()
        model = _FakeModel([result, result])
        seg = YoloClassAgnosticSegmenter.from_config(model=model)
        batches = seg.segment_batch([frame, frame], start_frame_idx=10)
        self.assertEqual(len(batches), 2)
        self.assertEqual([len(b) for b in batches], [2, 2])
        self.assertEqual([m.frame_idx for m in batches[0]], [10, 10])
        self.assertEqual([m.frame_idx for m in batches[1]], [11, 11])

    def test_segment_batch_empty(self):
        seg = YoloClassAgnosticSegmenter()
        self.assertEqual(seg.segment_batch([]), [])

    def test_no_model_raises_clear_error(self):
        seg = YoloClassAgnosticSegmenter()
        with self.assertRaises(RuntimeError) as ctx:
            seg.segment(np.zeros((10, 10, 3), dtype=np.uint8), 0)
        self.assertIn("尚未加载分割模型", str(ctx.exception))

    def test_lazy_import_error_is_explicit(self):
        """模拟 ultralytics 缺失：load_weights 应给出明确 ImportError，而非隐式下载。"""
        seg = YoloClassAgnosticSegmenter()
        with patch.dict(sys.modules, {"ultralytics": None}):
            with self.assertRaises(ImportError) as ctx:
                seg.load_weights("no_weights.pt")
        self.assertIn("ultralytics", str(ctx.exception))
        self.assertIn("不会自动下载", str(ctx.exception))

    def test_min_pixel_area_filter(self):
        frame, result = make_frame_and_result()
        seg, _ = make_segmenter(result)
        seg.min_pixel_area = 100.0
        masks = seg.segment(frame, 0)
        self.assertEqual(len(masks), 1)
        self.assertAlmostEqual(masks[0].pixel_area, 400.0)

    def test_empty_result_returns_empty_list(self):
        empty_result = _FakeResult(
            boxes=_FakeBoxes(xyxy=np.empty((0, 4)), conf=np.empty((0,))),
            masks=_FakeMasks(data=np.empty((0, 100, 100))),
        )
        seg, _ = make_segmenter(empty_result)
        self.assertEqual(seg.segment(np.zeros((100, 100, 3), np.uint8), 0), [])

    def test_polygon_validation_in_schema(self):
        with self.assertRaises(ValueError):
            InstanceMask(0, (0, 0, 10, 10), 100.0, 0.5, 0.0, False,
                         polygon=[(0.1, 0.1), (0.2, 0.2)])  # 点数 < 3
        with self.assertRaises(ValueError):
            InstanceMask(0, (0, 0, 10, 10), 100.0, 0.5, 0.0, False,
                         polygon=[(0.1, 0.1), (1.5, 0.2), (0.2, 0.2)])  # 越界


# =========================================================================== #
# 4. 训练脚本参数封装（纯函数，离线可测）
# =========================================================================== #
class TestTrainScript(unittest.TestCase):
    def test_defaults_are_8gb_and_windows_safe(self):
        args = argparse.Namespace(data=None, epochs=None, name=None)
        kwargs = build_train_kwargs(load_pipeline_config(), args)
        self.assertIs(kwargs["amp"], True)
        self.assertEqual(kwargs["workers"], 2)
        self.assertEqual(kwargs["batch"], 8)
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertEqual(kwargs["epochs"], 100)
        self.assertIs(kwargs["retina_masks"], True)
        self.assertIn("data.yaml", kwargs["data"])

    def test_cli_overrides(self):
        args = argparse.Namespace(data="custom/data.yaml", epochs=50, name="exp_007")
        kwargs = build_train_kwargs(load_pipeline_config(), args)
        self.assertEqual(kwargs["data"], "custom/data.yaml")
        self.assertEqual(kwargs["epochs"], 50)
        self.assertEqual(kwargs["name"], "exp_007")

    def test_parser_default_weights(self):
        from scripts.train_segmenter import build_parser

        args = build_parser().parse_args([])
        # Step 7：权重改由 setup_environment.py 下载到 weights/，默认值随之调整
        self.assertEqual(args.weights, "weights/yolo11n-seg.pt")
        self.assertIs(args.dry_run, False)

    def test_dry_run_does_not_touch_weights(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            payload = train_main(["--dry-run"])
        self.assertEqual(payload["weights"], "weights/yolo11n-seg.pt")
        self.assertEqual(payload["batch"], 8)
        self.assertIn("amp", buffer.getvalue())

    def test_missing_weights_refuses_download(self):
        with self.assertRaises(SystemExit) as ctx:
            train_main(["--weights", "definitely_missing_weights.pt"])
        message = str(ctx.exception)
        self.assertIn("权重文件不存在", message)
        # 训练脚本自身仍不联网，只提示用户先跑 setup_environment.py
        self.assertIn("不联网", message)
        self.assertIn("setup_environment.py", message)


# =========================================================================== #
# 5. 推理可视化辅助函数（无需权重）
# =========================================================================== #
class TestInferHelpers(unittest.TestCase):
    def test_collect_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").write_bytes(b"a")
            (root / "b.png").write_bytes(b"b")
            (root / "note.txt").write_text("ignore")
            self.assertEqual(len(collect_images(root)), 2)
            self.assertEqual(collect_images(root / "a.jpg"), [root / "a.jpg"])
            self.assertEqual(collect_images(root / "none.jpg"), [])

    def test_draw_overlay_changes_pixels(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        item = InstanceMask(
            frame_idx=0, bbox_xyxy=(20.0, 20.0, 60.0, 60.0),
            pixel_area=1600.0, seg_conf=0.9, occlusion_ratio=0.0,
            is_truncated=False,
            polygon=[(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)],
        )
        canvas = draw_overlay(image, [item])
        self.assertEqual(canvas.shape, image.shape)
        self.assertTrue(np.any(canvas != image))

    def test_summarize_counts(self):
        items = [
            InstanceMask(0, (1, 1, 20, 20), 100.0, 0.9, 0.0, False),
            InstanceMask(0, (0, 1, 20, 20), 50.0, 0.7, 0.0, True),
        ]
        text = summarize([(Path("demo.jpg"), items)])
        self.assertIn("检出草莓实例    : 2", text)
        self.assertIn("截断 / 边缘残缺 : 1", text)
        self.assertIn("150 px", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
