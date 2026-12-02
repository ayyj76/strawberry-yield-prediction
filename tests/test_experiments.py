"""Step 8 离线单元测试：分割消融协议 + 分支 2 真值评测 + 无泄漏阈值校准。

约束
----
* **100% 离线**：不加载 ultralytics、不读真实数据集、不发任何网络请求；
* 全部使用内存合成图、临时目录与手工构造的混淆矩阵；
* 覆盖 Windows 中文路径写盘；
* 直接运行：``py -3.10 tests/test_experiments.py``。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.perception.ripeness import AntiGlareRipenessEstimator  # noqa: E402
from src.video_io import write_image  # noqa: E402


def load_script(name: str):
    """按文件路径加载 ``scripts/*.py``。

    必须先把模块注册进 ``sys.modules``，否则 ``@dataclass`` 解析类型注解时
    找不到 ``cls.__module__`` 对应的模块对象。
    """
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_step8_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ablation = load_script("run_seg_ablation")
gt_eval = load_script("eval_ripeness_gt")
run_pipeline = load_script("run_pipeline")


# --------------------------------------------------------------------------- #
# 合成数据工具
# --------------------------------------------------------------------------- #
def make_fruit_scene(
    width: int = 160,
    height: int = 120,
    *,
    color: Sequence[int] = (20, 20, 205),
    box: Sequence[int] = (40, 30, 90, 90),
) -> np.ndarray:
    """合成「绿背景 + 单颗彩色果实」的 BGR 图。"""
    image = np.full((height, width, 3), 30, dtype=np.uint8)
    image[:, :, 1] = 120
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = tuple(int(v) for v in color)
    return image


def write_labelme(
    path: Path,
    image_name: str,
    shapes: Sequence[Sequence[Any]],
    *,
    width: int = 160,
    height: int = 120,
) -> None:
    """写一份最小 labelme JSON；``shapes`` 每项为 ``(label, points, shape_type)``。"""
    payload = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {
                "label": item[0],
                "points": [list(p) for p in item[1]],
                "shape_type": item[2] if len(item) > 2 else "polygon",
            }
            for item in shapes
        ],
        "imagePath": image_name,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def rect_points(x1: float, y1: float, x2: float, y2: float) -> List[List[float]]:
    """矩形四角点（顺时针）。"""
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class TempDirMixin(unittest.TestCase):
    """提供带中文子目录的临时工作区。"""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="step8_"))
        self.work = self._tmp / "中文目录"
        self.work.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 1. 分割消融：实验协议与选优逻辑
# --------------------------------------------------------------------------- #
class TestAblationProtocol(unittest.TestCase):
    """A0 / A1 必须是「只改 imgsz」的单变量对照。"""

    def test_specs_order_and_values(self) -> None:
        specs = ablation.build_arm_specs(60)
        self.assertEqual([s["arm"] for s in specs], ["A0", "A1"])
        self.assertEqual(specs[0]["imgsz"], 640)
        self.assertEqual(specs[0]["batch"], 8)
        self.assertEqual(specs[1]["imgsz"], 960)
        self.assertEqual(specs[1]["batch"], 4)   # 8GB 显存必要下调
        self.assertEqual({s["epochs"] for s in specs}, {60})

    def test_specs_subset_and_case(self) -> None:
        only = ablation.build_arm_specs(30, names=["a1"])
        self.assertEqual(len(only), 1)
        self.assertEqual(only[0]["arm"], "A1")
        self.assertEqual(only[0]["epochs"], 30)

    def test_specs_unknown_raises(self) -> None:
        with self.assertRaises(ValueError):
            ablation.build_arm_specs(10, names=["A9"])

    def test_kwargs_single_variable(self) -> None:
        specs = ablation.build_arm_specs(60)
        kwargs = [
            ablation.build_arm_kwargs(s, data="d.yaml", project="runs/segment/step8")
            for s in specs
        ]
        a0, a1 = kwargs
        # 唯一允许变化的键
        varying = {k for k in a0 if a0[k] != a1.get(k)}
        self.assertEqual(varying, {"imgsz", "batch", "name"})
        # 增强 / 优化 / 环境超参必须完全一致
        for key in ("mosaic", "copy_paste", "close_mosaic", "lr0", "optimizer",
                    "seed", "patience", "workers", "amp", "overlap_mask", "mask_ratio"):
            self.assertEqual(a0[key], a1[key], f"{key} 必须两组一致")
        self.assertEqual(a0["epochs"], a1["epochs"])

    def test_kwargs_project_is_absolute(self) -> None:
        spec = ablation.build_arm_specs(5)[0]
        kwargs = ablation.build_arm_kwargs(spec, project="runs/segment/x")
        self.assertTrue(Path(kwargs["project"]).is_absolute(),
                        "project 必须绝对路径，否则 Ultralytics 会再拼一层 runs/<task>")

    def test_kwargs_reject_bad_spec(self) -> None:
        with self.assertRaises(ValueError):
            ablation.build_arm_kwargs({"imgsz": 0, "batch": 4})
        with self.assertRaises(ValueError):
            ablation.build_arm_kwargs({"imgsz": 640, "batch": 0})


class TestAblationMetrics(unittest.TestCase):
    """指标解析 / 综合评分 / 选优 / 表格渲染。"""

    def test_normalize_canonical_keys(self) -> None:
        raw = {
            "metrics/precision(B)": 0.8012,
            "metrics/recall(B)": 0.7123,
            "metrics/mAP50(B)": 0.8123,
            "metrics/mAP50-95(B)": 0.4456,
            "metrics/precision(M)": 0.7912,
            "metrics/recall(M)": 0.7012,
            "metrics/mAP50(M)": 0.7945,
            "metrics/mAP50-95(M)": 0.4234,
        }
        out = ablation.normalize_val_metrics(raw)
        self.assertAlmostEqual(out["mask_map50"], 0.7945, places=6)
        self.assertAlmostEqual(out["mask_recall"], 0.7012, places=6)
        self.assertAlmostEqual(out["box_map50_95"], 0.4456, places=6)

    def test_normalize_alias_and_missing(self) -> None:
        out = ablation.normalize_val_metrics({"mask_map50": "0.5", "box_map50": None})
        self.assertAlmostEqual(out["mask_map50"], 0.5, places=6)
        self.assertEqual(out["box_map50"], 0.0)      # None -> 0.0 而非异常
        self.assertEqual(out["mask_precision"], 0.0)  # 缺失键 -> 0.0

    def test_composite_score_weights(self) -> None:
        score = ablation.composite_score({"mask_map50": 1.0, "mask_recall": 0.0})
        self.assertAlmostEqual(score, 0.6, places=6)
        score = ablation.composite_score({"mask_map50": 0.0, "mask_recall": 1.0})
        self.assertAlmostEqual(score, 0.4, places=6)

    def test_select_best_arm_prefers_composite(self) -> None:
        arms = [
            {"arm": "A0", "status": "ok", "metrics": {"mask_map50": 0.80, "mask_recall": 0.60},
             "latency": {"mean_ms": 20.0}},
            {"arm": "A1", "status": "ok", "metrics": {"mask_map50": 0.78, "mask_recall": 0.75},
             "latency": {"mean_ms": 45.0}},
        ]
        best = ablation.select_best_arm(arms)
        self.assertIsNotNone(best)
        self.assertEqual(best["arm"], "A1")   # 0.768 > 0.72
        self.assertIn("综合评分", best["selection_reason"])
        self.assertIn("Mask mAP50", best["selection_reason"])

    def test_select_best_arm_tiebreak_by_mask_map50(self) -> None:
        arms = [
            {"arm": "A0", "status": "ok", "metrics": {"mask_map50": 0.70, "mask_recall": 0.85}},
            {"arm": "A1", "status": "ok", "metrics": {"mask_map50": 0.85, "mask_recall": 0.70}},
        ]
        # 两组综合分相同（0.6*0.70+0.4*0.85 = 0.6*0.85+0.4*0.70），按 Mask mAP50 选 A1
        best = ablation.select_best_arm(arms)
        self.assertEqual(best["arm"], "A1")

    def test_select_best_arm_all_failed(self) -> None:
        self.assertIsNone(ablation.select_best_arm([]))
        self.assertIsNone(ablation.select_best_arm(
            [{"arm": "A0", "status": "error", "error": "CUDA OOM"}]
        ))

    def test_format_table_ok_and_failed(self) -> None:
        arms = [
            {"arm": "A0", "imgsz": 640, "batch": 8, "status": "ok",
             "metrics": {"box_map50": 0.81, "mask_map50": 0.79, "mask_map50_95": 0.42,
                         "mask_precision": 0.78, "mask_recall": 0.70},
             "latency": {"mean_ms": 18.5}, "peak_memory_gb": 2.1, "train_seconds": 300},
            {"arm": "A1", "imgsz": 960, "batch": 4, "status": "error",
             "error": "RuntimeError: boom"},
        ]
        text = ablation.format_ablation_table(arms)
        self.assertIn("Mask mAP50", text)
        self.assertIn("| A0 | 640 | 8 |", text)
        self.assertIn("0.790", text)
        self.assertIn("训练失败", text)

    def test_format_memory_none_is_dash(self) -> None:
        """复用产物时显存峰值不可知，必须显示 ``—`` 而不是伪造的 0.00。"""
        self.assertEqual(ablation._format_memory(None), "—")
        self.assertEqual(ablation._format_memory("n/a"), "—")
        self.assertEqual(ablation._format_memory(1.844), "1.84")
        self.assertEqual(ablation._format_memory(0), "0.00")

    def test_table_prefers_total_train_seconds(self) -> None:
        arms = [{
            "arm": "A1", "imgsz": 960, "batch": 4, "status": "ok",
            "metrics": {"box_map50": 0.82, "mask_map50": 0.81, "mask_map50_95": 0.45,
                        "mask_precision": 0.75, "mask_recall": 0.78},
            "latency": {"mean_ms": 13.3}, "peak_memory_gb": None,
            "train_seconds": 166.4, "total_train_seconds": 377.1,
        }]
        text = ablation.format_ablation_table(arms)
        self.assertIn("| 377 |", text)      # 续训段 + 中断前累计
        self.assertIn("| — |", text)        # 未实测的显存峰值


class TestLatencyBenchmark(unittest.TestCase):
    """延迟测量必须排除 warmup 并给出 mean/p50/p95。"""

    class _StubModel:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, **kwargs: Any) -> List[Any]:
            self.calls += 1
            return []

    def test_warmup_excluded(self) -> None:
        model = self._StubModel()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        result = ablation.benchmark_latency(model, frame, 640, warmup=3, runs=7)
        self.assertEqual(model.calls, 10)
        self.assertEqual(result["runs"], 7)
        self.assertGreaterEqual(result["mean_ms"], 0.0)
        self.assertLessEqual(result["p50_ms"], result["p95_ms"])

    def test_rejects_model_without_predict(self) -> None:
        with self.assertRaises(TypeError):
            ablation.benchmark_latency(object(), np.zeros((4, 4, 3), np.uint8), 640)


class TestAblationCli(unittest.TestCase):
    """``--dry-run`` 只打印参数，不加载 ultralytics。"""

    def test_dry_run_prints_json(self) -> None:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = ablation.main(["--dry-run", "--epochs", "3", "--arms", "A0"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(len(payload["arms"]), 1)
        self.assertEqual(payload["arms"][0]["imgsz"], 640)
        self.assertEqual(payload["arms"][0]["epochs"], 3)
        self.assertNotIn("model", payload["arms"][0]["train_kwargs"])

    def test_parser_defaults(self) -> None:
        args = ablation.build_parser().parse_args([])
        self.assertEqual(args.arms, "A0,A1")
        self.assertFalse(args.dry_run)
        self.assertFalse(args.resume)

    def test_parser_resume_flag(self) -> None:
        args = ablation.build_parser().parse_args(["--resume", "--arms", "A1"])
        self.assertTrue(args.resume)
        self.assertEqual(args.arms, "A1")


class TestResumeHelpers(TempDirMixin):
    """断点续训的目录定位与进度统计（纯文件操作，不加载 ultralytics）。"""

    def _make_run(self, root: Path, name: str, epochs: int, seconds: float = 12.5,
                  weight: str = "last.pt") -> Path:
        run = root / name
        (run / "weights").mkdir(parents=True, exist_ok=True)
        header = "epoch,time,train/box_loss,train/seg_loss\n"
        rows = "".join(f"{i},{seconds + i},{1.0 - i * 0.01},{2.0 - i * 0.01}\n"
                       for i in range(epochs))
        (run / "results.csv").write_text(header + rows, encoding="utf-8")
        (run / "weights" / weight).write_bytes(b"stub")
        return run

    def test_count_completed_epochs(self) -> None:
        run = self._make_run(self.work, "A1_x", epochs=31)
        self.assertEqual(ablation.count_completed_epochs(run / "results.csv"), 31)
        # 只有表头 -> 0 轮；文件缺失 -> 0 轮
        (run / "results.csv").write_text("epoch,time\n", encoding="utf-8")
        self.assertEqual(ablation.count_completed_epochs(run / "results.csv"), 0)
        self.assertEqual(ablation.count_completed_epochs(run / "nope.csv"), 0)

    def test_last_epoch_seconds(self) -> None:
        run = self._make_run(self.work, "A0_x", epochs=5, seconds=100.0)
        self.assertAlmostEqual(
            ablation.last_epoch_seconds(run / "results.csv"), 104.0, places=1
        )
        self.assertEqual(ablation.last_epoch_seconds(run / "nope.csv"), 0.0)

    def test_find_existing_run_direct_and_nested(self) -> None:
        direct = self._make_run(self.work / "runs" / "segment" / "step8", "A0_b", epochs=60)
        nested = self._make_run(
            self.work / "runs" / "segment" / "runs" / "segment" / "step8",
            "A1_b", epochs=31,
        )
        roots = [self.work / "runs"]
        self.assertEqual(ablation.find_existing_run(roots, "A0_b"), direct)
        # Step 8 早期版本的双前缀落盘位置必须也能找到
        self.assertEqual(ablation.find_existing_run(roots, "A1_b"), nested)
        self.assertIsNone(ablation.find_existing_run(roots, "A9_missing"))

    def test_find_existing_run_ignores_dir_without_weights(self) -> None:
        empty = self.work / "runs" / "A2_y"
        empty.mkdir(parents=True)
        self.assertIsNone(ablation.find_existing_run([self.work / "runs"], "A2_y"))

    def test_find_existing_run_prefers_newest(self) -> None:
        import os
        import time as _time

        old = self._make_run(self.work / "runs" / "old", "A1_dup", epochs=10)
        new = self._make_run(self.work / "runs" / "new", "A1_dup", epochs=20)
        os.utime(old / "weights" / "last.pt", (_time.time() - 500, _time.time() - 500))
        found = ablation.find_existing_run([self.work / "runs"], "A1_dup")
        self.assertEqual(found, new)

    def test_resume_roots_include_project_and_runs(self) -> None:
        roots = ablation._resume_roots("runs/segment/step8_ablation")
        resolved = [str(r) for r in roots]
        self.assertIn(str(ablation.PROJECT_ROOT / "runs"), resolved)
        self.assertIn(str(ablation.PROJECT_ROOT / "runs" / "segment" / "step8_ablation"),
                      resolved)
        self.assertEqual(len(resolved), len(set(resolved)))


# --------------------------------------------------------------------------- #
# 2. 真值标签映射（semi-mature 陷阱是重点）
# --------------------------------------------------------------------------- #
class TestGtStageMapping(unittest.TestCase):
    def test_three_canonical_stages(self) -> None:
        self.assertEqual(gt_eval.canonical_gt_stage("Mature"), "ripe")
        self.assertEqual(gt_eval.canonical_gt_stage("Semi-Mature"), "turning")
        self.assertEqual(gt_eval.canonical_gt_stage("Green"), "green")

    def test_semi_mature_never_becomes_ripe(self) -> None:
        """``semi-mature`` 含 ``mature`` 子串，必须优先判为 turning。"""
        for label in ("Semi-Mature", "semi_mature", "semimature", "SEMI MATURE",
                      "semi-mature fruit"):
            self.assertEqual(gt_eval.canonical_gt_stage(label), "turning", label)

    def test_non_fruit_labels_ignored(self) -> None:
        for label in ("Pipe", "Flower", "Runner", "Old-Leaf", "Old-Truss",
                      "leaf", "stem", "calyx", "background"):
            self.assertIsNone(gt_eval.canonical_gt_stage(label), label)

    def test_fruit_without_maturity_ignored(self) -> None:
        for label in ("strawberry", "Fruit", "berry", "strawberries"):
            self.assertIsNone(gt_eval.canonical_gt_stage(label), label)

    def test_compound_labels(self) -> None:
        self.assertEqual(gt_eval.canonical_gt_stage("strawberry-green"), "green")
        self.assertEqual(gt_eval.canonical_gt_stage("over-mature"), "ripe")
        self.assertEqual(gt_eval.canonical_gt_stage("pink fruit"), "turning")

    def test_empty_and_unknown(self) -> None:
        self.assertIsNone(gt_eval.canonical_gt_stage(""))
        self.assertIsNone(gt_eval.canonical_gt_stage(None))
        self.assertIsNone(gt_eval.canonical_gt_stage("mystery-class"))

    def test_normalize_label(self) -> None:
        self.assertEqual(gt_eval.normalize_label("  Semi_Mature  "), "semi mature")
        self.assertEqual(gt_eval.normalize_label("Old-Leaf"), "old-leaf")


# --------------------------------------------------------------------------- #
# 3. labelme 读取 / 掩码构造
# --------------------------------------------------------------------------- #
class TestLabelmeAndMask(TempDirMixin):
    def test_load_polygon_and_rectangle(self) -> None:
        path = self.work / "a.json"
        write_labelme(path, "a.png", [
            ("Mature", rect_points(10, 20, 50, 60)),
            ("Pipe", [[0, 0], [10, 0], [10, 10]]),
            ("Green", rect_points(5, 5, 25, 25), "rectangle"),
        ])
        ann = gt_eval.load_labelme(path)
        self.assertEqual(ann.width, 160)
        self.assertEqual(ann.height, 120)
        self.assertEqual(len(ann.shapes), 3)
        # rectangle 必须展开成 4 个角点
        self.assertEqual(ann.shapes[2][1].shape[0], 4)
        self.assertEqual(gt_eval.count_gt_shapes(ann), 2)   # Pipe 不算

    def test_load_labelme_skips_empty_points(self) -> None:
        path = self.work / "b.json"
        payload = {
            "shapes": [{"label": "Mature", "points": []},
                       {"label": "Green", "points": rect_points(1, 1, 9, 9)}],
            "imageWidth": 20, "imageHeight": 20, "imagePath": "",
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        ann = gt_eval.load_labelme(path)
        self.assertEqual(len(ann.shapes), 1)

    def test_polygon_to_mask_and_instance(self) -> None:
        points = np.array(rect_points(10, 10, 30, 40), dtype=np.float32)
        binary = gt_eval.polygon_to_mask(points, 100, 80)
        self.assertEqual(binary.shape, (80, 100))
        # cv2.fillPoly 的边界是闭区间：x 覆盖 10..30（21 列）、y 覆盖 10..40（31 行）
        # 与分支 1 mask_utils.rasterize_polygon 的口径完全一致
        self.assertEqual(int(binary.sum()), 21 * 31)
        instance = gt_eval.build_instance_mask(points, binary)
        self.assertAlmostEqual(instance.pixel_area, float(21 * 31))
        self.assertEqual(instance.bbox_xyxy, (10.0, 10.0, 31.0, 41.0))  # 半开区间
        self.assertIsNotNone(instance.polygon)
        self.assertEqual(len(instance.polygon), 4)
        for x, y in instance.polygon:
            self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
        self.assertTrue(np.array_equal(instance.mask, binary))

    def test_polygon_to_mask_clips_out_of_range(self) -> None:
        points = np.array([[-50, -50], [500, -50], [500, 500], [-50, 500]], dtype=np.float32)
        binary = gt_eval.polygon_to_mask(points, 40, 30)
        self.assertEqual(int(binary.sum()), 40 * 30)

    def test_degenerate_polygon_returns_empty(self) -> None:
        self.assertEqual(int(gt_eval.polygon_to_mask(np.zeros((2, 2)), 10, 10).sum()), 0)


# --------------------------------------------------------------------------- #
# 4. 混淆矩阵与指标（手工可核对的数值）
# --------------------------------------------------------------------------- #
class TestConfusionMetrics(unittest.TestCase):
    def test_perfect_diagonal(self) -> None:
        metrics = gt_eval.metrics_from_confusion([[5, 0, 0], [0, 4, 0], [0, 0, 7]])
        self.assertAlmostEqual(metrics["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0, places=6)
        self.assertEqual(metrics["n"], 16)
        self.assertEqual(metrics["macro_f1_classes"], 3)

    def test_hand_computed_values(self) -> None:
        matrix = [[5, 1, 0], [0, 4, 2], [0, 1, 7]]
        metrics = gt_eval.metrics_from_confusion(matrix)
        self.assertAlmostEqual(metrics["accuracy"], 0.8, places=6)
        self.assertAlmostEqual(metrics["per_class"]["green"]["precision"], 1.0, places=6)
        self.assertAlmostEqual(metrics["per_class"]["green"]["recall"], 5 / 6, places=6)
        self.assertAlmostEqual(metrics["per_class"]["green"]["f1"], 10 / 11, places=6)
        self.assertAlmostEqual(metrics["per_class"]["turning"]["f1"], 4 / 6, places=6)
        self.assertAlmostEqual(metrics["per_class"]["ripe"]["precision"], 7 / 9, places=6)
        self.assertAlmostEqual(metrics["per_class"]["ripe"]["recall"], 7 / 8, places=6)
        self.assertAlmostEqual(metrics["macro_f1"], 0.799762, places=5)
        self.assertEqual(metrics["row_totals"], [6, 6, 8])

    def test_macro_f1_ignores_absent_class(self) -> None:
        """某类无真值时不计 0 分，但 ``macro_f1_classes`` 要如实反映。"""
        metrics = gt_eval.metrics_from_confusion([[3, 0, 0], [0, 0, 0], [0, 0, 4]])
        self.assertEqual(metrics["macro_f1_classes"], 2)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0, places=6)

    def test_row_normalized(self) -> None:
        metrics = gt_eval.metrics_from_confusion([[1, 1, 0], [0, 2, 0], [0, 0, 4]])
        self.assertAlmostEqual(metrics["row_normalized"][0][0], 0.5, places=6)
        self.assertAlmostEqual(metrics["row_normalized"][2][2], 1.0, places=6)

    def test_rejects_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            gt_eval.metrics_from_confusion([[1, 2], [3, 4]])

    def test_stage_index_half_open_intervals(self) -> None:
        self.assertEqual(gt_eval.stage_index_from_score(0.3499, 0.35, 0.75), 0)
        self.assertEqual(gt_eval.stage_index_from_score(0.35, 0.35, 0.75), 1)   # 含下界
        self.assertEqual(gt_eval.stage_index_from_score(0.7499, 0.35, 0.75), 1)
        self.assertEqual(gt_eval.stage_index_from_score(0.75, 0.35, 0.75), 2)   # 含下界

    def test_evaluate_scores_rejects_inverted_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            gt_eval.evaluate_scores([], 0.8, 0.5)


def make_sample(stage: str, score_on: float, **kwargs: Any) -> Any:
    """构造一条仅用于阈值扫描的 ``GtSample``（无需真实图像）。"""
    return gt_eval.GtSample(
        image_name=kwargs.pop("image_name", "synthetic.png"),
        split=kwargs.pop("split", "train"),
        stage_true=stage,
        area_px=int(kwargs.pop("area_px", 100)),
        area_ratio=float(kwargs.pop("area_ratio", 0.01)),
        score_on=float(score_on),
        score_off=float(kwargs.pop("score_off", score_on)),
        glare_ratio_on=float(kwargs.pop("glare_ratio_on", 1.0)),
        glare_fallback=bool(kwargs.pop("glare_fallback", False)),
        **kwargs,
    )


class TestThresholdSearch(unittest.TestCase):
    """无泄漏校准：只在给定样本上搜索，且同分优先靠近默认值。"""

    def _separable_samples(self) -> List[Any]:
        samples: List[Any] = []
        for i in range(6):
            samples.append(make_sample("green", 0.02 + i * 0.01))        # 0.02~0.07
            samples.append(make_sample("turning", 0.30 + i * 0.02))      # 0.30~0.40
            samples.append(make_sample("ripe", 0.80 + i * 0.02))         # 0.80~0.90
        return samples

    def test_finds_perfect_separation(self) -> None:
        search = gt_eval.grid_search_thresholds(self._separable_samples())
        self.assertAlmostEqual(search["best"]["macro_f1"], 1.0, places=6)
        self.assertGreater(search["best"]["green_max"], 0.07)   # 必须高于所有 green 分数
        self.assertLessEqual(search["best"]["green_max"], 0.30)  # 不能吞掉 turning
        self.assertGreater(search["best"]["turning_max"], 0.40)
        self.assertLessEqual(search["best"]["turning_max"], 0.80)
        self.assertGreater(search["grid"]["valid_combinations"], 0)

    def test_tiebreak_prefers_default(self) -> None:
        """大量等价最优解时，应选离默认 (0.35, 0.75) 最近的组合。"""
        search = gt_eval.grid_search_thresholds(self._separable_samples())
        best = search["best"]
        distances = [c["distance_from_default"] for c in search["top_candidates"]]
        self.assertAlmostEqual(best["distance_from_default"], min(distances), places=6)

    def test_min_gap_enforced(self) -> None:
        samples = [make_sample("green", 0.1), make_sample("turning", 0.5),
                   make_sample("ripe", 0.9)]
        # (0.30, 0.35) 与 (0.40, 0.35) 违反 min_gap，必须被排除
        search = gt_eval.grid_search_thresholds(
            samples, green_grid=[0.30, 0.40], turning_grid=[0.35, 0.50], min_gap=0.10,
        )
        self.assertGreaterEqual(
            search["best"]["turning_max"] - search["best"]["green_max"], 0.10 - 1e-9
        )
        self.assertEqual(search["grid"]["valid_combinations"], 2)

    def test_empty_samples_raises(self) -> None:
        with self.assertRaises(ValueError):
            gt_eval.grid_search_thresholds([])

    def test_empty_grid_raises(self) -> None:
        with self.assertRaises(ValueError):
            gt_eval.grid_search_thresholds(
                [make_sample("green", 0.1)], green_grid=[0.5], turning_grid=[0.52],
                min_gap=0.10,
            )

    def test_calibration_does_not_see_val(self) -> None:
        """模拟「train 搜参 -> val 复测」：val 指标不得影响搜索结论。"""
        train = self._separable_samples()
        search = gt_eval.grid_search_thresholds(train)
        best = search["best"]
        # 同一组阈值在「另一个分布」上的指标应独立计算
        val = [make_sample("green", 0.05), make_sample("turning", 0.35),
               make_sample("ripe", 0.85)]
        recheck = gt_eval.evaluate_scores(val, best["green_max"], best["turning_max"])
        self.assertEqual(recheck["n"], 3)
        self.assertAlmostEqual(recheck["accuracy"], 1.0, places=6)


class TestScoreDistribution(unittest.TestCase):
    def test_counts_and_mean(self) -> None:
        samples = [make_sample("green", 0.1), make_sample("green", 0.2),
                   make_sample("ripe", 0.9)]
        dist = gt_eval.score_distribution(samples, bins=10)
        self.assertEqual(len(dist["bin_edges"]), 11)
        green = dist["classes"]["green"]
        self.assertEqual(green["n"], 2)
        self.assertAlmostEqual(green["mean"], 0.15, places=6)
        self.assertEqual(sum(green["counts"]), 2)
        self.assertEqual(dist["classes"]["turning"]["n"], 0)  # 缺失类别不报错


# --------------------------------------------------------------------------- #
# 5. 合成强补光高光注入
# --------------------------------------------------------------------------- #
class TestGlareInjection(unittest.TestCase):
    def _disk_mask(self, size: int = 160) -> np.ndarray:
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2 = __import__("cv2")
        cv2.circle(mask, (size // 2, size // 2), size // 3, 1, -1)
        return mask.astype(bool)

    def test_coverage_within_target_band(self) -> None:
        image = make_fruit_scene(160, 160, box=(50, 50, 110, 110))
        mask = self._disk_mask()
        out, coverage = gt_eval.inject_glare(image, mask, ratio_low=0.25, ratio_high=0.35)
        self.assertGreater(coverage, 0.15)
        self.assertLessEqual(coverage, 0.45)
        self.assertEqual(out.shape, image.shape)

    def test_injected_pixels_are_white_and_outside_untouched(self) -> None:
        image = make_fruit_scene(160, 160, box=(50, 50, 110, 110))
        mask = self._disk_mask()
        out, _ = gt_eval.inject_glare(image, mask, seed=7)
        changed = np.any(out != image, axis=2)
        self.assertTrue(changed.any())
        self.assertFalse(np.any(changed & ~mask), "掩码外的像素不允许被改动")
        self.assertTrue(np.all(out[changed] == 255), "注入像素必须是纯白镜面高光")

    def test_deterministic_with_same_seed(self) -> None:
        image = make_fruit_scene(160, 160, box=(50, 50, 110, 110))
        mask = self._disk_mask()
        a, cov_a = gt_eval.inject_glare(image, mask, seed=11)
        b, cov_b = gt_eval.inject_glare(image, mask, seed=11)
        self.assertTrue(np.array_equal(a, b))
        self.assertAlmostEqual(cov_a, cov_b, places=9)

    def test_empty_mask_is_noop(self) -> None:
        image = make_fruit_scene()
        out, coverage = gt_eval.inject_glare(image, np.zeros((120, 160), dtype=bool))
        self.assertEqual(coverage, 0.0)
        self.assertTrue(np.array_equal(out, image))


class TestGlareAblation(unittest.TestCase):
    def _samples(self) -> List[Any]:
        out: List[Any] = []
        for i in range(10):
            out.append(make_sample(
                "ripe", 0.85,
                glare_inject_score_on=0.83,     # 抗反光开启：仍判 RIPE
                glare_inject_score_off=0.55,    # 关闭：掉进 TURNING
                glare_inject_coverage=0.30,
            ))
        return out

    def test_anti_glare_wins(self) -> None:
        report = gt_eval.glare_ablation_summary(self._samples(), green_max=0.35, turning_max=0.75)
        self.assertEqual(report["n"], 10)
        self.assertAlmostEqual(report["anti_glare_on"]["ripe_recall"], 1.0, places=6)
        self.assertAlmostEqual(report["anti_glare_off"]["ripe_recall"], 0.0, places=6)
        self.assertAlmostEqual(report["delta_ripe_recall"], 1.0, places=6)
        self.assertEqual(report["winner"], "anti_glare_on")
        self.assertGreater(report["anti_glare_off"]["mean_score_drop"], 0.2)

    def test_no_injected_samples(self) -> None:
        report = gt_eval.glare_ablation_summary(
            [make_sample("ripe", 0.9)], green_max=0.35, turning_max=0.75
        )
        self.assertEqual(report["n"], 0)
        self.assertIn("note", report)


# --------------------------------------------------------------------------- #
# 6. processed <-> raw 配对与标注裁决
# --------------------------------------------------------------------------- #
class TestRawPairing(TempDirMixin):
    def _build(self) -> Dict[str, Any]:
        """构造「同图两份标注」场景：train 9 果 / test 16 果。"""
        raw_train = self.work / "raw" / "train"
        raw_test = self.work / "raw" / "test"
        raw_train.mkdir(parents=True)
        raw_test.mkdir(parents=True)
        proc = self.work / "proc" / "images" / "train"
        proc.mkdir(parents=True)
        labels = self.work / "proc" / "labels" / "train"
        labels.mkdir(parents=True)

        image = make_fruit_scene()
        write_image(proc / "dup.png", image)
        # 两份标注共享同一张原图（字节一致），但果实数量不同
        write_image(raw_train / "dup.png", image)
        write_image(raw_test / "dup.png", image)
        write_labelme(raw_train / "dup.json", "dup.png", [
            ("Mature", rect_points(10, 10, 30, 30)),
            ("Green", rect_points(40, 10, 60, 30)),
        ])
        write_labelme(raw_test / "dup.json", "dup.png", [
            ("Mature", rect_points(10, 10, 30, 30)),
            ("Mature", rect_points(35, 10, 55, 30)),
            ("Green", rect_points(60, 10, 80, 30)),
            ("Pipe", rect_points(0, 0, 5, 5)),
        ])
        return {
            "proc": proc / "dup.png",
            "labels": labels,
            "raw_index": gt_eval.index_raw_labelme([raw_train, raw_test]),
            "raw_train": raw_train,
            "raw_test": raw_test,
        }

    def test_index_groups_same_stem(self) -> None:
        ctx = self._build()
        self.assertEqual(len(ctx["raw_index"]["dup"]), 2)

    def test_ambiguous_resolution_by_label_count(self) -> None:
        ctx = self._build()
        hits, status = gt_eval.resolve_raw_candidates(ctx["proc"], ctx["raw_index"])
        self.assertEqual(status, "ambiguous")
        self.assertEqual(len(hits), 2)
        # 训练标签 3 行 -> 必须选 test 那份（3 颗果），而不是扫描顺序靠前的 train
        entry, reason = gt_eval.choose_annotation(
            hits, 3, lambda e: gt_eval.count_gt_shapes(gt_eval.load_labelme(e.json_path))
        )
        self.assertEqual(reason, "count_match")
        self.assertEqual(gt_eval.count_gt_shapes(gt_eval.load_labelme(entry.json_path)), 3)

    def test_falls_back_to_richest(self) -> None:
        ctx = self._build()
        hits, _ = gt_eval.resolve_raw_candidates(ctx["proc"], ctx["raw_index"])
        entry, reason = gt_eval.choose_annotation(
            hits, 99, lambda e: gt_eval.count_gt_shapes(gt_eval.load_labelme(e.json_path))
        )
        self.assertEqual(reason, "richest")
        self.assertEqual(gt_eval.count_gt_shapes(gt_eval.load_labelme(entry.json_path)), 3)

    def test_single_candidate(self) -> None:
        ctx = self._build()
        hits, status = gt_eval.resolve_raw_candidates(
            ctx["proc"], gt_eval.index_raw_labelme([ctx["raw_test"]])
        )
        self.assertEqual(status, "single")
        entry, reason = gt_eval.choose_annotation(hits, 3, lambda e: 3)
        self.assertEqual(reason, "single")

    def test_digest_mismatch_rejected(self) -> None:
        ctx = self._build()
        # 把 raw 图换成内容不同的图（同 stem 同尺寸）
        write_image(ctx["raw_train"] / "dup.png", make_fruit_scene(color=(10, 200, 10)))
        index = gt_eval.index_raw_labelme([ctx["raw_train"]])
        hits, status = gt_eval.resolve_raw_candidates(ctx["proc"], index)
        self.assertEqual(status, "digest_mismatch")
        self.assertEqual(hits, [])

    def test_missing_raw(self) -> None:
        ctx = self._build()
        index = gt_eval.index_raw_labelme([self.work / "nowhere"])
        hits, status = gt_eval.resolve_raw_candidates(ctx["proc"], index)
        self.assertEqual(status, "missing")
        self.assertEqual(hits, [])

    def test_expected_label_count(self) -> None:
        ctx = self._build()
        label = ctx["labels"] / "dup.txt"
        label.write_text("0 0.1 0.1 0.2 0.2 0.3 0.3\n1 0.4 0.4 0.5 0.5 0.6 0.6\n",
                         encoding="utf-8")
        self.assertEqual(gt_eval.expected_label_count(ctx["proc"]), 2)
        label.unlink()
        self.assertIsNone(gt_eval.expected_label_count(ctx["proc"]))


class TestCollectGtSamples(TempDirMixin):
    """端到端（仍全离线）：真值多边形 -> InstanceMask -> 双抗反光打分。"""

    def _setup(self) -> Dict[str, Any]:
        raw = self.work / "raw" / "train"
        raw.mkdir(parents=True)
        proc_img = self.work / "proc" / "images" / "val"
        proc_img.mkdir(parents=True)
        proc_lbl = self.work / "proc" / "labels" / "val"
        proc_lbl.mkdir(parents=True)

        image = make_fruit_scene(160, 120, color=(20, 20, 205), box=(40, 30, 90, 90))
        write_image(proc_img / "g.png", image)
        write_image(raw / "g.png", image)
        write_labelme(raw / "g.json", "g.png", [
            ("Mature", rect_points(42, 32, 88, 88)),
            ("Green", rect_points(10, 10, 30, 30)),
            ("Flower", rect_points(100, 10, 120, 30)),
        ])
        (proc_lbl / "g.txt").write_text("0 0.5 0.5 0.6 0.6 0.7 0.7\n", encoding="utf-8")
        return {"raw_index": gt_eval.index_raw_labelme([raw]), "image": proc_img / "g.png"}

    def test_collects_only_fruit_shapes(self) -> None:
        ctx = self._setup()
        samples, stats = gt_eval.collect_gt_samples(
            {"val": [ctx["image"]]},
            raw_index=ctx["raw_index"],
            estimator_on=AntiGlareRipenessEstimator({}),
            estimator_off=AntiGlareRipenessEstimator({}),
            inject_glare_test=True,
        )
        self.assertEqual(len(samples), 2)                 # Flower 被忽略
        self.assertEqual({s.stage_true for s in samples}, {"green", "ripe"})
        self.assertEqual(stats["ignored_labels"].get("flower"), 1)
        self.assertEqual(stats["images"].get("val"), 1)
        # 真值里唯一的 RIPE 实例必须触发一次高光注入
        self.assertEqual(stats["glare_injected"], 1)
        ripe = [s for s in samples if s.stage_true == "ripe"][0]
        green = [s for s in samples if s.stage_true == "green"][0]
        self.assertIsNotNone(ripe.glare_inject_score_on)
        self.assertIsNotNone(ripe.glare_inject_score_off)
        self.assertGreater(ripe.score_on, 0.6)            # 深红果必须判高
        self.assertLess(green.score_on, 0.6)              # 绿果必须判低
        self.assertIsNone(green.glare_inject_score_on)    # 只有成熟果注入高光
        self.assertAlmostEqual(ripe.area_ratio, (47 * 57) / (160 * 120), places=4)

    def test_label_count_mismatch_recorded(self) -> None:
        ctx = self._setup()
        _, stats = gt_eval.collect_gt_samples(
            {"val": [ctx["image"]]},
            raw_index=ctx["raw_index"],
            estimator_on=AntiGlareRipenessEstimator({}),
            estimator_off=AntiGlareRipenessEstimator({}),
            inject_glare_test=False,
        )
        # 标签文件只有 1 行，而真值有 2 颗果 -> 必须如实记录差异
        self.assertEqual(len(stats["label_count_mismatch"]), 1)
        self.assertEqual(stats["label_count_mismatch"][0]["gt_shapes"], 2)
        self.assertEqual(stats["label_count_mismatch"][0]["yolo_label_lines"], 1)


# --------------------------------------------------------------------------- #
# 7. 出图（纯 OpenCV）
# --------------------------------------------------------------------------- #
class TestRendering(TempDirMixin):
    def _metrics(self, matrix: Sequence[Sequence[int]]) -> Dict[str, Any]:
        metrics = gt_eval.metrics_from_confusion(matrix)
        metrics["thresholds"] = {"green_max": 0.35, "turning_max": 0.75}
        return metrics

    def test_render_report_writes_png(self) -> None:
        default = self._metrics([[8, 2, 0], [1, 3, 2], [0, 2, 9]])
        calibrated = self._metrics([[9, 1, 0], [0, 4, 2], [0, 1, 10]])
        samples = ([make_sample("green", 0.1) for _ in range(3)]
                   + [make_sample("turning", 0.5) for _ in range(3)]
                   + [make_sample("ripe", 0.9) for _ in range(3)])
        distribution = gt_eval.score_distribution(samples, bins=10)
        glare = {"n": 5, "coverage_mean": 0.3,
                 "anti_glare_on": {"ripe_recall": 1.0, "mean_score_drop": 0.0},
                 "anti_glare_off": {"ripe_recall": 0.2, "mean_score_drop": 0.2},
                 "delta_ripe_recall": 0.8}
        out = gt_eval.render_report(
            self.work / "fig.png",
            default_eval=default, calibrated_eval=calibrated,
            distribution=distribution, glare=glare, header="unit test",
        )
        self.assertTrue(Path(out).is_file())
        canvas = __import__("cv2").imdecode(
            np.frombuffer(Path(out).read_bytes(), np.uint8), 1
        )
        self.assertEqual(canvas.ndim, 3)
        self.assertGreater(canvas.shape[0], 300)
        self.assertGreater(canvas.shape[1], 800)

    def test_render_report_without_glare_samples(self) -> None:
        metrics = self._metrics([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        distribution = gt_eval.score_distribution([make_sample("ripe", 0.9)], bins=5)
        out = gt_eval.render_report(
            self.work / "fig2.png",
            default_eval=metrics, calibrated_eval=metrics,
            distribution=distribution, glare={"n": 0},
        )
        self.assertTrue(Path(out).is_file())

    def test_ascii_text_filters_chinese(self) -> None:
        self.assertEqual(gt_eval.ascii_text("成熟度  score"), "score")

    def test_format_confusion_text(self) -> None:
        text = gt_eval.format_confusion_text(self._metrics([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.assertIn("accuracy=100.00%", text)
        self.assertIn("macro-F1=1.0000", text)
        self.assertIn("true:green", text)


# --------------------------------------------------------------------------- #
# 8. CLI 兼容性
# --------------------------------------------------------------------------- #
class TestCliParsers(unittest.TestCase):
    def test_eval_parser_defaults(self) -> None:
        args = gt_eval.build_parser().parse_args([])
        self.assertEqual(args.processed_dir, "data/processed/agnostic_seg")
        self.assertEqual(args.min_f1_gain, 0.01)
        self.assertFalse(args.no_search)

    def test_run_pipeline_accepts_imgsz(self) -> None:
        args = run_pipeline.build_parser().parse_args(
            ["--source", "a.mp4", "--imgsz", "960"]
        )
        self.assertEqual(args.imgsz, 960)
        args = run_pipeline.build_parser().parse_args(["--source", "a.mp4"])
        self.assertIsNone(args.imgsz)   # 未指定时沿用配置

    def test_run_pipeline_still_requires_exactly_one_source(self) -> None:
        import contextlib
        import io

        # argparse 在互斥参数冲突时会往 stderr 打 usage，这里吞掉以免污染测试输出
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_pipeline.build_parser().parse_args(
                    ["--source", "a.mp4", "--manifest", "b.json"]
                )

    def test_weight_meta_imgsz(self) -> None:
        """权重侧车 json 的 imgsz 必须被读到，用于提示推理分辨率不匹配。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "中文权重"
            root.mkdir(parents=True)
            weight = root / "best.pt"
            weight.write_bytes(b"stub")
            self.assertIsNone(run_pipeline.weight_meta_imgsz(weight))   # 无侧车
            (root / "best.json").write_text(
                json.dumps({"imgsz": 960}), encoding="utf-8"
            )
            self.assertEqual(run_pipeline.weight_meta_imgsz(weight), 960)
            (root / "best.json").write_text("{bad json", encoding="utf-8")
            self.assertIsNone(run_pipeline.weight_meta_imgsz(weight))   # 坏文件不抛
            (root / "best.json").write_text(json.dumps({"imgsz": None}), encoding="utf-8")
            self.assertIsNone(run_pipeline.weight_meta_imgsz(weight))
            self.assertIsNone(run_pipeline.weight_meta_imgsz(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
