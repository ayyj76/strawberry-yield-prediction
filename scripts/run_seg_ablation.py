"""Step 8：分支 1 真数据小目标分割消融（A0 vs A1）。

实验目的
--------
Step 7 的质检报告显示，Zenodo 真实温室草莓集有 **88.6% 的实例面积占比 < 1%**
（1443 / 1628），属于典型密集小目标场景。本脚本在同一份去重后的
136 train / 34 val 划分上，用**单变量对照**回答一个问题：

    把输入分辨率从 640 提到 960，小目标的掩码精度与召回是否能换来
    值得付出的显存与延迟代价？

两个实验组
----------
========  ========  ======  ====================  ==========================
实验组     imgsz     batch   说明                  与 A0 的差异
========  ========  ======  ====================  ==========================
A0        640       8       默认基线               —
A1        960       4       高分辨率小目标优化     仅 imgsz（batch 随显存下调）
========  ========  ======  ====================  ==========================

**变量对照原则**：两组的全部增强超参（``mosaic`` / ``copy_paste`` /
``close_mosaic`` / 优化器 / 学习率 / 轮数 / 随机种子）**完全一致**，
唯一自变量是 ``imgsz``（``batch`` 只是 8GB 显存的必要副作用，已记录在报告中）。
若同时改动增强策略，则分辨率收益与增强收益无法分离，结论不可写进方案书。

显存安全
--------
RTX 4060 Laptop 8GB：A0 用 ``batch=8``，A1 用 ``batch=4``（像素量 2.25 倍），
均开 ``amp=True``、``workers=2``、``retina_masks=True``。

用法
----
    py -3.10 scripts/run_seg_ablation.py                  # 跑完整 A0 + A1
    py -3.10 scripts/run_seg_ablation.py --dry-run        # 只打印参数，不训练
    py -3.10 scripts/run_seg_ablation.py --arms A1        # 只跑某一组
    py -3.10 scripts/run_seg_ablation.py --resume         # 断点续训 + 复用已跑满的组

产物
----
``outputs/step8_experiments/ablation_a_seg.json``  对比数据与选优结论
``weights/best_real_v2.pt``                        选出的最优真实权重
``weights/best_real_v2.json``                      配套元信息（imgsz 等）

纯函数（``build_arm_kwargs`` / ``normalize_val_metrics`` / ``select_best_arm``
/ ``format_ablation_table`` / ``benchmark_latency``）不导入 torch / ultralytics
亦可运行，全部由离线单测覆盖。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# 允许以 `py -3.10 scripts/run_seg_ablation.py ...` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.segmenter import load_pipeline_config  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = "data/processed/agnostic_seg/data.yaml"
DEFAULT_BASE_WEIGHTS = "weights/yolo11n-seg.pt"
DEFAULT_BEST_WEIGHTS = "weights/best_real_v2.pt"
DEFAULT_BEST_META = "weights/best_real_v2.json"
DEFAULT_OUTPUT = "outputs/step8_experiments/ablation_a_seg.json"
DEFAULT_PROJECT = "runs/segment/step8_ablation"

# 两组共享的全部增强 / 优化超参（单变量对照的保证：只允许 imgsz 变化）
SHARED_TRAIN_ARGS: Dict[str, Any] = {
    # --- 增强：与密集小果场景匹配，两组必须完全一致 ---
    "mosaic": 1.0,          # 四图拼接，等价扩充小目标出现频次
    "copy_paste": 0.1,      # 实例级复制粘贴，直接增加小目标样本量
    "close_mosaic": 10,     # 最后 10 轮关闭 mosaic，让模型收敛到真实分布
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    # --- 优化：两组一致 ---
    "optimizer": "auto",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "cos_lr": False,
    # Ultralytics 的「名义批量」梯度累积：batch=4 时累积 16 次、batch=8 时累积 8 次，
    # 两者都被归一到同一个有效批量，因此每 epoch 的**优化步数一致**，
    # batch 差异不会偷偷变成「A1 多训了一倍」的混淆变量。显式写出以防默认值变更。
    "nbs": 64,
    # --- 分割专用 ---
    "overlap_mask": True,
    "mask_ratio": 4,
    "retina_masks": True,
    # --- 运行环境 ---
    "workers": 2,
    "amp": True,
    "seed": 42,
    "deterministic": True,
    "patience": 60,         # 与 epochs 相同 -> 两组都跑满预算，杜绝提前停止造成的预算不等
    "exist_ok": True,
    "verbose": True,
}


def build_arm_specs(
    epochs: int = 60,
    *,
    names: Sequence[str] = ("A0", "A1"),
) -> List[Dict[str, Any]]:
    """构造实验组规格表（纯函数，可离线断言）。

    ``names`` 用于只跑其中一组；大小写不敏感，按 A0 -> A1 顺序返回。
    """
    catalog = {
        "A0": {
            "arm": "A0",
            "name": "A0_baseline_640",
            "imgsz": 640,
            "batch": 8,
            "epochs": int(epochs),
            "role": "baseline",
            "description": "默认基线：imgsz=640 / batch=8",
        },
        "A1": {
            "arm": "A1",
            "name": "A1_small_object_960",
            "imgsz": 960,
            "batch": 4,
            "epochs": int(epochs),
            "role": "small_object",
            "description": "高分辨率小目标优化：imgsz=960 / batch=4（仅 imgsz 变化）",
        },
    }
    wanted = [str(n).strip().upper() for n in names]
    unknown = [n for n in wanted if n not in catalog]
    if unknown:
        raise ValueError(f"未知实验组：{unknown}，可选 {sorted(catalog)}")
    return [dict(catalog[key]) for key in ("A0", "A1") if key in wanted]


def build_arm_kwargs(
    spec: Mapping[str, Any],
    *,
    data: str = DEFAULT_DATA,
    project: str = DEFAULT_PROJECT,
    base_weights: str = DEFAULT_BASE_WEIGHTS,
    device: Any = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """把实验组规格合并为 ``YOLO.train()`` 参数字典（纯函数）。

    刻意**不**接受任何增强覆盖参数：两组共享 ``SHARED_TRAIN_ARGS``，
    唯一允许变化的是 ``imgsz`` / ``batch`` / ``epochs`` / ``name``，
    保证「分辨率」是唯一自变量。
    """
    if int(spec.get("imgsz", 0)) <= 0:
        raise ValueError(f"spec.imgsz 必须为正整数，实际 {spec.get('imgsz')!r}")
    if int(spec.get("batch", 0)) <= 0:
        raise ValueError(f"spec.batch 必须为正整数，实际 {spec.get('batch')!r}")

    kwargs: Dict[str, Any] = dict(SHARED_TRAIN_ARGS)
    # 关键：project 必须传**绝对路径**。Ultralytics 对相对 project 会再拼一次
    # ``runs/<task>`` 前缀，导致产物落到 ``runs/segment/runs/segment/...``。
    project_path = Path(project)
    if not project_path.is_absolute():
        project_path = (PROJECT_ROOT / project_path)
    kwargs.update(
        {
            "data": data,
            "epochs": int(spec.get("epochs", 60)),
            "imgsz": int(spec["imgsz"]),
            "batch": int(spec["batch"]),
            "device": device,
            "seed": int(seed),
            "project": str(project_path),
            "name": str(spec.get("name") or spec.get("arm") or "arm"),
        }
    )
    # 刻意不把 ``model`` 放进训练参数：模型已由 ``YOLO(base_weights)`` 构造，
    # 再传 ``model=`` 会被 Ultralytics 当成 overrides 污染 trainer 配置。
    return kwargs


# --------------------------------------------------------------------------- #
# 指标解析（离线可测）
# --------------------------------------------------------------------------- #
_METRIC_KEYS: Dict[str, Tuple[str, ...]] = {
    "box_precision": ("metrics/precision(B)", "box_precision", "precision"),
    "box_recall": ("metrics/recall(B)", "box_recall"),
    "box_map50": ("metrics/mAP50(B)", "box_map50"),
    "box_map50_95": ("metrics/mAP50-95(B)", "box_map50-95", "box_map50_95"),
    "mask_precision": ("metrics/precision(M)", "mask_precision"),
    "mask_recall": ("metrics/recall(M)", "mask_recall", "recall"),
    "mask_map50": ("metrics/mAP50(M)", "mask_map50"),
    "mask_map50_95": ("metrics/mAP50-95(M)", "mask_map50-95", "mask_map50_95"),
}


def normalize_val_metrics(raw: Mapping[str, Any]) -> Dict[str, float]:
    """把 Ultralytics ``results_dict`` 归一化为固定字段（纯函数）。

    缺失字段记为 0.0 而非抛异常：单组实验失败不应拖垮整份对比报告。
    """
    out: Dict[str, float] = {}
    for field, aliases in _METRIC_KEYS.items():
        value: Optional[float] = None
        for alias in aliases:
            if alias in raw:
                try:
                    value = float(raw[alias])
                except (TypeError, ValueError):
                    value = None
                if value is not None:
                    break
        out[field] = round(float(value), 6) if value is not None else 0.0
    return out


def composite_score(metrics: Mapping[str, Any]) -> float:
    """综合评分：Mask mAP50 占 60%，Mask Recall 占 40%（纯函数）。

    选这两项的理由：Mask mAP50 同时反映「有没有检出」与「轮廓准不准」，
    是分割主指标；Mask Recall 直接决定下游会不会漏果导致产量低估。
    Mask mAP50-95 对 88.6% 小目标过于严苛（IoU 0.9 几乎不可能命中），
    只作为参考列记录，不参与选优。
    """
    return 0.6 * float(metrics.get("mask_map50", 0.0)) + 0.4 * float(
        metrics.get("mask_recall", 0.0)
    )


def select_best_arm(arms: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """按综合评分选出最优实验组（纯函数，返回带 ``selection_reason`` 的副本）。

    依次比较：综合评分 -> Mask mAP50 -> 单帧延迟（越小越好）。
    无有效实验组（全部训练失败）时返回 ``None``。
    """
    valid = [a for a in arms if a.get("status") == "ok" and a.get("metrics")]
    if not valid:
        return None
    ranked = sorted(
        valid,
        key=lambda a: (
            -composite_score(a["metrics"]),
            -float(a["metrics"].get("mask_map50", 0.0)),
            float((a.get("latency") or {}).get("mean_ms", 1e9)),
        ),
    )
    best = dict(ranked[0])
    best["selection_reason"] = (
        f"综合评分 = 0.6*Mask mAP50({best['metrics']['mask_map50']:.4f}) "
        f"+ 0.4*Mask Recall({best['metrics']['mask_recall']:.4f}) "
        f"= {composite_score(best['metrics']):.4f}，在 {len(valid)} 组中最高"
    )
    return best


# --------------------------------------------------------------------------- #
# 延迟 / 显存测量
# --------------------------------------------------------------------------- #
def benchmark_latency(
    model: Any,
    frame: Any,
    imgsz: int,
    *,
    warmup: int = 5,
    runs: int = 20,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, float]:
    """测量单帧推理延迟（毫秒）。``model`` 只需具备 ``predict`` 方法。

    前 ``warmup`` 次不计入（含 CUDA kernel 自动调优 / 显存池首次分配），
    随后 ``runs`` 次取均值与 p50 / p95。注入假模型即可离线单测。
    """
    if not hasattr(model, "predict"):
        raise TypeError("model 必须提供 predict() 方法")
    for _ in range(max(0, int(warmup))):
        model.predict(
            source=[frame], imgsz=int(imgsz), conf=conf, iou=iou,
            retina_masks=True, verbose=False,
        )
    samples: List[float] = []
    for _ in range(max(1, int(runs))):
        started = time.perf_counter()
        model.predict(
            source=[frame], imgsz=int(imgsz), conf=conf, iou=iou,
            retina_masks=True, verbose=False,
        )
        samples.append((time.perf_counter() - started) * 1000.0)
    samples.sort()
    count = len(samples)
    return {
        "mean_ms": round(sum(samples) / count, 3),
        "p50_ms": round(samples[count // 2], 3),
        "p95_ms": round(samples[min(count - 1, int(round(0.95 * (count - 1))))], 3),
        "runs": count,
        "fps": round(1000.0 / (sum(samples) / count), 2),
    }


def _cuda_reset_peak() -> None:
    """重置 CUDA 峰值显存统计（无 CUDA 时静默跳过）。"""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # pragma: no cover - 环境无 torch / CUDA
        pass


def _cuda_peak_gb() -> float:
    """读取当前进程 CUDA 峰值显存占用（GB，保留 3 位）；不可用时返回 0.0。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        return round(float(torch.cuda.max_memory_reserved()) / (1024 ** 3), 3)
    except Exception:  # pragma: no cover
        return 0.0


# --------------------------------------------------------------------------- #
# 报告渲染
# --------------------------------------------------------------------------- #
def format_ablation_table(arms: Sequence[Mapping[str, Any]]) -> str:
    """把对比结果渲染为 Markdown 表格（纯函数，供终端与方案书复用）。"""
    header = (
        "| 实验组 | imgsz | batch | Box mAP50 | Mask mAP50 | Mask mAP50-95 "
        "| Precision | Recall | 延迟 (ms) | 显存峰值 (GB) | 训练耗时 (s) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for arm in arms:
        metrics = arm.get("metrics") or {}
        latency = arm.get("latency") or {}
        if arm.get("status") != "ok":
            lines.append(
                f"| {arm.get('arm')} | {arm.get('imgsz')} | {arm.get('batch')} "
                f"| 训练失败 | | | | | | | {arm.get('error', '')[:40]} |"
            )
            continue
        lines.append(
            "| {arm} | {imgsz} | {batch} | {b50:.3f} | {m50:.3f} | {m5095:.3f} "
            "| {mp:.3f} | {mr:.3f} | {lat:.1f} | {mem} | {sec:.0f} |".format(
                arm=arm.get("arm"),
                imgsz=arm.get("imgsz"),
                batch=arm.get("batch"),
                b50=float(metrics.get("box_map50", 0.0)),
                m50=float(metrics.get("mask_map50", 0.0)),
                m5095=float(metrics.get("mask_map50_95", 0.0)),
                mp=float(metrics.get("mask_precision", 0.0)),
                mr=float(metrics.get("mask_recall", 0.0)),
                lat=float(latency.get("mean_ms", 0.0)),
                mem=_format_memory(arm.get("peak_memory_gb")),
                sec=float(arm.get("total_train_seconds") or arm.get("train_seconds", 0.0)),
            )
        )
    return "\n".join(lines)


def _format_memory(value: Any) -> str:
    """显存峰值格式化：``None``（复用产物未测）显示为 ``—`` 而不是 ``0.00``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{float(value):.2f}"


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def _resolve(path_like: str) -> Path:
    """相对路径优先按 cwd 解析，找不到时回退项目根目录。"""
    path = Path(path_like)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


# --------------------------------------------------------------------------- #
# 断点续训支持（纯文件操作，可离线单测）
# --------------------------------------------------------------------------- #
def count_completed_epochs(results_csv: Any) -> int:
    """统计 ``results.csv`` 中已完成的 epoch 数（0 表示没有可用产物）。

    Ultralytics 的 ``results.csv`` 只在**一轮结束后**追加一行，因此行数 - 1
    （表头）就是真正训练完的轮数；中断发生在第 N 轮中间时，这里只认 N-1。
    """
    path = Path(results_csv)
    try:
        lines = [
            line for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        ]
    except OSError:
        return 0
    return max(0, len(lines) - 1)


def last_epoch_seconds(results_csv: Any) -> float:
    """读取 ``results.csv`` 最后一行的累计训练时长（秒），失败返回 0.0。"""
    import csv as _csv

    path = Path(results_csv)
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            rows = list(_csv.DictReader(fh))
    except OSError:
        return 0.0
    for row in reversed(rows):
        for key, value in row.items():
            if str(key).strip() == "time":
                try:
                    return round(float(value), 1)
                except (TypeError, ValueError):
                    return 0.0
    return 0.0


def find_existing_run(
    roots: Sequence[Any], name: str, *, weight: str = "last.pt"
) -> Optional[Path]:
    """在若干根目录下查找已有训练产物目录（含 ``weights/<weight>`` 的目录）。

    同时兼容两种落盘位置：``<root>/<name>`` 与 ``<root>/**/<name>``
    （Step 8 早期版本的相对 ``project`` 被 Ultralytics 二次加了 ``runs/segment``
    前缀，产物落在 ``runs/segment/runs/segment/...``，这里一并兜住）。
    多个候选时取 ``<weight>`` 修改时间最新的一个。
    """
    hits: Dict[str, Path] = {}
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
        direct = base / name
        if (direct / "weights" / weight).is_file():
            hits[str(direct.resolve())] = direct
        try:
            matches = list(base.glob(f"**/{name}"))
        except OSError:  # pragma: no cover - 权限异常时降级
            matches = []
        for cand in matches:
            if (cand / "weights" / weight).is_file():
                hits[str(cand.resolve())] = cand
    if not hits:
        return None
    return max(hits.values(), key=lambda p: (p / "weights" / weight).stat().st_mtime)


def _resume_roots(project: Any) -> List[Path]:
    """续训查找根目录：显式 ``project`` + 项目 ``runs/`` + 项目内 ``project``。"""
    roots: List[Path] = []
    for candidate in (Path(project), PROJECT_ROOT / Path(project), PROJECT_ROOT / "runs"):
        if candidate not in roots:
            roots.append(candidate)
    return roots


def run_arm(
    spec: Mapping[str, Any],
    *,
    data: str,
    base_weights: str,
    project: str,
    device: Any,
    seed: int,
    bench_frame_path: Optional[str] = None,
    bench_runs: int = 20,
    resume: bool = False,
) -> Dict[str, Any]:
    """训练并评测单个实验组，返回完整结果字典（失败时 ``status='error'``）。

    ``resume=True`` 时先查找已存在的训练目录：

    - 已跑满 ``epochs`` 轮 -> **跳过训练**，直接用现有 ``best.pt`` 补验证与延迟；
    - 只跑了一部分 -> 从 ``weights/last.pt`` 续训到满轮数（超参由 checkpoint 恢复）。

    这样「A0 已跑满、A1 被中断」的场景可以一条命令补齐，且不会重训 A0。
    """
    from ultralytics import YOLO  # 延迟导入：dry-run / 单测不加载

    kwargs = build_arm_kwargs(
        spec, data=data, project=project, base_weights=base_weights,
        device=device, seed=seed,
    )
    result: Dict[str, Any] = {
        "arm": spec["arm"],
        "name": spec["name"],
        "imgsz": int(spec["imgsz"]),
        "batch": int(spec["batch"]),
        "epochs": int(spec["epochs"]),
        "role": spec.get("role"),
        "description": spec.get("description"),
        "train_args_snapshot": {
            key: value for key, value in kwargs.items() if key != "model"
        },
        "resumed": False,
        "reused_run": False,
        "epochs_completed_before": 0,
        "status": "error",
        "error": None,
    }

    # --- 续训前先定位已有产物 ---
    save_dir: Optional[Path] = None
    resume_from: Optional[Path] = None
    reused = False
    if resume:
        found = find_existing_run(_resume_roots(project), str(spec["name"]))
        if found is not None:
            done = count_completed_epochs(found / "results.csv")
            result["epochs_completed_before"] = done
            result["run_dir"] = str(found)
            if done >= int(spec["epochs"]):
                save_dir, reused = found, True
            elif (found / "weights" / "last.pt").is_file():
                save_dir, resume_from = found, found / "weights" / "last.pt"

    _cuda_reset_peak()
    started = time.perf_counter()
    try:
        if reused:
            # 训练已跑满：不重训，训练耗时取 results.csv 的累计值
            result["train_seconds"] = last_epoch_seconds(save_dir / "results.csv")
            # 复用产物时本进程没有训练，显存峰值**无法测得**，记 None 而不是 0.0，
            # 避免报告里出现「0 GB 显存」这种明显不实的数字。
            result["peak_memory_gb"] = None
            result["peak_memory_note"] = "复用既有产物，本进程未训练；峰值需用单轮探针另行实测"
            print(f"[Step8] {spec['arm']} 已有满轮数产物，跳过训练：{save_dir}")
        else:
            if resume_from is not None:
                result["resumed"] = True
                # Ultralytics 续训时会把 results.csv 的 time 列从 0 重新计时，
                # 这里先记下中断前的累计耗时，训练结束后在 total_train_seconds 里合并。
                result["prior_train_seconds"] = last_epoch_seconds(
                    resume_from.parent.parent / "results.csv"
                )
                print(f"[Step8] {spec['arm']} 从第 {result['epochs_completed_before']} 轮续训："
                      f"{resume_from}")
                model = YOLO(str(resume_from))
                # 只覆盖显存/并行相关项，其余超参（imgsz / batch / epochs / 增强）
                # 一律由 checkpoint 中的 train_args 恢复，避免续训变成「换配置重训」。
                model.train(resume=str(resume_from), device=device, workers=2, plots=False)
            else:
                model = YOLO(str(base_weights))
                model.train(**kwargs)
            save_dir = Path(
                getattr(model.trainer, "save_dir", Path(project) / spec["name"])
            )
            result["train_seconds"] = round(time.perf_counter() - started, 1)
            if result.get("resumed"):
                result["total_train_seconds"] = round(
                    float(result.get("prior_train_seconds") or 0.0)
                    + float(result["train_seconds"]),
                    1,
                )
            result["peak_memory_gb"] = _cuda_peak_gb()
            result["run_dir"] = str(save_dir)

        best = save_dir / "weights" / "best.pt"
        if not best.is_file():
            last = save_dir / "weights" / "last.pt"
            best = last if last.is_file() else best
        result["best_weights"] = str(best)
        if not best.is_file():
            raise FileNotFoundError(f"训练完成但未找到权重：{save_dir / 'weights'}")

        # --- 统一验证：固定 val 集 / retina_masks，确保两组同口径 ---
        val_model = YOLO(str(best))
        val_results = val_model.val(
            data=str(data),
            imgsz=int(spec["imgsz"]),
            batch=max(1, int(spec["batch"])),
            retina_masks=True,
            device=device,
            conf=0.001,          # 与 Ultralytics 默认一致，保证 mAP 可比
            iou=0.6,
            plots=False,
            verbose=False,
        )
        raw = dict(getattr(val_results, "results_dict", {}) or {})
        result["metrics"] = normalize_val_metrics(raw)
        result["metrics_raw"] = {k: (round(float(v), 6) if isinstance(v, (int, float)) else v)
                                 for k, v in raw.items() if isinstance(k, str)}

        # --- 单帧延迟（同一张真实 val 图，各自 imgsz）---
        frame = _load_bench_frame(bench_frame_path)
        if frame is not None:
            result["latency"] = benchmark_latency(
                val_model, frame, int(spec["imgsz"]), warmup=5, runs=bench_runs
            )
            result["latency"]["frame_shape"] = list(frame.shape[:2])
        result["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - 单组失败不阻断整份报告
        result["train_seconds"] = round(time.perf_counter() - started, 1)
        result["peak_memory_gb"] = _cuda_peak_gb()
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _load_bench_frame(path: Optional[str]) -> Optional[Any]:
    """读取用于延迟测量的真实帧；失败返回 None（不阻断实验）。"""
    if not path:
        return None
    from src.video_io import read_image

    try:
        return read_image(path)
    except Exception:  # pragma: no cover - 文件缺失时降级
        return None


def _pick_default_bench_frame(data_yaml: str) -> Optional[str]:
    """从数据集 val 划分里挑第一张图作为延迟基准帧。"""
    try:
        cfg = load_pipeline_config(data_yaml) if data_yaml.endswith(".yaml") else {}
    except Exception:
        cfg = {}
    root = Path(str(cfg.get("path") or Path(data_yaml).parent))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    val_dir = root / str(cfg.get("val") or "images/val")
    if not val_dir.is_dir():
        return None
    for candidate in sorted(val_dir.glob("*.png")) + sorted(val_dir.glob("*.jpg")):
        return str(candidate)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="分支 1 真数据小目标分割消融：A0(640) vs A1(960)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default=None, help="单类数据集 data.yaml")
    parser.add_argument("--epochs", type=int, default=60, help="每组训练轮数")
    parser.add_argument("--arms", default="A0,A1", help="要跑的实验组，逗号分隔")
    parser.add_argument("--base-weights", default=DEFAULT_BASE_WEIGHTS,
                        help="预训练起点（本地文件，不自动下载）")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="训练产物根目录")
    parser.add_argument("--device", default="0", help="训练设备：0 / cpu")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="对比结果 JSON 路径")
    parser.add_argument("--best-weights", default=DEFAULT_BEST_WEIGHTS,
                        help="最优权重复制目标路径")
    parser.add_argument("--bench-frame", default=None,
                        help="延迟测量用真实帧；默认自动取 val 首图")
    parser.add_argument("--bench-runs", type=int, default=20, help="延迟测量重复次数")
    parser.add_argument("--no-copy", action="store_true", help="不复制最优权重")
    parser.add_argument("--resume", action="store_true",
                        help="续训：已跑满的实验组复用现有权重只补验证，跑了一部分的从 last.pt 续训")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印两组训练参数，不加载模型、不启动训练")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """脚本主入口。"""
    args = build_parser().parse_args(argv)

    data = str(_resolve(args.data or DEFAULT_DATA))
    specs = build_arm_specs(args.epochs, names=str(args.arms).split(","))
    device: Any = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    if args.dry_run:
        payload = {
            "data": data,
            "arms": [
                {
                    "arm": spec["arm"],
                    "name": spec["name"],
                    "imgsz": spec["imgsz"],
                    "batch": spec["batch"],
                    "epochs": spec["epochs"],
                    "train_kwargs": build_arm_kwargs(
                        spec, data=data, project=args.project,
                        base_weights=args.base_weights, device=device, seed=args.seed,
                    ),
                }
                for spec in specs
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    base = _resolve(args.base_weights)
    if not base.is_file():
        raise SystemExit(
            f"预训练权重不存在：{base}\n请先运行 `py -3.10 scripts/setup_environment.py` 下载。"
        )
    if not Path(data).is_file():
        raise SystemExit(f"数据集配置不存在：{data}")

    bench_frame = args.bench_frame or _pick_default_bench_frame(data)
    print(f"[Step8] 数据={data}")
    print(f"[Step8] 基准帧={bench_frame}")
    print(f"[Step8] 实验组={[s['arm'] for s in specs]}，每组 {args.epochs} 轮"
          f"{'（续训模式）' if args.resume else ''}")

    results: List[Dict[str, Any]] = []
    for spec in specs:
        print(f"\n===== 开始 {spec['arm']}（imgsz={spec['imgsz']}, "
              f"batch={spec['batch']}, epochs={spec['epochs']}）=====")
        outcome = run_arm(
            spec,
            data=data,
            base_weights=str(base),
            project=args.project,
            device=device,
            seed=args.seed,
            bench_frame_path=bench_frame,
            bench_runs=args.bench_runs,
            resume=bool(args.resume),
        )
        results.append(outcome)
        if outcome["status"] == "ok":
            metrics = outcome["metrics"]
            tag = ""
            if outcome.get("reused_run"):
                tag = "（复用已有满轮产物）"
            elif outcome.get("resumed"):
                tag = f"（自第 {outcome['epochs_completed_before']} 轮续训）"
            print(f"[Step8] {spec['arm']} 完成{tag}："
                  f"Box mAP50={metrics['box_map50']:.4f} "
                  f"Mask mAP50={metrics['mask_map50']:.4f} "
                  f"Recall={metrics['mask_recall']:.4f} "
                  f"延迟={outcome['latency']['mean_ms']:.1f}ms "
                  f"显存={_format_memory(outcome.get('peak_memory_gb'))}GB "
                  f"耗时={outcome['train_seconds']:.0f}s")
        else:
            print(f"[Step8] {spec['arm']} 失败：{outcome['error']}")

    best = select_best_arm(results)
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/run_seg_ablation.py",
        "dataset": {
            "data_yaml": data,
            "split": "136 train / 34 val（Step 7 去重后固定划分）",
            "note": "真实 Zenodo 6656332 温室草莓集，88.6% 实例面积占比 < 1%",
        },
        "protocol": {
            "control_variable": "imgsz（仅此一项变化；batch 为 8GB 显存的必要副作用）",
            "shared_train_args": {k: v for k, v in SHARED_TRAIN_ARGS.items()},
            "base_weights": str(base),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "val_protocol": "best.pt + retina_masks=True + conf=0.001 + iou=0.6",
            "resume_mode": bool(args.resume),
        },
        "arms": results,
        "selection": {
            "criterion": "0.6*Mask mAP50 + 0.4*Mask Recall（同分比较 Mask mAP50，再比较延迟）",
            "best_arm": best["arm"] if best else None,
            "best_metrics": best["metrics"] if best else None,
            "reason": best.get("selection_reason") if best else "无成功实验组",
            "best_weights_source": best.get("best_weights") if best else None,
        },
    }

    if best and not args.no_copy:
        target = Path(args.best_weights)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best["best_weights"], target)
        meta = {
            "schema_version": "1.0",
            "created_at": payload["generated_at"],
            "source_arm": best["arm"],
            "source_weights": best["best_weights"],
            "imgsz": best["imgsz"],
            "batch": best["batch"],
            "epochs": best["epochs"],
            "metrics": best["metrics"],
            "dataset": data,
            "note": "由 scripts/run_seg_ablation.py 自动选优复制；imgsz 必须与推理端一致",
        }
        target.with_suffix(".json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        payload["selection"]["copied_to"] = str(target)
        payload["selection"]["meta_json"] = str(target.with_suffix(".json"))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + format_ablation_table(results))
    print(f"\n[Step8] 对比结果已写入 {out_path}")
    if best:
        print(f"[Step8] 最优实验组 = {best['arm']}（{best['selection_reason']}）")
        if not args.no_copy:
            print(f"[Step8] 最优权重已复制到 {args.best_weights}")
    return 0 if best else 1


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # Windows 多进程 DataLoader 安全
    raise SystemExit(main())
