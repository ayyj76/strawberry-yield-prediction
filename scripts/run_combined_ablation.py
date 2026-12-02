"""三臂对照：单域训练 vs 混合训练，判断两个数据集能否一起用。

实验设计
--------
同一协议（同底权重、同 imgsz / batch / epochs / seed）下训练三臂：

============  ==============================  ==========================
臂            训练集                           验证集
============  ==============================  ==========================
``zenodo``    agnostic_seg（170 图）            zenodo val / strawdi val
``strawdi``   strawdi_seg（3100 图）            zenodo val / strawdi val
``combined``  combined_seg（3100+170 图）       zenodo val / strawdi val
============  ==============================  ==========================

判据
----
* **能否一起用**：``combined`` 在两侧 val 上都不低于对应单域臂的 `max - 容差`
  （容差默认 1.5 pt mask mAP50）→ 说明混训没有明显牺牲任一域；
* **混训是否划算**：``combined`` 相对单域臂的平均 mAP50 提升量。

用法
----
    py -3.10 scripts/run_combined_ablation.py --epochs 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BASE_WEIGHTS = "weights/yolo11n-seg.pt"
DEFAULT_PROJECT = "runs/segment/combined_ablation"
DEFAULT_OUTPUT = "outputs/combined_ablation.json"

# 臂定义：名称 -> (训练用 data.yaml, 说明)
ARMS: Dict[str, Dict[str, str]] = {
    "zenodo": {
        "data": "data/processed/agnostic_seg/data.yaml",
        "note": "仅 Zenodo 6656332（温室高架远景）",
    },
    "strawdi": {
        "data": "data/processed/strawdi_seg/data.yaml",
        "note": "仅 StrawDI_Db1（裸土地膜俯拍近景）",
    },
    "combined": {
        "data": "data/processed/combined_seg/data.yaml",
        "note": "两者混合（硬链接）",
    },
}

# 评测目标：名称 -> data.yaml（各自独立 val，保证口径可比）
EVAL_TARGETS: Dict[str, str] = {
    "zenodo_val": "data/processed/agnostic_seg/data.yaml",
    "strawdi_val": "data/processed/strawdi_seg/data.yaml",
}

METRIC_KEYS = ("metrics/precision(M)", "metrics/recall(M)",
               "metrics/mAP50(M)", "metrics/mAP50-95(M)")


def _resolve(path_like: str) -> Path:
    """相对路径按仓库根解析。"""
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path


def count_train_images(data_yaml: str) -> int:
    """统计 data.yaml 指向的训练集图片数。"""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset(str(_resolve(data_yaml)))
    train_dir = Path(info["train"])
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if train_dir.is_dir():
        return sum(1 for p in train_dir.iterdir() if p.suffix.lower() in exts)
    return 0


def train_arm(
    arm: str,
    spec: Dict[str, str],
    *,
    epochs: int,
    imgsz: int,
    batch: int,
    seed: int,
    device: str,
    base_weights: str,
    project: Path,
) -> Dict[str, Any]:
    """训练一个臂，返回产物路径与训练耗时。"""
    from ultralytics import YOLO

    started = time.perf_counter()
    model = YOLO(str(_resolve(base_weights)))
    model.train(
        data=str(_resolve(spec["data"])),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=2,
        amp=True,
        device=device,
        seed=seed,
        patience=epochs,          # 关闭早停，保证各臂训练轮数一致
        name=arm,
        project=str(project),
        exist_ok=True,
        retina_masks=True,
    )
    elapsed = time.perf_counter() - started
    best = project / arm / "weights" / "best.pt"
    return {
        "arm": arm,
        "note": spec["note"],
        "data_yaml": spec["data"],
        "train_images": count_train_images(spec["data"]),
        "train_seconds": round(elapsed, 1),
        "best_weights": str(best),
        "exists": best.is_file(),
    }


def eval_weights(weights: Path, data_yaml: str, tag: str, *,
                 imgsz: int, batch: int, out_dir: Path) -> Dict[str, float]:
    """在指定数据集上评测，返回掩码指标。"""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    result = model.val(
        data=str(_resolve(data_yaml)),
        imgsz=imgsz,
        batch=batch,
        split="val",
        verbose=False,
        project=str(out_dir),
        name=tag,
        exist_ok=True,
    )
    raw = result.results_dict
    return {key: round(float(raw[key]), 4) for key in METRIC_KEYS if key in raw}


def render_table(results: Dict[str, Dict[str, Any]], tolerance_pt: float) -> str:
    """渲染可读的结论表。"""
    lines = ["", "================ 三臂对照（掩码指标 · val）================"]
    header = f"{'臂':<10}{'训练图':>7}" + "".join(f"{t:>26}" for t in EVAL_TARGETS)
    lines.append(header)
    lines.append("-" * len(header))
    for arm, record in results.items():
        row = f"{arm:<10}{record.get('train_images', 0):>7}"
        for target in EVAL_TARGETS:
            metrics = record.get("eval", {}).get(target) or {}
            cell = f"{metrics.get('metrics/mAP50(M)', 0):.4f}/{metrics.get('metrics/recall(M)', 0):.4f}"
            row += f"{cell:>26}"
        lines.append(row)
    lines.append("-" * len(header))
    lines.append("单元格 = mask mAP50 / mask Recall")

    if "combined" in results:
        lines.append("")
        lines.append(f"容差 ±{tolerance_pt:.1f} pt 判据：")
        for target in EVAL_TARGETS:
            own = "zenodo" if target.startswith("zenodo") else "strawdi"
            if own not in results:
                continue
            single = results[own].get("eval", {}).get(target, {}).get("metrics/mAP50(M)")
            mixed = results["combined"].get("eval", {}).get(target, {}).get("metrics/mAP50(M)")
            if single is None or mixed is None:
                continue
            delta = (mixed - single) * 100
            verdict = "达标" if delta >= -tolerance_pt else "退化超容差"
            lines.append(f"  {target:<14} 单域 {single:.4f} -> 混训 {mixed:.4f} "
                         f"({delta:+.2f} pt)  {verdict}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(description="单域 vs 混合数据集三臂对照")
    parser.add_argument("--arms", default="zenodo,strawdi,combined", help="要跑的臂，逗号分隔")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-weights", default=DEFAULT_BASE_WEIGHTS)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tolerance-pt", type=float, default=1.5,
                        help="判定「未退化」允许的 mAP50 跌幅（百分点）")
    parser.add_argument("--eval-only", action="store_true", help="跳过训练，只重跑评测")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    project = _resolve(args.project)
    output_path = _resolve(args.output)
    eval_dir = project / "_eval"

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in selected if a not in ARMS]
    if unknown:
        raise SystemExit(f"未知的臂：{unknown}，可选 {sorted(ARMS)}")

    results: Dict[str, Dict[str, Any]] = {}
    if output_path.is_file():
        try:
            results = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results = {}

    for arm in selected:
        spec = ARMS[arm]
        record = results.get(arm, {})
        best = project / arm / "weights" / "best.pt"
        if args.eval_only and not best.is_file():
            print(f"[{arm}] 缺少权重，跳过：{best}")
            continue
        if not args.eval_only and not (best.is_file() and record.get("train_seconds")):
            print(f"\n===== 训练 {arm}：{spec['note']} =====")
            record = train_arm(
                arm, spec,
                epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=args.seed, device=args.device,
                base_weights=args.base_weights, project=project,
            )
            results[arm] = record
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            print(f"[{arm}] 已有权重与训练记录，跳过训练")

        best = project / arm / "weights" / "best.pt"
        if not best.is_file():
            print(f"[{arm}] 无 best.pt，无法评测")
            continue
        record.setdefault("eval", {})
        for target, data_yaml in EVAL_TARGETS.items():
            print(f"[{arm}] 评测 -> {target}")
            record["eval"][target] = eval_weights(
                best, data_yaml, f"{arm}_on_{target}",
                imgsz=args.imgsz, batch=args.batch, out_dir=eval_dir,
            )
        results[arm] = record
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(render_table(results, args.tolerance_pt))
    print(f"\n结果 -> {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
