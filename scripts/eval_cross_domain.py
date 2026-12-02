"""跨域零样本评测：在一个数据集上训练的权重，直接评到另一个数据集。

用途
----
回答「两个数据集能否一起用」中的关键一步：先量出**不做任何适配时**的跨域落差。
落差大说明域差异真实存在，合并训练需要域平衡与分层评测；落差小则可直接混训。

用法
----
    py -3.10 scripts/eval_cross_domain.py \
        --weights weights/best_real_v2.pt \
        --data data/processed/strawdi_seg/data.yaml \
        --tag zenodo_ckpt_on_strawdi

    # 一次跑多组对照
    py -3.10 scripts/eval_cross_domain.py --matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METRIC_KEYS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
               "metrics/mAP50-95(B)", "metrics/precision(M)", "metrics/recall(M)",
               "metrics/mAP50(M)", "metrics/mAP50-95(M)")

# 默认对照矩阵：(权重, 数据集, 标签)
# 注意：现有两个权重都是在 Zenodo 6656332 上训练的，因此
# 「在 StrawDI 上训练」一侧暂无权重，矩阵先只覆盖 Zenodo->两侧。
DEFAULT_MATRIX = [
    ("weights/best_real_v2.pt", "data/processed/agnostic_seg/data.yaml", "v2_zenodo2zenodo"),
    ("weights/best_real_v2.pt", "data/processed/strawdi_seg/data.yaml", "v2_zenodo2strawdi"),
    ("weights/yolo11n-seg-strawberry.pt", "data/processed/agnostic_seg/data.yaml", "v1_zenodo2zenodo"),
    ("weights/yolo11n-seg-strawberry.pt", "data/processed/strawdi_seg/data.yaml", "v1_zenodo2strawdi"),
]


def evaluate(weights: str, data: str, tag: str, *, imgsz: int = 960,
             batch: int = 8, split: str = "val", out_dir: Path) -> Dict[str, float]:
    """在指定数据集上评测一个权重，返回关键指标。"""
    from ultralytics import YOLO

    model = YOLO(str(PROJECT_ROOT / weights if not Path(weights).is_absolute() else weights))
    result = model.val(
        data=str(PROJECT_ROOT / data if not Path(data).is_absolute() else data),
        imgsz=imgsz,
        split=split,
        batch=batch,
        verbose=False,
        project=str(out_dir),
        name=tag,
        exist_ok=True,
    )
    raw = result.results_dict
    return {key: round(float(raw[key]), 4) for key in METRIC_KEYS if key in raw}


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(description="跨域零样本评测")
    parser.add_argument("--weights", help="单组模式：权重路径")
    parser.add_argument("--data", help="单组模式：data.yaml 路径")
    parser.add_argument("--tag", default="cross_domain", help="单组模式：结果标签")
    parser.add_argument("--matrix", action="store_true", help="跑默认对照矩阵")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", default="outputs/eval_cross_domain.json")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    out_dir = PROJECT_ROOT / "outputs" / "_xdom"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = DEFAULT_MATRIX if args.matrix else [(args.weights, args.data, args.tag)]
    if any(not w or not d for w, d, _ in jobs):
        raise SystemExit("单组模式必须同时给 --weights 与 --data")

    report: Dict[str, Dict[str, float]] = {}
    for weights, data, tag in jobs:
        if not (PROJECT_ROOT / weights).is_file():
            print(f"[skip] 权重不存在：{weights}")
            continue
        metrics = evaluate(weights, data, tag, imgsz=args.imgsz,
                           batch=args.batch, split=args.split, out_dir=out_dir)
        report[tag] = {"weights": weights, "data": data, **metrics}
        print(f"[{tag}] " + " ".join(f"{k.split('/')[-1]}={v}" for k, v in metrics.items()))

    target = PROJECT_ROOT / args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果 -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
