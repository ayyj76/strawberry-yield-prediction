"""训练脚本：类无关草莓实例分割（路线 A 分支 1）。

针对 RTX 4060 Ti Laptop（8GB 显存）与 Windows 多进程做了安全封装：
``amp=True`` / ``workers=2`` / ``batch=8`` / ``imgsz=640``，入口使用
``if __name__ == "__main__"`` 与 ``multiprocessing.freeze_support()``。

重要
----
本脚本**不自行联网**：``--weights`` 指向的本地文件由
``scripts/setup_environment.py`` 自动下载（Step 7 起支持），文件不存在时直接
退出并提示，避免训练中途才暴露缺权重。

用法
----
    py -3.10 scripts/train_segmenter.py --data data/processed/agnostic_seg/data.yaml \
        --epochs 100 --weights weights/yolo11n-seg.pt --name exp001
    py -3.10 scripts/train_segmenter.py --dry-run     # 仅打印参数，不加载权重
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# 允许以 `py -3.10 scripts/train_segmenter.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.segmenter import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="训练类无关草莓实例分割模型（分支 1，8GB 显存安全参数）"
    )
    parser.add_argument(
        "--data", default=None,
        help="单类数据集 data.yaml；默认取 pipeline.yaml 的 train.data",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="训练轮数；默认取 pipeline.yaml 的 train.epochs",
    )
    parser.add_argument(
        "--weights", default="weights/yolo11n-seg.pt",
        help="本地预训练权重路径（Step 7 由 setup_environment.py 自动下载到 weights/）",
    )
    parser.add_argument(
        "--name", default=None,
        help="实验名称；默认取 pipeline.yaml 的 train.name",
    )
    parser.add_argument(
        "--config", default="configs/pipeline.yaml", help="全局配置文件路径",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只打印训练参数，不实例化模型、不加载权重、不启动训练",
    )
    return parser


def build_train_kwargs(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """合并全局配置与 CLI 覆盖，生成传给 ``YOLO.train()`` 的参数字典。

    纯函数，不导入 ultralytics、不接触权重文件，可离线单元测试。
    """
    runtime = config.get("runtime") or {}
    train_cfg = config.get("train") or {}
    io_paths = (config.get("io") or {}).get("paths") or {}
    default_data = str(
        Path(io_paths.get("agnostic_dataset", "data/processed/agnostic_seg")) / "data.yaml"
    )

    return {
        "data": args.data or train_cfg.get("data") or default_data,
        "epochs": int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 100)),
        "batch": int(train_cfg.get("batch", runtime.get("batch", 8))),
        "imgsz": int(train_cfg.get("imgsz", runtime.get("imgsz", 640))),
        "workers": int(train_cfg.get("workers", 2)),   # Windows DataLoader 安全值
        "amp": bool(train_cfg.get("amp", True)),        # 混合精度，降低 8GB 显存压力
        "device": runtime.get("device", 0),
        "patience": int(train_cfg.get("patience", 20)),
        "seed": int(runtime.get("seed", 42)),
        "name": args.name or train_cfg.get("name", "strawberry_agnostic_seg"),
        "retina_masks": True,                           # 验证阶段同样使用高分辨率掩码
        "exist_ok": True,
        "verbose": True,
    }


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    train_kwargs = build_train_kwargs(config, args)

    if args.dry_run:
        payload = {"weights": args.weights, **train_kwargs}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload

    weight_path = Path(args.weights)
    if not weight_path.is_file():
        raise SystemExit(
            f"权重文件不存在：{weight_path}\n"
            "请先运行 `py -3.10 scripts/setup_environment.py` 自动下载 yolo11n-seg.pt，"
            "或通过 --weights 指定本地文件路径。\n"
            "注意：本训练脚本自身不联网，不会隐式触发 Ultralytics 下载。"
        )
    try:
        from ultralytics import YOLO  # lazy import：未训练时无需加载
    except ImportError as exc:
        raise SystemExit(
            "未安装 ultralytics：`py -3.10 -m pip install ultralytics`"
        ) from exc

    model = YOLO(str(weight_path))
    model.train(**train_kwargs)
    return train_kwargs


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # Windows 多进程 / 打包安全
    main()
