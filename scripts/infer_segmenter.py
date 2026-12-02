"""单图 / 图片文件夹推理可视化（路线 A 分支 1）。

调用 ``YoloClassAgnosticSegmenter`` 完成类无关分割，并在图上绘制：
分割轮廓线、置信度、像素面积（px）与截断状态，结果保存到 ``outputs/``，
同时打印统计摘要。截断果用红色、完整果用绿色标注。

重要
----
本脚本不会自动下载权重；``--weights`` 必须是使用者自行准备的本地文件。
可视化结果通过 ``cv2.imencode + Path.write_bytes`` 写盘，规避 Windows 下
OpenCV 对中文路径 ``imwrite`` 失败的问题。

用法
----
    py -3.10 scripts/infer_segmenter.py --source data/samples/demo.jpg \
        --weights weights/yolo11n-seg.pt --output outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# 允许以 `py -3.10 scripts/infer_segmenter.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.segmenter import (  # noqa: E402
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.schemas import InstanceMask  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLOR_OK = (0, 200, 0)       # BGR 绿：完整果
COLOR_TRUNC = (0, 0, 220)    # BGR 红：截断果


def collect_images(source: Union[str, Path]) -> List[Path]:
    """收集单张图片或文件夹下的全部图片（按路径排序）。"""
    path = Path(source)
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    if path.is_dir():
        return sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    return []


def draw_overlay(image: np.ndarray, masks: Sequence[InstanceMask]) -> np.ndarray:
    """在图像副本上绘制轮廓、bbox 与文本标注，返回 BGR 画布。"""
    import cv2  # lazy import：仅可视化阶段需要

    canvas = np.asarray(image).copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]

    for idx, item in enumerate(masks, start=1):
        color = COLOR_TRUNC if item.is_truncated else COLOR_OK

        # 轮廓：优先使用可序列化的归一化 polygon，其次回退到运行时二值 mask
        if item.polygon:
            points = np.array(
                [[int(x * w), int(y * h)] for x, y in item.polygon], dtype=np.int32
            )
            cv2.polylines(canvas, [points], True, color, 2)
        elif item.mask is not None:
            binary = np.asarray(item.mask, dtype=np.uint8)
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, color, 2)

        x1, y1, x2, y2 = (int(v) for v in item.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label = f"#{idx} c={item.seg_conf:.2f} area={item.pixel_area:.0f}px"
        if item.is_truncated:
            label += " TRUNC"
        cv2.putText(
            canvas, label, (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
    return canvas


def summarize(records: Sequence[Tuple[Path, List[InstanceMask]]]) -> str:
    """生成推理统计摘要文本。"""
    total = sum(len(masks) for _, masks in records)
    area = sum(m.pixel_area for _, masks in records for m in masks)
    truncated = sum(1 for _, masks in records for m in masks if m.is_truncated)
    confs = [m.seg_conf for _, masks in records for m in masks]
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    lines = [
        "============ 分支 1 推理统计摘要 ============",
        f"图片数量        : {len(records)}",
        f"检出草莓实例    : {total}",
        f"截断 / 边缘残缺 : {truncated}",
        f"前景像素总面积  : {area:.0f} px",
        f"平均分割置信度  : {mean_conf:.3f}",
        "--- 逐图明细 ---",
    ]
    for path, masks in records:
        sub_area = sum(m.pixel_area for m in masks)
        sub_trunc = sum(1 for m in masks if m.is_truncated)
        lines.append(
            f"{path.name}: {len(masks)} 果, {sub_area:.0f} px, 截断 {sub_trunc}"
        )
    lines.append("==============================================")
    return "\n".join(lines)


def run_inference(
    source: Union[str, Path],
    output: Union[str, Path] = "outputs",
    *,
    segmenter: Optional[YoloClassAgnosticSegmenter] = None,
    weights: Optional[Union[str, Path]] = None,
    config_path: Union[str, Path] = "configs/pipeline.yaml",
) -> Dict[str, Any]:
    """对单图 / 文件夹执行推理、绘制并保存可视化结果。

    参数
    ----
    segmenter: 可选注入的分割器（便于离线测试）；未提供时按 ``weights`` 加载。
    """
    import cv2  # lazy import

    image_paths = collect_images(source)
    if not image_paths:
        raise FileNotFoundError(f"未在 {source} 找到可推理的图片")

    if segmenter is None:
        if weights is None or not Path(weights).is_file():
            raise SystemExit(
                f"权重文件不存在：{weights}。本脚本不自动下载权重，请先自行准备。"
            )
        segmenter = YoloClassAgnosticSegmenter(load_pipeline_config(config_path))
        segmenter.load_weights(weights)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Tuple[Path, List[InstanceMask]]] = []
    saved: List[Path] = []

    for image_path in image_paths:
        # 优先用 imdecode 读字节，规避 Windows 下 OpenCV 对中文路径 imread 失败
        try:
            image = cv2.imdecode(
                np.frombuffer(image_path.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
        except OSError:
            image = None
        if image is None:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        masks = segmenter.segment(image, frame_idx=0)
        canvas = draw_overlay(image, masks)
        ext = image_path.suffix if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
        ok, buffer = cv2.imencode(ext, canvas)
        if ok:
            target = out_dir / f"{image_path.stem}_vis{ext}"
            target.write_bytes(buffer.tobytes())
            saved.append(target)
        records.append((image_path, masks))

    return {"records": records, "saved": saved, "summary": summarize(records)}


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="分支 1 类无关分割推理与可视化")
    parser.add_argument("--source", required=True, help="单张图片或图片文件夹")
    parser.add_argument(
        "--weights", default="weights/yolo11n-seg-strawberry.pt",
        help="本地训练权重（不会自动下载）",
    )
    parser.add_argument("--output", default="outputs", help="可视化结果输出目录")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置路径")
    return parser


def main(argv: Optional[list] = None) -> None:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    result = run_inference(
        args.source,
        args.output,
        weights=args.weights,
        config_path=args.config,
    )
    print(result["summary"])
    print(f"可视化结果已保存 {len(result['saved'])} 张 -> {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
