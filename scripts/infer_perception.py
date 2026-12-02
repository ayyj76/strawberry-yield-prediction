"""单帧联合感知推理与可视化（路线 A 上游完整闭环，Step 3）。

串联 **分支 1 类无关分割 -> 分支 2 抗反光成熟度判别 + 单帧几何遮挡初估**，
按成熟度三档用绿 / 橙 / 红绘制掩码轮廓，并标注 ``stage / score / px / occ``。
结果保存到 ``outputs/``：可视化图片 + ``perception_summary.json`` 摘要。

重要
----
* 本脚本**不会自动下载权重**；``--weights`` 必须是使用者自行准备的本地文件
  （离线测试可注入 ``segmenter=`` 或 ``perceptor=`` Mock，完全不碰权重）。
* 读写图片一律走 ``cv2.imdecode / cv2.imencode + Path.read_bytes / write_bytes``，
  规避 Windows 下 OpenCV 对中文路径 ``imread / imwrite`` 失败的问题。
* 本步骤**不做**跨帧追踪、去重、估重或产量预测；单帧结果即终点。

用法
----
    py -3.10 scripts/infer_perception.py --source data/samples/demo.jpg \
        --weights weights/yolo11n-seg-strawberry.pt --output outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# 允许以 `py -3.10 scripts/infer_perception.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.infer_segmenter import collect_images  # noqa: E402
from src.perception.perceptor import SingleFramePerceptor  # noqa: E402
from src.perception.segmenter import load_pipeline_config  # noqa: E402
from src.schemas import FrameDetection, InstanceMask, RipenessStage  # noqa: E402

# BGR 三档配色（青 / 转色 / 成熟）
STAGE_COLORS: Dict[RipenessStage, Tuple[int, int, int]] = {
    RipenessStage.GREEN: (0, 180, 0),
    RipenessStage.TURNING: (0, 165, 255),
    RipenessStage.RIPE: (0, 0, 220),
}


def read_image(path: Union[str, Path]) -> Optional[np.ndarray]:
    """以字节流解码图片，兼容 Windows 中文路径；失败时回退到 imread。"""
    import cv2  # lazy import

    source = Path(path)
    try:
        image = cv2.imdecode(
            np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except OSError:
        image = None
    if image is None:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    return image


def write_image(path: Union[str, Path], image: np.ndarray, suffix: str = ".jpg") -> bool:
    """以 imencode + write_bytes 写盘，兼容 Windows 中文路径。"""
    import cv2  # lazy import

    ext = suffix if suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        return False
    Path(path).write_bytes(buffer.tobytes())
    return True


def contour_points(item: InstanceMask, h: int, w: int) -> Optional[np.ndarray]:
    """从持久化 polygon 或运行时 mask 取得可绘制的轮廓点。"""
    import cv2  # lazy import

    if item.polygon:
        return np.array(
            [[int(x * w), int(y * h)] for x, y in item.polygon], dtype=np.int32
        )
    if item.mask is not None:
        binary = np.asarray(item.mask, dtype=np.uint8)
        if binary.shape[:2] != (h, w):
            binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return max(contours, key=cv2.contourArea) if contours else None
    return None


def draw_perception_overlay(
    image: np.ndarray,
    detections: Sequence[FrameDetection],
    masks: Sequence[InstanceMask],
) -> np.ndarray:
    """在图像副本上按成熟度配色绘制轮廓、bbox 与 ``stage/score/px/occ`` 标注。"""
    import cv2  # lazy import

    canvas = np.asarray(image).copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]

    for idx, det in enumerate(detections, start=1):
        color = STAGE_COLORS.get(det.ripeness_stage, (255, 255, 255))
        mask = masks[idx - 1] if idx - 1 < len(masks) else None
        if mask is not None:
            points = contour_points(mask, h, w)
            if points is not None:
                cv2.polylines(canvas, [points], True, color, 2)

        x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label = (
            f"#{idx} {det.ripeness_stage.value} s={det.ripeness_score:.2f} "
            f"{det.pixel_area:.0f}px occ={det.occlusion_ratio:.2f}"
        )
        if det.is_truncated:
            label += " TRUNC"
        cv2.putText(
            canvas, label, (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
        )
    return canvas


def summarize_perception(
    records: Sequence[Tuple[Path, List[FrameDetection]]],
) -> Tuple[str, Dict[str, Any]]:
    """生成终端摘要文本与结构化统计字典。"""
    flat = [det for _, dets in records for det in dets]
    counts = {
        stage.value: sum(1 for d in flat if d.ripeness_stage is stage)
        for stage in RipenessStage
    }
    stats: Dict[str, Any] = {
        "image_count": len(records),
        "fruit_count": len(flat),
        "stage_counts": counts,
        "truncated_count": sum(1 for d in flat if d.is_truncated),
        "mean_ripeness_score": (
            round(sum(d.ripeness_score for d in flat) / len(flat), 4) if flat else 0.0
        ),
        "mean_occlusion_ratio": (
            round(sum(d.occlusion_ratio for d in flat) / len(flat), 4) if flat else 0.0
        ),
        "total_pixel_area": float(sum(d.pixel_area for d in flat)),
    }
    lines = [
        "============ 单帧联合感知统计摘要 ============",
        f"图片数量        : {stats['image_count']}",
        f"检出草莓实例    : {stats['fruit_count']}",
        f"青果 / 转色 / 熟: {counts['green']} / {counts['turning']} / {counts['ripe']}",
        f"截断 / 边缘残缺 : {stats['truncated_count']}",
        f"平均成熟度分数  : {stats['mean_ripeness_score']:.3f}",
        f"平均遮挡比例    : {stats['mean_occlusion_ratio']:.3f}",
        f"前景像素总面积  : {stats['total_pixel_area']:.0f} px",
        "--- 逐图明细 ---",
    ]
    for path, dets in records:
        sub = {
            stage.value: sum(1 for d in dets if d.ripeness_stage is stage)
            for stage in RipenessStage
        }
        lines.append(
            f"{path.name}: {len(dets)} 果 "
            f"(青{sub['green']}/转{sub['turning']}/熟{sub['ripe']})"
        )
    lines.append("==============================================")
    return "\n".join(lines), stats


def run_perception(
    source: Union[str, Path],
    output: Union[str, Path] = "outputs",
    *,
    perceptor: Optional[SingleFramePerceptor] = None,
    weights: Optional[Union[str, Path]] = None,
    config_path: Union[str, Path] = "configs/pipeline.yaml",
    frame_idx: int = 0,
) -> Dict[str, Any]:
    """对单图 / 文件夹执行单帧联合感知，保存可视化图片与 JSON 摘要。

    参数
    ----
    perceptor: 可选注入的感知器（便于离线 Mock 测试），提供时不加载任何权重。
    weights: 本地分割权重；未提供 / 不存在时直接拒绝，杜绝隐式下载。
    """
    image_paths = collect_images(source)
    if not image_paths:
        raise FileNotFoundError(f"未在 {source} 找到可推理的图片")

    if perceptor is None:
        if weights is None or not Path(weights).is_file():
            raise SystemExit(
                f"权重文件不存在：{weights}。本脚本不自动下载权重，请先自行准备。"
            )
        perceptor = SingleFramePerceptor.from_config(config_path, weights=weights)

    config = load_pipeline_config(config_path)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Tuple[Path, List[FrameDetection]]] = []
    saved: List[Path] = []
    image_payloads: List[Dict[str, Any]] = []

    for image_path in image_paths:
        image = read_image(image_path)
        if image is None:
            continue
        detections, masks = perceptor.perceive_with_masks(image, frame_idx)
        canvas = draw_perception_overlay(image, detections, masks)
        ext = image_path.suffix if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
        target = out_dir / f"{image_path.stem}_perception{ext}"
        if write_image(target, canvas, ext):
            saved.append(target)
        records.append((image_path, detections))
        image_payloads.append(
            {
                "image": image_path.name,
                "frame_idx": frame_idx,
                "detections": [det.to_dict() for det in detections],
            }
        )

    summary_text, stats = summarize_perception(records)
    report: Dict[str, Any] = {
        "pipeline_version": config.get("version"),
        "source": str(source),
        "images": image_payloads,
        "summary": stats,
    }
    json_path = out_dir / "perception_summary.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "records": records,
        "saved": saved,
        "summary": summary_text,
        "stats": stats,
        "report": report,
        "json_path": json_path,
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="单帧联合感知（分支1 + 分支2 + 遮挡初估）")
    parser.add_argument("--source", required=True, help="单张图片或图片文件夹")
    parser.add_argument(
        "--weights", default="weights/yolo11n-seg-strawberry.pt",
        help="本地训练权重（不会自动下载）",
    )
    parser.add_argument("--output", default="outputs", help="可视化与 JSON 摘要输出目录")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置路径")
    parser.add_argument("--frame-idx", type=int, default=0, help="单帧序号")
    return parser


def main(argv: Optional[list] = None) -> None:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    result = run_perception(
        args.source,
        args.output,
        weights=args.weights,
        config_path=args.config,
        frame_idx=args.frame_idx,
    )
    print(result["summary"])
    print(f"可视化结果已保存 {len(result['saved'])} 张 -> {Path(args.output).resolve()}")
    print(f"JSON 摘要: {result['json_path'].resolve()}")


if __name__ == "__main__":
    main()
