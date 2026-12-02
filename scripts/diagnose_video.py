"""Step 7：真实视频 CMC（相机运动补偿）与复核阈值诊断。

解决什么问题
------------
巡检视频来自移动导轨 / 手持云台，**相机在动**。若不做运动补偿，同一颗草莓在
相邻帧间会被判成两条轨迹（重复计数）；补偿过头又会把相邻两颗果合并。另一
方面，Step 6 的帧级复核阈值（``blur_laplacian_min`` / ``frame_glare_ratio_max``）
是经验值，必须用真视频的清晰度 / 高光分布来校准。

本脚本对同一段视频做三件事：

1. **CMC 消融**：同一批检测结果分别喂给 ``enable_cmc=True`` / ``False`` 的
   ``CmcBestFrameTracker``，对比轨迹数、确认轨迹数、清单条数、累计相机位移；
2. **画质分布**：逐帧拉普拉斯方差（清晰度）与全帧高光占比，输出分位数；
3. **阈值建议**：给出可直接写入 ``configs/pipeline.yaml`` 的
   ``review.blur_laplacian_min`` 与 ``review.frame_glare_ratio_max`` 推荐值，
   并附上「按当前阈值会标记多少帧」的量化依据。

用法
----
    py -3.10 scripts/diagnose_video.py --source data/samples/inspection.mp4 \
        --weights weights/yolo11n-seg.pt --output-dir outputs/video_diag
    py -3.10 scripts/diagnose_video.py --source frames_dir/ --frame-stride 5

核心函数 ``diagnose_frames(source, segmenter, config, ...)`` 支持 **内存帧迭代器**
与注入 ``BaseSegmenter``，单元测试可完全离线运行。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.perception.perceptor import SingleFramePerceptor  # noqa: E402
from src.perception.segmenter import (  # noqa: E402
    BaseSegmenter,
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.tracking.tracker import CmcBestFrameTracker  # noqa: E402
from src.video_io import (  # noqa: E402
    iter_capture_frames,
    open_frame_source,
    read_image,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# 帧源
# --------------------------------------------------------------------------- #
def _iter_directory(directory: Path, frame_stride: int, max_frames: int) -> Iterator[Tuple[int, np.ndarray]]:
    """按文件名顺序读取图片序列（常见于离线抽帧巡检）。"""
    images = sorted(
        (p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTS),
        key=lambda item: str(item).lower(),
    )
    produced = 0
    for index, path in enumerate(images):
        if index % max(1, frame_stride) != 0:
            continue
        frame = read_image(path)
        if frame is None:
            continue
        yield index, frame
        produced += 1
        if max_frames > 0 and produced >= max_frames:
            return


def iter_frames(
    source: Union[str, Path, np.ndarray, Iterable[np.ndarray]],
    frame_stride: int = 1,
    max_frames: int = 0,
) -> Iterator[Tuple[int, np.ndarray]]:
    """统一帧迭代器：本地视频 / RTSP 流 / 图片目录 / 内存帧序列。"""
    if isinstance(source, np.ndarray):
        source = [source]
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            yield from _iter_directory(path, frame_stride, max_frames)
            return
        capture, temp_copy = open_frame_source(path)
        try:
            yield from iter_capture_frames(capture, frame_stride, max_frames)
        finally:
            capture.release()
            if temp_copy is not None:
                temp_copy.unlink(missing_ok=True)
        return

    produced = 0
    stride = max(1, int(frame_stride))
    for index, frame in enumerate(source):
        if index % stride != 0:
            continue
        yield index, np.asarray(frame)
        produced += 1
        if max_frames > 0 and produced >= max_frames:
            return


# --------------------------------------------------------------------------- #
# 画质
# --------------------------------------------------------------------------- #
def frame_quality(frame: np.ndarray, cfg: Mapping[str, Any]) -> Dict[str, float]:
    """单帧清晰度（拉普拉斯方差）与全帧高光占比。"""
    import cv2

    image = np.asarray(frame)
    if image.ndim == 2:
        gray = image.astype(np.uint8)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image[:, :, :3].astype(np.uint8)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v_min = float(cfg.get("glare_v_min", 235))
    s_max = float(cfg.get("glare_s_max", 45))
    mask = (hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max)
    glare = float(np.count_nonzero(mask)) / float(mask.size) if mask.size else 0.0
    return {"sharpness": round(sharpness, 3), "glare_ratio": round(glare, 5)}


def _quantiles(values: Sequence[float], points: Sequence[float] = (0.05, 0.5, 0.95)) -> Dict[str, float]:
    """线性插值分位数。"""
    if not values:
        return {}
    ordered = sorted(float(v) for v in values)
    result: Dict[str, float] = {}
    for point in points:
        position = (len(ordered) - 1) * point
        low, high = int(math.floor(position)), int(math.ceil(position))
        value = ordered[low] if low == high else (
            ordered[low] * (1 - (position - low)) + ordered[high] * (position - low)
        )
        result[f"p{int(round(point * 100)):02d}"] = round(value, 4)
    return result


def _mean_hits(diagnostics: Sequence[Mapping[str, Any]]) -> float:
    """确认轨迹的平均命中帧数（衡量轨迹稳定性）。"""
    hits = [int(item.get("hit_count", 0)) for item in diagnostics if item.get("confirmed")]
    return round(sum(hits) / len(hits), 3) if hits else 0.0


# --------------------------------------------------------------------------- #
# 核心流程
# --------------------------------------------------------------------------- #
def _with_cmc(config: Mapping[str, Any], enabled: bool) -> Dict[str, Any]:
    """复制配置并覆盖 ``tracking.enable_cmc``。"""
    payload = json.loads(json.dumps(config, default=float))
    tracking = payload.setdefault("tracking", {})
    tracking["enable_cmc"] = bool(enabled)
    return payload


def summarize_tracker(tracker: CmcBestFrameTracker) -> Dict[str, Any]:
    """汇总单个追踪器的运行统计与轨迹稳定性。"""
    stats = tracker.get_tracking_statistics()
    diagnostics = tracker.get_track_diagnostics()
    return {
        "frames_processed": int(stats.get("frames_processed", 0)),
        "total_tracks": int(stats.get("total_tracks", 0)),
        "confirmed_tracks": int(stats.get("confirmed_tracks", 0)),
        "records_count": int(stats.get("records_count", 0)),
        "cmc_estimated_frames": int(stats.get("cmc_estimated_frames", 0)),
        "cmc_applied_frames": int(stats.get("cmc_applied_frames", 0)),
        "cumulative_camera_dx": round(float(stats.get("cumulative_camera_dx", 0.0)), 3),
        "mean_hits": _mean_hits(diagnostics),
    }


def diagnose_frames(
    source: Union[str, Path, np.ndarray, Iterable[np.ndarray]],
    segmenter: BaseSegmenter,
    config: Mapping[str, Any],
    *,
    frame_stride: int = 1,
    max_frames: int = 0,
    context: Optional[Mapping[str, str]] = None,
    collect_frames: bool = False,
) -> Dict[str, Any]:
    """对帧源执行 CMC 消融与画质统计，返回诊断字典（含阈值建议）。

    参数
    ----
    source: 视频路径 / 图片目录 / 内存帧序列或迭代器。
    segmenter: 注入的分割器（真实 YOLO 或离线 Mock）。
    config: 全局配置（``tracking`` / ``review`` / ``perception`` 段均会被读取）。
    frame_stride: 抽帧步长（>1 可加速长视频诊断）。
    max_frames: 最多处理多少帧（0 = 不限）。
    collect_frames: True 时在结果中额外返回逐帧明细（长视频慎用）。
    """
    context = dict(context or {"room_id": str((config.get("tracking") or {}).get("room_id", "R01"))})
    review_cfg = dict(config.get("review") or {})
    perceptor = SingleFramePerceptor(segmenter, config=config)
    tracker_on = CmcBestFrameTracker(_with_cmc(config, True))
    tracker_off = CmcBestFrameTracker(_with_cmc(config, False))

    sharpness: List[float] = []
    glare: List[float] = []
    frames_meta: List[Dict[str, Any]] = []
    processed = 0
    detection_total = 0

    for frame_idx, frame in iter_frames(source, frame_stride=frame_stride, max_frames=max_frames):
        detections, _ = perceptor.perceive_with_masks(frame, frame_idx)
        detection_total += len(detections)
        tracker_on.update(detections, frame, frame_idx)
        tracker_off.update(detections, frame, frame_idx)
        quality = frame_quality(frame, review_cfg)
        sharpness.append(quality["sharpness"])
        glare.append(quality["glare_ratio"])
        processed += 1
        if collect_frames:
            frames_meta.append({"frame_idx": int(frame_idx), **quality, "detections": len(detections)})

    records_on = tracker_on.finalize(context)
    records_off = tracker_off.finalize(context)
    stats_on = summarize_tracker(tracker_on)
    stats_off = summarize_tracker(tracker_off)

    reduction = (
        round(1.0 - stats_on["total_tracks"] / stats_off["total_tracks"], 4)
        if stats_off["total_tracks"] > 0
        else 0.0
    )
    warnings: List[str] = []
    if processed < 10:
        warnings.append(f"仅处理 {processed} 帧，分位数与阈值建议不稳定（建议 >= 30 帧）")
    if detection_total == 0:
        warnings.append("全片未检测到任何实例：请检查权重 / conf 阈值 / 视频内容")
    if stats_off["total_tracks"] and stats_on["records_count"] > stats_off["records_count"]:
        warnings.append("开启 CMC 后清单条数反而增加：可能是补偿矩阵估计异常，请检查纹理特征")

    blur_recommendation = recommend_blur_threshold(
        sharpness, float(review_cfg.get("blur_laplacian_min", 45.0))
    )
    glare_recommendation = recommend_glare_threshold(
        glare, float(review_cfg.get("frame_glare_ratio_max", 0.25))
    )

    result: Dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(source) if isinstance(source, (str, Path)) else "<memory_frames>",
        "frames_processed": processed,
        "frame_stride": int(frame_stride),
        "detections_total": detection_total,
        "frame_quality": {
            "sharpness": _quantiles(sharpness),
            "glare_ratio": _quantiles(glare),
            "sharpness_min": round(min(sharpness), 2) if sharpness else 0.0,
            "sharpness_max": round(max(sharpness), 2) if sharpness else 0.0,
        },
        "cmc": {
            "on": stats_on,
            "off": stats_off,
            "track_reduction_ratio": reduction,
            "records_delta": stats_on["records_count"] - stats_off["records_count"],
            "recommendation": (
                "enable"
                if reduction > 0.05
                or abs(stats_on["cumulative_camera_dx"]) > 5
                or stats_on["records_count"] != stats_off["records_count"]
                else "neutral"
            ),
        },
        "records": {"on": len(records_on), "off": len(records_off)},
        "recommendations": {
            "review.blur_laplacian_min": blur_recommendation,
            "review.frame_glare_ratio_max": glare_recommendation,
        },
        "warnings": warnings,
    }
    if collect_frames:
        result["frames"] = frames_meta
    return result


def recommend_blur_threshold(values: Sequence[float], current: float) -> Dict[str, Any]:
    """按清晰度分布推荐 ``blur_laplacian_min``。

    只在**当前阈值会把超过 10% 的帧判为模糊**时才下调到 p05（≈5% 告警率）；
    若当前阈值本来就很少触发，则保持不变——没有失焦样本时无法也不该上调阈值。
    """
    if not values:
        return {
            "current": round(float(current), 2),
            "recommended": round(float(current), 2),
            "flagged_ratio_current": 0.0,
            "reason": "无有效帧，保持当前阈值",
        }
    ordered = sorted(float(v) for v in values)
    position = (len(ordered) - 1) * 0.05
    low, high = int(math.floor(position)), int(math.ceil(position))
    p05 = ordered[low] if low == high else ordered[low] * (1 - (position - low)) + ordered[high] * (position - low)
    flagged = sum(1 for value in ordered if value < float(current)) / len(ordered)
    if flagged > 0.10:
        recommended = max(5.0, round(p05, 1))
        reason = (
            f"当前阈值 {current:.1f} 会标记 {flagged:.1%} 的帧，明显偏严；"
            f"建议下调到清晰度 p05={p05:.1f}（约 5% 告警率）"
        )
    else:
        recommended = round(float(current), 2)
        reason = (
            f"当前阈值 {current:.1f} 仅标记 {flagged:.1%} 的帧，"
            f"而全片清晰度 p05={p05:.1f}；本视频无失焦样本，保持当前阈值即可"
        )
    return {
        "current": round(float(current), 2),
        "recommended": recommended,
        "p05": round(p05, 2),
        "flagged_ratio_current": round(flagged, 4),
        "reason": reason,
    }


def recommend_glare_threshold(values: Sequence[float], current: float) -> Dict[str, Any]:
    """按高光占比分布推荐 ``frame_glare_ratio_max``。

    只在**当前阈值会把超过 20% 的帧判为过曝**时才放宽到 p95×1.15；
    否则保持当前值，避免在无反光样本上把阈值收得过紧。
    """
    if not values:
        return {
            "current": round(float(current), 3),
            "recommended": round(float(current), 3),
            "flagged_ratio_current": 0.0,
            "reason": "无有效帧，保持当前阈值",
        }
    ordered = sorted(float(v) for v in values)
    position = (len(ordered) - 1) * 0.95
    low, high = int(math.floor(position)), int(math.ceil(position))
    p95 = ordered[low] if low == high else ordered[low] * (1 - (position - low)) + ordered[high] * (position - low)
    flagged = sum(1 for value in ordered if value > float(current)) / len(ordered)
    if flagged > 0.20:
        recommended = round(min(0.80, max(0.05, p95 * 1.15)), 3)
        reason = (
            f"当前阈值 {current:.2f} 会标记 {flagged:.1%} 的帧，说明补光反射普遍偏强；"
            f"建议放宽到 p95×1.15={recommended:.3f}"
        )
    else:
        recommended = round(float(current), 3)
        reason = (
            f"当前阈值 {current:.2f} 仅标记 {flagged:.1%} 的帧，"
            f"高光占比 p95={p95:.3f}；本视频无反光异常，保持当前阈值即可"
        )
    return {
        "current": round(float(current), 3),
        "recommended": recommended,
        "p95": round(p95, 4),
        "flagged_ratio_current": round(flagged, 4),
        "reason": reason,
    }


# --------------------------------------------------------------------------- #
# 曲线图
# --------------------------------------------------------------------------- #
def render_curves(result: Mapping[str, Any], output_path: Union[str, Path]) -> Optional[Path]:
    """把清晰度与高光占比随时间的变化画成折线图（含阈值参考线）。"""
    import cv2

    frames = result.get("frames") or []
    if not frames:
        return None
    from src.video_io import write_image

    width, height, pad = 900, 300, 40
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "sharpness (Laplacian variance) & glare ratio per frame",
                (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    sharp = [float(item["sharpness"]) for item in frames]
    glare = [float(item["glare_ratio"]) for item in frames]
    plot_h = height - 70
    plot_w = width - 2 * pad
    max_sharp = max(sharp) or 1.0
    orange = (40, 140, 230)   # BGR -> 橙
    green = (60, 160, 60)
    for index in range(1, len(sharp)):
        x1 = pad + int(plot_w * (index - 1) / max(1, len(sharp) - 1))
        x2 = pad + int(plot_w * index / max(1, len(sharp) - 1))
        y1 = 30 + plot_h - int(plot_h * sharp[index - 1] / max_sharp)
        y2 = 30 + plot_h - int(plot_h * sharp[index] / max_sharp)
        cv2.line(canvas, (x1, y1), (x2, y2), orange, 2, cv2.LINE_AA)
        g1 = 30 + plot_h - int(plot_h * min(1.0, glare[index - 1]))
        g2 = 30 + plot_h - int(plot_h * min(1.0, glare[index]))
        cv2.line(canvas, (x1, g1), (x2, g2), green, 2, cv2.LINE_AA)

    # 当前阈值参考线（虚线）
    recommendations = result.get("recommendations") or {}
    blur_current = (recommendations.get("review.blur_laplacian_min") or {}).get("current")
    glare_current = (recommendations.get("review.frame_glare_ratio_max") or {}).get("current")
    if blur_current is not None:
        y = 30 + plot_h - int(plot_h * min(1.0, float(blur_current) / max_sharp))
        for x in range(pad, width - pad, 16):
            cv2.line(canvas, (x, y), (min(x + 8, width - pad), y), (150, 150, 150), 1)
        cv2.putText(canvas, f"blur_min={blur_current}", (width - 150, max(30, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1, cv2.LINE_AA)
    if glare_current is not None:
        y = 30 + plot_h - int(plot_h * min(1.0, float(glare_current)))
        for x in range(pad, width - pad, 16):
            cv2.line(canvas, (x, y), (min(x + 8, width - pad), y), (140, 190, 140), 1)
        cv2.putText(canvas, f"glare_max={glare_current}", (width - 150, max(30, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 150, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "orange=sharpness  green=glare ratio  x=frame index",
                (12, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return write_image(output_path, canvas)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="真实视频 CMC 消融 + 清晰度 / 高光分布统计 + 复核阈值建议"
    )
    parser.add_argument("--source", required=True, help="视频文件 / RTSP / 图片目录")
    parser.add_argument("--weights", default="weights/yolo11n-seg.pt", help="分割权重路径")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置")
    parser.add_argument("--output-dir", default="outputs/video_diag", help="产物目录")
    parser.add_argument("--frame-stride", type=int, default=1, help="抽帧步长")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数（0=不限）")
    parser.add_argument("--device", default=None, help="覆盖 runtime.device")
    parser.add_argument("--conf", type=float, default=None, help="覆盖分割置信度阈值")
    parser.add_argument("--save-per-frame", action="store_true", help="在 JSON 中保存逐帧明细")
    parser.add_argument("--no-plot", action="store_true", help="不输出曲线图")
    return parser


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    if args.device is not None:
        config.setdefault("runtime", {})["device"] = args.device
    if args.conf is not None:
        config.setdefault("perception", {}).setdefault("segmentation", {})["conf_threshold"] = args.conf

    weight_path = Path(args.weights)
    if not weight_path.is_file():
        raise SystemExit(
            f"权重不存在：{weight_path}\n请先运行 `py -3.10 scripts/setup_environment.py` 自动下载。"
        )
    segmenter = YoloClassAgnosticSegmenter(config)
    segmenter.load_weights(weight_path)

    result = diagnose_frames(
        args.source,
        segmenter,
        config,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        collect_frames=args.save_per_frame or not args.no_plot,
    )
    frames_detail = result.pop("frames", [])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plot and frames_detail:
        render_curves(
            {"frames": frames_detail, "recommendations": result["recommendations"]},
            output_dir / "video_diagnostics.png",
        )
    if args.save_per_frame:
        result["frames"] = frames_detail
    result["outputs"] = {
        "json": str(output_dir / "video_diagnostics.json"),
        "curves": str(output_dir / "video_diagnostics.png") if (not args.no_plot and frames_detail) else None,
    }
    (output_dir / "video_diagnostics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("============ 视频诊断 ============")
    print(f"处理帧数      : {result['frames_processed']}  检测实例 {result['detections_total']}")
    print(f"清晰度分位    : {result['frame_quality']['sharpness']}")
    print(f"高光占比分位  : {result['frame_quality']['glare_ratio']}")
    print(f"CMC 开/关轨迹 : {result['cmc']['on']['total_tracks']} / {result['cmc']['off']['total_tracks']}"
          f"  清单 {result['cmc']['on']['records_count']} / {result['cmc']['off']['records_count']}")
    print(f"CMC 建议      : {result['cmc']['recommendation']}（轨迹减少 {result['cmc']['track_reduction_ratio']:.1%}）")
    for key, item in result["recommendations"].items():
        print(f"[建议] {key}: {item['current']} -> {item['recommended']}")
        print(f"       {item['reason']}")
    for warning in result["warnings"]:
        print(f"[警告] {warning}")
    print(f"产物          : {result['outputs']}")
    print("=================================")
    return result


if __name__ == "__main__":
    main()
