"""视频 / RTSP 流跨帧追踪与标准化清单导出（Step 4）。

串联 ``SingleFramePerceptor``（分支1 + 分支2 + 遮挡初估）与
``CmcBestFrameTracker``（相机运动补偿去重 + Top-K 最佳帧），逐帧绘制：

* 栽培层分割线与 ``L1/L2/L3`` 标签；
* 每个目标的 ``ID + stage + score + px``；
* 画面角落的实时累计**去重果数**（按层与按成熟度）。

结束时把 ``List[FruitRecord]`` 导出为 ``outputs/fruits_manifest.json``，
并可选输出可视化视频 ``outputs/tracking_vis.mp4``。

重要
----
* **不会自动下载任何数据集 / 模型权重 / 测试视频**；``--weights`` 必须是使用者
  自行准备的本地文件，离线测试可通过 ``perceptor=`` / ``tracker=`` / ``frames=``
  依赖注入，完全不碰权重与 VideoCapture。
* JSON 一律用 ``Path.write_text`` 写盘；可视化视频先写到 ASCII 临时路径再以
  ``Path.write_bytes`` 复制到目标，规避 Windows 中文路径下 OpenCV 写盘失败。
* 本步骤**不做**物理估重、7~14 天预测与异常复核；清单即终点。

用法
----
    py -3.10 scripts/infer_tracking.py --source data/raw/inspect.mp4 \
        --weights weights/yolo11n-seg-strawberry.pt --output outputs \
        --frame-stride 2 --max-frames 600

    py -3.10 scripts/infer_tracking.py --source rtsp://user:pwd@192.168.1.10/stream \
        --weights weights/yolo11n-seg-strawberry.pt --max-frames 900
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

# 允许以 `py -3.10 scripts/infer_tracking.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.perceptor import SingleFramePerceptor  # noqa: E402
from src.schemas import FrameDetection, FruitRecord, RipenessStage  # noqa: E402
from src.tracking.tracker import (  # noqa: E402
    CmcBestFrameTracker,
    FrameTrackingResult,
    load_tracking_config,
)

STAGE_COLORS: Dict[RipenessStage, Tuple[int, int, int]] = {
    RipenessStage.GREEN: (0, 180, 0),
    RipenessStage.TURNING: (0, 165, 255),
    RipenessStage.RIPE: (0, 0, 220),
}

_STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")
_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


# 帧源读取统一走 src.video_io（Step 6 抽取），本脚本仅做 re-export 以保持旧调用兼容
from src.video_io import (  # noqa: E402
    ascii_temp_dir as _ascii_temp_dir,
    is_ascii_path as _is_ascii,
    iter_capture_frames,
    iter_injected_frames,
    open_frame_source,
)


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def draw_layer_lines(image: np.ndarray, tracker: CmcBestFrameTracker) -> np.ndarray:
    """在图像副本上按归一化纵坐标绘制栽培层分割线与 ``L1/L2/L3`` 标签。"""
    import cv2  # lazy import

    canvas = np.asarray(image).copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]
    boundaries = [0.0] + list(tracker.layer_y_splits) + [1.0]
    for i in range(len(boundaries) - 1):
        label = f"L{i + 1}"
        y_mid = int((boundaries[i] + boundaries[i + 1]) / 2.0 * h)
        cv2.putText(
            canvas, label, (6, max(18, min(h - 6, y_mid))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA,
        )
    for split in tracker.layer_y_splits:
        y = int(round(float(split) * h))
        for x in range(0, w, 16):
            cv2.line(canvas, (x, y), (min(w - 1, x + 8), y), (255, 255, 0), 1)
    return canvas


def cumulative_counts(
    track_meta: Dict[int, Tuple[str, RipenessStage]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """按层 / 按成熟度统计当前累计去重果数（以 track_id 为唯一键）。"""
    by_layer: Dict[str, int] = {}
    by_stage: Dict[str, int] = {stage.value: 0 for stage in RipenessStage}
    for layer, stage in track_meta.values():
        by_layer[layer] = by_layer.get(layer, 0) + 1
        by_stage[stage.value] = by_stage.get(stage.value, 0) + 1
    return dict(sorted(by_layer.items())), by_stage


def draw_tracking_overlay(
    image: np.ndarray,
    detections: Sequence[FrameDetection],
    track_ids: Sequence[Optional[int]],
    tracker: CmcBestFrameTracker,
    track_meta: Dict[int, Tuple[str, RipenessStage]],
) -> np.ndarray:
    """绘制层线、逐目标 ``ID/stage/score/px`` 与角落累计去重统计。"""
    import cv2  # lazy import

    canvas = draw_layer_lines(image, tracker)
    h, w = canvas.shape[:2]
    for index, det in enumerate(detections):
        track_id = track_ids[index] if index < len(track_ids) else None
        if track_id is None:
            continue
        color = STAGE_COLORS.get(det.ripeness_stage, (255, 255, 255))
        x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = (
            f"ID{track_id} {det.ripeness_stage.value} "
            f"s={det.ripeness_score:.2f} {det.pixel_area:.0f}px"
        )
        cv2.putText(
            canvas, label, (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )

    by_layer, by_stage = cumulative_counts(track_meta)
    lines = [
        f"UNIQUE FRUITS: {len(track_meta)}",
        "LAYER " + " ".join(f"{k}:{v}" for k, v in by_layer.items()),
        f"STAGE G:{by_stage['green']} T:{by_stage['turning']} R:{by_stage['ripe']}",
    ]
    # 半透明深色底板，保证角落文字在浅色背景上可读
    panel_w = max(230, max(len(line) for line in lines) * 9)
    cv2.rectangle(canvas, (w - panel_w - 10, 6), (w - 6, 20 * len(lines) + 12), (25, 25, 25), -1)
    for i, line in enumerate(lines):
        cv2.putText(
            canvas, line, (w - panel_w - 4, 24 + 20 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA,
        )
    return canvas


# --------------------------------------------------------------------------- #
# 汇总与导出
# --------------------------------------------------------------------------- #
def summarize_records(records: Sequence[FruitRecord]) -> Dict[str, Any]:
    """生成结构化统计摘要（按层 / 按成熟度 / 按区段 / 面积与遮挡均值）。"""
    by_layer: Dict[str, int] = {}
    by_stage: Dict[str, int] = {stage.value: 0 for stage in RipenessStage}
    by_zone: Dict[str, int] = {}
    for record in records:
        by_layer[record.layer_id] = by_layer.get(record.layer_id, 0) + 1
        by_stage[record.ripeness_stage.value] += 1
        by_zone[record.zone_id] = by_zone.get(record.zone_id, 0) + 1
    return {
        "fruit_count": len(records),
        "by_layer": dict(sorted(by_layer.items())),
        "by_stage": by_stage,
        "by_zone": dict(sorted(by_zone.items())),
        "mean_pixel_area": (
            round(sum(r.pixel_area for r in records) / len(records), 3) if records else 0.0
        ),
        "mean_occlusion_ratio": (
            round(sum(r.occlusion_ratio for r in records) / len(records), 4) if records else 0.0
        ),
        "mean_ripeness_score": (
            round(sum(r.ripeness_score for r in records) / len(records), 4) if records else 0.0
        ),
    }


def build_manifest(
    config: Dict[str, Any],
    source: Union[str, Path],
    records: Sequence[FruitRecord],
    tracker: CmcBestFrameTracker,
    *,
    frame_stride: int,
    max_frames: int,
    frames_processed: int,
    frame_results: Sequence[FrameTrackingResult],
) -> Dict[str, Any]:
    """构造标准化 ``fruits_manifest.json`` 内容（全部字段可 JSON 化）。"""
    return {
        "pipeline_version": config.get("version"),
        "architecture": config.get("architecture"),
        "source": str(source),
        "room_id": str((config.get("tracking") or {}).get("room_id", "R01")),
        "frame_stride": int(frame_stride),
        "max_frames": int(max_frames),
        "frames_processed": int(frames_processed),
        "fruit_count": len(records),
        "fruits": [record.to_dict() for record in records],
        "summary": summarize_records(records),
        "tracking_statistics": tracker.get_tracking_statistics(),
        "track_diagnostics": tracker.get_track_diagnostics(),
        "frame_results": [item.to_dict() for item in frame_results],
    }


def _video_writer(output_path: Path, size: Tuple[int, int], fps: float) -> Tuple[Any, Optional[Path]]:
    """创建 VideoWriter；中文路径时先写纯 ASCII 临时文件，返回 ``(writer, temp_path)``。"""
    import cv2  # lazy import

    w, h = size
    target: Union[str, Path] = output_path
    temp_path: Optional[Path] = None
    if not _is_ascii(str(output_path)):
        ascii_dir = _ascii_temp_dir()
        if ascii_dir is not None:
            temp_path = ascii_dir / f"wb_tracking_{os.getpid()}_{id(output_path)}.mp4"
            target = temp_path
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, max(1.0, float(fps)), (w, h))
    if not writer.isOpened():
        writer.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        return None, None
    return writer, temp_path


def run_tracking(
    source: Union[str, Path],
    output: Union[str, Path] = "outputs",
    *,
    perceptor: Optional[SingleFramePerceptor] = None,
    tracker: Optional[CmcBestFrameTracker] = None,
    config_path: Union[str, Path] = "configs/pipeline.yaml",
    weights: Optional[Union[str, Path]] = None,
    frame_stride: int = 1,
    max_frames: int = 0,
    frames: Optional[Sequence[np.ndarray]] = None,
    write_video: bool = True,
    fps: float = 25.0,
    room_id: Optional[str] = None,
) -> Dict[str, Any]:
    """端到端视频追踪：逐帧感知 -> CMC 去重 -> 绘制 -> 清单 JSON（+ 可选视频）。

    参数
    ----
    frames: 离线注入的内存帧序列（测试用），提供时完全跳过 VideoCapture。
    perceptor / tracker: 依赖注入，提供时不加载任何权重 / 不下载任何资源。
    weights: 本地分割权重；未提供或不存在时直接拒绝，杜绝 Ultralytics 隐式下载。
    """
    config = load_tracking_config(config_path)
    tracker = tracker or CmcBestFrameTracker(config)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if perceptor is None:
        if weights is None or not Path(weights).is_file():
            raise SystemExit(
                f"权重文件不存在：{weights}。本脚本不自动下载权重，请先自行准备；"
                "离线测试请注入 perceptor= 与 frames=。"
            )
        perceptor = SingleFramePerceptor.from_config(config_path, weights=weights)

    capture = None
    temp_video_source: Optional[Path] = None
    if frames is not None:
        frame_iter = iter_injected_frames(frames, frame_stride, max_frames)
    else:
        capture, temp_video_source = open_frame_source(source)
        frame_iter = iter_capture_frames(capture, frame_stride, max_frames)

    writer = None
    temp_video_output: Optional[Path] = None
    video_path: Optional[Path] = None
    video_warning: Optional[str] = None
    track_meta: Dict[int, Tuple[str, RipenessStage]] = {}
    frame_results: List[FrameTrackingResult] = []
    frames_processed = 0

    try:
        for frame_idx, frame in frame_iter:
            image = np.asarray(frame)
            tracker.set_frame_shape(image.shape[:2])
            detections = perceptor.perceive(image, int(frame_idx))
            result = tracker.update(detections, image, int(frame_idx))
            frame_results.append(result)
            frames_processed += 1

            for det, track_id in zip(detections, result.track_ids):
                if track_id is not None:
                    track_meta[int(track_id)] = (
                        tracker.layer_id_for_bbox(det.bbox_xyxy),
                        det.ripeness_stage,
                    )

            if write_video:
                if writer is None:
                    h, w = image.shape[:2]
                    video_path = out_dir / "tracking_vis.mp4"
                    writer, temp_video_output = _video_writer(video_path, (w, h), fps)
                    if writer is None:
                        video_warning = "OpenCV VideoWriter 不可用，已跳过可视化视频，清单 JSON 正常导出"
                        video_path = None
                if writer is not None:
                    canvas = draw_tracking_overlay(
                        image, detections, result.track_ids, tracker, track_meta
                    )
                    writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if temp_video_source is not None:
            temp_video_source.unlink(missing_ok=True)

    # 中文路径兼容：从 ASCII 临时 mp4 复制字节到最终目标
    if writer is not None and temp_video_output is not None and video_path is not None:
        try:
            video_path.write_bytes(temp_video_output.read_bytes())
        except OSError as exc:  # pragma: no cover - 极端磁盘错误
            video_warning = f"可视化视频复制失败：{exc}"
            video_path = None
        finally:
            temp_video_output.unlink(missing_ok=True)
    elif write_video and temp_video_output is not None:
        # writer 打开过但最终目标不可用：仍保留 ASCII 临时文件产物的字节复制机会
        if video_path is not None and temp_video_output.is_file():
            video_path.write_bytes(temp_video_output.read_bytes())
        temp_video_output.unlink(missing_ok=True)

    records = tracker.finalize({"room_id": room_id or str((config.get("tracking") or {}).get("room_id", "R01"))})
    manifest = build_manifest(
        config, source, records, tracker,
        frame_stride=frame_stride,
        max_frames=max_frames,
        frames_processed=frames_processed,
        frame_results=frame_results,
    )
    json_path = out_dir / "fruits_manifest.json"
    json_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "============ 跨帧追踪去重统计摘要 ============",
        f"处理帧数        : {frames_processed} (stride={frame_stride})",
        f"去重草莓数      : {len(records)}",
        f"按层统计        : {manifest['summary']['by_layer']}",
        f"按成熟度统计    : {manifest['summary']['by_stage']}",
        f"CMC 补偿帧数    : {tracker.cmc_applied_frames}",
        f"清单 JSON       : {json_path}",
        f"可视化视频      : {video_path or video_warning or '未输出'}",
        "==============================================",
    ]
    return {
        "records": records,
        "manifest": manifest,
        "json_path": json_path,
        "video_path": video_path,
        "video_warning": video_warning,
        "summary": "\n".join(lines),
        "frame_results": frame_results,
        "track_meta": track_meta,
        "frames_processed": frames_processed,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="视频 / RTSP 跨帧追踪去重 + 最佳帧 + 标准化果实清单导出"
    )
    parser.add_argument("--source", required=True, help="本地视频路径或 rtsp:// 流地址")
    parser.add_argument("--output", default="outputs", help="输出目录")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置路径")
    parser.add_argument(
        "--weights", default="weights/yolo11n-seg-strawberry.pt",
        help="本地分割权重（不会自动下载）",
    )
    parser.add_argument("--frame-stride", type=int, default=1, help="抽帧步长，默认 1")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 = 不限")
    parser.add_argument("--fps", type=float, default=25.0, help="输出视频帧率")
    parser.add_argument("--no-video", action="store_true", help="只导出清单 JSON，不写视频")
    parser.add_argument("--room-id", default=None, help="覆盖配置中的房间编号")
    return parser


def main(argv: Optional[list] = None) -> None:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    result = run_tracking(
        args.source,
        args.output,
        config_path=args.config,
        weights=args.weights,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        write_video=not args.no_video,
        fps=args.fps,
        room_id=args.room_id,
    )
    print(result["summary"])


if __name__ == "__main__":
    main()
