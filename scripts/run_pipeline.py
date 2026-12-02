"""路线 A 全链路统一命令行入口（Step 6）。

两种模式
--------
**1) 完整视频 / RTSP 模式** —— 视频 -> 双分支感知 -> CMC 追踪去重 -> 物理估重
-> 异常复核 -> 7~14 天预测与热力分布 -> 巡检报告::

    py -3.10 scripts/run_pipeline.py \
        --source data/raw/inspect.mp4 \
        --weights weights/yolo11n-seg-strawberry.pt \
        --output-dir outputs/run --frame-stride 2 --max-frames 900 --save-vis

    py -3.10 scripts/run_pipeline.py \
        --source rtsp://user:pwd@192.168.1.10/stream \
        --weights weights/yolo11n-seg-strawberry.pt --no-cards

**2) 下游清单模式** —— 直接吃上游 ``fruits_manifest.json``，无需视频 / 权重 / GPU::

    py -3.10 scripts/run_pipeline.py \
        --manifest outputs/run/fruits_manifest.json --output-dir outputs/run_downstream

重要
----
* **不下载任何数据集 / 权重 / 测试视频**；``--weights`` 必须是使用者自行准备的
  本地文件，不存在时直接拒绝退出（杜绝 Ultralytics 隐式联网下载）；
* 所有产物经 ``src.video_io`` / ``cv2.imencode`` 写盘，兼容 Windows 中文路径；
* 本脚本只做参数解析与终端摘要，全部算法与编排都在 ``src.pipeline`` 内。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

# 允许以 `py -3.10 scripts/run_pipeline.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import StrawberryYieldPipeline  # noqa: E402
from src.perception.segmenter import YoloClassAgnosticSegmenter  # noqa: E402
from src.schemas import InspectionReport, RipenessStage  # noqa: E402


# --------------------------------------------------------------------------- #
# 终端摘要
# --------------------------------------------------------------------------- #
def _fmt_grams(low: float, high: float) -> str:
    """格式化产量区间，超过 1 kg 自动换算单位。"""
    if high >= 1000.0:
        return f"{low / 1000.0:.2f}-{high / 1000.0:.2f} kg"
    return f"{low:.1f}-{high:.1f} g"


def _fmt_window(window: Mapping[str, Any]) -> str:
    """格式化 ``{count, yield_low_g, yield_high_g}`` 统计窗口。"""
    return (
        f"{int(window.get('count', 0))} 颗 / "
        f"{_fmt_grams(float(window.get('yield_low_g', 0.0)), float(window.get('yield_high_g', 0.0)))}"
    )


def format_summary(
    report: InspectionReport,
    artifacts: Optional[Mapping[str, Any]] = None,
) -> str:
    """生成简洁的巡检终端摘要（总果数 / 成熟度分布 / 产量 / 复核量）。"""
    artifacts = artifacts or {}
    fruits = list(report.fruits)
    stage_counts = {
        stage: sum(1 for r in fruits if r.ripeness_stage is stage)
        for stage in RipenessStage
    }
    totals = dict(artifacts.get("totals") or {})
    summary = dict(artifacts.get("review_summary") or {})
    paths = dict(artifacts.get("paths") or {})

    lines: List[str] = [
        "================ 路线 A 巡检摘要 ================",
        f"巡检批次        : {report.inspection_id}",
        f"房间 / 时间     : {report.room_id} / {report.created_at}",
        f"去重果数        : {len(fruits)} 颗",
        (
            "成熟度分布      : "
            f"青 {stage_counts[RipenessStage.GREEN]} / "
            f"转色 {stage_counts[RipenessStage.TURNING]} / "
            f"成熟 {stage_counts[RipenessStage.RIPE]}"
        ),
        f"当日可采收      : {_fmt_window(totals.get('today', {}))}",
        f"未来 7 天累计   : {_fmt_window(totals.get('next_7_days', {}))}",
        f"未来 14 天累计  : {_fmt_window(totals.get('next_14_days', {}))}",
        (
            "需农艺员复核    : "
            f"{summary.get('needs_review_count', 0)} 颗"
            f"（占比 {float(summary.get('review_ratio', 0.0)):.1%}，"
            f"自动放行 {summary.get('auto_cleared_count', len(fruits))} 颗）"
        ),
        (
            "疑似漏检帧      : "
            f"{len(summary.get('suspected_miss_frames') or [])} 帧"
            f"（帧级异常合计 {summary.get('frame_anomaly_count', 0)} 条）"
        ),
    ]
    if summary.get("reason_distribution"):
        detail = ", ".join(
            f"{reason}={count}"
            for reason, count in dict(summary["reason_distribution"]).items()
        )
        lines.append(f"复核原因分布    : {detail}")
    if paths:
        lines.append(f"巡检报告        : {paths.get('report', '未输出')}")
        lines.append(f"果实清单        : {paths.get('manifest', '未输出')}")
        lines.append(f"复核队列        : {paths.get('review_queue', '未输出')}")
        lines.append(f"产量曲线        : {paths.get('curve', '未输出')}")
        lines.append(f"空间热力图      : {paths.get('heatmap', '未输出')}")
        cards = paths.get("review_cards") or []
        # 同一帧的多条异常会指向同一张卡片文件，这里按去重后的文件数报数，
        # 否则会出现「复核卡片 196 张」但目录里只有 56 个文件的误导。
        unique_cards = len({str(item) for item in cards})
        if unique_cards == len(cards):
            lines.append(f"复核卡片        : {unique_cards} 张")
        else:
            lines.append(f"复核卡片        : {unique_cards} 张（{len(cards)} 条复核条目）")
        if paths.get("vis_video"):
            lines.append(f"可视化视频      : {paths['vis_video']}")
    lines.append("================================================")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 权重元信息
# --------------------------------------------------------------------------- #
def weight_meta_imgsz(weight_path: Any) -> Optional[int]:
    """读取权重同名侧车 ``<stem>.json`` 里记录的 ``imgsz``（无则返回 None）。

    训练脚本会把「训练分辨率」写进 ``weights/*.json``。推理端如果沿用配置默认的
    640 去跑一个 960 训练的权重，掩码精度会明显下降，所以这里主动读出来做提示。
    """
    if not weight_path:
        return None
    meta_path = Path(weight_path).with_suffix(".json")
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = payload.get("imgsz") if isinstance(payload, dict) else None
    try:
        return int(value) if value else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="草莓植物工厂产量预测 —— 路线 A 全链路一键运行（Step 6）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", help="本地视频路径（.mp4/.avi/...）或 RTSP 地址")
    source.add_argument("--manifest", help="上游 fruits_manifest.json 路径（下游模式）")

    parser.add_argument("--weights", default=None, help="分割权重路径（视频模式必填，不自动下载）")
    parser.add_argument(
        "--imgsz", type=int, default=None,
        help="覆盖推理分辨率（如 960）；默认沿用 pipeline.yaml 的 runtime.imgsz。"
             "必须与权重训练时的 imgsz 一致，否则掩码精度会下降",
    )
    parser.add_argument(
        "--config", default="configs/pipeline.yaml", help="全局配置文件"
    )
    parser.add_argument(
        "--output-dir", default="outputs/run", help="产物输出目录"
    )
    parser.add_argument("--frame-stride", type=int, default=1, help="抽帧步长")
    parser.add_argument("--max-frames", type=int, default=0, help="最大处理帧数（0=不限）")
    parser.add_argument("--fps", type=float, default=25.0, help="可视化视频帧率")
    parser.add_argument("--room-id", default=None, help="覆盖配置中的房间编号")
    parser.add_argument("--inspection-id", default=None, help="自定义巡检批次号")
    parser.add_argument("--save-vis", action="store_true", help="输出巡检可视化视频")
    parser.add_argument("--no-plots", action="store_true", help="不输出两张 PNG 报表")
    parser.add_argument("--no-cards", action="store_true", help="不输出复核标框卡片")
    parser.add_argument(
        "--retain-frames", action="store_true", help="保留全部帧用于复核卡片裁剪（长视频慎用）"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """脚本主入口，返回进程退出码。"""
    args = build_parser().parse_args(argv)
    pipeline = StrawberryYieldPipeline.from_config(args.config)

    if args.manifest:
        report = pipeline.run_from_manifest(
            args.manifest,
            output_dir=args.output_dir,
            room_id=args.room_id,
            inspection_id=args.inspection_id,
            write_plots=not args.no_plots,
            write_review_cards=not args.no_cards,
        )
    else:
        if not args.weights:
            raise SystemExit(
                "视频模式必须提供 --weights（本地权重文件）。"
                "本工具不自动下载任何权重，请先自行训练或准备。"
            )
        weight_path = Path(args.weights)
        if not weight_path.is_file():
            raise SystemExit(
                f"权重文件不存在：{weight_path}。本工具不自动下载任何权重。"
            )
        if args.imgsz:
            # 只覆盖 runtime.imgsz：其余模块（分支2 / 追踪 / 下游）仍用同一份配置，
            # 保证「分辨率」是本次实跑唯一变化的变量。
            override = StrawberryYieldPipeline.load_config(args.config)
            override.setdefault("runtime", {})["imgsz"] = int(args.imgsz)
            segmenter = YoloClassAgnosticSegmenter(override)
            segmenter.load_weights(weight_path)
            pipeline = StrawberryYieldPipeline.from_config(
                args.config, segmenter=segmenter
            )
            print(f"[run_pipeline] 推理分辨率 imgsz={int(args.imgsz)}（CLI 覆盖）")
        else:
            hint = weight_meta_imgsz(weight_path)
            if hint:
                config_imgsz = int(
                    (StrawberryYieldPipeline.load_config(args.config).get("runtime") or {})
                    .get("imgsz", 640)
                )
                if hint != config_imgsz:
                    print(
                        f"[警告] 权重按 imgsz={hint} 训练，但配置 runtime.imgsz={config_imgsz}；"
                        f"请加 --imgsz {hint}，否则掩码精度会下降。"
                    )
            pipeline = StrawberryYieldPipeline.from_config(args.config, weights=weight_path)
        report = pipeline.run(
            args.source,
            output_dir=args.output_dir,
            frame_stride=max(1, int(args.frame_stride)),
            max_frames=max(0, int(args.max_frames)),
            room_id=args.room_id,
            inspection_id=args.inspection_id,
            write_plots=not args.no_plots,
            write_review_cards=not args.no_cards,
            write_vis_video=bool(args.save_vis),
            retain_frames=bool(args.retain_frames) or bool(args.save_vis),
            fps=float(args.fps),
        )

    print(format_summary(report, pipeline.last_artifacts))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
