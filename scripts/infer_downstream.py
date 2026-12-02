"""下游推理与可视化出图（Step 5）。

读取 Step 4 产出的 ``fruits_manifest.json``（标准化果实清单），依次执行：

    PowerLawWeightEstimator（遮挡补全 + 幂律估重）
        -> LogisticGrowthForecaster（0~14 天物候推演）
        -> InspectionReport（完整巡检报告）

并输出：

* ``outputs/inspection_report.json``：标准巡检报告（含按层摘要与逐日预测）；
* ``outputs/yield_forecast_curve.png``：0~14 天日预计上市量折线 + 置信区间带，
  标注 7 天 / 14 天累计总量；
* ``outputs/yield_heatmap.png``：``layer × zone`` 空间产量热力图。

重要
----
* 纯 OpenCV 绘制，不依赖 matplotlib；中文路径统一走 ``cv2.imencode`` +
  ``Path.write_bytes``，规避 Windows 下 ``imwrite`` 失败；
* 图中文字全部使用 ASCII（OpenCV Hershey 字体不含中文字形）；
* 空清单安全处理：仍输出全 0 的 15 天预测与占位热力图，不抛异常；
* 不下载任何数据集 / 权重，不接触图像感知层。

用法
----
    py -3.10 scripts/infer_downstream.py \
        --manifest outputs/fruits_manifest.json --output outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# 允许以 `py -3.10 scripts/infer_downstream.py ...` 直接运行（Windows / Linux 通用）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.downstream.forecaster import LogisticGrowthForecaster  # noqa: E402
from src.downstream.plotting import (  # noqa: E402
    _fmt_g,
    _fmt_window,
    draw_yield_curve,
    draw_yield_heatmap,
    save_image,
)
from src.downstream.weight_estimator import (  # noqa: E402
    PowerLawWeightEstimator,
    load_downstream_config,
)
from src.schemas import (  # noqa: E402
    DailyForecast,
    FruitRecord,
    InspectionReport,
)


# --------------------------------------------------------------------------- #
# 清单读取
# --------------------------------------------------------------------------- #
def load_manifest(source: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    """读取 ``fruits_manifest.json``（支持路径或已解析字典）。"""
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"未找到果实清单：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"果实清单顶层必须是对象：{path}")
    return data


def records_from_manifest(manifest: Mapping[str, Any]) -> List[FruitRecord]:
    """把清单中的 ``fruits`` 还原为 ``FruitRecord``（重新触发全部字段校验）。"""
    raw = manifest.get("fruits") or []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("manifest.fruits 必须是列表")
    records: List[FruitRecord] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"manifest.fruits[{index}] 必须是对象")
        try:
            records.append(FruitRecord.from_dict(dict(item)))
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"manifest.fruits[{index}] 字段不合法：{exc}") from exc
    return records


# --------------------------------------------------------------------------- #
# 报告装配
# --------------------------------------------------------------------------- #
def build_inspection_report(
    records: Sequence[FruitRecord],
    *,
    room_id: str = "R01",
    inspection_id: Optional[str] = None,
    created_at: Optional[str] = None,
    estimator: Optional[PowerLawWeightEstimator] = None,
    forecaster: Optional[LogisticGrowthForecaster] = None,
    config: Optional[Mapping[str, Any]] = None,
    horizon_days: Optional[int] = None,
) -> Dict[str, Any]:
    """估重 -> 预测 -> 汇总报告，返回全部中间产物（便于脚本与测试复用）。"""
    config = dict(config or {})
    estimator = estimator or PowerLawWeightEstimator(config or None)
    forecaster = forecaster or LogisticGrowthForecaster(config or None)

    weighted = estimator.estimate(list(records))
    horizon = forecaster.horizon_days if horizon_days is None else int(horizon_days)
    forecasts = forecaster.forecast(weighted, horizon)
    heatmap = forecaster.build_yield_heatmap(weighted, forecasts)

    stamp = created_at or datetime.now().isoformat(timespec="seconds")
    identifier = inspection_id or (
        f"INSP-{room_id}-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    )
    notes = (
        f"weight_model=PowerLawWeightEstimator(alpha={estimator.alpha:.4f}, "
        f"beta={estimator.beta:.4f}, occlusion_correction="
        f"{estimator.enable_occlusion_correction}); "
        f"forecast_model=LogisticGrowthForecaster(horizon={horizon}, "
        f"harvest_thresh={forecaster.harvest_ripeness_thresh:.2f})"
    )
    report = InspectionReport(
        inspection_id=identifier,
        room_id=room_id,
        created_at=stamp,
        fruits=weighted,
        forecasts=forecasts,
        notes=notes,
    )
    return {
        "report": report,
        "records": weighted,
        "forecasts": forecasts,
        "heatmap": heatmap,
        "details": [item.to_dict() for item in estimator.last_details],
        "schedule": [item.to_dict() for item in forecaster.last_schedule],
        "totals": forecaster.last_totals,
    }


# --------------------------------------------------------------------------- #
# 端到端入口
# --------------------------------------------------------------------------- #
def run_downstream(
    manifest: Union[str, Path, Mapping[str, Any]],
    output: Union[str, Path] = "outputs",
    *,
    config_path: Union[str, Path] = "configs/pipeline.yaml",
    config: Optional[Mapping[str, Any]] = None,
    estimator: Optional[PowerLawWeightEstimator] = None,
    forecaster: Optional[LogisticGrowthForecaster] = None,
    inspection_id: Optional[str] = None,
    created_at: Optional[str] = None,
    room_id: Optional[str] = None,
    write_plots: bool = True,
) -> Dict[str, Any]:
    """读取清单 -> 估重 -> 预测 -> 导出报告与两张图表。"""
    config_data = dict(config) if config is not None else load_downstream_config(config_path)
    manifest_data = load_manifest(manifest)
    records = records_from_manifest(manifest_data)

    resolved_room = (
        room_id
        or str(manifest_data.get("room_id") or "")
        or str((config_data.get("tracking") or {}).get("room_id", "R01"))
    )
    result = build_inspection_report(
        records,
        room_id=resolved_room,
        inspection_id=inspection_id,
        created_at=created_at,
        estimator=estimator,
        forecaster=forecaster,
        config=config_data,
    )

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = result["report"].save_json(out_dir / "inspection_report.json")

    curve_path: Optional[Path] = None
    heatmap_path: Optional[Path] = None
    if write_plots:
        curve = draw_yield_curve(result["forecasts"], result["totals"])
        curve_path = save_image(out_dir / "yield_forecast_curve.png", curve)
        heat = draw_yield_heatmap(result["heatmap"])
        heatmap_path = save_image(out_dir / "yield_heatmap.png", heat)

    totals = result["totals"]
    lines = [
        "============ 下游估重与产量预测摘要 ============",
        f"清单果数        : {len(records)}",
        "估重模型        : PowerLawWeightEstimator (遮挡补全 + 分层尺度)",
        f"当日可采收      : {_fmt_window(totals.get('today', {}))}",
        f"未来 7 天累计   : {_fmt_window(totals.get('next_7_days', {}))}",
        f"未来 14 天累计  : {_fmt_window(totals.get('next_14_days', {}))}",
        f"未成熟(>14d)    : {totals.get('unharvested_fruit', 0)} 颗",
        f"巡检报告        : {report_path}",
        f"产量曲线        : {curve_path or '未输出'}",
        f"空间热力图      : {heatmap_path or '未输出'}",
        "================================================",
    ]
    return {
        "report": result["report"],
        "report_path": report_path,
        "curve_path": curve_path,
        "heatmap_path": heatmap_path,
        "forecasts": result["forecasts"],
        "heatmap": result["heatmap"],
        "details": result["details"],
        "schedule": result["schedule"],
        "totals": totals,
        "summary": "\n".join(lines),
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="下游物理估重 + 7~14 天产量预测 + 报告/图表导出"
    )
    parser.add_argument(
        "--manifest", default="outputs/fruits_manifest.json",
        help="Step 4 产出的标准化果实清单 JSON",
    )
    parser.add_argument("--output", default="outputs", help="输出目录")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置路径")
    parser.add_argument("--inspection-id", default=None, help="覆盖巡检批次编号")
    parser.add_argument("--room-id", default=None, help="覆盖房间编号")
    parser.add_argument("--no-plots", action="store_true", help="只导出报告，不绘制图表")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    result = run_downstream(
        args.manifest,
        args.output,
        config_path=args.config,
        inspection_id=args.inspection_id,
        room_id=args.room_id,
        write_plots=not args.no_plots,
    )
    print(result["summary"])


if __name__ == "__main__":
    main()
