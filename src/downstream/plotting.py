"""产量图表绘制工具（纯 OpenCV，零 matplotlib 依赖）。

Step 5 首次实现于 ``scripts/infer_downstream.py``，Step 6 抽取到 ``src`` 层，
使全链路主调度器（``src/pipeline.py``）与下游脚本共用同一套已调优的版式，
避免两份绘图代码漂移。

两张报表：

* :func:`draw_yield_curve` —— 0~14 天日预计上市量折线 + 置信区间带，
  标注 7d / 14d 参考线与当日 / 7 天 / 14 天 / 全周期累计；
* :func:`draw_yield_heatmap` —— ``layer × zone`` 空间产量热力图 + 色标。

所有写盘一律走 :func:`save_image`（``imencode`` + ``Path.write_bytes``），
兼容 Windows 中文路径。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.schemas import DailyForecast
from src.video_io import write_image

__all__ = ["save_image", "draw_yield_curve", "draw_yield_heatmap"]


def save_image(path: Union[str, Path], image: np.ndarray) -> Path:
    """用 ``imencode`` + ``Path.write_bytes`` 写图，兼容 Windows 中文路径。"""
    return write_image(path, image)


def _fmt_g(value: float) -> str:
    """按量级自动选择 g / kg，保证图表文字简短。"""
    value = float(value)
    if abs(value) >= 1000.0:
        return f"{value / 1000.0:.2f} kg"
    return f"{value:.1f} g"


def _fmt_window(window: Mapping[str, Any]) -> str:
    """把 ``{count, yield_low_g, yield_high_g}`` 格式化为 ``n fruits, a-b g``。"""
    return (
        f"{int(window.get('count', 0))} fruits, "
        f"{float(window.get('yield_low_g', 0.0)):.1f}-"
        f"{float(window.get('yield_high_g', 0.0)):.1f} g"
    )


def _nice_axis(raw_max: float, target_ticks: int = 5) -> Tuple[float, float]:
    """把最大值向上取整到「好看」的刻度步长，返回 ``(y_max, step)``。"""
    raw = max(1e-6, float(raw_max))
    exponent = int(np.floor(np.log10(raw)))
    for exp in (exponent, exponent + 1, exponent + 2):
        base = 10.0 ** exp
        for mult in (1.0, 2.0, 2.5, 5.0):
            step = base * mult
            ticks = int(np.ceil(raw / step))
            if 3 <= ticks <= target_ticks:
                return float(step * ticks), float(step)
    step = 10.0 ** exponent
    return float(step * int(np.ceil(raw / step))), float(step)


def draw_yield_curve(
    forecasts: Sequence[DailyForecast],
    totals: Optional[Mapping[str, Any]] = None,
    size: Tuple[int, int] = (1140, 560),
) -> np.ndarray:
    """绘制 0~14 天日预计上市量折线 + 置信区间带（纯 OpenCV）。"""
    import cv2

    width, height = int(size[0]), int(size[1])
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    # 右侧预留 310px 放累计统计文本框，避免压住曲线与参考线标号
    left, right, top, bottom = 88, 310, 74, 70
    plot_w = max(1, width - left - right)
    plot_h = max(1, height - top - bottom)

    data = list(forecasts)
    if not data:
        data = [
            DailyForecast(day_offset=d, ripe_count=0, yield_low_g=0.0, yield_high_g=0.0)
            for d in range(15)
        ]
    days = [int(item.day_offset) for item in data]

    def px(day: int) -> int:
        span = max(1, days[-1] - days[0])
        return int(left + plot_w * (day - days[0]) / span)

    y_max, y_step = _nice_axis(max(float(item.yield_high_g) for item in data) * 1.08)
    tick_count = int(round(y_max / y_step))

    def py(value: float) -> int:
        return int(top + plot_h - plot_h * min(1.0, max(0.0, value) / y_max))

    # 网格与 y 轴刻度（整数 / 一位小数，避免出现 41、31 这类非整刻度）
    for i in range(tick_count + 1):
        value = y_step * i
        y = py(value)
        cv2.line(canvas, (left, y), (left + plot_w, y), (228, 228, 228), 1)
        label = f"{value:.0f}" if y_step >= 1.0 else f"{value:.2f}"
        cv2.putText(
            canvas, label, (left - 56, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1, cv2.LINE_AA,
        )
    cv2.putText(
        canvas, "grams / day", (12, top - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 90, 90), 1, cv2.LINE_AA,
    )

    # 7 / 14 天参考线（标签置于图顶，避免与 x 轴数字重叠）
    for ref_day, label in ((7, "7d"), (14, "14d")):
        if days[0] <= ref_day <= days[-1]:
            x = px(ref_day)
            for y in range(top, top + plot_h, 10):
                cv2.line(canvas, (x, y), (x, min(top + plot_h, y + 5)), (200, 200, 200), 1)
            cv2.putText(
                canvas, label, (x + 3 if ref_day < days[-1] else x - 26, top + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 130, 130), 1, cv2.LINE_AA,
            )

    # 置信区间带
    band_upper = [(px(d), py(float(item.yield_high_g))) for d, item in zip(days, data)]
    band_lower = [
        (px(d), py(float(item.yield_low_g))) for d, item in reversed(list(zip(days, data)))
    ]
    band = np.array(band_upper + band_lower, dtype=np.int32)
    if len(band) >= 3:
        cv2.fillPoly(canvas, [band], (226, 214, 190))

    # 折线与散点
    mid = [(px(d), py(0.5 * (item.yield_low_g + item.yield_high_g))) for d, item in zip(days, data)]
    if len(mid) >= 2:
        cv2.polylines(canvas, [np.array(mid, dtype=np.int32)], False, (0, 120, 235), 2, cv2.LINE_AA)
    for (x, y), item in zip(mid, data):
        cv2.circle(canvas, (x, y), 3, (0, 90, 200), -1, cv2.LINE_AA)
        if int(item.ripe_count) > 0:
            cv2.putText(
                canvas, str(int(item.ripe_count)), (x - 5, y - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 90, 200), 1, cv2.LINE_AA,
            )

    # 坐标轴
    cv2.line(canvas, (left, top), (left, top + plot_h), (120, 120, 120), 1)
    cv2.line(canvas, (left, top + plot_h), (left + plot_w, top + plot_h), (120, 120, 120), 1)
    for day in days:
        if day % 2 == 0 or day in (1, 7, 14):
            cv2.putText(
                canvas, str(day), (px(day) - 5, top + plot_h + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA,
            )
    cv2.putText(
        canvas, "day offset (0 = inspection day)", (left + plot_w // 2 - 100, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 90, 90), 1, cv2.LINE_AA,
    )

    # 标题与图例
    cv2.putText(
        canvas, "Strawberry Yield Forecast (Day 0-14)", (22, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2, cv2.LINE_AA,
    )
    cv2.line(canvas, (width - 250, 30), (width - 214, 30), (0, 120, 235), 2)
    cv2.putText(
        canvas, "mid", (width - 206, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA,
    )
    cv2.rectangle(canvas, (width - 160, 20), (width - 132, 38), (226, 214, 190), -1)
    cv2.putText(
        canvas, "CI band", (width - 126, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA,
    )

    # 累计总量文本框
    if totals:
        lines = [
            "Today      : " + _fmt_window(totals.get("today", {})),
            "Next 7 days: " + _fmt_window(totals.get("next_7_days", {})),
            "Next 14 d  : " + _fmt_window(totals.get("next_14_days", {})),
            "Total 0-14 : " + _fmt_window(totals.get("total", {})),
        ]
        box_w = 286
        box_h = 18 * len(lines) + 14
        x0 = width - box_w - 14
        y0 = 52
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (200, 200, 200), 1)
        for i, line in enumerate(lines):
            cv2.putText(
                canvas, line, (x0 + 10, y0 + 20 + 18 * i),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (60, 60, 60), 1, cv2.LINE_AA,
            )
    return canvas


def _heat_color(t: float) -> Tuple[int, int, int]:
    """热力配色：0 -> 绿，0.5 -> 黄，1 -> 红（BGR），线性插值。"""
    t = min(1.0, max(0.0, float(t)))
    low = np.array([70, 160, 70], dtype=np.float64)
    mid = np.array([60, 215, 235], dtype=np.float64)
    high = np.array([40, 40, 215], dtype=np.float64)
    if t <= 0.5:
        color = low + (mid - low) * (t / 0.5)
    else:
        color = mid + (high - mid) * ((t - 0.5) / 0.5)
    return int(color[0]), int(color[1]), int(color[2])


def draw_yield_heatmap(
    heatmap: Mapping[str, Any],
    field: str = "yield_next14_mid_g",
) -> np.ndarray:
    """绘制 ``layer × zone`` 空间产量热力图（纯 OpenCV，含色标）。"""
    import cv2

    layers = list(heatmap.get("layers") or ["L1"])
    zones = list(heatmap.get("zones") or ["Z01"])
    matrices = heatmap.get("matrices") or {}
    matrix = matrices.get(field) or [[0.0] * len(zones) for _ in layers]
    counts = matrices.get("fruit_count") or [[0] * len(zones) for _ in layers]

    cell_w, cell_h = 156, 94
    left, top, right, bottom = 96, 84, 168, 74
    title = "Yield Heatmap: Layer x Zone (14-day forecast)"
    # 标题宽度兜底：仅 1 个区段时格子区很窄，必须按标题实际宽度撑开画布
    title_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.66, 2)[0][0]
    width = max(left + right + cell_w * len(zones), title_w + 40)
    height = top + bottom + cell_h * len(layers)
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)

    vmax = max(1e-6, max(max(float(v) for v in row) for row in matrix))

    for r, layer in enumerate(layers):
        for c, zone in enumerate(zones):
            value = float(matrix[r][c])
            x1 = left + c * cell_w
            y1 = top + r * cell_h
            color = _heat_color(value / vmax)
            cv2.rectangle(
                canvas, (x1 + 3, y1 + 3), (x1 + cell_w - 6, y1 + cell_h - 6), color, -1
            )
            cv2.rectangle(
                canvas, (x1 + 3, y1 + 3), (x1 + cell_w - 6, y1 + cell_h - 6), (245, 245, 245), 1
            )
            text_color = (255, 255, 255) if value / vmax >= 0.55 else (35, 35, 35)
            cv2.putText(
                canvas, f"{value:.1f} g", (x1 + 14, y1 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, f"{int(counts[r][c])} fruits", (x1 + 14, y1 + 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA,
            )

    # 轴标签
    for c, zone in enumerate(zones):
        x = left + c * cell_w + cell_w // 2
        cv2.putText(
            canvas, str(zone), (x - 16, top - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA,
        )
    for r, layer in enumerate(layers):
        y = top + r * cell_h + cell_h // 2 + 6
        cv2.putText(
            canvas, str(layer), (left - 52, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1, cv2.LINE_AA,
        )
    cv2.putText(
        canvas, "layer", (16, top - 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 110, 110), 1, cv2.LINE_AA,
    )

    # 标题
    cv2.putText(
        canvas, title, (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.66, (40, 40, 40), 2, cv2.LINE_AA,
    )

    # 色标
    bar_x = min(width - 92, left + cell_w * len(zones) + 28)
    bar_y0, bar_h = top, cell_h * len(layers)
    bar_w = 26
    for i in range(bar_h):
        ratio = 1.0 - i / max(1, bar_h - 1)
        cv2.line(
            canvas, (bar_x, bar_y0 + i), (bar_x + bar_w, bar_y0 + i),
            _heat_color(ratio), 1,
        )
    cv2.rectangle(
        canvas, (bar_x, bar_y0), (bar_x + bar_w, bar_y0 + bar_h), (180, 180, 180), 1
    )
    cv2.putText(
        canvas, f"{vmax:.0f} g", (bar_x + bar_w + 6, bar_y0 + 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 80, 80), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "0 g", (bar_x + bar_w + 6, bar_y0 + bar_h - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 80, 80), 1, cv2.LINE_AA,
    )
    totals = heatmap.get("totals") or {}
    cv2.putText(
        canvas,
        f"Total 14d: {float(totals.get('yield_next14_low_g', 0.0)):.1f}-"
        f"{float(totals.get('yield_next14_high_g', 0.0)):.1f} g",
        (left, height - 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (70, 70, 70), 1, cv2.LINE_AA,
    )
    return canvas
