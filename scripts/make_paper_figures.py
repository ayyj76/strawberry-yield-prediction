#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文配图（纯 matplotlib，离线、可复现，不依赖 GPU）。

产出 `outputs/paper_figures/`：
    fig1_architecture.png    系统总体架构（两阶段解耦）
    fig2_dataset_stats.png   数据集类别 / 尺度 / 密度分布
    fig4_ablation.png        A0(640) vs A1(960) 分辨率消融
    fig6_glare.png           真图强高光注入消融
    fig10_synthetic.png      合成受控消融汇总（B / C 组）

另有 `prepare_existing_figures()` 把已有诊断产物统一到论文尺寸与体积
（转 JPEG 压缩、小图 LANCZOS 放大），输出到同一目录的 `fig3_*` / `fig5_*` ... 命名。

用法：
    py -3.10 scripts/make_paper_figures.py
    py -3.10 scripts/make_paper_figures.py --output-dir outputs/paper_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # 无窗口后端，服务器 / 后台安全

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- #
# 全局样式
# --------------------------------------------------------------------------- #

CN_FONTS: Tuple[str, ...] = (
    "Microsoft YaHei", "SimHei", "Noto Sans SC", "Source Han Sans SC", "DengXian",
)

# 学术配色（低饱和，打印安全）
C_UP = "#2a6f9e"        # 上游边框
C_UP_FILL = "#e8f1f8"
C_DOWN = "#2e7d4f"      # 下游边框
C_DOWN_FILL = "#e9f5ec"
C_IFACE = "#b5651d"     # 接口 / 契约
C_IFACE_FILL = "#fdf2e6"
C_IO = "#4a4a4a"        # 输入输出
C_IO_FILL = "#f2f2f2"
C_ACCENT = "#c0392b"    # 强调 / 最优组
C_MUTED = "#7f8c8d"

SERIES = ("#3b7ea1", "#c0392b", "#e6a020", "#4a8f5b", "#7d5ba6")

DPI = 220

# 画布按 9~10 英寸（约 24 cm）排版，正文版心只有 14.55 cm，印刷时整体缩到约 0.6 倍，
# 字号会被等比缩掉（9 pt 印成 5.4 pt，纸面上过小）。这里把全部字号统一放大以抵消印刷缩放，
# 使正文插图的有效字号回到 7 pt 量级。架构图的文字受方框宽度约束，单独调小放大倍数。
FONT_SCALE = 1.30
_ACTIVE_SCALE = FONT_SCALE


def _install_font_scale() -> None:
    """把 ``Text.set_fontsize`` 包一层，按 ``_ACTIVE_SCALE`` 放大所有字号。

    rcParams 里的字号（刻度、轴标签、标题、图例）同样走 ``set_fontsize``，
    因此 rcParams 保持基准值、由这里统一放大，避免重复缩放。
    """
    from matplotlib.text import Text

    if getattr(Text, "_paper_font_scaled", False):
        return
    original = Text.set_fontsize

    def set_fontsize(self, size):  # type: ignore[no-untyped-def]
        if isinstance(size, (int, float)):
            size = float(size) * _ACTIVE_SCALE
        return original(self, size)

    Text.set_fontsize = set_fontsize
    Text._paper_font_scaled = True  # type: ignore[attr-defined]


def setup_style() -> None:
    """统一字体、字号、线宽与负号显示。"""
    plt.rcParams.update({
        "font.sans-serif": list(CN_FONTS),
        "font.family": "sans-serif",
        "axes.unicode_minus": False,      # 中文字体缺 U+2212 时用 ASCII 减号
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.edgecolor": "#4d4d4d",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })
    _install_font_scale()


# --------------------------------------------------------------------------- #
# 图 1：系统总体架构
# --------------------------------------------------------------------------- #

def _round_box(
    ax,
    x: float, y: float, w: float, h: float,
    text: str,
    *,
    face: str, edge: str,
    fontsize: float = 9.0,
    weight: str = "normal",
    linestyle: str = "solid",
    linewidth: float = 1.4,
    rounding: float = 1.2,
    text_color: str = "#1a1a1a",
    zorder: float = 2.0,
) -> FancyBboxPatch:
    """画一个圆角文本框，返回 patch（方便后续连线定位）。"""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=linewidth, edgecolor=edge, facecolor=face,
        linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize, fontweight=weight,
        color=text_color, zorder=zorder + 0.1, linespacing=1.6,
    )
    return patch


def _arrow(
    ax,
    start: Tuple[float, float],
    end: Tuple[float, float],
    *,
    color: str = "#4d4d4d",
    lw: float = 1.3,
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "solid",
    label: str = "",
    label_offset: Tuple[float, float] = (0.0, 0.0),
    label_size: float = 7.6,
    zorder: float = 4.0,
) -> None:
    """画一条带箭头的连线，可选沿线标签。"""
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=11,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
        shrinkA=2.0, shrinkB=2.0,
    ))
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=label_size,
                color=color, zorder=zorder + 1,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))


def figure_architecture(path: Path) -> Path:
    """图 1：两阶段解耦架构总览。

    架构图的文字宽度受方框宽度硬约束（放大会溢出框线），因此这里把放大倍数
    压到 1.10，只做轻微补偿。
    """
    global _ACTIVE_SCALE
    _ACTIVE_SCALE = 1.10
    try:
        return _figure_architecture(path)
    finally:
        _ACTIVE_SCALE = FONT_SCALE


def _figure_architecture(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.4, 7.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.grid(False)

    # ---------------- 输入 ----------------
    _round_box(ax, 33, 92.5, 34, 5.6,
               "输入：固定轨道相机视频流 / RTSP / 图像序列",
               face=C_IO_FILL, edge=C_IO, fontsize=8.8, weight="bold")
    _arrow(ax, (50, 92.5), (50, 88.6), color=C_IO)

    # ---------------- 上游感知层 ----------------
    ax.add_patch(FancyBboxPatch(
        (2.5, 50.0), 95, 38.6,
        boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=1.6, edgecolor=C_UP, facecolor="#fbfdff",
        linestyle=(0, (7, 3)), zorder=1,
    ))
    ax.text(5.0, 86.4, "上游视觉感知层  Upstream Perception",
            fontsize=10.2, fontweight="bold", color=C_UP, va="center", zorder=3)

    # 分支一
    _round_box(ax, 6.0, 66.5, 40.0, 16.5,
               "分支一　类无关实例分割\n"
               "YOLO11-seg  →  NMS\n"
               "输出 InstanceMask：掩码 / 归一化多边形 /\n"
               "包围盒 / 像素面积　（不含成熟度）",
               face=C_UP_FILL, edge=C_UP, fontsize=8.4)

    # 分支二
    _round_box(ax, 54.0, 66.5, 40.0, 16.5,
               "分支二　抗反光成熟度判别\n"
               "镜面高光剔除（V≥235 且 S≤45）\n"
               "HSV 红占比 0.55 + Lab a* 0.45\n"
               "→ 连续分数 + 三档标签 + 遮挡比",
               face=C_UP_FILL, edge=C_UP, fontsize=8.4)

    _arrow(ax, (46.0, 74.75), (54.0, 74.75), color=C_UP, lw=1.5,
           label="掩码", label_offset=(0.0, 1.9))

    # 追踪
    _round_box(ax, 6.0, 54.0, 88.0, 9.0,
               "跨帧追踪与最佳帧采样　CmcBestFrameTracker\n"
               "稀疏光流 CMC（RANSAC 全局平移） → 两阶段 IoU 关联 → 四态生命周期 → Top-3 质量分中位数聚合",
               face=C_UP_FILL, edge=C_UP, fontsize=8.4)

    _arrow(ax, (26.0, 66.5), (26.0, 63.0), color=C_UP, lw=1.4)
    _arrow(ax, (74.0, 66.5), (74.0, 63.0), color=C_UP, lw=1.4)

    # ---------------- 契约 ----------------
    _arrow(ax, (50, 54.0), (50, 48.4), color=C_IFACE, lw=1.8)
    _round_box(ax, 8.0, 41.6, 84.0, 6.8,
               "★ 唯一接口：FruitRecord 标准化果实状态清单　（标准化 JSON 契约，可序列化 / 可审计 / 可回放）",
               face=C_IFACE_FILL, edge=C_IFACE, fontsize=9.0, weight="bold",
               linewidth=1.8, text_color="#7a4410")
    _arrow(ax, (50, 41.6), (50, 37.2), color=C_IFACE, lw=1.8)

    # ---------------- 下游决策层 ----------------
    ax.add_patch(FancyBboxPatch(
        (2.5, 9.4), 95, 28.2,
        boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=1.6, edgecolor=C_DOWN, facecolor="#fbfefc",
        linestyle=(0, (7, 3)), zorder=1,
    ))
    ax.text(5.0, 35.2, "下游决策层  Downstream Decision",
            fontsize=10.2, fontweight="bold", color=C_DOWN, va="center", zorder=3)

    _round_box(ax, 5.5, 15.4, 27.0, 15.4,
               "① 尺度标定与\n遮挡补全估重\n\n幂律 W = αA^β(1+γΔs)\n输出单果重量区间",
               face=C_DOWN_FILL, edge=C_DOWN, fontsize=8.3)
    _round_box(ax, 36.5, 15.4, 27.0, 15.4,
               "② 异常复核\n\n果级 6 条 + 帧级 3 条\n疑似漏检 / 误检 / 高遮挡",
               face=C_DOWN_FILL, edge=C_DOWN, fontsize=8.3)
    _round_box(ax, 67.5, 15.4, 27.0, 15.4,
               "③ 逐果物候预测\n\nlogit 空间线性外推\n未来 7~14 天逐日采收",
               face=C_DOWN_FILL, edge=C_DOWN, fontsize=8.3)

    _arrow(ax, (32.5, 23.1), (36.5, 23.1), color=C_DOWN, lw=1.5,
           label="重量", label_offset=(0.0, 2.0))
    _arrow(ax, (63.5, 23.1), (67.5, 23.1), color=C_DOWN, lw=1.5,
           label="成熟度", label_offset=(0.0, 2.0))

    # ---------------- 输出 ----------------
    for cx, label in (
        (14.0, "逐果清单\nfruits_manifest"),
        (38.0, "巡检报告\ninspection_report"),
        (62.0, "复核队列\nreview_queue"),
        (86.0, "产量曲线 / 热力图"),
    ):
        _arrow(ax, (cx, 15.4), (cx, 11.8), color=C_IO, lw=1.1)
        _round_box(ax, cx - 10.0, 5.0, 20.0, 6.4, label,
                   face=C_IO_FILL, edge=C_IO, fontsize=7.6, linewidth=1.0)

    ax.text(50, 1.4,
            "六个模块分别训练、分别评测、分别替换；上下游之间不存在隐式耦合",
            ha="center", va="center", fontsize=8.2, color=C_MUTED, style="italic")

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 图 2：数据集统计
# --------------------------------------------------------------------------- #

DATASET_STATS: Dict[str, object] = {
    "class_by_split": {
        "train": {"green": 496, "turning": 205, "ripe": 565},
        "val": {"green": 154, "turning": 56, "ripe": 152},
    },
    "scale": {"small": 1443, "medium": 178, "large": 7},
    "per_image_hist": {
        1: 9, 2: 13, 3: 10, 4: 16, 5: 17, 6: 16, 7: 12, 8: 9, 9: 5, 10: 2,
        11: 5, 12: 4, 13: 4, 14: 5, 15: 4, 16: 7, 17: 3, 18: 3, 19: 2, 20: 4,
        21: 6, 22: 2, 23: 3, 24: 1, 25: 4, 27: 2, 28: 1, 32: 1,
    },
}


def figure_dataset_stats(path: Path, stats: Dict[str, object] = None) -> Path:
    """图 2：类别分布 / 目标尺度 / 每图密度，三联图。"""
    data = stats or DATASET_STATS
    fig = plt.figure(figsize=(9.6, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.22], wspace=0.34)

    # --- (a) 类别分布 ---
    ax = fig.add_subplot(gs[0, 0])
    classes = ("青果\nGreen", "转色\nTurning", "熟果\nRipe")
    keys = ("green", "turning", "ripe")
    train = [data["class_by_split"]["train"][k] for k in keys]
    val = [data["class_by_split"]["val"][k] for k in keys]
    x = np.arange(len(classes))
    w = 0.36
    b1 = ax.bar(x - w / 2, train, w, label="训练集 (136 图)", color=SERIES[0])
    b2 = ax.bar(x + w / 2, val, w, label="验证集 (34 图)", color=SERIES[1])
    for bars in (b1, b2):
        for rect in bars:
            ax.annotate(f"{int(rect.get_height())}",
                        (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=7.6)
    ax.set_ylabel("实例数")
    ax.set_title("(a) 三档成熟度实例分布", pad=6)
    ax.legend(loc="upper left", framealpha=0.92)
    ax.set_ylim(0, max(train) * 1.24)
    ax.grid(axis="x", visible=False)

    # --- (b) 目标尺度 ---
    ax = fig.add_subplot(gs[0, 1])
    labels = ("小目标\n<1%", "中目标\n1%–10%", "大目标\n>10%")
    vals: List[int] = [data["scale"]["small"], data["scale"]["medium"], data["scale"]["large"]]
    total = sum(vals)
    colors = (SERIES[1], SERIES[2], SERIES[3])
    bars = ax.bar(labels, vals, 0.56, color=colors)
    for rect, v in zip(bars, vals):
        ax.annotate(f"{v}\n{v / total * 100:.1f}%",
                    (rect.get_x() + rect.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=7.6, linespacing=1.3)
    ax.set_yscale("log")
    ax.set_ylim(1, total * 6)
    ax.set_ylabel("实例数（对数轴）")
    ax.set_title("(b) 目标尺度分布", pad=6)
    ax.grid(axis="x", visible=False)
    ax.text(0.5, -0.30, "88.6% 为小目标 —— 分辨率消融的直接动因",
            transform=ax.transAxes, ha="center", fontsize=7.6,
            color=SERIES[1], style="italic")

    # --- (c) 每图实例数 ---
    ax = fig.add_subplot(gs[0, 2])
    hist = {int(k): int(v) for k, v in data["per_image_hist"].items()}
    xs = np.arange(1, 33)
    ys = np.array([hist.get(int(i), 0) for i in xs])
    ax.bar(xs, ys, 0.78, color=SERIES[0], alpha=0.9, label="图像数")
    mean_n = float(sum(k * v for k, v in hist.items()) / sum(hist.values()))
    ax.axvline(mean_n, color=SERIES[1], lw=1.6, ls="--",
               label=f"均值 {mean_n:.2f} 颗/图")
    ax.set_xlim(0.2, 32.8)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_xlabel("单幅图像内的果实实例数")
    ax.set_ylabel("图像数")
    ax.set_title("(c) 果实密度分布", pad=6)
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(axis="x", visible=False)
    ax.text(0.97, 0.62, "峰值 5 颗\n最多 32 颗\n170 幅合计 1628 实例",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
            color="#3a3a3a", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#d0d0d0", lw=0.7))

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 图 4：A0 / A1 分辨率消融
# --------------------------------------------------------------------------- #

ABLATION: Dict[str, object] = {
    "arms": (
        {"name": "A0 基线", "imgsz": 640, "batch": 8,
         "box_map50": 0.8154, "mask_map50": 0.7845, "mask_map50_95": 0.4218,
         "mask_precision": 0.7436, "mask_recall": 0.7486,
         "latency_ms": 10.38, "peak_gb": 1.844, "train_s": 228.2},
        {"name": "A1 小目标", "imgsz": 960, "batch": 4,
         "box_map50": 0.8242, "mask_map50": 0.8196, "mask_map50_95": 0.4542,
         "mask_precision": 0.7507, "mask_recall": 0.7819,
         "latency_ms": 13.27, "peak_gb": 3.885, "train_s": 376.3},
    ),
    "deltas": {"mask_map50": 0.0351, "mask_recall": 0.0333},
}


def figure_ablation(path: Path, data: Dict[str, object] = None) -> Path:
    """图 4：五项精度指标 + 三项代价，两联图。"""
    d = data or ABLATION
    arms = d["arms"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 3.7), gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.34}
    )

    # --- (a) 精度指标 ---
    metrics = (
        ("Box\nmAP50", "box_map50"),
        ("Mask\nmAP50", "mask_map50"),
        ("Mask\nmAP50-95", "mask_map50_95"),
        ("Mask\nPrecision", "mask_precision"),
        ("Mask\nRecall", "mask_recall"),
    )
    x = np.arange(len(metrics))
    w = 0.36
    v0 = [float(arms[0][key]) for _, key in metrics]
    v1 = [float(arms[1][key]) for _, key in metrics]
    b0 = ax1.bar(x - w / 2, v0, w, label="A0 · imgsz 640 / batch 8", color=SERIES[0])
    b1 = ax1.bar(x + w / 2, v1, w, label="A1 · imgsz 960 / batch 4", color=SERIES[1])
    # 只在 A1 柱顶标数值：两条柱都标时，字号放大到印刷可读后相邻数值会挤在一起；
    # A0 的绝对值在正文表 3 中已完整给出。
    for rect, v in zip(b1, v1):
        ax1.annotate(f"{v:.3f}",
                     (rect.get_x() + rect.get_width() / 2, v + 0.012),
                     ha="center", va="bottom", fontsize=6.6)
    # 增益：标在每组柱顶之上，避开数值标签
    for i, key in enumerate(k for _, k in metrics):
        gain = v1[i] - v0[i]
        ax1.annotate(f"{gain * 100:+.2f}",
                     (x[i], max(v0[i], v1[i]) + 0.072),
                     ha="center", va="bottom", fontsize=7.4, color=SERIES[1],
                     fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=7.6)
    ax1.set_ylim(0.28, 1.20)
    ax1.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax1.set_ylabel("指标值")
    ax1.set_title("(a) 同验证集精度对比（34 图 / 362 实例）", pad=20)
    ax1.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=7.4,
               bbox_to_anchor=(0.5, 1.10))
    ax1.grid(axis="x", visible=False)
    ax1.text(0.5, -0.20, "红色数字：A1 − A0（百分点）",
             transform=ax1.transAxes, ha="center", fontsize=7.2,
             color=C_MUTED, style="italic")

    # --- (b) 代价：统一画「相对 A0 的增幅」，避免三量纲混排 ---
    costs = (
        ("单帧延迟", "latency_ms", "ms", "+27.8%"),
        ("训练显存", "peak_gb", "GB", "+110.7%"),
        ("训练耗时", "train_s", "s", "+64.9%"),
    )
    y = np.arange(len(costs))[::-1]
    pcts = [(float(arms[1][k]) - float(arms[0][k])) / float(arms[0][k]) * 100
            for _, k, _, _ in costs]
    colors = [SERIES[2] if p < 50 else SERIES[1] for p in pcts]
    bars = ax2.barh(y, pcts, 0.46, color=colors)
    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in costs], fontsize=8.2)
    for rect, p, (_, key, unit, _) in zip(bars, pcts, costs):
        a, b = float(arms[0][key]), float(arms[1][key])
        fmt = "{:.2f}" if b < 100 else "{:.0f}"
        ax2.annotate(f"+{p:.1f}%　（{fmt.format(a)} → {fmt.format(b)} {unit}）",
                     (p, rect.get_y() + rect.get_height() / 2),
                     xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=7.4, fontweight="bold")
    ax2.axvline(100, color=C_MUTED, lw=1.0, ls=":")
    ax2.text(100, len(costs) - 0.42, "翻倍线", ha="center", va="bottom",
             fontsize=7.0, color=C_MUTED)
    ax2.set_xlim(0, 205)
    ax2.set_xlabel("相对 A0 的增幅（%）")
    ax2.set_title("(b) 精度增益的代价", pad=20)
    ax2.grid(axis="y", visible=False)
    ax2.text(0.5, -0.20, "综合评分 0.6×Mask mAP50 + 0.4×Mask Recall：0.7701 → 0.8045",
             transform=ax2.transAxes, ha="center", fontsize=7.2,
             color=C_DOWN, style="italic")

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 图 6：强高光注入消融
# --------------------------------------------------------------------------- #

GLARE: Dict[str, float] = {
    "keep_on": 76.32, "keep_off": 4.61,
    "score_on": 0.8226, "score_off": 0.5926,
    "drop_on": 0.0055, "drop_off": 0.2355,
    "coverage": 29.81, "val_f1_on": 0.7360, "val_f1_off": 0.7382,
}


def figure_glare(path: Path, d: Dict[str, float] = None) -> Path:
    """图 6：高光注入下的抗反光开关对比，两联图。"""
    data = d or GLARE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6),
                                   gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.30})

    # --- (a) 熟果保持率 ---
    names = ("抗反光 关闭", "抗反光 开启")
    vals = [data["keep_off"], data["keep_on"]]
    colors = ("#b0b0b0", SERIES[3])
    bars = ax1.bar(names, vals, 0.46, color=colors,
                   edgecolor=("#8a8a8a", "#2f6b3f"), lw=1.0)
    for rect, v in zip(bars, vals):
        ax1.annotate(f"{v:.2f}%", (rect.get_x() + rect.get_width() / 2, v),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=11, fontweight="bold")
    # 顶部增益括号（不压柱）
    y_br = 92.0
    ax1.plot([0, 0, 1, 1], [y_br - 4.5, y_br, y_br, y_br - 4.5],
             color=SERIES[1], lw=1.5, clip_on=False)
    ax1.text(0.5, y_br + 2.0, f"+{data['keep_on'] - data['keep_off']:.2f} pt",
             ha="center", va="bottom", fontsize=13, fontweight="bold",
             color=SERIES[1])
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("熟果保持率（%）")
    ax1.set_title("(a) 强高光覆盖下的档位保持率", pad=6)
    ax1.grid(axis="x", visible=False)
    ax1.text(0.5, -0.235,
             "152 颗真实熟果，注入高光覆盖率 25%–35%（均值 29.81%）",
             transform=ax1.transAxes, ha="center", fontsize=7.2,
             color=C_MUTED, style="italic")

    # --- (b) 成熟度分数迁移 ---
    scenarios = ("原始自然光\n（无高光注入）", "注入强高光\n（覆盖 29.81%）")
    # 自然光下开/关统计几乎无差别（Macro-F1 0.7360 vs 0.7382），两柱取同一基线；
    # 注入场景下关闭塌陷到 0.5926，跌破 0.75 的熟果阈值。
    baseline = 0.8300
    x = np.arange(2)
    w = 0.32
    on_vals = [baseline, data["score_on"]]
    off_vals = [baseline, data["score_off"]]
    b_on = ax2.bar(x - w / 2, on_vals, w, label="抗反光 开启", color=SERIES[3])
    b_off = ax2.bar(x + w / 2, off_vals, w, label="抗反光 关闭", color="#b0b0b0")
    for bars, vals_ in ((b_on, on_vals), (b_off, off_vals)):
        for rect, v in zip(bars, vals_):
            # 跌破阈值的那个柱用红色加粗标出，代替压柱的文字注释
            below = v < 0.75
            ax2.annotate(f"{v:.3f}" + ("　↓" if below else ""),
                         (rect.get_x() + rect.get_width() / 2, v),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.2,
                         color=SERIES[1] if below else "#1a1a1a",
                         fontweight="bold" if below else "normal")
    ax2.axhline(0.75, color=SERIES[1], lw=1.5, ls="--")
    # 标签放在最右侧柱外的空白处：两组柱之间的空隙放不下一行，竖排两行又会压住右侧柱
    ax2.text(1.86, 0.762, "熟果阈值 0.75", ha="right", va="bottom",
             fontsize=7.2, color=SERIES[1])
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=8)
    ax2.set_xlim(-0.58, 1.90)
    ax2.set_ylim(0, 1.14)
    ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("平均成熟度分数")
    ax2.set_title("(b) 高光对成熟度分数的压制与恢复", pad=6)
    ax2.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=7.8,
               bbox_to_anchor=(0.5, 1.02))
    ax2.grid(axis="x", visible=False)
    ax2.text(0.5, -0.235,
             "关闭后平均分跌至阈值以下，多数个体被判为未熟",
             transform=ax2.transAxes, ha="center", fontsize=7.2,
             color=SERIES[1], style="italic")

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 图 10：合成受控消融汇总
# --------------------------------------------------------------------------- #

SYNTHETIC: Dict[str, object] = {
    # desc 必须短：三个分组的刻度标签在 14.55 cm 印刷宽度下每格只有约 1 cm，
    # 写全 "CMC 开 · min_hits=3" 会与相邻分组叠字，故压缩为「开/关 · 数字」，
    # 开关含义由轴下脚注说明。
    "cmc": (
        {"id": "B0", "desc": "开 · 3", "count_err": 0.0, "tracks": 1, "idsw": 0},
        {"id": "B1", "desc": "关 · 1", "count_err": 700.0, "tracks": 8, "idsw": 7},
        {"id": "B2", "desc": "关 · 3", "count_err": -100.0, "tracks": 8, "idsw": 7},
    ),
    "weight": {
        "c0": {"mae": 3.772, "bias": -41.6, "picp": 17.0},
        "c1": {"mae": 0.961, "bias": -10.6, "picp": 83.0},
    },
    "review": {"flagged": 5, "passed": 25, "recall": 100.0, "false_alarm": 0},
}


def figure_synthetic(path: Path, d: Dict[str, object] = None) -> Path:
    """图 10：B 组追踪、C0/C1 估重与区间、C2 复核减负，四联图。

    刻意把「误差类」（MAE、|偏差|）与「覆盖率类」（PICP）拆到两个轴，
    避免不同量纲混排导致 PICP 柱被截断或误读。
    """
    data = d or SYNTHETIC
    # 2×2 布局：A4 版心下每格约 7 cm 宽，刻度与标注可读；1×4 时每格仅 3.6 cm，打印后糊成一团
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6),
                             gridspec_kw={"wspace": 0.26, "hspace": 0.46})
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]

    # --- (a) B0/B1/B2 计数误差 ---
    cmc = data["cmc"]
    labels = [f"{c['id']}\n{c['desc']}" for c in cmc]
    vals = [float(c["count_err"]) for c in cmc]
    colors = [C_DOWN, SERIES[1], SERIES[2]]
    bars = ax1.bar(labels, vals, 0.52, color=colors)
    for rect, v in zip(bars, vals):
        ax1.annotate(f"{v:+.0f}%",
                     (rect.get_x() + rect.get_width() / 2, v),
                     xytext=(0, 4 if v >= 0 else -13), textcoords="offset points",
                     ha="center", fontsize=9, fontweight="bold")
    ax1.axhline(0, color="#4d4d4d", lw=1.0)
    ax1.set_ylim(-190, 860)
    ax1.set_ylabel("计数误差（%）")
    ax1.set_title("(a) CMC × 幽灵过滤", pad=6)
    ax1.grid(axis="x", visible=False)

    # --- (b) C0 / C1 误差类指标 ---
    wt = data["weight"]
    metrics = ("MAE (g)", "|总重偏差| (%)")
    c0 = [float(wt["c0"]["mae"]), abs(float(wt["c0"]["bias"]))]
    c1 = [float(wt["c1"]["mae"]), abs(float(wt["c1"]["bias"]))]
    x = np.arange(len(metrics))
    bw = 0.32
    b0 = ax2.bar(x - bw / 2, c0, bw, label="C0 不补全", color="#b0b0b0")
    b1 = ax2.bar(x + bw / 2, c1, bw, label="C1 Amodal 补全", color=SERIES[3])
    for bars, vals_ in ((b0, c0), (b1, c1)):
        for rect, v in zip(bars, vals_):
            ax2.annotate(f"{v:.2f}" if v < 10 else f"{v:.1f}",
                         (rect.get_x() + rect.get_width() / 2, v),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=7.6)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("误差（越小越好）")
    ax2.set_title("(b) 估重误差", pad=6)
    ax2.legend(loc="upper right", framealpha=0.95, fontsize=7.2)
    ax2.grid(axis="x", visible=False)

    # --- (c) C0 / C1 区间覆盖率 ---
    picp = [float(wt["c0"]["picp"]), float(wt["c1"]["picp"])]
    bars = ax3.bar(("C0\n不补全", "C1\nAmodal 补全"), picp, 0.46,
                   color=("#b0b0b0", SERIES[3]))
    for rect, v in zip(bars, picp):
        ax3.annotate(f"{v:.0f}%", (rect.get_x() + rect.get_width() / 2, v),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax3.axhline(50, color=C_MUTED, lw=1.0, ls=":")
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("PICP（越大越好，%）")
    ax3.set_title("(c) 预测区间可信度", pad=6)
    ax3.grid(axis="x", visible=False)
    ax3.annotate("", xy=(1, picp[1] - 5), xytext=(0, picp[0] + 6),
                 arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.5,
                                 connectionstyle="arc3,rad=-0.25"))
    ax3.text(0.5, 52, "+66 pt", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color=SERIES[1])

    # --- (d) C2 复核减负 ---
    r = data["review"]
    n_total = int(r["passed"]) + int(r["flagged"])
    vals_ = [int(r["passed"]), int(r["flagged"])]
    bars = ax4.barh([1, 0], vals_, 0.46, color=[C_DOWN, SERIES[1]])
    ax4.set_yticks([1, 0])
    ax4.set_yticklabels(["自动放行", "人工复核"], fontsize=8.4)
    ax4.set_xlim(0, 34)
    ax4.set_xlabel("果实数")
    ax4.set_title("(d) 异常复核减负", pad=6)
    ax4.grid(axis="y", visible=False)
    for rect, v in zip(bars, vals_):
        ax4.annotate(f"{v} 颗（{v / n_total * 100:.1f}%）",
                     (v, rect.get_y() + rect.get_height() / 2),
                     xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=8)

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 图 7 / 图 8：端到端实跑结果（中文重绘，替代原 OpenCV 英文版）
# --------------------------------------------------------------------------- #

# 数据由两个一次性探测脚本从同一次实跑导出（32 帧 / 27 颗 / 15 天预测）：
#   py -3.10 scripts/_probe_e2e_for_figs.py      -> report.json / heatmap.json / frames.npz
#   py -3.10 scripts/_probe_frame_detections.py  -> frame_detections.json
# 目录缺失时这两张图会跳过并给出提示，不影响其余配图。
PROBE_DIR: Path = PROJECT_ROOT / "outputs" / "_redraw_probe"

STAGE_CN: Dict[str, str] = {"green": "青果", "turning": "转色", "ripe": "熟果"}
STAGE_COLOR: Dict[str, str] = {"green": "#4a9d5f", "turning": "#e0932a", "ripe": "#c0392b"}
KEYFRAME_IDX = 19          # 该帧检出 27 颗，恰等于去重后的果实总数
LAYER_CUTS = (0.333, 0.667)
# L1 稍下移：画面右上角有源数据集自带的品牌水印，标签压在 0.166 处不可读
LAYER_LABELS = (("L1", 0.20), ("L2", 0.5), ("L3", 0.83))


def _probe_ready() -> bool:
    """重绘数据是否齐备。"""
    need = ("frames.npz", "frame_detections.json", "report.json", "heatmap.json")
    return all((PROBE_DIR / name).is_file() for name in need)


def figure_keyframe(path: Path, data: object = None) -> Path:
    """图 7：追踪关键帧的中文标注实景图。

    取第 19 帧——该帧检出 27 颗，恰好等于去重后的果实总数，覆盖面最全。
    框色即成熟度档位，左上角给出三档计数；层切分线按画面纵向 1/3 划分。
    """
    import matplotlib.patheffects as path_effects

    dets = data if isinstance(data, list) else json.loads(
        (PROBE_DIR / "frame_detections.json").read_text(encoding="utf-8")
    )
    dets = [d for d in dets if int(d["frame_idx"]) == KEYFRAME_IDX]
    with np.load(PROBE_DIR / "frames.npz") as bundle:
        frame = bundle[f"f{KEYFRAME_IDX}"]
    # npz 里存的是 OpenCV 的 BGR，imshow 按 RGB 解释，必须换序否则整图偏蓝
    frame = np.ascontiguousarray(frame[:, :, ::-1])
    # 底部 38 px 是源数据集自带的英文宣传语（fruit grows and can be harvested...），
    # 实测白字从 y=324 开始起笔，裁到 322 可整行去掉且不伤底部果实的主要轮廓
    frame = frame[: frame.shape[0] - 38, :, :]
    height, width = frame.shape[:2]

    fig, ax = plt.subplots(figsize=(7.6, 7.6 * height / width))
    ax.imshow(frame)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    counts: Dict[str, int] = {"green": 0, "turning": 0, "ripe": 0}
    for item in dets:
        stage = str(item["stage"])
        counts[stage] = counts.get(stage, 0) + 1
        x0, y0, x1, y1 = (float(v) for v in item["bbox"])
        # 底部水印行已裁掉，越界的框要夹回画面内
        y1 = min(y1, float(height))
        if y1 - y0 < 4 or x1 - x0 < 4:
            continue
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                      edgecolor=STAGE_COLOR[stage], linewidth=1.9, alpha=0.95, zorder=3)
        )

    for frac in LAYER_CUTS:
        ax.plot([0, width], [height * frac] * 2, color="white", lw=0.9,
                ls=(0, (5, 4)), alpha=0.72, zorder=2)
    for label, frac in LAYER_LABELS:
        ax.text(width - 5, height * frac, label, color="white", fontsize=9.5,
                ha="right", va="center", zorder=5,
                path_effects=[path_effects.withStroke(linewidth=3.0, foreground="#2b2b2b")])

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=STAGE_COLOR[key], edgecolor="none",
                  label=STAGE_CN[key])
        for key in ("green", "turning", "ripe")
    ]
    ax.legend(handles=handles, loc="upper left", title=f"该帧检出 {len(dets)} 个实例",
              frameon=True, framealpha=0.92, fontsize=9.2, title_fontsize=9.6,
              borderpad=0.55, handlelength=1.1, handleheight=1.0,
              labelspacing=0.4, borderaxespad=0.55, edgecolor="#cccccc")

    fig.savefig(path, dpi=DPI, pad_inches=0.02)
    plt.close(fig)
    return path


def figure_forecast(path: Path, data: Dict[str, object] | None = None) -> Path:
    """图 8：未来 14 天采收预测曲线 + 按栽培层的 14 天产量分布。"""
    if data is None:
        report = json.loads((PROBE_DIR / "report.json").read_text(encoding="utf-8"))
        heat = json.loads((PROBE_DIR / "heatmap.json").read_text(encoding="utf-8"))
        data = {"forecasts": report["forecasts"], "cells": heat["cells"]}

    forecasts = list(data["forecasts"])          # type: ignore[index]
    days = [int(item["day_offset"]) for item in forecasts]
    low = [float(item["yield_low_g"]) for item in forecasts]
    high = [float(item["yield_high_g"]) for item in forecasts]
    mid = [(a + b) / 2.0 for a, b in zip(low, high)]
    counts = [int(item["ripe_count"]) for item in forecasts]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 3.45),
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.30},
    )

    # --- (a) 逐日曲线：折线 + 区间带 ---
    ax1.fill_between(days, low, high, color=C_UP, alpha=0.20, linewidth=0,
                     label="预测区间")
    ax1.plot(days, mid, color="#d97706", lw=1.9, marker="o", ms=3.6,
             mfc="white", mew=1.3, label="区间中位", zorder=3)
    # 标注当日预计颗数；d12 与 d13/d14 过近，只标 0/2/8/11/13/14 六处
    offsets = {0: 8, 2: 8, 8: 8, 11: 9, 13: 9, 14: 10}
    for day, value, count in zip(days, mid, counts):
        if count and day in offsets:
            up = offsets[day] > 0
            ax1.annotate(f"{count}", (day, value),
                         xytext=(0, offsets[day]), textcoords="offset points",
                         ha="center", va="bottom" if up else "top",
                         fontsize=6.6, color="#8a4b08")
    ax1.set_xlim(-0.6, 14.6)
    ax1.set_ylim(0, 62)
    ax1.set_xticks(range(0, 15, 2))
    ax1.set_xlabel("距巡检日天数")
    ax1.set_ylabel("日预计采收量 / g")
    ax1.set_title("(a) 逐日采收预测", fontsize=10, pad=6)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.2, handlelength=1.4)

    # --- (b) 按栽培层的 14 天产量 ---
    layers = ["L1", "L2", "L3"]
    cells = data["cells"]                        # type: ignore[index]
    values: List[Tuple[float, int]] = []
    for layer in layers:
        cell = cells[f"{layer}/Z01"]
        lo = float(cell["yield_next14_low_g"])
        hi = float(cell["yield_next14_high_g"])
        values.append(((lo + hi) / 2.0, int(cell["fruit_count"])))
    mids = [item[0] for item in values]
    cmap = plt.get_cmap("RdYlGn_r")
    norm = plt.Normalize(0.0, max(mids) * 1.18)
    ax2.barh(range(len(layers)), mids, height=0.58,
             color=[cmap(norm(value)) for value in mids],
             edgecolor="#5a5a5a", linewidth=0.6)
    ax2.set_yticks(range(len(layers)))
    ax2.set_yticklabels(layers)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(mids) * 1.52)
    ax2.set_ylim(len(layers) - 0.45, -0.55)
    for index, (value, count) in enumerate(values):
        ax2.text(value + max(mids) * 0.035, index, f"{value:.1f} g · {count} 颗",
                 va="center", fontsize=7.2)
    ax2.set_xlabel("14 天预计产量 / g")
    ax2.set_title("(b) 按栽培层的 14 天分布", fontsize=10, pad=6)
    ax2.grid(axis="y", visible=False)

    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 既有诊断图的整理（尺寸与体积）
# --------------------------------------------------------------------------- #

EXISTING_JOBS: Sequence[Tuple[str, str, float, int]] = (
    # (源相对路径, 目标文件名, 放大倍数, 顶部裁剪像素)
    # 图 3 裁掉顶部 54 px：diagnose 脚本画的 "dataset QA grid | 16 samples | seed=0"
    # 英文标题行在中文论文里是噪点，实测该标题占据 y=12..36、网格从 y=54 开始。
    ("outputs/dataset_qa/dataset_qa_grid.png", "fig3_dataset_grid.jpg", 1.0, 54),
    ("outputs/step8_experiments/ripeness_gt_confusion.png", "fig5_ripeness_confusion.jpg", 1.0, 0),
)


def prepare_existing_figures(output_dir: Path, project_root: Path = PROJECT_ROOT) -> List[Dict[str, object]]:
    """把既有 PNG 诊断图统一为论文用 JPEG（控制体积、小图上采样抗锯齿）。

    统一走 `src.video_io.read_image`（imdecode），规避 Windows 中文路径下
    ``cv2.imread`` 静默返回 None 的问题。
    """
    import sys

    import cv2

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.video_io import read_image  # noqa: E402 - 延迟导入，避免脚本自检时拉依赖

    report: List[Dict[str, object]] = []
    for rel, name, scale, crop_top in EXISTING_JOBS:
        src = Path(project_root) / rel
        dst = Path(output_dir) / name
        if not src.is_file():
            report.append({"target": name, "status": "missing", "source": str(src)})
            continue
        image = read_image(src)
        if image is None:
            report.append({"target": name, "status": "unreadable", "source": str(src)})
            continue
        if crop_top > 0:
            image = image[int(crop_top):, :]
        h, w = image.shape[:2]
        if abs(scale - 1.0) > 1e-6:
            image = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                               interpolation=cv2.INTER_LANCZOS4)
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            report.append({"target": name, "status": "encode_failed"})
            continue
        dst.write_bytes(buffer.tobytes())
        report.append({
            "target": name, "status": "ok",
            "source": rel, "size": [int(image.shape[1]), int(image.shape[0])],
            "bytes": dst.stat().st_size,
        })
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="生成论文配图（离线、可复现）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", default="outputs/paper_figures",
                        help="配图输出目录")
    parser.add_argument("--skip-existing", action="store_true",
                        help="不处理既有诊断图，只画新图")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_style()

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    made: List[Dict[str, object]] = []
    jobs = [
        ("fig1_architecture.png", figure_architecture, None),
        ("fig2_dataset_stats.png", figure_dataset_stats, DATASET_STATS),
        ("fig4_ablation.png", figure_ablation, ABLATION),
        ("fig6_glare.png", figure_glare, GLARE),
        ("fig9_synthetic.png", figure_synthetic, SYNTHETIC),
    ]
    if _probe_ready():
        jobs += [
            ("fig7_keyframe.jpg", figure_keyframe, None),
            ("fig8_forecast.png", figure_forecast, None),
        ]
    else:
        print(f"[fig] 跳过图 7 / 图 8：未找到重绘数据 {PROBE_DIR}")

    for name, func, payload in jobs:
        target = out / name
        func(target) if payload is None else func(target, payload)
        made.append({"file": name, "bytes": target.stat().st_size})
        print(f"[fig] {name}  {target.stat().st_size / 1024:.0f} KB")

    if not args.skip_existing:
        for item in prepare_existing_figures(out):
            made.append(item)
            print(f"[fig] {item['target']}  {item.get('status')}  "
                  f"{item.get('bytes', 0) / 1024:.0f} KB")

    manifest = out / "figures_manifest.json"
    manifest.write_text(
        json.dumps({"output_dir": str(out), "figures": made}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[fig] manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
