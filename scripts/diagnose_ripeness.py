"""Step 7：真图抗反光消融与色彩标定诊断。

解决什么问题
------------
植物工厂强补光会在果面形成镜面高光，直接把「红色占比」拉低，导致熟果被判成
青果。Step 3 的 ``AntiGlareRipenessEstimator`` 用「V>=235 且 S<=45」剔除高光，
但**该阈值是否适配真实补光条件**需要拿真图验证。本脚本给出两件事：

1. **左右并排消融图**：同一张真实图片，左「关闭抗反光」/ 右「开启抗反光」，
   逐果标注阶段（G/T/R）、连续分数、差值 Δ 与果面高光占比，肉眼即可判断
   抗反光是否把「白色反光当成青果」的问题修掉；
2. **``ripeness_calibration_stats.json``**：高光占比、HSV 转红占比、Lab a*
   的分位数，成熟度分数在 ``green_max`` / ``turning_max`` 边界附近的聚集情况，
   并给出可直接抄进 ``configs/pipeline.yaml`` 的调参建议。

用法
----
    py -3.10 scripts/diagnose_ripeness.py \
        --source data/processed/agnostic_seg/images/val \
        --weights weights/yolo11n-seg.pt --max-images 4

核心函数 ``diagnose_ripeness(source, segmenter, config, ...)`` 支持注入任意
``BaseSegmenter``，因此单元测试可用 Mock 分割器完全离线运行。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.perception.ripeness import (  # noqa: E402
    AntiGlareRipenessEstimator,
    RipenessFeatures,
)
from src.perception.segmenter import (  # noqa: E402
    BaseSegmenter,
    YoloClassAgnosticSegmenter,
    load_pipeline_config,
)
from src.schemas import InstanceMask  # noqa: E402
from src.video_io import read_image, write_image  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
STAGE_COLORS = {
    "green": (60, 170, 60),
    "turning": (40, 165, 235),
    "ripe": (40, 40, 220),
}
STAGE_LETTER = {"green": "G", "turning": "T", "ripe": "R"}


# --------------------------------------------------------------------------- #
# 图像收集 / 高光统计
# --------------------------------------------------------------------------- #
def collect_images(source: Union[str, Path], limit: int = 0) -> List[Path]:
    """收集待诊断图片（单文件或目录递归），按路径排序保证可复现。"""
    path = Path(source)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"--source 不存在：{source}")
    images = sorted(
        (p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()),
        key=lambda item: str(item).lower(),
    )
    if limit and limit > 0:
        images = images[:limit]
    return images


def foreground_binary(
    mask: InstanceMask,
    frame_shape: Sequence[int],
    threshold: float = 0.5,
) -> Tuple[np.ndarray, str]:
    """取实例前景二值掩码（mask 优先，polygon 光栅化兜底），返回 ``(二值图, 来源)``。"""
    from src.perception.mask_utils import resolve_foreground  # 复用 Step 3 口径

    return resolve_foreground(mask, tuple(int(v) for v in frame_shape), float(threshold))


def glare_ratio(
    frame: np.ndarray,
    mask: InstanceMask,
    cfg: Mapping[str, Any],
    *,
    mask_binary_threshold: float = 0.5,
) -> float:
    """果面镜面高光像素占前景的比例（与分支 2 同一判据）。"""
    import cv2

    binary, _ = foreground_binary(mask, frame.shape[:2], mask_binary_threshold)
    total = int(np.count_nonzero(binary))
    if total <= 0:
        return 0.0
    hsv = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_BGR2HSV)
    v_min = float(cfg.get("glare_v_min", 235))
    s_max = float(cfg.get("glare_s_max", 45))
    highlight = (hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max) & binary
    return float(np.count_nonzero(highlight)) / float(total)


# --------------------------------------------------------------------------- #
# 单图消融
# --------------------------------------------------------------------------- #
def stage_from_score(score: float, green_max: float, turning_max: float) -> str:
    """按与分支 2 完全一致的分段把连续分数映射为 ``green`` / ``turning`` / ``ripe``。"""
    value = min(1.0, max(0.0, float(score)))
    if value < float(green_max):
        return "green"
    if value < float(turning_max):
        return "turning"
    return "ripe"


def analyze_image(
    image: np.ndarray,
    masks: Sequence[InstanceMask],
    features_off: Sequence[RipenessFeatures],
    features_on: Sequence[RipenessFeatures],
    cfg: Mapping[str, Any],
    name: str,
    *,
    mask_binary_threshold: float = 0.5,
) -> Dict[str, Any]:
    """对一张图的全部实例做「关闭 vs 开启抗反光」对照汇总（纯函数）。"""
    green_max = float(cfg.get("green_max", 0.35))
    turning_max = float(cfg.get("turning_max", 0.75))
    instances: List[Dict[str, Any]] = []
    for index, (mask, item_off, item_on) in enumerate(zip(masks, features_off, features_on)):
        stage_off = stage_from_score(item_off.ripeness_score, green_max, turning_max)
        stage_on = stage_from_score(item_on.ripeness_score, green_max, turning_max)
        instances.append(
            {
                "index": index,
                "bbox": [round(float(v), 1) for v in mask.bbox_xyxy],
                "glare_ratio": round(
                    glare_ratio(image, mask, cfg, mask_binary_threshold=mask_binary_threshold), 4
                ),
                "off": {
                    "stage": stage_off,
                    "score": round(item_off.ripeness_score, 4),
                    "hsv_red_ratio": round(item_off.hsv_red_ratio, 4),
                    "lab_a_score": round(item_off.lab_a_score, 4),
                    "valid_pixel_ratio": round(item_off.valid_pixel_ratio, 4),
                },
                "on": {
                    "stage": stage_on,
                    "score": round(item_on.ripeness_score, 4),
                    "hsv_red_ratio": round(item_on.hsv_red_ratio, 4),
                    "lab_a_score": round(item_on.lab_a_score, 4),
                    "valid_pixel_ratio": round(item_on.valid_pixel_ratio, 4),
                    "glare_fallback": bool(item_on.glare_fallback),
                    "erosion_fallback": bool(item_on.erosion_fallback),
                },
                "delta": round(item_on.ripeness_score - item_off.ripeness_score, 4),
                "stage_changed": stage_on != stage_off,
            }
        )
    return {"image": name, "instances": instances}


# --------------------------------------------------------------------------- #
# 统计与建议
# --------------------------------------------------------------------------- #
def _quantiles(values: Sequence[float], points: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)) -> Dict[str, float]:
    """线性插值分位数；空序列返回空字典。"""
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


def _boundary_band(scores: Sequence[float], threshold: float, band: float) -> int:
    """落在阈值附近 ±band 内的分数个数（边界聚集 = 判别不稳）。"""
    return sum(1 for score in scores if abs(float(score) - float(threshold)) <= band)


def suggest_threshold(scores: Sequence[float], threshold: float, band: float = 0.12) -> Optional[float]:
    """在阈值 ±band 内找 20 桶直方图的局部低谷，作为更稳的分界点建议。"""
    window = [float(s) for s in scores if abs(float(s) - float(threshold)) <= band]
    if len(window) < 12:
        return None
    counts, edges = np.histogram(np.asarray(window, dtype=float), bins=20, range=(threshold - band, threshold + band))
    if counts.size < 3:
        return None
    valleys = [
        (int(counts[i]), float((edges[i] + edges[i + 1]) / 2))
        for i in range(1, len(counts) - 1)
        if counts[i] <= counts[i - 1] and counts[i] <= counts[i + 1]
    ]
    if not valleys:
        return None
    _, position = min(valleys, key=lambda item: (item[0], abs(item[1] - threshold)))
    return round(position, 3)


def build_statistics(
    results: Sequence[Dict[str, Any]],
    cfg: Mapping[str, Any],
    *,
    band: float = 0.05,
) -> Dict[str, Any]:
    """汇总消融统计并生成 pipeline.yaml 调参建议（纯函数）。"""
    green_max = float(cfg.get("green_max", 0.35))
    turning_max = float(cfg.get("turning_max", 0.75))
    instances = [item for result in results for item in result["instances"]]
    total = len(instances)

    glare_values = [item["glare_ratio"] for item in instances]
    score_off = [item["off"]["score"] for item in instances]
    score_on = [item["on"]["score"] for item in instances]
    red_on = [item["on"]["hsv_red_ratio"] for item in instances]
    lab_on = [item["on"]["lab_a_score"] for item in instances]
    deltas = [item["delta"] for item in instances]

    stage_counts_on: Dict[str, int] = {}
    stage_counts_off: Dict[str, int] = {}
    for item in instances:
        stage_counts_on[item["on"]["stage"]] = stage_counts_on.get(item["on"]["stage"], 0) + 1
        stage_counts_off[item["off"]["stage"]] = stage_counts_off.get(item["off"]["stage"], 0) + 1

    changed = sum(1 for item in instances if item["stage_changed"])
    glare_fallback = sum(1 for item in instances if item["on"].get("glare_fallback"))
    erosion_fallback = sum(1 for item in instances if item["on"].get("erosion_fallback"))

    boundary_green = _boundary_band(score_on, green_max, band)
    boundary_turning = _boundary_band(score_on, turning_max, band)
    boundary_total = boundary_green + boundary_turning

    suggestions: List[Dict[str, Any]] = []
    if total == 0:
        suggestions.append(
            {
                "parameter": "-",
                "current": "-",
                "recommended": "-",
                "reason": "未检测到任何实例：请检查权重 / 置信度阈值 / 图片内容",
            }
        )
    else:
        glare_p50 = _quantiles(glare_values).get("p50", 0.0)
        glare_p95 = _quantiles(glare_values).get("p95", 0.0)
        if glare_p95 <= 0.02:
            suggestions.append(
                {
                    "parameter": "perception.ripeness.enable_anti_glare",
                    "current": True,
                    "recommended": True,
                    "reason": f"果面高光占比 p95={glare_p95:.3f}，当前图片反光很弱；保留抗反光不会有副作用",
                }
            )
        else:
            changed_ratio = (changed / total) if total else 0.0
            if changed_ratio < 0.05:
                reason = (
                    f"果面高光 p95={glare_p95:.3f}（存在少量镜面反光），"
                    "但本批样本阶段判定未被改变；保留开启，入企强补光场景需重点复测"
                )
            else:
                reason = (
                    f"果面高光占比 p50={glare_p50:.3f} / p95={glare_p95:.3f}，"
                    f"{changed}/{total} 个实例阶段被改变，务必保持开启"
                )
            suggestions.append(
                {
                    "parameter": "perception.ripeness.enable_anti_glare",
                    "current": True,
                    "recommended": True,
                    "reason": reason,
                }
            )

        if total and boundary_total / total > 0.30:
            for parameter, threshold, count in (
                ("perception.ripeness.green_max", green_max, boundary_green),
                ("perception.ripeness.turning_max", turning_max, boundary_turning),
            ):
                candidate = suggest_threshold(score_on, threshold, band=0.12)
                suggestions.append(
                    {
                        "parameter": parameter,
                        "current": round(threshold, 3),
                        "recommended": candidate if candidate is not None else round(threshold, 3),
                        "reason": (
                            f"{count}/{total} 个实例分数落在 ±{band} 边界带；"
                            + (
                                f"直方图低谷在 {candidate}"
                                if candidate is not None
                                else "样本不足，建议补采同类补光图片后再定"
                            )
                        ),
                    }
                )

        if total and changed / total > 0.20:
            suggestions.append(
                {
                    "parameter": "perception.ripeness.glare_v_min",
                    "current": cfg.get("glare_v_min", 235),
                    "recommended": round(min(250.0, float(cfg.get("glare_v_min", 235)) + 5), 1),
                    "reason": (
                        f"{changed}/{total} 个实例因抗反光改变阶段，若目视仍残留反光可上调 V 阈值，"
                        "同时观察 hsv_red_ratio 是否回升"
                    ),
                }
            )

        red_p50 = _quantiles(red_on).get("p50", 0.0)
        lab_p50 = _quantiles(lab_on).get("p50", 0.0)
        if total and red_p50 < 0.15 and lab_p50 < 0.40:
            suggestions.append(
                {
                    "parameter": "perception.ripeness.hsv_s_min",
                    "current": cfg.get("hsv_s_min", 60),
                    "recommended": max(20, int(float(cfg.get("hsv_s_min", 60)) * 0.8)),
                    "reason": (
                        f"HSV 转红占比 p50={red_p50:.3f}、Lab a* p50={lab_p50:.3f} 偏低，"
                        "可能是补光偏白导致饱和度不足，可略降 S 下限复测"
                    ),
                }
            )

        if total and glare_fallback / total > 0.05:
            suggestions.append(
                {
                    "parameter": "perception.ripeness.min_valid_pixel_ratio",
                    "current": cfg.get("min_valid_pixel_ratio", 0.15),
                    "recommended": round(max(0.05, float(cfg.get("min_valid_pixel_ratio", 0.15)) - 0.05), 2),
                    "reason": (
                        f"{glare_fallback}/{total} 个实例因剔除高光后有效像素过少触发安全回退，"
                        "说明反光面积过大，降低该阈值可减少回退（但需同步复核分数稳定性）"
                    ),
                }
            )

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "thresholds": {"green_max": green_max, "turning_max": turning_max, "boundary_band": band},
        "images": len(results),
        "instances": total,
        "glare_ratio_quantiles": _quantiles(glare_values),
        "score_quantiles": {"off": _quantiles(score_off), "on": _quantiles(score_on)},
        "delta_quantiles": _quantiles(deltas),
        "hsv_red_ratio_quantiles": _quantiles(red_on),
        "lab_a_score_quantiles": _quantiles(lab_on),
        "stage_counts": {"off": stage_counts_off, "on": stage_counts_on},
        "stage_changed": {"count": changed, "ratio": round(changed / total, 4) if total else 0.0},
        "boundary_concentration": {
            "green_max": boundary_green,
            "turning_max": boundary_turning,
            "ratio": round(boundary_total / total, 4) if total else 0.0,
        },
        "fallback": {
            "glare": glare_fallback,
            "erosion": erosion_fallback,
            "ratio": round(glare_fallback / total, 4) if total else 0.0,
        },
        "suggestions": suggestions,
        "per_image": list(results),
    }


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def _panel(
    image: np.ndarray,
    masks: Sequence[InstanceMask],
    features: Sequence[RipenessFeatures],
    glare: Sequence[float],
    title: str,
    width: int,
    green_max: float,
    turning_max: float,
    deltas: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """绘制单侧面板：原图 + 轮廓 + 逐果「阶段 分数（Δ）」。"""
    import cv2

    scale = width / float(image.shape[1])
    resized = cv2.resize(image, (width, max(1, int(round(image.shape[0] * scale)))))
    canvas = resized.copy()
    for index, (mask, feature) in enumerate(zip(masks, features)):
        stage = stage_from_score(feature.ripeness_score, green_max, turning_max)
        color = STAGE_COLORS[stage]
        points = np.array(
            [
                [int(round(x * scale)), int(round(y * scale))]
                for x, y in (mask.polygon or [])
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
        else:  # 无 polygon 通道时退回 bbox，保证仍然可见
            x1, y1, x2, y2 = (float(v) * scale for v in mask.bbox_xyxy)
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 2, cv2.LINE_AA)
        x1, y1 = (float(v) for v in mask.bbox_xyxy[:2])
        anchor = (max(2, int(x1 * scale)), max(14, int(y1 * scale) - 4))
        text = f"{index + 1}{STAGE_LETTER[stage]} {feature.ripeness_score:.2f}"
        if deltas is not None and index < len(deltas):
            text += f" D{deltas[index]:+.2f}"
        cv2.putText(canvas, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    header = np.full((30, width, 3), 250, dtype=np.uint8)
    cv2.putText(header, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    glare_text = f"glare p50={np.median(glare):.2f}" if glare else "glare n/a"
    cv2.putText(header, glare_text, (width - 150, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


# --------------------------------------------------------------------------- #
# 核心流程
# --------------------------------------------------------------------------- #
def diagnose_ripeness(
    source: Union[str, Path],
    segmenter: BaseSegmenter,
    config: Mapping[str, Any],
    output_dir: Union[str, Path],
    *,
    max_images: int = 4,
    max_instances: int = 6,
    band: float = 0.05,
    prefix: str = "",
) -> Dict[str, Any]:
    """对 ``source`` 中的真实图片执行抗反光消融诊断并落盘产物。

    参数
    ----
    source: 单张图片或图片目录。
    segmenter: 注入的分割器（真实 YOLO 或离线 Mock 均可）。
    config: 全局配置字典（读取 ``perception.ripeness`` 段）。
    output_dir: 产物目录；输出 ``ripeness_ablation.png`` 与
        ``ripeness_calibration_stats.json``。
    max_images: 最多渲染多少张对比图（统计仍覆盖全部已处理图片）。
    max_instances: 单图最多标注多少个实例（避免文字糊成一片）。
    """
    ripeness_cfg = dict(((config.get("perception") or {}).get("ripeness") or {}))
    seg_cfg = dict(((config.get("perception") or {}).get("segmentation") or {}))
    mask_threshold = float(seg_cfg.get("mask_binary_threshold", 0.5))
    off_cfg = _with_anti_glare(config, False)
    on_cfg = _with_anti_glare(config, True)
    estimator_off = AntiGlareRipenessEstimator(off_cfg)
    estimator_on = AntiGlareRipenessEstimator(on_cfg)

    images = collect_images(source)
    if not images:
        raise FileNotFoundError(f"未找到任何图片：{source}")

    results: List[Dict[str, Any]] = []
    panels: List[Tuple[np.ndarray, List[InstanceMask], List[RipenessFeatures], List[RipenessFeatures], List[float], str]] = []
    for frame_idx, image_path in enumerate(images):
        image = read_image(image_path)
        if image is None:
            continue
        masks = list(segmenter.segment(image, frame_idx))
        if not masks:
            continue
        masks = masks[:max_instances]
        features_off = [estimator_off.analyze(image, mask) for mask in masks]
        features_on = [estimator_on.analyze(image, mask) for mask in masks]
        glares = [
            glare_ratio(image, mask, ripeness_cfg, mask_binary_threshold=mask_threshold)
            for mask in masks
        ]
        results.append(
            analyze_image(
                image,
                masks,
                features_off,
                features_on,
                ripeness_cfg,
                image_path.name,
                mask_binary_threshold=mask_threshold,
            )
        )
        if len(panels) < max_images:
            panels.append((image, masks, features_off, features_on, glares, image_path.name))

    stats = build_statistics(results, ripeness_cfg, band=band)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    if panels:
        green_max = float(ripeness_cfg.get("green_max", 0.35))
        turning_max = float(ripeness_cfg.get("turning_max", 0.75))
        rows = []
        for image, masks, features_off, features_on, glares, name in panels:
            deltas = [
                float(on.ripeness_score) - float(off.ripeness_score)
                for off, on in zip(features_off, features_on)
            ]
            left = _panel(image, masks, features_off, glares, f"[OFF] {name}", 560, green_max, turning_max)
            right = _panel(
                image, masks, features_on, glares, f"[ON]  {name}", 560,
                green_max, turning_max, deltas=deltas,
            )
            height = max(left.shape[0], right.shape[0])
            if left.shape[0] < height:
                left = np.vstack([left, np.full((height - left.shape[0], 560, 3), 250, np.uint8)])
            if right.shape[0] < height:
                right = np.vstack([right, np.full((height - right.shape[0], 560, 3), 250, np.uint8)])
            rows.append(np.hstack([left, np.full((height, 6, 3), 255, np.uint8), right]))
        separator = 8
        height = sum(row.shape[0] for row in rows) + separator * (len(rows) - 1)
        canvas = np.full((height, rows[0].shape[1], 3), 255, np.uint8)
        top = 0
        for row in rows:
            canvas[top:top + row.shape[0]] = row
            top += row.shape[0] + separator
        write_image(target / f"{prefix}ripeness_ablation.png", canvas)

    stats["config_file"] = "configs/pipeline.yaml"
    stats["source"] = str(Path(source))
    stats["outputs"] = {
        "ablation_image": str(target / f"{prefix}ripeness_ablation.png") if panels else None,
        "stats_json": str(target / f"{prefix}ripeness_calibration_stats.json"),
    }
    (target / f"{prefix}ripeness_calibration_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def _with_anti_glare(config: Mapping[str, Any], enabled: bool) -> Dict[str, Any]:
    """复制配置并覆盖 ``perception.ripeness.enable_anti_glare``。"""
    payload = json.loads(json.dumps(config, default=float))
    perception = payload.setdefault("perception", {})
    ripeness = perception.setdefault("ripeness", {})
    ripeness["enable_anti_glare"] = bool(enabled)
    return payload


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="真实图片抗反光消融对比 + 成熟度阈值标定统计"
    )
    parser.add_argument("--source", required=True, help="图片或图片目录")
    parser.add_argument("--weights", default="weights/yolo11n-seg.pt", help="分割权重路径")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置")
    parser.add_argument("--output-dir", default="outputs/ripeness_diag", help="产物目录")
    parser.add_argument("--max-images", type=int, default=4, help="最多渲染多少张对比图")
    parser.add_argument("--max-instances", type=int, default=6, help="单图最多标注实例数")
    parser.add_argument("--band", type=float, default=0.05, help="边界带宽度")
    parser.add_argument("--device", default=None, help="覆盖 runtime.device")
    parser.add_argument("--conf", type=float, default=None, help="覆盖分割置信度阈值")
    return parser


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    runtime = config.setdefault("runtime", {})
    if args.device is not None:
        runtime["device"] = args.device
    if args.conf is not None:
        config.setdefault("perception", {}).setdefault("segmentation", {})["conf_threshold"] = args.conf

    weight_path = Path(args.weights)
    if not weight_path.is_file():
        raise SystemExit(
            f"权重不存在：{weight_path}\n请先运行 `py -3.10 scripts/setup_environment.py` 自动下载。"
        )
    segmenter = YoloClassAgnosticSegmenter(config)
    segmenter.load_weights(weight_path)

    stats = diagnose_ripeness(
        args.source,
        segmenter,
        config,
        args.output_dir,
        max_images=args.max_images,
        max_instances=args.max_instances,
        band=args.band,
    )
    print("============ 抗反光消融诊断 ============")
    print(f"图片 / 实例   : {stats['images']} / {stats['instances']}")
    print(f"高光占比分位  : {stats['glare_ratio_quantiles']}")
    print(f"阶段变化      : {stats['stage_changed']}")
    print(f"边界聚集      : {stats['boundary_concentration']}")
    for suggestion in stats["suggestions"]:
        print(f"[建议] {suggestion['parameter']}: {suggestion['current']} -> {suggestion['recommended']}")
        print(f"       {suggestion['reason']}")
    print(f"产物          : {stats['outputs']}")
    print("=======================================")
    return stats


if __name__ == "__main__":
    main()
