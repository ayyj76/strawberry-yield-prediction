"""Step 8：分支 2 真实三档成熟度 GT 评测与无泄漏阈值校准。

为什么需要这个脚本
------------------
Step 7 的抗反光消融只能证明「抗反光开关对分数有微小影响」，但**没有真值**，
无法回答「成熟度判别到底准不准」。Zenodo 6656332 的 labelme 原始标注恰好
带有 ``Green / Semi-Mature / Mature`` 三档人工标签，正好可以当 GT 用。

数据泄漏防线
------------
1. **划分完全冻结**：直接复用 Step 7 去重后的
   ``data/processed/agnostic_seg``（136 train / 34 val），不重新划分、不打乱；
2. **真值来自原始 labelme**：不读训练用的单类 YOLO 标签，避免「用训练目标当
   评测真值」；processed 图与 raw 图按 **文件摘要** 严格配对，摘要不一致直接跳过；
3. **阈值只在 train 上搜索**，搜索完固定拿到 val 上复测，val 不参与任何拟合；
4. 校准结果**不写入** ``configs/pipeline.yaml``，只在报告中给建议，
   既有 276 个测试依赖的 0.35 / 0.75 保持稳定。

评测内容
--------
* **默认阈值真值评测**：``green_max=0.35 / turning_max=0.75``，在 34 张 val
  上输出 Accuracy、Macro-F1、三类 P/R/F1 与 3×3 混淆矩阵（行 = 真值）；
* **合成强补光高光注入消融**：自然光温室集高光极少（Step 7 实测 p95=0.062），
  因此对真实成熟果叠加 25%~35% 面积的纯白高光斑块，对比抗反光开关 ON/OFF
  对成熟果召回的影响 —— 这才是植物工厂强补光场景的代理压力测试；
* **无泄漏阈值校准**：train 上二维网格搜索 ``(green_max, turning_max)``
  最大化 Macro-F1，同分优先「离默认值更近」的解，再拿到 val 上复测。

产物
----
``outputs/step8_experiments/ripeness_gt_eval.json``
``outputs/step8_experiments/ripeness_gt_confusion.png``

纯函数（``canonical_gt_stage`` / ``stage_index_from_score`` /
``metrics_from_confusion`` / ``evaluate_scores`` / ``grid_search_thresholds`` /
``inject_glare``）不读文件、不联网，全部由离线单测覆盖。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("GT 评测需要 opencv-python") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.ripeness import AntiGlareRipenessEstimator  # noqa: E402
from src.perception.segmenter import load_pipeline_config  # noqa: E402
from src.schemas import InstanceMask  # noqa: E402
from src.video_io import read_image, write_image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE_LABELS: Tuple[str, str, str] = ("green", "turning", "ripe")
STAGE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(STAGE_LABELS)}
STAGE_COLOR_BGR: Dict[str, Tuple[int, int, int]] = {
    "green": (90, 175, 90),      # 绿
    "turning": (60, 165, 245),   # 橙
    "ripe": (70, 70, 220),       # 红
}
DEFAULT_GREEN_MAX = 0.35
DEFAULT_TURNING_MAX = 0.75

# 原始 labelme 标签 -> 三档真值。**semi-mature 含 "mature" 子串，必须先判 semi**
FRUIT_STAGE_ALIASES: Dict[str, str] = {
    "mature": "ripe",
    "ripe": "ripe",
    "red": "ripe",
    "ripen": "ripe",
    "semi-mature": "turning",
    "semimature": "turning",
    "semi mature": "turning",
    "turning": "turning",
    "pink": "turning",
    "breaker": "turning",
    "green": "green",
    "immature": "green",
    "white": "green",
    "unripe": "green",
}
# 非果实标注：必须显式丢弃，否则会被误当成「无成熟度的果实」
NON_FRUIT_LABELS = {
    "pipe", "flower", "runner", "old-leaf", "old leaf", "old-truss", "old truss",
    "leaf", "stem", "calyx", "peduncle", "sepal", "background", "truss",
}
# 只有类别、没有成熟度的果实标注（无法用于三档评测，单独计数）
FRUIT_ONLY_LABELS = {"strawberry", "fruit", "berry", "strawberries"}


# --------------------------------------------------------------------------- #
# 真值标签映射（纯函数）
# --------------------------------------------------------------------------- #
def normalize_label(text: Any) -> str:
    """标签归一化：小写、去首尾空白、下划线与多空格统一为单个空格。"""
    return " ".join(str(text).replace("_", " ").lower().split())


def canonical_gt_stage(label: Any) -> Optional[str]:
    """把原始标注标签映射为三档真值 ``green/turning/ripe``；不可用时返回 None。

    判定顺序（顺序本身就是正确性的一部分）：

    1. **精确命中** ``FRUIT_STAGE_ALIASES``（``semi-mature`` 在此一步即被拦截，
       不会被 ``mature`` 子串吞掉）；
    2. **非果实标签** -> None（Pipe / Flower / Runner / Old-Leaf ...）；
    3. **无成熟度的纯果实标签** -> None（strawberry / fruit / berry）；
    4. 复合标签按子串兜底，且 ``semi`` 优先于 ``mature``。
    """
    key = normalize_label(label)
    if not key:
        return None
    if key in FRUIT_STAGE_ALIASES:
        return FRUIT_STAGE_ALIASES[key]
    compact = key.replace(" ", "").replace("-", "")
    if compact in FRUIT_STAGE_ALIASES:
        return FRUIT_STAGE_ALIASES[compact]
    if key in NON_FRUIT_LABELS or compact in NON_FRUIT_LABELS:
        return None
    if key in FRUIT_ONLY_LABELS or compact in FRUIT_ONLY_LABELS:
        return None
    # 复合标签（如 strawberry-green / over-mature / semi_mature_fruit）
    if "semi" in compact or "turn" in compact or "pink" in compact or "breaker" in compact:
        return "turning"
    if "immature" in compact or "green" in compact or "unripe" in compact:
        return "green"
    if "mature" in compact or "ripe" in compact or "red" in compact:
        return "ripe"
    return None


# --------------------------------------------------------------------------- #
# labelme 读取
# --------------------------------------------------------------------------- #
@dataclass
class LabelmeAnnotation:
    """一张图对应的 labelme 标注（只保留本脚本需要的最小字段）。"""

    image_path: str
    width: int
    height: int
    shapes: List[Tuple[str, np.ndarray]] = field(default_factory=list)  # (label, (N,2) 像素坐标)


def _points_to_array(points: Any) -> np.ndarray:
    """把 labelme 的 ``shapes[].points`` 转成 ``(N, 2)`` float32 数组。"""
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return np.zeros((0, 2), dtype=np.float32)
    return arr


def load_labelme(path: Path) -> LabelmeAnnotation:
    """读取 labelme JSON；``rectangle`` 会展开为 4 个角点。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    shapes: List[Tuple[str, np.ndarray]] = []
    for shape in raw.get("shapes") or []:
        label = str(shape.get("label", ""))
        points = _points_to_array(shape.get("points"))
        if points.size == 0:
            continue
        if str(shape.get("shape_type", "polygon")).lower() == "rectangle" and points.shape[0] == 2:
            (x1, y1), (x2, y2) = points[0], points[1]
            points = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
        shapes.append((label, points))
    return LabelmeAnnotation(
        image_path=str(raw.get("imagePath") or ""),
        width=int(raw.get("imageWidth") or 0),
        height=int(raw.get("imageHeight") or 0),
        shapes=shapes,
    )


# --------------------------------------------------------------------------- #
# processed 图 <-> raw labelme 严格配对
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RawEntry:
    """raw 目录中一组 (图片, labelme JSON)。"""

    stem: str
    image_path: Path
    json_path: Path


def index_raw_labelme(roots: Iterable[Path]) -> Dict[str, List[RawEntry]]:
    """扫描 raw 目录，建立 ``stem -> [RawEntry, ...]`` 索引（同名多份都保留）。"""
    index: Dict[str, List[RawEntry]] = {}
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
        for json_path in sorted(base.glob("*.json")):
            stem = json_path.stem
            image_path = json_path.with_suffix(".png")
            if not image_path.is_file():
                for ext in (".jpg", ".jpeg", ".PNG", ".JPG", ".bmp"):
                    candidate = json_path.with_suffix(ext)
                    if candidate.is_file():
                        image_path = candidate
                        break
            if not image_path.is_file():
                continue
            index.setdefault(stem, []).append(RawEntry(stem, image_path, json_path))
    return index


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """文件 MD5 摘要（用于 processed / raw 同图配对与泄漏自检）。"""
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_raw_candidates(
    processed_image: Path,
    index: Mapping[str, Sequence[RawEntry]],
    digest_cache: Optional[Dict[Path, str]] = None,
) -> Tuple[List[RawEntry], str]:
    """按 ``stem`` 找候选，再用 **文件摘要** 筛出真正同图的那几份标注。

    返回 ``(命中候选列表, 状态)``；状态取值：

    * ``single``：唯一命中（最常见）；
    * ``ambiguous``：同图在 raw 中有**多份不同标注**（源数据集真实存在的情况，
      例如 ``video4_0059`` 在 train 里 9 颗果、在 test 里 16 颗果），
      必须交给 :func:`choose_annotation` 显式裁决，禁止依赖扫描顺序；
    * ``missing``：raw 中无同名图；
    * ``digest_mismatch``：同名但内容不同，**拒绝使用**（防止把别的图当真值）。
    """
    cache = digest_cache if digest_cache is not None else {}
    candidates = list(index.get(Path(processed_image).stem) or [])
    if not candidates:
        return [], "missing"
    target = cache.get(Path(processed_image))
    if target is None:
        target = file_digest(processed_image)
        cache[Path(processed_image)] = target
    hits: List[RawEntry] = []
    for entry in candidates:
        key = Path(entry.image_path)
        digest = cache.get(key)
        if digest is None:
            digest = file_digest(key)
            cache[key] = digest
        if digest == target:
            hits.append(entry)
    if not hits:
        return [], "digest_mismatch"
    return hits, ("single" if len(hits) == 1 else "ambiguous")


def choose_annotation(
    candidates: Sequence[RawEntry],
    expected_count: Optional[int],
    count_loader: Any,
) -> Tuple[Optional[RawEntry], str]:
    """在同图多份标注中裁决唯一权威版本（纯逻辑，注入 ``count_loader`` 便于单测）。

    裁决优先级：

    1. **果实多边形数与训练标签行数一致**的那份 —— 这是唯一能保证「评测真值与
       训练目标同源」的判据，优先级最高；
    2. 若都不一致，取**果实标注更丰富**（数量最多）的一份 —— 少标注的版本更
       可能是半成品，用它当 GT 会把「漏标」误算成「模型判错」；
    3. 并列时取列表首个（保持确定性）。

    返回 ``(选中条目, 理由标签)``，理由会写入报告的审计字段。
    """
    if not candidates:
        return None, "empty"
    if len(candidates) == 1:
        return candidates[0], "single"
    counts = [int(count_loader(entry)) for entry in candidates]
    if expected_count is not None:
        for entry, count in zip(candidates, counts):
            if count == int(expected_count):
                return entry, "count_match"
    best_index = int(np.argmax(counts))
    return candidates[best_index], "richest"


def resolve_raw_for(
    processed_image: Path,
    index: Mapping[str, Sequence[RawEntry]],
    digest_cache: Optional[Dict[Path, str]] = None,
    *,
    expected_count: Optional[int] = None,
    count_loader: Optional[Any] = None,
) -> Tuple[Optional[RawEntry], str]:
    """``resolve_raw_candidates`` + ``choose_annotation`` 的便捷组合。"""
    hits, status = resolve_raw_candidates(processed_image, index, digest_cache)
    if not hits:
        return None, status
    loader = count_loader or (lambda entry: count_gt_shapes(load_labelme(entry.json_path)))
    entry, reason = choose_annotation(hits, expected_count, loader)
    return entry, reason if status == "single" else f"ambiguous:{reason}"



def count_gt_shapes(annotation: LabelmeAnnotation) -> int:
    """统计一份标注里**可用于三档评测**的果实多边形数量（纯函数）。"""
    return sum(1 for label, _ in annotation.shapes if canonical_gt_stage(label) is not None)


def expected_label_count(image_path: Path) -> Optional[int]:
    """读取训练用的 YOLO 标签行数，作为「真值应与训练目标同源」的核对锚点。

    约定目录结构 ``<root>/images/<split>/x.png`` <-> ``<root>/labels/<split>/x.txt``；
    找不到标签文件时返回 ``None``（此时退化为「取标注最丰富的一份」）。
    """
    path = Path(image_path)
    try:
        root = path.parents[2]
    except IndexError:  # pragma: no cover - 路径层级不足
        return None
    label = root / "labels" / path.parent.name / f"{path.stem}.txt"
    if not label.is_file():
        return None
    try:
        return sum(1 for line in label.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:  # pragma: no cover
        return None


# --------------------------------------------------------------------------- #
# GT 样本
# --------------------------------------------------------------------------- #
@dataclass
class GtSample:
    """单颗真值果实的打分缓存（阈值可后置扫，无需重算色彩特征）。"""

    image_name: str
    split: str
    stage_true: str
    area_px: int
    area_ratio: float
    score_on: float          # 抗反光开启
    score_off: float         # 抗反光关闭
    glare_ratio_on: float    # 有效像素占比（1 - 高光剔除占比）
    glare_fallback: bool
    glare_inject_score_on: Optional[float] = None    # 注入高光后（开启抗反光）
    glare_inject_score_off: Optional[float] = None   # 注入高光后（关闭抗反光）
    glare_inject_coverage: Optional[float] = None    # 实际注入面积占比

    def to_dict(self) -> Dict[str, Any]:
        """导出为纯字典（JSON 友好）。"""
        return {
            "image_name": self.image_name,
            "split": self.split,
            "stage_true": self.stage_true,
            "area_px": self.area_px,
            "area_ratio": round(self.area_ratio, 6),
            "score_on": round(self.score_on, 6),
            "score_off": round(self.score_off, 6),
            "valid_pixel_ratio": round(self.glare_ratio_on, 6),
            "glare_fallback": self.glare_fallback,
            "glare_inject_score_on": _round_opt(self.glare_inject_score_on),
            "glare_inject_score_off": _round_opt(self.glare_inject_score_off),
            "glare_inject_coverage": _round_opt(self.glare_inject_coverage),
        }


def _round_opt(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 6)


def polygon_to_mask(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """把像素坐标多边形填充为 ``(H, W)`` 二值掩码（坐标先裁剪到合法范围）。"""
    canvas = np.zeros((int(height), int(width)), dtype=np.uint8)
    if points is None or len(points) < 3:
        return canvas.astype(bool)
    pts = np.asarray(points, dtype=np.float32).copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, max(0, width - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(0, height - 1))
    cv2.fillPoly(canvas, [pts.astype(np.int32)], 1)
    return canvas.astype(bool)


def build_instance_mask(
    points: np.ndarray,
    binary: np.ndarray,
    *,
    frame_idx: int = 0,
) -> InstanceMask:
    """把真值多边形包成 ``InstanceMask``，同时提供 ``mask`` 与 ``polygon`` 双通道。"""
    height, width = binary.shape[:2]
    area = float(np.count_nonzero(binary))
    ys, xs = np.nonzero(binary)
    if xs.size:
        bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    else:
        bbox = (0.0, 0.0, 1.0, 1.0)
    # 归一化坐标裁剪到 [0, 1]，与 branch1 的 points/[W,H] 互逆
    norm = [
        (float(np.clip(x / max(1, width), 0.0, 1.0)),
         float(np.clip(y / max(1, height), 0.0, 1.0)))
        for x, y in np.asarray(points, dtype=np.float32)
    ]
    return InstanceMask(
        frame_idx=int(frame_idx),
        bbox_xyxy=bbox,
        pixel_area=area,
        seg_conf=1.0,       # 真值掩码：置信度视为满分
        occlusion_ratio=0.0,
        is_truncated=False,
        polygon=norm,
        mask=binary,
    )


def inject_glare(
    image: np.ndarray,
    binary: np.ndarray,
    *,
    ratio_low: float = 0.25,
    ratio_high: float = 0.35,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """在**果实掩码内部**注入纯白镜面高光斑块，模拟植物工厂强补光。

    采用「随机取掩码内像素为圆心 + 半径随面积缩放」的多个椭圆叠加，
    直到覆盖面积达到目标比例（``ratio_low ~ ratio_high`` 之间随机取值，
    由 ``seed`` 决定）。高光像素写死为 ``(255,255,255)``：HSV 下
    ``V=255, S=0``，必然命中 ``glare_v_min/glare_s_max`` 判据；
    同时因 ``S=0 < hsv_s_min`` 不会被计为红色像素，正好检验抗反光剔除的价值。

    返回 ``(注入后的图像, 实际覆盖比例)``；掩码为空时原样返回 ``0.0``。
    """
    canvas = np.asarray(image)
    mask = np.asarray(binary).astype(bool)
    area = int(np.count_nonzero(mask))
    if area <= 0:
        return canvas.copy(), 0.0

    rng = np.random.default_rng(int(seed))
    ys, xs = np.nonzero(mask)
    target_ratio = float(rng.uniform(min(ratio_low, ratio_high), max(ratio_low, ratio_high)))
    target_px = max(1, int(round(target_ratio * area)))

    glare = np.zeros(mask.shape, dtype=np.uint8)
    radius_base = max(2.0, float(np.sqrt(area)) * 0.18)
    guard = 0
    while int(np.count_nonzero(glare)) < target_px and guard < 400:
        guard += 1
        pick = int(rng.integers(0, area))
        cy, cx = int(ys[pick]), int(xs[pick])
        radius = int(max(2, round(radius_base * float(rng.uniform(0.6, 1.4)))))
        axes = (radius, max(2, int(round(radius * float(rng.uniform(0.7, 1.0))))))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(glare, (cx, cy), axes, angle, 0, 360, 1, -1)

    glare = cv2.bitwise_and(glare, mask.astype(np.uint8))
    out = canvas.copy()
    out[glare > 0] = (255, 255, 255)
    return out, float(np.count_nonzero(glare)) / float(area)


# --------------------------------------------------------------------------- #
# 样本采集
# --------------------------------------------------------------------------- #
def collect_gt_samples(
    split_images: Mapping[str, Sequence[Path]],
    *,
    raw_index: Mapping[str, Sequence[RawEntry]],
    estimator_on: AntiGlareRipenessEstimator,
    estimator_off: AntiGlareRipenessEstimator,
    inject_glare_test: bool = True,
    glare_ratio: Tuple[float, float] = (0.25, 0.35),
    seed: int = 0,
    max_images: int = 0,
    progress: Optional[Any] = None,
) -> Tuple[List[GtSample], Dict[str, Any]]:
    """遍历每个划分的图片，用真值多边形跑打分并缓存。

    返回 ``(samples, stats)``。``stats`` 记录配对情况、被忽略的非果实标注、
    因面积过小被丢弃的实例等，便于审计「到底用了多少真值」。
    """
    samples: List[GtSample] = []
    stats: Dict[str, Any] = {
        "images": {},
        "ignored_labels": {},
        "skipped_degenerate": 0,
        "digest_mismatch": [],
        "missing_raw": [],
        "glare_injected": 0,
        "annotation_selection": {},
        "label_count_mismatch": [],
    }
    digest_cache: Dict[Path, str] = {}

    for split, paths in split_images.items():
        selected = list(paths)[: max_images] if max_images else list(paths)
        kept_images = 0
        for order, image_path in enumerate(selected):
            image = read_image(image_path)
            if image is None:
                continue
            height, width = image.shape[:2]
            expected = expected_label_count(image_path)
            entry, status = resolve_raw_for(
                image_path, raw_index, digest_cache, expected_count=expected
            )
            if entry is None:
                bucket = "digest_mismatch" if status == "digest_mismatch" else "missing_raw"
                stats[bucket].append(str(image_path))
                continue
            stats["annotation_selection"][status] = (
                stats["annotation_selection"].get(status, 0) + 1
            )
            try:
                annotation = load_labelme(entry.json_path)
            except Exception:  # noqa: BLE001 - 单文件损坏不应中断整份评测
                stats["missing_raw"].append(str(entry.json_path))
                continue

            fruit_shapes = count_gt_shapes(annotation)
            if expected is not None and fruit_shapes != expected:
                stats["label_count_mismatch"].append(
                    {
                        "image": Path(image_path).name,
                        "split": split,
                        "gt_shapes": fruit_shapes,
                        "yolo_label_lines": int(expected),
                    }
                )

            sx = width / annotation.width if annotation.width else 1.0
            sy = height / annotation.height if annotation.height else 1.0
            kept_images += 1

            for shape_idx, (label, points) in enumerate(annotation.shapes):
                stage = canonical_gt_stage(label)
                if stage is None:
                    key = normalize_label(label) or "<empty>"
                    stats["ignored_labels"][key] = stats["ignored_labels"].get(key, 0) + 1
                    continue
                if sx != 1.0 or sy != 1.0:
                    points = points * np.array([sx, sy], dtype=np.float32)
                binary = polygon_to_mask(points, width, height)
                area_px = int(np.count_nonzero(binary))
                if area_px < 9:      # 3x3 以下无法做色彩统计
                    stats["skipped_degenerate"] += 1
                    continue
                instance = build_instance_mask(points, binary, frame_idx=shape_idx)
                feat_on = estimator_on.analyze(image, instance)
                feat_off = estimator_off.analyze(image, instance)
                sample = GtSample(
                    image_name=Path(image_path).name,
                    split=split,
                    stage_true=stage,
                    area_px=area_px,
                    area_ratio=area_px / float(max(1, width * height)),
                    score_on=feat_on.ripeness_score,
                    score_off=feat_off.ripeness_score,
                    glare_ratio_on=feat_on.valid_pixel_ratio,
                    glare_fallback=bool(feat_on.glare_fallback),
                )
                if inject_glare_test and stage == "ripe":
                    glare_img, coverage = inject_glare(
                        image, binary,
                        ratio_low=glare_ratio[0], ratio_high=glare_ratio[1],
                        seed=seed + order * 131 + shape_idx,
                    )
                    sample.glare_inject_score_on = estimator_on.analyze(glare_img, instance).ripeness_score
                    sample.glare_inject_score_off = estimator_off.analyze(glare_img, instance).ripeness_score
                    sample.glare_inject_coverage = coverage
                    stats["glare_injected"] += 1
                samples.append(sample)

            if progress is not None:
                progress(split, order, len(selected))
        stats["images"][split] = kept_images
    return samples, stats


# --------------------------------------------------------------------------- #
# 度量（纯函数，可在内存合成数据上完整单测）
# --------------------------------------------------------------------------- #
def stage_index_from_score(score: float, green_max: float, turning_max: float) -> int:
    """连续分数 -> 三档下标（0=green / 1=turning / 2=ripe）。

    与 ``AntiGlareRipenessEstimator.stage_from_score`` **同一口径**：
    ``score < green_max`` -> green；``score < turning_max`` -> turning；否则 ripe。
    单独抽成纯函数，是为了在缓存分数上做阈值扫描而不改动估计器实例。
    """
    value = float(score)
    if value < float(green_max):
        return 0
    if value < float(turning_max):
        return 1
    return 2


def confusion_from_scores(
    samples: Sequence[GtSample],
    green_max: float,
    turning_max: float,
    *,
    score_key: str = "score_on",
) -> List[List[int]]:
    """按给定阈值统计 3×3 混淆矩阵（**行 = 真值，列 = 预测**）。"""
    matrix = [[0, 0, 0] for _ in range(3)]
    for sample in samples:
        score = getattr(sample, score_key, None)
        if score is None:
            continue
        true_idx = STAGE_INDEX[sample.stage_true]
        pred_idx = stage_index_from_score(score, green_max, turning_max)
        matrix[true_idx][pred_idx] += 1
    return matrix


def metrics_from_confusion(matrix: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """由 3×3 混淆矩阵计算 Accuracy / Macro-F1 / 三类 P/R/F1。

    Macro-F1 只在 **support > 0** 的类别上平均（某类真值缺失时不该被计 0 分），
    并在结果里显式给出 ``macro_f1_classes`` 供审计。
    """
    mat = np.asarray(matrix, dtype=np.int64)
    if mat.shape != (3, 3):
        raise ValueError(f"混淆矩阵必须是 3x3，实际 {mat.shape}")
    total = int(mat.sum())
    correct = int(np.trace(mat))
    accuracy = (correct / total) if total else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    f1_values: List[float] = []
    for idx, name in enumerate(STAGE_LABELS):
        tp = int(mat[idx, idx])
        support = int(mat[idx, :].sum())
        predicted = int(mat[:, idx].sum())
        precision = (tp / predicted) if predicted else 0.0
        recall = (tp / support) if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
            "predicted": predicted,
            "correct": tp,
        }
        if support > 0:
            f1_values.append(f1)

    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    matrix_arr = np.asarray(matrix, dtype=np.int64)
    row_totals = matrix_arr.sum(axis=1).tolist()
    return {
        "n": total,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_classes": len(f1_values),
        "per_class": per_class,
        "confusion": matrix_arr.tolist(),
        "row_totals": row_totals,
        "row_normalized": [
            [round(float(v) / float(row_totals[i]), 6) if row_totals[i] else 0.0
             for v in matrix_arr[i]]
            for i in range(3)
        ],
    }


def evaluate_scores(
    samples: Sequence[GtSample],
    green_max: float,
    turning_max: float,
    *,
    score_key: str = "score_on",
) -> Dict[str, Any]:
    """单次阈值评测（纯函数组合，便于在缓存分数上反复扫描）。"""
    if float(turning_max) <= float(green_max):
        raise ValueError(
            f"阈值必须满足 turning_max > green_max，实际 {green_max} / {turning_max}"
        )
    matrix = confusion_from_scores(samples, green_max, turning_max, score_key=score_key)
    metrics = metrics_from_confusion(matrix)
    metrics["thresholds"] = {
        "green_max": round(float(green_max), 6),
        "turning_max": round(float(turning_max), 6),
        "score_key": score_key,
    }
    return metrics


def default_threshold_grid(
    *,
    green_range: Tuple[float, float, float] = (0.05, 0.55, 0.02),
    turning_range: Tuple[float, float, float] = (0.45, 0.92, 0.02),
) -> Tuple[List[float], List[float]]:
    """构造二维搜索网格（含端点，浮点用整数步进避免累积误差）。"""
    def _axis(low: float, high: float, step: float) -> List[float]:
        count = int(round((high - low) / step))
        return [round(low + i * step, 4) for i in range(count + 1)]

    return _axis(*green_range), _axis(*turning_range)


def grid_search_thresholds(
    samples: Sequence[GtSample],
    *,
    green_grid: Optional[Sequence[float]] = None,
    turning_grid: Optional[Sequence[float]] = None,
    current: Tuple[float, float] = (DEFAULT_GREEN_MAX, DEFAULT_TURNING_MAX),
    min_gap: float = 0.10,
    score_key: str = "score_on",
    top_k: int = 5,
) -> Dict[str, Any]:
    """在**训练集**上网格搜索最大化 Macro-F1 的 ``(green_max, turning_max)``。

    同分排序策略：先比 Macro-F1（6 位小数，避免浮点抖动），再比「离当前默认
    阈值的曼哈顿距离」—— 优先选改动更小的解，降低过拟合风险。

    ``min_gap`` 强制 ``turning_max - green_max >= min_gap``，避免两档退化重合
    导致 TURNING 类别被整类吞掉（这种解在验证集上极不稳定）。
    """
    if not samples:
        raise ValueError("grid_search_thresholds 需要非空样本")
    greens = list(green_grid) if green_grid is not None else default_threshold_grid()[0]
    turnings = list(turning_grid) if turning_grid is not None else default_threshold_grid()[1]
    cur_green, cur_turning = float(current[0]), float(current[1])

    scored: List[Tuple[float, float, float, float]] = []  # (macro_f1, dist, gm, tm)
    for gm in greens:
        for tm in turnings:
            # 1e-9 容差：0.50 - 0.40 在二进制浮点下是 0.0999999...，不能因此误判违约
            if float(tm) - float(gm) < float(min_gap) - 1e-9:
                continue
            metrics = evaluate_scores(samples, gm, tm, score_key=score_key)
            distance = abs(float(gm) - cur_green) + abs(float(tm) - cur_turning)
            scored.append((round(float(metrics["macro_f1"]), 6), distance, float(gm), float(tm)))
    if not scored:
        raise ValueError("搜索网格为空：请检查 min_gap 与网格范围")

    scored.sort(key=lambda item: (-item[0], item[1]))
    best_macro, _, best_green, best_turning = scored[0]
    best_metrics = evaluate_scores(samples, best_green, best_turning, score_key=score_key)
    return {
        "grid": {
            "green_max_values": len(greens),
            "turning_max_values": len(turnings),
            "valid_combinations": len(scored),
            "min_gap": float(min_gap),
            "score_key": score_key,
        },
        "best": {
            "green_max": best_green,
            "turning_max": best_turning,
            "macro_f1": best_macro,
            "accuracy": best_metrics["accuracy"],
            "distance_from_default": round(
                abs(best_green - cur_green) + abs(best_turning - cur_turning), 6
            ),
        },
        "best_metrics": best_metrics,
        "top_candidates": [
            {
                "green_max": gm,
                "turning_max": tm,
                "macro_f1": macro,
                "distance_from_default": round(dist, 6),
            }
            for macro, dist, gm, tm in scored[: max(1, int(top_k))]
        ],
    }


def glare_ablation_summary(
    samples: Sequence[GtSample],
    *,
    green_max: float,
    turning_max: float,
) -> Dict[str, Any]:
    """统计高光注入前后的成熟果保持率（抗反光 ON vs OFF）。

    指标定义（只在注入了高光的 RIPE 子集上算）：

    * ``ripe_recall``：仍被判为 RIPE 的比例（越高越好，说明高光没把熟果拉低）；
    * ``mean_score_drop``：注入前后分数下降均值（越小越好）；
    * ``degraded_ratio``：分数下降超过 0.10 的实例占比。
    """
    subset = [s for s in samples if s.glare_inject_score_on is not None]
    if not subset:
        return {"n": 0, "note": "无注入样本"}

    report: Dict[str, Any] = {
        "n": len(subset),
        "coverage_mean": round(float(np.mean([s.glare_inject_coverage or 0.0 for s in subset])), 6),
        "thresholds": {"green_max": green_max, "turning_max": turning_max},
    }
    for key, score_field in (
        ("anti_glare_on", "glare_inject_score_on"),
        ("anti_glare_off", "glare_inject_score_off"),
    ):
        scores = np.array([float(getattr(s, score_field)) for s in subset], dtype=np.float64)
        baseline = np.array([float(s.score_on) for s in subset], dtype=np.float64)
        predicted = [
            stage_index_from_score(float(v), green_max, turning_max) for v in scores
        ]
        keep = float(np.mean([1.0 if idx == 2 else 0.0 for idx in predicted]))
        drop = baseline - scores
        report[key] = {
            "ripe_recall": round(keep, 6),
            "mean_score": round(float(np.mean(scores)), 6),
            "mean_score_drop": round(float(np.mean(drop)), 6),
            "degraded_ratio": round(float(np.mean(drop > 0.10)), 6),
        }
    on = report["anti_glare_on"]["ripe_recall"]
    off = report["anti_glare_off"]["ripe_recall"]
    report["delta_ripe_recall"] = round(on - off, 6)
    report["winner"] = "anti_glare_on" if on > off else ("anti_glare_off" if off > on else "tie")
    return report


def score_distribution(
    samples: Sequence[GtSample],
    *,
    score_key: str = "score_on",
    bins: int = 20,
) -> Dict[str, Any]:
    """按真值类别统计分数分布（直方图计数，供出图与报告复用）。"""
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    out: Dict[str, Any] = {"bin_edges": [round(float(e), 4) for e in edges], "classes": {}}
    for name in STAGE_LABELS:
        values = np.array(
            [float(getattr(s, score_key)) for s in samples if s.stage_true == name],
            dtype=np.float64,
        )
        if values.size == 0:
            out["classes"][name] = {"counts": [0] * int(bins), "mean": 0.0, "n": 0}
            continue
        counts, _ = np.histogram(values, bins=edges)
        out["classes"][name] = {
            "counts": [int(c) for c in counts],
            "mean": round(float(values.mean()), 6),
            "p10": round(float(np.percentile(values, 10)), 6),
            "p50": round(float(np.percentile(values, 50)), 6),
            "p90": round(float(np.percentile(values, 90)), 6),
            "n": int(values.size),
        }
    return out


# --------------------------------------------------------------------------- #
# 出图（纯 OpenCV，无 matplotlib）
# --------------------------------------------------------------------------- #
def ascii_text(text: Any) -> str:
    """Hershey 字体无中文字形，写图前过滤非 ASCII 字符。"""
    cleaned = "".join(ch if ord(ch) < 128 else " " for ch in str(text))
    return " ".join(cleaned.split())


def _text(canvas: np.ndarray, text: str, org: Tuple[int, int], *,
          scale: float = 0.5, color: Tuple[int, int, int] = (40, 40, 40),
          thickness: int = 1) -> None:
    cv2.putText(canvas, ascii_text(text), org, cv2.FONT_HERSHEY_SIMPLEX,
                float(scale), color, int(thickness), cv2.LINE_AA)


def _mix(low: Tuple[int, int, int], high: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """按 ``t`` 在两组 BGR 颜色间线性插值（t=0 -> low，t=1 -> high）。"""
    k = float(np.clip(t, 0.0, 1.0))
    return tuple(int(round(low[i] + (high[i] - low[i]) * k)) for i in range(3))  # type: ignore[return-value]


def draw_confusion_panel(
    canvas: np.ndarray,
    matrix: Sequence[Sequence[int]],
    origin: Tuple[int, int],
    cell: int,
    *,
    title: str,
    subtitle: str = "",
) -> None:
    """在 canvas 上绘制一个 3×3 混淆矩阵热力块（对角绿、非对角红）。"""
    x0, y0 = origin
    mat = np.asarray(matrix, dtype=np.int64)
    row_totals = mat.sum(axis=1)
    peak = max(1, int(row_totals.max()) if row_totals.size else 1)

    _text(canvas, title, (x0, y0 - 14), scale=0.58, color=(20, 20, 20), thickness=2)
    if subtitle:
        _text(canvas, subtitle, (x0, y0 + 8), scale=0.42, color=(90, 90, 90))

    top = y0 + 30
    left = x0 + 78
    for col, name in enumerate(STAGE_LABELS):
        _text(canvas, f"P:{name}", (left + col * cell + 6, top - 8), scale=0.42,
              color=STAGE_COLOR_BGR[name], thickness=2)
    for row, name in enumerate(STAGE_LABELS):
        _text(canvas, f"T:{name}", (x0, top + row * cell + cell // 2 + 4), scale=0.42,
              color=STAGE_COLOR_BGR[name], thickness=2)
        for col in range(3):
            value = int(mat[row, col])
            ratio = float(value) / float(row_totals[row]) if row_totals[row] else 0.0
            if row == col:
                fill = _mix((228, 246, 228), (46, 140, 60), ratio)
                ink = (20, 20, 20) if ratio < 0.55 else (255, 255, 255)
            else:
                fill = _mix((240, 240, 250), (60, 70, 210), min(1.0, ratio * 1.6))
                ink = (20, 20, 20) if ratio < 0.45 else (255, 255, 255)
            px, py = left + col * cell, top + row * cell
            cv2.rectangle(canvas, (px, py), (px + cell - 3, py + cell - 3), fill, -1)
            cv2.rectangle(canvas, (px, py), (px + cell - 3, py + cell - 3), (210, 210, 210), 1)
            _text(canvas, str(value), (px + 10, py + 30), scale=0.72, color=ink, thickness=2)
            _text(canvas, f"{ratio * 100:.0f}%", (px + 10, py + cell - 14),
                  scale=0.44, color=ink)
    _text(canvas, f"rows = truth, cols = prediction, peak/support={peak}",
          (x0, top + 3 * cell + 22), scale=0.38, color=(120, 120, 120))


def draw_score_histogram(
    canvas: np.ndarray,
    distribution: Mapping[str, Any],
    origin: Tuple[int, int],
    size: Tuple[int, int],
    *,
    thresholds: Sequence[Tuple[str, Tuple[float, float]]] = (),
) -> None:
    """在 canvas 上绘制三类真值的分数分布（重叠柱状 + 阈值虚线）。"""
    x0, y0 = origin
    width, height = size
    _text(canvas, "Ripeness score distribution (val, anti-glare ON)",
          (x0, y0 - 14), scale=0.52, color=(20, 20, 20), thickness=2)
    plot_x, plot_y = x0 + 40, y0 + 22
    plot_w, plot_h = width - 60, height - 70
    cv2.rectangle(canvas, (plot_x, plot_y), (plot_x + plot_w, plot_y + plot_h),
                  (235, 235, 235), 1)

    edges = list(distribution.get("bin_edges") or [])
    classes = distribution.get("classes") or {}
    peak = 1
    for name in STAGE_LABELS:
        counts = (classes.get(name) or {}).get("counts") or []
        if counts:
            peak = max(peak, int(max(counts)))
    bin_count = max(1, len(edges) - 1)
    bar_w = plot_w / float(bin_count)

    for name in STAGE_LABELS:
        counts = (classes.get(name) or {}).get("counts") or []
        color = STAGE_COLOR_BGR[name]
        for idx, count in enumerate(counts):
            if count <= 0:
                continue
            bar_h = int(round(plot_h * (int(count) / float(peak))))
            bx = int(round(plot_x + idx * bar_w))
            cv2.rectangle(
                canvas,
                (bx + 1, plot_y + plot_h - bar_h),
                (bx + max(2, int(bar_w) - 2), plot_y + plot_h),
                color, -1,
            )

    for label, (green_max, turning_max) in thresholds:
        for value in (green_max, turning_max):
            vx = int(round(plot_x + float(value) * plot_w))
            for seg in range(0, plot_h, 10):
                cv2.line(canvas, (vx, plot_y + seg), (vx, plot_y + seg + 5),
                         (60, 60, 60), 1)
            _text(canvas, f"{value:.2f}", (vx - 12, plot_y + plot_h + 16),
                  scale=0.36, color=(70, 70, 70))
        _text(canvas, label, (plot_x + 4, plot_y - 4), scale=0.38, color=(70, 70, 70))

    for tick in (0.0, 0.5, 1.0):
        offset = 8 if tick < 0.99 else 18   # 右端点左移，避免与 "score" 标签重叠
        _text(canvas, f"{tick:.1f}", (int(plot_x + tick * plot_w) - offset,
                                      plot_y + plot_h + 32), scale=0.36, color=(110, 110, 110))
    _text(canvas, "ripeness score", (plot_x + plot_w // 2 - 40, plot_y + plot_h + 48),
          scale=0.36, color=(110, 110, 110))

    legend_x = plot_x + 6
    for idx, name in enumerate(STAGE_LABELS):
        ly = plot_y + 14 + idx * 18
        cv2.rectangle(canvas, (legend_x, ly - 8), (legend_x + 12, ly + 4),
                      STAGE_COLOR_BGR[name], -1)
        entry = classes.get(name) or {}
        _text(canvas, f"{name} n={entry.get('n', 0)} mean={float(entry.get('mean', 0)):.2f}",
              (legend_x + 18, ly), scale=0.38, color=(50, 50, 50))


def draw_glare_panel(
    canvas: np.ndarray,
    glare: Mapping[str, Any],
    origin: Tuple[int, int],
    size: Tuple[int, int],
) -> None:
    """绘制高光注入消融对比条（RIPE recall：ON vs OFF）。"""
    x0, y0 = origin
    width, _height = size
    _text(canvas, "Synthetic specular glare injection (real RIPE fruit, 25-35% area)",
          (x0, y0 - 14), scale=0.52, color=(20, 20, 20), thickness=2)
    if not glare or not glare.get("n"):
        _text(canvas, "no injected samples", (x0 + 10, y0 + 30), scale=0.45, color=(120, 120, 120))
        return

    entries = [
        ("anti-glare ON ", float((glare.get("anti_glare_on") or {}).get("ripe_recall", 0.0)),
         (46, 140, 60)),
        ("anti-glare OFF", float((glare.get("anti_glare_off") or {}).get("ripe_recall", 0.0)),
         (60, 70, 210)),
    ]
    bar_x = x0 + 130
    bar_max = width - 200
    for idx, (label, value, color) in enumerate(entries):
        by = y0 + 20 + idx * 40
        _text(canvas, label, (x0, by + 16), scale=0.46, color=(40, 40, 40))
        cv2.rectangle(canvas, (bar_x, by), (bar_x + bar_max, by + 24), (238, 238, 238), -1)
        cv2.rectangle(canvas, (bar_x, by), (bar_x + int(bar_max * value), by + 24), color, -1)
        _text(canvas, f"RIPE kept = {value * 100:.1f}%",
              (bar_x + max(6, int(bar_max * value) - 150), by + 17),
              scale=0.44, color=(255, 255, 255) if value > 0.35 else (40, 40, 40),
              thickness=2)

    detail = (
        f"n={glare.get('n')}  coverage={float(glare.get('coverage_mean', 0)) * 100:.1f}%  "
        f"score drop ON={float((glare.get('anti_glare_on') or {}).get('mean_score_drop', 0)):.3f}  "
        f"OFF={float((glare.get('anti_glare_off') or {}).get('mean_score_drop', 0)):.3f}  "
        f"delta={float(glare.get('delta_ripe_recall', 0)) * 100:+.1f}pt"
    )
    _text(canvas, detail, (x0, y0 + 106), scale=0.42, color=(90, 90, 90))


def render_report(
    output_path: Path,
    *,
    default_eval: Mapping[str, Any],
    calibrated_eval: Mapping[str, Any],
    distribution: Mapping[str, Any],
    glare: Mapping[str, Any],
    header: str = "",
) -> Path:
    """渲染「默认 vs 校准」混淆矩阵 + 分数分布 + 高光消融对比总图。"""
    canvas = np.full((700, 1300, 3), 252, dtype=np.uint8)
    _text(canvas, header or "Branch-2 ripeness evaluation on real GT (val split)",
          (30, 34), scale=0.66, color=(20, 20, 20), thickness=2)
    _text(canvas, "rows = ground-truth stage; cols = predicted stage; "
                  "green cells = correct, blue cells = confusion",
          (30, 58), scale=0.42, color=(110, 110, 110))

    cell = 96
    draw_confusion_panel(
        canvas, default_eval.get("confusion", [[0, 0, 0]] * 3), (40, 110), cell,
        title=f"DEFAULT green={default_eval['thresholds']['green_max']:.2f} "
              f"turning={default_eval['thresholds']['turning_max']:.2f}",
        subtitle=f"acc={default_eval['accuracy'] * 100:.1f}%  "
                 f"macroF1={default_eval['macro_f1']:.3f}",
    )
    draw_confusion_panel(
        canvas, calibrated_eval.get("confusion", [[0, 0, 0]] * 3), (450, 110), cell,
        title=f"CALIBRATED green={calibrated_eval['thresholds']['green_max']:.2f} "
              f"turning={calibrated_eval['thresholds']['turning_max']:.2f}",
        subtitle=f"acc={calibrated_eval['accuracy'] * 100:.1f}%  "
                 f"macroF1={calibrated_eval['macro_f1']:.3f}",
    )
    draw_score_histogram(
        canvas, distribution, (860, 110), (410, 300),
        thresholds=[
            ("default", (float(default_eval["thresholds"]["green_max"]),
                         float(default_eval["thresholds"]["turning_max"]))),
        ],
    )
    draw_glare_panel(canvas, glare, (40, 520), (1200, 140))

    footer = (
        "GT source: labelme polygons in data/raw (Green / Semi-Mature / Mature). "
        "Threshold search fitted on TRAIN only, re-evaluated on VAL."
    )
    _text(canvas, footer, (30, 680), scale=0.4, color=(120, 120, 120))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_image(output_path, canvas)
    return output_path


# --------------------------------------------------------------------------- #
# 终端摘要
# --------------------------------------------------------------------------- #
def format_confusion_text(metrics: Mapping[str, Any]) -> str:
    """把混淆矩阵与三类指标渲染成纯文本表（终端 / 报告复用）。"""
    matrix = metrics.get("confusion") or [[0, 0, 0]] * 3
    lines = [
        "            pred:green  pred:turning  pred:ripe",
    ]
    for idx, name in enumerate(STAGE_LABELS):
        row = matrix[idx]
        lines.append(
            f"true:{name:<8} {row[0]:>9} {row[1]:>13} {row[2]:>10}"
        )
    lines.append(
        f"accuracy={float(metrics.get('accuracy', 0)) * 100:.2f}%  "
        f"macro-F1={float(metrics.get('macro_f1', 0)):.4f}"
    )
    for name in STAGE_LABELS:
        info = (metrics.get("per_class") or {}).get(name) or {}
        lines.append(
            f"  {name:<8} P={float(info.get('precision', 0)):.3f} "
            f"R={float(info.get('recall', 0)):.3f} "
            f"F1={float(info.get('f1', 0)):.3f} support={info.get('support', 0)}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="分支 2 真实三档 GT 评测与无泄漏阈值校准",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed-dir", default="data/processed/agnostic_seg",
                        help="去重后的单类数据集根目录（含 images/{train,val}）")
    parser.add_argument("--raw-dir", default="data/raw/strawberry/strawberry",
                        help="labelme 原始标注根目录（含 train/ 与 test/）")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="全局配置")
    parser.add_argument("--output", default="outputs/step8_experiments/ripeness_gt_eval.json")
    parser.add_argument("--figure", default="outputs/step8_experiments/ripeness_gt_confusion.png")
    parser.add_argument("--max-val-images", type=int, default=0, help="限制 val 图数（0=全部）")
    parser.add_argument("--max-train-images", type=int, default=0, help="限制 train 图数（0=全部）")
    parser.add_argument("--min-f1-gain", type=float, default=0.01,
                        help="校准后 Macro-F1 提升低于该值则不建议改阈值")
    parser.add_argument("--no-glare", action="store_true", help="跳过高光注入消融")
    parser.add_argument("--no-search", action="store_true", help="跳过阈值网格搜索")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _split_dirs(processed_dir: Path) -> Dict[str, List[Path]]:
    """收集 ``images/<split>`` 下的全部图片路径。"""
    out: Dict[str, List[Path]] = {}
    images_root = processed_dir / "images"
    for split in ("train", "val"):
        folder = images_root / split
        if folder.is_dir():
            files = sorted(
                [p for p in folder.iterdir()
                 if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
            )
            out[split] = files
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """脚本主入口。"""
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    ripeness_cfg = dict((config.get("perception") or {}).get("ripeness") or {})
    green_max = float(ripeness_cfg.get("green_max", DEFAULT_GREEN_MAX))
    turning_max = float(ripeness_cfg.get("turning_max", DEFAULT_TURNING_MAX))

    processed_dir = Path(args.processed_dir)
    if not processed_dir.is_dir():
        raise SystemExit(f"处理后数据集目录不存在：{processed_dir}")

    raw_root = Path(args.raw_dir)
    raw_roots = [raw_root / sub for sub in ("train", "test") if (raw_root / sub).is_dir()]
    if not raw_roots:
        raw_roots = [raw_root]
    print(f"[Step8] raw labelme 根目录：{[str(p) for p in raw_roots]}")
    raw_index = index_raw_labelme(raw_roots)
    print(f"[Step8] raw 索引：{len(raw_index)} 个 stem / "
          f"{sum(len(v) for v in raw_index.values())} 份标注")

    splits = _split_dirs(processed_dir)
    if "val" not in splits:
        raise SystemExit(f"{processed_dir}/images/val 不存在")

    estimator_on = AntiGlareRipenessEstimator({**config, "perception": {
        **(config.get("perception") or {}),
        "ripeness": {**ripeness_cfg, "enable_anti_glare": True},
    }})
    estimator_off = AntiGlareRipenessEstimator({**config, "perception": {
        **(config.get("perception") or {}),
        "ripeness": {**ripeness_cfg, "enable_anti_glare": False},
    }})

    print("[Step8] 采集 val 真值样本 ...")
    val_samples, val_stats = collect_gt_samples(
        {"val": splits["val"]},
        raw_index=raw_index,
        estimator_on=estimator_on,
        estimator_off=estimator_off,
        inject_glare_test=not args.no_glare,
        seed=args.seed,
        max_images=args.max_val_images,
    )
    print(f"[Step8] val：{val_stats['images'].get('val', 0)} 图 / {len(val_samples)} 实例")

    train_samples: List[GtSample] = []
    train_stats: Dict[str, Any] = {}
    if not args.no_search and "train" in splits:
        print("[Step8] 采集 train 真值样本（仅用于阈值搜索）...")
        train_samples, train_stats = collect_gt_samples(
            {"train": splits["train"]},
            raw_index=raw_index,
            estimator_on=estimator_on,
            estimator_off=estimator_off,
            inject_glare_test=False,
            seed=args.seed,
            max_images=args.max_train_images,
        )
        print(f"[Step8] train：{train_stats['images'].get('train', 0)} 图 / "
              f"{len(train_samples)} 实例")

    if not val_samples:
        raise SystemExit("val 集没有采到任何真值样本，请检查 raw labelme 配对是否正常")

    default_eval = evaluate_scores(val_samples, green_max, turning_max, score_key="score_on")
    default_eval_off = evaluate_scores(val_samples, green_max, turning_max, score_key="score_off")
    print("\n[默认阈值 · 抗反光 ON]\n" + format_confusion_text(default_eval))

    calibrated: Dict[str, Any] = {"enabled": False}
    calibrated_val = default_eval
    if train_samples:
        search = grid_search_thresholds(
            train_samples,
            current=(green_max, turning_max),
            score_key="score_on",
        )
        best_green = float(search["best"]["green_max"])
        best_turning = float(search["best"]["turning_max"])
        calibrated_val = evaluate_scores(val_samples, best_green, best_turning, score_key="score_on")
        gain = float(calibrated_val["macro_f1"]) - float(default_eval["macro_f1"])
        calibrated = {
            "enabled": True,
            "search_on": "train",
            "grid": search["grid"],
            "best": search["best"],
            "train_metrics": search["best_metrics"],
            "val_metrics": calibrated_val,
            "delta_val_accuracy": round(
                float(calibrated_val["accuracy"]) - float(default_eval["accuracy"]), 6),
            "delta_val_macro_f1": round(gain, 6),
            "recommend_apply": bool(gain >= float(args.min_f1_gain)),
            "top_candidates": search["top_candidates"],
        }
        print("\n[校准后 · val 复测]\n" + format_confusion_text(calibrated_val))
        print(f"[Step8] 最优阈值 green_max={best_green:.2f} turning_max={best_turning:.2f}，"
              f"val Macro-F1 {default_eval['macro_f1']:.4f} -> {calibrated_val['macro_f1']:.4f}"
              f"（{gain:+.4f}）")

    glare = glare_ablation_summary(val_samples, green_max=green_max, turning_max=turning_max)
    distribution = score_distribution(val_samples, score_key="score_on")

    def _split_summary(samples: Sequence[GtSample]) -> Dict[str, Any]:
        counts = {name: 0 for name in STAGE_LABELS}
        for sample in samples:
            counts[sample.stage_true] += 1
        return {
            "instances": len(samples),
            "class_counts": counts,
            "mean_area_ratio": round(
                float(np.mean([s.area_ratio for s in samples])), 6) if samples else 0.0,
            "glare_fallback_ratio": round(
                float(np.mean([1.0 if s.glare_fallback else 0.0 for s in samples]))
                if samples else 0.0, 6),
        }

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/eval_ripeness_gt.py",
        "dataset": {
            "processed_dir": str(processed_dir),
            "raw_dir": str(raw_root),
            "split": "136 train / 34 val（Step 7 去重后固定划分，未重划）",
            "gt_source": "labelme 原始标注 Green / Semi-Mature / Mature -> green / turning / ripe",
            "val": {**_split_summary(val_samples), **val_stats["images"]},
            "train": {**_split_summary(train_samples), **(train_stats.get("images") or {})},
            "pairing": {
                "digest_match": "processed 图与 raw 图 MD5 完全一致才采纳",
                "annotation_selection": {
                    "single": (val_stats["annotation_selection"].get("single", 0)
                               + int(train_stats.get("annotation_selection", {}).get("single", 0))),
                    "ambiguous_count_match": (
                        val_stats["annotation_selection"].get("ambiguous:count_match", 0)
                        + int(train_stats.get("annotation_selection", {}).get("ambiguous:count_match", 0))),
                    "ambiguous_richest": (
                        val_stats["annotation_selection"].get("ambiguous:richest", 0)
                        + int(train_stats.get("annotation_selection", {}).get("ambiguous:richest", 0))),
                    "rule": "同图多份标注时，优先取果实多边形数与训练标签行数一致的那份，"
                            "否则取标注最丰富的一份（禁止依赖扫描顺序）",
                },
                "digest_mismatch": val_stats["digest_mismatch"] + (
                    train_stats.get("digest_mismatch") or []),
                "missing_raw": val_stats["missing_raw"] + (
                    train_stats.get("missing_raw") or []),
                "label_count_mismatch": (val_stats["label_count_mismatch"]
                                         + (train_stats.get("label_count_mismatch") or [])),
                "ignored_labels_val": val_stats["ignored_labels"],
                "ignored_labels_train": train_stats.get("ignored_labels") or {},
                "skipped_degenerate": (val_stats["skipped_degenerate"]
                                       + int(train_stats.get("skipped_degenerate") or 0)),
            },
        },
        "config_snapshot": {
            "green_max": green_max,
            "turning_max": turning_max,
            "enable_anti_glare": bool(ripeness_cfg.get("enable_anti_glare", True)),
            "glare_v_min": ripeness_cfg.get("glare_v_min"),
            "glare_s_max": ripeness_cfg.get("glare_s_max"),
            "w_hsv_red": ripeness_cfg.get("w_hsv_red"),
            "w_lab_a": ripeness_cfg.get("w_lab_a"),
        },
        "default_thresholds": {
            "eval_val_anti_glare_on": default_eval,
            "eval_val_anti_glare_off": default_eval_off,
            "delta_accuracy_on_minus_off": round(
                float(default_eval["accuracy"]) - float(default_eval_off["accuracy"]), 6),
            "delta_macro_f1_on_minus_off": round(
                float(default_eval["macro_f1"]) - float(default_eval_off["macro_f1"]), 6),
        },
        "calibration": calibrated,
        "glare_injection": glare,
        "score_distribution": distribution,
        "recommendations": [],
    }

    # --- 建议（写入报告，不修改 pipeline.yaml）---
    recs: List[Dict[str, Any]] = []
    if calibrated.get("enabled"):
        if calibrated["recommend_apply"]:
            recs.append({
                "parameter": "perception.ripeness.green_max / turning_max",
                "current": [green_max, turning_max],
                "recommended": [calibrated["best"]["green_max"], calibrated["best"]["turning_max"]],
                "reason": (
                    f"train 网格搜索后 val Macro-F1 提升 {calibrated['delta_val_macro_f1']:+.4f}"
                    f"（>= {args.min_f1_gain}），建议在确认产线数据分布后正式改配置"
                ),
                "applied": False,
            })
        else:
            recs.append({
                "parameter": "perception.ripeness.green_max / turning_max",
                "current": [green_max, turning_max],
                "recommended": [green_max, turning_max],
                "reason": (
                    f"校准后 val Macro-F1 仅变化 {calibrated['delta_val_macro_f1']:+.4f}"
                    f"（< {args.min_f1_gain}），默认阈值已接近最优，保持 0.35 / 0.75 不变"
                ),
                "applied": False,
            })
    glare_on = (glare.get("anti_glare_on") or {}).get("ripe_recall")
    glare_off = (glare.get("anti_glare_off") or {}).get("ripe_recall")
    if glare_on is not None and glare_off is not None:
        recs.append({
            "parameter": "perception.ripeness.enable_anti_glare",
            "current": True,
            "recommended": True,
            "reason": (
                f"合成 25-35% 强高光注入后，抗反光开启的熟果保持率 "
                f"{float(glare_on) * 100:.1f}% vs 关闭 {float(glare_off) * 100:.1f}%"
            ),
            "applied": False,
        })
    payload["recommendations"] = recs

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    render_report(
        Path(args.figure),
        default_eval=default_eval,
        calibrated_eval=calibrated_val,
        distribution=distribution,
        glare=glare,
        header="Branch-2 ripeness: real GT evaluation (34 val images, Zenodo 6656332)",
    )

    print("\n[Step8] 高光注入消融：")
    for key in ("anti_glare_on", "anti_glare_off"):
        block = glare.get(key) or {}
        print(f"  {key:<16} RIPE 保持率={float(block.get('ripe_recall', 0)) * 100:.1f}% "
              f"平均掉分={float(block.get('mean_score_drop', 0)):.3f}")
    print(f"\n[Step8] 报告 -> {out_path}")
    print(f"[Step8] 图   -> {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
