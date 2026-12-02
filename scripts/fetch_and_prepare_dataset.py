"""Step 7：免登录公开源自动拉取真实草莓实例分割数据集 + 格式统一 + 抽样 + 单类归并。

设计目标
--------
**全程无需人工下载 / 注册 / 点网页**，一条命令把真实数据整理成训练集::

    py -3.10 scripts/fetch_and_prepare_dataset.py --source auto --threads 12

能力范围
--------
1. **多源解析（全部免鉴权）**
   * ``zenodo``：Zenodo 公开记录（DOI / record id），走官方 REST API 取文件清单；
   * ``hf``：Hugging Face 数据集（默认直连 ``huggingface.co``，不通时自动切换
     ``hf-mirror.com`` 镜像），按 ``siblings`` 清单逐文件下载；
   * ``github``：公开仓库源码包（``codeload``），适合带标注的轻量仓库；
   * ``local``：已下载到本地的原始目录，便于二次复跑。
2. **四种标注格式统一为 YOLO-seg**
   * ``labelme``：``*.json`` 的 ``shapes[].points`` 多边形（支持 rectangle 退化）；
   * ``coco``：``annotations[].segmentation`` 多边形列表（RLE 掩码不支持，会明确计数）；
   * ``mask_png``：逐实例灰度掩码（StrawDI 风格），``cv2.findContours`` + ``approxPolyDP``；
   * ``yolo``：原生 YOLO-seg，仅做合法性校验与类别重映射。
3. **抽样与划分**
   * 图数 > ``--max-images``（默认 600）时按固定种子**分层抽样**，优先保留同时含
     青果 / 转色 / 成熟的多阶段样本；200~600 张全量保留；
   * 源集若自带 ``train/test`` 则复用（test → val），否则按 ``--val-ratio``（默认 0.2）划分。
4. **单类归并**：直接调用 Step 2 的 ``scripts/prepare_agnostic_dataset.py``，
   输出 ``0: strawberry`` 标准训练集（含 ``data.yaml``），并把来源、许可证、
   原始 / 清洗后图数与实例数写入 ``dataset_source.json``。

重要约束
--------
* **不做任何伪造**：脚本只下载公开数据，绝不生成合成图；源不可用时明确报错退出；
* 原始目录只读：转换结果写到 ``data/raw/strawberry_yolo``，清洗结果写到
  ``data/processed/agnostic_seg``，绝不修改 ``data/raw/<原始源>``；
* 所有网络请求可通过 ``--proxy`` / 环境变量 / 本机 7890 端口代理；
* 依赖仅标准库 + NumPy + OpenCV（延迟导入），与路线 A 其余模块保持一致。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.downloader import (  # noqa: E402
    build_opener,
    chunked_download,
    detect_proxy,
    http_get_json,
    join_url,
    parallel_download,
    sequential_download,
    sha256_file,
)
from prepare_agnostic_dataset import CleanStats, prepare_dataset  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
JSON_EXTS = {".json"}

# 成熟度标准化：标签名 -> 规范阶段（只用于抽样分层与统计，最终统一为单类 0）
RIPE_ALIASES = {
    "ripe", "mature", "red", "harvest", "harvestable", "fully-ripe", "fully ripe",
    "成熟", "熟", "红",
}
TURNING_ALIASES = {
    "turning", "semi-mature", "semi mature", "semimature", "half-ripe", "half ripe",
    "pink", "breaker", "转色", "半熟",
}
GREEN_ALIASES = {
    "green", "immature", "unripe", "white", "青", "未熟",
}
GENERIC_FRUIT_ALIASES = {
    "strawberry", "strawberries", "berry", "fruit", "fruit-body", "草莓", "果",
}
NON_FRUIT_HINTS = {
    "pipe", "flower", "runner", "old-truss", "old truss", "old-leaf", "old leaf",
    "leaf", "stem", "calyx", "background", "ground", "weed", "label", "person",
}
STAGE_CLASS_ID = {"green": 0, "turning": 1, "ripe": 2, "fruit": 0}
STAGE_ORDER = ("green", "turning", "ripe")

# 逐实例索引掩码（0=背景，1..N=实例编号）的常见目录名。
# groundtruth / ground_truth / gt 用于 StrawDI_Db1 这类“图像目录 + 同名掩码目录”的布局。
MASK_DIR_NAMES = {
    "masks", "mask", "labels_png", "annotations_png",
    "groundtruth", "ground_truth", "ground-truth", "gt",
}

# StrawDI_Db1：3100 张 1008x756 PNG，逐实例索引掩码，官方划分 2800/100/200。
# 官方站只提供 Google Drive 单文件，需带 confirm + uuid 才能下载。
STRAWDI_FILE_ID = "1elFB-q9dgPbfnleA7qIrTb96Qsli8PZl"
STRAWDI_DOI = "10.5281/zenodo.14648985"
# 官方文件总字节数；据此判断本地副本是否完整，完整则完全跳过联网
STRAWDI_TOTAL_BYTES = 4392323486


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    """一张待写入 YOLO-seg 的图片及其全部实例多边形。"""

    image_path: Path
    split: str = ""                                   # 'train' / 'val' / ''（待划分）
    instances: List[Tuple[int, List[float]]] = field(default_factory=list)
    class_hist: Dict[str, int] = field(default_factory=dict)  # 规范阶段 -> 实例数
    width: int = 0
    height: int = 0

    @property
    def stem(self) -> str:
        return self.image_path.stem

    @property
    def n_instances(self) -> int:
        return len(self.instances)

    def maturity_signature(self) -> Tuple[str, ...]:
        """返回该图包含的成熟度阶段集合（用于分层抽样）。"""
        return tuple(sorted(self.class_hist))


@dataclass
class ConvertStats:
    """一次格式转换的统计。"""

    format: str = ""
    images_seen: int = 0
    images_kept: int = 0
    images_skipped: int = 0
    instances: int = 0
    polygons_dropped: int = 0
    rle_annotations: int = 0
    invalid_lines: int = 0
    label_histogram: Dict[str, int] = field(default_factory=dict)
    skip_reasons: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def skip(self, reason: str) -> None:
        self.images_skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "images_seen": self.images_seen,
            "images_kept": self.images_kept,
            "images_skipped": self.images_skipped,
            "instances": self.instances,
            "polygons_dropped": self.polygons_dropped,
            "rle_annotations": self.rle_annotations,
            "invalid_lines": self.invalid_lines,
            "label_histogram": dict(sorted(self.label_histogram.items())),
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# 标签与几何（纯函数，便于离线单测）
# --------------------------------------------------------------------------- #
def canonical_stage(label: str, extra_fruit_labels: Sequence[str] = ()) -> Optional[str]:
    """把任意标注名映射为 ``green`` / ``turning`` / ``ripe`` / ``fruit``。

    返回 ``None`` 表示**不是草莓果实**（Pipe / Flower / Leaf 等），应被丢弃。
    """
    text = str(label or "").strip().lower().replace("_", "-")
    if not text:
        return None
    if any(alias in text for alias in NON_FRUIT_HINTS):
        return None
    compact = text.replace("-", " ").strip()
    if text in RIPE_ALIASES or compact in RIPE_ALIASES:
        return "ripe"
    if text in TURNING_ALIASES or compact in TURNING_ALIASES:
        return "turning"
    if text in GREEN_ALIASES or compact in GREEN_ALIASES:
        return "green"
    extras = {str(item).strip().lower() for item in extra_fruit_labels if str(item).strip()}
    if text in GENERIC_FRUIT_ALIASES or compact in GENERIC_FRUIT_ALIASES or text in extras:
        return "fruit"
    # 形如 "strawberry-green" / "green_strawberry" 的复合标签
    for stage, aliases in (
        ("green", GREEN_ALIASES),
        ("turning", TURNING_ALIASES),
        ("ripe", RIPE_ALIASES),
    ):
        if any(alias in compact for alias in aliases) and any(
            fruit in compact for fruit in GENERIC_FRUIT_ALIASES
        ):
            return stage
    return None


def polygon_area_ratio(flat_coords: Sequence[float]) -> float:
    """鞋带公式计算归一化多边形的面积占比（0~1）。"""
    if len(flat_coords) < 6:
        return 0.0
    xs = [float(flat_coords[i]) for i in range(0, len(flat_coords), 2)]
    ys = [float(flat_coords[i]) for i in range(1, len(flat_coords), 2)]
    area = 0.0
    count = len(xs)
    for index in range(count):
        nxt = (index + 1) % count
        area += xs[index] * ys[nxt] - xs[nxt] * ys[index]
    return abs(area) * 0.5


def normalize_polygon(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
    *,
    min_area_ratio: float = 2e-5,
) -> Optional[List[float]]:
    """把像素坐标多边形裁剪到图像范围并归一化为 ``[x1, y1, x2, y2, ...]``。

    规则
    ----
    * 非有限值直接判为非法；
    * 坐标裁剪到 ``[0, W]`` / ``[0, H]``（归一化后 0~1，保留边界像素不被压缩）；
    * 去掉相邻重复点（容差 1e-6），少于 3 个点返回 ``None``；
    * 归一化面积占比小于 ``min_area_ratio`` 的退化多边形返回 ``None``。
    """
    if width <= 0 or height <= 0:
        return None
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy 是本项目基础依赖
        raise

    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3:
        return None
    finite = np.isfinite(array).all(axis=1)
    array = array[finite]
    if len(array) < 3:
        return None
    array[:, 0] = np.clip(array[:, 0], 0.0, float(width))
    array[:, 1] = np.clip(array[:, 1], 0.0, float(height))
    normalized = np.stack([array[:, 0] / float(width), array[:, 1] / float(height)], axis=1)
    kept: List[List[float]] = []
    for point in normalized:
        if kept and abs(point[0] - kept[-1][0]) < 1e-6 and abs(point[1] - kept[-1][1]) < 1e-6:
            continue
        kept.append([float(point[0]), float(point[1])])
    if len(kept) >= 2 and abs(kept[0][0] - kept[-1][0]) < 1e-6 and abs(kept[0][1] - kept[-1][1]) < 1e-6:
        kept.pop()
    if len(kept) < 3:
        return None
    flat = [coord for point in kept for coord in point]
    if polygon_area_ratio(flat) < float(min_area_ratio):
        return None
    return [round(value, 6) for value in flat]


def read_image_size(path: Path) -> Tuple[int, int]:
    """读取图像宽高；失败返回 ``(0, 0)``（调用方按跳过处理）。"""
    try:
        from src.video_io import read_image
    except ImportError:  # pragma: no cover
        return 0, 0
    image = read_image(path)
    if image is None:
        return 0, 0
    return int(image.shape[1]), int(image.shape[0])


def _split_from_path(path: Path) -> str:
    """从路径片段推断划分：train / val / test / 其它（空串）。

    ``test`` 单独保留而不并入 ``val``：部分数据集（如 StrawDI_Db1）自带官方测试集，
    是唯一的 held-out 评测集，混进验证集会失去独立评估的意义。
    """
    parts = {part.lower() for part in path.parts}
    if parts & {"train", "training", "trainset"}:
        return "train"
    if parts & {"test", "tests", "testset"}:
        return "test"
    if parts & {"val", "valid", "validation", "valset"}:
        return "val"
    return ""


# --------------------------------------------------------------------------- #
# 格式识别
# --------------------------------------------------------------------------- #
def detect_annotation_format(root: Path) -> str:
    """自动识别标注格式，返回 ``labelme`` / ``coco`` / ``yolo`` / ``mask_png``。

    优先级：labelme → coco → yolo → mask_png；无法识别时返回空串。
    """
    root = Path(root)
    if not root.is_dir():
        return ""
    json_files = [p for p in root.rglob("*.json") if p.is_file()]
    for candidate in json_files[:40]:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            if "shapes" in payload and "imagePath" in payload:
                return "labelme"
            if {"annotations", "images", "categories"} <= set(payload):
                return "coco"
    if any((root / "labels").rglob("*.txt")) or any(
        directory.is_dir() and directory.name == "labels" for directory in root.rglob("labels")
    ):
        return "yolo"
    # 逐实例掩码：存在 masks / mask / labels_png / groundtruth 目录且里面有 PNG
    for directory in root.rglob("*"):
        if (
            directory.is_dir()
            and directory.name.lower() in MASK_DIR_NAMES
            and any(directory.glob("*.png"))
        ):
            return "mask_png"
    return ""


# --------------------------------------------------------------------------- #
# 转换器：labelme
# --------------------------------------------------------------------------- #
def _load_labelme(
    root: Path,
    stats: ConvertStats,
    extra_fruit_labels: Sequence[str],
) -> List[Sample]:
    """扫描 labelme JSON，返回样本列表（不写盘）。"""
    samples: List[Sample] = []
    json_files = sorted(p for p in Path(root).rglob("*.json") if p.is_file())
    stats.format = "labelme"
    for json_path in json_files:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            stats.skip("json_parse_error")
            continue
        if not isinstance(payload, dict) or "shapes" not in payload:
            continue
        stats.images_seen += 1

        image_path = _resolve_labelme_image(json_path, payload)
        if image_path is None:
            stats.skip("image_missing")
            continue
        actual_w, actual_h = read_image_size(image_path)
        if actual_w <= 0 or actual_h <= 0:
            stats.skip("image_unreadable")
            continue
        width = int(payload.get("imageWidth") or 0) or actual_w
        height = int(payload.get("imageHeight") or 0) or actual_h
        # 标注尺寸与实际图片不一致时按比例缩放（常见于重采样后的公开集）
        scale_x = actual_w / float(width) if width else 1.0
        scale_y = actual_h / float(height) if height else 1.0
        width, height = actual_w, actual_h

        sample = Sample(image_path=image_path, split=_split_from_path(json_path), width=width, height=height)
        for shape in payload.get("shapes") or []:
            if not isinstance(shape, dict):
                continue
            stage = canonical_stage(str(shape.get("label", "")), extra_fruit_labels)
            if stage is None:
                continue
            shape_type = str(shape.get("shape_type", "polygon")).lower()
            raw_points = shape.get("points") or []
            if shape_type == "rectangle" and len(raw_points) == 2:
                (x1, y1), (x2, y2) = raw_points[0], raw_points[1]
                raw_points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            elif shape_type not in {"polygon", "linestrip", "rectangle", "circle"}:
                stats.polygons_dropped += 1
                continue
            scaled = [
                [float(point[0]) * scale_x, float(point[1]) * scale_y]
                for point in raw_points
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            flat = normalize_polygon(scaled, width, height)
            if flat is None:
                stats.polygons_dropped += 1
                continue
            sample.instances.append((STAGE_CLASS_ID[stage], flat))
            sample.class_hist[stage] = sample.class_hist.get(stage, 0) + 1
            stats.label_histogram[stage] = stats.label_histogram.get(stage, 0) + 1

        if not sample.instances:
            stats.skip("no_fruit_polygon")
            continue
        samples.append(sample)
        stats.images_kept += 1
        stats.instances += len(sample.instances)
    return samples


def _resolve_labelme_image(json_path: Path, payload: Dict[str, Any]) -> Optional[Path]:
    """定位 labelme JSON 对应的图片（优先 imagePath，其次同名文件）。"""
    image_name = str(payload.get("imagePath") or "").strip()
    if image_name:
        candidate = (json_path.parent / image_name).resolve()
        if candidate.is_file():
            return candidate
        # imagePath 带子目录时取 basename 再找
        candidate = json_path.parent / Path(image_name).name
        if candidate.is_file():
            return candidate
    for suffix in IMAGE_EXTS:
        candidate = json_path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    # 大小写不敏感兜底（Windows 常见 .JPG）
    lowered = json_path.stem.lower()
    for candidate in json_path.parent.iterdir():
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTS and candidate.stem.lower() == lowered:
            return candidate
    return None


# --------------------------------------------------------------------------- #
# 转换器：COCO JSON
# --------------------------------------------------------------------------- #
def _load_coco(
    root: Path,
    stats: ConvertStats,
    extra_fruit_labels: Sequence[str],
) -> List[Sample]:
    """解析 COCO 实例分割 JSON（仅多边形，RLE 计数并跳过）。"""
    stats.format = "coco"
    json_files = sorted(p for p in Path(root).rglob("*.json") if p.is_file())
    samples: List[Sample] = []
    for json_path in json_files:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or not {"annotations", "images", "categories"} <= set(payload):
            continue
        category_stage: Dict[int, str] = {}
        for category in payload.get("categories") or []:
            stage = canonical_stage(str(category.get("name", "")), extra_fruit_labels)
            if stage is not None:
                category_stage[int(category.get("id", -1))] = stage
        if not category_stage:
            stats.warnings.append(f"{json_path.name}: 未匹配到任何草莓类别")
            continue

        by_image: Dict[int, List[Tuple[int, str, List[float]]]] = defaultdict(list)
        for annotation in payload.get("annotations") or []:
            category_id = int(annotation.get("category_id", -1))
            stage = category_stage.get(category_id)
            if stage is None or bool(annotation.get("iscrowd")):
                continue
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, dict):
                stats.rle_annotations += 1
                continue
            if not isinstance(segmentation, (list, tuple)):
                stats.polygons_dropped += 1
                continue
            for polygon in segmentation:
                if not isinstance(polygon, (list, tuple)) or len(polygon) < 6:
                    stats.polygons_dropped += 1
                    continue
                points = [
                    [float(polygon[i]), float(polygon[i + 1])]
                    for i in range(0, len(polygon) - 1, 2)
                ]
                by_image[int(annotation.get("image_id", -1))].append(
                    (STAGE_CLASS_ID[stage], stage, points)
                )
                stats.label_histogram[stage] = stats.label_histogram.get(stage, 0) + 1

        images_index = {int(item.get("id", -1)): item for item in payload.get("images") or []}
        for image_id, polygons in by_image.items():
            info = images_index.get(image_id)
            if not info:
                continue
            stats.images_seen += 1
            image_path = _resolve_coco_image(root, json_path, str(info.get("file_name", "")))
            if image_path is None:
                stats.skip("image_missing")
                continue
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            if width <= 0 or height <= 0:
                width, height = read_image_size(image_path)
            if width <= 0 or height <= 0:
                stats.skip("image_unreadable")
                continue
            actual_w, actual_h = read_image_size(image_path)
            scale_x = (actual_w / width) if (actual_w and width) else 1.0
            scale_y = (actual_h / height) if (actual_h and height) else 1.0
            width, height = actual_w or width, actual_h or height

            sample = Sample(image_path=image_path, split=_split_from_path(image_path), width=width, height=height)
            for class_id, stage, points in polygons:
                scaled = [[x * scale_x, y * scale_y] for x, y in points]
                flat = normalize_polygon(scaled, width, height)
                if flat is None:
                    stats.polygons_dropped += 1
                    continue
                sample.instances.append((class_id, flat))
                sample.class_hist[stage] = sample.class_hist.get(stage, 0) + 1
            if not sample.instances:
                stats.skip("no_fruit_polygon")
                continue
            samples.append(sample)
            stats.images_kept += 1
            stats.instances += len(sample.instances)
    return samples


def _resolve_coco_image(root: Path, json_path: Path, file_name: str) -> Optional[Path]:
    """在若干常见布局中定位 COCO 图片。"""
    name = Path(file_name).name
    candidates = [
        root / file_name,
        json_path.parent / file_name,
        json_path.parent / name,
        json_path.parent.parent / file_name,
    ]
    for directory in {root, root / "images", json_path.parent, json_path.parent.parent}:
        candidates.append(directory / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    for candidate in root.rglob(name):
        if candidate.is_file():
            return candidate.resolve()
    return None


# --------------------------------------------------------------------------- #
# 转换器：逐实例 PNG 掩码（StrawDI 风格）
# --------------------------------------------------------------------------- #
def _load_mask_png(
    root: Path,
    stats: ConvertStats,
    extra_fruit_labels: Sequence[str],
    *,
    images_dir: Optional[Path] = None,
    masks_dir: Optional[Path] = None,
    approx_epsilon: float = 0.002,
) -> List[Sample]:
    """读取逐实例灰度掩码，提取轮廓多边形。

    掩码约定：``0`` 为背景，``1..N`` 为不同实例的灰度值（StrawDI / 常见实例
    分割标注）。每个实例取面积最大的外轮廓，``approxPolyDP`` 简化后归一化。
    """
    import cv2  # lazy import

    from src.video_io import read_image

    stats.format = "mask_png"
    base = Path(images_dir or root)
    masks = Path(masks_dir) if masks_dir else None

    # 按文件名索引掩码。StrawDI_Db1 的布局是 <split>/images/*.png 与
    # <split>/groundtruth/*.png，掩码不在同一层，必须跨子目录收集。
    mask_dirs: set = set()
    mask_index: Dict[str, Path] = {}
    if masks is not None:
        mask_dirs.add(masks)
        mask_index = {path.stem: path for path in sorted(masks.glob("*.png"))}
    else:
        for directory in sorted(root.rglob("*")):
            if directory.is_dir() and directory.name.lower() in MASK_DIR_NAMES:
                mask_dirs.add(directory)
                for path in sorted(directory.glob("*.png")):
                    # 仅补空缺：同名掩码来自不同 split 时保留首次出现的目录，
                    # 避免把 val/test 的掩码错配到 train 图
                    mask_index.setdefault(path.stem, path)
    if not mask_index:
        stats.warnings.append("未找到掩码目录（masks/mask/groundtruth 等）")
        return []

    samples: List[Sample] = []
    for image_path in sorted(p for p in base.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        if image_path.parent in mask_dirs:
            continue  # 跳过掩码目录里的 PNG，避免把掩码当原图
        stats.images_seen += 1
        mask_path = mask_index.get(image_path.stem)
        if mask_path is None:
            stats.skip("mask_missing")
            continue
        mask = read_image(mask_path, flags=cv2.IMREAD_UNCHANGED)
        image_size = read_image_size(image_path)
        if mask is None or image_size == (0, 0):
            stats.skip("image_unreadable")
            continue
        width, height = image_size
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.shape[1] != width or mask.shape[0] != height:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        sample = Sample(image_path=image_path, split=_split_from_path(image_path), width=width, height=height)
        for value in [int(v) for v in sorted(set(mask.reshape(-1).tolist())) if int(v) > 0]:
            binary = (mask == value).astype("uint8")
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                stats.polygons_dropped += 1
                continue
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) < 8.0:
                stats.polygons_dropped += 1
                continue
            epsilon = max(0.5, float(approx_epsilon) * cv2.arcLength(contour, True))
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            flat = normalize_polygon(approx.tolist(), width, height)
            if flat is None:
                stats.polygons_dropped += 1
                continue
            sample.instances.append((STAGE_CLASS_ID["fruit"], flat))
            sample.class_hist["fruit"] = sample.class_hist.get("fruit", 0) + 1
            stats.label_histogram["fruit"] = stats.label_histogram.get("fruit", 0) + 1
        if not sample.instances:
            stats.skip("no_fruit_polygon")
            continue
        samples.append(sample)
        stats.images_kept += 1
        stats.instances += len(sample.instances)
    return samples


# --------------------------------------------------------------------------- #
# 转换器：原生 YOLO-seg
# --------------------------------------------------------------------------- #
def _load_yolo(
    root: Path,
    stats: ConvertStats,
    extra_fruit_labels: Sequence[str],
) -> List[Sample]:
    """校验并读取原生 YOLO-seg 数据集（支持 images/labels 平行目录）。"""
    stats.format = "yolo"
    root = Path(root)
    names = _read_yolo_names(root)
    images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    samples: List[Sample] = []
    for image_path in images:
        stats.images_seen += 1
        label_path = _yolo_label_for(image_path, root)
        if label_path is None or not label_path.is_file():
            stats.skip("label_missing")
            continue
        width, height = read_image_size(image_path)
        if width <= 0 or height <= 0:
            stats.skip("image_unreadable")
            continue
        sample = Sample(image_path=image_path, split=_split_from_path(image_path), width=width, height=height)
        for raw_line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.split()
            try:
                class_id = int(tokens[0])
                coords = [float(token) for token in tokens[1:]]
            except (ValueError, IndexError):
                stats.invalid_lines += 1
                continue
            if len(coords) < 6 or len(coords) % 2 != 0 or any(not math.isfinite(v) for v in coords):
                stats.invalid_lines += 1
                continue
            if any(v < -1e-6 or v > 1.0 + 1e-6 for v in coords):
                stats.invalid_lines += 1
                continue
            class_name = names.get(class_id, "")
            stage = canonical_stage(class_name, extra_fruit_labels) or "fruit"
            flat = [round(min(1.0, max(0.0, value)), 6) for value in coords]
            if polygon_area_ratio(flat) < 2e-5:
                stats.polygons_dropped += 1
                continue
            sample.instances.append((STAGE_CLASS_ID[stage], flat))
            sample.class_hist[stage] = sample.class_hist.get(stage, 0) + 1
            stats.label_histogram[stage] = stats.label_histogram.get(stage, 0) + 1
        if not sample.instances:
            stats.skip("no_fruit_polygon")
            continue
        samples.append(sample)
        stats.images_kept += 1
        stats.instances += len(sample.instances)
    return samples


def _read_yolo_names(root: Path) -> Dict[int, str]:
    """读取 data.yaml 中的 ``names``（缺失时返回空映射）。"""
    for candidate in [root / "data.yaml", *root.glob("*.yaml"), *root.glob("*.yml")]:
        if not candidate.is_file():
            continue
        try:
            import yaml
        except ImportError:  # pragma: no cover
            return {}
        try:
            payload = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            continue
        names = payload.get("names")
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, list):
            return {index: str(value) for index, value in enumerate(names)}
    return {}


def _yolo_label_for(image_path: Path, root: Path) -> Optional[Path]:
    """由图片路径推导 YOLO 标签路径（images/ -> labels/）。"""
    parts = list(image_path.parts)
    if "images" in parts:
        index = len(parts) - 1 - parts[::-1].index("images")
        replaced = parts[:index] + ["labels"] + parts[index + 1:]
        return Path(*replaced).with_suffix(".txt")
    try:
        relative = image_path.relative_to(root)
    except ValueError:
        return None
    return (root / "labels" / relative).with_suffix(".txt")


def load_samples(
    root: Path,
    *,
    fmt: str = "auto",
    extra_fruit_labels: Sequence[str] = (),
) -> Tuple[List[Sample], ConvertStats, str]:
    """按格式加载样本；``fmt='auto'`` 时自动识别。"""
    root = Path(root)
    resolved = detect_annotation_format(root) if fmt in {"auto", ""} else fmt
    stats = ConvertStats(format=resolved)
    if resolved == "labelme":
        samples = _load_labelme(root, stats, extra_fruit_labels)
    elif resolved == "coco":
        samples = _load_coco(root, stats, extra_fruit_labels)
    elif resolved == "mask_png":
        samples = _load_mask_png(root, stats, extra_fruit_labels)
    elif resolved == "yolo":
        samples = _load_yolo(root, stats, extra_fruit_labels)
    else:
        raise ValueError(
            f"无法识别的标注格式：{root}（支持 labelme / coco / mask_png / yolo，可用 --format 指定）"
        )
    return samples, stats, resolved


# --------------------------------------------------------------------------- #
# 抽样与划分
# --------------------------------------------------------------------------- #
def stratified_sample(samples: Sequence[Sample], max_images: int, seed: int = 42) -> List[Sample]:
    """按成熟度阶段分层抽样，控制总量不超过 ``max_images``。

    * 图数不超过上限时全量返回；
    * 以「主导成熟度」（实例数最多的阶段）分桶，按桶大小比例分配配额（最大余数法），
      每桶至少 1 张，保证青果 / 转色 / 成熟都不缺席；
    * 桶内优先取**同时含多个阶段**的图片（更贴近真实遮挡 / 多果场景），
      再用固定种子打散，保证可复现。
    """
    total = len(samples)
    limit = max(0, int(max_images))
    if limit <= 0 or total <= limit:
        return list(samples)

    buckets: Dict[str, List[Sample]] = defaultdict(list)
    for sample in samples:
        if sample.class_hist:
            dominant = max(sample.class_hist.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            dominant = "fruit"
        buckets[dominant].append(sample)

    order = sorted(buckets, key=lambda key: (-len(buckets[key]), key))
    if limit < len(order):
        # 上限比阶段数还少：只保留最大的若干桶
        order = order[:limit]

    sizes = {key: len(buckets[key]) for key in order}
    total_bucket = sum(sizes.values()) or 1
    exact = {key: sizes[key] * limit / total_bucket for key in order}
    quota = {key: max(1, int(math.floor(exact[key]))) for key in order}
    # 配额可能超上限（每桶至少 1），先保证不超
    while sum(quota.values()) > limit and quota:
        victim = max(quota, key=lambda key: quota[key])
        quota[victim] -= 1
        if quota[victim] <= 0:
            quota.pop(victim)
    if not quota:  # 极端情况：上限小于阶段数
        quota = {order[0]: limit}
    # 最大余数法补齐剩余名额
    remainder = limit - sum(quota.values())
    fractions = sorted(
        (key for key in quota),
        key=lambda key: (-(exact[key] - math.floor(exact[key])), key),
    )
    cursor = 0
    while remainder > 0 and fractions:
        key = fractions[cursor % len(fractions)]
        if quota[key] < sizes[key]:
            quota[key] += 1
            remainder -= 1
        cursor += 1
        if cursor > len(fractions) * 4 and all(quota[k] >= sizes[k] for k in quota):
            break

    rng = random.Random(seed)
    selected: List[Sample] = []
    for key in order:
        pool = list(buckets[key])
        rng.shuffle(pool)
        pool.sort(key=lambda item: -len(item.class_hist))  # 多阶段样本优先（稳定排序）
        selected.extend(pool[: quota.get(key, 0)])
    selected.sort(key=lambda item: str(item.image_path).lower())
    return selected


def assign_splits(
    samples: Sequence[Sample],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> List[Sample]:
    """确定每张图的 train / val 归属。

    * 源集已有 train / val 划分则原样保留；
    * 无划分（split 为空）的样本按 ``val_ratio`` 随机划分，固定种子；
    * 保证 val 至少有 1 张、train 至少有 1 张（样本数 >= 2 时）。
    """
    rng = random.Random(seed)
    result = [
        Sample(
            image_path=sample.image_path,
            split=sample.split,
            instances=list(sample.instances),
            class_hist=dict(sample.class_hist),
            width=sample.width,
            height=sample.height,
        )
        for sample in samples
    ]
    # 只重划分“未标注划分”的样本；源数据集显式给出的 train/val/test 原样保留
    unsplit = [sample for sample in result if not sample.split]
    if unsplit:
        rng.shuffle(unsplit)
        ratio = min(0.9, max(0.05, float(val_ratio)))
        val_count = max(1, int(round(len(unsplit) * ratio))) if len(unsplit) > 1 else 0
        for index, sample in enumerate(unsplit):
            sample.split = "val" if index < val_count else "train"

    has_train = any(sample.split == "train" for sample in result)
    has_val = any(sample.split == "val" for sample in result)
    if result and not has_val:
        # 全部落在 train 时，挪一张到 val（test 不参与补位，保持独立）
        movable = [sample for sample in result if sample.split == "train"]
        if len(movable) > 1:
            movable[-1].split = "val"
    if result and not has_train:
        movable = [sample for sample in result if sample.split == "val"]
        if len(movable) > 1:
            movable[-1].split = "train"
    return result


def file_digest(path: Path) -> str:
    """计算图片文件内容摘要（用于发现完全重复的图片）。"""
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def dedupe_samples(samples: Sequence[Sample]) -> Tuple[List[Sample], Dict[str, Any]]:
    """去除**内容完全相同**的重复图片，并统计重复是否跨 split（即数据泄漏）。

    公开数据集常见问题：同一帧同时出现在 train 与 test 目录。本函数只保留
    每组重复的第一张，并返回 ``cross_split_groups``（跨 split 的重复组数），
    供主流程决定是否丢弃源划分、重新按 8:2 划分。
    """
    seen: Dict[str, List[Sample]] = {}
    order: List[str] = []
    for sample in samples:
        try:
            digest = file_digest(sample.image_path)
        except OSError:
            digest = f"path:{sample.image_path}"
        if digest not in seen:
            seen[digest] = []
            order.append(digest)
        seen[digest].append(sample)

    duplicates = sum(len(items) - 1 for items in seen.values())
    cross_split = 0
    examples: List[Dict[str, Any]] = []
    for digest in order:
        items = seen[digest]
        splits = {item.split for item in items}
        if len(splits) > 1:
            cross_split += 1
            if len(examples) < 10:
                examples.append(
                    {
                        "files": [item.image_path.name for item in items],
                        "splits": sorted(splits),
                    }
                )
    kept = [seen[digest][0] for digest in order]  # 保持输入顺序，可复现
    return kept, {
        "duplicates_removed": duplicates,
        "unique_images": len(kept),
        "duplicate_groups": sum(1 for items in seen.values() if len(items) > 1),
        "cross_split_groups": cross_split,
        "examples": examples,
    }


def write_yolo_dataset(
    samples: Sequence[Sample],
    dst: Path,
    *,
    copy_images: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """把样本写成标准 YOLO-seg 目录结构，返回统计。

    结构::

        <dst>/images/train/*.jpg
        <dst>/labels/train/*.txt
        <dst>/images/val/*.jpg
        <dst>/labels/val/*.txt
        <dst>/images/test/*.jpg      # 仅当源数据自带 test 划分时生成
        <dst>/labels/test/*.txt
    """
    target = Path(dst)
    if overwrite and target.exists():
        # 只清理本函数负责的两个子目录，避免误删同目录其它产物
        for sub in ("images", "labels"):
            shutil.rmtree(target / sub, ignore_errors=True)
    counts: Dict[str, Dict[str, int]] = {
        "train": {"images": 0, "instances": 0},
        "val": {"images": 0, "instances": 0},
        "test": {"images": 0, "instances": 0},
    }
    used_names: set = set()
    for sample in samples:
        split = sample.split if sample.split in counts else "train"
        stem = sample.stem
        # 不同子目录可能同名（video1_0001 / img0001），用父目录前缀去重
        if stem in used_names:
            stem = f"{sample.image_path.parent.name}_{stem}"
        used_names.add(stem)
        image_dir = target / "images" / split
        label_dir = target / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        if copy_images:
            destination = image_dir / f"{stem}{sample.image_path.suffix.lower()}"
            shutil.copy2(sample.image_path, destination)
        lines = []
        for class_id, coords in sample.instances:
            lines.append(f"{int(class_id)} " + " ".join(f"{value:.6f}" for value in coords))
        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[split]["images"] += 1
        counts[split]["instances"] += len(sample.instances)
    return {"root": str(target), "splits": counts}


# --------------------------------------------------------------------------- #
# 数据源解析与下载
# --------------------------------------------------------------------------- #
def extract_archive(archive: Path, dest: Path) -> Path:
    """解压 zip 到 ``dest``，返回最可能的「数据根目录」。"""
    target = Path(dest)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    return find_dataset_root(target)


def find_dataset_root(root: Path) -> Path:
    """向下探测真正的数据根目录（跳过单一包裹层与 ``__MACOSX``）。"""
    current = Path(root)
    for _ in range(3):
        children = [
            child
            for child in current.iterdir()
            if child.is_dir() and child.name not in {"__MACOSX", ".git"}
        ]
        files = [
            child
            for child in current.iterdir()
            if child.is_file() and child.suffix.lower() not in {".zip", ".json", ".txt", ".md"}
        ]
        if len(children) == 1 and not files:
            current = children[0]
            continue
        break
    return current


def _download_files(
    files: Sequence[Dict[str, Any]],
    dest_dir: Path,
    *,
    proxy: Optional[str],
    threads: int,
    progress: bool = True,
) -> List[Dict[str, Any]]:
    """顺序下载多个文件（每个文件内部多线程分段），返回下载摘要。"""
    records: List[Dict[str, Any]] = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in files:
        url = item["url"]
        name = item.get("name") or Path(url.split("?")[0]).name
        target = dest_dir / name
        if progress:
            print(f"[下载] {name}")
        result = parallel_download(
            url,
            target,
            threads=threads,
            proxy=proxy,
            progress=progress,
            quiet=not progress,
        )
        record = result.to_dict()
        record["label"] = item.get("label", name)
        records.append(record)
    return records


def fetch_zenodo(
    record_id: Union[int, str],
    raw_dir: Path,
    *,
    proxy: Optional[str],
    threads: int,
    prefer_suffixes: Sequence[str] = (".zip", ".tar.gz"),
) -> Dict[str, Any]:
    """从 Zenodo 公开记录拉取文件（免登录），返回元信息 + 本地根目录。"""
    api = f"https://zenodo.org/api/records/{record_id}"
    payload = http_get_json(api, proxy=proxy, timeout=40)
    metadata = payload.get("metadata") or {}
    files = payload.get("files") or []
    if not files:
        raise RuntimeError(f"Zenodo 记录 {record_id} 没有可下载文件")

    # 优先下载压缩包；若没有压缩包则下载全部小文件（图片 + 标注）
    archives = [f for f in files if any(str(f.get("key", "")).endswith(s) for s in prefer_suffixes)]
    chosen = archives or [f for f in files if int(f.get("size", 0)) <= 200 * 1024 * 1024]
    if not chosen:
        raise RuntimeError(f"Zenodo 记录 {record_id} 未找到可下载的压缩包或小文件")

    download_dir = Path(raw_dir) / "_download"
    items = [
        {
            "url": (item.get("links") or {}).get("self") or "",
            "name": str(item.get("key") or "").replace("/", "_"),
            "label": f"zenodo:{record_id}:{item.get('key')}",
        }
        for item in chosen
    ]
    items = [item for item in items if item["url"]]
    records = _download_files(items, download_dir, proxy=proxy, threads=threads)

    extracted_roots: List[Path] = []
    for item, record in zip(items, records):
        local = Path(record["path"])
        if local.suffix.lower() == ".zip":
            extracted_roots.append(
                extract_archive(local, Path(raw_dir) / _safe_stem(local.stem))
            )
        else:
            extracted_roots.append(Path(raw_dir) / _safe_stem(local.stem))
            extracted_roots[-1].mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, extracted_roots[-1] / local.name)
    root = extracted_roots[0] if len(extracted_roots) == 1 else Path(raw_dir)
    return {
        "provider": "zenodo",
        "record": str(record_id),
        "url": f"https://zenodo.org/records/{record_id}",
        "api_url": api,
        "doi": metadata.get("doi"),
        "title": metadata.get("title"),
        "license": (metadata.get("license") or {}).get("id")
        if isinstance(metadata.get("license"), dict)
        else metadata.get("license"),
        "publication_date": metadata.get("publication_date"),
        "creators": [
            creator.get("name")
            for creator in (metadata.get("creators") or [])
            if isinstance(creator, dict)
        ][:8],
        "downloads": records,
        "root": str(root),
    }


def fetch_huggingface(
    dataset_id: str,
    raw_dir: Path,
    *,
    proxy: Optional[str],
    threads: int,
    max_files: int = 4000,
) -> Dict[str, Any]:
    """从 Hugging Face 数据集仓库逐文件下载（自动切换 hf-mirror 镜像）。

    仅支持**文件型**数据集（图片 + json/txt/png 标注）；纯 parquet 数据集会
    明确提示改用 ``datasets`` 库或换源，避免隐式引入重依赖。
    """
    endpoints = []
    direct = f"https://huggingface.co/api/datasets/{dataset_id}"
    mirror = f"https://hf-mirror.com/api/datasets/{dataset_id}"
    direct_ok = False
    try:
        info = http_get_json(direct, proxy=proxy, timeout=25)
        endpoints.append(("huggingface", "https://huggingface.co", info))
        direct_ok = True
    except Exception:  # noqa: BLE001 - 直连失败即切镜像
        pass
    if not direct_ok:
        info = http_get_json(mirror, proxy=proxy, timeout=25)
        endpoints.append(("hf-mirror", "https://hf-mirror.com", info))
    provider, host, info = endpoints[0]

    siblings = [item.get("rfilename", "") for item in info.get("siblings") or []]
    wanted = [
        name
        for name in siblings
        if name
        and not name.startswith(".")
        and Path(name).suffix.lower()
        in IMAGE_EXTS | {".json", ".txt", ".yaml", ".yml", ".csv"}
    ]
    if not wanted:
        raise RuntimeError(
            f"{dataset_id} 未包含图片 + 标注文件（可能为 parquet 格式），"
            "请改用 `datasets` 库或指定 --source zenodo/github"
        )
    if len(wanted) > max_files:
        wanted = wanted[:max_files]

    download_dir = Path(raw_dir) / "_download" / _safe_stem(dataset_id.replace("/", "__"))
    items = [
        {
            "url": join_url(f"{host}/datasets/{dataset_id}/resolve/main", name),
            "name": name.replace("/", "__"),
            "label": f"hf:{dataset_id}:{name}",
        }
        for name in wanted
    ]
    records = _download_files(items, download_dir, proxy=proxy, threads=threads)
    # 还原原始相对路径（把 __ 换回 / 仅影响层级显示，不影响内容）
    return {
        "provider": provider,
        "dataset_id": dataset_id,
        "url": f"{host}/datasets/{dataset_id}",
        "license": (info.get("cardData") or {}).get("license"),
        "downloads": records,
        "root": str(download_dir),
        "note": "文件按扁平结构落盘，标注中的相对路径已由解析器做 basename 兜底",
    }


def fetch_github(
    repo: str,
    raw_dir: Path,
    *,
    branch: str = "main",
    proxy: Optional[str],
    threads: int,
) -> Dict[str, Any]:
    """下载 GitHub 仓库源码包（codeload），解压后返回数据根目录。"""
    archive = Path(raw_dir) / "_download" / f"{_safe_stem(repo.replace('/', '__'))}.zip"
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    record = parallel_download(
        url, archive, threads=threads, proxy=proxy, progress=True
    ).to_dict()
    root = extract_archive(archive, Path(raw_dir) / _safe_stem(repo.replace("/", "__")))
    return {
        "provider": "github",
        "repo": repo,
        "branch": branch,
        "url": f"https://github.com/{repo}",
        "license": None,
        "downloads": [record],
        "root": str(root),
    }


def _strawdi_confirm_token(proxy: Optional[str], file_id: str, timeout: float = 25.0) -> str:
    """取 Google Drive 大文件确认页里的 ``uuid``。

    4 GB 以上文件首请求只返回 "can't scan for viruses" 的 HTML 表单，
    必须带上 ``uuid`` + ``confirm=t`` 才会真正传输字节。

    ``timeout`` 刻意收紧到 25 s：这个请求在分块下载里会被周期性调用，一旦
    TLS 握手卡住，线程会长时间停在原地（曾导致整个下载静止）。
    """
    opener = build_opener(proxy)
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download"
    with opener.open(url, timeout=timeout) as response:
        html = response.read().decode("utf-8", "replace")
    match = re.search(r'name="uuid"\s+value="([^"]+)"', html)
    if not match:
        raise RuntimeError(
            "Google Drive 确认页未返回 uuid：文件可能已可直下、链接失效或配额超限"
        )
    return match.group(1)


def fetch_strawdi(
    raw_dir: Path,
    *,
    proxy: Optional[str],
    threads: int,
    file_id: str = STRAWDI_FILE_ID,
) -> Dict[str, Any]:
    """下载 StrawDI_Db1（官方 Google Drive 单文件，4.09 GB）并解压。

    注意 ``threads`` 对本源无效：Google Drive 会把并发分片掐断（实测 6 线程
    只跑完 1/6 片，其余整片失败），因此固定走单连接 + 字节级断点续传。
    """
    download_dir = Path(raw_dir) / "_download"
    archive = download_dir / "StrawDI_Db1.zip"

    # 本地已有完整副本时直接跳过网络：清洗阶段可离线复现，也不会被配额卡住
    if archive.is_file() and archive.stat().st_size == STRAWDI_TOTAL_BYTES:
        record = {
            "url": "https://strawdi.github.io/",
            "path": str(archive),
            "total_bytes": STRAWDI_TOTAL_BYTES,
            "downloaded_bytes": 0,
            "threads": 1,
            "elapsed_s": 0.0,
            "reused": True,
        }
        print(f"[strawdi] 复用本地完整压缩包（{STRAWDI_TOTAL_BYTES / 1073741824:.2f} GB），跳过下载")
    else:
        record = _download_strawdi_archive(archive, proxy=proxy, file_id=file_id)

    # 完整性校验：能读出中央目录且逐条 CRC 通过才算可用
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        entries = len(bundle.namelist())
    if bad:
        raise RuntimeError(f"StrawDI 压缩包损坏，首个坏条目：{bad}")
    print(f"[strawdi] ZIP 校验通过：{entries} 个条目")

    root = extract_archive(archive, Path(raw_dir) / "strawdi_db1")
    return {
        "provider": "strawdi",
        "url": "https://strawdi.github.io/",
        "license": "Academic Use & Non-Commercial License",
        "doi": STRAWDI_DOI,
        "downloads": [record],
        "root": str(root),
        "note": "官方 Google Drive 单文件；禁止再分发原始数据或修改版",
    }


def _download_strawdi_archive(
    archive: Path,
    *,
    proxy: Optional[str],
    file_id: str,
) -> Dict[str, Any]:
    """把 StrawDI 压缩包拉全（支持并发分片，失败由调用方重试）。"""
    archive.parent.mkdir(parents=True, exist_ok=True)

    def url_factory() -> str:
        """每次重连都换一个新 token，避免旧 uuid 过期。"""
        token = _strawdi_confirm_token(proxy, file_id)
        return (
            "https://drive.usercontent.google.com/download"
            f"?id={file_id}&export=download&confirm=t&uuid={token}"
        )

    # 先按 24 MB 小块并发下：配额紧张时连接会在传了几十 MB 后被服务端掐断，
    # 大分片会整片报废，小块只损失一块（实测 6 并发聚合可达单流的 2.4 倍）。
    # 完成后逐块状态记在 .chunks.json，重跑不重下已完成块。
    try:
        return chunked_download(
            url_factory,
            archive,
            expected_bytes=STRAWDI_TOTAL_BYTES,
            proxy=proxy,
            threads=6,
            chunk_size=24 << 20,
            timeout=60,
            retries=4,
        ).to_dict()
    except Exception as exc:  # noqa: BLE001 - 分块失败统一降级到单流
        print(f"\n[strawdi] 分块下载失败（{type(exc).__name__}: {exc}），降级单流续传")
        return sequential_download(
            url_factory,
            archive,
            expected_bytes=STRAWDI_TOTAL_BYTES,
            proxy=proxy,
            timeout=90,
            retries=30,
            compute_sha256=False,
        ).to_dict()


def _safe_stem(name: str) -> str:
    """把任意文件名转成安全的目录名（保留中文，替换路径分隔符）。"""
    text = str(name).strip().replace("\\", "_").replace("/", "_")
    for char in '<>:"|?*':
        text = text.replace(char, "_")
    return text[:120] or "dataset"


# --------------------------------------------------------------------------- #
# 来源自动解析
# --------------------------------------------------------------------------- #
DEFAULT_ZENODO_RECORD = "6656332"  # Strawberry dataset for Semantic Segmentation (CC-BY-4.0)

# 离线复用缓存时无需请求 API，但来源报告仍要保留完整出处信息
DEFAULT_ZENODO_META = {
    "doi": "10.5281/zenodo.6656332",
    "title": "Strawberry dataset for Semantic Segmentation",
    "license": "CC-BY-4.0",
    "publication_date": "2022-06-17",
    "creators": ["Machado, Pedro"],
}


def resolve_source(args: argparse.Namespace, proxy: Optional[str]) -> Dict[str, Any]:
    """按 ``--source`` 解析数据来源，返回包含 ``root`` 与来源元信息的结果。"""
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if source == "local":
        root = Path(args.local_dir or "")
        if not root.is_dir():
            raise FileNotFoundError(f"--local-dir 不存在：{root}")
        return {
            "provider": "local",
            "url": str(root.resolve()),
            "license": args.license or "unknown",
            "downloads": [],
            "root": str(root),
        }

    if source == "auto":
        # 已有解压好的原始目录时复用之，避免重复下载
        for candidate in ("strawberry", "strawberry_semseg"):
            cached = raw_dir / candidate
            if cached.is_dir() and any(cached.rglob("*.json")):
                return {
                    "provider": "zenodo",
                    "record": DEFAULT_ZENODO_RECORD,
                    "url": f"https://zenodo.org/records/{DEFAULT_ZENODO_RECORD}",
                    **DEFAULT_ZENODO_META,
                    "downloads": [],
                    "root": str(find_dataset_root(cached)),
                    "note": f"复用本地已下载原始数据（{cached}），未重新联网",
                }
        source = "zenodo"

    if source == "zenodo":
        return fetch_zenodo(
            args.zenodo_record or DEFAULT_ZENODO_RECORD,
            raw_dir,
            proxy=proxy,
            threads=args.threads,
        )
    if source == "hf":
        if not args.hf_dataset:
            raise ValueError("--source hf 需要同时提供 --hf-dataset")
        return fetch_huggingface(
            args.hf_dataset, raw_dir, proxy=proxy, threads=args.threads
        )
    if source == "github":
        if not args.github_repo:
            raise ValueError("--source github 需要同时提供 --github-repo")
        return fetch_github(
            args.github_repo,
            raw_dir,
            branch=args.github_branch,
            proxy=proxy,
            threads=args.threads,
        )
    if source == "strawdi":
        return fetch_strawdi(
            raw_dir,
            proxy=proxy,
            threads=args.threads,
        )
    raise ValueError(f"未知数据源：{source}")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build_source_report(
    *,
    source: Dict[str, Any],
    samples_raw: Sequence[Sample],
    convert_stats: ConvertStats,
    selected: Sequence[Sample],
    split_samples: Sequence[Sample],
    written: Dict[str, Any],
    clean_stats: CleanStats,
    args: argparse.Namespace,
    dedupe_stats: Dict[str, Any],
    split_policy: str,
    elapsed_s: float,
) -> Dict[str, Any]:
    """组装 ``dataset_source.json`` 内容（来源、许可证、图数、实例数、抽样明细）。"""
    raw_maturity: Counter = Counter()
    for sample in samples_raw:
        raw_maturity.update(sample.class_hist)
    kept_maturity: Counter = Counter()
    for sample in selected:
        kept_maturity.update(sample.class_hist)
    split_counts = Counter(sample.split for sample in split_samples)
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "scripts/fetch_and_prepare_dataset.py",
        "source": {
            key: value
            for key, value in source.items()
            if key not in {"downloads", "root"}
        },
        "downloads": source.get("downloads", []),
        "raw": {
            "root": source.get("root"),
            "format": convert_stats.format,
            "images": convert_stats.images_kept,
            "instances": convert_stats.instances,
            "maturity_histogram": dict(sorted(raw_maturity.items())),
            "conversion": convert_stats.to_dict(),
        },
        "selection": {
            "sampled": len(selected) < len(samples_raw),
            "raw_images": len(samples_raw),
            "kept_images": len(selected),
            "max_images": int(args.max_images),
            "seed": int(args.seed),
            "val_ratio": float(args.val_ratio),
            "maturity_histogram": dict(sorted(kept_maturity.items())),
            "distinct_maturity_per_image": {
                str(key): sum(1 for sample in selected if len(sample.class_hist) == key)
                for key in sorted({len(sample.class_hist) for sample in selected})
            },
            "dedupe": dedupe_stats,
        },
        "split": {
            "policy": split_policy,
            "train": int(split_counts.get("train", 0)),
            "val": int(split_counts.get("val", 0)),
        },
        "yolo": written,
        "processed": {
            "root": clean_stats.dst_path,
            "data_yaml": clean_stats.data_yaml_path,
            "label_files": clean_stats.output_files,
            "empty_label_files": clean_stats.empty_files,
            "images": clean_stats.images_copied,
            "instances": clean_stats.lines_kept,
            "dropped_lines": clean_stats.lines_dropped,
            "dropped_by_reason": clean_stats.dropped_by_reason,
            "original_class_counts": clean_stats.original_class_counts,
        },
        "class_mapping": {
            "0": "green",
            "1": "turning",
            "2": "ripe",
            "merged_to": "0: strawberry（类无关分割）",
        },
        "elapsed_s": round(elapsed_s, 1),
        "notes": [
            "原始目录只读，所有转换结果写入 data/raw/strawberry_yolo，清洗结果写入 data/processed/agnostic_seg。",
            "最终训练标签为单类 0: strawberry；原始成熟度类别仅用于抽样分层与统计。",
            "所有下载均为免登录公开源，未使用任何账号 / Token / API Key。",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="免登录自动拉取真实草莓实例分割数据集 → YOLO-seg → 单类训练集"
    )
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "zenodo", "hf", "github", "strawdi", "local"],
        help="数据来源；auto 复用本地缓存或走 Zenodo 默认记录",
    )
    parser.add_argument("--zenodo-record", default=DEFAULT_ZENODO_RECORD, help="Zenodo record id")
    parser.add_argument("--hf-dataset", default=None, help="Hugging Face 数据集 id")
    parser.add_argument("--github-repo", default=None, help="GitHub 仓库 owner/name")
    parser.add_argument("--github-branch", default="main", help="GitHub 分支")
    parser.add_argument("--local-dir", default="data/raw/strawberry_semseg", help="本地原始目录")
    parser.add_argument("--license", default=None, help="--source local 时手动声明的许可证")
    parser.add_argument("--raw-dir", default="data/raw", help="原始数据根目录")
    parser.add_argument("--work-dir", default="data/raw/strawberry_yolo", help="YOLO-seg 中间目录")
    parser.add_argument("--dst", default="data/processed/agnostic_seg", help="单类训练集输出目录")
    parser.add_argument(
        "--format",
        default="auto",
        choices=["auto", "labelme", "coco", "yolo", "mask_png"],
        help="源标注格式；auto 自动识别",
    )
    parser.add_argument(
        "--extra-fruit-labels",
        default="",
        help="额外视为草莓果实的标签名（逗号分隔）",
    )
    parser.add_argument("--max-images", type=int, default=600, help="抽样后最大图数（0=不限制）")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="无划分时的验证集比例")
    parser.add_argument(
        "--split-policy",
        default="auto",
        choices=["auto", "reuse", "random"],
        help="划分策略；auto = 源划分无泄漏则复用，有跨 split 重复则重新随机划分",
    )
    parser.add_argument("--seed", type=int, default=42, help="抽样 / 划分随机种子")
    parser.add_argument("--threads", type=int, default=12, help="下载并发分片数")
    parser.add_argument(
        "--proxy",
        default="auto",
        help='代理地址；默认 auto（环境变量 → 本机 7890/1080 探测），"none" 表示直连',
    )
    parser.add_argument(
        "--source-json",
        default=None,
        help="dataset_source.json 输出路径；默认 <dst>/dataset_source.json",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="不清空目标目录已有的 images/labels（默认清空以保证幂等）",
    )
    return parser


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口：解析来源 → 转换 → 抽样 → 划分 → 写盘 → 单类归并 → 来源报告。"""
    started = time.time()
    args = build_parser().parse_args(argv)
    proxy = detect_proxy(None if args.proxy == "auto" else args.proxy)
    extra_labels = [item.strip() for item in str(args.extra_fruit_labels).split(",") if item.strip()]

    print("============ Step 7 数据集自动拉取 ============")
    print(f"数据源      : {args.source}")
    print(f"代理        : {proxy or '直连'}")
    print(f"线程        : {args.threads}")

    source = resolve_source(args, proxy)
    root = Path(source["root"])
    print(f"原始目录    : {root}")
    print(f"许可证/出处 : {source.get('license') or '未声明'} | {source.get('url')}")

    samples, convert_stats, fmt = load_samples(
        root, fmt=args.format, extra_fruit_labels=extra_labels
    )
    print(
        f"转换格式    : {fmt}  原始图数 {convert_stats.images_kept}  "
        f"实例 {convert_stats.instances}  丢弃多边形 {convert_stats.polygons_dropped}  "
        f"跳过图 {convert_stats.images_skipped}"
    )
    if not samples:
        raise SystemExit(
            "未从数据源解析出任何带草莓多边形的样本：请检查 --format / --extra-fruit-labels 或换源"
        )

    selected = stratified_sample(samples, args.max_images, args.seed)
    print(
        f"抽样结果    : {len(selected)}/{len(samples)} 张"
        f"（{'已抽样' if len(selected) < len(samples) else '全量保留'}，seed={args.seed}）"
    )

    deduped, dedupe_stats = dedupe_samples(selected)
    policy = str(args.split_policy)
    if policy == "auto":
        # 源划分存在跨 split 重复 -> 视为泄漏，丢弃源划分重新按比例随机划分
        policy = "random" if dedupe_stats["cross_split_groups"] > 0 else "reuse"
    if policy == "random":
        for sample in deduped:
            sample.split = ""
    split_samples = assign_splits(deduped, val_ratio=args.val_ratio, seed=args.seed)
    print(
        f"去重        : 移除 {dedupe_stats['duplicates_removed']} 张重复图，"
        f"跨 split 重复组 {dedupe_stats['cross_split_groups']} 个"
    )
    print(f"划分策略    : {policy}（train/val = {args.val_ratio:.0%} 验证）")

    work_dir = Path(args.work_dir)
    written = write_yolo_dataset(split_samples, work_dir)
    print(
        f"YOLO-seg    : train {written['splits']['train']['images']} 张 / "
        f"val {written['splits']['val']['images']} 张 -> {work_dir}"
    )

    dst = Path(args.dst)
    if not args.no_clean:
        # 只清理本流水线生成的子目录，避免误删同目录其它产物
        for sub in ("images", "labels"):
            shutil.rmtree(dst / sub, ignore_errors=True)
        (dst / "data.yaml").unlink(missing_ok=True)
    clean_stats: CleanStats = prepare_dataset(work_dir, dst, class_name="strawberry")
    print(clean_stats.summary())

    report = build_source_report(
        source=source,
        samples_raw=samples,
        convert_stats=convert_stats,
        selected=selected,
        split_samples=split_samples,
        written=written,
        clean_stats=clean_stats,
        args=args,
        dedupe_stats=dedupe_stats,
        split_policy=policy,
        elapsed_s=time.time() - started,
    )
    report_path = Path(args.source_json) if args.source_json else dst / "dataset_source.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"来源报告    : {report_path}")
    print("=============================================")
    return report


if __name__ == "__main__":
    main()
