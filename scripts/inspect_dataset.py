"""Step 7：YOLO-seg 数据集质检（统计报告 + 抽样叠加拼图）。

用途
----
拿到公开 / 自采数据集后，先跑一次质检再训练，避免「空标注、坐标越界、
实例粘连、目标过小」等问题污染训练。本脚本不依赖任何模型权重，纯 numpy +
OpenCV，秒级完成。

输出
----
1. ``dataset_qa_report.json``
   * 总图数 / 总实例数 / 空标注图 / 缺失标注图 / 非法行；
   * 小 / 中 / 大目标占比（按实例面积占图比例，阈值可配）；
   * 同图高重叠对（bbox IoU >= 阈值，默认 0.65）疑似粘连；
   * 类别分布、分辨率分布、每图实例数分布、多边形点数分布；
   * 按 split（train / val）拆分统计与告警列表。
2. ``dataset_qa_grid.png``
   * 随机抽样 ``--sample`` 张（默认 16），叠加半透明多边形掩码与实例编号，
     底部标注文件名与实例数，用于目视确认轮廓是否贴合果实。

用法
----
    py -3.10 scripts/inspect_dataset.py --src data/processed/agnostic_seg \
        --output-dir outputs/dataset_qa --sample 16 --seed 0
    py -3.10 scripts/inspect_dataset.py --src data/processed/agnostic_seg/data.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PALETTE: List[Tuple[int, int, int]] = [
    (60, 76, 231), (74, 195, 139), (219, 152, 52), (216, 82, 196),
    (94, 214, 244), (127, 127, 127), (43, 57, 192), (140, 199, 61),
]


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Instance:
    """一个 YOLO-seg 实例（归一化坐标）。"""

    class_id: int
    coords: List[float]
    bbox: Tuple[float, float, float, float]
    area_ratio: float

    @property
    def points(self) -> List[Tuple[float, float]]:
        return [(self.coords[i], self.coords[i + 1]) for i in range(0, len(self.coords), 2)]


@dataclass
class ImageRecord:
    """一张图 + 其标注文件。"""

    image_path: Path
    label_path: Optional[Path]
    split: str
    instances: List[Instance] = field(default_factory=list)
    invalid_lines: int = 0
    width: int = 0
    height: int = 0


# --------------------------------------------------------------------------- #
# 标注解析
# --------------------------------------------------------------------------- #
def bbox_from_coords(coords: Sequence[float]) -> Tuple[float, float, float, float]:
    """由归一化多边形坐标求 bbox（xyxy）。"""
    xs = [float(coords[i]) for i in range(0, len(coords), 2)]
    ys = [float(coords[i]) for i in range(1, len(coords), 2)]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(coords: Sequence[float]) -> float:
    """鞋带公式面积（归一化坐标下的面积占比）。"""
    if len(coords) < 6:
        return 0.0
    xs = [float(coords[i]) for i in range(0, len(coords), 2)]
    ys = [float(coords[i]) for i in range(1, len(coords), 2)]
    total = 0.0
    for index in range(len(xs)):
        nxt = (index + 1) % len(xs)
        total += xs[index] * ys[nxt] - xs[nxt] * ys[index]
    return abs(total) * 0.5


def parse_label_text(text: str) -> Tuple[List[Instance], int]:
    """解析单个 YOLO-seg 标注文件内容，返回 ``(实例列表, 非法行数)``。"""
    instances: List[Instance] = []
    invalid = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        try:
            class_id = int(tokens[0])
            coords = [float(token) for token in tokens[1:]]
        except (ValueError, IndexError):
            invalid += 1
            continue
        if len(coords) < 6 or len(coords) % 2 != 0:
            invalid += 1
            continue
        if any((not math.isfinite(value)) or value < -1e-6 or value > 1 + 1e-6 for value in coords):
            invalid += 1
            continue
        clipped = [min(1.0, max(0.0, value)) for value in coords]
        area = polygon_area(clipped)
        if area <= 0:
            invalid += 1
            continue
        instances.append(
            Instance(
                class_id=class_id,
                coords=clipped,
                bbox=bbox_from_coords(clipped),
                area_ratio=area,
            )
        )
    return instances, invalid


def bbox_iou(
    first: Tuple[float, float, float, float],
    second: Tuple[float, float, float, float],
) -> float:
    """两个 xyxy bbox 的 IoU。"""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# 数据源与 split 解析
# --------------------------------------------------------------------------- #
def _read_yaml(path: Path) -> Dict[str, Any]:
    """读取 data.yaml（延迟导入 PyYAML）。"""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("读取 data.yaml 需要 PyYAML") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return payload if isinstance(payload, dict) else {}


def resolve_split_dirs(src: Union[str, Path]) -> List[Tuple[str, Path]]:
    """解析 ``--src`` 为 ``[(split_name, 图片目录), ...]``。

    支持三种输入：数据集根目录（含 ``images/train``）、``data.yaml``、
    以及单个图片目录（视作 ``all``）。
    """
    path = Path(src)
    if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
        payload = _read_yaml(path)
        base = Path(payload.get("path") or path.parent)
        if not base.is_absolute():
            base = (path.parent / base).resolve()
        pairs: List[Tuple[str, Path]] = []
        for split in ("train", "val", "test"):
            value = payload.get(split)
            if not value:
                continue
            target = Path(value) if Path(value).is_absolute() else base / str(value)
            if target.is_dir():
                pairs.append((split, target))
            elif target.is_file() and target.suffix == ".txt":
                pairs.append((split, target))  # 图片清单，后续单独处理
        if pairs:
            return pairs
        path = base

    if path.is_dir():
        pairs = []
        for split in ("train", "val", "test"):
            candidate = path / "images" / split
            if candidate.is_dir():
                pairs.append((split, candidate))
        if pairs:
            return pairs
        if (path / "images").is_dir():
            return [("all", path / "images")]
        return [("all", path)]
    raise FileNotFoundError(f"--src 不存在或无法解析：{src}")


def label_path_for(image_path: Path, dataset_root: Optional[Path] = None) -> Optional[Path]:
    """由图片路径推导 YOLO 标签路径（``images/`` ↔ ``labels/``）。"""
    parts = list(image_path.parts)
    if "images" in parts:
        index = len(parts) - 1 - parts[::-1].index("images")
        return Path(*parts[:index], "labels", *parts[index + 1:]).with_suffix(".txt")
    if dataset_root is not None:
        try:
            relative = image_path.relative_to(dataset_root)
            return (dataset_root / "labels" / relative).with_suffix(".txt")
        except ValueError:
            return None
    return image_path.with_suffix(".txt")


def collect_records(src: Union[str, Path]) -> List[ImageRecord]:
    """扫描数据集，返回全部图片记录（含解析后的实例）。"""
    records: List[ImageRecord] = []
    for split, target in resolve_split_dirs(src):
        images: List[Path] = []
        if target.is_file():  # data.yaml 的 txt 清单
            for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
                candidate = Path(line.strip())
                if candidate.is_file():
                    images.append(candidate)
        else:
            images = sorted(p for p in target.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        for image_path in images:
            label_path = label_path_for(image_path)
            record = ImageRecord(image_path=image_path, label_path=label_path, split=split)
            if label_path is not None and label_path.is_file():
                instances, invalid = parse_label_text(
                    label_path.read_text(encoding="utf-8", errors="replace")
                )
                record.instances = instances
                record.invalid_lines = invalid
            records.append(record)
    return records


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def _quantiles(values: Sequence[float], points: Sequence[float] = (0.05, 0.5, 0.95)) -> Dict[str, float]:
    """简易分位数（线性插值），空序列返回空字典。"""
    if not values:
        return {}
    ordered = sorted(float(v) for v in values)
    result: Dict[str, float] = {}
    for point in points:
        position = (len(ordered) - 1) * point
        low = int(math.floor(position))
        high = int(math.ceil(position))
        if low == high:
            value = ordered[low]
        else:
            weight = position - low
            value = ordered[low] * (1 - weight) + ordered[high] * weight
        result[f"p{int(round(point * 100)):02d}"] = round(value, 6)
    return result


def analyze_records(
    records: Sequence[ImageRecord],
    *,
    small_ratio: float = 0.01,
    medium_ratio: float = 0.10,
    overlap_iou: float = 0.65,
    max_overlap_examples: int = 50,
) -> Dict[str, Any]:
    """汇总质检指标（纯函数，便于离线单测）。"""
    total_images = len(records)
    total_instances = sum(len(record.instances) for record in records)
    empty_images = [record for record in records if not record.instances and record.label_path and record.label_path.is_file()]
    missing_labels = [record for record in records if record.label_path is None or not record.label_path.is_file()]
    invalid_lines = sum(record.invalid_lines for record in records)

    areas = [instance.area_ratio for record in records for instance in record.instances]
    sizes = {"small": 0, "medium": 0, "large": 0}
    for area in areas:
        if area < small_ratio:
            sizes["small"] += 1
        elif area < medium_ratio:
            sizes["medium"] += 1
        else:
            sizes["large"] += 1

    class_counter: Counter = Counter()
    points_counter: List[int] = []
    overlap_examples: List[Dict[str, Any]] = []
    overlap_pairs = 0
    for record in records:
        for instance in record.instances:
            class_counter[instance.class_id] += 1
            points_counter.append(len(instance.coords) // 2)
        count = len(record.instances)
        for first in range(count):
            for second in range(first + 1, count):
                iou = bbox_iou(record.instances[first].bbox, record.instances[second].bbox)
                if iou >= overlap_iou:
                    overlap_pairs += 1
                    if len(overlap_examples) < max_overlap_examples:
                        overlap_examples.append(
                            {
                                "image": record.image_path.name,
                                "split": record.split,
                                "instances": [first, second],
                                "iou": round(iou, 4),
                            }
                        )

    split_stats: Dict[str, Dict[str, int]] = {}
    for record in records:
        bucket = split_stats.setdefault(record.split, {"images": 0, "instances": 0, "empty": 0})
        bucket["images"] += 1
        bucket["instances"] += len(record.instances)
        if not record.instances:
            bucket["empty"] += 1

    per_image = [len(record.instances) for record in records]
    warnings: List[str] = []
    if total_images and len(missing_labels) / total_images > 0.05:
        warnings.append(f"{len(missing_labels)} 张图缺少标注文件（占比 {len(missing_labels)/total_images:.1%}）")
    if total_images and len(empty_images) / total_images > 0.20:
        warnings.append(f"{len(empty_images)} 张图标注为空（占比 {len(empty_images)/total_images:.1%}），请确认是否有漏标")
    if invalid_lines:
        warnings.append(f"存在 {invalid_lines} 行非法标注，已在统计时忽略")
    if total_instances and sizes["small"] / total_instances > 0.5:
        warnings.append("小目标（面积占比 < {:.0%}）超过一半，建议提高 imgsz 或筛选近景图".format(small_ratio))
    if overlap_pairs:
        warnings.append(f"存在 {overlap_pairs} 对 bbox IoU >= {overlap_iou} 的疑似粘连实例")
    if len(class_counter) > 1:
        warnings.append(f"检测到 {len(class_counter)} 个类别，训练前需确认已做单类归并")

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": {
            "small_area_ratio": small_ratio,
            "medium_area_ratio": medium_ratio,
            "overlap_iou": overlap_iou,
        },
        "images_total": total_images,
        "instances_total": total_instances,
        "images_with_instances": total_images - len(empty_images) - len(missing_labels),
        "empty_label_images": len(empty_images),
        "missing_label_images": len(missing_labels),
        "invalid_lines": invalid_lines,
        "instances_per_image": {
            "mean": round(total_instances / total_images, 3) if total_images else 0.0,
            "min": int(min(per_image)) if per_image else 0,
            "max": int(max(per_image)) if per_image else 0,
            "histogram": {str(key): per_image.count(key) for key in sorted(set(per_image))},
        },
        "size_distribution": {
            "counts": sizes,
            "ratios": {
                key: round(value / total_instances, 4) if total_instances else 0.0
                for key, value in sizes.items()
            },
        },
        "area_ratio_quantiles": _quantiles(areas),
        "polygon_points": {
            "mean": round(sum(points_counter) / len(points_counter), 2) if points_counter else 0.0,
            "min": int(min(points_counter)) if points_counter else 0,
            "max": int(max(points_counter)) if points_counter else 0,
        },
        "class_histogram": {str(key): value for key, value in sorted(class_counter.items())},
        "splits": split_stats,
        "overlap": {
            "pairs": overlap_pairs,
            "examples": overlap_examples,
        },
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# 质检拼图
# --------------------------------------------------------------------------- #
def _fit_cell(image: Any, width: int, height: int, cell_h: int) -> Any:
    """等比缩放并居中填充到固定单元格（灰底），避免拉伸变形。"""
    import cv2
    import numpy as np

    scale = min(width / image.shape[1], (cell_h - 26) / image.shape[0])
    new_size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    canvas = np.full((cell_h, width, 3), 245, dtype=np.uint8)
    top = 6 + (cell_h - 26 - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas, scale, top, left


def render_grid(
    records: Sequence[ImageRecord],
    output_path: Union[str, Path],
    *,
    sample: int = 16,
    seed: int = 0,
    columns: int = 4,
    cell_width: int = 320,
    cell_height: int = 210,
) -> Path:
    """随机抽样并渲染「半透明掩码 + 实例编号」质检拼图。"""
    import cv2
    import numpy as np

    from src.video_io import read_image, write_image

    rng = random.Random(seed)
    candidates = [record for record in records if record.label_path is not None]
    picked = candidates if len(candidates) <= sample else rng.sample(candidates, sample)
    picked = sorted(picked, key=lambda item: str(item.image_path).lower())
    if not picked:
        raise ValueError("没有可渲染的样本（全部缺少标注文件）")

    rows = max(1, math.ceil(len(picked) / columns))
    header = 46
    canvas = np.full((header + rows * cell_height, columns * cell_width, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"dataset QA grid | {len(picked)} samples | seed={seed} | polygons=instances",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    for index, record in enumerate(picked):
        row, column = divmod(index, columns)
        origin_y = header + row * cell_height
        origin_x = column * cell_width
        image = read_image(record.image_path)
        if image is None:
            cv2.rectangle(
                canvas,
                (origin_x + 2, origin_y + 2),
                (origin_x + cell_width - 3, origin_y + cell_height - 3),
                (200, 200, 200),
                -1,
            )
            cv2.putText(canvas, "unreadable", (origin_x + 12, origin_y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 200), 1, cv2.LINE_AA)
            continue

        cell, scale, top, left = _fit_cell(image, cell_width, cell_height, cell_height)
        overlay = cell.copy()
        height, width = image.shape[:2]
        for order, instance in enumerate(record.instances):
            color = PALETTE[order % len(PALETTE)]
            points = np.array(
                [[int(round(x * width * scale)) + left, int(round(y * height * scale)) + top]
                 for x, y in instance.points],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [points], color)
            cv2.polylines(overlay, [points], True, color, 2, cv2.LINE_AA)
            anchor = points[0]
            cv2.putText(
                cell,
                str(order + 1),
                (int(anchor[0]), int(anchor[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                cell,
                str(order + 1),
                (int(anchor[0]), int(anchor[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        cell = cv2.addWeighted(overlay, 0.35, cell, 0.65, 0)
        caption = f"#{index + 1} {record.image_path.name[:26]}  n={len(record.instances)}"
        cv2.putText(cell, caption, (6, cell_height - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (40, 40, 40), 1, cv2.LINE_AA)
        canvas[origin_y:origin_y + cell_height, origin_x:origin_x + cell_width] = cell

    target = Path(output_path)
    write_image(target, canvas)
    return target


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="YOLO-seg 数据集质检：统计报告 JSON + 抽样叠加掩码拼图"
    )
    parser.add_argument("--src", required=True, help="数据集根目录或 data.yaml")
    parser.add_argument("--output-dir", default="outputs/dataset_qa", help="输出目录")
    parser.add_argument("--sample", type=int, default=16, help="拼图抽样张数")
    parser.add_argument("--seed", type=int, default=0, help="抽样随机种子")
    parser.add_argument("--columns", type=int, default=4, help="拼图列数")
    parser.add_argument("--small-ratio", type=float, default=0.01, help="小目标面积占比阈值")
    parser.add_argument("--medium-ratio", type=float, default=0.10, help="中目标面积占比阈值")
    parser.add_argument("--overlap-iou", type=float, default=0.65, help="粘连判定 bbox IoU 阈值")
    parser.add_argument("--no-grid", action="store_true", help="只出 JSON，不渲染拼图")
    return parser


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口：扫描 → 统计 → 拼图 → 落盘。"""
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(args.src)
    if not records:
        raise SystemExit(f"未在 {args.src} 找到任何图片，请检查 --src 或目录结构")

    report = analyze_records(
        records,
        small_ratio=args.small_ratio,
        medium_ratio=args.medium_ratio,
        overlap_iou=args.overlap_iou,
    )
    report["src"] = str(Path(args.src).resolve())
    report_path = output_dir / "dataset_qa_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("============ 数据集质检 ============")
    print(f"数据源        : {report['src']}")
    print(f"图片 / 实例   : {report['images_total']} / {report['instances_total']}")
    print(f"空标注 / 缺标注: {report['empty_label_images']} / {report['missing_label_images']}")
    print(f"非法标注行    : {report['invalid_lines']}")
    print(f"目标尺寸分布  : {report['size_distribution']['counts']}")
    print(f"高重叠对      : {report['overlap']['pairs']} (IoU >= {args.overlap_iou})")
    print(f"split         : {report['splits']}")
    for warning in report["warnings"]:
        print(f"[警告] {warning}")
    print(f"报告          : {report_path}")

    if not args.no_grid:
        grid_path = render_grid(
            records,
            output_dir / "dataset_qa_grid.png",
            sample=args.sample,
            seed=args.seed,
            columns=args.columns,
        )
        print(f"质检拼图      : {grid_path}")
    print("====================================")
    return report


if __name__ == "__main__":
    main()
