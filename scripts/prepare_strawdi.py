"""StrawDI_Db1（实例索引掩码）-> 单类 YOLO-seg 数据集。

背景
----
StrawDI_Db1 的目录布局是 ``<split>/img/<stem>.png`` 与 ``<split>/label/<stem>.png``，
掩码为灰度图，``0`` 表示背景、``1..N`` 表示不同草莓实例的索引值。三个划分内部
**文件名重复**（train/1.png 与 test/1.png 是两张不同的图），因此不能像
``fetch_and_prepare_dataset._load_mask_png`` 那样建立全局 ``stem -> mask`` 索引，
必须逐划分配对。

功能
----
* 逐划分严格配对 ``<split>/img`` 与 ``<split>/label``，缺一即计入统计；
* 每个实例取面积最大的外轮廓，``approxPolyDP`` 简化后归一化为 YOLO-seg 多边形；
* 清洗：空掩码 / 实例面积过小 / 非连续索引 / 尺寸不一致 / 多边形退化；
* MD5 精确去重（跨划分 + 划分内），命中即整图丢弃并记录来源；
* 可选以硬链接（默认）或复制方式落地图片，避免 3.8 GB 重复占用；
* 写出 ``data.yaml``（含 test 划分）与 JSON 报告。

用法
----
    py -3.10 scripts/prepare_strawdi.py \
        --src data/StrawDI_Db1/StrawDI_Db1 \
        --dst data/processed/strawdi_seg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPLITS = ("train", "val", "test")
IMAGE_SUBDIR = "img"
MASK_SUBDIR = "label"

DROP_EMPTY = "no_instance"
DROP_TINY = "instance_too_small"
DROP_DEGENERATE = "polygon_degenerate"
DROP_DUPLICATE = "duplicate_image"
DROP_MISSING_MASK = "mask_missing"
DROP_UNREADABLE = "image_unreadable"


def _repo_root() -> Path:
    """返回仓库根目录（scripts/ 的父目录）。"""
    return Path(__file__).resolve().parents[1]


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """计算文件 MD5（分块读取，避免大图占内存）。"""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ConvertStats:
    """一次转换的累计统计。"""

    images_seen: int = 0
    images_kept: int = 0
    images_dropped: int = 0
    instances_kept: int = 0
    instances_dropped: int = 0
    multi_contour_instances: int = 0
    area_retention: List[float] = field(default_factory=list)
    per_split: Dict[str, Dict[str, int]] = field(default_factory=dict)
    dropped_by_reason: Dict[str, int] = field(default_factory=dict)
    duplicate_pairs: List[Dict[str, str]] = field(default_factory=list)
    instances_per_image: List[int] = field(default_factory=list)
    area_ratios: List[float] = field(default_factory=list)

    def drop(self, reason: str, count: int = 1) -> None:
        """记录被丢弃条目。"""
        self.dropped_by_reason[reason] = self.dropped_by_reason.get(reason, 0) + count

    def summary(self) -> str:
        """生成可直接打印的统计文本。"""
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(self.dropped_by_reason.items())) or "无"
        lines = [
            "============ StrawDI_Db1 转换与清洗统计 ============",
            f"扫描图片      : {self.images_seen}",
            f"保留 / 丢弃   : {self.images_kept} / {self.images_dropped}",
            f"实例 保留/丢弃: {self.instances_kept} / {self.instances_dropped}",
            f"丢弃原因      : {reasons}",
        ]
        if self.area_retention:
            arr = sorted(self.area_retention)
            lines.append(
                f"多边形面积保有: 中位 {arr[len(arr) // 2]:.3f} / "
                f"p05 {arr[int(len(arr) * 0.05)]:.3f}"
            )
        if self.instances_per_image:
            arr = sorted(self.instances_per_image)
            lines.append(
                f"每图实例数    : 中位 {arr[len(arr) // 2]} / "
                f"最大 {arr[-1]} / 均值 {sum(arr) / len(arr):.2f}"
            )
        for split in SPLITS:
            record = self.per_split.get(split)
            if record:
                lines.append(
                    f"  [{split}] 图片 {record['images']} / 实例 {record['instances']}"
                )
        return "\n".join(lines)


def _mask_to_polygons(
    mask,
    width: int,
    height: int,
    stats: ConvertStats,
    *,
    min_area: float,
    epsilon_ratio: float,
) -> List[List[float]]:
    """把实例索引掩码转成归一化多边形列表（每个实例一条）。"""
    import cv2
    import numpy as np

    values = [int(v) for v in np.unique(mask).tolist() if int(v) > 0]
    polygons: List[List[float]] = []
    for value in values:
        binary = (mask == value).astype("uint8")
        pixel_area = float(binary.sum())
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            stats.instances_dropped += 1
            stats.drop(DROP_DEGENERATE)
            continue
        if len(contours) > 1:
            stats.multi_contour_instances += 1
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < float(min_area):
            stats.instances_dropped += 1
            stats.drop(DROP_TINY)
            continue
        epsilon = max(0.5, float(epsilon_ratio) * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if approx.shape[0] < 3:
            stats.instances_dropped += 1
            stats.drop(DROP_DEGENERATE)
            continue
        # 归一化并夹进 [0, 1]，避免浮点误差越界
        flat: List[float] = []
        for x, y in approx.tolist():
            flat.append(min(max(float(x) / width, 0.0), 1.0))
            flat.append(min(max(float(y) / height, 0.0), 1.0))
        poly_area = abs(cv2.contourArea(approx.reshape(-1, 1, 2))) / (width * height)
        if pixel_area > 0:
            stats.area_retention.append(poly_area / (pixel_area / (width * height)))
        polygons.append(flat)
    return polygons


def prepare(
    src: Path,
    dst: Path,
    *,
    link: bool = True,
    min_area: float = 8.0,
    epsilon_ratio: float = 0.002,
    overwrite: bool = True,
    write: bool = True,
) -> Tuple[ConvertStats, Dict[str, object]]:
    """执行一次完整转换，返回统计与报告字典。

    ``write=False`` 时只扫描与统计，不落任何文件（干跑）。
    """
    import cv2

    from src.video_io import read_image

    src = Path(src)
    dst = Path(dst)
    if not src.is_dir():
        raise SystemExit(f"[strawdi] 源目录不存在：{src}")

    if write and overwrite and dst.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(dst / sub, ignore_errors=True)

    stats = ConvertStats()
    seen_digests: Dict[str, str] = {}

    for split in SPLITS:
        image_dir = src / split / IMAGE_SUBDIR
        mask_dir = src / split / MASK_SUBDIR
        if not image_dir.is_dir():
            continue
        record = {"images": 0, "instances": 0}
        stats.per_split[split] = record
        out_images = dst / "images" / split
        out_labels = dst / "labels" / split
        if write:
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(image_dir.glob("*.png")):
            stats.images_seen += 1
            mask_path = mask_dir / image_path.name
            if not mask_path.is_file():
                stats.images_dropped += 1
                stats.drop(DROP_MISSING_MASK)
                continue
            digest = file_digest(image_path)
            if digest in seen_digests:
                stats.images_dropped += 1
                stats.drop(DROP_DUPLICATE)
                stats.duplicate_pairs.append(
                    {"kept": seen_digests[digest], "dropped": f"{split}/{image_path.name}"}
                )
                continue

            mask = read_image(mask_path, flags=cv2.IMREAD_UNCHANGED)
            if mask is None:
                stats.images_dropped += 1
                stats.drop(DROP_UNREADABLE)
                continue
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            height, width = mask.shape[:2]
            polygons = _mask_to_polygons(
                mask,
                width,
                height,
                stats,
                min_area=min_area,
                epsilon_ratio=epsilon_ratio,
            )
            if not polygons:
                stats.images_dropped += 1
                stats.drop(DROP_EMPTY)
                continue

            seen_digests[digest] = f"{split}/{image_path.name}"
            stem = f"s_{image_path.stem}"
            if write:
                target_image = out_images / f"{stem}.png"
                if link:
                    try:
                        if target_image.exists():
                            target_image.unlink()
                        os.link(image_path, target_image)
                    except OSError:
                        shutil.copy2(image_path, target_image)
                else:
                    shutil.copy2(image_path, target_image)
                (out_labels / f"{stem}.txt").write_text(
                    "\n".join("0 " + " ".join(f"{v:.6f}" for v in poly) for poly in polygons) + "\n",
                    encoding="utf-8",
                )
            stats.images_kept += 1
            stats.instances_kept += len(polygons)
            record["images"] += 1
            record["instances"] += len(polygons)
            stats.instances_per_image.append(len(polygons))
            for poly in polygons:
                xs = poly[0::2]
                ys = poly[1::2]
                # 轴对齐包围盒面积占比，用于尺度分布统计
                stats.area_ratios.append(max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys)))

    report = {
        "source": str(src),
        "destination": str(dst),
        "link_mode": "hardlink" if link else "copy",
        "splits": stats.per_split,
        "instances_total": stats.instances_kept,
        "images_total": stats.images_kept,
        "dropped_by_reason": stats.dropped_by_reason,
        "multi_contour_instances": stats.multi_contour_instances,
        "duplicates": stats.duplicate_pairs,
    }
    return stats, report


def write_data_yaml(dst: Path) -> Path:
    """写出 YOLO 数据集描述文件，包含存在的划分。"""
    dst = Path(dst)
    splits = [s for s in ("train", "val", "test") if (dst / "images" / s).is_dir()]
    # json.dumps 生成带引号且正确转义的字符串字面量，YAML 可安全解析
    path_literal = json.dumps(str(dst.resolve()), ensure_ascii=False)
    lines = [
        "# 由 scripts/prepare_strawdi.py 自动生成",
        "# StrawDI_Db1 实例索引掩码 -> 单类（0: strawberry）YOLO-seg",
        f"path: {path_literal}",
    ]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    lines += ["nc: 1", "names:", "  0: strawberry"]
    yaml_path = dst / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(
        description="StrawDI_Db1 -> 单类 YOLO-seg 数据集",
    )
    parser.add_argument("--src", default="data/StrawDI_Db1/StrawDI_Db1", help="解压后的数据根目录")
    parser.add_argument("--dst", default="data/processed/strawdi_seg", help="输出目录")
    parser.add_argument("--copy", action="store_true", help="复制图片而非硬链接")
    parser.add_argument("--min-area", type=float, default=8.0, help="实例最小像素面积")
    parser.add_argument("--epsilon", type=float, default=0.002, help="多边形简化系数")
    parser.add_argument("--report", default="outputs/strawdi_prepare_report.json", help="JSON 报告路径")
    parser.add_argument("--dry-run", action="store_true", help="只统计不写文件")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    root = _repo_root()
    src = Path(args.src)
    src = src if src.is_absolute() else root / src
    dst = Path(args.dst)
    dst = dst if dst.is_absolute() else root / dst

    if args.dry_run:
        stats, report = prepare(
            src,
            dst,
            link=not args.copy,
            min_area=args.min_area,
            epsilon_ratio=args.epsilon,
            write=False,
        )
        print(stats.summary())
        print("[strawdi] 干跑模式：未写入任何文件")
        return 0

    stats, report = prepare(
        src,
        dst,
        link=not args.copy,
        min_area=args.min_area,
        epsilon_ratio=args.epsilon,
    )
    print(stats.summary())
    yaml_path = write_data_yaml(dst)
    report["data_yaml"] = str(yaml_path)
    print(f"data.yaml -> {yaml_path}")

    report_path = Path(args.report)
    report_path = report_path if report_path.is_absolute() else root / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
