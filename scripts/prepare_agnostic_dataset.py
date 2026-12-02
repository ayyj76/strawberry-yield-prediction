"""多类 YOLO-seg 数据集 -> 单类（0: strawberry）数据集预处理工具。

背景
----
开源草莓分割数据集通常按成熟度分为 green / turning / ripe 等多类，而路线 A
分支 1 是**类无关**实例分割，只需知道「这是不是一颗草莓」。本脚本把任意标准
YOLO-seg 标注的首列 ``class_id`` 统一重写为 ``0``，完整保留后续多边形点坐标。

功能
----
* **只读**源目录（绝不修改 ``data/raw`` 原始文件），结果写入独立目标目录；
* 清洗异常标注：空行 / 非法类别 / 奇数个坐标 / 点数 < 3 / 坐标越界 / 非数值；
* 打印清洗统计，并自动生成仅含 ``0: strawberry`` 的 ``data.yaml``；
* 可选复制图片文件，保持与标签一致的相对目录结构。

用法
----
    py -3.10 scripts/prepare_agnostic_dataset.py \
        --src data/raw/strawberry_seg --dst data/processed/agnostic_seg
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# 丢弃原因标签（用于清洗统计）
DROP_BLANK = "blank_line"
DROP_CLASS = "invalid_class_id"
DROP_ODD = "odd_coordinate_count"
DROP_POINTS = "too_few_points"
DROP_RANGE = "coordinate_out_of_range"
DROP_NUMERIC = "non_numeric_coordinate"


@dataclass
class CleanStats:
    """一次数据集清洗的统计结果。"""

    src_path: str = ""
    dst_path: str = ""
    data_yaml_path: str = ""
    source_files: int = 0
    lines_total: int = 0
    lines_kept: int = 0
    lines_dropped: int = 0
    output_files: int = 0
    empty_files: int = 0
    images_copied: int = 0
    dropped_by_reason: Dict[str, int] = field(default_factory=dict)
    original_class_counts: Dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str) -> None:
        """记录一条被丢弃的标注行及其原因。"""
        self.lines_dropped += 1
        self.dropped_by_reason[reason] = self.dropped_by_reason.get(reason, 0) + 1

    def summary(self) -> str:
        """生成可打印的清洗统计文本。"""
        reasons = ", ".join(
            f"{k}={v}" for k, v in sorted(self.dropped_by_reason.items())
        ) or "无"
        classes = ", ".join(
            f"{k}:{v}" for k, v in sorted(self.original_class_counts.items())
        ) or "无"
        return "\n".join(
            [
                "============ 数据集单类合并清洗统计 ============",
                f"源目录（只读）  : {self.src_path}",
                f"目标目录        : {self.dst_path}",
                f"标注文件        : {self.source_files} 个 "
                f"(输出 {self.output_files}, 空文件过滤 {self.empty_files})",
                f"标注行          : {self.lines_total} 行 "
                f"(保留 {self.lines_kept}, 丢弃 {self.lines_dropped})",
                f"丢弃原因明细    : {reasons}",
                f"原始类别分布    : {classes}  ->  全部归并为 0: strawberry",
                f"复制图片        : {self.images_copied} 张",
                f"data.yaml       : {self.data_yaml_path}",
                "==================================================",
            ]
        )


def clean_line(raw: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """校验并重写单行 YOLO-seg 标注。

    返回
    ----
    (输出行, 原始类别 ID, 丢弃原因)：合法时丢弃原因为 None；
    不合法时输出行为 None。多边形点坐标以**原始文本**完整保留。
    """
    stripped = raw.strip()
    if not stripped:
        return None, None, DROP_BLANK

    tokens = stripped.split()
    try:
        class_id = int(tokens[0])
    except (ValueError, IndexError):
        return None, None, DROP_CLASS
    if class_id < 0:
        return None, None, DROP_CLASS

    coord_tokens = tokens[1:]
    if len(coord_tokens) % 2 != 0:
        return None, None, DROP_ODD
    if len(coord_tokens) < 6:  # 少于 3 个 (x, y) 点
        return None, None, DROP_POINTS
    try:
        values = [float(token) for token in coord_tokens]
    except ValueError:
        return None, None, DROP_NUMERIC
    # YOLO-seg 坐标为归一化值，必须落在 [0, 1] 且为有限数
    if any((not math.isfinite(v)) or v < 0.0 or v > 1.0 for v in values):
        return None, None, DROP_RANGE

    return f"0 {' '.join(coord_tokens)}", str(class_id), None


def _detect_split(dst: Path, split: str, default: str = ".") -> str:
    """推断 data.yaml 中 train / val 的相对路径。"""
    for candidate in (f"images/{split}", f"labels/{split}"):
        if (dst / candidate).is_dir():
            return candidate
    return default


def write_data_yaml(dst: Path, class_name: str = "strawberry") -> Path:
    """生成仅含单类的 YOLO 数据集描述文件。"""
    train_rel = _detect_split(dst, "train")
    val_rel = _detect_split(dst, "val", default=train_rel)
    # 源数据自带 test 划分时一并声明，供训练后独立评估
    test_rel = _detect_split(dst, "test", default="")
    # json.dumps 生成带引号且正确转义的字符串字面量，YAML 可安全解析
    path_literal = json.dumps(str(dst.resolve()), ensure_ascii=False)
    lines = [
        "# 由 scripts/prepare_agnostic_dataset.py 自动生成",
        "# 多类成熟度标注（green / turning / ripe ...）已统一合并为单类",
        f"path: {path_literal}",
        f"train: {train_rel}",
        f"val: {val_rel}",
    ]
    if test_rel:
        lines.append(f"test: {test_rel}")
    lines += ["nc: 1", "names:", f"  0: {class_name}"]
    text = "\n".join(lines) + "\n"
    target = dst / "data.yaml"
    target.write_text(text, encoding="utf-8")
    return target


def prepare_dataset(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    class_name: str = "strawberry",
    copy_images: bool = True,
) -> CleanStats:
    """执行单类合并与清洗，返回统计对象。

    参数
    ----
    src: 源 YOLO-seg 数据集目录（只读）。
    dst: 输出目录；若与源相同会直接拒绝，避免污染原始标注。
    class_name: 单类名称，默认 ``strawberry``。
    copy_images: 是否复制图片文件（保持相对目录结构）。
    """
    source = Path(src)
    target = Path(dst)
    if not source.is_dir():
        raise FileNotFoundError(f"源数据集目录不存在：{source}")
    if source.resolve() == target.resolve():
        raise ValueError("源目录与目标目录不能相同：本工具禁止修改原始标注")

    target.mkdir(parents=True, exist_ok=True)
    stats = CleanStats(src_path=str(source), dst_path=str(target))

    label_files = sorted(p for p in source.rglob("*.txt") if p.is_file())
    for label_file in label_files:
        stats.source_files += 1
        kept_lines = []
        for raw_line in label_file.read_text(encoding="utf-8", errors="replace").splitlines():
            stats.lines_total += 1
            out_line, original_class, reason = clean_line(raw_line)
            if reason is not None:
                stats.drop(reason)
                continue
            stats.lines_kept += 1
            stats.original_class_counts[original_class] = (
                stats.original_class_counts.get(original_class, 0) + 1
            )
            kept_lines.append(out_line)

        out_file = target / label_file.relative_to(source)
        if kept_lines:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            stats.output_files += 1
        else:
            stats.empty_files += 1
            if out_file.exists():  # 清理上次运行可能残留的空标注
                out_file.unlink()

    if copy_images:
        for image_file in sorted(source.rglob("*")):
            if image_file.is_file() and image_file.suffix.lower() in IMAGE_EXTS:
                out_file = target / image_file.relative_to(source)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_file, out_file)
                stats.images_copied += 1

    stats.data_yaml_path = str(write_data_yaml(target, class_name))
    return stats


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="把多类 YOLO-seg 草莓标注合并为单类 0: strawberry（只读源目录）"
    )
    parser.add_argument("--src", required=True, help="源 YOLO-seg 数据集目录（只读）")
    parser.add_argument(
        "--dst",
        default="data/processed/agnostic_seg",
        help="输出目录（默认 data/processed/agnostic_seg）",
    )
    parser.add_argument("--class-name", default="strawberry", help="单类名称")
    parser.add_argument(
        "--no-copy-images", action="store_true", help="不复制图片，只处理标注与 data.yaml"
    )
    return parser


def main(argv: Optional[list] = None) -> CleanStats:
    """命令行入口：执行清洗并打印统计。"""
    args = build_parser().parse_args(argv)
    stats = prepare_dataset(
        args.src,
        args.dst,
        class_name=args.class_name,
        copy_images=not args.no_copy_images,
    )
    print(stats.summary())
    return stats


if __name__ == "__main__":
    main()
