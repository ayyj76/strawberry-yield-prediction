"""合并多个单类 YOLO-seg 数据集为一个混合训练集。

背景
----
项目现有两个单类（0: strawberry）实例分割数据集：

* ``agnostic_seg``  —— Zenodo 6656332 清洗后，170 图 / 1628 实例，温室高架远景；
* ``strawdi_seg``   —— StrawDI_Db1 转换后，3100 图 / 17937 实例，裸土地膜俯拍近景。

两者标注口径一致（单类、多边形、归一化），可以直接混训；但域外观差异明显，
混训时必须能**分域评测**，否则平均指标会掩盖某一侧的退化。

功能
----
* 以硬链接（默认）或复制方式把各数据集的图与标签汇到一个目录；
* 文件名加来源前缀（``z_`` / ``s_``），彻底规避跨数据集重名；
* 保留各自划分；某数据集缺 test 时该划分只含其它来源；
* 写出 ``data.yaml`` 与来源清单 JSON，供训练脚本与报告引用。

用法
----
    py -3.10 scripts/combine_datasets.py \
        --src data/processed/agnostic_seg:z \
        --src data/processed/strawdi_seg:s \
        --dst data/processed/combined_seg
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _link_or_copy(src: Path, dst: Path, link: bool) -> str:
    """优先硬链接，失败则复制；返回实际使用的方式。"""
    if dst.exists():
        dst.unlink()
    if link:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def combine(
    sources: Sequence[Tuple[Path, str]],
    dst: Path,
    *,
    link: bool = True,
) -> Dict[str, object]:
    """把多个数据集合并到 ``dst``，返回清单字典。"""
    dst = Path(dst)
    for sub in ("images", "labels"):
        shutil.rmtree(dst / sub, ignore_errors=True)

    manifest: Dict[str, object] = {"destination": str(dst), "sources": [], "splits": {}}
    counts: Dict[str, Dict[str, int]] = {s: {"images": 0, "instances": 0} for s in SPLITS}
    modes: Dict[str, int] = {}

    for root, prefix in sources:
        root = Path(root)
        if not (root / "images").is_dir():
            raise SystemExit(f"[combine] 不是 YOLO 数据集目录：{root}")
        entry = {"root": str(root), "prefix": prefix, "splits": {}}
        for split in SPLITS:
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            if not image_dir.is_dir():
                continue
            out_images = dst / "images" / split
            out_labels = dst / "labels" / split
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)

            n_img = n_inst = 0
            for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                label_path = label_dir / f"{image_path.stem}.txt"
                if not label_path.is_file():
                    continue
                stem = f"{prefix}_{image_path.stem}"
                mode = _link_or_copy(image_path, out_images / f"{stem}{image_path.suffix.lower()}", link)
                modes[mode] = modes.get(mode, 0) + 1
                shutil.copy2(label_path, out_labels / f"{stem}.txt")
                n_img += 1
                n_inst += len([l for l in label_path.read_text(encoding="utf-8").splitlines() if l.strip()])
            entry["splits"][split] = {"images": n_img, "instances": n_inst}
            counts[split]["images"] += n_img
            counts[split]["instances"] += n_inst
        manifest["sources"].append(entry)

    manifest["splits"] = counts
    manifest["link_modes"] = modes
    return manifest


def write_data_yaml(dst: Path) -> Path:
    """写出混合数据集描述文件。"""
    dst = Path(dst)
    splits = [s for s in SPLITS if (dst / "images" / s).is_dir()]
    path_literal = json.dumps(str(dst.resolve()), ensure_ascii=False)
    lines = [
        "# 由 scripts/combine_datasets.py 自动生成",
        "# 混合：Zenodo 6656332 (z_) + StrawDI_Db1 (s_)，单类 0: strawberry",
        f"path: {path_literal}",
    ]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    lines += ["nc: 1", "names:", "  0: strawberry"]
    yaml_path = dst / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def _parse_src(text: str) -> Tuple[Path, str]:
    """解析 ``路径:前缀`` 形式的来源参数。"""
    if ":" not in text:
        raise argparse.ArgumentTypeError("来源格式应为 路径:前缀，例如 data/processed/strawdi_seg:s")
    raw_path, prefix = text.rsplit(":", 1)
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path, prefix


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(description="合并多个单类 YOLO-seg 数据集")
    parser.add_argument("--src", action="append", type=_parse_src, required=True,
                        help="来源数据集，格式 路径:前缀，可重复")
    parser.add_argument("--dst", default="data/processed/combined_seg")
    parser.add_argument("--copy", action="store_true", help="复制而非硬链接")
    parser.add_argument("--manifest", default="outputs/combined_seg_manifest.json")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    args = build_parser().parse_args(argv)
    dst = Path(args.dst)
    dst = dst if dst.is_absolute() else PROJECT_ROOT / dst

    manifest = combine(args.src, dst, link=not args.copy)
    print("============ 混合数据集清单 ============")
    for entry in manifest["sources"]:
        parts = ", ".join(f"{k} {v['images']}图/{v['instances']}例"
                          for k, v in entry["splits"].items())
        print(f"  [{entry['prefix']}] {Path(entry['root']).name}: {parts}")
    for split, record in manifest["splits"].items():
        if record["images"]:
            print(f"  [{split}] 合计 {record['images']} 图 / {record['instances']} 实例")
    print(f"  落地方式: {manifest['link_modes']}")

    yaml_path = write_data_yaml(dst)
    manifest["data_yaml"] = str(yaml_path)
    print(f"data.yaml -> {yaml_path}")

    target = Path(args.manifest)
    target = target if target.is_absolute() else PROJECT_ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单 -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
