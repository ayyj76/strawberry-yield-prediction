"""量化两个数据集的域外观差异，为「能否混训」提供客观依据。

统计维度
--------
1. **图像级色彩**：缩到 64x64 后计算 HSV 的 H/S/V 均值与标准差、以及 Lab 的
   a*/b* 均值，粗略反映「背景材质 + 光照」差异；
2. **目标级尺度**：按标注多边形包围盒换算成原生像素面积，比较两个数据集
   目标在中位/分位上的差距（YOLO 对尺度差异的容忍度约 ±2 倍边长）；
3. **尺寸/宽高比**：原图分辨率与长宽比，决定 letterbox 后的有效分辨率。

输出 JSON 到 ``outputs/domain_stats.json``，供报告与论文引用。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASETS = {
    "zenodo": PROJECT_ROOT / "data/processed/agnostic_seg",
    "strawdi": PROJECT_ROOT / "data/processed/strawdi_seg",
}
COLOR_SAMPLE = 120      # 每数据集抽样图像数（控制耗时）


def _sample_images(root: Path, limit: int, seed: int = 42) -> List[Path]:
    """从 train 划分抽样图像。"""
    images = sorted((root / "images" / "train").glob("*"))
    images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if len(images) <= limit:
        return images
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(images), size=limit, replace=False).tolist())
    return [images[i] for i in idx]


def color_stats(paths: List[Path]) -> Dict[str, float]:
    """计算抽样图像的颜色统计。"""
    import cv2

    from src.video_io import read_image

    hsv_acc, lab_acc, mean_acc = [], [], []
    for path in paths:
        image = read_image(path)
        if image is None:
            continue
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        hsv_acc.append(hsv.reshape(-1, 3).mean(axis=0))
        lab_acc.append(lab.reshape(-1, 3).mean(axis=0))
        mean_acc.append(small.reshape(-1, 3).mean(axis=0))
    if not hsv_acc:
        return {}
    hsv_arr = np.array(hsv_acc)
    lab_arr = np.array(lab_acc)
    mean_arr = np.array(mean_acc)
    return {
        "n": len(hsv_acc),
        "hue_mean": round(float(hsv_arr[:, 0].mean()), 2),
        "sat_mean": round(float(hsv_arr[:, 1].mean()), 2),
        "val_mean": round(float(hsv_arr[:, 2].mean()), 2),
        "val_std": round(float(hsv_arr[:, 2].std()), 2),
        "lab_a_mean": round(float(lab_arr[:, 1].mean()), 2),
        "lab_b_mean": round(float(lab_arr[:, 2].mean()), 2),
        "bgr_mean": [round(float(v), 1) for v in mean_arr.mean(axis=0)],
    }


def object_stats(root: Path) -> Dict[str, object]:
    """按标注多边形换算目标原生像素面积与图像分辨率。"""
    import cv2

    from src.video_io import read_image

    areas: List[float] = []
    ratios: List[float] = []
    resolutions: Dict[str, int] = {}
    for split in ("train", "val"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir():
            continue
        for label_path in sorted(label_dir.glob("*.txt")):
            image_path = None
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = image_dir / f"{label_path.stem}{ext}"
                if candidate.is_file():
                    image_path = candidate
                    break
            if image_path is None:
                continue
            image = read_image(image_path)
            if image is None:
                continue
            h, w = image.shape[:2]
            resolutions[f"{w}x{h}"] = resolutions.get(f"{w}x{h}", 0) + 1
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 7:
                    continue
                coords = np.array([float(v) for v in parts[1:]], dtype=np.float64).reshape(-1, 2)
                poly = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1).astype(np.float32)
                pixel_area = abs(float(cv2.contourArea(poly)))
                if pixel_area <= 0:
                    continue
                areas.append(pixel_area)
                ratios.append(pixel_area / float(w * h))
            if len(areas) > 40000:      # 上限，避免全量耗时不必要地拉长
                break
    if not areas:
        return {}
    area_arr = np.array(areas)
    ratio_arr = np.array(ratios)
    return {
        "n_instances": int(area_arr.size),
        "pixel_area_median": round(float(np.median(area_arr)), 1),
        "pixel_area_p10": round(float(np.percentile(area_arr, 10)), 1),
        "pixel_area_p90": round(float(np.percentile(area_arr, 90)), 1),
        "equiv_diameter_median": round(float(np.sqrt(np.median(area_arr))), 1),
        "ratio_median_pct": round(float(np.median(ratio_arr) * 100), 3),
        "resolutions": dict(sorted(resolutions.items(), key=lambda kv: -kv[1])[:4]),
    }


def main() -> int:
    """命令行入口。"""
    report: Dict[str, Dict[str, object]] = {}
    for name, root in DATASETS.items():
        images = _sample_images(root, COLOR_SAMPLE)
        record = {"root": str(root), "color": color_stats(images), "object": object_stats(root)}
        report[name] = record
        print(f"[{name}] color={record['color']}")
        print(f"[{name}] object={record['object']}")

    target = PROJECT_ROOT / "outputs/domain_stats.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果 -> {target}")

    zen, straw = report["zenodo"]["object"], report["strawdi"]["object"]
    if zen and straw:
        gap = straw["equiv_diameter_median"] / max(zen["equiv_diameter_median"], 1e-6)
        print(f"目标等效直径倍数（StrawDI / Zenodo）= {gap:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
