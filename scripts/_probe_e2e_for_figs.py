"""临时探测脚本：重跑端到端实跑，导出重绘论文配图所需的帧、框与统计。

产物写入 ``outputs/_redraw_probe/``：
* ``frames.npz``：``frame_store`` 里保留的帧（按 frame_idx 键）
* ``detections.json``：每帧的检测框 + 追踪后的归属（中文标注用）
* ``report.json``：``InspectionReport`` 原样落盘（含 forecasts）

不进入正式流水线产物，仅供 ``make_paper_figures.py`` 取数。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import StrawberryYieldPipeline  # noqa: E402
from src.perception.segmenter import YoloClassAgnosticSegmenter  # noqa: E402


def main() -> int:
    out_dir = PROJECT_ROOT / "outputs" / "_redraw_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 与 e2e 实跑同口径：best_real_v2.pt 训练于 imgsz=960，必须显式覆盖
    weight_path = PROJECT_ROOT / "weights" / "best_real_v2.pt"
    override = StrawberryYieldPipeline.load_config("configs/pipeline.yaml")
    override.setdefault("runtime", {})["imgsz"] = 960
    segmenter = YoloClassAgnosticSegmenter(override)
    segmenter.load_weights(weight_path)
    pipeline = StrawberryYieldPipeline.from_config(
        "configs/pipeline.yaml", segmenter=segmenter
    )
    report = pipeline.run(
        video_source=str(PROJECT_ROOT / "data" / "samples" / "pan_demo.mp4"),
        output_dir=str(PROJECT_ROOT / "outputs" / "_redraw_run"),
        frame_stride=1,
        retain_frames=True,
        write_plots=False,
        write_review_cards=False,
        write_vis_video=False,
    )
    art = pipeline.last_artifacts
    print("artifacts keys:", sorted(art.keys()))
    print("frames:", len(art.get("frame_store") or {}))
    print("bboxes:", len(art.get("fruit_bboxes") or {}))
    print("fruits:", len(report.fruits))
    print("forecasts:", len(report.forecasts))

    # 1) 帧
    store = art.get("frame_store") or {}
    if store:
        np.savez_compressed(
            out_dir / "frames.npz",
            **{f"f{idx}": frame for idx, frame in sorted(store.items())},
        )

    # 2) 逐帧检测（诊断里带 bbox 与归属）
    diag = art.get("diagnostics") or []
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    # 3) 果级记录（含 best_frame_idx / pixel_area / 档位 / 分数 / bbox）
    rows = []
    bboxes = art.get("fruit_bboxes") or {}
    for rec in report.fruits:
        box = bboxes.get(int(rec.track_id))
        rows.append(
            {
                "track_id": int(rec.track_id),
                "layer_id": str(rec.layer_id),
                "zone_id": str(rec.zone_id),
                "best_frame_idx": int(rec.best_frame_idx),
                "pixel_area": float(rec.pixel_area),
                "occlusion_ratio": float(rec.occlusion_ratio),
                "stage": str(rec.ripeness_stage.value if hasattr(rec.ripeness_stage, "value") else rec.ripeness_stage),
                "score": float(rec.ripeness_score),
                "bbox": list(map(float, box)) if box else None,
            }
        )
    (out_dir / "fruits.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4) 报告与热力矩阵
    (out_dir / "report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "heatmap.json").write_text(
        json.dumps(art.get("heatmap") or {}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved ->", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
