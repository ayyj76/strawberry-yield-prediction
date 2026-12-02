"""临时探测脚本 2：逐帧跑双分支感知，导出每帧检测框与档位。

用途：重绘图 7（真实关键帧中文标注图）时，需要「该帧上真实存在的检测」，
而 ``fruits.json`` 的 bbox 只记录各果各自最佳帧的位置，跨帧不可混用。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import StrawberryYieldPipeline  # noqa: E402
from src.perception.segmenter import YoloClassAgnosticSegmenter  # noqa: E402
from src.perception.perceptor import SingleFramePerceptor  # noqa: E402
from src.perception.ripeness import AntiGlareRipenessEstimator  # noqa: E402
from src.perception.occlusion import GeometricOcclusionEstimator  # noqa: E402
from src.video_io import open_frame_source, iter_capture_frames  # noqa: E402


def main() -> int:
    out_dir = PROJECT_ROOT / "outputs" / "_redraw_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = StrawberryYieldPipeline.load_config("configs/pipeline.yaml")
    cfg.setdefault("runtime", {})["imgsz"] = 960
    seg = YoloClassAgnosticSegmenter(cfg)
    seg.load_weights(PROJECT_ROOT / "weights" / "best_real_v2.pt")

    pcfg = cfg.get("perception") or {}
    perceptor = SingleFramePerceptor(
        segmenter=seg,
        ripeness=AntiGlareRipenessEstimator(pcfg.get("ripeness") or {}),
        occlusion=GeometricOcclusionEstimator(pcfg.get("occlusion") or {}),
    )

    capture, temp = open_frame_source(PROJECT_ROOT / "data" / "samples" / "pan_demo.mp4")
    try:
        frames = [frame for _, frame in iter_capture_frames(capture, 1, 0)]
    finally:
        capture.release()
        if temp is not None:
            temp.unlink(missing_ok=True)
    print("frames:", len(frames), frames[0].shape if frames else None)

    rows = []
    for idx, frame in enumerate(frames):
        dets, _masks = perceptor.perceive_with_masks(frame, idx)
        for det in dets:
            stage = det.ripeness_stage
            stage = stage.value if hasattr(stage, "value") else stage
            rows.append(
                {
                    "frame_idx": idx,
                    "bbox": [float(v) for v in det.bbox_xyxy],
                    "stage": str(stage),
                    "score": float(det.ripeness_score),
                    "pixel_area": float(getattr(det, "pixel_area", 0.0) or 0.0),
                }
            )
    (out_dir / "frame_detections.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8"
    )
    print("rows:", len(rows))
    counts = {}
    for r in rows:
        counts[r["frame_idx"]] = counts.get(r["frame_idx"], 0) + 1
    print("每帧检测数:", dict(sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
