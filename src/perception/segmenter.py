"""分支 1：类无关实例分割器接口与 Ultralytics 实现（Step 2）。

设计要点
--------
* ``BaseSegmenter`` 为 Step 1 定义的抽象基类，此处原样保留；
* ``YoloClassAgnosticSegmenter`` 只做「抠轮廓 + 算像素面积」，不区分成熟度；
* ``ultralytics`` 采用**延迟导入**（仅 ``load_weights`` 内），模型可通过 ``model=``
  依赖注入，因此在**未下载任何权重**的离线环境下仍可导入、构造并完整单元测试；
* 推理强制 ``retina_masks=True``，掩码回到原图分辨率后再统计 ``pixel_area``；
* 严格返回 ``List[InstanceMask]``，掩码通过运行时字段 ``mask`` 与可序列化
  字段 ``polygon`` 双通道交给分支 2。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.schemas import InstanceMask

# src/perception/segmenter.py -> 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_pipeline_config(
    config_path: Union[str, Path] = "configs/pipeline.yaml",
) -> Dict[str, Any]:
    """读取全局 YAML 配置（延迟导入 PyYAML，路径使用 pathlib，跨平台通用）。"""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 环境缺 PyYAML 时给出明确提示
        raise ImportError("读取 pipeline.yaml 需要 PyYAML：`py -3.10 -m pip install PyYAML`") from exc

    path = Path(config_path)
    if not path.is_absolute() and not path.is_file():
        path = _PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"未找到配置文件：{config_path}（解析为 {path}）")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射结构：{path}")
    return data


# --------------------------------------------------------------------------- #
# Step 1 抽象基类（保持不变）
# --------------------------------------------------------------------------- #
class BaseSegmenter(ABC):
    """类无关实例分割器抽象基类（上游感知层分支 1）。

    职责边界
    --------
    * **只负责**从视频帧中精准抠出草莓实例的二值掩码轮廓、边界框与像素面积；
    * **不区分**青果 / 转色果 / 成熟果，不输出任何成熟度信息；
    * 输出统一为 ``InstanceMask`` 列表，作为分支 2 的唯一输入契约。

    实现约束
    --------
    * 基于 Ultralytics YOLO-seg，读取 ``configs/pipeline.yaml`` 中
      ``runtime`` 与 ``perception.segmentation`` 段参数；
    * 掩码等大数组不进入 JSON 契约，通过 ``InstanceMask`` 的运行时字段传递；
    * 显存上限 8GB（RTX 4060 Ti Laptop），需遵守 ``batch`` / ``imgsz`` / ``half``。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本；不在构造阶段加载权重或分配显存。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def load_weights(self, weight_path: Union[str, Path]) -> None:
        """加载分割模型权重（Step 1 不下载、不加载任何预训练权重）。"""
        raise NotImplementedError("Step 2 实现：Ultralytics YOLO-seg 权重加载与设备放置")

    @abstractmethod
    def segment(self, frame: np.ndarray, frame_idx: int) -> List[InstanceMask]:
        """对单帧执行类无关实例分割，返回该帧全部草莓实例（不含成熟度）。"""
        raise NotImplementedError("Step 2 实现：实例分割 + 掩码面积统计")

    @abstractmethod
    def segment_batch(
        self,
        frames: Sequence[np.ndarray],
        start_frame_idx: int = 0,
    ) -> List[List[InstanceMask]]:
        """按 ``runtime.batch`` 批量推理多帧，返回逐帧分割结果。"""
        raise NotImplementedError("Step 2 实现：批量推理与结果拆分")


# --------------------------------------------------------------------------- #
# Step 2 具体实现
# --------------------------------------------------------------------------- #
class YoloClassAgnosticSegmenter(BaseSegmenter):
    """基于 Ultralytics YOLO-seg 的类无关草莓实例分割器。

    参数
    ----
    config: 全局配置字典（通常由 ``from_config()`` 从 ``pipeline.yaml`` 载入）。
    model: 可选，**依赖注入**的模型对象。传入 Mock / 假模型即可在完全离线、
          无权重文件的环境下测试全部解析逻辑；为 None 时需先调用 ``load_weights()``。

    关键行为
    --------
    * ``retina_masks`` **强制为 True**（不接受配置覆盖），确保掩码为原图分辨率，
      ``pixel_area`` 为真实前景像素计数而非下采样后的近似值；
    * ``is_truncated`` 在 bbox 或掩码像素距图像四边 <= ``border_margin_px`` 时为 True，
      供下游「最佳观测帧筛选」过滤边缘残缺果；
    * ``occlusion_ratio`` 由分支 1 置为配置默认值（通常 0.0）—— 分支 1 不估计遮挡，
      该字段留给分支 2 / 复核模块修正。
    """

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        model: Optional[Any] = None,
    ) -> None:
        super().__init__(config)
        seg = (self.config.get("perception") or {}).get("segmentation") or {}
        runtime = self.config.get("runtime") or {}
        models = self.config.get("models") or {}

        self.conf_threshold = float(seg.get("conf_threshold", 0.25))
        self.iou_threshold = float(seg.get("iou_threshold", 0.45))
        self.max_det = int(seg.get("max_det", 300))
        self.min_pixel_area = float(seg.get("min_pixel_area", 0.0))
        self.border_margin_px = max(0, int(seg.get("border_margin_px", 3)))
        self.mask_binary_threshold = float(seg.get("mask_binary_threshold", 0.5))
        self.occlusion_ratio_default = min(
            1.0, max(0.0, float(seg.get("occlusion_ratio_default", 0.0)))
        )

        self.imgsz = int(runtime.get("imgsz", 640))
        self.batch = int(runtime.get("batch", 8))
        self.device = runtime.get("device", 0)
        self.half = bool(runtime.get("half", False))
        self.retina_masks = True  # 强制启用，不读取配置值
        self.weights_path = models.get("segmenter_weights")

        self.model = model  # 允许注入 Mock，避免测试依赖真实权重

    # ------------------------------------------------------------------ #
    # 构造 / 权重
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
        *,
        model: Optional[Any] = None,
    ) -> "YoloClassAgnosticSegmenter":
        """由 ``pipeline.yaml`` 构造分割器（不加载权重、不触发任何下载）。"""
        return cls(load_pipeline_config(config_path), model=model)

    def load_weights(self, weight_path: Union[str, Path]) -> None:
        """加载 YOLO-seg 权重；``ultralytics`` 在此处**延迟导入**。

        说明
        ----
        本方法只加载本地权重文件，不会下载任何模型。若权重不存在，应由调用方
        自行准备（Step 2 严禁自动下载数据集 / 预训练权重）。
        """
        try:
            from ultralytics import YOLO  # lazy import：保证离线可测
        except ImportError as exc:
            raise ImportError(
                "未安装 ultralytics：请执行 `py -3.10 -m pip install ultralytics`。"
                "本步骤不会自动下载任何预训练权重。"
            ) from exc
        self.model = YOLO(str(Path(weight_path)))
        return None

    def _require_model(self) -> Any:
        """取得模型，未注入 / 未加载时给出明确错误而非隐式下载。"""
        if self.model is None:
            raise RuntimeError(
                "尚未加载分割模型：请先调用 load_weights(weight_path)，"
                "或在构造时通过 model= 注入（离线测试常用）。"
            )
        return self.model

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #
    def _predict(self, sources: Sequence[np.ndarray]) -> List[Any]:
        """调用模型预测，统一返回 Results 列表；强制启用高分辨率掩码。"""
        model = self._require_model()
        results = model.predict(
            source=list(sources),
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            retina_masks=self.retina_masks,   # 恒为 True
            device=self.device,
            half=self.half,
            max_det=self.max_det,
            verbose=False,
        )
        if results is None:
            return []
        if not isinstance(results, (list, tuple)):
            results = [results]
        return list(results)

    def segment(self, frame: np.ndarray, frame_idx: int = 0) -> List[InstanceMask]:
        """对单帧执行类无关实例分割，严格返回 ``List[InstanceMask]``。"""
        image = np.asarray(frame)
        results = self._predict([image])
        if not results:
            return []
        return self._parse_result(results[0], image, int(frame_idx))

    def segment_batch(
        self,
        frames: Sequence[np.ndarray],
        start_frame_idx: int = 0,
    ) -> List[List[InstanceMask]]:
        """批量推理多帧；``frame_idx = start_frame_idx + 帧内偏移``。"""
        images = [np.asarray(f) for f in frames]
        if not images:
            return []
        results = self._predict(images)
        parsed: List[List[InstanceMask]] = []
        for offset, image in enumerate(images):
            result = results[offset] if offset < len(results) else None
            parsed.append(self._parse_result(result, image, int(start_frame_idx) + offset))
        return parsed

    # ------------------------------------------------------------------ #
    # 结果解析（纯逻辑，可离线 Mock 测试）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_numpy(data: Any) -> np.ndarray:
        """把 torch.Tensor / numpy.ndarray / Mock 数组统一为 numpy 数组。

        采用 duck typing，不导入 torch，因此真实推理与离线 Mock 共用同一路径。
        """
        if data is None:
            return np.empty((0,), dtype=np.float32)
        if hasattr(data, "detach"):
            data = data.detach()
        if hasattr(data, "cpu"):
            data = data.cpu()
        if hasattr(data, "numpy"):
            data = data.numpy()
        return np.asarray(data)

    @staticmethod
    def _ensure_full_resolution(mask: np.ndarray, frame_shape: Sequence[int]) -> np.ndarray:
        """防御性处理：若掩码不是原图分辨率，用最近邻插值还原后再计数。

        正常路径下 ``retina_masks=True`` 已保证尺寸一致，此处仅在异常输入时
        延迟导入 cv2，避免离线测试对 OpenCV 的强依赖。
        """
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if mask.shape[:2] == (h, w):
            return mask
        try:
            import cv2  # lazy import
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "掩码尺寸与原图不一致，需要 opencv-python 做最近邻缩放"
            ) from exc
        resized = cv2.resize(
            mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        return resized.astype(bool)

    def is_truncated(
        self,
        bbox_xyxy: Sequence[float],
        mask: Optional[np.ndarray],
        frame_shape: Sequence[int],
        margin: Optional[int] = None,
    ) -> bool:
        """判定果实是否被图像边界裁切。

        判据（任一成立即为 True）
        ------------------------
        1. bbox 任一边距对应图像边界 <= ``border_margin_px``；
        2. 掩码前景像素落入距四边 <= ``border_margin_px`` 的边缘条带内。

        第 2 条用于捕捉「bbox 未贴边但掩码已贴边」的遮挡 / 残缺情况。
        """
        m = max(0, int(self.border_margin_px if margin is None else margin))
        h, w = int(frame_shape[0]), int(frame_shape[1])
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        if x1 <= m or y1 <= m or x2 >= (w - 1 - m) or y2 >= (h - 1 - m):
            return True
        if mask is not None:
            binary = np.asarray(mask, dtype=bool)
            edge = m + 1
            if (
                binary[:edge, :].any()
                or binary[-edge:, :].any()
                or binary[:, :edge].any()
                or binary[:, -edge:].any()
            ):
                return True
        return False

    @staticmethod
    def _normalized_polygon(
        polygons: Optional[Sequence[Any]],
        index: int,
        w: int,
        h: int,
    ) -> Optional[List[Tuple[float, float]]]:
        """把像素级轮廓点（``masks.xy``）归一化为 0.0~1.0 的轻量 JSON 轮廓。"""
        if polygons is None or index >= len(polygons):
            return None
        try:
            points = np.asarray(polygons[index], dtype=float)
        except (TypeError, ValueError):
            return None
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            return None
        normalized = np.clip(points / np.array([max(w, 1), max(h, 1)], dtype=float), 0.0, 1.0)
        return [(float(x), float(y)) for x, y in normalized]

    def _parse_result(
        self,
        result: Any,
        frame: np.ndarray,
        frame_idx: int,
    ) -> List[InstanceMask]:
        """把单帧 Ultralytics ``Results`` 解析为 ``List[InstanceMask]``。

        该方法是纯解析逻辑，不依赖 ultralytics 是否已安装，可用 Mock 完整测试。
        """
        if result is None:
            return []
        masks_obj = getattr(result, "masks", None)
        boxes_obj = getattr(result, "boxes", None)
        if masks_obj is None or boxes_obj is None:
            return []

        masks_data = self._to_numpy(getattr(masks_obj, "data", None))
        boxes_xyxy = self._to_numpy(getattr(boxes_obj, "xyxy", None))
        confs = self._to_numpy(getattr(boxes_obj, "conf", None))
        if masks_data.ndim < 3 or boxes_xyxy.ndim < 2 or confs.ndim < 1:
            return []
        count = min(len(masks_data), len(boxes_xyxy), len(confs))
        h, w = int(frame.shape[0]), int(frame.shape[1])
        polygons = getattr(masks_obj, "xy", None)

        output: List[InstanceMask] = []
        for i in range(count):
            raw = np.asarray(masks_data[i])
            binary = raw if raw.dtype == bool else raw > self.mask_binary_threshold
            binary = self._ensure_full_resolution(np.asarray(binary, dtype=bool), frame.shape)
            pixel_area = float(int(np.count_nonzero(binary)))
            if pixel_area < self.min_pixel_area:
                continue

            x1, y1, x2, y2 = (float(v) for v in np.asarray(boxes_xyxy[i]).reshape(-1)[:4])
            # 裁剪到图像范围，并保证 x2 >= x1 / y2 >= y1（满足契约校验）
            x1 = min(max(0.0, x1), float(w - 1))
            y1 = min(max(0.0, y1), float(h - 1))
            x2 = min(max(x1, x2), float(w - 1))
            y2 = min(max(y1, y2), float(h - 1))
            bbox = (x1, y1, x2, y2)

            conf = float(np.asarray(confs[i]).reshape(-1)[0])
            conf = min(1.0, max(0.0, conf))  # 防止浮点越界触发契约校验失败

            output.append(
                InstanceMask(
                    frame_idx=int(frame_idx),
                    bbox_xyxy=bbox,
                    pixel_area=pixel_area,
                    seg_conf=conf,
                    occlusion_ratio=self.occlusion_ratio_default,
                    is_truncated=self.is_truncated(bbox, binary, frame.shape),
                    mask_ref=None,
                    polygon=self._normalized_polygon(polygons, i, w, h),
                    mask=binary,
                )
            )
        return output
