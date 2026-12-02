"""分支 2：抗反光成熟度判别（Step 3）。

路线 A 上游的第二阶段：只消费分支 1 产出的 ``InstanceMask``，不关心掩码如何产生，
输出带三档成熟度标签与 0.0~1.0 连续分数的 ``FrameDetection``。

四步抗干扰计算流水线
--------------------
1. **边界微腐蚀**：小结构元轻微腐蚀前景，削弱轮廓边缘混入的绿色萼片 / 背景像素；
   极小果实自动跳过，腐蚀后像素过少自动回退原掩码，杜绝「掩码被腐蚀消失」。
2. **高光抑制**：转 HSV，剔除 ``V >= glare_v_min 且 S <= glare_s_max`` 的镜面反光斑块；
   ``enable_anti_glare`` 为消融开关；有效像素占比低于 ``min_valid_pixel_ratio`` 时安全回退。
3. **双色域连续打分**：HSV 转红面积占比（红色跨 0°/180° 两端）与 CIE Lab ``a*``
   归一化红绿强度加权融合，按 ``green_max`` / ``turning_max`` 映射三档标签。
4. **分类器融合预留**：``classifier_fusion`` 默认关闭，仅走物理色彩通道；开启后可由
   ``estimate(..., external_probs=...)`` 注入轻量 CNN 的 ripe 概率做线性融合。

双通道掩码读取
--------------
* 优先 ``InstanceMask.mask``（同进程运行时通道，原图分辨率二值数组，零损耗）；
* ``mask is None``（如经 JSON 反序列化恢复）时按 ``InstanceMask.polygon`` 归一化
  轮廓点 + 原图 ``(H, W)`` 用 ``cv2.fillPoly`` 光栅化重建；
* 两者皆无时最后回退到 ``bbox_xyxy`` 矩形，保证任何合法契约实例都能安全出分。

内部 ROI 约定
--------------
``suppress_highlight`` 返回 ``(H, W, 4)`` 的 uint8 数组：前 3 通道为原始 BGR，
第 4 通道为「有效前景掩码」（255 = 参与打分，0 = 非前景 / 高光 / 被腐蚀剔除）。
这样既满足基类 ``np.ndarray`` 签名，又让 ``predict_score`` 无需额外状态即可复算。

本模块只依赖 NumPy / OpenCV，不加载任何权重、不联网。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # OpenCV 是本模块的必需依赖，缺失时给出可操作的提示
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "抗反光成熟度判别需要 opencv-python：`py -3.10 -m pip install opencv-python`"
    ) from exc

from src.schemas import FrameDetection, InstanceMask, RipenessStage
from src.perception.mask_utils import (  # 分支 2 与遮挡初估共用同一套双通道读取规则
    rasterize_polygon as _rasterize_polygon,
    resize_binary as _resize_binary,
    resolve_foreground as _resolve_foreground,
)
from src.perception.segmenter import load_pipeline_config

__all__ = [
    "BaseRipenessEstimator",
    "AntiGlareRipenessEstimator",
    "RipenessFeatures",
]


# --------------------------------------------------------------------------- #
# Step 1 抽象基类（保持接口不变）
# --------------------------------------------------------------------------- #
class BaseRipenessEstimator(ABC):
    """抗反光成熟度判别器抽象基类（上游感知层分支 2）。

    职责边界
    --------
    * 输入为分支 1 产出的 ``InstanceMask``（草莓前景区域）与原始帧；
    * 先做高光 / 镜面反射抑制，再计算 0.0~1.0 的连续成熟度分数；
    * 按配置阈值映射为 ``GREEN`` / ``TURNING`` / ``RIPE`` 三档；
    * 输出为 ``FrameDetection``，即「分割结果 + 成熟度」的完整单帧单果感知结果。

    与分支 1 完全解耦：本类不关心掩码如何产生，只消费 ``InstanceMask``。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本（含 ``perception.ripeness`` 分段阈值与抗反光参数）。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def suppress_highlight(self, frame: np.ndarray, mask: InstanceMask) -> np.ndarray:
        """对单个草莓前景区域做边界腐蚀 + 高光抑制，返回可用于颜色分析的前景 ROI。

        Step 3 约定返回 ``(H, W, 4)`` uint8：前 3 通道 BGR，第 4 通道为有效前景掩码。
        """
        raise NotImplementedError("Step 3 实现：边界腐蚀 + 高光抑制与前景 ROI 生成")

    @abstractmethod
    def predict_score(self, roi: np.ndarray) -> float:
        """由高光抑制后的前景 ROI 输出连续成熟度分数（0.0 青果 ~ 1.0 完全成熟）。"""
        raise NotImplementedError("Step 3 实现：双色域成熟度连续分数回归")

    @abstractmethod
    def stage_from_score(self, score: float) -> RipenessStage:
        """按 ``green_max`` / ``turning_max`` 阈值把连续分数离散化为三档标签。

        约定
        ----
        ``score < green_max`` -> GREEN；
        ``green_max <= score < turning_max`` -> TURNING；
        ``score >= turning_max`` -> RIPE（阈值取自配置，禁止硬编码）。
        """
        raise NotImplementedError("Step 3 实现：基于配置阈值的三档映射")

    @abstractmethod
    def estimate(
        self,
        frame: np.ndarray,
        masks: Sequence[InstanceMask],
    ) -> List[FrameDetection]:
        """批量补全成熟度信息，输出完整单帧感知结果（与 ``masks`` 顺序一致）。"""
        raise NotImplementedError("Step 3 实现：逐实例成熟度判别与结果装配")


# --------------------------------------------------------------------------- #
# 诊断结构（供消融实验、调参与复核使用，不属于上下游 JSON 契约）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RipenessFeatures:
    """单果成熟度打分的中间量，便于消融对比与阈值调参。"""

    ripeness_score: float          # 最终（含可选分类器融合）连续分数
    physical_score: float          # 仅物理色彩通道的分数
    hsv_red_ratio: float           # HSV 转红面积占比
    lab_a_score: float             # Lab a* 归一化红绿强度
    valid_pixel_count: int         # 实际参与打分的像素数
    foreground_pixel_count: int    # 原始前景掩码像素数
    valid_pixel_ratio: float       # 有效像素 / 腐蚀后前景像素
    mask_source: str               # mask / polygon / bbox / empty
    erosion_applied: bool
    erosion_fallback: bool         # 腐蚀后像素过少 -> 回退原掩码
    glare_fallback: bool           # 高光剔除后像素过少 -> 安全回退
    anti_glare_enabled: bool
    classifier_fused: bool

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典（用于 JSON 摘要 / 日志）。"""
        return {
            "ripeness_score": round(self.ripeness_score, 6),
            "physical_score": round(self.physical_score, 6),
            "hsv_red_ratio": round(self.hsv_red_ratio, 6),
            "lab_a_score": round(self.lab_a_score, 6),
            "valid_pixel_count": self.valid_pixel_count,
            "foreground_pixel_count": self.foreground_pixel_count,
            "valid_pixel_ratio": round(self.valid_pixel_ratio, 6),
            "mask_source": self.mask_source,
            "erosion_applied": self.erosion_applied,
            "erosion_fallback": self.erosion_fallback,
            "glare_fallback": self.glare_fallback,
            "anti_glare_enabled": self.anti_glare_enabled,
            "classifier_fused": self.classifier_fused,
        }


@dataclass(frozen=True)
class _PreparedROI:
    """``_prepare_roi`` 的内部产物，承载 ROI 与各步回退标志。"""

    roi: np.ndarray
    mask_source: str
    foreground_pixel_count: int
    valid_pixel_count: int
    valid_pixel_ratio: float
    erosion_applied: bool
    erosion_fallback: bool
    glare_fallback: bool


# --------------------------------------------------------------------------- #
# Step 3 具体实现
# --------------------------------------------------------------------------- #
class AntiGlareRipenessEstimator(BaseRipenessEstimator):
    """抗反光成熟度判别器（HSV 转红面积占比 + CIE Lab a* 加权融合）。

    参数
    ----
    config: 全局配置字典，通常经 :meth:`from_config` 从 ``configs/pipeline.yaml``
            载入；只读取 ``perception.ripeness`` / ``perception.segmentation`` 段。
            传入 ``{}`` 时全部使用代码内默认值，便于离线单测与消融实验。

    保证
    ----
    * 不加载任何模型权重、不访问网络；纯 NumPy / OpenCV CPU 计算；
    * 任意合法 ``InstanceMask``（含空掩码、多边形、极小目标）均不抛异常、不除零；
    * 输出分数恒在 ``score_output_range`` 内，满足 ``FrameDetection`` 校验。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(config)
        perception = self.config.get("perception") or {}
        cfg: Mapping[str, Any] = perception.get("ripeness") or {}
        seg_cfg: Mapping[str, Any] = perception.get("segmentation") or {}

        # 三档阈值与输出范围
        self.green_max = float(cfg.get("green_max", 0.35))
        self.turning_max = float(cfg.get("turning_max", 0.75))
        score_range = cfg.get("score_output_range", (0.0, 1.0))
        self.score_low, self.score_high = float(score_range[0]), float(score_range[1])

        # 步骤 1：边界微腐蚀
        self.erode_kernel_px = int(cfg.get("erode_kernel_px", 2))
        self.min_mask_pixels_for_erode = int(cfg.get("min_mask_pixels_for_erode", 16))

        # 步骤 2：高光抑制
        self.enable_anti_glare = bool(cfg.get("enable_anti_glare", True))
        self.glare_v_min = float(cfg.get("glare_v_min", 235))
        self.glare_s_max = float(cfg.get("glare_s_max", 45))
        self.min_valid_pixel_ratio = float(cfg.get("min_valid_pixel_ratio", 0.15))
        self.mask_binary_threshold = float(
            cfg.get("mask_binary_threshold", seg_cfg.get("mask_binary_threshold", 0.5))
        )

        # 步骤 3：双色域特征与融合权重
        self.hsv_red_h_low = float(cfg.get("hsv_red_h_low", 12))
        self.hsv_red_h_high = float(cfg.get("hsv_red_h_high", 165))
        self.hsv_s_min = float(cfg.get("hsv_s_min", 60))
        self.hsv_v_min = float(cfg.get("hsv_v_min", 40))
        self.lab_a_low = float(cfg.get("lab_a_low", 110))
        self.lab_a_high = float(cfg.get("lab_a_high", 180))
        self.w_hsv_red = max(0.0, float(cfg.get("w_hsv_red", 0.55)))
        self.w_lab_a = max(0.0, float(cfg.get("w_lab_a", 0.45)))

        # 步骤 4：可选轻量分类器融合位（默认关闭）
        fusion = cfg.get("classifier_fusion") or {}
        self.classifier_enabled = bool(fusion.get("enabled", False))
        self.classifier_weight = min(1.0, max(0.0, float(fusion.get("weight", 0.0))))

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
    ) -> "AntiGlareRipenessEstimator":
        """由 ``pipeline.yaml`` 构造判别器（只读配置，不加载任何权重）。"""
        return cls(load_pipeline_config(config_path))

    # ------------------------------------------------------------------ #
    # 双通道掩码读取
    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_bgr(frame: np.ndarray) -> np.ndarray:
        """把灰度 / BGRA / 任意数值类型的帧统一成 ``(H, W, 3)`` uint8 BGR。"""
        image = np.asarray(frame)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        elif image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"不支持的帧形状：{image.shape}，需要 (H, W, 3) BGR")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image)

    @staticmethod
    def _resize_binary(binary: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """掩码尺寸与帧不一致时以最近邻还原到原图分辨率（委托共享工具）。"""
        return _resize_binary(binary, shape)

    @staticmethod
    def rasterize_polygon(
        polygon: Sequence[Sequence[float]],
        frame_shape: Tuple[int, ...],
    ) -> np.ndarray:
        """把归一化 0~1 轮廓点光栅化为 ``(H, W)`` 二值掩码（委托共享工具）。

        与分支 1 的归一化规则互逆，保证运行时 ``mask`` 通道与持久化
        ``polygon`` 通道对同一轮廓得到完全一致的像素集合。
        """
        return _rasterize_polygon(polygon, frame_shape)

    def resolve_foreground(
        self,
        mask: InstanceMask,
        frame_shape: Tuple[int, ...],
    ) -> Tuple[np.ndarray, str]:
        """双通道读取单果前景，返回 ``(二值掩码, 来源标签)``（委托共享工具）。

        优先级：``mask``（运行时）> ``polygon``（持久化光栅化）> ``bbox_xyxy``（矩形兜底）。
        """
        return _resolve_foreground(mask, frame_shape, self.mask_binary_threshold)

    # ------------------------------------------------------------------ #
    # 步骤 1 + 2：边界微腐蚀 + 高光抑制
    # ------------------------------------------------------------------ #
    def _erode_foreground(self, binary: np.ndarray) -> Tuple[np.ndarray, bool, bool]:
        """轻微腐蚀掉轮廓外沿渗入的绿叶 / 背景像素。

        返回 ``(结果掩码, 是否执行腐蚀, 是否因像素过少回退)``。
        偶数核自动升为奇数（2 -> 3x3），避免 OpenCV 偶数核锚点偏移造成非对称收缩。
        极小果实（< ``min_mask_pixels_for_erode``）直接跳过腐蚀，防止掩码消失。
        """
        count = int(np.count_nonzero(binary))
        k = int(self.erode_kernel_px)
        if k <= 1 or count < self.min_mask_pixels_for_erode:
            return binary, False, False
        kernel_size = k if k % 2 == 1 else k + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        eroded = cv2.erode(
            binary.astype(np.uint8), kernel, iterations=1
        ).astype(bool)
        min_keep = max(1, int(count * self.min_valid_pixel_ratio))
        if int(np.count_nonzero(eroded)) < min_keep:
            return binary, True, True
        return eroded, True, False

    def _prepare_roi(
        self,
        frame: np.ndarray,
        mask: InstanceMask,
    ) -> _PreparedROI:
        """执行四步流水线的前两步，产出带有效像素通道的 ROI 与全部回退标志。"""
        bgr = self._as_bgr(frame)
        h, w = bgr.shape[:2]
        binary, mask_source = self.resolve_foreground(mask, (h, w))
        foreground_count = int(np.count_nonzero(binary))

        eroded, erosion_applied, erosion_fallback = self._erode_foreground(binary)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if self.enable_anti_glare:
            glare = (hsv[..., 2] >= self.glare_v_min) & (hsv[..., 1] <= self.glare_s_max)
            valid = eroded & ~glare
        else:
            valid = eroded.copy()

        base_count = int(np.count_nonzero(eroded))
        valid_count = int(np.count_nonzero(valid))
        valid_ratio = (valid_count / base_count) if base_count > 0 else 0.0

        # 安全回退：高光剔除后有效像素过少（甚至为 0）时，放弃剔除以避免除零 / 误判
        glare_fallback = False
        if valid_ratio < self.min_valid_pixel_ratio:
            valid = eroded
            valid_count = base_count
            valid_ratio = 1.0 if base_count > 0 else 0.0
            glare_fallback = True
        # 极端兜底：整个掩码为空时，回退到原始前景（仍为空），但绝不抛异常
        if valid_count == 0:
            valid = binary
            valid_count = int(np.count_nonzero(valid))
            valid_ratio = (valid_count / foreground_count) if foreground_count > 0 else 0.0

        roi = np.dstack((bgr, (valid.astype(np.uint8) * 255)))
        return _PreparedROI(
            roi=roi,
            mask_source=mask_source,
            foreground_pixel_count=foreground_count,
            valid_pixel_count=valid_count,
            valid_pixel_ratio=valid_ratio,
            erosion_applied=erosion_applied,
            erosion_fallback=erosion_fallback,
            glare_fallback=glare_fallback,
        )

    def suppress_highlight(self, frame: np.ndarray, mask: InstanceMask) -> np.ndarray:
        """边界微腐蚀 + 高光抑制，返回 ``(H, W, 4)`` BGR + 有效前景掩码 ROI。

        第 4 通道为 255 的像素才会进入 :meth:`predict_score` 的颜色统计；
        非前景、镜面高光与被腐蚀剔除的像素一律置 0。
        """
        return self._prepare_roi(frame, mask).roi

    # ------------------------------------------------------------------ #
    # 步骤 3：双色域连续打分
    # ------------------------------------------------------------------ #
    def score_roi(self, roi: np.ndarray) -> Tuple[float, float, float, int]:
        """从 ROI 计算 ``(融合分数, HSV转红占比, Lab a* 得分, 有效像素数)``。

        ``cv2.cvtColor`` 只作用于有效像素（reshape 成 ``(N, 1, 3)``），避免
        对整幅大图做色彩变换，适合密集挂果场景的逐果调用。
        """
        arr = np.asarray(roi)
        if arr.ndim == 3 and arr.shape[2] >= 4:
            valid_channel = arr[..., 3] > 0
            bgr = np.ascontiguousarray(arr[..., :3])
        elif arr.ndim == 3 and arr.shape[2] == 3:
            valid_channel = np.ones(arr.shape[:2], dtype=bool)
            bgr = np.ascontiguousarray(arr)
        else:
            return 0.0, 0.0, 0.0, 0

        count = int(np.count_nonzero(valid_channel))
        if count == 0:
            return 0.0, 0.0, 0.0, 0
        pixels = bgr[valid_channel].reshape(-1, 1, 3)
        if pixels.dtype != np.uint8:
            pixels = np.clip(pixels, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]

        # OpenCV HSV 的 H 取值 0~179，红色跨越 0° / 180° 两端，必须双区间判定
        is_red = (
            ((hue <= self.hsv_red_h_low) | (hue >= self.hsv_red_h_high))
            & (sat >= self.hsv_s_min)
            & (val >= self.hsv_v_min)
        )
        red_ratio = float(np.mean(is_red)) if is_red.size else 0.0

        # Lab a*：128 为中性，偏绿 < 128、偏红 > 128；逐像素线性归一化后取均值
        a_channel = lab[:, 1].astype(np.float32)
        span = max(1e-6, self.lab_a_high - self.lab_a_low)
        a_score = float(np.mean(np.clip((a_channel - self.lab_a_low) / span, 0.0, 1.0)))

        weight_sum = self.w_hsv_red + self.w_lab_a
        if weight_sum <= 0:
            score = 0.5 * (red_ratio + a_score)
        else:
            score = (
                self.w_hsv_red * red_ratio + self.w_lab_a * a_score
            ) / weight_sum
        score = float(np.clip(score, self.score_low, self.score_high))
        return score, red_ratio, a_score, count

    def predict_score(self, roi: np.ndarray) -> float:
        """由高光抑制后的前景 ROI 输出物理色彩通道的连续成熟度分数。"""
        score, _, _, _ = self.score_roi(roi)
        return score

    def stage_from_score(self, score: float) -> RipenessStage:
        """按配置阈值把连续分数离散化为三档（阈值不硬编码）。"""
        value = float(np.clip(float(score), self.score_low, self.score_high))
        if value < self.green_max:
            return RipenessStage.GREEN
        if value < self.turning_max:
            return RipenessStage.TURNING
        return RipenessStage.RIPE

    # ------------------------------------------------------------------ #
    # 步骤 4：轻量分类器融合接口（默认关闭）
    # ------------------------------------------------------------------ #
    def fuse_external_probability(self, score: float, probability: Optional[float]) -> float:
        """把外部轻量分类头输出的 ripe 概率按 ``classifier_fusion.weight`` 线性融合。

        默认 ``enabled=False / weight=0``，本方法恒返回原分数，即只走物理色彩通道。
        概率必须在 0~1；传入 None 时同样视为不融合。
        """
        if not self.classifier_enabled or self.classifier_weight <= 0.0 or probability is None:
            return float(np.clip(score, self.score_low, self.score_high))
        prob = float(np.clip(float(probability), 0.0, 1.0))
        w = self.classifier_weight
        fused = (1.0 - w) * float(score) + w * prob
        return float(np.clip(fused, self.score_low, self.score_high))

    # ------------------------------------------------------------------ #
    # 诊断入口（消融实验用）
    # ------------------------------------------------------------------ #
    def analyze(
        self,
        frame: np.ndarray,
        mask: InstanceMask,
        external_prob: Optional[float] = None,
    ) -> RipenessFeatures:
        """单果全流程打分并返回全部中间量，便于调参、消融与异常复核。"""
        prepared = self._prepare_roi(frame, mask)
        physical, red_ratio, a_score, valid_count = self.score_roi(prepared.roi)
        final = self.fuse_external_probability(physical, external_prob)
        return RipenessFeatures(
            ripeness_score=final,
            physical_score=physical,
            hsv_red_ratio=red_ratio,
            lab_a_score=a_score,
            valid_pixel_count=valid_count,
            foreground_pixel_count=prepared.foreground_pixel_count,
            valid_pixel_ratio=prepared.valid_pixel_ratio,
            mask_source=prepared.mask_source,
            erosion_applied=prepared.erosion_applied,
            erosion_fallback=prepared.erosion_fallback,
            glare_fallback=prepared.glare_fallback,
            anti_glare_enabled=self.enable_anti_glare,
            classifier_fused=(final != physical),
        )

    # ------------------------------------------------------------------ #
    # 批量装配
    # ------------------------------------------------------------------ #
    def estimate(
        self,
        frame: np.ndarray,
        masks: Sequence[InstanceMask],
        external_probs: Optional[Sequence[Optional[float]]] = None,
    ) -> List[FrameDetection]:
        """批量补全成熟度信息，严格输出与 ``masks`` 顺序一致的 ``List[FrameDetection]``。

        ``occlusion_ratio`` 此处沿用分支 1 的默认值（通常 0.0），由
        ``GeometricOcclusionEstimator`` / ``SingleFramePerceptor`` 在装配阶段回填。
        ``external_probs`` 为可选的分类器融合输入，长度不足时按 None 处理。
        """
        detections: List[FrameDetection] = []
        for index, item in enumerate(masks):
            if not isinstance(item, InstanceMask):
                raise TypeError(
                    f"masks[{index}] 必须是 InstanceMask，实际为 {type(item).__name__}"
                )
            prepared = self._prepare_roi(frame, item)
            physical, _, _, _ = self.score_roi(prepared.roi)
            prob = (
                external_probs[index]
                if external_probs is not None and index < len(external_probs)
                else None
            )
            score = self.fuse_external_probability(physical, prob)
            detections.append(
                FrameDetection(
                    frame_idx=int(item.frame_idx),
                    bbox_xyxy=item.bbox_xyxy,
                    pixel_area=float(item.pixel_area),
                    seg_conf=float(item.seg_conf),
                    ripeness_stage=self.stage_from_score(score),
                    ripeness_score=float(score),
                    occlusion_ratio=float(item.occlusion_ratio),
                    is_truncated=bool(item.is_truncated),
                )
            )
        return detections
