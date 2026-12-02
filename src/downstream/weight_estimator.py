"""尺度标定与遮挡补全物理估重（Step 5 实现）。

本模块是路线 A 下游第一环，只消费「标准化果实状态清单」``FruitRecord``，
不接触图像 / 掩码，保持上下游彻底解耦。

算法要点
--------
1. **遮挡面积补全（Amodal 修正）**：单帧几何遮挡初估给出的 ``occlusion_ratio``
   是「被遮挡程度的几何代理」，直接用它还原整果面积容易过冲。这里采用保守的
   可见比例模型::

       vis = max(min_visible_ratio, 1.0 - occlusion_recovery_gain * occlusion_ratio)
       A_full = pixel_area / vis

   ``occlusion_recovery_gain < 1`` 表示只还原大部分被遮挡面积，留出安全余量；
   ``min_visible_ratio`` 防止极端遮挡下面积爆炸。关闭该开关即为 **C0 基线**
   （直接使用可见像素面积），便于做消融对比。

2. **物理尺度换算**：按 ``layer_id`` 查分层标定的 ``mm_per_pixel``（未命中回退
   全局默认值），换算真实投影面积::

       A_cm2 = A_full * (mm_per_pixel ** 2) / 100.0

3. **异速生长幂律估重**：草莓果实密度近似恒定，几何投影面积与体积满足
   ``V ∝ A^{3/2}``，故::

       W_mid = alpha * A_cm2 ** beta * (1 + gamma_ripeness * ripeness_score)

   成熟度项刻画转色 / 成熟过程中含水率与密度的变化。

4. **单果重区间**：把标定误差与遮挡不确定性显式传给预测层::

       delta = base_rel_uncertainty + occlusion_rel_uncertainty * occlusion_ratio
       [W_low, W_high] = W_mid * (1 -/+ delta)

5. **小样本在线校准**：企业抽检 10~50 颗带真实称重的样本即可在对数空间用闭式
   岭回归校准 ``alpha``（可选 ``beta``），避免小样本过拟合，并返回校准前后的
   MAE / RMSE 对比。

设计约束
--------
* 仅依赖标准库，不引入新的第三方重依赖；
* ``estimate`` 返回**新的** ``FruitRecord`` 列表，绝不原地修改调用方输入；
* 输出记录保留**原始可见像素面积**（可审计的观测值），遮挡补全只作用于估重
  计算，并通过 :attr:`PowerLawWeightEstimator.last_details` 暴露全部中间量。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.schemas import FruitRecord

# src/downstream/weight_estimator.py -> 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_downstream_config(
    config_path: Union[str, Path] = "configs/pipeline.yaml",
) -> Dict[str, Any]:
    """读取全局 YAML 配置（延迟导入 PyYAML，路径使用 pathlib，跨平台通用）。

    下游层刻意不 import ``src.perception`` / ``src.tracking``，保持各阶段零耦合。
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 环境缺 PyYAML 时给出明确提示
        raise ImportError(
            "读取 pipeline.yaml 需要 PyYAML：`py -3.10 -m pip install PyYAML`"
        ) from exc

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


def _split_estimator_config(
    config: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """把多种传入形式统一拆成 ``(weight_estimator 段, calibration 段)``。

    支持三种写法，方便脚本、测试与后续配置迁移：

    1. 完整流水线配置：``{"downstream": {"weight_estimator": {...}, ...}}``
    2. 下游子配置：``{"weight_estimator": {...}, "calibration": {...}}``
    3. 扁平参数：``{"alpha": 1.6, "beta": 1.5, ...}``（直接当作估重段）
    """
    data: Dict[str, Any] = dict(config or {})
    downstream = data.get("downstream")
    if isinstance(downstream, Mapping):
        section = dict(downstream.get("weight_estimator") or {})
        calibration = dict(downstream.get("calibration") or {})
        return section, calibration
    if "weight_estimator" in data:
        section = dict(data.get("weight_estimator") or {})
        calibration = dict(data.get("calibration") or {})
        return section, calibration
    calibration = dict(data.get("calibration") or {})
    section = {k: v for k, v in data.items() if k != "calibration"}
    return section, calibration


def _as_float(value: Any, default: float) -> float:
    """把配置值安全转为 float（None / 非法值回退默认值）。"""
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


@dataclass(frozen=True)
class WeightEstimateDetail:
    """单颗草莓估重的完整中间量（可审计 / 可做消融分析）。"""

    track_id: int
    layer_id: str
    visible_area_px: float          # 最佳帧可见像素面积（原始观测）
    corrected_area_px: float        # 遮挡补全后的整果投影像素面积
    visible_ratio: float            # 有效可见比例 vis
    area_cm2: float                 # 物理投影面积（cm²）
    mm_per_pixel: float             # 实际使用的分层尺度系数
    weight_mid_g: float             # 幂律点估计（未加区间）
    weight_low_g: float
    weight_high_g: float
    rel_half_width: float           # 相对半宽 delta
    occlusion_corrected: bool       # 是否启用了遮挡补全
    zero_area: bool = False         # 退化样本（像素面积 <= 0）

    def to_dict(self) -> Dict[str, Any]:
        """导出为可 JSON 化的字典（浮点保留 4~6 位）。"""
        return {
            "track_id": int(self.track_id),
            "layer_id": self.layer_id,
            "visible_area_px": round(float(self.visible_area_px), 4),
            "corrected_area_px": round(float(self.corrected_area_px), 4),
            "visible_ratio": round(float(self.visible_ratio), 6),
            "area_cm2": round(float(self.area_cm2), 6),
            "mm_per_pixel": round(float(self.mm_per_pixel), 6),
            "weight_mid_g": round(float(self.weight_mid_g), 4),
            "weight_low_g": round(float(self.weight_low_g), 4),
            "weight_high_g": round(float(self.weight_high_g), 4),
            "rel_half_width": round(float(self.rel_half_width), 6),
            "occlusion_corrected": bool(self.occlusion_corrected),
            "zero_area": bool(self.zero_area),
        }


# --------------------------------------------------------------------------- #
# Step 1 抽象基类（签名保持不变）
# --------------------------------------------------------------------------- #
class BaseWeightEstimator(ABC):
    """单果物理估重器抽象基类（下游第一环）。

    职责边界
    --------
    * 依据**尺度标定**（mm/px、层架深度补偿）把像素面积换算为物理尺寸；
    * 对高遮挡果实做**轮廓补全**，修正被低估的面积；
    * 输出**单果重区间** ``weight_low_g`` / ``weight_high_g``（而非点估计），
      把遮挡、标定误差等不确定性显式传递给预测层。

    接口约定
    --------
    * 只消费「标准化果实状态清单」``FruitRecord``，不接触图像或掩码数组；
    * 返回**新的** ``FruitRecord`` 列表，不原地修改输入，保证数据契约不可变语义。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本（含 ``downstream.calibration`` 与 ``downstream.weight_estimator``）。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def calibrate(self, samples: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        """由标定样本求解物理尺度参数。

        参数
        ----
        samples: 标定板 / 已知尺寸参照物的观测记录（``ref_mm`` / ``ref_px``）。

        返回
        ----
        Mapping[str, float]: 如 ``{"mm_per_px": ..., "samples": ...}``。
        """
        raise NotImplementedError("Step 5 实现：尺度标定参数求解")

    @abstractmethod
    def complete_occlusion(self, record: FruitRecord) -> FruitRecord:
        """对单条记录做遮挡补全，返回修正了面积的新记录。

        说明
        ----
        超过安全可见比例下限的样本由 ``min_visible_ratio`` 兜底，并可在后续
        异常复核模块中标记，不在本方法内无限放大。
        """
        raise NotImplementedError("Step 5 实现：遮挡轮廓补全与面积修正")

    @abstractmethod
    def estimate(self, records: Sequence[FruitRecord]) -> List[FruitRecord]:
        """批量估重，回填单果重区间。

        返回
        ----
        List[FruitRecord]: 与输入等长、顺序一致，``weight_low_g`` /
        ``weight_high_g`` 已填充且满足 ``low <= high`` 的新清单。
        """
        raise NotImplementedError("Step 5 实现：面积 -> 质量映射与区间估计")


# --------------------------------------------------------------------------- #
# Step 5 实现：幂律估重器
# --------------------------------------------------------------------------- #
class PowerLawWeightEstimator(BaseWeightEstimator):
    """基于异速生长幂律的物理估重器（含遮挡补全与小样本校准）。

    维度约定
    --------
    * ``pixel_area`` / ``corrected_area_px``：像素面积（px）
    * ``mm_per_pixel``：毫米 / 像素；``area_cm2``：平方厘米
    * ``weight_*``：克（g）

    使用示例
    --------
    >>> estimator = PowerLawWeightEstimator.from_config()
    >>> records = estimator.estimate(records)          # 回填区间
    >>> report = estimator.fit_calibration(samples)   # 企业抽检校准
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(config)
        section, calibration = _split_estimator_config(self.config)
        self.section: Dict[str, Any] = section
        self.calibration_section: Dict[str, Any] = calibration

        # --- 遮挡补全 ---
        self.enable_occlusion_correction = bool(
            section.get("enable_occlusion_correction", True)
        )
        self.occlusion_recovery_gain = min(
            1.0, max(0.0, _as_float(section.get("occlusion_recovery_gain"), 0.85))
        )
        self.min_visible_ratio = min(
            1.0, max(1e-6, _as_float(section.get("min_visible_ratio"), 0.35))
        )

        # --- 幂律先验 ---
        self.alpha = max(1e-9, _as_float(section.get("alpha"), 1.45))
        self.beta = max(1e-6, _as_float(section.get("beta"), 1.50))
        self.gamma_ripeness = _as_float(section.get("gamma_ripeness"), 0.12)

        # --- 区间不确定性 ---
        self.base_rel_uncertainty = max(
            0.0, _as_float(section.get("base_rel_uncertainty"), 0.08)
        )
        self.occlusion_rel_uncertainty = max(
            0.0, _as_float(section.get("occlusion_rel_uncertainty"), 0.28)
        )
        self.min_weight_g = max(0.0, _as_float(section.get("min_weight_g"), 0.5))
        self.max_weight_g = max(
            self.min_weight_g, _as_float(section.get("max_weight_g"), 500.0)
        )

        # --- 尺度标定 ---
        default_mm = calibration.get("default_mm_per_pixel")
        if default_mm is None:
            default_mm = calibration.get("mm_per_px")
        self.default_mm_per_pixel = max(1e-9, _as_float(default_mm, 0.25))
        raw_layers = calibration.get("layer_mm_per_pixel") or {}
        self.layer_mm_per_pixel: Dict[str, float] = {
            str(key): max(1e-9, _as_float(value, self.default_mm_per_pixel))
            for key, value in dict(raw_layers).items()
            if value is not None
        }
        self.mm2_per_cm2 = max(1e-9, _as_float(calibration.get("mm2_per_cm2"), 100.0))

        # --- 小样本校准参数（支持嵌套在 weight_estimator.calibration 内）---
        fit_section = dict(section.get("calibration") or {})
        self.fit_beta_default = bool(fit_section.get("fit_beta", False))
        self.ridge_lambda = max(0.0, _as_float(fit_section.get("ridge_lambda"), 0.5))
        self.beta_anchor = max(1e-6, _as_float(fit_section.get("beta_anchor"), 1.50))
        self.min_samples = max(2, int(_as_float(fit_section.get("min_samples"), 5)))

        # --- 运行期诊断缓存（只读用途，不进入 JSON 契约）---
        self.last_details: List[WeightEstimateDetail] = []
        self.last_calibration: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # 构造入口
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
    ) -> "PowerLawWeightEstimator":
        """从全局 ``pipeline.yaml`` 构造（读取 downstream 段）。"""
        return cls(load_downstream_config(config_path))

    # ------------------------------------------------------------------ #
    # 尺度标定
    # ------------------------------------------------------------------ #
    @staticmethod
    def calibrate_scale_from_reference(ref_mm: float, ref_px: float) -> float:
        """由已知尺寸参照物反解尺度系数 ``mm_per_pixel = ref_mm / ref_px``。

        典型用法：在栽培槽上放置已知宽度的标定板（如 50 mm），测得其在图像中
        占据 ``ref_px`` 像素，即可标定该层架 / 该镜头距离下的物理尺度。
        """
        mm = _as_float(ref_mm, -1.0)
        px = _as_float(ref_px, -1.0)
        if mm <= 0.0 or px <= 0.0:
            raise ValueError(
                f"参照物尺寸与像素长度必须为正数，实际 ref_mm={ref_mm!r}, ref_px={ref_px!r}"
            )
        return float(mm) / float(px)

    def mm_per_pixel_for(self, layer_id: Optional[str]) -> float:
        """按栽培层取尺度系数，未命中回退全局默认值。"""
        if layer_id is not None:
            value = self.layer_mm_per_pixel.get(str(layer_id))
            if value is not None:
                return float(value)
        return float(self.default_mm_per_pixel)

    def calibrate(self, samples: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        """由多个参照物观测求解全局 ``mm_per_pixel``（取各样本比值的均值）。

        每个样本需包含 ``ref_mm``（或 ``reference_object_mm``）与 ``ref_px``
        （或 ``reference_object_px``）。非法样本自动跳过；全部非法时报错。
        """
        ratios: List[float] = []
        for sample in samples:
            mm = sample.get("ref_mm", sample.get("reference_object_mm"))
            px = sample.get("ref_px", sample.get("reference_object_px"))
            try:
                ratio = self.calibrate_scale_from_reference(mm, px)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            ratios.append(ratio)
        if not ratios:
            raise ValueError("没有可用的标定样本（需要 ref_mm 与 ref_px 均为正数）")
        value = sum(ratios) / len(ratios)
        self.default_mm_per_pixel = float(value)
        return {
            "mm_per_px": float(value),
            "mm_per_pixel": float(value),
            "samples": float(len(ratios)),
        }

    # ------------------------------------------------------------------ #
    # 遮挡补全
    # ------------------------------------------------------------------ #
    def visible_ratio(self, occlusion_ratio: float) -> float:
        """计算有效可见比例 ``vis``（关闭补全时恒为 1.0）。

        ``vis = max(min_visible_ratio, 1 - gain * occlusion_ratio)``
        """
        if not self.enable_occlusion_correction:
            return 1.0
        occ = min(1.0, max(0.0, float(occlusion_ratio)))
        return max(self.min_visible_ratio, 1.0 - self.occlusion_recovery_gain * occ)

    def corrected_area_px(self, pixel_area: float, occlusion_ratio: float) -> float:
        """把可见像素面积还原为整果投影面积（Amodal 修正）。"""
        area = max(0.0, float(pixel_area))
        if area <= 0.0:
            return 0.0
        return area / self.visible_ratio(occlusion_ratio)

    def area_cm2(
        self,
        pixel_area: float,
        occlusion_ratio: float = 0.0,
        layer_id: Optional[str] = None,
    ) -> float:
        """像素面积 -> 物理投影面积（cm²），含遮挡补全与分层尺度换算。"""
        corrected = self.corrected_area_px(pixel_area, occlusion_ratio)
        if corrected <= 0.0:
            return 0.0
        mm_per_pixel = self.mm_per_pixel_for(layer_id)
        return corrected * (mm_per_pixel ** 2) / self.mm2_per_cm2

    def complete_occlusion(self, record: FruitRecord) -> FruitRecord:
        """返回遮挡补全后的**新**记录（``pixel_area`` 为整果投影面积）。

        注意
        ----
        这是「计算视图」：``estimate()`` 输出的清单仍保留原始可见面积，便于审计
        与复核；本方法主要用于需要显式查看补全面积的场景。
        """
        if not self.enable_occlusion_correction:
            return replace(record)
        corrected = self.corrected_area_px(record.pixel_area, record.occlusion_ratio)
        return replace(record, pixel_area=round(float(corrected), 4))

    # ------------------------------------------------------------------ #
    # 幂律估重
    # ------------------------------------------------------------------ #
    def _raw_weight(self, area_cm2: float, ripeness_score: float) -> float:
        """未做数值裁剪的幂律点估计（供校准残差计算使用）。"""
        if area_cm2 <= 0.0:
            return 0.0
        maturity = 1.0 + self.gamma_ripeness * min(1.0, max(0.0, float(ripeness_score)))
        return float(self.alpha * (area_cm2 ** self.beta) * maturity)

    def _clamp_weight(self, value: float) -> float:
        """裁剪到配置的安全上下限。"""
        return float(min(self.max_weight_g, max(self.min_weight_g, value)))

    def relative_half_width(self, occlusion_ratio: float) -> float:
        """相对半宽 ``delta``：遮挡越严重，单果重区间越宽。"""
        occ = min(1.0, max(0.0, float(occlusion_ratio)))
        return float(self.base_rel_uncertainty + self.occlusion_rel_uncertainty * occ)

    def estimate_one(
        self, record: FruitRecord
    ) -> Tuple[FruitRecord, WeightEstimateDetail]:
        """对单条记录估重，返回 ``(新记录, 中间量明细)``。"""
        visible_area = max(0.0, float(record.pixel_area))
        mm_per_pixel = self.mm_per_pixel_for(record.layer_id)

        if visible_area <= 0.0:
            detail = WeightEstimateDetail(
                track_id=int(record.track_id),
                layer_id=record.layer_id,
                visible_area_px=0.0,
                corrected_area_px=0.0,
                visible_ratio=1.0,
                area_cm2=0.0,
                mm_per_pixel=mm_per_pixel,
                weight_mid_g=0.0,
                weight_low_g=0.0,
                weight_high_g=0.0,
                rel_half_width=self.relative_half_width(record.occlusion_ratio),
                occlusion_corrected=False,
                zero_area=True,
            )
            return replace(record, weight_low_g=0.0, weight_high_g=0.0), detail

        vis = self.visible_ratio(record.occlusion_ratio)
        corrected_area = visible_area / vis
        area_cm2 = corrected_area * (mm_per_pixel ** 2) / self.mm2_per_cm2
        mid = self._clamp_weight(self._raw_weight(area_cm2, record.ripeness_score))
        delta = self.relative_half_width(record.occlusion_ratio)
        low = self._clamp_weight(mid * (1.0 - min(1.0, delta)))
        high = self._clamp_weight(mid * (1.0 + delta))
        if low > high:  # 双重裁剪后的数值保护
            low = high

        detail = WeightEstimateDetail(
            track_id=int(record.track_id),
            layer_id=record.layer_id,
            visible_area_px=visible_area,
            corrected_area_px=corrected_area,
            visible_ratio=vis,
            area_cm2=area_cm2,
            mm_per_pixel=mm_per_pixel,
            weight_mid_g=mid,
            weight_low_g=low,
            weight_high_g=high,
            rel_half_width=delta,
            occlusion_corrected=bool(self.enable_occlusion_correction),
            zero_area=False,
        )
        updated = replace(
            record,
            weight_low_g=round(low, 4),
            weight_high_g=round(high, 4),
        )
        return updated, detail

    def estimate(self, records: Sequence[FruitRecord]) -> List[FruitRecord]:
        """批量估重，回填 ``weight_low_g`` / ``weight_high_g``（不修改输入对象）。"""
        results: List[FruitRecord] = []
        details: List[WeightEstimateDetail] = []
        for record in records:
            updated, detail = self.estimate_one(record)
            results.append(updated)
            details.append(detail)
        self.last_details = details
        return results

    # ------------------------------------------------------------------ #
    # 小样本闭式校准（对数空间岭回归）
    # ------------------------------------------------------------------ #
    def fit_calibration(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        fit_beta: Optional[bool] = None,
        ridge_lambda: Optional[float] = None,
    ) -> Dict[str, Any]:
        """用企业实测抽检样本校准 ``alpha``（可选 ``beta``）。

        模型在**对数空间**线性化::

            log W = log(alpha) + beta * log(A_cm2) + log(1 + gamma * M)

        对 ``beta`` 施加围绕 ``beta_anchor`` 的岭正则（小样本避免过拟合），
        对 ``log(alpha)`` 无正则（仅截距），因此 10~50 颗样本即可稳定收敛。

        参数
        ----
        samples: 每个样本需含 ``true_weight_g`` 与 ``pixel_area``；
            可选 ``occlusion_ratio``、``ripeness_score``、``layer_id``。
        返回
        ----
        Dict: 校准前后的 ``alpha`` / ``beta`` 与 MAE / RMSE 对比，可直接写进报告。
        """
        use_beta = self.fit_beta_default if fit_beta is None else bool(fit_beta)
        lam = self.ridge_lambda if ridge_lambda is None else max(0.0, float(ridge_lambda))

        valid: List[Tuple[float, float, float]] = []   # (area_cm2, score, true_weight)
        skipped = 0
        for sample in samples:
            try:
                pixel_area = float(sample.get("pixel_area", 0.0) or 0.0)
                true_weight = float(sample["true_weight_g"])
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            occlusion = float(sample.get("occlusion_ratio", 0.0) or 0.0)
            score = min(1.0, max(0.0, float(sample.get("ripeness_score", 0.0) or 0.0)))
            area = self.area_cm2(pixel_area, occlusion, sample.get("layer_id"))
            if pixel_area <= 0.0 or true_weight <= 0.0 or area <= 0.0:
                skipped += 1
                continue
            valid.append((area, score, true_weight))

        report: Dict[str, Any] = {
            "n_samples": len(valid),
            "skipped": skipped,
            "alpha_before": self.alpha,
            "beta_before": self.beta,
            "alpha_after": self.alpha,
            "beta_after": self.beta,
            "fit_beta": bool(use_beta),
            "ridge_lambda": lam,
            "applied": False,
        }
        if len(valid) < self.min_samples:
            report["reason"] = (
                f"有效样本 {len(valid)} 条，少于 min_samples={self.min_samples}，未校准"
            )
            self.last_calibration = report
            return report

        xs = [math.log(area) for area, _, _ in valid]
        ys = [
            math.log(true_weight) - math.log(1.0 + self.gamma_ripeness * score)
            for _, score, true_weight in valid
        ]
        n = len(valid)
        s_x, s_y = sum(xs), sum(ys)
        s_xx = sum(x * x for x in xs)
        s_xy = sum(x * y for x, y in zip(xs, ys))

        if use_beta:
            denom = (s_xx - s_x * s_x / n) + lam
            if abs(denom) < 1e-12:
                report["reason"] = "样本面积方差过小，无法稳定求解 beta"
                self.last_calibration = report
                return report
            beta = (s_xy - s_x * s_y / n + lam * self.beta_anchor) / denom
            beta = min(3.0, max(0.5, float(beta)))
        else:
            beta = float(self.beta)
        intercept = (s_y - beta * s_x) / n
        alpha = max(1e-9, math.exp(intercept))

        before_preds = [self._raw_weight(area, score) for area, score, _ in valid]
        self.alpha = float(alpha)
        self.beta = float(beta)
        after_preds = [self._clamp_weight(self._raw_weight(area, score)) for area, score, _ in valid]
        truths = [true for _, _, true in valid]

        def _mae(preds: Sequence[float]) -> float:
            return sum(abs(p - t) for p, t in zip(preds, truths)) / n

        def _rmse(preds: Sequence[float]) -> float:
            return math.sqrt(sum((p - t) ** 2 for p, t in zip(preds, truths)) / n)

        report.update(
            {
                "alpha_after": self.alpha,
                "beta_after": self.beta,
                "mae_before": _mae(before_preds),
                "mae_after": _mae(after_preds),
                "rmse_before": _rmse(before_preds),
                "rmse_after": _rmse(after_preds),
                "applied": True,
            }
        )
        self.last_calibration = report
        return report
