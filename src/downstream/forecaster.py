"""未来 7~14 天生长状态转移与产量预测（Step 5 实现）。

本模块是路线 A 下游第二环，只消费已完成估重的 ``FruitRecord`` 清单，
输出标准 ``DailyForecast`` 序列与空间热力分布，不接触图像。

算法要点
--------
1. **逐果物候推演（Logit–Sigmoid）**：把成熟度分数视为 Logistic 生长曲线的
   归一化状态，当前分数 ``s0`` 对应 ``logit(s0)``，以分层速率 ``k`` 逐日推进::

       s(d) = sigmoid( logit(clamp(s0, eps, 1-eps)) + k * d )
       k    = base_logistic_rate * layer_rate_multipliers[layer_id]

   ``score_epsilon`` 做平滑截断，避免 ``log(0)``。默认 ``k=0.32`` 时青果约
   7~10 天成熟、转色果约 2~4 天成熟，符合草莓物候经验；L1（高光照）更快、
   L3（低光照）更慢。

2. **首次跨阈采收（每果只计一次）**：

   * ``ripeness_score >= harvest_ripeness_thresh`` 的果实直接归入 ``day_offset=0``
     （当日可采收），不再计入后续日期；
   * 未熟果逐日推演，找到**首次**跨越采收阈值的 ``d*``，只累加到那一天；
   * 14 天内仍未成熟的不计入 0~14 天上市量（只进入 ``last_unharvested`` 统计）。

   因此恒有 ``sum(ripe_count) <= len(records)``，绝不跨天重复计数。

3. **膨大增重与损耗**：未熟果从当前状态长到采收阈值还会继续膨大::

       growth = 1 + weight_growth_gain * (s* - s0) / (1 - s0)
       W_harvest = W_mid * growth * (1 - harvest_loss_rate)

   区间同时叠加逐日扩散项 ``horizon_uncertainty_per_day * d``，预测越远越宽。

4. **空间产量热力分布**：``build_yield_heatmap`` 按 ``layer_id × zone_id`` 聚合
   当日可采收重、未来 7 天 / 14 天累计重与果数分布，直接服务赛题
   「产量预测曲线与热力分布」交付需求。

5. **在线速率校准**：``calibrate_growth_rate`` 接收连续两天的分层成熟度均值
   观测（或实测采收曲线换算值），反推并更新 ``layer_rate_multipliers``。

设计约束
--------
* 纯标准库实现（不依赖 numpy / scipy）；
* 只消费 ``FruitRecord``，不修改输入对象；
* ``DailyForecast.day_offset`` 契约上限为 14，``horizon_days`` 自动裁剪到 14。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.downstream.weight_estimator import load_downstream_config
from src.schemas import DailyForecast, FruitRecord, RipenessStage

_MAX_HORIZON = 14


def _split_forecaster_config(
    config: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """把多种传入形式拆成 ``(forecaster 段, ripeness 阈值段)``。

    支持完整流水线配置、``{"forecaster": {...}, "ripeness": {...}}`` 子配置、
    以及扁平参数三种写法。
    """
    data: Dict[str, Any] = dict(config or {})
    downstream = data.get("downstream")
    if isinstance(downstream, Mapping):
        section = dict(downstream.get("forecaster") or {})
        perception = data.get("perception")
        ripeness = dict(perception.get("ripeness") or {}) if isinstance(perception, Mapping) else {}
        return section, ripeness
    if "forecaster" in data:
        return dict(data.get("forecaster") or {}), dict(data.get("ripeness") or {})
    ripeness = dict(data.get("ripeness") or {})
    section = {k: v for k, v in data.items() if k != "ripeness"}
    return section, ripeness


def _as_float(value: Any, default: float) -> float:
    """把配置值安全转为 float（None / 非法值回退默认值）。"""
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


@dataclass(frozen=True)
class HarvestEvent:
    """单颗草莓的采收事件（预测中间量，可审计 / 可做热力聚合）。"""

    track_id: int
    layer_id: str
    zone_id: str
    harvest_day: int            # 0 = 当日可采收
    start_score: float          # 巡检当日成熟度分数
    harvest_score: float        # 采收当日成熟度分数
    growth_factor: float        # 相对当前单果重的膨大倍数（含损耗前）
    weight_mid_g: float         # 采收时点估计
    weight_low_g: float
    weight_high_g: float

    def to_dict(self) -> Dict[str, Any]:
        """导出为可 JSON 化的字典。"""
        return {
            "track_id": int(self.track_id),
            "layer_id": self.layer_id,
            "zone_id": self.zone_id,
            "harvest_day": int(self.harvest_day),
            "start_score": round(float(self.start_score), 4),
            "harvest_score": round(float(self.harvest_score), 4),
            "growth_factor": round(float(self.growth_factor), 4),
            "weight_mid_g": round(float(self.weight_mid_g), 4),
            "weight_low_g": round(float(self.weight_low_g), 4),
            "weight_high_g": round(float(self.weight_high_g), 4),
        }


# --------------------------------------------------------------------------- #
# Step 1 抽象基类（签名保持不变）
# --------------------------------------------------------------------------- #
class BaseForecaster(ABC):
    """时序产量预测器抽象基类（下游第二环）。

    职责边界
    --------
    * 以「当前成熟度 + 单果重区间」为初始状态，模拟未来逐日的生长发育与成熟转移；
    * 输出 0~14 天的 ``DailyForecast`` 序列，其中 7~14 天为业务关注窗口；
    * 产量区间由各单果重区间聚合而来，保持不确定性传递。

    接口约定
    --------
    * 只消费已回填重量的 ``FruitRecord`` 清单，不接触图像；
    * ``day_offset=0`` 表示巡检当日（可作为基线核验）。
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """保存配置副本（含 ``downstream.forecaster`` 状态转移参数）。"""
        self.config: dict = dict(config or {})

    @abstractmethod
    def predict_transition(self, record: FruitRecord, day_offset: int) -> FruitRecord:
        """预测单颗草莓在第 ``day_offset`` 天的成熟度与重量状态。"""
        raise NotImplementedError("Step 5 实现：单果生长状态转移")

    @abstractmethod
    def forecast(
        self,
        records: Sequence[FruitRecord],
        horizon_days: int = 14,
    ) -> List[DailyForecast]:
        """聚合全部果实的状态转移结果，输出逐日产量预测。"""
        raise NotImplementedError("Step 5 实现：逐日成熟数量与产量区间聚合")


# --------------------------------------------------------------------------- #
# Step 5 实现：Logistic 生长状态转移预测器
# --------------------------------------------------------------------------- #
class LogisticGrowthForecaster(BaseForecaster):
    """基于逐果 Logistic 物候推演的 0~14 天产量预测器。

    使用示例
    --------
    >>> forecaster = LogisticGrowthForecaster.from_config()
    >>> forecasts = forecaster.forecast(records)        # 15 条 DailyForecast
    >>> heatmap = forecaster.build_yield_heatmap(records)
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(config)
        section, ripeness = _split_forecaster_config(self.config)
        self.section: Dict[str, Any] = section

        # --- 三档阈值（与分支 2 共用同一套配置，避免口径漂移）---
        self.green_max = min(1.0, max(0.0, _as_float(ripeness.get("green_max"), 0.35)))
        self.turning_max = min(
            1.0, max(self.green_max, _as_float(ripeness.get("turning_max"), 0.75))
        )

        # --- 预测跨度与采收判定 ---
        self.horizon_days = int(
            min(_MAX_HORIZON, max(1, _as_float(section.get("horizon_days"), 14)))
        )
        self.harvest_ripeness_thresh = min(
            1.0, max(0.0, _as_float(section.get("harvest_ripeness_thresh"), 0.75))
        )

        # --- 物候速率 ---
        self.base_logistic_rate = max(
            1e-6, _as_float(section.get("base_logistic_rate"), 0.32)
        )
        raw_multipliers = section.get("layer_rate_multipliers")
        if raw_multipliers is None:
            # 未显式配置时使用与 pipeline.yaml 一致的默认分层速率
            raw_multipliers = {"L1": 1.15, "L2": 1.00, "L3": 0.85}
        self.layer_rate_multipliers: Dict[str, float] = {
            str(key): max(1e-6, _as_float(value, 1.0))
            for key, value in dict(raw_multipliers).items()
            if value is not None
        }
        self.min_rate_multiplier = max(
            1e-6, _as_float(section.get("min_rate_multiplier"), 0.30)
        )
        self.max_rate_multiplier = max(
            self.min_rate_multiplier, _as_float(section.get("max_rate_multiplier"), 3.00)
        )
        self.score_epsilon = min(
            0.2, max(1e-6, _as_float(section.get("score_epsilon"), 0.02))
        )

        # --- 膨大增重 / 损耗 / 不确定性扩散 ---
        self.weight_growth_gain = max(
            0.0, _as_float(section.get("weight_growth_gain"), 0.45)
        )
        self.harvest_loss_rate = min(
            1.0, max(0.0, _as_float(section.get("harvest_loss_rate"), 0.03))
        )
        self.horizon_uncertainty_per_day = max(
            0.0, _as_float(section.get("horizon_uncertainty_per_day"), 0.008)
        )
        focus = section.get("focus_window") or [7, _MAX_HORIZON]
        try:
            self.focus_window: Tuple[int, int] = (
                int(focus[0]),
                int(focus[1]),
            )
        except (TypeError, ValueError, IndexError):
            self.focus_window = (7, _MAX_HORIZON)

        # --- 运行期诊断缓存 ---
        self.last_schedule: List[HarvestEvent] = []
        self.last_unharvested: List[int] = []
        self.last_unweighted: List[int] = []
        self.last_totals: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # 构造入口与基础数学
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = "configs/pipeline.yaml",
    ) -> "LogisticGrowthForecaster":
        """从全局 ``pipeline.yaml`` 构造（同时读取 downstream 与 ripeness 段）。"""
        return cls(load_downstream_config(config_path))

    def layer_multiplier(self, layer_id: Optional[str]) -> float:
        """取栽培层速率倍率，未配置的层按 1.0（基准）处理。"""
        if layer_id is not None:
            value = self.layer_rate_multipliers.get(str(layer_id))
            if value is not None:
                return float(value)
        return 1.0

    def logistic_rate(self, layer_id: Optional[str]) -> float:
        """该层的每日 Logistic 成熟速率 ``k``。"""
        return float(self.base_logistic_rate * self.layer_multiplier(layer_id))

    def _clamp_score(self, score: float) -> float:
        """平滑截断到 ``[eps, 1-eps]``，避免 Logit 发散。"""
        value = min(1.0, max(0.0, float(score)))
        return min(1.0 - self.score_epsilon, max(self.score_epsilon, value))

    def score_at(self, start_score: float, day_offset: int, layer_id: Optional[str] = None) -> float:
        """推演 ``day_offset`` 天后的成熟度分数（``day_offset=0`` 原样返回）。"""
        if day_offset <= 0:
            return min(1.0, max(0.0, float(start_score)))
        s0 = self._clamp_score(start_score)
        logit = math.log(s0 / (1.0 - s0)) + self.logistic_rate(layer_id) * int(day_offset)
        # 数值稳定的 sigmoid
        if logit >= 0:
            value = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_value = math.exp(logit)
            value = exp_value / (1.0 + exp_value)
        return min(1.0, max(0.0, float(value)))

    def stage_for_score(self, score: float) -> RipenessStage:
        """按与分支 2 一致的 0.35 / 0.75 阈值映射三档标签。"""
        if score >= self.turning_max:
            return RipenessStage.RIPE
        if score >= self.green_max:
            return RipenessStage.TURNING
        return RipenessStage.GREEN

    def days_to_harvest(self, record: FruitRecord, horizon_days: Optional[int] = None) -> Optional[int]:
        """返回首次跨越采收阈值的天数；``None`` 表示窗口内不会成熟。"""
        horizon = self.horizon_days if horizon_days is None else int(horizon_days)
        horizon = min(_MAX_HORIZON, max(0, horizon))
        if record.ripeness_score >= self.harvest_ripeness_thresh:
            return 0
        for day in range(1, horizon + 1):
            if self.score_at(record.ripeness_score, day, record.layer_id) >= self.harvest_ripeness_thresh:
                return day
        return None

    # ------------------------------------------------------------------ #
    # 单果状态转移
    # ------------------------------------------------------------------ #
    def _growth_factor(self, start_score: float, harvest_score: float) -> float:
        """剩余成熟增量对应的膨大倍数（未含采收损耗）。"""
        s0 = min(1.0 - 1e-6, max(0.0, float(start_score)))
        ds = max(0.0, float(harvest_score) - s0)
        return 1.0 + self.weight_growth_gain * (ds / (1.0 - s0))

    def _harvest_weights(
        self, record: FruitRecord, harvest_day: int, harvest_score: float
    ) -> Tuple[float, float, float, float]:
        """计算采收时点的 ``(mid, low, high, growth)``（含损耗与远期扩散）。"""
        if record.weight_low_g is None or record.weight_high_g is None:
            return 0.0, 0.0, 0.0, 1.0
        mid = 0.5 * (float(record.weight_low_g) + float(record.weight_high_g))
        growth = self._growth_factor(record.ripeness_score, harvest_score)
        if mid <= 0.0:
            return 0.0, 0.0, 0.0, growth
        # 相对半宽直接继承上游区间（已包含遮挡不确定性）
        delta = max(
            0.0,
            (float(record.weight_high_g) - float(record.weight_low_g)) / (2.0 * mid),
        )
        extra = self.horizon_uncertainty_per_day * max(0, int(harvest_day))
        loss = 1.0 - self.harvest_loss_rate
        mid_h = mid * growth * loss
        low_h = mid_h * max(0.0, 1.0 - delta) * max(0.0, 1.0 - extra)
        high_h = mid_h * (1.0 + delta) * (1.0 + extra)
        return float(mid_h), float(low_h), float(high_h), float(growth)

    def predict_transition(self, record: FruitRecord, day_offset: int) -> FruitRecord:
        """推演单颗草莓在 ``day_offset`` 天的成熟度、档位与重量区间。

        只做状态推演，不做采收折算（采收损耗与跨天守恒由 :meth:`forecast` 负责），
        因此可用于「假如这颗果再长 d 天会是什么状态」的假设分析。
        """
        day = int(day_offset)
        if day < 0 or day > _MAX_HORIZON:
            raise ValueError(f"day_offset 必须落在 [0, {_MAX_HORIZON}]，实际为 {day_offset!r}")
        score = self.score_at(record.ripeness_score, day, record.layer_id)
        stage = self.stage_for_score(score)
        updates: Dict[str, Any] = {
            "ripeness_score": round(score, 4),
            "ripeness_stage": stage,
        }
        if record.weight_low_g is not None and record.weight_high_g is not None:
            mid, low, high, _ = self._harvest_weights(record, day, score)
            if mid > 0.0:
                updates["weight_low_g"] = round(max(0.0, low), 4)
                updates["weight_high_g"] = round(max(low, high), 4)
        return replace(record, **updates)

    # ------------------------------------------------------------------ #
    # 采收排程与逐日聚合
    # ------------------------------------------------------------------ #
    def build_schedule(
        self,
        records: Sequence[FruitRecord],
        horizon_days: Optional[int] = None,
    ) -> List[HarvestEvent]:
        """为每颗已估重果实生成**唯一**采收事件（每颗果最多出现一次）。"""
        horizon = self.horizon_days if horizon_days is None else int(horizon_days)
        horizon = min(_MAX_HORIZON, max(0, horizon))
        events: List[HarvestEvent] = []
        unharvested: List[int] = []
        unweighted: List[int] = []

        for record in records:
            if record.weight_low_g is None or record.weight_high_g is None:
                unweighted.append(int(record.track_id))
                continue
            day = self.days_to_harvest(record, horizon)
            if day is None:
                unharvested.append(int(record.track_id))
                continue
            harvest_score = (
                float(record.ripeness_score)
                if day == 0
                else self.score_at(record.ripeness_score, day, record.layer_id)
            )
            mid, low, high, growth = self._harvest_weights(record, day, harvest_score)
            events.append(
                HarvestEvent(
                    track_id=int(record.track_id),
                    layer_id=record.layer_id,
                    zone_id=record.zone_id,
                    harvest_day=int(day),
                    start_score=float(record.ripeness_score),
                    harvest_score=float(harvest_score),
                    growth_factor=float(growth),
                    weight_mid_g=float(mid),
                    weight_low_g=float(low),
                    weight_high_g=float(high),
                )
            )

        events.sort(key=lambda item: (item.harvest_day, item.track_id))
        self.last_schedule = events
        self.last_unharvested = unharvested
        self.last_unweighted = unweighted
        return events

    def forecast(
        self,
        records: Sequence[FruitRecord],
        horizon_days: int = 14,
    ) -> List[DailyForecast]:
        """输出 ``day_offset = 0..horizon`` 的逐日产量预测（默认 15 条）。

        每颗果只按其**首次**跨越采收阈值的那一天计入一次，因此
        ``sum(ripe_count) <= len(records)`` 恒成立。
        """
        horizon = min(_MAX_HORIZON, max(0, int(horizon_days)))
        events = self.build_schedule(records, horizon)

        counts = [0] * (horizon + 1)
        lows = [0.0] * (horizon + 1)
        highs = [0.0] * (horizon + 1)
        for event in events:
            if event.harvest_day > horizon:
                continue
            counts[event.harvest_day] += 1
            lows[event.harvest_day] += event.weight_low_g
            highs[event.harvest_day] += event.weight_high_g

        forecasts = [
            DailyForecast(
                day_offset=day,
                ripe_count=int(counts[day]),
                yield_low_g=round(float(lows[day]), 4),
                yield_high_g=round(float(max(lows[day], highs[day])), 4),
            )
            for day in range(horizon + 1)
        ]

        def _sum_window(start: int, end: int) -> Dict[str, float]:
            lo = sum(e.weight_low_g for e in events if start <= e.harvest_day <= end)
            hi = sum(e.weight_high_g for e in events if start <= e.harvest_day <= end)
            return {
                "count": int(sum(1 for e in events if start <= e.harvest_day <= end)),
                "yield_low_g": round(float(lo), 4),
                "yield_high_g": round(float(max(lo, hi)), 4),
            }

        self.last_totals = {
            "today": _sum_window(0, 0),
            "next_7_days": _sum_window(1, min(7, horizon)),
            "next_14_days": _sum_window(1, min(_MAX_HORIZON, horizon)),
            "total": _sum_window(0, min(_MAX_HORIZON, horizon)),
            "horizon_days": int(horizon),
            "scheduled_fruit": len(events),
            "unharvested_fruit": len(self.last_unharvested),
            "unweighted_fruit": len(self.last_unweighted),
        }
        return forecasts

    # ------------------------------------------------------------------ #
    # 空间产量热力分布
    # ------------------------------------------------------------------ #
    def build_yield_heatmap(
        self,
        records: Sequence[FruitRecord],
        forecasts: Optional[Sequence[DailyForecast]] = None,
    ) -> Dict[str, Any]:
        """按 ``layer_id × zone_id`` 聚合产量热力矩阵。

        返回结构（全部可 JSON 化）::

            {
              "layers": ["L1", "L2", "L3"],
              "zones": ["Z01", "Z02"],
              "cells": {"L1/Z01": {...}, ...},
              "matrices": {
                  "fruit_count": [[...]],
                  "yield_today_mid_g": [[...]],
                  "yield_next7_mid_g": [[...]],
                  "yield_next14_mid_g": [[...]],
              },
              "totals": {...},
            }

        矩阵行对应 ``layers``、列对应 ``zones``，缺失组合补 0。
        """
        if forecasts is None:
            horizon = self.horizon_days
            forecasts = self.forecast(records, horizon)
        else:
            horizon = max(0, min(_MAX_HORIZON, len(forecasts) - 1))
        # 始终按「本次传入的清单」重算排程，避免误用上一次 forecast() 的缓存
        events = self.build_schedule(records, horizon)

        layers = sorted({str(r.layer_id) for r in records} | {e.layer_id for e in events})
        zones = sorted({str(r.zone_id) for r in records} | {e.zone_id for e in events})
        if not layers:
            layers = ["L1"]
        if not zones:
            zones = ["Z01"]

        def _empty_cell(layer: str, zone: str) -> Dict[str, Any]:
            return {
                "layer_id": layer,
                "zone_id": zone,
                "fruit_count": 0,
                "green_count": 0,
                "turning_count": 0,
                "ripe_count": 0,
                "harvest_today_count": 0,
                "yield_today_low_g": 0.0,
                "yield_today_high_g": 0.0,
                "yield_next7_low_g": 0.0,
                "yield_next7_high_g": 0.0,
                "yield_next14_low_g": 0.0,
                "yield_next14_high_g": 0.0,
                "yield_total_low_g": 0.0,
                "yield_total_high_g": 0.0,
            }

        cells: Dict[str, Dict[str, Any]] = {
            f"{layer}/{zone}": _empty_cell(layer, zone)
            for layer in layers
            for zone in zones
        }

        for record in records:
            key = f"{record.layer_id}/{record.zone_id}"
            cell = cells.setdefault(key, _empty_cell(str(record.layer_id), str(record.zone_id)))
            cell["fruit_count"] += 1
            if record.ripeness_stage is RipenessStage.GREEN:
                cell["green_count"] += 1
            elif record.ripeness_stage is RipenessStage.TURNING:
                cell["turning_count"] += 1
            else:
                cell["ripe_count"] += 1

        for event in events:
            key = f"{event.layer_id}/{event.zone_id}"
            cell = cells.setdefault(
                key, _empty_cell(str(event.layer_id), str(event.zone_id))
            )
            if event.harvest_day == 0:
                cell["harvest_today_count"] += 1
                cell["yield_today_low_g"] += event.weight_low_g
                cell["yield_today_high_g"] += event.weight_high_g
            if 1 <= event.harvest_day <= 7:
                cell["yield_next7_low_g"] += event.weight_low_g
                cell["yield_next7_high_g"] += event.weight_high_g
            if 1 <= event.harvest_day <= _MAX_HORIZON:
                cell["yield_next14_low_g"] += event.weight_low_g
                cell["yield_next14_high_g"] += event.weight_high_g
            cell["yield_total_low_g"] += event.weight_low_g
            cell["yield_total_high_g"] += event.weight_high_g

        # 统一四舍五入，避免浮点累加误差进入报表
        for cell in cells.values():
            for key in list(cell):
                if key.endswith("_g"):
                    cell[key] = round(float(cell[key]), 4)

        def _matrix(field: str) -> List[List[float]]:
            return [
                [float(cells[f"{layer}/{zone}"][field]) for zone in zones]
                for layer in layers
            ]

        def _mid_matrix(low_field: str, high_field: str) -> List[List[float]]:
            """产量取区间中值用于热力着色（低/高界仍保留在 cells 中）。"""
            return [
                [
                    round(
                        0.5
                        * (
                            float(cells[f"{layer}/{zone}"][low_field])
                            + float(cells[f"{layer}/{zone}"][high_field])
                        ),
                        4,
                    )
                    for zone in zones
                ]
                for layer in layers
            ]

        matrices = {
            "fruit_count": _matrix("fruit_count"),
            "yield_today_mid_g": _mid_matrix("yield_today_low_g", "yield_today_high_g"),
            "yield_next7_mid_g": _mid_matrix("yield_next7_low_g", "yield_next7_high_g"),
            "yield_next14_mid_g": _mid_matrix("yield_next14_low_g", "yield_next14_high_g"),
        }

        totals = {
            "fruit_count": int(sum(c["fruit_count"] for c in cells.values())),
            "harvest_today_count": int(sum(c["harvest_today_count"] for c in cells.values())),
            "yield_today_low_g": round(sum(c["yield_today_low_g"] for c in cells.values()), 4),
            "yield_today_high_g": round(sum(c["yield_today_high_g"] for c in cells.values()), 4),
            "yield_next7_low_g": round(sum(c["yield_next7_low_g"] for c in cells.values()), 4),
            "yield_next7_high_g": round(sum(c["yield_next7_high_g"] for c in cells.values()), 4),
            "yield_next14_low_g": round(sum(c["yield_next14_low_g"] for c in cells.values()), 4),
            "yield_next14_high_g": round(sum(c["yield_next14_high_g"] for c in cells.values()), 4),
            "yield_total_low_g": round(sum(c["yield_total_low_g"] for c in cells.values()), 4),
            "yield_total_high_g": round(sum(c["yield_total_high_g"] for c in cells.values()), 4),
        }
        totals["daily_forecast"] = [item.to_dict() for item in forecasts]

        return {
            "layers": layers,
            "zones": zones,
            "cells": cells,
            "matrices": matrices,
            "totals": totals,
            "max_yield_14d_g": max(
                (max(row) for row in matrices["yield_next14_mid_g"]), default=0.0
            ),
        }

    # ------------------------------------------------------------------ #
    # 在线速率校准
    # ------------------------------------------------------------------ #
    def calibrate_growth_rate(
        self,
        observations: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """由连续两天的分层成熟度均值反推并更新 ``layer_rate_multipliers``。

        每个观测样本结构::

            {"layer_id": "L1", "score_day0": 0.42, "score_day1": 0.58,
             "interval_days": 1}

        反推公式 ``k = (logit(s1) - logit(s0)) / interval_days``，再除以
        ``base_logistic_rate`` 得到倍率；同一层多次观测取均值，并裁剪到
        ``[min_rate_multiplier, max_rate_multiplier]`` 的安全区间。

        返回每个层的观测数、反推速率与更新后的倍率，便于记录校准日志。
        """
        per_layer: Dict[str, List[float]] = {}
        rates: Dict[str, List[float]] = {}
        skipped = 0

        for observation in observations:
            layer = str(observation.get("layer_id") or "L2")
            try:
                s0 = float(observation["score_day0"])
                s1 = float(observation["score_day1"])
                interval = max(1e-6, float(observation.get("interval_days", 1.0) or 1.0))
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            if s1 <= s0:
                skipped += 1
                continue
            logit0 = math.log(self._clamp_score(s0) / (1.0 - self._clamp_score(s0)))
            logit1 = math.log(self._clamp_score(s1) / (1.0 - self._clamp_score(s1)))
            rate = (logit1 - logit0) / interval
            multiplier = min(
                self.max_rate_multiplier,
                max(self.min_rate_multiplier, rate / self.base_logistic_rate),
            )
            per_layer.setdefault(layer, []).append(float(multiplier))
            rates.setdefault(layer, []).append(float(rate))

        updates: Dict[str, Dict[str, float]] = {}
        for layer, values in per_layer.items():
            multiplier = sum(values) / len(values)
            self.layer_rate_multipliers[layer] = float(multiplier)
            updates[layer] = {
                "observations": int(len(values)),
                "rate_per_day": round(sum(rates[layer]) / len(rates[layer]), 6),
                "multiplier": round(float(multiplier), 6),
            }

        return {
            "updates": updates,
            "observations_used": int(sum(len(v) for v in per_layer.values())),
            "skipped": int(skipped),
            "base_logistic_rate": float(self.base_logistic_rate),
        }
