"""容器模型：开口/密封、0D 顶空压力、耐压极限与爆裂判定。

边界与契约：
  - 只做气体库存与压力记账，不碰 PHREEQC / Taichi / UI。
  - 压力单位一律 bar（绝压），体积 L，温度 °C，摩尔 mol。
  - 开口容器：气体直接逸出，压力恒为环境压力。
  - 密封容器：顶空 = 初始空气 + 逸入的不可凝气体；水蒸气分压按
    a_w·P_sat(T) 计（液相存在时顶空总与液相平衡，不按理想气体累加，
    否则少量蒸发就会把压力高估几个数量级）。
  - 压力超过预设耐压极限 → burst=True，由 GUI 停止仿真并提示失败。

耐压预设是教学量级（玻璃罐 1.5 bar、塑料瓶 4 bar、水热釜 20 bar），
不是容器标准；用户要精确值时应直接给 headspace_l / 极限。
"""

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional

from thermal_model import saturation_pressure_bar

R_J_MOL_K = 8.314462618
BAR_TO_PA = 1.0e5
L_TO_M3 = 1.0e-3
# n = P·V/(R·T)；P 用 bar、V 用 L 时整体乘 100（1e5 Pa/bar × 1e-3 m³/L）
_MOLES_PER_BAR_LITER = 100.0 / R_J_MOL_K

# 初始顶空空气按体积分数拆分（与 substances.air_g 同一口径）。
_AIR_N2 = 0.7896
_AIR_O2 = 0.21
_AIR_CO2 = 0.0004


def _normalize_gas_name(name: str) -> str:
    """把 "H2(g)" 之类的组分名归一成 "H2"，与燃烧模型共用同一套键。"""
    text = str(name).strip()
    if text.endswith("(g)"):
        return text[:-3].strip()
    return text


@dataclass(frozen=True)
class VesselPreset:
    key: str
    label: str
    pressure_limit_bar: float
    headspace_l: float


VESSEL_PRESETS: Dict[str, VesselPreset] = {
    "glass_jar": VesselPreset(
        "glass_jar", "密封玻璃罐", 1.5, 0.30),
    "plastic_bottle": VesselPreset(
        "plastic_bottle", "密封塑料瓶", 4.0, 1.00),
    "autoclave": VesselPreset(
        "autoclave", "水热反应釜", 20.0, 1.00),
}


class VesselModel:
    """0D 顶空压力模型 + 爆裂判定。"""

    def __init__(
        self,
        mode: str = "open",
        preset: str = "glass_jar",
        headspace_l: Optional[float] = None,
        ambient_c: float = 25.0,
        ambient_pressure_bar: float = 1.01325,
    ):
        mode = str(mode).strip().lower()
        if mode not in ("open", "closed"):
            raise ValueError(f"容器模式非法: {mode!r}（open / closed）")
        preset_key = str(preset).strip().lower()
        if preset_key not in VESSEL_PRESETS:
            raise ValueError(
                f"未知容器预设: {preset!r}；可选 {sorted(VESSEL_PRESETS)}")
        self.mode = mode
        self.is_open = mode == "open"
        self.preset = VESSEL_PRESETS[preset_key]
        if headspace_l is None:
            self.headspace_l = float(self.preset.headspace_l)
        else:
            self.headspace_l = float(headspace_l)
            if not math.isfinite(self.headspace_l) or self.headspace_l <= 0.0:
                raise ValueError(f"顶空体积非法: {headspace_l!r}")
        self.ambient_c = float(ambient_c)
        self.ambient_pressure_bar = float(ambient_pressure_bar)
        self.pressure_limit_bar = (
            float("inf") if self.is_open
            else float(self.preset.pressure_limit_bar))

        # 初始顶空空气：让 25°C 下"干空气 + 饱和水蒸气"正好等于环境压力。
        # 按 N2/O2/CO2 拆分（而不是一个 "air" 键），燃烧模型才能取用氧气。
        self.dry_gas_moles: Dict[str, float] = {}
        if not self.is_open:
            p_air = max(
                0.0,
                self.ambient_pressure_bar
                - saturation_pressure_bar(self.ambient_c))
            n_air = self._moles_for_pressure(p_air, self.ambient_c)
            self.dry_gas_moles["N2"] = n_air * _AIR_N2
            self.dry_gas_moles["O2"] = n_air * _AIR_O2
            self.dry_gas_moles["CO2"] = n_air * _AIR_CO2
        self.vapor_moles_total = 0.0
        self.vented_gas_moles = 0.0
        self.vented_vapor_moles = 0.0
        # 开口容器按物种记的排气量（mol，名字去掉 "(g)"）。元素守恒审计把它
        # 当作"离开烧杯"的输出；只记总量会让 C/N/S/Cl 的去向对不上账。
        self.vented_gas_by_species: Dict[str, float] = {}
        self.last_pressure_bar = self.ambient_pressure_bar
        self.peak_pressure_bar = self.ambient_pressure_bar
        self.last_temperature_c = self.ambient_c
        self.burst = False
        self.burst_pressure_bar: Optional[float] = None
        self.burst_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # 气体库存
    # ------------------------------------------------------------------
    def _moles_for_pressure(self, pressure_bar: float, temperature_c: float) -> float:
        tk = max(1.0, float(temperature_c) + 273.15)
        return (float(pressure_bar) * self.headspace_l
                * _MOLES_PER_BAR_LITER / tk)

    @property
    def dry_gas_moles_total(self) -> float:
        return float(sum(self.dry_gas_moles.values()))

    def gas_composition(self) -> Dict[str, float]:
        """顶空不可凝气体的组成快照（归一化名，mol）。"""
        return {str(name): float(moles)
                for name, moles in self.dry_gas_moles.items() if moles > 0.0}

    def add_gas(self, components: Mapping[str, float]) -> float:
        """登记逸入顶空的气体（mol），返回实际进入顶空的量。

        开口容器直接排到环境，返回 0；密封容器累加为不可凝气体。
        组分名统一去掉 "(g)" 后缀，燃烧模型与氧气库存共用同一套键。
        """
        total = 0.0
        for raw_name, raw_moles in (components or {}).items():
            name = _normalize_gas_name(raw_name)
            amount = float(raw_moles)
            if not math.isfinite(amount) or amount <= 0.0:
                continue
            total += amount
            if not self.is_open:
                self.dry_gas_moles[name] = (
                    self.dry_gas_moles.get(name, 0.0) + amount)
            else:
                self.vented_gas_by_species[name] = (
                    self.vented_gas_by_species.get(name, 0.0) + amount)
        if self.is_open:
            self.vented_gas_moles += total
        return 0.0 if self.is_open else total

    def available_oxygen_moles(self) -> float:
        """可用于燃烧的顶空氧气（mol）；开口容器视为无限空气。"""
        if self.is_open:
            return float("inf")
        return max(0.0, float(self.dry_gas_moles.get("O2", 0.0)))

    def consume_oxygen(self, moles: float) -> float:
        """燃烧耗氧；返回实际消耗量。开口容器不记账（空气无限）。"""
        amount = float(moles)
        if not math.isfinite(amount) or amount <= 0.0:
            return 0.0
        if self.is_open:
            return amount
        have = max(0.0, float(self.dry_gas_moles.get("O2", 0.0)))
        taken = min(have, amount)
        left = have - taken
        if left <= 1.0e-15:
            self.dry_gas_moles.pop("O2", None)
        else:
            self.dry_gas_moles["O2"] = left
        return taken

    def consume_gas(self, name: str, moles: float) -> float:
        """从顶空移除已烧掉的可燃气体（mol），返回实际移除量。"""
        key = _normalize_gas_name(name)
        amount = float(moles)
        if not math.isfinite(amount) or amount <= 0.0:
            return 0.0
        have = max(0.0, float(self.dry_gas_moles.get(key, 0.0)))
        taken = min(have, amount)
        left = have - taken
        if left <= 1.0e-15:
            self.dry_gas_moles.pop(key, None)
        else:
            self.dry_gas_moles[key] = left
        return taken

    def add_vapor(self, moles: float) -> None:
        """登记蒸发/沸腾产生的水蒸气。水蒸气分压由饱和蒸气压控制，
        这里只做总量记账（开口排出 / 密封留在顶空）。"""
        amount = float(moles)
        if not math.isfinite(amount) or amount <= 0.0:
            return
        if self.is_open:
            self.vented_vapor_moles += amount
        else:
            self.vapor_moles_total += amount

    # ------------------------------------------------------------------
    # 压力
    # ------------------------------------------------------------------
    def pressure_bar(self, temperature_c: float, a_water: float = 1.0) -> float:
        """当前顶空总压（bar 绝压）。

        开口 = 环境压力。密封 = 不可凝气体分压（理想气体）+ 水蒸气
        分压（a_w·P_sat(T)，液相存在时按饱和值，不按蒸发量累加）。
        """
        if self.is_open:
            return self.ambient_pressure_bar
        tk = max(1.0, float(temperature_c) + 273.15)
        n_dry = self.dry_gas_moles_total
        p_dry = (n_dry * R_J_MOL_K * tk
                 / (self.headspace_l * L_TO_M3) / BAR_TO_PA)
        aw = float(a_water)
        if not math.isfinite(aw) or aw <= 0.0:
            aw = 1.0
        p_vapor = min(1.0, aw) * saturation_pressure_bar(temperature_c)
        return max(0.0, p_dry) + p_vapor

    def update(
        self,
        temperature_c: float,
        a_water: float = 1.0,
    ) -> float:
        """按当前温度/水活度更新压力，返回总压；超限时置 burst。"""
        temp = float(temperature_c)
        if not math.isfinite(temp):
            temp = self.ambient_c
        self.last_temperature_c = temp
        pressure = self.pressure_bar(temp, a_water)
        self.last_pressure_bar = pressure
        if pressure > self.peak_pressure_bar:
            self.peak_pressure_bar = pressure
        if not self.is_open and pressure > self.pressure_limit_bar and not self.burst:
            self.burst = True
            self.burst_pressure_bar = pressure
            self.burst_reason = (
                f"容器超压：{pressure:.2f} bar 超过"
                f"{self.preset.label}耐压极限 {self.pressure_limit_bar:.2f} bar")
        return pressure

    def reset(self) -> None:
        self.dry_gas_moles = {}
        if not self.is_open:
            p_air = max(
                0.0,
                self.ambient_pressure_bar
                - saturation_pressure_bar(self.ambient_c))
            n_air = self._moles_for_pressure(p_air, self.ambient_c)
            self.dry_gas_moles["N2"] = n_air * _AIR_N2
            self.dry_gas_moles["O2"] = n_air * _AIR_O2
            self.dry_gas_moles["CO2"] = n_air * _AIR_CO2
        self.vapor_moles_total = 0.0
        self.vented_gas_moles = 0.0
        self.vented_vapor_moles = 0.0
        self.vented_gas_by_species = {}
        self.last_pressure_bar = self.ambient_pressure_bar
        self.peak_pressure_bar = self.ambient_pressure_bar
        self.last_temperature_c = self.ambient_c
        self.burst = False
        self.burst_pressure_bar = None
        self.burst_reason = None
