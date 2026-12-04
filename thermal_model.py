"""单元级温度场：底部加热、导热、环境散热、沸腾潜热。

边界与契约：
  - 只管温度（°C）和蒸发量，不碰 PHREEQC / Taichi / UI。
  - 化学步用 cell_temperature 数组下发给 PhreeqcRM；物理层通过
    particle_temperatures() 拿到逐粒子温度做 Boussinesq 浮力。
  - 时间步长 = 物理累计 dt（毫秒级）。显式导热的稳定条件
    α·dt/dx² 在 8 cm 格、1.6 ms 下约 2e-5，远小于 0.5，无需子步。

温度上限分两档：物理温度场到 2000°C，化学步单独截在 300°C。
依据是实测——PHREEQC 合并库在 300°C、对应饱和压力下 pH/水活度/
方解石 SI 仍合理；350°C 起水的介电常数与密度拟合失效（rho 冻结在
0.7302），再高虽返回成功但数值不可信；374°C 是水的临界点，液相
化学本身已无意义。煅烧、金属燃烧、火焰色温这些高温现象由 Python
侧的热学与分解/燃烧层表达，所以物理档放开、化学档保守。
水在沸点（≤374°C，依数性略升）被潜热钉住，烧干后单元按空气/固体
热容自由升温到物理上限。
"""

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import numpy as np

# 物性（工程近似；不追求热力学基准）
WATER_CP_J_KG_K = 4180.0
SOLID_CP_J_KG_K = 800.0
WATER_CONDUCTIVITY_W_M_K = 0.60
DRY_CONDUCTIVITY_W_M_K = 0.03
AMBIENT_H_W_M2_K = 10.0
LATENT_HEAT_WATER_J_MOL = 40650.0
WATER_MOLAR_MASS_KG_MOL = 0.018015

# 空单元里的空气热容：ρ·cp·V_cell。旧版拍了一个 20 J/K/单元，
# 1000 个单元就是 20 kJ/K，等于给空烧杯加了 4.8 kg 水的热容，
# 5 kW 加热 100 s 只能升 25 K —— 与用户实测的"100 秒 20 度"一致。
AIR_DENSITY_KG_M3 = 1.2
AIR_CP_J_KG_K = 1005.0
# 烧杯玻璃壁热容：按 2 mm 厚硼硅玻璃估算，均摊到温度场所有单元。
GLASS_WALL_THICKNESS_M = 0.002
GLASS_DENSITY_KG_M3 = 2500.0
GLASS_CP_J_KG_K = 750.0

MAX_TEMPERATURE_C = 2000.0
MIN_TEMPERATURE_C = -20.0
# PHREEQC 化学步单独的温度上限：合并库 log_k(T) 只在 300°C 内实测可信
# （350°C 起水的密度/介电拟合失效），再高只能外推。物理温度场允许升到
# MAX_TEMPERATURE_C（煅烧 825°C、金属燃烧、白焰 2000°C 都在 Python 侧的
# 热学与分解/燃烧层发生，不经 PHREEQC），下发给 PhreeqcRM 时截到本值。
CHEM_MAX_TEMPERATURE_C = 300.0

# 高温段 Antoine 在 100°C 的衔接系数（见 saturation_pressure_bar）
_ANTOINE_HIGH_JOIN = (
    10.0 ** (8.07131 - 1730.63 / 333.426)
    / 10.0 ** (8.14019 - 1810.94 / 344.485)
)


def saturation_pressure_bar(t_c: float) -> float:
    """纯水饱和蒸气压（bar 绝对压），Antoine 分段式，1–374°C。"""
    t = float(t_c)
    if not math.isfinite(t):
        raise ValueError(f"温度非法: {t_c!r}")
    t = max(1.0, min(373.9, t))
    if t <= 100.0:
        # log10 P(mmHg) = 8.07131 - 1730.63/(233.426+T)
        p_mmhg = 10.0 ** (8.07131 - 1730.63 / (233.426 + t))
    else:
        # 高温段常数在 100°C 与低温段差 0.55%（764.2 vs 760 mmHg），
        # 不衔接会让 100°C 附近沸点算低 0.15 K。乘衔接系数保证连续。
        p_mmhg = (10.0 ** (8.14019 - 1810.94 / (244.485 + t))
                  * _ANTOINE_HIGH_JOIN)
    return max(1.0e-4, p_mmhg * 1.33322387415e-3)


def boiling_point_c(pressure_bar: float, a_water: float = 1.0) -> float:
    """给定总压与水的活度，返回沸腾温度（°C）。

    a_w < 1 时水蒸气分压按 a_w·P_sat 计，沸点升高（依数性）。
    例如 1 mol/kgw NaCl、1 atm：a_w≈0.983 → 约 100.9°C。
    """
    p = float(pressure_bar)
    aw = float(a_water)
    if not math.isfinite(p) or p <= 0.0:
        p = 1.0
    if not math.isfinite(aw) or aw <= 0.0:
        aw = 1.0
    aw = min(1.0, aw)
    target = p / aw
    # 纯水在 374°C 附近临界；超过就按临界温度封顶
    lo, hi = 1.0, 373.9
    if target >= saturation_pressure_bar(hi):
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if saturation_pressure_bar(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class ThermalStepResult:
    vapor_moles: np.ndarray      # (n_cells,) 本步蒸发量 mol
    boiling_cells: np.ndarray    # (n_cells,) bool
    hit_temperature_limit: bool


class ThermalField:
    """1000 单元温度场 + 底部加热器 + 导热/散热/沸腾。

    domain_size 一律是**米**：调用方负责把模拟单位（1 unit = 0.1 m）
    换算成物理尺寸。把 0.8 unit 当成 0.8 m 会让散热面积大 100 倍。
    """

    def __init__(
        self,
        n_cells_per_dim: int = 10,
        domain_size: Tuple[float, float, float] = (0.8, 1.2, 0.8),
        ambient_c: float = 25.0,
        max_temperature_c: float = MAX_TEMPERATURE_C,
    ):
        self.dim = int(n_cells_per_dim)
        self.n_cells = self.dim ** 3
        self.domain_size = np.asarray(domain_size, dtype=np.float64)
        self.cell_size = self.domain_size / float(self.dim)
        self.ambient_c = float(ambient_c)
        self.max_temperature_c = float(max_temperature_c)

        self.cell_temp = np.full(self.n_cells, self.ambient_c, dtype=np.float64)
        self.water_kg = np.zeros(self.n_cells, dtype=np.float64)
        self.solid_kg = np.zeros(self.n_cells, dtype=np.float64)
        self.evaporated_kg = np.zeros(self.n_cells, dtype=np.float64)
        self.vapor_moles = np.zeros(self.n_cells, dtype=np.float64)

        self.heater_power_w = 0.0
        self.heater_region_fraction = 1.0
        self.heater_mask = np.zeros(self.n_cells, dtype=bool)

        # 每个单元暴露给环境的面积（顶部 + 四周侧壁），用于自然对流散热。
        # 数组轴序与化学单元号一致：flat = X·dim² + Y·dim + Z，其中
        # Y 是竖直轴（物理 y），所以 axis=1 才是上下方向；底部贴加热台，
        # 不算环境散热面。
        sx, sy, sz = (float(v) for v in self.cell_size)
        top_area = sx * sz          # 法线沿竖直轴
        wall_x_area = sy * sz       # 法线沿物理 x（数组 axis=2 两端）
        wall_z_area = sx * sy       # 法线沿物理 z（数组 axis=0 两端）
        area = np.zeros(self.n_cells, dtype=np.float64)
        for z in range(self.dim):
            for y in range(self.dim):
                for x in range(self.dim):
                    c = self._index(x, y, z)
                    a = 0.0
                    if y == self.dim - 1:
                        a += top_area
                    if z == 0 or z == self.dim - 1:
                        a += wall_x_area
                    if x == 0 or x == self.dim - 1:
                        a += wall_z_area
                    area[c] = a
        self.ambient_area_m2 = area

        # 基础热容 = 单元内空气 + 玻璃壁热容均摊。按真实几何缩放：
        # 8×12×8 cm 烧杯约 0.93 J/K 空气 + 192 J/K 玻璃（每单元 0.193 J/K），
        # 而不是旧版每单元 20 J/K（整杯 20 kJ/K，相当于 4.8 kg 水）。
        cell_volume_m3 = sx * sy * sz
        self.air_capacity_j_k = (
            AIR_DENSITY_KG_M3 * AIR_CP_J_KG_K * cell_volume_m3)
        # 玻璃壁是"整只烧杯"的六面，不能拿单个单元的 face 面积来算：
        # 0.8×1.2×0.8 单位 = 8×12×8 cm 的实际壁面积 0.0512 m²，
        # 2 mm 硼硅玻璃约 0.256 kg → 192 J/K；旧写法只有 1.92 J/K，
        # 空烧杯几乎零热容，5 kW 一点火就冲到 300°C。
        dx, dy, dz = (float(v) for v in self.domain_size)
        wall_area_m2 = 2.0 * (dx * dy + dx * dz + dy * dz)
        wall_mass_kg = (
            wall_area_m2 * GLASS_WALL_THICKNESS_M * GLASS_DENSITY_KG_M3)
        self.vessel_wall_capacity_j_k = wall_mass_kg * GLASS_CP_J_KG_K
        self.base_capacity_j_k = (
            self.air_capacity_j_k
            + self.vessel_wall_capacity_j_k / float(self.n_cells))

        # 面导热面积/间距：axis 0 沿物理 z，axis 1 沿物理 y，axis 2 沿物理 x。
        self.face_area_x = sx * sy
        self.face_area_y = sx * sz
        self.face_area_z = sy * sz
        self.cell_height_x = sz
        self.cell_height_y = sy
        self.cell_height_z = sx

        self._limit_warned = False

    def _index(self, x: int, y: int, z: int) -> int:
        return (x * self.dim + y) * self.dim + z

    # ------------------------------------------------------------------
    # 加热器
    # ------------------------------------------------------------------
    def set_heater(
        self,
        power_w: float,
        region_fraction: float = 1.0,
        enabled: bool = True,
    ) -> int:
        """设置底部加热器功率与区域，返回覆盖的单元数。

        region_fraction 是底面积占比：0.25 = 居中一半边长的方块。
        区域按"居中的方形"取，和界面上"底部可选区域"的直觉一致。
        竖直轴是数组的 axis=1（见 __init__ 的轴序说明），底面 = y 0 层。
        """
        power = float(power_w)
        if not math.isfinite(power) or power < 0.0:
            raise ValueError(f"加热功率非法: {power_w!r}")
        frac = float(region_fraction)
        if not math.isfinite(frac):
            raise ValueError(f"加热区域非法: {region_fraction!r}")
        frac = min(max(frac, 1.0 / float(self.dim ** 2)), 1.0)
        self.heater_power_w = power if enabled else 0.0
        self.heater_region_fraction = frac

        side = max(1, int(round(math.sqrt(frac) * self.dim)))
        side = min(side, self.dim)
        start = (self.dim - side) // 2
        mask = np.zeros(self.n_cells, dtype=bool)
        for x in range(start, start + side):
            for z in range(start, start + side):
                mask[self._index(x, 0, z)] = True

        if enabled and power > 0.0:
            self.heater_mask = mask
        else:
            self.heater_mask = np.zeros(self.n_cells, dtype=bool)
        return int(np.count_nonzero(self.heater_mask))

    # ------------------------------------------------------------------
    # 温度推进
    # ------------------------------------------------------------------
    def step(
        self,
        dt: float,
        water_kg: Optional[np.ndarray] = None,
        solid_kg: Optional[np.ndarray] = None,
        pressure_bar: float = 1.0,
        a_water: Optional[np.ndarray] = None,
        heat_source_w: Optional[np.ndarray] = None,
    ) -> ThermalStepResult:
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return ThermalStepResult(
                np.zeros(self.n_cells), np.zeros(self.n_cells, dtype=bool), False)

        if water_kg is not None:
            w = np.asarray(water_kg, dtype=np.float64)
            if w.shape != (self.n_cells,):
                raise ValueError(f"water_kg 形状非法: {w.shape}")
            self.water_kg = np.maximum(w, 0.0)
        if solid_kg is not None:
            s = np.asarray(solid_kg, dtype=np.float64)
            if s.shape != (self.n_cells,):
                raise ValueError(f"solid_kg 形状非法: {s.shape}")
            self.solid_kg = np.maximum(s, 0.0)
        if a_water is None:
            aw = np.ones(self.n_cells, dtype=np.float64)
        else:
            aw = np.asarray(a_water, dtype=np.float64)
            if aw.shape != (self.n_cells,):
                raise ValueError(f"a_water 形状非法: {aw.shape}")
            aw = np.clip(aw, 0.01, 1.0)

        # 蒸发掉的水不再参与热容；化学层可以选择性地用同一份蒸发比例
        effective_water = np.maximum(self.water_kg - self.evaporated_kg, 0.0)
        capacity = (effective_water * WATER_CP_J_KG_K
                    + self.solid_kg * SOLID_CP_J_KG_K
                    + self.base_capacity_j_k)

        q = np.zeros(self.n_cells, dtype=np.float64)
        if self.heater_power_w > 0.0 and np.any(self.heater_mask):
            n_heat = int(np.count_nonzero(self.heater_mask))
            q[self.heater_mask] += self.heater_power_w / float(n_heat)
        if heat_source_w is not None:
            src = np.asarray(heat_source_w, dtype=np.float64)
            if src.shape != (self.n_cells,):
                raise ValueError(f"heat_source_w 形状非法: {src.shape}")
            q += src

        # 导热（6 邻域，显式；能量守恒：每对单元只算一次）
        t = self.cell_temp
        k = np.where(self.water_kg > 0.0,
                     WATER_CONDUCTIVITY_W_M_K, DRY_CONDUCTIVITY_W_M_K)
        t3 = t.reshape(self.dim, self.dim, self.dim)
        k3 = k.reshape(self.dim, self.dim, self.dim)
        q3 = q.reshape(self.dim, self.dim, self.dim)

        def _flux(axis: int, area: float, length: float) -> None:
            lo = [slice(None), slice(None), slice(None)]
            hi = [slice(None), slice(None), slice(None)]
            lo[axis] = slice(0, -1)
            hi[axis] = slice(1, None)
            lo = tuple(lo)
            hi = tuple(hi)
            k_lo = k3[lo]
            k_hi = k3[hi]
            k_face = 2.0 * k_lo * k_hi / np.maximum(k_lo + k_hi, 1e-12)
            # flux 是"从 lo 侧进入 hi 侧"的热流：T_hi > T_lo 时为正
            flux = k_face * area / length * (t3[hi] - t3[lo])
            q3[lo] += flux
            q3[hi] -= flux

        _flux(0, self.face_area_x, self.cell_height_x)
        _flux(1, self.face_area_y, self.cell_height_y)
        _flux(2, self.face_area_z, self.cell_height_z)

        # 环境散热（自然对流）
        q -= AMBIENT_H_W_M2_K * self.ambient_area_m2 * (t - self.ambient_c)

        t_new = t + q / capacity * dt

        # 沸腾：超过沸点的能量转成蒸发潜热，温度钉在沸点。
        # 只有 T > 纯水沸点的单元才需要按 a_w 精算；正常工况下绝大多数
        # 单元直接跳过，避免每步对 1000 个单元做 80 次二分。
        vapor = np.zeros(self.n_cells, dtype=np.float64)
        boiling = np.zeros(self.n_cells, dtype=bool)
        tb_min = boiling_point_c(pressure_bar, 1.0)
        candidates = np.flatnonzero(
            (effective_water > 0.0) & (t_new > tb_min))
        tb_cache = {}
        for c in candidates:
            key = round(float(aw[c]), 3)
            tb = tb_cache.get(key)
            if tb is None:
                tb = boiling_point_c(pressure_bar, float(aw[c]))
                tb_cache[key] = tb
            if t_new[c] > tb:
                excess = capacity[c] * (t_new[c] - tb)
                vapor[c] = max(0.0, excess) / LATENT_HEAT_WATER_J_MOL
                t_new[c] = tb
                boiling[c] = True

        # 上限保护（干烧/反应放热）
        hit_limit = bool(np.any(t_new > self.max_temperature_c))
        if hit_limit:
            if not self._limit_warned:
                self._limit_warned = True
            t_new = np.minimum(t_new, self.max_temperature_c)
        t_new = np.maximum(t_new, MIN_TEMPERATURE_C)
        self.cell_temp = t_new

        # 蒸发量记账：热容里扣掉，化学层可读 evaporation_fraction()
        if np.any(vapor > 0.0):
            self.vapor_moles += vapor
            self.evaporated_kg += vapor * WATER_MOLAR_MASS_KG_MOL
            self.evaporated_kg = np.minimum(self.evaporated_kg, self.water_kg)

        return ThermalStepResult(vapor, boiling, hit_limit)

    def evaporation_fraction(self) -> np.ndarray:
        """已蒸发比例（0–1）。化学层用 1-该值 缩放单元水体积。"""
        wet = self.water_kg > 0.0
        safe = np.where(wet, self.water_kg, 1.0)
        return np.where(wet, np.clip(self.evaporated_kg / safe, 0.0, 1.0), 0.0)

    def particle_temperatures(self, cell_ids: np.ndarray) -> np.ndarray:
        """按粒子所在单元返回温度（°C）。"""
        ids = np.asarray(cell_ids, dtype=np.int64)
        if ids.size == 0:
            return np.zeros(0, dtype=np.float64)
        valid = (ids >= 0) & (ids < self.n_cells)
        out = np.full(ids.shape, self.ambient_c, dtype=np.float64)
        out[valid] = self.cell_temp[ids[valid]]
        return out

    def reset(self) -> None:
        self.cell_temp.fill(self.ambient_c)
        self.water_kg.fill(0.0)
        self.solid_kg.fill(0.0)
        self.evaporated_kg.fill(0.0)
        self.vapor_moles.fill(0.0)
        self._limit_warned = False
