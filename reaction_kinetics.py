"""固相溶解与气液传质的纯 Python 速率模型。

设计边界（与 coupled_simulation 的契约）：
  - 本模块只做"每秒多少摩尔进入液相"的数值积分，不碰 PHREEQC、不碰 UI。
  - 溶解出来的元素由 CoupledSimulation 按倍比化学式注入单元浓度，
    PHREEQC 仍然负责物种分配、pH/pe 与饱和指数计算。
  - 速率只依赖上一次收敛 RunCells 给出的 SI（以及 pH / CO2 活度），
    因此整个模型是"无状态 + 显式积分"的：CreateMappingSWIG 重建
    reaction module 不会把 KINETICS 内部摩尔数清零，也不会留下
    EQUILIBRIUM_PHASES 块无限增长的副作用。

模型分四类（依据见 substances.SOLID_KINETICS 的每条注释）：
  1. mass_transfer：高溶解度盐类，边界层传质控制
        R = kd · A · Cs · (1 - Ω)
     kd ≈ 1e-5 m/s（NaCl 实测 4e-6 ~ 2e-5），Cs = 溶解度 mol/L。
  2. calcite_pwp：碳酸钙的 Plummer-Wigley-Parkhurst 形式
        k = k1·a(H+) + k2·a(CO2) + k3·a(H2O)   [mol m-2 s-1]
        R = A · k · (1 - Ω^(2/3))
     k1/k2/k3 取自 phreeqc.dat 的 Calcite RATES（mmol cm-2 s-1 → mol m-2 s-1
     要乘 10：1e-3 mol/mmol × 1e4 cm²/m²）。
  3. tst：过渡态理论式，反应界面控制
        R = A · k0 · (1 - Ω)
     k0 缺省用 kd·Cs 换算，也可直接给实验值（石英 2e-14 mol m-2 s-1）。
  4. inert：不溶解。

气液传质（双膜理论 + 上升气泡经验 kL）：
    Δn = kL · A · (Cs - Cb) · dt
    Cs = y_i · H_i(T)        # 分压 = 摩尔分数（气泡接近常压）
    Cb = 溶解态物种 molality（SelectedOutput 的 m_CO2 / m_O2）
kL 取 5e-5 m/s：2~6 mm 气泡在 Re≈10²~10³、Sc≈500 时
Sh = 2 + 0.6 Re^0.5 Sc^(1/3) 给出 1e-4~5e-4 m/s，本模型偏保守。

精度口径（用户要求）：
  主场景（食盐、石膏、CO2/O2 气泡、酸碱消耗）目标误差 ≤ 2×；
  其余矿物（石英、方解石中性水）目标 ≤ 一个数量级。
  这些数字是工程近似，不是热力学基准；UI 不把它们标成"精确"。
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

# 速率模型名（与 substances.SOLID_KINETICS 的 model 字段一致）
RATE_MASS_TRANSFER = "mass_transfer"
RATE_CALCITE_PWP = "calcite_pwp"
RATE_TST = "tst"
RATE_INERT = "inert"

# 气液传质：25℃、1 atm 下的亨利常数，单位 mol/L/atm。
# 由 phreeqc.dat 的相定义换算：log_k = log10(K)，K 的单位是 mol/kgw/atm。
GAS_HENRY_MOL_L_ATM: Dict[str, float] = {
    "CO2(g)": 10.0 ** -1.468,    # 0.0340
    "O2(g)": 10.0 ** -2.8983,    # 1.263e-3
}
# 只有溶解后不改变氧化态的气体才走"元素注入"路径。
# N2/CH4/H2S/H2 的溶解态需要独立 pe 才能表示，交给 PHREEQC 的
# GAS_PHASE 平衡路径（见 CoupledSimulation.place_gas）。
GAS_KINETIC_COMPONENTS: Tuple[str, ...] = ("CO2(g)", "O2(g)")
# 气体组分 → 溶解后注入的元素（不含水本身的 H/O 基线）
GAS_DISSOLVED_ELEMENTS: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "CO2(g)": (("C", 1.0), ("O", 2.0)),
    "O2(g)": (("O", 2.0),),
}
# 气体组分 → SelectedOutput 里的溶解态物种名（用于读 Cb）
GAS_DISSOLVED_SPECIES: Dict[str, str] = {
    "CO2(g)": "CO2",
    "O2(g)": "O2",
}
# 上升气泡的经验液侧传质系数（m/s）。偏保守，宁慢勿快。
GAS_KL_M_S: float = 5.0e-5

# ── 析出/成核 ──
# 均相成核阈值：SI 超过它才在没有晶种的单元里生成新固相。
# SI=0.5 对应 Ω≈3.2，避开"刚好饱和"的数值抖动；已有晶种的生长不设阈值
# （SI>0 就会长），因为晶种表面没有成核势垒。
NUCLEATION_SI_THRESHOLD: float = 0.5
# 成核后的等效反应面积（m² / L 水）。真实均相成核会瞬间产生大量微晶，
# 比表面积极大；这里用一个工程等效值，让过饱和在几十秒化学时间内可见。
# 它不是机理性成核速率，UI/日志不得把它标成"精确"。
NUCLEATION_AREA_M2_PER_L: float = 1.0

# 溶解/析出速率的活化能温度修正（缺口修复）。dissolution_rate /
# precipitation_rate 里的 kd、Cs、表面 k 默认都是 25 ℃ 常数；物质登记
# arrhenius_ea_j_mol>0 后，速率按
#     f(T) = exp(-Ea/R · (1/T - 1/298.15))
# 相对 25 ℃ 缩放：f(25 ℃)=1，升温加快、降温减慢。Ea=0（默认）时 f≡1，
# 与旧行为逐位相同，可逐物质渐进开启。calcite_pwp 的 k 已自带 k(TK) 温度
# 项，其 Ea 应保持 0，避免与 PWP 温度项重复计算。
R_GAS_J_MOL_K: float = 8.314462618


def arrhenius_temperature_factor(
    temperature_c: float,
    activation_j_mol: float,
    reference_c: float = 25.0,
) -> float:
    """相对 reference_c 的速率温度倍率；活化能为 0（或非法）时恒返回 1.0。"""
    ea = float(activation_j_mol)
    if not math.isfinite(ea) or ea == 0.0:
        return 1.0
    tk = float(temperature_c) + 273.15
    tref = float(reference_c) + 273.15
    if tk <= 0.0 or tref <= 0.0:
        return 1.0
    factor = math.exp(-ea / R_GAS_J_MOL_K * (1.0 / tk - 1.0 / tref))
    return factor if math.isfinite(factor) else 1.0


@dataclass
class GrainState:
    """一个化学单元里某种固体的"等效球群"状态。

    同一单元里的颗粒被折算成 N 个同半径球：面积 A = A0·(m/m0)^(2/3)。
    这是 shrinking-sphere（收缩球）近似，对球形/近球形颗粒在
    0.2 < m/m0 < 1 区间内与逐颗粒积分相差 < 10%。
    """

    moles: float
    initial_moles: float
    initial_area_m2: float
    initial_radius_m: float

    @property
    def fraction(self) -> float:
        if self.initial_moles <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self.moles / self.initial_moles))

    def area_m2(self) -> float:
        if self.moles <= 0.0 or self.initial_moles <= 0.0:
            return 0.0
        return self.initial_area_m2 * (self.moles / self.initial_moles) ** (2.0 / 3.0)


def grain_state_from_moles(
    moles: float,
    molar_mass_g: float,
    density_kg_m3: float,
    n_grains: int,
) -> GrainState:
    """由总摩尔数与颗粒数反推初始半径/比表面。

    Args:
        moles: 总摩尔数（mol）
        molar_mass_g: 摩尔质量 g/mol
        density_kg_m3: 颗粒密度 kg/m³
        n_grains: 该单元里的颗粒个数（GUI 投放的静止颗粒数）
    """
    moles = float(moles)
    molar_mass_g = float(molar_mass_g)
    density_kg_m3 = float(density_kg_m3)
    n_grains = max(1, int(n_grains))
    if not math.isfinite(moles) or moles < 0.0:
        raise ValueError(f"固相摩尔数非法: {moles!r}")
    if not math.isfinite(molar_mass_g) or molar_mass_g <= 0.0:
        raise ValueError(f"摩尔质量非法: {molar_mass_g!r}")
    if not math.isfinite(density_kg_m3) or density_kg_m3 <= 0.0:
        raise ValueError(f"密度非法: {density_kg_m3!r}")
    if moles == 0.0:
        return GrainState(0.0, 0.0, 0.0, 0.0)

    mass_kg = moles * molar_mass_g / 1000.0
    volume_m3 = mass_kg / density_kg_m3
    volume_per_grain = volume_m3 / float(n_grains)
    radius = (3.0 * volume_per_grain / (4.0 * math.pi)) ** (1.0 / 3.0)
    area = float(n_grains) * 4.0 * math.pi * radius * radius
    return GrainState(moles, moles, area, radius)


def add_grains(
    state: Optional[GrainState],
    added_moles: float,
    molar_mass_g: float,
    density_kg_m3: float,
    n_new_grains: int,
) -> GrainState:
    """向已有库存追加一批新颗粒，合并成一个等效球群。"""
    added_moles = float(added_moles)
    if added_moles <= 0.0:
        return state if state is not None else GrainState(0.0, 0.0, 0.0, 0.0)
    new_state = grain_state_from_moles(
        added_moles, molar_mass_g, density_kg_m3, n_new_grains)
    if state is None or state.moles <= 0.0:
        return new_state
    m0 = state.initial_moles + new_state.initial_moles
    a0 = state.initial_area_m2 + new_state.initial_area_m2
    # 等效半径只用于日志/诊断，按面积加权平均即可，不参与动力学。
    radius = (
        (state.initial_radius_m * state.initial_area_m2
         + new_state.initial_radius_m * new_state.initial_area_m2) / a0
        if a0 > 0.0 else 0.0
    )
    return GrainState(
        moles=state.moles + new_state.moles,
        initial_moles=m0,
        initial_area_m2=a0,
        initial_radius_m=radius,
    )


def _omega(si: Optional[float]) -> float:
    """由饱和指数 SI 得到 Ω = IAP/K。

    SI 缺失（尚未跑过一次收敛的 RunCells）时按 Ω=0 处理，即"纯水、
    远未饱和"，这是保守的起始条件；一旦有 SI，速率会被正确刹住。
    """
    if si is None:
        return 0.0
    try:
        value = float(si)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    # SI < -30 时 Ω < 1e-30，数值上就是 0；SI > 6 已经是强过饱和。
    value = max(-30.0, min(6.0, value))
    return 10.0 ** value


def calcite_pwp_k(
    ph: float = 7.0,
    co2_molality: float = 0.0,
    temperature_c: float = 25.0,
) -> float:
    """phreeqc.dat 中 Calcite RATES 的速率常数，mol m-2 s-1。

    原始表达式（数据库 RATES）：
        k1 = 10^(0.198-444/TK)
        k2 = 10^(2.84-2177/TK)
        k3 = 10^(-5.86-317/TK)
        rate = area*(k1*ACT("H+") + k2*ACT("CO2") + k3*ACT("H2O"))
    单位 mmol cm-2 s-1；换算到 mol m-2 s-1 乘 10。
    低离子强度下用 molality 代替活度，误差 < 2×。
    """
    tk = float(temperature_c) + 273.15
    if tk <= 0.0:
        raise ValueError(f"温度非法: {temperature_c!r} ℃")
    k1 = 10.0 ** (0.198 - 444.0 / tk) * 10.0
    k2 = 10.0 ** (2.84 - 2177.0 / tk) * 10.0
    k3 = 10.0 ** (-5.86 - 317.0 / tk) * 10.0
    h_molality = 10.0 ** (-max(-2.0, min(16.0, float(ph))))
    co2 = max(0.0, float(co2_molality))
    # H2O 活度按 1.0 处理：稀溶液误差 < 2%。
    return k1 * h_molality + k2 * co2 + k3


def dissolution_rate(
    area_m2: float,
    model: str,
    *,
    si: Optional[float] = None,
    ph: float = 7.0,
    co2_molality: float = 0.0,
    kd_m_s: float = 0.0,
    solubility_mol_l: float = 0.0,
    rate_constant_mol_m2_s: float = 0.0,
    temperature_c: float = 25.0,
    arrhenius_ea_j_mol: float = 0.0,
) -> float:
    """返回该等效球群当前的溶解速率（mol/s，只溶解不沉淀）。

    temperature_c 只进 calcite_pwp 的 k(TK)；其余模型的速率常数默认 25 ℃
    常数，靠 arrhenius_ea_j_mol>0 时的温度倍率随温度缩放（=0 时完全不变）。
    """
    area = float(area_m2)
    if not math.isfinite(area) or area <= 0.0:
        return 0.0
    omega = _omega(si)
    model = str(model)

    if model == RATE_INERT:
        return 0.0

    # Ea=0（默认）时 factor≡1；PWP 的温度已含在 k(TK) 内，保持 Ea=0 不叠加。
    factor = arrhenius_temperature_factor(temperature_c, arrhenius_ea_j_mol)

    if model == RATE_MASS_TRANSFER:
        cs = max(0.0, float(solubility_mol_l)) * 1000.0  # mol/L -> mol/m³
        kd = max(0.0, float(kd_m_s))
        driving = max(0.0, 1.0 - omega)
        # kd 的单位 m/s 乘 mol/m³ 得 mol m-2 s-1
        return area * kd * cs * driving * factor

    if model == RATE_CALCITE_PWP:
        k = calcite_pwp_k(ph, co2_molality, temperature_c)
        driving = 1.0 - omega ** (2.0 / 3.0)
        return area * max(0.0, k * max(0.0, driving)) * factor

    if model == RATE_TST:
        k = max(0.0, float(rate_constant_mol_m2_s))
        if k <= 0.0:
            cs = max(0.0, float(solubility_mol_l)) * 1000.0
            k = max(0.0, float(kd_m_s)) * cs
        driving = max(0.0, 1.0 - omega)
        return area * k * driving * factor

    raise ValueError(f"未知溶解速率模型: {model!r}")


def integrate_dissolution(
    state: GrainState,
    dt: float,
    model: str,
    *,
    si: Optional[float] = None,
    ph: float = 7.0,
    co2_molality: float = 0.0,
    kd_m_s: float = 0.0,
    solubility_mol_l: float = 0.0,
    rate_constant_mol_m2_s: float = 0.0,
    temperature_c: float = 25.0,
    arrhenius_ea_j_mol: float = 0.0,
    max_substeps: int = 16,
) -> float:
    """在 dt 内显式积分溶解量，返回实际溶解的摩尔数（不会超过库存）。

    面积随剩余量缩小，所以快溶解时必须细分：先把首步速率估出来，
    如果一步就吃掉超过 10% 的库存，就把子步数加到 16（上限）。
    """
    if state is None or state.moles <= 0.0:
        return 0.0
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0

    kwargs = dict(
        si=si, ph=ph, co2_molality=co2_molality, kd_m_s=kd_m_s,
        solubility_mol_l=solubility_mol_l,
        rate_constant_mol_m2_s=rate_constant_mol_m2_s,
        temperature_c=temperature_c,
        arrhenius_ea_j_mol=arrhenius_ea_j_mol,
    )
    rate0 = dissolution_rate(state.area_m2(), model, **kwargs)
    if rate0 <= 0.0:
        return 0.0
    substeps = max(1, int(max_substeps))
    if rate0 * dt > 0.10 * state.moles:
        substeps = max(substeps, 16)
    sub_dt = dt / float(substeps)

    total = 0.0
    for _ in range(substeps):
        rate = dissolution_rate(state.area_m2(), model, **kwargs)
        if rate <= 0.0:
            break
        dm = min(state.moles, rate * sub_dt)
        state.moles -= dm
        total += dm
        if state.moles <= 1e-18:
            state.moles = 0.0
            break
    return total


def precipitation_rate(
    area_m2: float,
    model: str,
    *,
    si: Optional[float] = None,
    ph: float = 7.0,
    co2_molality: float = 0.0,
    kd_m_s: float = 0.0,
    solubility_mol_l: float = 0.0,
    rate_constant_mol_m2_s: float = 0.0,
    temperature_c: float = 25.0,
    arrhenius_ea_j_mol: float = 0.0,
) -> float:
    """返回该等效球群当前的析出速率（mol/s，只沉淀不溶解）。

    与 dissolution_rate 共用同一套速率常数与温度倍率，只把驱动力换成过饱和
    方向：
      mass_transfer: kd·A·Cs·(Ω-1)
      calcite_pwp:   A·k·(Ω^(2/3)-1)
      tst:           A·k·(Ω-1)
    Ω<=1 时返回 0；inert 永不析出。
    """
    area = float(area_m2)
    if not math.isfinite(area) or area <= 0.0:
        return 0.0
    omega = _omega(si)
    if omega <= 1.0:
        return 0.0
    model = str(model)

    if model == RATE_INERT:
        return 0.0

    factor = arrhenius_temperature_factor(temperature_c, arrhenius_ea_j_mol)

    if model == RATE_MASS_TRANSFER:
        cs = max(0.0, float(solubility_mol_l)) * 1000.0
        kd = max(0.0, float(kd_m_s))
        return area * kd * cs * (omega - 1.0) * factor

    if model == RATE_CALCITE_PWP:
        k = calcite_pwp_k(ph, co2_molality, temperature_c)
        return area * max(0.0, k * (omega ** (2.0 / 3.0) - 1.0)) * factor

    if model == RATE_TST:
        k = max(0.0, float(rate_constant_mol_m2_s))
        if k <= 0.0:
            cs = max(0.0, float(solubility_mol_l)) * 1000.0
            k = max(0.0, float(kd_m_s)) * cs
        return area * k * (omega - 1.0) * factor

    raise ValueError(f"未知析出速率模型: {model!r}")


def integrate_precipitation(
    state: GrainState,
    dt: float,
    model: str,
    *,
    si: Optional[float] = None,
    ph: float = 7.0,
    co2_molality: float = 0.0,
    kd_m_s: float = 0.0,
    solubility_mol_l: float = 0.0,
    rate_constant_mol_m2_s: float = 0.0,
    temperature_c: float = 25.0,
    arrhenius_ea_j_mol: float = 0.0,
    max_substeps: int = 16,
    max_moles: Optional[float] = None,
    fixed_area_m2: Optional[float] = None,
) -> float:
    """在 dt 内显式积分析出量，返回实际析出的摩尔数。

    max_moles 是调用方按"本单元可用溶解元素"算出的硬上限，防止把
    浓度压成负数；None 表示不设上限（仅用于单元测试）。
    析出会让晶粒长大，面积按 (m/m0)^(2/3) 增加。
    fixed_area_m2 非 None 时固定用该面积（均相成核首步）：新晶核的
    initial_moles 是极小种子，按 (m/m0)^(2/3) 计算会在首步指数爆炸。
    """
    if state is None:
        return 0.0
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0
    limit = float("inf") if max_moles is None else max(0.0, float(max_moles))
    if limit <= 0.0:
        return 0.0

    kwargs = dict(
        si=si, ph=ph, co2_molality=co2_molality, kd_m_s=kd_m_s,
        solubility_mol_l=solubility_mol_l,
        rate_constant_mol_m2_s=rate_constant_mol_m2_s,
        temperature_c=temperature_c,
        arrhenius_ea_j_mol=arrhenius_ea_j_mol,
    )
    fixed_area = (
        None if fixed_area_m2 is None else max(0.0, float(fixed_area_m2)))

    def _area() -> float:
        return fixed_area if fixed_area is not None else state.area_m2()

    rate0 = precipitation_rate(_area(), model, **kwargs)
    if rate0 <= 0.0:
        return 0.0
    substeps = max(1, int(max_substeps))
    if rate0 * dt > 0.10 * max(state.moles, 1e-18):
        substeps = max(substeps, 16)
    sub_dt = dt / float(substeps)

    total = 0.0
    for _ in range(substeps):
        rate = precipitation_rate(_area(), model, **kwargs)
        if rate <= 0.0:
            break
        dm = min(rate * sub_dt, limit - total)
        if dm <= 0.0:
            break
        state.moles += dm
        total += dm
        if total >= limit:
            break
    return total


def nucleation_state(
    precipitated_moles: float,
    water_liters: float,
) -> GrainState:
    """由首次成核析出量构造等效球群状态。

    initial_moles 取首批析出量：之后继续长大会让 area_m2() 按
    (m/m0)^(2/3) 增长；若后续被重新溶解到 m0 以下，面积也会正确缩小。
    """
    moles = max(0.0, float(precipitated_moles))
    area = max(0.0, float(water_liters)) * NUCLEATION_AREA_M2_PER_L
    return GrainState(
        moles=moles,
        initial_moles=moles if moles > 0.0 else 1e-18,
        initial_area_m2=area,
        initial_radius_m=0.0,
    )


def gas_liquid_transfer(
    gas_moles: float,
    total_gas_moles: float,
    *,
    kL_m_s: float = GAS_KL_M_S,
    area_m2: float,
    bulk_mol_l: float,
    henry_mol_l_atm: float,
    dt: float,
) -> float:
    """单个气体组分的液侧传质，返回 dt 内进入液相的摩尔数。

    气泡总压近似 1 atm（水深 < 1 m，偏差 < 10%），组分分压取摩尔分数。
    """
    try:
        n_i = float(gas_moles)
        n_tot = float(total_gas_moles)
        area = float(area_m2)
        c_bulk = float(bulk_mol_l)
        henry = float(henry_mol_l_atm)
        dt = float(dt)
        kL = float(kL_m_s)
    except (TypeError, ValueError):
        return 0.0
    if (not math.isfinite(n_i) or not math.isfinite(n_tot)
            or not math.isfinite(area) or not math.isfinite(c_bulk)
            or not math.isfinite(henry) or not math.isfinite(dt)
            or not math.isfinite(kL)):
        return 0.0
    if n_i <= 0.0 or n_tot <= 0.0 or area <= 0.0 or dt <= 0.0:
        return 0.0
    if kL <= 0.0 or henry <= 0.0:
        return 0.0
    y_i = max(0.0, min(1.0, n_i / n_tot))
    c_sat = y_i * henry
    driving = c_sat - max(0.0, c_bulk)
    if driving <= 0.0:
        return 0.0
    # driving 是 mol/L（与 Henry 常数、液相浓度同单位），换成 mol/m³ 后
    # kL(m/s)·A(m²)·Δc(mol/m³)·dt(s) 才是 mol；漏乘会低估 1000 倍。
    amount = kL * area * (driving * 1000.0) * dt
    return max(0.0, min(n_i, amount))