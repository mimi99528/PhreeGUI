"""相变模型：固相热分解、双氧水催化分解、溶解气体析出、挥发组分逸出。

纯 Python，不依赖 PHREEQC / Taichi / UI；coupled_simulation 负责把结果写进
固相/气相库存与顶空。所有速率都是教学尺度的工程近似，不是热力学精确值：

  - 固相分解：一级 Arrhenius，速率 ∝ 剩余摩尔数；湿单元与干单元走不同产物。
  - H2O2：一级分解，KMnO4 / MnO2 / 溶解 MnO4- 按浓度提高表观速率常数。
  - CO2 析出：亨利定律 + 温度依赖 + 氯盐盐析；超过顶空压力才成泡。
  - 挥发：HCl 用经验分压曲线，乙醇/醋酸用 Antoine 蒸气压 + Raoult 定律。
"""

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple

R_J_MOL_K = 8.314462618
WATER_MOLALITY = 55.508

# ==================== 固相热分解 ====================


@dataclass(frozen=True)
class DecompositionProducts:
    gas: Tuple[Tuple[str, float], ...] = ()
    solids: Tuple[Tuple[str, float], ...] = ()
    residue: Tuple[Tuple[str, float], ...] = ()
    solution_elements: Tuple[Tuple[str, float], ...] = ()
    vapor_mol: float = 0.0


@dataclass(frozen=True)
class SolidDecomposition:
    key: str
    label: str
    activation_j_mol: float
    pre_exponential_s: float
    wet: DecompositionProducts
    dry: DecompositionProducts
    heat_j_mol: float = 0.0

    def rate_constant_s(self, temp_c: float) -> float:
        tk = max(1.0, float(temp_c) + 273.15)
        exponent = -float(self.activation_j_mol) / (R_J_MOL_K * tk)
        return float(self.pre_exponential_s) * math.exp(exponent)


DECOMPOSITIONS: Dict[str, SolidDecomposition] = {
    "kmno4_s": SolidDecomposition(
        key="kmno4_s",
        label="高锰酸钾",
        activation_j_mol=120_000.0,
        pre_exponential_s=2.0e12,
        wet=DecompositionProducts(
            gas=(("O2(g)", 0.75),),
            solids=(("Pyrolusite", 1.0),),
            # 4 KMnO4 + 2 H2O -> 4 MnO2 + 4 KOH + 3 O2；KOH 按 K/O/H 1:1:1 注入
            solution_elements=(("K", 1.0), ("O", 1.0), ("H", 1.0)),
        ),
        dry=DecompositionProducts(
            gas=(("O2(g)", 0.5),),
            solids=(("Pyrolusite", 0.5),),
            residue=(("K2MnO4", 0.5),),
        ),
        # 分解热 J/mol（>0 放热，coupled_simulation 会按 decomposed*heat/dt 给单元加热）。
        # 放热方向有把握：KMnO4 是强氧化剂，热分解自加速、DSC 呈放热峰（安全资料一致）。
        # 但**每摩尔数值是工程估算**，不是精确 ΔHf：Hess 路线需要的 ΔHf°[K2MnO4(s)]
        # 各手册缺且不统一，网上唯一给出数值的 DSC 来源（2026 "白皮书"）可信度低，
        # 按 ΔHf° 严格算反而接近微吸热。故此处只取"放热、量级 ~1e2 kJ/mol"的保守值，
        # UI/日志不得标成"精确"。
        heat_j_mol=80_000.0,
    ),
    "nahco3_s": SolidDecomposition(
        key="nahco3_s",
        label="碳酸氢钠",
        activation_j_mol=110_000.0,
        pre_exponential_s=2.0e10,
        wet=DecompositionProducts(
            gas=(("CO2(g)", 0.5),),
            residue=(("Na2CO3", 0.5),),
            vapor_mol=0.5,
        ),
        dry=DecompositionProducts(
            gas=(("CO2(g)", 0.5),),
            residue=(("Na2CO3", 0.5),),
            vapor_mol=0.5,
        ),
        # 分解热 J/mol（<0 吸热）。小苏打分解是明确吸热。
        # 由标准生成焓做 Hess 计算：NaHCO3(s)→0.5 Na2CO3(s)+0.5 CO2(g)+0.5 H2O(g)，
        # ΔHf°：NaHCO3 −950.8、Na2CO3 −1130.7、CO2 −393.5、H2O(g) −241.8 kJ/mol
        # （CRC/Pearson/Lumen 多源一致）。整反应 2 mol 时 ΔH=+135.6 kJ → 每 mol +67.8 kJ。
        # 取**水汽**分支与 vapor_mol=0.5 一致（若按 H2O(l) 则每 mol +45.8 kJ）。
        heat_j_mol=-67_800.0,
    ),
}

RESIDUE_MOLAR_MASS_G: Dict[str, float] = {
    "K2MnO4": 197.13,
    "Na2CO3": 105.99,
}


def decomposition_for(key: str) -> Optional[SolidDecomposition]:
    return DECOMPOSITIONS.get(str(key))


def decomposed_moles(
    spec: SolidDecomposition,
    moles: float,
    temp_c: float,
    dt: float,
) -> float:
    moles = float(moles)
    dt = float(dt)
    if moles <= 0.0 or dt <= 0.0:
        return 0.0
    k = spec.rate_constant_s(temp_c)
    if not math.isfinite(k) or k <= 0.0:
        return 0.0
    fraction = -math.expm1(-k * dt)
    return max(0.0, min(moles, moles * fraction))


# ==================== H2O2 分解 / 催化 ====================

H2O2_ACTIVATION_J_MOL = 80_000.0
H2O2_PRE_EXPONENTIAL_S = 9.7e7
H2O2_O2_PER_MOL = 0.5
H2O2_HEAT_J_MOL = 98_200.0
H2O2_MAX_RATE_S = 8.0
# 单位：L mol-1 s-1。表观一级速率常数 = 本征 k(T) + Σ  potency × c_catalyst。
H2O2_CATALYST_POTENCY: Dict[str, float] = {
    "KMnO4": 12.0,
    "Pyrolusite": 40.0,
    "MnO4-": 12.0,
}


def h2o2_rate_constant_s(
    temp_c: float,
    catalyst_mol_l: Optional[Mapping[str, float]] = None,
) -> float:
    tk = max(1.0, float(temp_c) + 273.15)
    k = H2O2_PRE_EXPONENTIAL_S * math.exp(
        -H2O2_ACTIVATION_J_MOL / (R_J_MOL_K * tk))
    if catalyst_mol_l:
        for name, concentration in catalyst_mol_l.items():
            potency = H2O2_CATALYST_POTENCY.get(str(name), 0.0)
            if potency <= 0.0:
                continue
            k += potency * max(0.0, float(concentration))
    return max(0.0, min(H2O2_MAX_RATE_S, k))


def h2o2_decomposed_moles(
    moles: float,
    temp_c: float,
    catalyst_mol_l: Optional[Mapping[str, float]],
    dt: float,
) -> float:
    moles = float(moles)
    dt = float(dt)
    if moles <= 0.0 or dt <= 0.0:
        return 0.0
    k = h2o2_rate_constant_s(temp_c, catalyst_mol_l)
    fraction = -math.expm1(-k * dt)
    return max(0.0, min(moles, moles * fraction))


# ==================== 溶解气体析出 ====================

HENRY_298_MOL_L_ATM: Dict[str, float] = {
    "CO2(g)": 10.0 ** -1.468,
    "O2(g)": 10.0 ** -2.8983,
}
# H(T) = H298 · exp(A·(1/T - 1/298.15))；A>0 表示升温后溶解度下降。
HENRY_TEMPERATURE_A_K: Dict[str, float] = {
    "CO2(g)": 2400.0,
    "O2(g)": 1440.0,
}
# 氯盐盐析：log10(H_eff/H) = -k·m_Cl。浓盐酸里 CO2 溶解度显著下降。
CO2_SALINITY_HENRY_COEFF = 0.08
# 开口容器按大气 CO2 分压（约 400 ppm）计；密封容器用顶空实际分压。
ATMOSPHERIC_CO2_PARTIAL_BAR = 4.0e-4


def henry_mol_l_atm(
    gas_name: str,
    temp_c: float,
    salinity_mol_l: float = 0.0,
) -> float:
    name = str(gas_name)
    base = HENRY_298_MOL_L_ATM.get(name)
    if base is None:
        raise KeyError(f"没有登记亨利常数: {name!r}")
    tk = max(1.0, float(temp_c) + 273.15)
    exponent = HENRY_TEMPERATURE_A_K.get(name, 0.0) * (
        1.0 / tk - 1.0 / 298.15)
    value = base * math.exp(exponent)
    salinity = max(0.0, float(salinity_mol_l))
    if name == "CO2(g)" and salinity > 0.0:
        value *= 10.0 ** (-CO2_SALINITY_HENRY_COEFF * salinity)
    return max(1.0e-12, value)


def co2_exsolution_moles(
    c_bulk_mol_l: float,
    water_l: float,
    temp_c: float,
    p_headspace_co2_bar: float,
    chloride_mol_l: float = 0.0,
    dt: float = 0.0,
    tau_s: float = 0.2,
    min_overpressure_bar: float = 0.02,
) -> float:
    """dt 内应析出的 CO2 摩尔数；未超过顶空 CO2 分压 + 阈值时返回 0。

    比较对象必须是 **CO2 分压**，不是容器总压：开口烧杯里 CO2 分压只有
    大气的 ~4e-4 bar，所以 CaCO3 遇酸生成的 CO2 会冒泡；密封容器里
    顶空 CO2 分压随析出升高，析出自然停止。
    """
    c_bulk = max(0.0, float(c_bulk_mol_l))
    water_l = max(0.0, float(water_l))
    pressure = max(0.0, float(p_headspace_co2_bar))
    dt = float(dt)
    if c_bulk <= 0.0 or water_l <= 0.0 or dt <= 0.0 or tau_s <= 0.0:
        return 0.0
    henry = henry_mol_l_atm("CO2(g)", temp_c, chloride_mol_l)
    c_sat = henry * pressure
    if c_bulk <= c_sat:
        return 0.0
    if c_bulk / henry - pressure < float(min_overpressure_bar):
        return 0.0
    excess = (c_bulk - c_sat) * water_l
    fraction = -math.expm1(-dt / float(tau_s))
    return max(0.0, min(excess, excess * fraction))


# ==================== 挥发组分 ====================


@dataclass(frozen=True)
class VolatileSpec:
    key: str
    label: str
    gas_name: str
    transfer_coeff_per_bar_s: float
    antoine_log10_mmhg: Optional[Tuple[float, float, float]] = None
    hcl_power_law: bool = False
    # 亨利定律气体（SO2/NH3/I2 这类溶解气体）：p_eq = molality / H。
    # H 单位 mol/(L·atm)，与 CO2 的 HENRY_298_MOL_L_ATM 同量纲；温变用
    # van't Hoff 形式 H(T)=H298·exp(A·(1/T-1/298.15))，A>0 → 升温溶解度下降。
    # 与 Antoine（真液体）/HCl 幂律互斥，三选一。
    henry_298_mol_l_atm: Optional[float] = None
    henry_temperature_a_k: float = 0.0
    max_fraction_per_step: float = 0.5


VOLATILE_SPECS: Dict[str, VolatileSpec] = {
    "HCl": VolatileSpec(
        key="HCl",
        label="氯化氢",
        gas_name="HCl(g)",
        transfer_coeff_per_bar_s=0.25,
        hcl_power_law=True,
        max_fraction_per_step=0.5,
    ),
    "Ethanol": VolatileSpec(
        key="Ethanol",
        label="乙醇",
        gas_name="Ethanol(g)",
        transfer_coeff_per_bar_s=0.5,
        antoine_log10_mmhg=(8.20417, 1642.89, 230.3),
        max_fraction_per_step=0.5,
    ),
    "Acetate": VolatileSpec(
        key="Acetate",
        label="醋酸",
        gas_name="CH3COOH(g)",
        transfer_coeff_per_bar_s=0.35,
        antoine_log10_mmhg=(7.38782, 1533.313, 222.309),
        max_fraction_per_step=0.5,
    ),
    # —— 溶解气体（亨利定律）——
    # 这三个是溶于水的气体（SO2/NH3）与挥发性溶质（I2 水合物），相平衡服从
    # 亨利定律而非 Antoine+Raoult（后者只适用真液体）。H298 与 van't Hoff A
    # 取自 Sander 亨利常数汇编的量级（换算 mol/(L·atm)）：**近似**，只用于
    # 给出正确的挥发方向与温度趋势，不是精确分压模型。
    # SO2：溶解度大（KH≈1.2），pH 低（以 SO2(aq) 形态存在）时挥发明显。
    "SO2": VolatileSpec(
        key="SO2",
        label="二氧化硫",
        gas_name="SO2(g)",
        transfer_coeff_per_bar_s=0.5,
        henry_298_mol_l_atm=1.23,
        henry_temperature_a_k=2600.0,
        max_fraction_per_step=0.5,
    ),
    # NH3：极易溶（KH≈58），只有去质子化的 NH3(aq) 挥发，故调用方读 m_NH3
    # 而非总 N；碱性溶液才明显跑味。
    "NH3": VolatileSpec(
        key="NH3",
        label="氨",
        gas_name="NH3(g)",
        transfer_coeff_per_bar_s=0.5,
        henry_298_mol_l_atm=58.0,
        henry_temperature_a_k=4200.0,
        max_fraction_per_step=0.5,
    ),
    # I2：单质碘水挥发性强于前两者（KH 小），碘酒敞口会失碘。
    "I2": VolatileSpec(
        key="I2",
        label="碘",
        gas_name="I2(g)",
        transfer_coeff_per_bar_s=0.3,
        henry_298_mol_l_atm=0.13,
        henry_temperature_a_k=2200.0,
        max_fraction_per_step=0.5,
    ),
}


def hcl_partial_pressure_bar(m_hcl_mol_l: float, temp_c: float) -> float:
    """浓盐酸的 HCl 分压经验式；稀盐酸（<1 M）几乎不挥发。"""
    m = max(0.0, float(m_hcl_mol_l))
    if m <= 0.0:
        return 0.0
    tk = max(1.0, float(temp_c) + 273.15)
    return 1.0e-4 * m ** 3 * math.exp(
        30_000.0 / R_J_MOL_K * (1.0 / 298.15 - 1.0 / tk))


def antoine_pressure_bar(
    coefficients: Tuple[float, float, float],
    temp_c: float,
) -> float:
    """Antoine（mmHg，°C 参数）→ bar。1 bar = 750.06 mmHg。"""
    a, b, c = coefficients
    tk = max(1.0, float(temp_c))
    log10_mmhg = a - b / (tk + c)
    return 10.0 ** log10_mmhg * (1.01325 / 760.0)


def henry_partial_pressure_bar(
    henry_298_mol_l_atm: float,
    henry_temperature_a_k: float,
    molality_mol_kgw: float,
    temp_c: float,
) -> float:
    """溶解气体的平衡分压（亨利定律）。H 单位 mol/(L·atm)。

    稀水溶液 molal≈molar，直接 c≈m 代入：p_eq(atm)=c/H，再换算 bar。
    温变走 van't Hoff：H(T)=H298·exp(A·(1/T-1/298.15))，A>0 升温溶解度降、
    同样浓度分压升——与 CO2 析出用的是同一套温度逻辑。
    """
    m = max(0.0, float(molality_mol_kgw))
    h298 = float(henry_298_mol_l_atm)
    if m <= 0.0 or h298 <= 0.0:
        return 0.0
    tk = max(1.0, float(temp_c) + 273.15)
    henry = h298 * math.exp(
        float(henry_temperature_a_k) * (1.0 / tk - 1.0 / 298.15))
    henry = max(1.0e-12, henry)
    return (m / henry) * 1.01325


def volatile_partial_pressure_bar(
    spec: VolatileSpec,
    molality_mol_kgw: float,
    temp_c: float,
) -> float:
    m = max(0.0, float(molality_mol_kgw))
    if m <= 0.0:
        return 0.0
    if spec.hcl_power_law:
        return hcl_partial_pressure_bar(m, temp_c)
    if spec.henry_298_mol_l_atm is not None:
        return henry_partial_pressure_bar(
            spec.henry_298_mol_l_atm, spec.henry_temperature_a_k,
            m, temp_c)
    if spec.antoine_log10_mmhg is None:
        return 0.0
    mole_fraction = m / (m + WATER_MOLALITY)
    return mole_fraction * antoine_pressure_bar(
        spec.antoine_log10_mmhg, temp_c)


def normalize_gas_name(name: str) -> str:
    text = str(name).strip()
    if text.endswith("(g)"):
        return text[:-3].strip()
    return text


def headspace_partial_pressure_bar(
    vessel,
    gas_name: str,
    temp_c: float,
) -> float:
    """顶空中某不可凝气体的分压；开口容器恒为 0。"""
    if vessel is None or bool(getattr(vessel, "is_open", True)):
        return 0.0
    stored = getattr(vessel, "dry_gas_moles", None)
    if not isinstance(stored, Mapping):
        return 0.0
    moles = max(0.0, float(stored.get(normalize_gas_name(gas_name), 0.0)))
    if moles <= 0.0:
        return 0.0
    tk = max(1.0, float(temp_c) + 273.15)
    volume_l = float(getattr(vessel, "headspace_l", 0.0))
    if volume_l <= 0.0:
        return 0.0
    return (moles * R_J_MOL_K * tk / (volume_l * 1.0e-3)
            / 1.0e5)


def volatile_transfer_moles(
    amount_mol: float,
    p_eq_bar: float,
    p_headspace_bar: float,
    dt: float,
    spec: VolatileSpec,
) -> float:
    amount = max(0.0, float(amount_mol))
    net = float(p_eq_bar) - float(p_headspace_bar)
    dt = float(dt)
    if amount <= 0.0 or net <= 0.0 or dt <= 0.0:
        return 0.0
    fraction = -math.expm1(-float(spec.transfer_coeff_per_bar_s) * net * dt)
    fraction = max(0.0, min(float(spec.max_fraction_per_step), fraction))
    return amount * fraction


# ==================== 固→气直接升华 ====================


@dataclass(frozen=True)
class SublimationSpec:
    """一种能直接升华的固体；表键是 PHREEQC 固相名（扣库存按它找）。

    与挥发的差别只有一处：纯固体的活度恒为 1，所以平衡分压就是蒸气压本身，
    不乘 Raoult 的摩尔分数因子（那一带液体才有）。传质式子照抄挥发。
    """

    key: str
    label: str
    gas_name: str
    antoine_log10_mmhg: Tuple[float, float, float]
    # 升华焓 J/mol，正值=吸热（温度场那侧要减掉）。由拟合出的 Antoine 的 b
    # 反解：ΔH = 2.303·R·b，与文献值对得上才登记。
    delta_h_sub_j_mol: float
    transfer_coeff_per_bar_s: float
    max_fraction_per_step: float = 0.2
    observation: str = ""
    note: str = ""


SUBLIMATION_SPECS: Dict[str, SublimationSpec] = {
    "I2": SublimationSpec(
        key="I2",
        label="碘",
        gas_name="I2(g)",
        # log10(P/mmHg) = 10.2829 - 3219.6/(T_C + 273.15)：两点定出——
        # 25 ℃ 实测 0.3055 mmHg、三相点 113.6 ℃ 90.8 mmHg；由 b 反解的
        # ΔH(sub)=61.7 kJ/mol 对上文献 62.4 kJ/mol（差 1%）。
        antoine_log10_mmhg=(10.2829, 3219.6, 273.15),
        delta_h_sub_j_mol=61_700.0,
        transfer_coeff_per_bar_s=0.5,
        max_fraction_per_step=0.2,
        observation="紫色碘蒸气",
        note="碘常温就有可观蒸气压（25 ℃ 40.6 Pa），升华吸热会让固体自己降温"),
}


def sublimation_pressure_bar(spec: SublimationSpec, temp_c: float) -> float:
    """纯固体的升华平衡分压 = 其蒸气压（活度取 1）。"""
    return antoine_pressure_bar(spec.antoine_log10_mmhg, temp_c)


def sublimation_transfer_moles(
    amount_mol: float,
    temp_c: float,
    p_back_bar: float,
    dt: float,
    spec: SublimationSpec,
) -> float:
    """本步升华摩尔数；推动力是"蒸气压 − 已有碘蒸气的分压"。

    p_back 用顶空分压，口径与液体挥发完全一致：密封罐里蒸气攒够就停下
    （升华自限），敞口杯里顶空分压恒 0，就一直升华到固体烧完。
    """
    return volatile_transfer_moles(
        amount_mol, sublimation_pressure_bar(spec, temp_c),
        p_back_bar, dt, spec)
