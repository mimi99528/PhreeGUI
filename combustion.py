"""燃烧与热解模型：燃料登记、点火线、烧速、爆燃判定。

边界与契约：
  - 纯 Python/numpy，不碰 PHREEQC / Taichi / UI。
  - 输入：单元温度、单元燃料摩尔数、顶空气体组成、可用氧。
  - 输出：本步放热（J/单元）、耗氧、气体产物、烧掉的燃料份额、爆燃结论。
  - 氧化剂两条来源：传了 cell_o2 就按该单元孔隙气（+ 气泡库存）的氧算，
    摩尔分数还决定烧速折减；没传则退回旧口径——开口容器视为无限空气、
    密封容器由 VesselModel 的初始空气（21% O2）供氧。溶解氧仍是化学层的事，
    不在这里计。

点火判据（两种口径，默认燃料自燃点）：
  - 自动（默认）：有效点火温度 = 该燃料自己的自燃点（FUELS[*].ignition_c）。
  - 外部点火线：有效点火温度 = min(外部线, 自燃点)。外部线代表一根
    持续存在的点火源（火花/酒精灯），可以点燃自燃点以下的燃料；它不能
    阻止燃料在自燃点自己烧起来。用 math.inf 表示"没有外部点火源"。
  以前默认 250°C 的全局线会让所有燃料都在 250°C 点火，看起来像"燃点
  是程序编的"；现在 250°C 只是外部点火线的界面默认值，默认不启用。
  液体燃料的闪点只作资料记录。真正的"火花/明火事件"在 fire.py：火头
  所在之处通过 burning_keys 传进来，那里面的燃料无视单元温度直接燃烧
  （点燃 ≠ 自燃——火焰前沿是本地火源，能把自燃点以下的燃料点着）。

烧速模型是"单元内燃料份额的一阶衰减"：
  burned = fuel · (1 - exp(-k·dt))，k 为燃料的经验烧速（1/s）。
  气体 k≈2–8 /s（预混火焰，秒级烧完）；液体 0.3–0.5 /s（池火）；
  固体 0.05–0.15 /s（表面燃烧）。这些数字只决定演示里的快慢，
  平衡与总量由燃料摩尔数和 ΔHc 决定。

爆燃判据（封闭容器，超阈值即"烧杯碎裂"）：
  - 燃烧份额速率 = 本步气体燃料燃烧量/步长 / 燃烧前气体燃料总量
    超过 0.25 /s；或
  - 顶空温升换算的压力上升速率超过 1 bar/s。
  满足任一即判爆燃。两个阈值都是工程演示值，不是安全标准。
"""

from dataclasses import dataclass, field
import math
from typing import Collection, Dict, Mapping, Optional, Tuple

import numpy as np

import gas_transport

PHASE_GAS = "gas"
PHASE_LIQUID = "liquid"
PHASE_SOLID = "solid"

# 外部点火线的界面默认值。真正的默认行为是"按燃料自燃点"（inf = 不启用）。
DEFAULT_IGNITION_C = 250.0
DEFAULT_PYROLYSIS_C = 280.0

DEFLAGRATION_BURN_RATE_S = 0.25
DEFLAGRATION_DP_DT_BAR_S = 1.0
GAS_CV_J_MOL_K = 21.0
R_GAS_J_MOL_K = 8.314462618


@dataclass(frozen=True)
class FuelSpec:
    """一种可燃物质的登记项。

    gas_products / water_vapor_per_mol 已按每摩尔燃料配平；
    component 是气相库存里的组分名（如 "H2(g)"），fluid_type 是液相
    粒子类型，phase_name 是固相在 PHREEQC 里的相名。
    """

    key: str
    name: str
    phase: str
    formula: str
    o2_per_mol: float
    heat_j_per_mol: float
    ignition_c: float
    burn_rate_per_s: float
    gas_products: Tuple[Tuple[str, float], ...] = ()
    water_vapor_per_mol: float = 0.0
    # 固体燃烧产物（金属/部分矿物燃料）：(名字, 每摩尔燃料的摩尔数)。
    # 名字先按 PHREEQC 相名解析（如 "Hematite" → 氧化铁，会变成能继续溶解
    # 的真实固相），库里没有对应相时退化成惰性残渣（如 "ZnO"，只计质量）。
    # 铁/锌这类燃料的产物不是气体，不走这条就只能全部记成碳残炭。
    solid_products: Tuple[Tuple[str, float], ...] = ()
    component: Optional[str] = None
    fluid_type: Optional[int] = None
    phase_name: Optional[str] = None
    molar_mass_g: float = 0.0
    density_kg_m3: float = 0.0
    lfl_pct: Optional[float] = None
    ufl_pct: Optional[float] = None
    pyrolysis_products: Tuple[Tuple[str, float], ...] = ()
    pyrolysis_water_vapor_per_mol: float = 0.0
    pyrolysis_heat_j_per_mol: float = 0.0
    # 热解残炭（C(s)，mol C / mol 燃料）。碳守恒必须显式记账：
    # C2H5OH -> CH4 + H2O + C，否则按元素配平会缺一个碳。
    pyrolysis_char_per_mol: float = 0.0
    pyrolysis_rate_per_s: float = 0.02
    # 可选：燃烧速率的活化能 J/mol。0（默认）= 常数烧速（旧行为：过自燃点后
    # 按固定快慢烧，温度只决定点没点着）。>0 时烧速按
    #   k(T) = burn_rate_per_s · max(1, exp(-Ea/R·(1/T - 1/T_ign)))
    # 相对该燃料的点火温度放大，于是"温度越高烧得越猛"；热解速率 pyrolysis_rate_per_s
    # 用同一个 Ea，参考温度换成热解阈值（280 ℃），否则糖在 2000 ℃ 的火焰里
    # 还按冷糖的 0.02/s 炭化。T_ign 取点火阈值
    # 作参考点，保证恰过线时 k≈原常数，不突变；冷端钳在 1.0，绝不低于原值
    # （火头烧到的单元必须立刻按原速烧，见 _burn_amount 里的说明）。属演示尺度。
    burn_arrhenius_ea_j_mol: float = 0.0
    # 与固体氧化剂磨在同一格（预制混合物）时的烧速 s^-1，0 = 沿用
    # burn_rate_per_s。这条不是"温度更高"也不是"氧更多"，而是**接触状态**
    # 不同：炮药/硝糖里氧化剂和燃料原子级贴着，反应不受氧扩散限制，
    # 实测燃速是同一物质在空气里的几十倍。取值 = 实测燃速 ÷ 单元厚度
    # （12 mm 格：炮药约 10 mm/s、硝糖约 5～10 mm/s）。
    contact_burn_rate_per_s: float = 0.0
    # 火焰色温与火焰本色，只用于着色（fire.py 的焰色合成），不参与任何热量
    # 账目。flame_temp_c 取该燃料在空气里的绝热火焰温度量级（演示取值，
    # 不是配平计算结果）：温度场单元代表的是"被加热到几度的介质"，火焰
    # 本身的高温与颜色靠这个值还原，否则画面上所有火焰都是一个颜色的暗红。
    # flame_tint_rgb 是该燃料自身火焰的颜色（硫/氢/甲烷偏蓝、木炭余烬橙红），
    # None = 只按 flame_temp_c 的黑体色着色。
    flame_temp_c: float = 1100.0
    flame_tint_rgb: Optional[Tuple[float, float, float]] = None
    note: str = ""

    def moles_per_particle(self, particle_volume_m3: float) -> float:
        """液相：单个流体粒子代表的燃料摩尔数。"""
        if self.phase != PHASE_LIQUID:
            raise ValueError(f"{self.key} 不是液相燃料")
        volume = float(particle_volume_m3)
        if not math.isfinite(volume) or volume <= 0.0:
            raise ValueError(f"粒子体积非法: {particle_volume_m3!r}")
        return (self.density_kg_m3 * volume
                / (self.molar_mass_g / 1000.0))


# ΔHc 为低位热值（产物水按气态计），单位 J/mol。
# 数据取自标准生成焓；用于演示，不追求燃烧动力学精度。
FUELS: Dict[str, FuelSpec] = {
    "h2_g": FuelSpec(
        "h2_g", "氢气", PHASE_GAS, "H2",
        o2_per_mol=0.5, heat_j_per_mol=241800.0,
        ignition_c=585.0, burn_rate_per_s=8.0,
        water_vapor_per_mol=1.0, component="H2(g)",
        lfl_pct=4.0, ufl_pct=75.0,
        flame_temp_c=2100.0, flame_tint_rgb=(0.42, 0.58, 1.00),
        note="H2 + 1/2 O2 -> H2O；自燃点高，但泄漏后极易被点燃"),
    "ch4_g": FuelSpec(
        "ch4_g", "甲烷", PHASE_GAS, "CH4",
        o2_per_mol=2.0, heat_j_per_mol=802300.0,
        ignition_c=537.0, burn_rate_per_s=4.0,
        gas_products=(("CO2", 1.0),), water_vapor_per_mol=2.0,
        component="CH4(g)", lfl_pct=5.0, ufl_pct=15.0,
        flame_temp_c=1950.0, flame_tint_rgb=(0.35, 0.55, 1.00),
        note="CH4 + 2 O2 -> CO2 + 2 H2O"),
    "h2s_g": FuelSpec(
        "h2s_g", "硫化氢", PHASE_GAS, "H2S",
        o2_per_mol=1.5, heat_j_per_mol=518000.0,
        ignition_c=260.0, burn_rate_per_s=3.0,
        gas_products=(("SO2", 1.0),), water_vapor_per_mol=1.0,
        component="H2S(g)", lfl_pct=4.3, ufl_pct=46.0,
        flame_temp_c=1500.0, flame_tint_rgb=(0.35, 0.50, 0.95),
        note="H2S + 3/2 O2 -> SO2 + H2O；产物 SO2 有刺激性"),
    "nh3_g": FuelSpec(
        "nh3_g", "氨气", PHASE_GAS, "NH3",
        o2_per_mol=0.75, heat_j_per_mol=317000.0,
        ignition_c=651.0, burn_rate_per_s=2.0,
        gas_products=(("N2", 0.5),), water_vapor_per_mol=1.5,
        component="NH3(g)", lfl_pct=15.0, ufl_pct=28.0,
        flame_temp_c=1500.0, flame_tint_rgb=(0.60, 0.70, 0.92),
        note="NH3 + 3/4 O2 -> 1/2 N2 + 3/2 H2O"),
    "ethanol_liq": FuelSpec(
        "ethanol_liq", "乙醇", PHASE_LIQUID, "C2H5OH",
        o2_per_mol=3.0, heat_j_per_mol=1235000.0,
        ignition_c=363.0, burn_rate_per_s=0.5,
        gas_products=(("CO2", 2.0),), water_vapor_per_mol=3.0,
        fluid_type=15, molar_mass_g=46.07, density_kg_m3=789.3,
        flame_temp_c=1900.0, flame_tint_rgb=(0.45, 0.62, 1.00),
        pyrolysis_products=(("CH4", 1.0),),
        pyrolysis_water_vapor_per_mol=1.0,
        pyrolysis_char_per_mol=1.0,
        pyrolysis_heat_j_per_mol=0.0,
        note="C2H5OH + 3 O2 -> 2 CO2 + 3 H2O；热解按 "
             "C2H5OH -> CH4 + H2O + C（残炭计入固相库存）"),
    "acetic_liq": FuelSpec(
        "acetic_liq", "醋酸", PHASE_LIQUID, "CH3COOH",
        o2_per_mol=2.0, heat_j_per_mol=786000.0,
        ignition_c=464.0, burn_rate_per_s=0.3,
        gas_products=(("CO2", 2.0),), water_vapor_per_mol=2.0,
        fluid_type=14, molar_mass_g=60.05, density_kg_m3=1049.0,
        flame_temp_c=1700.0, flame_tint_rgb=(0.50, 0.66, 1.00),
        pyrolysis_products=(("CH4", 1.0), ("CO2", 1.0)),
        pyrolysis_heat_j_per_mol=16000.0,
        note="CH3COOH + 2 O2 -> 2 CO2 + 2 H2O；热解 CH3COOH -> CH4 + CO2"),
    "sulfur_s": FuelSpec(
        "sulfur_s", "硫粉", PHASE_SOLID, "S",
        o2_per_mol=1.0, heat_j_per_mol=297000.0,
        ignition_c=232.0, burn_rate_per_s=0.15,
        # 硫先熔（115 ℃）后烧，是黑火药里的点火桥；与 KNO3 同格按混合物燃速。
        contact_burn_rate_per_s=1.2,
        gas_products=(("SO2", 1.0),),
        phase_name="Sulfur", molar_mass_g=32.06, density_kg_m3=2070.0,
        flame_temp_c=1200.0, flame_tint_rgb=(0.30, 0.45, 1.00),
        note="S + O2 -> SO2；蓝色火焰，产物有刺激性"),
    "c_s": FuelSpec(
        "c_s", "木炭", PHASE_SOLID, "C",
        o2_per_mol=1.0, heat_j_per_mol=393500.0,
        ignition_c=350.0, burn_rate_per_s=0.05,
        # 空气里单烧碳（木炭/焦炭/烟炱）本来就慢：12 mm 炭块按实测表面燃速
        # 0.1 mm/s 折算约 0.01/s，0.05 已经不慢，所以单质这一档不动。
        # 但碳在黑火药里不是"块"，是和 KNO3 磨在一起的细粉：敞口黑火药实测
        # 燃速约 10 mm/s，除以 12 mm 单元厚度 ≈ 0.8/s。
        contact_burn_rate_per_s=0.8,
        # 有效活化能（不是文献值——文献上碳氧化 Ea 80~160 kJ/mol，在本模型的
        # 显式步长下会一步烧光）。取 20 kJ/mol 让 k 在 350 ℃ 恰过线时仍是
        # 0.05/s、在 2000 ℃ 放大 20 倍到 1/s，即"细碳粉在火焰里 1 s 量级烧完"。
        # 副作用：整块煤被烧到 2000 ℃ 时也会几秒烧尽（真实煤块是几分钟量级），
        # burn_rate_per_s 没有粒径项，这是它固有的粗糙处。
        burn_arrhenius_ea_j_mol=20000.0,
        gas_products=(("CO2", 1.0),),
        phase_name="C", molar_mass_g=12.01, density_kg_m3=2260.0,
        # 木炭表面燃烧几乎没有可见火焰，发光来自 ~1100°C 的红热炭面，
        # 所以焰色取橙红余烬而不是黑体高温白。
        flame_temp_c=1100.0, flame_tint_rgb=(0.95, 0.42, 0.10),
        note="C + O2 -> CO2；木炭表面燃烧，烧速慢"),
    # 碳水化合物：ΔHc 同样按低位热值（产物水为水汽）记。
    # 蔗糖 HHV 5644 kJ/mol（ΔHf -2222 kJ/mol 反解）扣掉 11×44.016 kJ/mol
    # 汽化热 = 5160 kJ/mol，即 15.1 MJ/kg（文献 LHV 15.0 MJ/kg）。
    "sucrose_s": FuelSpec(
        "sucrose_s", "蔗糖", PHASE_SOLID, "C12H22O11",
        o2_per_mol=12.0, heat_j_per_mol=5160000.0,
        ignition_c=300.0, burn_rate_per_s=0.08,
        gas_products=(("CO2", 12.0),), water_vapor_per_mol=11.0,
        phase_name="Sucrose", molar_mass_g=342.30, density_kg_m3=1580.0,
        flame_temp_c=1400.0, flame_tint_rgb=(0.95, 0.55, 0.18),
        pyrolysis_water_vapor_per_mol=11.0,
        pyrolysis_char_per_mol=12.0,
        pyrolysis_heat_j_per_mol=438000.0,
        pyrolysis_rate_per_s=0.02,
        note="C12H22O11 + 12 O2 -> 12 CO2 + 11 H2O；热解按脱水成炭 "
             "C12H22O11 -> 12 C + 11 H2O（焦糖化的净反应，放热 438 kJ/mol）。"
             "文献自燃点 567 ℃，这里 300 ℃ 是硝糖（KNO3 紧贴供氧）配比的演示值"),
    # 淀粉按单体 C6H10O5 计量：HHV 2748 kJ/mol（ΔHf 取纤维素 -1041.8 kJ/mol）
    # 扣 5×44.016 = 2528 kJ/mol，即 15.6 MJ/kg（文献 LHV ≈15.4 MJ/kg）。
    "starch_s": FuelSpec(
        "starch_s", "淀粉", PHASE_SOLID, "C6H10O5",
        o2_per_mol=6.0, heat_j_per_mol=2528000.0,
        ignition_c=380.0, burn_rate_per_s=0.12,
        gas_products=(("CO2", 6.0),), water_vapor_per_mol=5.0,
        phase_name="Starch", molar_mass_g=162.14, density_kg_m3=1500.0,
        flame_temp_c=1300.0, flame_tint_rgb=(0.98, 0.66, 0.28),
        pyrolysis_water_vapor_per_mol=5.0,
        pyrolysis_char_per_mol=6.0,
        pyrolysis_heat_j_per_mol=167000.0,
        pyrolysis_rate_per_s=0.03,
        note="C6H10O5 + 6 O2 -> 6 CO2 + 5 H2O（每摩尔单体）；热解脱水成炭 "
             "C6H10O5 -> 6 C + 5 H2O。粉尘云实测最低着火温度 420~470 ℃、"
             "沉积层约 230 ℃，380 ℃ 取两者之间的演示值"),
}

# 铝按钝化处理（氧化膜不建模），不登记为燃料：铝箔/铝块在热水里
# 不会像粉末那样燃烧，登记进来只会给出误导性的结果。


def _strip_gas_suffix(name: str) -> str:
    text = str(name).strip()
    if text.endswith("(g)"):
        return text[:-3].strip()
    return text


GAS_FUEL_BY_COMPONENT: Dict[str, FuelSpec] = {
    spec.component: spec for spec in FUELS.values()
    if spec.phase == PHASE_GAS and spec.component
}
# 顶空气体用去掉 "(g)" 的归一化名字
GAS_FUEL_BY_NAME: Dict[str, FuelSpec] = {
    _strip_gas_suffix(spec.component): spec for spec in FUELS.values()
    if spec.phase == PHASE_GAS and spec.component
}
LIQUID_FUEL_BY_FLUID_TYPE: Dict[int, FuelSpec] = {
    int(spec.fluid_type): spec for spec in FUELS.values()
    if spec.phase == PHASE_LIQUID and spec.fluid_type is not None
}
SOLID_FUEL_BY_PHASE: Dict[str, FuelSpec] = {
    spec.phase_name: spec for spec in FUELS.values()
    if spec.phase == PHASE_SOLID and spec.phase_name
}


def rebuild_lookup_maps() -> None:
    """按当前 FUELS 重建四张反查表。

    物质库回填（docs/load_substance_library.py）会往 FUELS 里加新燃料或改
    component/fluid_type/phase_name，而这四张表是导入时算好的；不重建的话
    新燃料登记了却没人查得到。就地更新（clear+update），保住别处可能持有的
    表引用。
    """
    for table in (GAS_FUEL_BY_COMPONENT, GAS_FUEL_BY_NAME,
                  LIQUID_FUEL_BY_FLUID_TYPE, SOLID_FUEL_BY_PHASE):
        table.clear()
    for spec in FUELS.values():
        if spec.phase == PHASE_GAS and spec.component:
            GAS_FUEL_BY_COMPONENT[spec.component] = spec
            GAS_FUEL_BY_NAME[_strip_gas_suffix(spec.component)] = spec
        elif spec.phase == PHASE_LIQUID and spec.fluid_type is not None:
            LIQUID_FUEL_BY_FLUID_TYPE[int(spec.fluid_type)] = spec
        elif spec.phase == PHASE_SOLID and spec.phase_name:
            SOLID_FUEL_BY_PHASE[spec.phase_name] = spec


def effective_ignition_c(fuel: FuelSpec, threshold_c: float) -> float:
    """点火温度：外部点火线存在时取 min(线, 自燃点)，inf = 只看自燃点。"""
    line = float(threshold_c)
    if not math.isfinite(line):
        return float(fuel.ignition_c)
    return float(min(line, float(fuel.ignition_c)))


def temperature_gain(ea_j_mol: float, temperature_c: float,
                     ref_c: float) -> float:
    """速率随温度的放大倍数，冷端钳在 1.0（只快不慢）。

    以 ref_c 为参考点：恰到参考温度时倍数=1，所以填进去的 burn_rate_per_s
    就是"刚过线"那一档的速率，不会被这条偷偷改掉。钳在 1.0 而不是让它按
    指数往下掉，是因为 fire.py 的 burning_keys 契约写的是"火头已经烧到
    这里、无视点火温度直接烧"——让 Arrhenius 在 25 ℃ 把速率缩到 1/67，
    火头自己就熄了（实测 20 g 黑火药烧掉 90% 从 28 s 涨回 64 s）。
    """
    ea = float(ea_j_mol)
    if not ea or not math.isfinite(ea):
        return 1.0
    tk = max(1.0, float(temperature_c) + 273.15)
    t_ref = max(1.0, float(ref_c) + 273.15)
    factor = math.exp(-ea / R_GAS_J_MOL_K * (1.0 / tk - 1.0 / t_ref))
    if not math.isfinite(factor):
        return 1.0
    return max(1.0, factor)


@dataclass
class CombustionStepResult:
    heat_j_by_cell: np.ndarray
    headspace_heat_j: float
    fuel_burned: Dict[int, Dict[str, float]]
    headspace_burned: Dict[str, float]
    o2_consumed_mol: float
    # 产物按"在哪个单元生成"分开记账：单元气体留在气泡库存里继续参与
    # 液相传质/溶解，顶空产物直接进顶空。名字为去掉 "(g)" 的归一化名。
    cell_gas_products: Dict[int, Dict[str, float]]
    headspace_gas_products: Dict[str, float]
    cell_water_vapor_mol: Dict[int, float]
    headspace_water_vapor_mol: float
    # 热解残炭（C(s) 摩尔数），由耦合层计入固相库存。
    cell_char_mol: Dict[int, float]
    combustion_moles: float
    pyrolysis_moles: float
    deflagration: bool
    deflagration_reason: Optional[str]
    active_cells: int
    # 固体燃烧产物（金属氧化物等）：cell → (相名或残渣名, 摩尔数)。
    # 必须排在所有必填字段之后（dataclass 不允许默认值在前），
    # 默认空表，旧调用方与测试无需改动。
    cell_solid_products: Dict[int, Dict[str, float]] = field(
        default_factory=dict)
    # 本步各单元从**本格孔隙氧池**取走的氧（mol）。扣账由耦合层做一次：这张表
    # 扣薄层+气泡库存，剩下的 o2_consumed_mol − 本表之和 才是问顶空要的。
    # 必须排在所有必填字段之后（dataclass 不允许默认值在前）。
    o2_consumed_by_cell: Dict[int, float] = field(default_factory=dict)


class CombustionModel:
    """单元级燃烧/热解推进器（无状态，阈值可调）。"""

    def __init__(
        self,
        ignition_threshold_c: float = math.inf,
        pyrolysis_threshold_c: float = DEFAULT_PYROLYSIS_C,
        enabled: bool = True,
    ):
        self.ignition_threshold_c = math.inf
        self.pyrolysis_threshold_c = DEFAULT_PYROLYSIS_C
        self.enabled = True
        self.set_ignition_threshold(ignition_threshold_c)
        self.set_pyrolysis_threshold(pyrolysis_threshold_c)
        self.enabled = bool(enabled)

    def set_ignition_threshold(self, threshold_c: float) -> None:
        """设置外部点火线；math.inf = 不启用，只按燃料自燃点。"""
        value = float(threshold_c)
        if math.isnan(value) or value <= 0.0:
            raise ValueError(f"点火温度非法: {threshold_c!r}")
        self.ignition_threshold_c = value

    def set_pyrolysis_threshold(self, threshold_c: float) -> None:
        value = float(threshold_c)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"热解温度非法: {threshold_c!r}")
        self.pyrolysis_threshold_c = value

    # ------------------------------------------------------------------
    def step(
        self,
        dt: float,
        cell_temp_c: np.ndarray,
        cell_fuel_moles: Mapping[int, Mapping[str, float]],
        *,
        headspace_moles: Optional[Mapping[str, float]] = None,
        vessel_open: bool = True,
        available_oxygen_mol: float = math.inf,
        headspace_temperature_c: Optional[float] = None,
        headspace_pressure_bar: float = 1.0,
        burning_keys: Optional[Mapping[int, Collection[str]]] = None,
        cell_o2: Optional[Mapping[int, "gas_transport.CellOxygen"]] = None,
    ) -> CombustionStepResult:
        """推进一个时间步。

        burning_keys：{化学单元: 该单元里已经在烧的燃料 key 集合}，由 fire.py
        的火头提供。列在里面的燃料无视"到没到点火温度"直接烧（火焰前沿就是
        本地火源）；没列到的仍按点火判据。默认 None = 旧的温度点火行为。

        cell_o2：{化学单元: CellOxygen(可用 O2 摩尔数, 本地气相 O2 摩尔分数)}，
        由 gas_transport 的孔隙氧薄层提供。传了之后：
          - 列在表里的单元只用自己的那一份氧（摩尔数封顶），烧速再乘缺氧折减
            因子——这就是"氧得扩散过来才烧得旺、烧完自灭"；
          - 没列在表里的单元退回旧的"全局 available_oxygen_mol 先热先得"。
        默认 None = 完全保持旧行为（全局标量限氧、烧速与氧无关），所以既有
        测试与调用方一行都不用改。
        """
        dt = float(dt)
        temps = np.asarray(cell_temp_c, dtype=np.float64)
        n_cells = int(temps.size)
        heat = np.zeros(n_cells, dtype=np.float64)
        burned: Dict[int, Dict[str, float]] = {}
        headspace_burned: Dict[str, float] = {}
        cell_products: Dict[int, Dict[str, float]] = {}
        cell_vapor: Dict[int, float] = {}
        cell_char: Dict[int, float] = {}
        cell_solid: Dict[int, Dict[str, float]] = {}
        head_products: Dict[str, float] = {}
        o2_left = float(available_oxygen_mol)
        if not math.isfinite(o2_left):
            o2_left = math.inf
        o2_left = max(0.0, o2_left)
        o2_used = 0.0
        head_vapor = 0.0
        combustion_moles = 0.0
        pyrolysis_moles = 0.0
        gas_heat_j = 0.0
        gas_burned_moles = 0.0
        gas_fuel_before = 0.0
        headspace_heat_j = 0.0
        active_cells = 0

        if not math.isfinite(dt) or dt <= 0.0:
            return CombustionStepResult(
                heat, 0.0, burned, headspace_burned, 0.0,
                cell_products, head_products, cell_vapor, 0.0, cell_char,
                0.0, 0.0, False, None, 0)

        # 按单元供氧（gas_transport 的孔隙氧薄层）：本地氧池独立于全局顶空氧，
        # 同一单元里几种燃料共享这一份，所以扣减记在 local_left 里。
        local_left: Dict[int, float] = {}
        if cell_o2 is not None:
            for raw_cell, state in cell_o2.items():
                local_left[int(raw_cell)] = max(0.0, float(state.moles))
        o2_by_cell: Dict[int, float] = {}

        def burn(spec: FuelSpec, fuel_moles: float,
                 temperature_c: float = 25.0,
                 o2_avail: Optional[float] = None,
                 o2_factor: float = 1.0,
                 cell: Optional[int] = None, contact: bool = False) -> float:
            """烧掉这一帧的量。o2_avail 给定 = 只用该单元的本地氧池封顶；
            不给 = 用全局顶氧池（旧的先热先得行为）。"""
            nonlocal o2_left, o2_used
            cap = o2_left if o2_avail is None else max(0.0, float(o2_avail))
            amount = self._burn_amount(
                spec, fuel_moles, dt, cap, temperature_c, o2_factor, contact)
            if amount <= 0.0:
                return 0.0
            need = amount * spec.o2_per_mol
            if cell is not None and cell in local_left:
                local_left[cell] = max(0.0, local_left[cell] - need)
                # 只有"从本格孔隙氧池取走"的部分进这张表；其余（顶空燃烧、
                # 没传 cell_o2 的回退路径）都算全局氧，由容器顶空扣。
                o2_by_cell[cell] = o2_by_cell.get(cell, 0.0) + need
            elif math.isfinite(o2_left):
                # 无限氧（敞口杯按空气无限）不用扣；有限才扣，且不允许扣负。
                o2_left = max(0.0, o2_left - need)
            o2_used += need
            return amount

        def add_products(spec: FuelSpec, amount: float,
                         from_pyrolysis: bool,
                         cell: Optional[int]) -> None:
            """把产物记到生成位置：cell 给定 = 单元气泡，None = 顶空。"""
            nonlocal head_vapor
            if from_pyrolysis:
                pairs = spec.pyrolysis_products
                vapor = amount * spec.pyrolysis_water_vapor_per_mol
            else:
                pairs = spec.gas_products
                vapor = amount * spec.water_vapor_per_mol
            if cell is None:
                for name, ratio in pairs:
                    head_products[name] = (
                        head_products.get(name, 0.0) + amount * ratio)
                head_vapor += vapor
            else:
                products = cell_products.setdefault(cell, {})
                for name, ratio in pairs:
                    products[name] = products.get(name, 0.0) + amount * ratio
                if vapor > 0.0:
                    cell_vapor[cell] = cell_vapor.get(cell, 0.0) + vapor
                # 固体氧化物只在单元里生成（金属是固相燃料，不在顶空烧）；
                # 顶空燃烧掉带固体产物的燃料时，这份质量暂不入固相库存。
                if not from_pyrolysis and spec.solid_products:
                    solids = cell_solid.setdefault(cell, {})
                    for name, ratio in spec.solid_products:
                        solids[name] = solids.get(name, 0.0) + amount * ratio

        burning_by_cell: Dict[int, set] = {}
        if burning_keys:
            for raw_cell, raw_keys in burning_keys.items():
                burning_by_cell.setdefault(int(raw_cell), set()).update(
                    str(k) for k in raw_keys)

        # 候选按温度从高到低处理：氧气有限时先供最热的单元。
        cell_order = sorted(
            (int(c) for c in cell_fuel_moles.keys()),
            key=lambda c: float(temps[c]) if 0 <= c < n_cells else -math.inf,
            reverse=True)

        for cell in cell_order:
            if cell < 0 or cell >= n_cells:
                raise ValueError(f"燃烧单元号越界: {cell}")
            fuels = cell_fuel_moles[cell]
            temp = float(temps[cell])
            on_fire = burning_by_cell.get(cell, ())
            for key, raw_moles in fuels.items():
                spec = FUELS.get(str(key))
                if spec is None:
                    raise KeyError(f"未登记的燃料 {key!r}")
                moles = float(raw_moles)
                if not math.isfinite(moles) or moles <= 0.0:
                    continue
                is_gas = spec.phase == PHASE_GAS
                if is_gas:
                    gas_fuel_before += moles

                # 火头已经烧到这里的燃料不需要再看温度：点燃 ≠ 自燃。
                if (self.enabled and (str(key) in on_fire
                        or temp >= effective_ignition_c(
                            spec, self.ignition_threshold_c))):
                    if cell_o2 is not None and cell in local_left:
                        # 本格自己的氧：摩尔数封顶，烧速按本地 O2 摩尔分数折减。
                        amount = burn(
                            spec, moles, temp,
                            o2_avail=local_left[cell],
                            o2_factor=gas_transport.oxygen_rate_factor(
                                cell_o2[cell].mole_fraction),
                            cell=cell,
                            contact=float(cell_o2[cell].solid_o2_moles) > 0.0)
                    else:
                        amount = burn(spec, moles, temp)
                    if amount > 0.0:
                        heat[cell] += amount * spec.heat_j_per_mol
                        add_products(spec, amount, from_pyrolysis=False,
                                     cell=cell)
                        combustion_moles += amount
                        if is_gas:
                            gas_heat_j += amount * spec.heat_j_per_mol
                            gas_burned_moles += amount
                        burned.setdefault(cell, {})[spec.key] = (
                            burned.get(cell, {}).get(spec.key, 0.0) + amount)
                        active_cells += 1
                        continue

                # 有氧时优先燃烧；没有可用的氧（或燃烧被关掉）才热解。
                # 糖类热解没有气体产物，只有炭和水汽，所以判据不能只看
                # pyrolysis_products，否则蔗糖/淀粉永远不炭化。
                if (temp >= self.pyrolysis_threshold_c
                        and (spec.pyrolysis_products
                             or spec.pyrolysis_char_per_mol > 0.0)):
                    # 热解同样越热越猛：pyrolysis_rate_per_s 是"刚过分解阈值"
                    # 那一档的速率，糖在 2000 ℃ 的火焰里不该还按冷糖的 0.02/s
                    # 炭化（那意味着 t99=230 s，而真实一勺糖在火上十几秒就烧穿）。
                    pyro_k = float(spec.pyrolysis_rate_per_s) * temperature_gain(
                        spec.burn_arrhenius_ea_j_mol, temp,
                        self.pyrolysis_threshold_c)
                    pyro = moles * (1.0 - math.exp(-pyro_k * dt))
                    if pyro > 0.0:
                        heat[cell] += pyro * spec.pyrolysis_heat_j_per_mol
                        add_products(spec, pyro, from_pyrolysis=True, cell=cell)
                        char = pyro * spec.pyrolysis_char_per_mol
                        if char > 0.0:
                            cell_char[cell] = cell_char.get(cell, 0.0) + char
                        pyrolysis_moles += pyro
                        burned.setdefault(cell, {})[spec.key] = (
                            burned.get(cell, {}).get(spec.key, 0.0) + pyro)
                        active_cells += 1

        # ── 顶空已积累的可燃气体 ──
        if (not vessel_open and self.enabled and headspace_moles
                and headspace_temperature_c is not None):
            head = {
                _strip_gas_suffix(name): float(m)
                for name, m in headspace_moles.items()
                if math.isfinite(float(m)) and float(m) > 0.0
            }
            total_head = float(sum(head.values()))
            temp = float(headspace_temperature_c)
            for name, spec in GAS_FUEL_BY_NAME.items():
                moles = float(head.get(name, 0.0))
                if moles <= 0.0 or total_head <= 0.0:
                    continue
                # 分母含顶空可燃气体：只烧顶空的封闭容器同样可能爆燃。
                gas_fuel_before += moles
                if temp < effective_ignition_c(spec, self.ignition_threshold_c):
                    continue
                fraction_pct = 100.0 * moles / total_head
                if spec.lfl_pct is not None and fraction_pct < spec.lfl_pct:
                    continue
                if spec.ufl_pct is not None and fraction_pct > spec.ufl_pct:
                    continue
                amount = burn(spec, moles, temp)
                if amount <= 0.0:
                    continue
                heat_j = amount * spec.heat_j_per_mol
                gas_heat_j += heat_j
                gas_burned_moles += amount
                combustion_moles += amount
                headspace_heat_j += heat_j
                headspace_burned[name] = (
                    headspace_burned.get(name, 0.0) + amount)
                add_products(spec, amount, from_pyrolysis=False, cell=None)

        deflagration = False
        reason = None
        if not vessel_open and gas_burned_moles > 0.0 and gas_fuel_before > 0.0:
            fraction_rate = (gas_burned_moles / dt) / gas_fuel_before
            n_head = max(
                float(sum(float(m) for m in (headspace_moles or {}).values())),
                1.0e-12)
            temp_k = max(1.0, float(headspace_temperature_c or 25.0) + 273.15)
            p_bar = max(0.0, float(headspace_pressure_bar))
            dp_dt = (gas_heat_j / dt) / (n_head * GAS_CV_J_MOL_K * temp_k) * p_bar
            if (fraction_rate >= DEFLAGRATION_BURN_RATE_S
                    or dp_dt >= DEFLAGRATION_DP_DT_BAR_S):
                deflagration = True
                reason = (
                    f"爆燃：燃烧份额速率 {fraction_rate:.2f} s⁻¹"
                    f"（阈值 {DEFLAGRATION_BURN_RATE_S:.2f}）、"
                    f"顶压上升 {dp_dt:.2f} bar/s"
                    f"（阈值 {DEFLAGRATION_DP_DT_BAR_S:.2f}）")

        return CombustionStepResult(
            heat_j_by_cell=heat,
            headspace_heat_j=headspace_heat_j,
            fuel_burned=burned,
            headspace_burned=headspace_burned,
            o2_consumed_mol=o2_used,
            cell_gas_products=cell_products,
            headspace_gas_products=head_products,
            cell_water_vapor_mol=cell_vapor,
            headspace_water_vapor_mol=head_vapor,
            cell_char_mol=cell_char,
            cell_solid_products=cell_solid,
            combustion_moles=combustion_moles,
            pyrolysis_moles=pyrolysis_moles,
            deflagration=deflagration,
            deflagration_reason=reason,
            active_cells=active_cells,
            o2_consumed_by_cell=o2_by_cell,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _burn_amount(
        spec: FuelSpec, moles: float, dt: float, o2_available: float,
        temperature_c: float = 25.0, o2_factor: float = 1.0,
        contact: bool = False,
    ) -> float:
        rate_k = float(spec.burn_rate_per_s)
        ea = float(getattr(spec, "burn_arrhenius_ea_j_mol", 0.0))
        # 越热越猛，以该燃料的点火温度为参考：恰过线时 k=原常数，越热放大越多
        rate_k *= temperature_gain(ea, temperature_c, spec.ignition_c)
        if contact:
            # 本格同时有固体氧化剂和燃料 = 预制混合物，按混合物的燃速烧。
            # contact_burn_rate_per_s 取的是实测燃速（在自己火焰温度下量的），
            # 温度增益已经含在那个数字里，所以这条是取大而不是再乘一遍。
            rate_k = max(rate_k, float(
                getattr(spec, "contact_burn_rate_per_s", 0.0)))
        # 缺氧折减进速率而不是只封顶：氧分压低的单元本来就烧得慢，不是"想烧
        # 但被配额卡住"。默认 1.0 = 旧行为（烧速与氧无关）。
        rate_k *= max(0.0, min(1.0, float(o2_factor)))
        want = moles * (1.0 - math.exp(-rate_k * dt))
        if spec.o2_per_mol <= 0.0:
            return want
        limit = float("inf") if math.isinf(o2_available) else (
            max(0.0, o2_available) / spec.o2_per_mol)
        return max(0.0, min(want, limit))
