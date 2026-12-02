"""高中常见物质库：固 / 液 / 气三相，以及每个物质到 PHREEQC 的映射。

本模块只描述"某种物质在化学模型里怎么表示"，不碰 UI、不碰 SPH 物理。
相分类与表示方式的依据全部来自实测（D:\\tmp_pg_verify\\substance_probe*.py）：

1. 固相 = PHREEQC 的平衡相（EQUILIBRIUM_PHASES）。
   - 输入块格式必须是 `相名 <目标SI> <摩尔数>`；第二列是**目标饱和指数**，
     不是摩尔数（旧探针把 `Halite 1.0` 当成 1 mol，实际是"强制 SI=1"，
     初始量取了 PHREEQC 默认的 10 mol）。放置固体一律写成 `相名 0 <moles>`。
   - `InitialEquilibriumPhases2Module` 每单元只能指向**一个**输入块，
     所以"同单元多种固体"必须合成一个块（由 coupled_simulation 负责）。
   - 单化学步内相量变化可从 SelectedOutput 的 `<相名>`（剩余摩尔数）与
     `d_<相名>`（增量，负=溶解）两列读出；相不存在时 SI 列为 -999.999。
2. 气相 = GAS_PHASE + SetGasCompMoles。
   - SetGasCompMoles 是 component-major（先各气体组分、后各单元），
     负值表示"该单元不定义这个气体组分"（不是"保持不变"）；
     0 表示该单元有一个 0 mol、1 atm 的空气相。
   - 因此更新某单元气体时必须把其它单元的当前值（GetGasCompMoles）原样回写。
3. 液相 = 元素总量表（phreeqc_config.WATER_COMPOSITIONS），沿用现有播种路径。

需要"自定义相定义"的固体（phreeqc.dat 里没有对应矿物）在这里给出反应式与
log_k。凡 log_k 不是数据库原值者，capability 一律记 SOLUBILITY，UI 显示
"近似（换算值）"——不许把近似当精确。
"""
from dataclasses import dataclass, field
import functools
import re
from typing import Dict, List, Optional, Tuple

import reaction_kinetics as kinetics

# ----------------------------------------------------------------------
# 相分类
# ----------------------------------------------------------------------
PHASE_SOLID = "solid"
PHASE_LIQUID = "liquid"
PHASE_GAS = "gas"

PHASE_NAMES = {
    PHASE_SOLID: "固体",
    PHASE_LIQUID: "液体",
    PHASE_GAS: "气体",
}

# 能力标记：UI 必须按这四种显示，不许静默降级
CAP_EXACT = "exact"              # phreeqc.dat 自带定义，热力学数据为库原值
CAP_SOLUBILITY = "solubility"    # 自定义相，log_k 由溶解度或 E° 换算（近似）
CAP_DERIVED = "derived"          # 遇水立即定量转化为另一物质（如 CaO → Ca(OH)2）
CAP_UNSUPPORTED = "unsupported"  # 本数据库无法表示，禁止投放

CAPABILITY_LABELS = {
    CAP_EXACT: "精确（数据库原值）",
    CAP_SOLUBILITY: "近似（换算值）",
    CAP_DERIVED: "换算（遇水转化）",
    CAP_UNSUPPORTED: "不支持",
}


@dataclass(frozen=True)
class Substance:
    key: str
    name: str
    formula: str
    phase: str
    molar_mass: float                 # g/mol，用于克/摩尔双显示
    capability: str = CAP_EXACT
    note: str = ""
    # 固相
    phase_name: str = ""              # PHREEQC 相名
    phase_reaction: str = ""          # 非空 => 需要写入自定义 PHASES
    log_k: float = 0.0
    # 液相
    fluid_type: int = 0               # phreeqc_config.WATER_COMPOSITIONS 的键
    # 气相
    gas_components: Tuple[Tuple[str, float], ...] = ()
    # 不支持时的说明
    unsupported_reason: str = ""

    @property
    def is_placeable(self) -> bool:
        return self.capability != CAP_UNSUPPORTED


# ----------------------------------------------------------------------
# 固体
# ----------------------------------------------------------------------
# 说明：
# - 库内已有矿物直接用名字，capability=exact。
# - CaO 不建相：生石灰遇水立刻水化成 Ca(OH)2，按 1:1 摩尔映射到 Portlandite，
#   这是定量反应，不是近似，所以 capability 记 derived。
# - 其余自定义相的 log_k 由 25℃ 溶解度换算：
#     log_k ≈ log10((S·γ)²)，γ 取 0.5~0.8 的活动度系数粗估；
#   这批数字用于教学演示"能不能溶完/会不会饱和"，不能当热力学基准。
SOLID_SUBSTANCES: Tuple[Substance, ...] = (
    # —— 库内矿物（精确）——
    Substance("nacl_s", "食盐（氯化钠）", "NaCl", PHASE_SOLID, 58.44,
              phase_name="Halite", note="溶解度约 6.1 mol/kgw，海水主盐"),
    Substance("caco3_s", "石灰石 / 大理石（碳酸钙）", "CaCO₃", PHASE_SOLID, 100.09,
              phase_name="Calcite", note="难溶，遇酸放出 CO₂"),
    Substance("caso4_2h2o_s", "石膏（二水硫酸钙）", "CaSO₄·2H₂O", PHASE_SOLID, 172.17,
              phase_name="Gypsum", note="微溶"),
    Substance("caso4_s", "硬石膏（无水硫酸钙）", "CaSO₄", PHASE_SOLID, 136.14,
              phase_name="Anhydrite"),
    Substance("na2so4_s", "无水芒硝（硫酸钠）", "Na₂SO₄", PHASE_SOLID, 142.04,
              phase_name="Thenardite"),
    Substance("na2so4_10h2o_s", "芒硝（十水硫酸钠）", "Na₂SO₄·10H₂O", PHASE_SOLID, 322.19,
              phase_name="Mirabilite"),
    Substance("mgso4_7h2o_s", "泻盐（七水硫酸镁）", "MgSO₄·7H₂O", PHASE_SOLID, 246.47,
              phase_name="Epsomite"),
    Substance("kcl_s", "钾盐（氯化钾）", "KCl", PHASE_SOLID, 74.55,
              phase_name="Sylvite"),
    Substance("ca_oh2_s", "熟石灰（氢氧化钙）", "Ca(OH)₂", PHASE_SOLID, 74.09,
              phase_name="Portlandite",
              phase_reaction="Ca(OH)2 = Ca+2 + 2 OH-", log_k=-5.26,
              note="Ksp≈5.5e-6（25℃），微溶"),
    Substance("caf2_s", "萤石（氟化钙）", "CaF₂", PHASE_SOLID, 78.07,
              phase_name="Fluorite", note="难溶"),
    Substance("baso4_s", "重晶石（硫酸钡）", "BaSO₄", PHASE_SOLID, 233.39,
              phase_name="Barite", note="难溶，钡餐造影剂成分"),
    Substance("sio2_s", "石英（二氧化硅）", "SiO₂", PHASE_SOLID, 60.08,
              phase_name="Quartz", note="极难溶"),
    Substance("fe_oh3_s", "氢氧化铁（红褐色沉淀）", "Fe(OH)₃", PHASE_SOLID, 106.87,
              phase_name="Fe(OH)3(a)", note="新生成的无定形沉淀"),
    Substance("al_oh3_s", "氢氧化铝（白色沉淀）", "Al(OH)₃", PHASE_SOLID, 78.00,
              phase_name="Al(OH)3(a)", note="两性氢氧化物"),
    Substance("feco3_s", "菱铁矿（碳酸亚铁）", "FeCO₃", PHASE_SOLID, 115.85,
              phase_name="Siderite"),
    Substance("dolomite_s", "白云石", "CaMg(CO₃)₂", PHASE_SOLID, 184.40,
              phase_name="Dolomite"),
    Substance("fe2o3_s", "氧化铁（铁锈）", "Fe₂O₃", PHASE_SOLID, 159.69,
              phase_name="Hematite", note="赤铁矿，极难溶"),
    Substance("sulfur_s", "硫粉（单质硫）", "S", PHASE_SOLID, 32.06,
              phase_name="Sulfur", note="不溶于水，可被还原为 H₂S"),
    # —— 自定义相（log_k 按溶解度换算，近似）——
    Substance("nahco3_s", "小苏打（碳酸氢钠）", "NaHCO₃", PHASE_SOLID, 84.01,
              capability=CAP_SOLUBILITY,
              phase_name="Nahcolite",
              phase_reaction="NaHCO3 = Na+ + HCO3-", log_k=-0.15,
              note="20℃溶解度 9.6 g/100mL≈1.14 M；log_k 由 Ksp 换算"),
    Substance("na2co3_s", "纯碱（碳酸钠）", "Na₂CO₃", PHASE_SOLID, 105.99,
              capability=CAP_SOLUBILITY,
              phase_name="Natron",
              phase_reaction="Na2CO3 = 2 Na+ + CO3-2", log_k=0.10,
              note="溶解度约 2.0 M；log_k 由 Ksp 换算"),
    Substance("kno3_s", "硝酸钾", "KNO₃", PHASE_SOLID, 101.10,
              capability=CAP_SOLUBILITY,
              phase_name="Niter",
              phase_reaction="KNO3 = K+ + NO3-", log_k=0.70,
              note="溶解度 3.16 M；log_k 由 Ksp 换算"),
    Substance("nh4cl_s", "氯化铵", "NH₄Cl", PHASE_SOLID, 53.49,
              capability=CAP_SOLUBILITY,
              phase_name="Salammoniac",
              phase_reaction="NH4Cl = NH4+ + Cl-", log_k=1.20,
              note="溶解度 6.9 M；log_k 由 Ksp 换算"),
    Substance("cuso4_5h2o_s", "胆矾（五水硫酸铜）", "CuSO₄·5H₂O", PHASE_SOLID, 249.68,
              capability=CAP_SOLUBILITY,
              phase_name="Chalcanthite",
              phase_reaction="CuSO4:5H2O = Cu+2 + SO4-2 + 5 H2O", log_k=-1.10,
              note="溶解度 0.94 M；log_k 由 Ksp 换算"),
    Substance("naoh_s", "氢氧化钠固体（烧碱）", "NaOH", PHASE_SOLID, 40.00,
              capability=CAP_SOLUBILITY,
              phase_name="NaOH(s)",
              phase_reaction="NaOH = Na+ + OH-", log_k=2.40,
              note="强吸湿、极易溶；饱和约 27 mol/L，log_k 只作演示"),
    # —— 换算（遇水定量转化）——
    Substance("cao_s", "生石灰（氧化钙）", "CaO", PHASE_SOLID, 56.08,
              capability=CAP_DERIVED,
              phase_name="Portlandite",
              note="CaO + H₂O → Ca(OH)₂，按 1:1 摩尔当作熟石灰投放"),
    # —— 合并库新增相（见 phreeqc_merged.dat 的 PHASES 增补块）——
    # 零价金属的 log_k 由标准电极电位换算（log_k = n·E°·F/(RT·ln10)）：
    # 反应写成 M + n H+ = M(n+) + n/2 H2。动力学仍按表面反应近似，
    # 析出的 H2 不进入气相库存（见各条 note）。
    Substance("fe_s", "铁钉（单质铁）", "Fe", PHASE_SOLID, 55.85,
              capability=CAP_SOLUBILITY,
              phase_name="Fe",
              note="合并库自定义零价铁相，log_k 由 E°(Fe²⁺/Fe)=-0.447 V 换算；"
                   "溶解速率按表面反应近似，析氢不单独建气相"),
    Substance("zn_s", "锌粒（单质锌）", "Zn", PHASE_SOLID, 65.38,
              capability=CAP_SOLUBILITY,
              phase_name="Zn",
              note="合并库自定义零价锌相，log_k 由 E°(Zn²⁺/Zn)=-0.763 V 换算；"
                   "溶解速率按表面反应近似"),
    Substance("cu_s", "铜片（单质铜）", "Cu", PHASE_SOLID, 63.55,
              capability=CAP_SOLUBILITY,
              phase_name="Cu",
              note="合并库自定义零价铜相，log_k 由 E°(Cu²⁺/Cu)=+0.340 V 换算；"
                   "非氧化性酸里几乎不溶（模型会自然给出这个结果）"),
    Substance("al_s", "铝片（单质铝）", "Al", PHASE_SOLID, 26.98,
              capability=CAP_SOLUBILITY,
              phase_name="Al",
              note="合并库自定义零价铝相，log_k 由 E°(Al³⁺/Al)=-1.662 V 换算；"
                   "不建模钝化膜，实际反应常慢于本模型"),
    Substance("agno3_s", "硝酸银", "AgNO₃", PHASE_SOLID, 169.87,
              capability=CAP_SOLUBILITY,
              phase_name="AgNO3",
              phase_reaction="AgNO3 = Ag+ + NO3-", log_k=2.21,
              note="20℃溶解度 216 g/100mL≈12.7 M；log_k 由 Ksp 换算；"
                   "AgCl 沉淀相已在合并库中"),
    Substance("kmno4_s", "高锰酸钾", "KMnO₄", PHASE_SOLID, 158.03,
              capability=CAP_SOLUBILITY,
              phase_name="KMnO4",
              phase_reaction="KMnO4 = K+ + MnO4-", log_k=-0.79,
              note="20℃溶解度 6.4 g/100mL≈0.40 M；log_k 由 Ksp 换算；"
                   "MnO₄⁻ 为合并库新增 Mn(+7) 氧化态，氧化性由 pe 决定"),
    Substance("i2_s", "碘单质", "I₂", PHASE_SOLID, 253.81,
              capability=CAP_SOLUBILITY,
              phase_name="I2",
              note="合并库自定义碘相，log_k=-2.87 由实测溶解度 1.34e-3 mol/L 换算；"
                   "水中以 I2(aq)/I3- 分配"),
    Substance("c_s", "木炭（单质碳）", "C", PHASE_SOLID, 12.01,
              capability=CAP_SOLUBILITY,
              phase_name="C",
              note="合并库石墨相（log_k=-34.97，近似）；常温水中几乎惰性"),
)


# ----------------------------------------------------------------------
# 液体
# ----------------------------------------------------------------------
# 1..7 复用 phreeqc_config.WATER_COMPOSITIONS 的既有实测成分（注释都在那边）。
# 8 起为本次新增，成分表也在 phreeqc_config 里（那里是化学常量的唯一权威），
# 这里只登记"物质 → fluid_type"。
LIQUID_SUBSTANCES: Tuple[Substance, ...] = (
    Substance("water", "水", "H₂O", PHASE_LIQUID, 18.02, fluid_type=1,
              note="中性水基线（含 5.0e-3 mol/L 溶解氧）"),
    Substance("hcl_liq", "盐酸", "HCl", PHASE_LIQUID, 36.46, fluid_type=2,
              note="默认 1e-3 mol/L，浓度可调到 12 mol/L（浓盐酸）"),
    Substance("naoh_liq", "氢氧化钠溶液", "NaOH", PHASE_LIQUID, 40.00, fluid_type=3,
              note="默认 1e-3 mol/L，浓度可调到 10 mol/L"),
    Substance("co2_liq", "碳酸水", "CO₂(aq)", PHASE_LIQUID, 44.01, fluid_type=4,
              note="CO₂ 1e-3 mol/L，pH≈4.7"),
    Substance("nahco3_liq", "碳酸氢钠溶液", "NaHCO₃", PHASE_LIQUID, 84.01, fluid_type=5,
              note="NaHCO₃ 1e-3 mol/L，pH≈8.3"),
    Substance("feso4_liq", "亚铁水（无氧）", "Fe²⁺", PHASE_LIQUID, 55.85, fluid_type=6,
              note="FeCl₂ 1e-3 mol/L，无溶解氧"),
    Substance("aerated_liq", "曝气水", "O₂(aq)", PHASE_LIQUID, 32.00, fluid_type=7,
              note="溶解氧 6.0e-3 mol/L"),
    Substance("nacl_liq", "食盐水", "NaCl(aq)", PHASE_LIQUID, 58.44,
              fluid_type=8, note="默认 0.1 mol/L，浓度可调到溶解度 6.1 mol/L"),
    Substance("cuso4_liq", "硫酸铜溶液", "CuSO₄(aq)", PHASE_LIQUID, 159.61,
              fluid_type=9, note="蓝色溶液，默认 0.1 mol/L"),
    Substance("h2so4_liq", "硫酸", "H₂SO₄(aq)", PHASE_LIQUID, 98.08,
              fluid_type=10, note="二元强酸，默认 0.1 mol/L，可调到 18 mol/L（浓硫酸）"),
    Substance("fecl3_liq", "氯化铁溶液", "FeCl₃(aq)", PHASE_LIQUID, 162.20,
              fluid_type=11, note="Fe³⁺ 默认 0.01 mol/L，水解显酸性"),
    Substance("caoh2_liq", "饱和石灰水", "Ca(OH)₂(aq)", PHASE_LIQUID, 74.09,
              fluid_type=12, note="Ca(OH)₂ 约 0.02 mol/L，pH≈12.4"),
    Substance("hno3_liq", "硝酸", "HNO₃(aq)", PHASE_LIQUID, 63.01,
              fluid_type=13, note="一元强酸，默认 0.1 mol/L，可调到 15 mol/L（浓硝酸）；"
                                  "phreeqc.dat 里 N 只有 N(+5)/N(+3)/N(0)/N(-3)，"
                                  "硝酸根不解离成 NO2，氧化性不建模"),
    Substance("acetic_liq", "食醋（醋酸溶液）", "CH₃COOH", PHASE_LIQUID, 60.05,
              fluid_type=14,
              note="合并库 Acetate 拟元素，弱酸电离（pKa≈4.76）；默认 0.1 mol/L，"
                   "可调到 2 mol/L（浓醋酸）"),
    Substance("ethanol_liq", "酒精（乙醇）", "C₂H₅OH", PHASE_LIQUID, 46.07,
              fluid_type=15,
              note="合并库 Ethanol 拟元素，作惰性溶质；不建模燃烧/氧化"),
    Substance("h2o2_liq", "双氧水", "H₂O₂", PHASE_LIQUID, 34.01,
              fluid_type=16,
              note="合并库 Peroxide 拟元素，按惰性溶质投放；"
                   "不建模分解与氧化还原（数据库无 H₂O₂ 反应热力学）"),
)


# ----------------------------------------------------------------------
# 气体
# ----------------------------------------------------------------------
# gas_components: ((气体组分名, 每摩尔该物质释放的摩尔数), ...)
GAS_SUBSTANCES: Tuple[Substance, ...] = (
    Substance("co2_g", "二氧化碳", "CO₂", PHASE_GAS, 44.01,
              gas_components=(("CO2(g)", 1.0),), note="溶于水生成碳酸"),
    Substance("o2_g", "氧气", "O₂", PHASE_GAS, 32.00,
              gas_components=(("O2(g)", 1.0),), note="氧化剂"),
    Substance("h2_g", "氢气", "H₂", PHASE_GAS, 2.02,
              gas_components=(("H2(g)", 1.0),), note="还原剂，极难溶"),
    Substance("n2_g", "氮气", "N₂", PHASE_GAS, 28.01,
              gas_components=(("N2(g)", 1.0),), note="惰性"),
    Substance("h2s_g", "硫化氢", "H₂S", PHASE_GAS, 34.08,
              gas_components=(("H2S(g)", 1.0),), note="剧毒，臭鸡蛋味"),
    Substance("ch4_g", "甲烷", "CH₄", PHASE_GAS, 16.04,
              gas_components=(("CH4(g)", 1.0),), note="天然气主要成分"),
    Substance("nh3_g", "氨气", "NH₃", PHASE_GAS, 17.03,
              gas_components=(("NH3(g)", 1.0),), note="极易溶于水，显碱性"),
    Substance("air_g", "空气", "N₂+O₂", PHASE_GAS, 28.96,
              gas_components=(("N2(g)", 0.7896), ("O2(g)", 0.21), ("CO2(g)", 0.0004)),
              note="按体积分数 78% N₂ / 21% O₂ / 0.04% CO₂，其余按 N₂ 计"),
    Substance("hcl_g", "氯化氢气体", "HCl", PHASE_GAS, 36.46,
              capability=CAP_SOLUBILITY,
              gas_components=(("HCl(g)", 1.0),),
              note="合并库新增 HCl(g) 相；极易溶于水，生成盐酸。"
                   "log_k 由 Henry 常数 KH≈19 mol/(L·atm) 换算（近似）"),
    Substance("so2_g", "二氧化硫", "SO₂", PHASE_GAS, 64.07,
              capability=CAP_SOLUBILITY,
              gas_components=(("SO2(g)", 1.0),),
              note="合并库新增 SO2(g) 相；溶于水生成亚硫酸。"
                   "log_k 由 Henry 常数 KH≈1.23 mol/(L·atm) 换算（近似）"),
)


ALL_SUBSTANCES: Tuple[Substance, ...] = (
    SOLID_SUBSTANCES + LIQUID_SUBSTANCES + GAS_SUBSTANCES)

_BY_KEY: Dict[str, Substance] = {s.key: s for s in ALL_SUBSTANCES}


def substance_by_key(key: str) -> Substance:
    if key not in _BY_KEY:
        raise KeyError(f"未知物质 key={key!r}；可选 {sorted(_BY_KEY)}")
    return _BY_KEY[key]


def substances_by_phase(phase: str) -> List[Substance]:
    return [s for s in ALL_SUBSTANCES if s.phase == phase]


def moles_from_grams(key: str, grams: float) -> float:
    s = substance_by_key(key)
    if grams < 0:
        raise ValueError(f"{s.name}: 质量不能为负（收到 {grams} g）")
    return float(grams) / s.molar_mass


def grams_from_moles(key: str, moles: float) -> float:
    s = substance_by_key(key)
    if moles < 0:
        raise ValueError(f"{s.name}: 物质的量不能为负（收到 {moles} mol）")
    return float(moles) * s.molar_mass


# ----------------------------------------------------------------------
# 供 phreeqc_config 构建输入文件
# ----------------------------------------------------------------------
def custom_phase_definitions() -> str:
    """所有自定义固相（phreeqc.dat 里没有的）的 PHASES 块内容。

    名称必须与 Substance.phase_name 一致；只输出一次。
    """
    blocks = []
    seen = set()
    for s in SOLID_SUBSTANCES:
        if not s.phase_reaction or s.phase_name in seen:
            continue
        seen.add(s.phase_name)
        blocks.append(
            "%s\n    %s\n    -log_k %r" % (s.phase_name, s.phase_reaction, s.log_k))
    return "\n".join(blocks)


def all_solid_phase_names() -> Tuple[str, ...]:
    """所有固相在 PHREEQC 里的相名（去重、保持顺序）。供 SELECTED_OUTPUT 用。"""
    names = []
    for s in SOLID_SUBSTANCES:
        if s.phase_name and s.phase_name not in names:
            names.append(s.phase_name)
    return tuple(names)


def all_gas_component_names() -> Tuple[str, ...]:
    """所有气体组分的名字（去重、保持顺序）。供 SELECTED_OUTPUT 用。"""
    names = []
    for s in GAS_SUBSTANCES:
        for comp, _ in s.gas_components:
            if comp not in names:
                names.append(comp)
    return tuple(names)


def solid_substance_for_phase(phase_name: str) -> Optional[Substance]:
    """相名 → 物质；一个相可能对应多个物质（如 Halite 只有食盐）。"""
    for s in SOLID_SUBSTANCES:
        if s.phase_name == phase_name:
            return s
    return None


def new_liquid_compositions() -> Dict[int, Dict[str, float]]:
    """本次新增液体（fluid_type>=8）的元素总量表。

    keys 为 PHREEQC 组分名（H/O/Charge/...）。数值口径与
    phreeqc_config.WATER_COMPOSITIONS 完全一致：元素总量 mol/L。
    """
    # 基线：中性水 H=110.68 / O=55.35（含 5.0e-3 mol/L 溶解氧，见
    # phreeqc_config.NEUTRAL_WATER_COMPOSITION 的实测注记）。
    H0, O0 = 110.68, 55.35

    def base(**kw):
        d = {'H': H0, 'O': O0, 'Charge': 0.0, 'C': 0.0, 'Cl': 0.0,
             'Fe': 0.0, 'Na': 0.0, 'Ca': 0.0, 'Mg': 0.0, 'K': 0.0,
             'S': 0.0, 'Cu': 0.0, 'N': 0.0, 'Si': 0.0, 'Ba': 0.0,
             'Sr': 0.0, 'F': 0.0, 'Al': 0.0, 'Mn': 0.0, 'I': 0.0,
             'Ag': 0.0, 'Acetate': 0.0, 'Ethanol': 0.0, 'Peroxide': 0.0}
        d.update(kw)
        return d

    return {
        # 8 食盐水 0.1 mol/L
        8: base(Na=0.1, Cl=0.1),
        # 9 硫酸铜溶液 0.1 mol/L（O 加上 SO4 的 4×0.1）
        9: base(Cu=0.1, S=0.1, O=O0 + 0.4),
        # 10 稀硫酸 0.1 mol/L（H 加上 2×0.1，O 加上 4×0.1）
        10: base(S=0.1, H=H0 + 0.2, O=O0 + 0.4),
        # 11 氯化铁溶液 0.01 mol/L
        11: base(Fe=0.01, Cl=0.03),
        # 12 饱和石灰水 Ca(OH)2 0.02 mol/L
        12: base(Ca=0.02, O=O0 + 0.04, H=H0 + 0.04),
        # 13 硝酸 0.1 mol/L（H +0.1、N +0.1、O +3×0.1）
        13: base(N=0.1, H=H0 + 0.1, O=O0 + 0.3),
        # 14 醋酸 0.1 mol/L（Acetate 拟元素按整分子计，gfw 60.052）
        14: base(Acetate=0.1),
        # 15 乙醇 0.1 mol/L（Ethanol 拟元素，gfw 46.068）
        15: base(Ethanol=0.1),
        # 16 双氧水 0.1 mol/L（Peroxide 拟元素，gfw 34.015）
        16: base(Peroxide=0.1),
    }


# ----------------------------------------------------------------------
# 溶解动力学参数（非 PHREEQC 输入；由 reaction_kinetics 消费）
# ----------------------------------------------------------------------
# 每条参数的来源分三档：
#   - "实测"：文献/数据库给出的速率常数或溶解度；
#   - "换算"：由溶解度与传质系数 kd 换算成 mol m-2 s-1；
#   - "工程近似"：没有可信实验值时取同类矿物中位值，UI 不标精确。
# 这些数字只影响"多快接近平衡"，平衡态仍由 PHREEQC 决定。
@dataclass(frozen=True)
class DissolutionKinetics:
    model: str
    solubility_mol_l: float = 0.0
    kd_m_s: float = 1.0e-5
    rate_constant_mol_m2_s: float = 0.0
    density_kg_m3: float = 2200.0
    note: str = ""


SOLID_KINETICS: Dict[str, DissolutionKinetics] = {
    # —— 高溶解度盐：边界层传质控制，kd 1e-5 m/s 量级 ——
    "nacl_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 6.10, 1.3e-5, density_kg_m3=2170,
        note="岩盐实测 kd=4e-6~2e-5 m/s，取中位"),
    "kcl_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 4.80, 1.3e-5, density_kg_m3=1980),
    "na2so4_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 1.90, 1.0e-5, density_kg_m3=2660),
    "na2so4_10h2o_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.90, 1.0e-5, density_kg_m3=1460),
    "mgso4_7h2o_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 3.00, 1.0e-5, density_kg_m3=1680),
    "nahco3_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 1.14, 1.0e-5, density_kg_m3=2200),
    "na2co3_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 2.00, 1.0e-5, density_kg_m3=2550),
    "kno3_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 3.16, 1.0e-5, density_kg_m3=2110),
    "nh4cl_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 6.90, 1.0e-5, density_kg_m3=1530),
    "cuso4_5h2o_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.94, 1.0e-5, density_kg_m3=2280),
    "naoh_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 27.0, 3.0e-5, density_kg_m3=2130,
        note="强吸湿，饱和约 27 mol/L；数字只作演示"),
    "caso4_2h2o_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.0151, 1.5e-5, density_kg_m3=2320,
        note="文献 1.9e-8 mol cm-2 s-1 ↔ kd≈1.3e-5 m/s，误差 <2×"),
    "caso4_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.0176, 1.5e-5, density_kg_m3=2960),
    "ca_oh2_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.021, 3.0e-5, density_kg_m3=2210,
        note="Ksp≈5.5e-6；kd 取略高于盐类，反映强碱表面的快速水化"),
    "cao_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.021, 3.0e-5, density_kg_m3=3340,
        note="按 1:1 当作 Portlandite 投放，动力学同熟石灰"),
    # —— 方解石：PWP 三通道 ——
    "caco3_s": DissolutionKinetics(
        kinetics.RATE_CALCITE_PWP, 1.3e-4, density_kg_m3=2710,
        note="k1/k2/k3 取自 phreeqc.dat Calcite RATES"),
    # —— 石英：数据库 RATES，几乎惰性 ——
    "sio2_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-4, 0.0, 2.0e-14, 2650,
        note="10^-13.7 mol m-2 s-1，25℃ 中性水"),
    # —— 难溶矿物：TST，k 由 kd·Cs 换算（工程近似） ——
    "caf2_s": DissolutionKinetics(
        kinetics.RATE_TST, 2.1e-4, density_kg_m3=3180),
    "baso4_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-5, density_kg_m3=4480),
    "fe_oh3_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-9, density_kg_m3=3000,
        note="无定形 Fe(OH)3，溶解度极低"),
    "al_oh3_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-7, density_kg_m3=2420),
    "feco3_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-4, density_kg_m3=3960),
    "dolomite_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-4, density_kg_m3=2850,
        note="慢于方解石，取同量级保守值"),
    "fe2o3_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-8, density_kg_m3=5250),
    "sulfur_s": DissolutionKinetics(
        kinetics.RATE_TST, 1.0e-4, density_kg_m3=2070),
    # —— 合并库新增相的动力学：金属按表面反应近似，盐类按传质控制 ——
    "fe_s": DissolutionKinetics(
        kinetics.RATE_TST, rate_constant_mol_m2_s=1.0e-4, density_kg_m3=7870,
        note="工程近似：酸中腐蚀速率量级 1e-4 mol m-2 s-1；不建模钝化"),
    "zn_s": DissolutionKinetics(
        kinetics.RATE_TST, rate_constant_mol_m2_s=5.0e-4, density_kg_m3=7140,
        note="工程近似：锌在稀酸中快于铁；不建模表面膜"),
    "cu_s": DissolutionKinetics(
        kinetics.RATE_TST, rate_constant_mol_m2_s=1.0e-6, density_kg_m3=8960,
        note="工程近似：非氧化性酸中几乎不动，取很小的表面速率"),
    "al_s": DissolutionKinetics(
        kinetics.RATE_TST, rate_constant_mol_m2_s=1.0e-5, density_kg_m3=2700,
        note="工程近似：不建模氧化铝钝化膜，实际常更慢"),
    "agno3_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 12.7, 1.3e-5, density_kg_m3=4350,
        note="易溶盐，传质控制"),
    "kmno4_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 0.40, 1.3e-5, density_kg_m3=2703,
        note="20℃溶解度约 0.40 M，传质控制"),
    "i2_s": DissolutionKinetics(
        kinetics.RATE_MASS_TRANSFER, 1.34e-3, 1.0e-5, density_kg_m3=4930,
        note="溶解度约 1.34e-3 mol/L，传质控制"),
    "c_s": DissolutionKinetics(
        kinetics.RATE_TST, rate_constant_mol_m2_s=1.0e-12, density_kg_m3=2260,
        note="石墨常温几乎惰性，取极小的表面速率"),
}


def solid_kinetics(key: str) -> DissolutionKinetics:
    """取某固体的动力学参数；未登记就硬失败，绝不静默用默认值。"""
    try:
        return SOLID_KINETICS[str(key)]
    except KeyError as exc:
        raise KeyError(
            f"固体 {key!r} 没有登记溶解动力学参数；"
            f"可选 {sorted(SOLID_KINETICS)}") from exc


def solid_kinetics_for_phase(phase_name: str) -> DissolutionKinetics:
    s = solid_substance_for_phase(phase_name)
    if s is None:
        raise KeyError(f"相名 {phase_name!r} 没有对应物质定义")
    return solid_kinetics(s.key)


# ----------------------------------------------------------------------
# 化学式 → 元素计量（供"溶解多少摩尔就注入多少元素"）
# ----------------------------------------------------------------------
_SUBSCRIPT_TABLE = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


def _read_number(text: str, i: int) -> Tuple[float, int]:
    start = i
    while i < len(text) and (text[i].isdigit() or text[i] == "."):
        i += 1
    if i == start:
        return 1.0, i
    return float(text[start:i]), i


def _parse_formula_group(text: str, i: int = 0) -> Tuple[Dict[str, float], int]:
    counts: Dict[str, float] = {}
    while i < len(text):
        ch = text[i]
        if ch == "(":
            sub, i = _parse_formula_group(text, i + 1)
            if i >= len(text) or text[i] != ")":
                raise ValueError(f"化学式括号不匹配: {text!r}")
            mult, i = _read_number(text, i + 1)
            for elem, amount in sub.items():
                counts[elem] = counts.get(elem, 0.0) + amount * mult
        elif ch == ")":
            # 把 i 留在右括号上：由调用方负责吃掉 ')' 并读取括号后的倍数。
            # （返回 i+1 会让调用方永远看不到 ')'，任何括号化学式都报不匹配。）
            return counts, i
        elif ch.isupper():
            m = _ELEMENT_RE.match(text, i)
            if not m:
                raise ValueError(f"化学式元素名非法: {text!r} @ {i}")
            elem = m.group(0)
            i = m.end()
            mult, i = _read_number(text, i)
            counts[elem] = counts.get(elem, 0.0) + mult
        else:
            raise ValueError(f"化学式含无法解析的字符 {ch!r}: {text!r}")
    return counts, i


def _parse_formula_part(part: str) -> Dict[str, float]:
    part = part.strip().translate(_SUBSCRIPT_TABLE)
    if not part:
        return {}
    mult, i = _read_number(part, 0)
    counts, end = _parse_formula_group(part, i)
    if end != len(part):
        raise ValueError(f"化学式片段未解析完: {part!r}")
    return {elem: amount * mult for elem, amount in counts.items()}


@functools.lru_cache(maxsize=None)
def formula_elements(formula: str) -> Dict[str, float]:
    """把化学式解析成元素计量，支持括号与结晶水（· 分隔）。

    例：CaSO₄·2H₂O -> {'Ca':1,'S':1,'O':6,'H':4}
        CaMg(CO₃)₂ -> {'Ca':1,'Mg':1,'C':2,'O':6}
    """
    text = str(formula).strip()
    if not text:
        raise ValueError("空化学式")
    total: Dict[str, float] = {}
    for part in text.replace(".", "·").split("·"):
        for elem, amount in _parse_formula_part(part).items():
            total[elem] = total.get(elem, 0.0) + amount
    if not total:
        raise ValueError(f"化学式解析为空: {formula!r}")
    return total


# CaO 例外：它在水里按 1:1 定量水化成 Ca(OH)2（见 Substance.note），
# 所以注入的是 Portlandite 的计量，而不是 CaO 的 Ca+O。
_DERIVED_FORMULA_OVERRIDES: Dict[str, str] = {
    "cao_s": "Ca(OH)2",
}


@functools.lru_cache(maxsize=None)
def aqueous_elements(key: str) -> Dict[str, float]:
    """某固体溶解 1 mol 时进入液相的元素的摩尔数。

    包含结晶水：PHREEQC 的 H/O 是元素总量，水合物的 H2O 也必须计入，
    否则溶液会被算成"缺水"（实测探针 probe_phase_vs_inject 已验证：
    按完整计量注入与平衡相溶解的 pH/元素总量逐位一致）。
    """
    substance = substance_by_key(key)
    if substance.phase != PHASE_SOLID:
        raise ValueError(f"{key!r} 不是固相")
    formula = _DERIVED_FORMULA_OVERRIDES.get(key, substance.formula)
    elements = formula_elements(formula)
    unknown = set(elements) - {
        'H', 'O', 'C', 'Ca', 'Mg', 'Na', 'K', 'Fe', 'Mn', 'Al',
        'Ba', 'Sr', 'Si', 'Cl', 'S', 'N', 'B', 'P', 'F', 'Li',
        'Br', 'Zn', 'Cd', 'Pb', 'Cu', 'I', 'Ag',
    }
    if unknown:
        raise ValueError(
            f"{substance.name} 的化学式 {substance.formula!r} 含数据库不认识的元素 "
            f"{sorted(unknown)}")
    return dict(elements)


def aqueous_elements_for_phase(phase_name: str) -> Dict[str, float]:
    s = solid_substance_for_phase(phase_name)
    if s is None:
        raise KeyError(f"相名 {phase_name!r} 没有对应物质定义")
    return aqueous_elements(s.key)