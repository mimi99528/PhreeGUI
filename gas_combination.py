"""气-气化合通道：两种气体在同一格里撞上就变成第三种东西（并放热/出烟）。

为什么要有这一层：本模型的气体只有"输运 + 燃烧抢氧"两条路，PHREEQC 那侧只认
水溶液平衡和它自己的 GAS_PHASE 组分。于是中学化学里最醒目的一组现象在模型里
根本不存在——
  · H2 + Cl2 光照/点燃 → 2 HCl（安静燃烧，苍白色火焰，瓶口白雾）
  · NH3 + HCl → NH4Cl(s)（两根玻璃棒靠近就生成可见白烟，不用点火）
两者都不是"燃烧"（不靠 O2，也不该被 O2 浓度调制），所以不能塞进 combustion.FUELS，
也不该指望 PHREEQC 自发跑出来：PHREEQC 跑的是热力学平衡，常温下 NH3(g) 与 HCl(g)
共存是它的稳态，动力学屏障要由这一层显式给。

口径（每条都写死来源，>0 放热、<0 吸热）：
  H2 + Cl2 -> 2 HCl    ΔH = 2×ΔHf(HCl,g) = 2×(−92.31) = −184.6 kJ/mol(H2)
                        链式反应，暗处常温几乎不动，点亮/光照后爆炸式完成，
                        所以 min_temp_c 取 200 ℃（明火/热丝）以上才走量。
  NH3 + HCl -> NH4Cl   ΔH = ΔHf(NH4Cl,g) − ΔHf(NH3,g) − ΔHf(HCl,g)
                        = (−176.4) − (−45.9) − (−92.31) = −38.2 kJ/mol
                        常温即可，速率快（真实实验秒级成烟），生成的是固体气溶胶，
                        这就是"白烟"。烟粒不是晶体相库存，落定后才算 Salammoniac。

两条通道的 k 都取"比扩散快"的量级（气相实测值本来就是 1e6~1e11 M⁻¹s⁻¹ 这一档），
于是烟带/火焰的位置由**扩散和温度场**决定，不是由这个常数调出来的——这正是
真实实验里看到的：移动的是气体，不是反应本身。

边界与契约：纯 Python，不碰 PHREEQC / Taichi / UI。输入是"本格有哪些气体分子、
多少摩尔、孔隙气体积多少升、温度多少℃"，输出是"这一格吃掉多少、吐出什么"，扣账由调用方
（coupled_simulation）做，因为扣哪本账（气泡库存 vs 孔隙薄层 vs 顶空）是它的职责。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

@dataclass(frozen=True)
class CombinationSpec:
    """一种气-气化合通道。系数全部按配平式写，速率是唯二可调的经验量。"""

    key: str
    label: str
    # [(气体组分名, 系数)]，至少两项；名字用 PHREEQC/substances 的组分名，含 "(g)"
    reactants: Tuple[Tuple[str, float], ...]
    gas_products: Tuple[Tuple[str, float], ...] = ()
    # 固体气溶胶产物：[(相名, 系数)]，先按"烟"记，沉降后进固相库存
    smoke_products: Tuple[Tuple[str, float], ...] = ()
    heat_j_per_mol: float = 0.0          # 每摩尔反应进度，>0 放热
    rate_molar_per_s: float = 1.0e8      # 二级速率常数 (mol/L)^-1 s^-1
    min_temp_c: float = 25.0
    smoke: bool = False                  # 本反应是否产生可见烟（GUI 提示用）
    note: str = ""

    def extent(self, moles_by_species: Mapping[str, float],
               gas_volume_l: float, temp_c: float) -> float:
        """这一格这一秒钟能走多少摩尔反应进度（mol/s），0 表示不动。

        浓度必须用**孔隙气体积**（mol/L），和 gas_transport 的扩散口径同一个数：
        气相反应发生在气相里，拿水量当体积会把浓度低估三四个数量级，白烟就永远
        出不来。格子被水灌满（气空间为 0）时不反应——那些分子已经在水里了。
        extent = k·Πc_i·V，量纲回来就是 mol/s；任一反应物耗尽即停，
        绝不会给出扣不掉的负库存。
        """
        if float(temp_c) < self.min_temp_c:
            return 0.0
        volume = float(gas_volume_l)
        if volume <= 0.0:
            return 0.0
        rate = float(self.rate_molar_per_s)
        for name, coeff in self.reactants:
            moles = float(moles_by_species.get(name, 0.0) or 0.0)
            if moles <= 0.0:
                return 0.0
            rate *= moles / volume
        rate *= volume
        # 进度不能超过任何一方的可用摩尔数
        for name, coeff in self.reactants:
            rate = min(rate,
                       float(moles_by_species.get(name, 0.0) or 0.0) / float(coeff))
        return max(0.0, rate)


# 键 = 通道名；组分名必须和 substances/YAML 的 gas_components 一致，
# 否则调用方在库存里找不到，反应永远不会发生。
COMBINATIONS: Dict[str, CombinationSpec] = {}


def register(key: str, **kwargs) -> CombinationSpec:
    """登记/覆盖一条通道。YAML 回填走这里，同一 key 以 YAML 为准（内置表只是兜底）。"""
    spec = CombinationSpec(key=str(key), **kwargs)
    COMBINATIONS[spec.key] = spec
    return spec


register(
    "h2_cl2",
    label="氢气在氯气中燃烧",
    reactants=(("H2(g)", 1.0), ("Cl2(g)", 1.0)),
    gas_products=(("HCl(g)", 2.0),),
    heat_j_per_mol=184620.0,     # 2×92.31 kJ/mol，ΔHf(HCl,g) NIST
    # 链式反应：暗处常温几乎不动（混合气可放数天），一过 min_temp_c 就是爆炸式
    # 完成。气相链反应的表观 k 随引发方式变几个数量级，这里取 1e6 M^-1 s^-1：
    # 1 atm 下 c≈0.02 M，rate=1e6·c²=400 mol/(L·s) 已经大到被"本格还剩多少摩尔"
    # 封顶，等于"一旦热了就在这一步烧完"。所以这个数只保证点火即烧完，
    # 火焰前沿走到哪由温度场和扩散决定，不靠调它。
    rate_molar_per_s=1.0e6,
    min_temp_c=200.0,
    note="苍白色火焰 + 瓶口白雾；常温暗处不反应，故 min_temp_c=200 ℃。",
)
register(
    "nh3_hcl",
    label="氨与氯化氢生成氯化铵白烟",
    reactants=(("NH3(g)", 1.0), ("HCl(g)", 1.0)),
    smoke_products=(("Salammoniac", 1.0),),
    heat_j_per_mol=38200.0,      # −176.4 −(−45.9) −(−92.31) = −38.2 kJ/mol，放热取正
    # 实测双分子 k ≈ (1–4)e-10 cm³·分子⁻¹·s⁻¹ = 6e10~2e11 M⁻¹s⁻¹（室温和 HCl
    # uptake 文献同一量级），比任何扩散都快，所以"两棒靠近立即成烟"的烟带位置
    # 由扩散决定、不由 k 决定。取 1e10（该区间下限）已足够让同一格里的
    # NH3 与 HCl 一步内互相吃光，正好复现"扩散控制的烟带"。
    rate_molar_per_s=1.0e10,
    min_temp_c=0.0,
    smoke=True,
    note="不点火、常温即可；产物是固体气溶胶（烟粒），落定后才是 Salammoniac 相。",
)


@dataclass(frozen=True)
class CombinationResult:
    """一条通道在一格里的结算结果（调用方照单扣账）。"""

    key: str
    extent_mol: float
    consumed: Tuple[Tuple[str, float], ...]
    gas_products: Tuple[Tuple[str, float], ...]
    smoke_products: Tuple[Tuple[str, float], ...]
    heat_j: float


def step_cell(moles_by_species: Mapping[str, float], gas_volume_l: float,
              temp_c: float, dt: float,
              channels: Optional[Sequence[str]] = None) -> List[CombinationResult]:
    """对一格跑一遍全部通道，返回每条纹据；库存本身不改（由调用方扣）。

    通道之间会抢同一种气体（NH3 与 H2 都可能在同一格和 HCl/Cl2 撞上），所以这里
    按"已扣掉前面通道消耗"的余量顺序结算，保证同一份气体不会被两条通道重复花掉。
    """
    available: Dict[str, float] = {
        str(name): float(moles or 0.0) for name, moles in moles_by_species.items()}
    results: List[CombinationResult] = []
    for key in (channels if channels is not None else sorted(COMBINATIONS)):
        spec = COMBINATIONS[str(key)]
        extent = spec.extent(available, gas_volume_l, temp_c) * float(dt)
        if extent <= 0.0:
            continue
        consumed = []
        for name, coeff in spec.reactants:
            used = extent * float(coeff)
            consumed.append((name, used))
            available[name] = max(0.0, available.get(name, 0.0) - used)
        results.append(CombinationResult(
            key=spec.key,
            extent_mol=extent,
            consumed=tuple(consumed),
            gas_products=tuple((name, extent * float(coeff))
                               for name, coeff in spec.gas_products),
            smoke_products=tuple((name, extent * float(coeff))
                                 for name, coeff in spec.smoke_products),
            heat_j=extent * float(spec.heat_j_per_mol)))
    return results


def smoke_channels() -> Tuple[str, ...]:
    """会产生可见烟的通道，GUI 用来出提示。"""
    return tuple(sorted(k for k, v in COMBINATIONS.items() if v.smoke))


def may_react(moles_by_species: Mapping[str, float]) -> bool:
    """这格里有没有任何一种化合原料？没有就直接跳过，别为 1000 个空格建表。

    每帧对全部单元跑一遍，但绝大多数格只有空气；化合涉及的组分一共四五种，
    交集一查就空，比拷贝一份库存便宜得多。通道是运行时登记的（YAML 回填），
    所以这里每次现算，不缓存成模块常量。
    """
    for spec in COMBINATIONS.values():
        for name, _coeff in spec.reactants:
            if float(moles_by_species.get(name, 0.0) or 0.0) > 0.0:
                return True
    return False
