"""固体氧化剂的"化合氧"账本：谁能供氧、能供多少、供完剩下什么。

为什么必须有这本账：
  本模型的火焰原先只能吃气相里的氧（单元孔隙薄层 + 容器顶空）。一个 8 mm
  单元的气空间在 1 atm 下只有 4.4e-6 mol O2，而 1 g 黑火药需要约 9e-3 mol
  氧——差三个数量级。真实黑火药能自持燃烧靠的是 KNO3 把晶格里的氧直接交给
  紧贴着的碳/硫，不是靠空气渗进孔隙。没有这本账，模型里的黑火药只能"闪一下
  就灭"，硝糖在 300 °C 根本烧不起来。

"可供氧"有三种互不兼容的含义，混用必错，本模块只记第一种：
  A 自分解放 O2：加热固体，O2 进气相。ENDPOINT 与 YAML 的 decomposition 块同一套，
    所以这本账和热分解动力学不会对不上。
  B 被强还原剂夺氧（Fe2O3 到 Fe 是 1.5，到 Fe3O4 只有 0.167）：值随还原终点变，
    只在铝热这类场景成立。本模块对 Hematite 和 Niter 按 B 记（燃料语境：旁边
    就是碳/糖这类燃料），其余按 A。
  C 含氧但不放氧：CaCO3 的 CO2、石膏的 2 个结晶水，一律 0，不进账本。

每摩尔氧化剂记录三件事（数字来自配平方程式，不是拟合）：
  o2_per_mol   最多交出多少摩尔 O2
  residue      交出这些氧之后剩下什么相（系数按方程式，MnO2 那条是 0.5 Mn2O3）
  heat_j_per_mol  交氧这一步的焓，>0 放热、<0 吸热。燃烧层已经按燃料的 ΔHc 记过
               一次热，这里只补"把氧从晶格里挖出来"的成本或收益：KNO3 要 −124.8
               kJ/mol（所以硝酸钾推进剂比纯氧烧得凉），KClO3 反而 +38.8 kJ/mol。

两个取氧口径共用同一份"含氧势"，扣账都会把固体摩尔数就地减掉并生成登记过的
残渣，所以不会双计——谁先扣谁得，扣完为止：
  · 热分解：YAML 的 decomposition 块，受温度与 Arrhenius 控制，放出的氧先落在
    **本格**孔隙薄层里（coupled_simulation._add_gas_product），于是 KNO3 分解的
    氧能直接喂本格的火，而不是立刻逃逸到顶空。
  · 接触还原（本模块 available/withdraw）：粉末磨在一起就是直接接触，不受气相
    分压限制。这才是"硝糖 300 °C 也能烧""黑火药在密闭罐里照样炸"的原因。

边界与契约：纯 Python，不碰 PHREEQC / Taichi / UI。键是 substances.py 里的
**相名**（Niter、KMnO4、Pyrolusite、Hematite…），因为单元库存 `_solid_phase_moles`
用的就是相名；用物质 key 就得再来一层映射，多一处出错点。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class OxidizerSpec:
    """一种固体氧化剂的供氧能力（全部来自配平方程式）。"""

    phase: str
    substance_key: str
    o2_per_mol: float
    # [(残渣相名, 每摩尔氧化剂生成多少摩尔残渣)]，系数取自配平式
    residue: Tuple[Tuple[str, float], ...] = ()
    # 被还原的难易：数字小的先被燃料夺氧（高氯酸盐 > 高锰酸盐 > 硝酸盐 > 氧化物）
    contact_rank: int = 2
    heat_j_per_mol: float = 0.0
    label: str = ""
    note: str = ""


# 键 = PHREEQC/substances.py 的相名。以下每一条都按配平式核对过：
#   2 KMnO4 -> K2MnO4 + MnO2 + O2      0.5 O2/mol；~240 °C 那一级。
#       焓按 Hess 只有 ≈−12 kJ/mol（微放热），且 DSC 文献普遍报吸热峰——符号本身
#       就有冲突，所以这里不押大数：量级 12 kJ/mol，误差 ±10。曾经按"氧化还原
#       应该放热"的直觉写了 80 kJ/mol，等于每 kg 高锰酸钾白送 0.5 MJ 热源。
#   2 KNO3 -> K2O + N2 + 2.5 O2         1.25 O2/mol，B 口径（燃料语境）：
#       旁边有碳/糖时 N 一路到 N2、K 落到 K2O/K2S，这才是炮药与硝糖真正的供氧
#       量级。吸热 312.8 kJ/mol = 0.5·ΔHf(K2O,−363.7) − ΔHf(KNO3,−494.6)。
#       单纯加热（无燃料）只到第一级 2KNO3->2KNO2+O2（0.5 O2，~400 °C，吸热
#       124.8），那条写在 YAML 的 decomposition 里。两条通道抢同一份 KNO3 库存，
#       同格有燃料时热解放氧那条会被跳过（coupled_simulation.
#       _oxygen_held_for_nearby_fuel），否则火焰温度下 Arrhenius 瞬间抢完，
#       产量永远停在 0.5。改任何一条都要同时看另一条的 note。
#       有硫时 K 更可能落 K2S（上限 1.5 O2/mol），库里无 K2S 相，取 1.25 作折中。
#   2 MnO2 -> Mn2O3 + 0.5 O2           0.25 O2/mol；530–600 °C。吸热 40.5 kJ/mol。
#       注意残渣系数是 0.5，不是 1.0（写成 1.0 就不平 Mn）。
#   Fe2O3 -> 2 Fe + 1.5 O2             1.5 O2/mol，B 口径：只有 Al/Mg 这类强还原剂
#       才到得了这个终点（铝热 ΔH −851.5 kJ/mol Al2O3）；库内 Fe 相真实存在。
#       单加热到 1400 °C 只到 Fe3O4（0.167），那条留在 YAML 的 decomposition 里。
#
# 暂未登记（缺相，登记了化学侧也建不起来）：KClO4/KClO3（库里无 ClO4-/ClO3- 主物种）、
# K2Cr2O7（库里没有 Cr）、PbO2 与 HgO（无对应氧化物相，且 Hg 元素整条缺失）。
OXIDIZERS: Dict[str, OxidizerSpec] = {}


def _register(spec: OxidizerSpec) -> None:
    OXIDIZERS[spec.phase] = spec


_register(OxidizerSpec(
    "KMnO4", "kmno4_s", 0.5, (("K2MnO4", 0.5), ("Pyrolusite", 0.5)),
    1, 12000.0, label="高锰酸钾供氧",
    note="2KMnO4->K2MnO4+MnO2+O2；首级焓符号文献冲突，量级 ±10 kJ/mol"))
_register(OxidizerSpec(
    "Niter", "kno3_s", 1.25, (("K2O", 0.5),),
    2, -312800.0, label="硝酸钾供氧",
    note="燃料语境 B 口径 2KNO3->K2O+N2+2.5O2；单纯加热走 decomposition 的"
         "第一级 0.5 O2/残渣 KNO2，两条通道共用同一份库存但产量不同"))
_register(OxidizerSpec(
    "Pyrolusite", "mno2_s", 0.25, (("Mn2O3", 0.5),),
    3, -40500.0, label="二氧化锰供氧",
    note="2MnO2->Mn2O3+0.5O2，530–600 °C；>900 °C 那级累计 0.333 不建模"))
_register(OxidizerSpec(
    "Hematite", "fe2o3_s", 1.5, (("Fe", 2.0),),
    4, -824200.0, label="氧化铁供氧",
    note="B 口径：Fe2O3->2Fe+1.5O2，只在 Al/Mg 等强还原剂面前成立"))


def register(phase: str, substance_key: str, o2_per_mol: float,
             residue: Sequence[Tuple[str, float]],
             contact_rank: int = 2, heat_j_per_mol: float = 0.0,
             label: str = "", note: str = "") -> OxidizerSpec:
    """登记/覆盖一种氧化剂（YAML 加载器回填用，同一相名以 YAML 为准）。"""
    pairs = tuple((str(name), float(coeff)) for name, coeff in residue or ())
    spec = OxidizerSpec(str(phase), str(substance_key), float(o2_per_mol),
                        pairs, int(contact_rank), float(heat_j_per_mol),
                        str(label), str(note))
    _register(spec)
    return spec


def spec_for_phase(phase: str) -> Optional[OxidizerSpec]:
    return OXIDIZERS.get(str(phase))


def is_oxidizer(phase: str) -> bool:
    return str(phase) in OXIDIZERS


def phases() -> Tuple[str, ...]:
    return tuple(sorted(OXIDIZERS))


def available_o2(inventories: Sequence[Mapping[str, float]]) -> float:
    """这些单元库存里总共还锁着多少摩尔可供氧。只读不扣，可反复查。"""
    total = 0.0
    for inventory in inventories:
        for phase, moles in (inventory or {}).items():
            spec = OXIDIZERS.get(str(phase))
            if spec is not None and moles > 0.0:
                total += float(moles) * spec.o2_per_mol
    return total


@dataclass
class OxygenWithdrawal:
    """一次取氧的明细：谁被夺了多少氧、生成什么残渣、吸/放多少热。"""

    o2_moles: float = 0.0
    # [(氧化剂相名, 消耗摩尔数, 残渣相名, 残渣摩尔数)]，一条消耗可对应多条残渣
    consumed: List[Tuple[str, float, str, float]] = field(default_factory=list)
    heat_j: float = 0.0


def withdraw(oxygen_moles: float,
             inventories: Iterable[Mapping[str, float]]) -> OxygenWithdrawal:
    """从这些库存里取出指定摩尔数的氧，按"谁先被还原"的顺序扣。

    就地扣减库存、就地追加残渣（残渣可能是多相、系数不为 1，所以逐条列出）。
    取不满就只给取到的那么多——调用方据此知道"氧不够"，火该慢下来。
    """
    want = max(0.0, float(oxygen_moles))
    pools = [inv for inv in inventories if inv]
    result = OxygenWithdrawal()
    if want <= 0.0 or not pools:
        return result
    # 先扣最容易交出氧的相（contact_rank 小），同秩内先扣量大的，避免
    # "一点点高氯酸钾被留在最后浪费掉"这种不真实的分配。
    entries = []
    for index, inventory in enumerate(pools):
        for phase, moles in list(inventory.items()):
            spec = OXIDIZERS.get(str(phase))
            if spec is None or float(moles) <= 0.0:
                continue
            entries.append((spec.contact_rank, -float(moles), index,
                            str(phase), spec))
    entries.sort()
    for _, _, index, phase, spec in entries:
        if want <= 1.0e-18:
            break
        inventory = pools[index]
        have = float(inventory.get(phase, 0.0))
        if have <= 0.0:
            continue
        used = min(have, want / spec.o2_per_mol)
        if used <= 0.0:
            continue
        left = have - used
        if left <= 1.0e-15:
            inventory.pop(phase, None)
        else:
            inventory[phase] = left
        gained = used * spec.o2_per_mol
        result.o2_moles += gained
        result.heat_j += used * spec.heat_j_per_mol
        for residue_phase, coeff in spec.residue:
            result.consumed.append(
                (phase, used, residue_phase, used * float(coeff)))
        want -= gained
    return result
