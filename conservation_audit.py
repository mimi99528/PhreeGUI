"""元素守恒审计：把"整杯里每种元素现在有多少"和"进来多少、出去多少"对账。

为什么要有它
------------
水相由 PHREEQC 严格守恒，但固相溶解、气泡传质、热分解、燃烧、挥发、蒸发、
扩散、重新播种……全是 Python 侧各自记账，库存散在七八个容器里。任何一处
少扣、多加、截断负数、换算体积口径不一致，都会让元素凭空出现或消失，而界面
上只会表现为"pH 有点怪"。本模块只**观察**，不改任何状态：

    期望量 = 基线 + Σ投放(输入) − Σ离开烧杯(输出)
    实际量 = Σ 各库存里的该元素
    漂移   = 实际量 − 期望量

漂移不为零就说明某个环节在记假账；按库存分项（`stores`）和按来源分项
（`inputs` / `outputs`）一起看，能缩到具体环节。

口径
----
* 只审 H、O 以外的元素（以及 PHREEQC 的 ``Charge``）。H/O 与水、蒸发、
  空气中的氧大量交换，这几条边界目前都没有逐元素记账，审它们只会得到
  永远报警的噪声。C、N、S、Cl、金属等才是"会不会凭空多出来"的关键。
* 蔗糖/淀粉在 PHREEQC 里是整分子拟组分（``Sucrose``/``Starch``），审计一律
  换回真实元素（C₁₂H₂₂O₁₁ / C₆H₁₀O₅），这样"糖烧成 CO₂"才能对上 C 的账。
* 水相量 = Σ 活跃粒子 [浓度(mol/L) × 每粒子水体积(L) × (1 − 所在单元蒸发比例)]，
  与 ``_chem_cell_water_liters`` 喂给 PHREEQC 的口径完全一致；不读
  SelectedOutput，所以化学步没收敛时也能审。
* 开口容器排到环境的气体按物种记在 ``VesselModel.vented_gas_by_species``，
  作为"输出"；密封容器顶空是库存的一部分。

本模块不 import ``coupled_simulation``（避免环引用），只按属性名读它。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np

import combustion
import substances

# 不审的"元素"：与水/空气的交换没有逐元素边界账，见模块说明。
EXCLUDED_ELEMENTS = frozenset({"H", "O", "Charge"})

# 默认容差：相对 1%，绝对 1e-12 mol（浮点与痕量噪声）。
DEFAULT_REL_TOL = 1.0e-2
DEFAULT_ABS_TOL = 1.0e-12

# 标为"可疑"的输出：不是真实的边界通量，而是模型里某个操作把物质抹掉了。
# 它们会让守恒等式成立，但会在报告里单独亮出来——这正是要找的漏账点。
SUSPICIOUS_OUTPUT_PREFIX = "lost:"

# PHREEQC 拟组分 → 真实化学式（取自物质库，避免两处各写一份）。
_PSEUDO_COMPONENT_KEYS = {"Sucrose": "sucrose_s", "Starch": "starch_s"}

_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")
_GAS_SUFFIX_RE = re.compile(r"\(g\)$")
_formula_cache: Dict[str, Dict[str, float]] = {}


# ----------------------------------------------------------------------
# 名字 → 元素计量
# ----------------------------------------------------------------------
def _checked(elements: Mapping[str, float]) -> Dict[str, float]:
    return {str(e): float(n) for e, n in elements.items()
            if e not in EXCLUDED_ELEMENTS and float(n) != 0.0}


def component_elements(name: str) -> Dict[str, float]:
    """PHREEQC 组分名（Ca、C、Sucrose…）→ 1 mol 该组分含的受审元素。"""
    key = str(name)
    if key in _formula_cache:
        return _formula_cache[key]
    if key in EXCLUDED_ELEMENTS:
        result: Dict[str, float] = {}
    elif key in _PSEUDO_COMPONENT_KEYS:
        formula = substances.substance_by_key(_PSEUDO_COMPONENT_KEYS[key]).formula
        result = _checked(substances.formula_elements(formula))
    elif _ELEMENT_RE.match(key):
        result = {key: 1.0}
    else:
        # 带价态的组分（如 "N(-3)"）按元素名归并。
        base = key.split("(", 1)[0]
        result = {base: 1.0} if _ELEMENT_RE.match(base) else _checked(
            substances.formula_elements(key))
    _formula_cache[key] = result
    return result


def gas_elements(name: str) -> Dict[str, float]:
    """气体名（"CO2(g)" 或容器侧去掉后缀的 "CO2"）→ 受审元素计量。"""
    key = "gas:" + str(name)
    if key not in _formula_cache:
        formula = _GAS_SUFFIX_RE.sub("", str(name).strip())
        _formula_cache[key] = _checked(substances.formula_elements(formula))
    return _formula_cache[key]


def solid_phase_elements(phase_name: str,
                         substance_key: Optional[str] = None) -> Dict[str, float]:
    """固相（或分解残渣）名 → 受审元素计量；用化学式，不用拟组分。"""
    key = f"solid:{phase_name}:{substance_key or ''}"
    if key in _formula_cache:
        return _formula_cache[key]
    substance = (substances.substance_by_key(substance_key) if substance_key
                 else substances.solid_substance_for_phase(str(phase_name)))
    # 残渣（K2MnO4、Na2CO3 等）在物质库里没有对应相：名字本身就是化学式。
    formula = substance.formula if substance is not None else str(phase_name)
    result = _checked(substances.formula_elements(formula))
    _formula_cache[key] = result
    return result


def liquid_fuel_elements(fluid_type: int) -> Dict[str, float]:
    """液相燃料（乙醇、醋酸）1 mol 的受审元素计量；非燃料返回空。"""
    spec = combustion.LIQUID_FUEL_BY_FLUID_TYPE.get(int(fluid_type))
    if spec is None:
        return {}
    return _checked(substances.formula_elements(spec.formula))


def _accumulate(target: Dict[str, float], elements: Mapping[str, float],
                moles: float) -> None:
    amount = float(moles)
    if amount == 0.0 or not math.isfinite(amount):
        return
    for element, coeff in elements.items():
        target[element] = target.get(element, 0.0) + float(coeff) * amount


def add_element_maps(*maps: Mapping[str, float]) -> Dict[str, float]:
    total: Dict[str, float] = {}
    for m in maps:
        _accumulate(total, m, 1.0)
    return total


# ----------------------------------------------------------------------
# 账本：基线 + 输入 + 输出
# ----------------------------------------------------------------------
@dataclass
class ElementLedger:
    """跨越烧杯边界的元素流水账。只记录，不判断。"""

    baseline: Dict[str, float] = field(default_factory=dict)
    baseline_reason: str = "未设基线"
    inputs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    outputs: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @staticmethod
    def _add(book: Dict[str, Dict[str, float]], label: str,
             elements: Mapping[str, float], moles: float) -> None:
        amount = float(moles)
        if amount == 0.0 or not math.isfinite(amount) or not elements:
            return  # 不为"什么都没动"开空条目，否则报告里会出现空的可疑去向
        _accumulate(book.setdefault(str(label), {}), elements, amount)

    def add_input(self, label: str, elements: Mapping[str, float],
                  moles: float = 1.0) -> None:
        self._add(self.inputs, label, elements, moles)

    def add_output(self, label: str, elements: Mapping[str, float],
                   moles: float = 1.0) -> None:
        self._add(self.outputs, label, elements, moles)

    def set_baseline(self, totals: Mapping[str, float], reason: str) -> None:
        """以当前库存为新起点（初始化、重置、换容器之后调用），清空流水。"""
        self.baseline = {str(k): float(v) for k, v in totals.items()}
        self.baseline_reason = str(reason)
        self.inputs = {}
        self.outputs = {}

    def input_totals(self) -> Dict[str, float]:
        return add_element_maps(*self.inputs.values())

    def output_totals(self) -> Dict[str, float]:
        return add_element_maps(*self.outputs.values())

    def suspicious_outputs(self) -> Dict[str, Dict[str, float]]:
        return {label: dict(v) for label, v in self.outputs.items()
                if label.startswith(SUSPICIOUS_OUTPUT_PREFIX)}


# ----------------------------------------------------------------------
# 快照：按库存分项的元素总量
# ----------------------------------------------------------------------
def _per_particle_water_l(sim) -> float:
    # 与 CoupledSimulation._chem_cell_water_liters 同一口径：m³ × 1000 kg/m³ ≈ L。
    return float(sim.chem_field.particle_volume) * 1000.0


def aqueous_elements(sim) -> Dict[str, float]:
    """活跃且已播种的粒子里溶解的受审元素（mol）。"""
    total: Dict[str, float] = {}
    sol = getattr(sim, "_particle_solutions", None)
    ids = getattr(sim, "_row_ids", None)
    if sol is None or ids is None or len(ids) == 0 or not sim.comp_names:
        return total
    ids = np.asarray(ids, dtype=np.int64)
    n_rows = int(sol.shape[0])
    ids = ids[(ids >= 0) & (ids < n_rows)]
    ready = np.asarray(sim._particle_solution_ready[ids], dtype=bool)
    ids = ids[ready]
    if ids.size == 0:
        return total
    cells = np.asarray(sim._particle_cell_ids[ids], dtype=np.int64)
    evap = np.asarray(sim.thermal.evaporation_fraction(), dtype=np.float64)
    keep = np.ones(ids.size, dtype=np.float64)
    in_grid = (cells >= 0) & (cells < evap.size)
    keep[in_grid] = 1.0 - evap[cells[in_grid]]
    water_l = _per_particle_water_l(sim) * keep            # (N,)
    for col, name in enumerate(sim.comp_names):
        elements = component_elements(name)
        if not elements:
            continue
        moles = float(np.dot(sol[ids, col], water_l))
        _accumulate(total, elements, moles)
    return total


def liquid_fuel_elements_in(sim) -> Dict[str, float]:
    """按 particleId 记的液相燃料剩余份额（乙醇/醋酸）里的受审元素。"""
    total: Dict[str, float] = {}
    fracs = getattr(sim, "_liquid_fuel_fraction", None)
    types = getattr(sim, "_fluid_type_by_id", None)
    ids = getattr(sim, "_row_ids", None)
    if fracs is None or types is None or ids is None or len(ids) == 0:
        return total
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < fracs.shape[0])]
    volume_m3 = float(sim.chem_field.particle_volume)
    for type_int, spec in combustion.LIQUID_FUEL_BY_FLUID_TYPE.items():
        mask = (types[ids] == type_int) & (fracs[ids] > 0.0)
        if not np.any(mask):
            continue
        moles = float(np.sum(fracs[ids][mask])) * spec.moles_per_particle(volume_m3)
        _accumulate(total, liquid_fuel_elements(type_int), moles)
    return total


def _sum_inventories(inventories: Iterable[Mapping[str, float]],
                     to_elements) -> Dict[str, float]:
    total: Dict[str, float] = {}
    for inventory in inventories:
        for name, moles in inventory.items():
            _accumulate(total, to_elements(name), float(moles))
    return total


def store_snapshot(sim) -> Dict[str, Dict[str, float]]:
    """当前每个库存里各受审元素的摩尔数。键是库存名，便于定位漏账环节。"""
    stores: Dict[str, Dict[str, float]] = {
        "aqueous": aqueous_elements(sim),
        "pending_solution": _sum_inventories(
            sim._pending_solution_moles, component_elements),
        "solid": _sum_inventories(sim._solid_phase_moles, solid_phase_elements),
        "residue": _sum_inventories(sim._residue_moles, solid_phase_elements),
        "gas_bubbles": _sum_inventories(sim._gas_comp_moles, gas_elements),
        "gas_film": _sum_inventories(sim.gas_film.species_moles, gas_elements),
        "liquid_fuel": liquid_fuel_elements_in(sim),
    }
    if not sim.vessel.is_open:
        stores["headspace"] = _sum_inventories(
            [sim.vessel.gas_composition()], gas_elements)
    return {name: elems for name, elems in stores.items() if elems}


def total_elements(stores: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    return add_element_maps(*stores.values())


# ----------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------
@dataclass
class ElementRow:
    element: str
    baseline: float
    inputs: float
    outputs: float
    expected: float
    actual: float

    @property
    def drift(self) -> float:
        return self.actual - self.expected

    @property
    def scale(self) -> float:
        """相对漂移的分母：这个元素经手过的最大量（避免期望≈0 时除零）。"""
        return max(abs(self.expected), abs(self.actual),
                   abs(self.baseline) + abs(self.inputs))

    @property
    def rel_drift(self) -> float:
        s = self.scale
        return abs(self.drift) / s if s > 0.0 else 0.0

    def ok(self, rel_tol: float, abs_tol: float) -> bool:
        return abs(self.drift) <= abs_tol or self.rel_drift <= rel_tol


@dataclass
class AuditReport:
    rows: List[ElementRow]
    stores: Dict[str, Dict[str, float]]
    inputs: Dict[str, Dict[str, float]]
    outputs: Dict[str, Dict[str, float]]
    baseline_reason: str
    rel_tol: float = DEFAULT_REL_TOL
    abs_tol: float = DEFAULT_ABS_TOL

    @property
    def failing(self) -> List[ElementRow]:
        return [r for r in self.rows if not r.ok(self.rel_tol, self.abs_tol)]

    @property
    def suspicious(self) -> Dict[str, Dict[str, float]]:
        return {k: v for k, v in self.outputs.items()
                if k.startswith(SUSPICIOUS_OUTPUT_PREFIX)
                and any(abs(m) > self.abs_tol for m in v.values())}

    @property
    def ok(self) -> bool:
        return not self.failing and not self.suspicious

    def to_dict(self) -> Dict[str, object]:
        """给 stats / 日志用的紧凑形式（只含基本类型）。"""
        return {
            "ok": self.ok,
            "baseline_reason": self.baseline_reason,
            "failing": {r.element: {"expected": r.expected, "actual": r.actual,
                                    "drift": r.drift, "rel_drift": r.rel_drift}
                        for r in self.failing},
            "suspicious": self.suspicious,
            "max_rel_drift": max((r.rel_drift for r in self.rows), default=0.0),
        }

    def summary(self) -> str:
        """人读的一张表。"""
        lines = [f"元素守恒审计（基线：{self.baseline_reason}；"
                 f"容差 相对 {self.rel_tol:g} / 绝对 {self.abs_tol:g} mol）",
                 f"{'元素':<8}{'基线':>12}{'输入':>12}{'输出':>12}"
                 f"{'期望':>12}{'实际':>12}{'漂移':>12}{'相对':>9}  状态"]
        for r in self.rows:
            flag = "OK" if r.ok(self.rel_tol, self.abs_tol) else "漂移!"
            lines.append(
                f"{r.element:<8}{r.baseline:>12.4e}{r.inputs:>12.4e}"
                f"{r.outputs:>12.4e}{r.expected:>12.4e}{r.actual:>12.4e}"
                f"{r.drift:>12.3e}{r.rel_drift:>9.2%}  {flag}")
        for label, elems in self.suspicious.items():
            detail = ", ".join(f"{e}={m:.3e}" for e, m in sorted(elems.items()))
            lines.append(f"可疑去向 {label}: {detail}")
        if self.failing:
            lines.append("按库存分项（定位用）：")
            for store, elems in self.stores.items():
                detail = ", ".join(
                    f"{e}={elems[e]:.3e}" for e in sorted(elems)
                    if e in {r.element for r in self.failing})
                if detail:
                    lines.append(f"  {store}: {detail}")
        return "\n".join(lines)


def audit(sim, rel_tol: float = DEFAULT_REL_TOL,
          abs_tol: float = DEFAULT_ABS_TOL) -> AuditReport:
    """对 CoupledSimulation 做一次对账。纯读，不改任何状态。"""
    ledger: ElementLedger = sim.conservation_ledger
    stores = store_snapshot(sim)
    actual = total_elements(stores)
    ins = ledger.input_totals()
    outs = ledger.output_totals()
    vented = getattr(sim.vessel, "vented_gas_by_species", {}) or {}
    vented_elems = _sum_inventories([vented], gas_elements)
    outs = add_element_maps(outs, vented_elems)
    outputs = dict(ledger.outputs)
    if vented_elems:
        outputs["vented_to_environment"] = vented_elems

    elements = sorted(set(actual) | set(ins) | set(outs) | set(ledger.baseline))
    rows = []
    for e in elements:
        base = float(ledger.baseline.get(e, 0.0))
        i = float(ins.get(e, 0.0))
        o = float(outs.get(e, 0.0))
        rows.append(ElementRow(e, base, i, o, base + i - o,
                               float(actual.get(e, 0.0))))
    return AuditReport(rows=rows, stores=stores, inputs=dict(ledger.inputs),
                       outputs=outputs, baseline_reason=ledger.baseline_reason,
                       rel_tol=rel_tol, abs_tol=abs_tol)
