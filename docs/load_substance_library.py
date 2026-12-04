"""加载并校验 docs/substance_library.yaml，打印每种物质的「温度-速率」摘要。

用法（项目 venv 内已装 PyYAML）：
    ./.venv/Scripts/python.exe docs/load_substance_library.py
    ./.venv/Scripts/python.exe docs/load_substance_library.py 其它文件.yaml

校验内容：必填字段、phase/temperature_model/model 枚举、速率块结构。
摘要内容：分解一级速率常数与半衰期 @25/100/200℃、Antoine 蒸气压 @25℃、
亨利溶解度 @25 vs 60℃ 比、溶解活化能是否启用。
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:  # Windows 控制台默认 GBK，会让中文摘要乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

R_J_MOL_K = 8.314462618

# PyYAML(YAML 1.1) 只把带符号的 1.3e-5 当 float，2.0e12 会变成字符串。
# 这里统一把"看起来是数字"的字符串转成数值，用户填库时可随意写 2.0e12。
_NUM_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _coerce_numbers(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _coerce_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numbers(v) for v in obj]
    if isinstance(obj, str):
        text = obj.strip()
        if _NUM_RE.match(text):
            try:
                return float(text) if any(c in text for c in ".eE") else int(text)
            except ValueError:
                return obj
    return obj
PHASES = {"solid", "liquid", "gas"}
CAPABILITIES = {"exact", "solubility", "derived", "unsupported"}
DISSOLUTION_MODELS = {"mass_transfer", "calcite_pwp", "tst", "inert"}
VOLATILITY_MODELS = {"antoine", "power_law"}
SOURCES = {"phreeqc.dat", "merged", "custom"}

SAMPLE_T_C = [25.0, 100.0, 200.0, 400.0, 700.0, 1000.0, 1500.0]


def _arrhenius_k(a: float, ea: float, temp_c: float) -> float:
    tk = max(1.0, temp_c + 273.15)
    return a * math.exp(-ea / (R_J_MOL_K * tk))


def _half_life_s(k_s: float) -> float:
    return math.log(2.0) / k_s if k_s > 0 else math.inf


def _fmt_half_life(s: float) -> str:
    if not math.isfinite(s):
        return "∞"
    if s < 1.0:
        return f"{s * 1000:.0f} ms"
    if s < 120.0:
        return f"{s:.1f} s"
    if s < 7200.0:
        return f"{s / 60:.1f} min"
    if s < 172800.0:
        return f"{s / 3600.0:.1f} h"
    return f"{s / 86400.0:.1f} d"


def _antoine_bar(abc, temp_c: float) -> float:
    a, b, c = abc
    mmhg = 10.0 ** (a - b / (temp_c + c))
    return mmhg * (1.01325 / 760.0)


class Report:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def error(self, key: str, msg: str) -> None:
        self.errors.append(f"[{key}] {msg}")

    def warn(self, key: str, msg: str) -> None:
        self.warnings.append(f"[{key}] {msg}")


def validate_record(key: str, rec: dict, defaults: dict, rep: Report) -> None:
    for field in ("name", "formula", "phase", "molar_mass_g"):
        if field not in rec:
            rep.error(key, f"缺必填字段 {field!r}")
    phase = rec.get("phase")
    if phase not in PHASES:
        rep.error(key, f"phase={phase!r} 非法，应为 {sorted(PHASES)}")
    cap = rec.get("capability", "exact")
    if cap not in CAPABILITIES:
        rep.warn(key, f"capability={cap!r} 不在 {sorted(CAPABILITIES)}")

    phq = rec.get("phreeqc") or {}
    if phq.get("source") and phq["source"] not in SOURCES:
        rep.error(key, f"phreeqc.source={phq['source']!r} 非法")

    diss = rec.get("dissolution")
    if diss:
        model = diss.get("model")
        if model not in DISSOLUTION_MODELS:
            rep.error(key, f"dissolution.model={model!r} 非法")
        tm = diss.get("temperature_model")
        if tm not in {"arrhenius", "pwp", "constant"}:
            rep.error(key, f"dissolution.temperature_model={tm!r} 非法")
        if tm == "arrhenius" and not diss.get("arrhenius_ea_j_mol"):
            rep.warn(key, "dissolution 选了 arrhenius 但 ea=0：等同当前生产链路（不随 T）")
        if model == "mass_transfer" and not diss.get("solubility_mol_l"):
            rep.warn(key, "mass_transfer 缺 solubility_mol_l")
        if model == "tst" and not (diss.get("rate_constant_mol_m2_s")
                                   or diss.get("kd_m_s")):
            rep.warn(key, "tst 需要 rate_constant_mol_m2_s 或 kd_m_s")

    decomp = rec.get("decomposition")
    if decomp:
        if "activation_j_mol" not in decomp or "pre_exponential_s" not in decomp:
            rep.error(key, "decomposition 缺 activation_j_mol / pre_exponential_s")
        for env in ("wet", "dry"):
            if env not in decomp:
                rep.error(key, f"decomposition 缺 {env} 产物")
        masses = decomp.get("residue_molar_mass_g")
        if masses is not None and not isinstance(masses, dict):
            rep.error(key, "residue_molar_mass_g 需是 {残渣名: g/mol} 映射")

    top_masses = rec.get("residue_molar_mass_g")
    if top_masses is not None and not isinstance(top_masses, dict):
        rep.error(key, "residue_molar_mass_g 需是 {产物名: g/mol} 映射")

    vol = rec.get("volatility")
    if vol:
        model = vol.get("model")
        if model not in VOLATILITY_MODELS:
            rep.error(key, f"volatility.model={model!r} 非法")
        if model == "antoine":
            abc = vol.get("antoine_log10_mmhg")
            if not (isinstance(abc, list) and len(abc) == 3):
                rep.error(key, "antoine 需要 antoine_log10_mmhg=[a,b,c]")

    sub = rec.get("sublimation")
    if sub:
        if not sub.get("gas_name"):
            rep.error(key, "sublimation 缺 gas_name（升华产物必须是已登记的气体组分名）")
        abc = sub.get("antoine_log10_mmhg")
        if not (isinstance(abc, list) and len(abc) == 3):
            rep.error(key, "sublimation 需要 antoine_log10_mmhg=[a,b,c]（固相蒸气压）")
        else:
            p25 = _antoine_bar(abc, 25.0)
            if not (0.0 < p25 < 1.0):
                rep.warn(key, f"升华 P_sat(25℃)={p25:.3g} bar 不在 (0,1)："
                              "常温就该沸腾/液化的固体，Antoine 系数多半抄错了")
        dh = sub.get("delta_h_sub_j_mol")
        if dh is None or float(dh) <= 0.0:
            rep.error(key, "sublimation.delta_h_sub_j_mol 必须 >0（升华吸热，"
                           "登记为正数，代码侧按 −ΔH·n/dt 写进热源数组）")
        k = sub.get("transfer_coeff_per_bar_s")
        if k is None or float(k) <= 0.0:
            rep.error(key, "sublimation.transfer_coeff_per_bar_s 必须 >0")
        frac = sub.get("max_fraction_per_step")
        if frac is not None and not (0.0 < float(frac) <= 1.0):
            rep.error(key, f"sublimation.max_fraction_per_step={frac} 需落在 (0,1]")

    henry = rec.get("henry")
    if henry and henry.get("temperature_model") not in {"van_t_hoff", "constant"}:
        rep.error(key, f"henry.temperature_model={henry.get('temperature_model')!r} 非法")

    comb = rec.get("combustion")
    if comb:
        if "o2_per_mol" not in comb or "heat_j_per_mol" not in comb:
            rep.error(key, "combustion 缺 o2_per_mol / heat_j_per_mol")
        for req in ("ignition_c", "burn_rate_per_s"):
            if comb.get(req) is None:
                rep.warn(key, f"combustion 缺 {req}：FuelSpec 默认为 0"
                              "（永不自燃 / 烧速为零，等于没登记）")
        for blk in ("gas_products", "solid_products"):
            value = comb.get(blk)
            if value is not None and not isinstance(value, list):
                rep.error(key, f"combustion.{blk} 需是 [[名字, 摩尔数], ...]")
        tint = comb.get("flame_tint_rgb")
        if tint is not None and not (isinstance(tint, list) and len(tint) == 3):
            rep.error(key, "combustion.flame_tint_rgb 需是 [r, g, b] 三元组")

    ox = rec.get("oxidizer_oxygen")
    if ox:
        for req in ("o2_per_mol", "residue"):
            if ox.get(req) is None:
                rep.error(key, f"oxidizer_oxygen 缺 {req}")
        o2 = ox.get("o2_per_mol")
        if o2 is not None and not (0.0 < float(o2) <= 3.0):
            rep.error(key, f"oxidizer_oxygen.o2_per_mol={o2} 超出合理区间 (0,3]")
        rank = ox.get("contact_rank")
        if rank is not None and not (1 <= int(rank) <= 9):
            rep.warn(key, f"oxidizer_oxygen.contact_rank={rank} 不在 1..9")
        for item in ox.get("residue") or []:
            if not (isinstance(item, list) and len(item) == 2):
                rep.error(key, f"oxidizer_oxygen.residue 项 {item!r} 需是 [相名, 系数]")

    if phase == "liquid" and "fluid_type" not in rec:
        rep.warn(key, "液相缺 fluid_type（WATER_COMPOSITIONS 键）")
    if phase == "gas" and not rec.get("gas_components"):
        rep.warn(key, "气相缺 gas_components")


def _check_species_pairs(key: str, field: str, value, rep: Report) -> None:
    """[[组分名, 系数], ...] 的形状与符号检查；系数写 0 或负是笔误，不是化学。"""
    if not value:
        return
    if not isinstance(value, list):
        rep.error(key, f"{field} 需是 [[组分名, 系数], ...] 列表")
        return
    for item in value:
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            rep.error(key, f"{field} 项 {item!r} 需是 [组分名, 系数]")
            continue
        try:
            coeff = float(item[1])
        except (TypeError, ValueError):
            rep.error(key, f"{field} 的系数 {item[1]!r} 不是数")
            continue
        if coeff <= 0.0:
            rep.error(key, f"{field} 中 {item[0]!r} 的系数必须 >0，收到 {coeff}")


def validate_gas_combination(key: str, ch: dict, rep: Report) -> None:
    """顶层 gas_combinations 段的单条通道：两种气体 → 气体或烟粒。"""
    _check_species_pairs(key, "reactants", ch.get("reactants"), rep)
    if not isinstance(ch.get("reactants"), list) or len(ch.get("reactants") or []) < 2:
        rep.error(key, "reactants 需要至少两种气体（这是气-气化合，不是分解）")
    _check_species_pairs(key, "gas_products", ch.get("gas_products"), rep)
    _check_species_pairs(key, "smoke_products", ch.get("smoke_products"), rep)
    if not ch.get("gas_products") and not ch.get("smoke_products"):
        rep.error(key, "gas_products 与 smoke_products 至少要有一种产物")
    for field in ("heat_j_mol", "rate_molar_per_s", "min_temp_c"):
        if field in ch and not isinstance(ch[field], (int, float)):
            rep.error(key, f"{field}={ch[field]!r} 不是数")
    try:
        if float(ch.get("rate_molar_per_s") or 0.0) <= 0.0:
            rep.error(key, "rate_molar_per_s 必须 >0（缺省按 1e8 M⁻¹s⁻¹）")
    except (TypeError, ValueError):
        pass                                # 上面已报"不是数"
    if ch.get("smoke_products") and not ch.get("smoke"):
        rep.warn(key, "写了 smoke_products 但 smoke 不为 true，GUI 不会提示出烟")


def summarize(key: str, rec: dict) -> List[str]:
    lines: List[str] = [f"● {rec.get('name', key)}  [{key}]  phase={rec.get('phase')}"]
    decomp = rec.get("decomposition")
    if decomp:
        a = decomp["pre_exponential_s"]
        ea = decomp["activation_j_mol"]
        parts = []
        for t in SAMPLE_T_C:
            k = _arrhenius_k(a, ea, t)
            parts.append(f"{t:.0f}℃ t½={_fmt_half_life(_half_life_s(k))}")
        lines.append("  热分解 Arrhenius(Ea=%.0f J/mol, A=%.1e)" % (ea, a))
        for start in range(0, len(parts), 4):
            lines.append("    " + " | ".join(parts[start:start + 4]))
        heat = float(decomp.get("heat_j_mol") or 0.0)
        kind = "放热" if heat > 0 else ("吸热" if heat < 0 else "无热效应")
        parts = []
        for env in ("wet", "dry"):
            blk = decomp.get(env) or {}
            bits = []
            for label, fld in (("gas", "gas"), ("solids", "solids"),
                                 ("residue", "residue"), ("elem", "solution_elements")):
                items = blk.get(fld)
                if items:
                    bits.append(f"{label}:" + "+".join(
                        f"{n}×{float(m):g}" for n, m in items))
            if float(blk.get("vapor_mol") or 0.0):
                bits.append(f"H2O(g)×{float(blk['vapor_mol']):g}")
            parts.append(f"{env}=({', '.join(bits) if bits else '无'})")
        lines.append(f"  热分解 ΔH={heat:+.0f} J/mol（{kind}） " + " ".join(parts))
    if rec.get("h2o2_catalyst"):
        lines.append(f"  H2O2 催化 potency={rec['h2o2_catalyst'].get('potency_l_mol_s')} L/mol/s")
    self_dec = rec.get("h2o2_self_decomposition")
    if self_dec:
        a = self_dec["intrinsic_pre_exponential_s"]
        ea = self_dec["intrinsic_activation_j_mol"]
        k25 = _arrhenius_k(a, ea, 25.0)
        lines.append("  H2O2 本征分解 k(25℃)=%.2e/s t½=%s (催化项另加)" % (k25, _fmt_half_life(_half_life_s(k25))))
    vol = rec.get("volatility")
    if vol:
        if vol.get("model") == "antoine":
            p25 = _antoine_bar(vol["antoine_log10_mmhg"], 25.0)
            lines.append(f"  挥发 Antoine：P_sat(25℃)={p25:.4f} bar，k={vol.get('transfer_coeff_per_bar_s')}/bar/s")
        else:
            lines.append(f"  挥发 幂律：k={vol.get('transfer_coeff_per_bar_s')}/bar/s（分压随 T 升）")
    sub = rec.get("sublimation")
    if sub:
        abc = sub.get("antoine_log10_mmhg")
        row = " ".join(
            f"P_sat({t:g}℃)={_antoine_bar(abc, t):.4f}bar"
            for t in (25.0, 60.0, 100.0))
        lines.append(
            f"  升华 ΔH_sub={float(sub.get('delta_h_sub_j_mol') or 0.0):.0f} J/mol（吸热），"
            f"k={sub.get('transfer_coeff_per_bar_s')}/bar/s "
            f"max_frac={sub.get('max_fraction_per_step', 0.2)}")
        lines.append("  " + row)
    henry = rec.get("henry")
    if henry and henry.get("h298_mol_l_atm"):
        h298 = henry["h298_mol_l_atm"]
        a = henry.get("van_t_hoff_a_k", 0.0)
        def h(t):
            tk = t + 273.15
            return h298 * math.exp(a * (1.0 / tk - 1.0 / 298.15))
        ratio = h(25.0) / h(60.0) if h(60.0) else float("inf")
        lines.append(f"  亨利 H298={h298:.2e}，A={a:.0f}K：25℃溶解度是 60℃ 的 {ratio:.1f}×")
    diss = rec.get("dissolution")
    if diss:
        ea = diss.get("arrhenius_ea_j_mol", defaults_ea(diss))
        note = ("Arrhenius Ea=%.0f J/mol（随 T）" % ea) if ea else "速率常数与 T 无关（当前默认）"
        lines.append(f"  溶解 model={diss.get('model')}，温度形式：{note}")
    comb = rec.get("combustion")
    if comb:
        lines.append(f"  燃烧 自燃点={comb.get('ignition_c')}℃，烧速={comb.get('burn_rate_per_s')}/s，ΔHc={comb.get('heat_j_per_mol'):.3g} J/mol")
        solids = comb.get("solid_products")
        if solids:
            shown = " ".join(f"{n}×{m:g}" for n, m in solids)
            lines.append(f"  燃烧固体产物（先按相名解析，无相则退化为残渣）：{shown}")
        if comb.get("flame_temp_c") is not None:
            lines.append(f"  焰色 色温={comb.get('flame_temp_c')}℃ tint={comb.get('flame_tint_rgb')}")
    ox = rec.get("oxidizer_oxygen")
    if ox:
        residue = " ".join(f"{n}×{m:g}" for n, m in (ox.get("residue") or []))
        heat = float(ox.get("heat_j_mol") or 0.0)
        kind = "放热" if heat > 0 else ("吸热" if heat < 0 else "无热效应")
        lines.append(
            f"  供氧 {float(ox.get('o2_per_mol') or 0.0):g} mol O2/mol，"
            f"夺氧焓 {heat:+.0f} J/mol（{kind}），contact_rank="
            f"{ox.get('contact_rank', 2)} → 残渣 {residue or '无'}")
    return lines


def defaults_ea(diss: dict) -> float:
    return float(diss.get("arrhenius_ea_j_mol", 0.0) or 0.0)


# =====================================================================
# 回填（YAML → 各模块字典）。设计见 docs/化合物物性审计与物质库设计.md B5。
# ---------------------------------------------------------------------
# 口径不变：YAML 只提供它写了的字段，其余靠 dataclasses.replace 保留模块里
# 现值（例如 ethanol 燃料的 component/fluid_type/density 不在 YAML 里，
# replace 后仍在）。因此"只填了几个块"不会把没写的字段清零。
# 真正的新物质（模块里没有的 key）才整条构造，并追加进对应元组。
# =====================================================================


def _repo_modules():
    """延迟导入三个被回填模块（校验-only 模式不需要 numpy 依赖）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    if root not in sys.path:
        sys.path.insert(0, root)
    import substances  # noqa: F401
    import phase_transitions  # noqa: F401
    import combustion  # noqa: F401
    import oxidizer_ledger  # noqa: F401
    import gas_combination  # noqa: F401
    return substances, phase_transitions, combustion, oxidizer_ledger, gas_combination


def _pairs(value) -> Tuple[Tuple[str, float], ...]:
    """[[name, amt], ...] -> ((name, amt), ...)；None/空 -> ()。"""
    if not value:
        return ()
    out = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((str(item[0]), float(item[1])))
        else:
            raise ValueError(f"期望 [name, amount] 二元组，收到 {item!r}")
    return tuple(out)


class BackFillPlan:
    """一次回填的全部覆盖项。build_backfill 只构建不改全局；apply 才落库。"""

    def __init__(self) -> None:
        # 物质身份/phreeqc/gas：key -> dataclasses.replace 的 kwargs
        self.substance_patches: Dict[str, dict] = {}
        self.new_substances: Dict[str, dict] = {}      # key -> Substance(...) 构造参数
        self.solid_kinetics: Dict[str, Any] = {}
        self.decompositions: Dict[str, Any] = {}
        self.volatile_specs: Dict[str, Any] = {}
        # 升华：气体名（去 "(g)"）-> SublimationSpec 构造 kwargs。和 volatility
        # 分开两本账：挥发是"溶解态从水里跑出去"（要乘摩尔分数/亨利），
        # 升华是"纯固体直接进气相"（纯固体活度=1，只按 Antoine 蒸气压）。
        self.sublimation_specs: Dict[str, dict] = {}
        self.fuels: Dict[str, dict] = {}               # key -> FuelSpec replace kwargs
        self.henry_298: Dict[str, float] = {}
        self.henry_a: Dict[str, float] = {}
        self.catalysts: Dict[str, float] = {}
        self.liquid_compositions: Dict[int, Dict[str, float]] = {}
        self.h2o2_constants: Dict[str, float] = {}
        self.residue_molar_mass: Dict[str, float] = {}
        # 相名 -> oxidizer_ledger.register 的关键字参数
        self.oxidizers: Dict[str, dict] = {}
        # 通道名 -> gas_combination.register 的关键字参数（顶层 gas_combinations 段）
        self.gas_combinations: Dict[str, dict] = {}
        self.notes: List[str] = []

    def describe(self) -> List[str]:
        """人读的「将写入哪些模块字典」摘要（不写副作用，先给人看）。"""
        lines: List[str] = []

        def bucket(title: str, keys: List[str]) -> None:
            if keys:
                lines.append(f"  {title}：{len(keys)} 项 → {', '.join(sorted(keys))}")

        bucket("substances.Substance (meta/phreeqc/gas)",
               sorted(set(self.substance_patches) | set(self.new_substances)))
        bucket("substances.SOLID_KINETICS", list(self.solid_kinetics))
        bucket("phase_transitions.DECOMPOSITIONS", list(self.decompositions))
        bucket("phase_transitions.VOLATILE_SPECS", list(self.volatile_specs))
        bucket("phase_transitions.SUBLIMATION_SPECS", list(self.sublimation_specs))
        bucket("combustion.FUELS", list(self.fuels))
        bucket("phase_transitions.HENRY_298_MOL_L_ATM", list(self.henry_298))
        bucket("phase_transitions.H2O2_CATALYST_POTENCY", list(self.catalysts))
        if self.liquid_compositions:
            bucket("substances.new_liquid_compositions 覆盖",
                   [f"fluid_type={ft}" for ft in self.liquid_compositions])
        if self.h2o2_constants:
            bucket("phase_transitions H2O2_* 常数", list(self.h2o2_constants))
        if self.residue_molar_mass:
            bucket("phase_transitions.RESIDUE_MOLAR_MASS_G",
                   list(self.residue_molar_mass))
        bucket("oxidizer_ledger.OXIDIZERS", list(self.oxidizers))
        bucket("gas_combination.COMBINATIONS", list(self.gas_combinations))
        for n in self.notes:
            lines.append("  · " + n)
        return lines


def _substance_kwargs(rec: dict, substances_mod) -> Optional[dict]:
    """meta/phreeqc/liquid/gas 字段 -> Substance 字段 kwargs（只含 YAML 写了的）。"""
    phase_map = {
        "solid": substances_mod.PHASE_SOLID,
        "liquid": substances_mod.PHASE_LIQUID,
        "gas": substances_mod.PHASE_GAS,
    }
    kwargs: Dict[str, Any] = {}
    if "name" in rec:
        kwargs["name"] = str(rec["name"])
    if "formula" in rec:
        kwargs["formula"] = str(rec["formula"])
    if "molar_mass_g" in rec:
        kwargs["molar_mass"] = float(rec["molar_mass_g"])
    if "capability" in rec:
        kwargs["capability"] = str(rec["capability"])
    if "note" in rec:
        kwargs["note"] = str(rec["note"])
    if rec.get("phase") in phase_map:
        kwargs["phase"] = phase_map[rec["phase"]]
    phq = rec.get("phreeqc") or {}
    if "phase_name" in phq:
        kwargs["phase_name"] = str(phq["phase_name"])
    if "phase_reaction" in phq:
        kwargs["phase_reaction"] = str(phq["phase_reaction"])
    if "log_k" in phq:
        kwargs["log_k"] = float(phq["log_k"])
    if "fluid_type" in rec:
        kwargs["fluid_type"] = int(rec["fluid_type"])
    if rec.get("gas_components") is not None:
        kwargs["gas_components"] = _pairs(rec["gas_components"])
    return kwargs or None


def build_backfill(data: dict) -> BackFillPlan:
    """把校验后的 YAML 记录构造成各模块字典的覆盖项（不触碰全局）。"""
    substances_mod, pt, combustion_mod, oxidizer_mod, gas_comb_mod = _repo_modules()
    plan = BackFillPlan()

    for rec in data.get("substances") or []:
        key = str(rec.get("key", ""))
        if not key:
            continue

        # 残渣/固体产物的 g/mol 表（只计质量的产物必须有它才能换算成克）。
        # 写在物质层或 decomposition 层都认，两边合并。
        for source in (rec.get("residue_molar_mass_g"),
                       (rec.get("decomposition") or {}).get("residue_molar_mass_g")):
            if not source:
                continue
            if not isinstance(source, dict):
                continue
            for name, mass in source.items():
                plan.residue_molar_mass[str(name)] = float(mass)

        # ---- 1. 物质身份 / phreeqc 相 / gas_components ----
        skw = _substance_kwargs(rec, substances_mod)
        if skw is not None:
            (plan.new_substances if key not in substances_mod._BY_KEY
             else plan.substance_patches)[key] = skw

        # ---- 2. 溶解动力学 ----
        diss = rec.get("dissolution")
        if diss:
            dk: Dict[str, Any] = {"model": str(diss.get("model"))}
            for yk, fld in (("solubility_mol_l", "solubility_mol_l"),
                            ("kd_m_s", "kd_m_s"),
                            ("rate_constant_mol_m2_s", "rate_constant_mol_m2_s"),
                            ("density_kg_m3", "density_kg_m3"),
                            ("arrhenius_ea_j_mol", "arrhenius_ea_j_mol")):
                if yk in diss:
                    dk[fld] = float(diss[yk])
            if "note" in diss:
                dk["note"] = str(diss["note"])
            plan.solid_kinetics[key] = dk

        # ---- 3. 热分解 ----
        dec = rec.get("decomposition")
        if dec:
            def products(env: str):
                blk = dec.get(env) or {}
                return pt.DecompositionProducts(
                    gas=_pairs(blk.get("gas")),
                    solids=_pairs(blk.get("solids")),
                    residue=_pairs(blk.get("residue")),
                    solution_elements=_pairs(blk.get("solution_elements")),
                    vapor_mol=float(blk.get("vapor_mol") or 0.0),
                )
            plan.decompositions[key] = pt.SolidDecomposition(
                key=key,
                label=str(dec.get("label", rec.get("name", key))),
                activation_j_mol=float(dec.get("activation_j_mol", 0.0)),
                pre_exponential_s=float(dec.get("pre_exponential_s", 0.0)),
                wet=products("wet"),
                dry=products("dry"),
                heat_j_mol=float(dec.get("heat_j_mol", 0.0)),
            )
            # 残渣只按质量记账，必须有 g/mol 才能换算成克。
            for name, mass in (dec.get("residue_molar_mass_g") or {}).items():
                plan.residue_molar_mass[str(name)] = float(mass)

        # ---- 4. H2O2 催化效力（按相名登记）----
        cat = rec.get("h2o2_catalyst")
        if cat and "potency_l_mol_s" in cat:
            phase_name = str((rec.get("phreeqc") or {}).get("phase_name", key))
            plan.catalysts[phase_name] = float(cat["potency_l_mol_s"])

        # ---- 5. 挥发（antoine / power_law）----
        vol = rec.get("volatility")
        if vol and vol.get("gas_name"):
            gas_name = str(vol["gas_name"])
            spec_key = pt.normalize_gas_name(gas_name)   # "HCl(g)" -> "HCl"
            vk: Dict[str, Any] = {
                "key": spec_key,
                "label": str(rec.get("name", spec_key)),
                "gas_name": gas_name,
                "transfer_coeff_per_bar_s":
                    float(vol.get("transfer_coeff_per_bar_s", 0.0)),
            }
            if vol.get("model") == "antoine":
                abc = vol.get("antoine_log10_mmhg")
                if abc and len(abc) == 3:
                    vk["antoine_log10_mmhg"] = (float(abc[0]),
                                                float(abc[1]), float(abc[2]))
            elif vol.get("model") == "power_law":
                vk["hcl_power_law"] = True
            if "max_fraction_per_step" in vol:
                vk["max_fraction_per_step"] = float(vol["max_fraction_per_step"])
            plan.volatile_specs[spec_key] = vk

        # ---- 5b. 升华（纯固体 → 气相，不经过溶解态）----
        sub = rec.get("sublimation")
        if sub and sub.get("gas_name"):
            gas_name = str(sub["gas_name"])
            sub_key = pt.normalize_gas_name(gas_name)   # "I2(g)" -> "I2"
            abc = sub.get("antoine_log10_mmhg")
            skb: Dict[str, Any] = {
                "key": sub_key,
                "label": str(sub.get("label", rec.get("name", sub_key))),
                "gas_name": gas_name,
                "delta_h_sub_j_mol": float(sub.get("delta_h_sub_j_mol") or 0.0),
                "transfer_coeff_per_bar_s":
                    float(sub.get("transfer_coeff_per_bar_s") or 0.0),
            }
            if isinstance(abc, (list, tuple)) and len(abc) == 3:
                skb["antoine_log10_mmhg"] = (float(abc[0]), float(abc[1]), float(abc[2]))
            if "max_fraction_per_step" in sub:
                skb["max_fraction_per_step"] = float(sub["max_fraction_per_step"])
            if "observation" in sub:
                skb["observation"] = str(sub["observation"])
            if "note" in sub:
                skb["note"] = str(sub["note"])
            plan.sublimation_specs[sub_key] = skb

        # ---- 6. 亨利常数（溶解气体）----
        hen = rec.get("henry")
        if hen:
            h298 = float(hen.get("h298_mol_l_atm", 0.0) or 0.0)
            if h298 > 0.0:
                gname = hen.get("gas_name")
                if not gname:
                    gc = rec.get("gas_components") or []
                    gname = gc[0][0] if gc and len(gc[0]) else None
                if gname:
                    gname = str(gname)
                    plan.henry_298[gname] = h298
                    plan.henry_a[gname] = float(hen.get("van_t_hoff_a_k", 0.0) or 0.0)

        # ---- 7. 液体元素总量（叠加到 new_liquid_compositions 对应行）----
        liq = rec.get("liquid_composition")
        if liq and "fluid_type" in liq:
            totals = {str(k): float(v)
                      for k, v in (liq.get("element_totals") or {}).items()}
            if totals:
                plan.liquid_compositions[int(liq["fluid_type"])] = totals

        # ---- 8. H2O2 本征分解常数（仅本物质声明时覆盖全局）----
        self_dec = rec.get("h2o2_self_decomposition")
        if self_dec:
            const_map = {
                "intrinsic_activation_j_mol": "H2O2_ACTIVATION_J_MOL",
                "intrinsic_pre_exponential_s": "H2O2_PRE_EXPONENTIAL_S",
                "o2_per_mol": "H2O2_O2_PER_MOL",
                "heat_j_mol": "H2O2_HEAT_J_MOL",
                "max_rate_s": "H2O2_MAX_RATE_S",
            }
            for yk, const in const_map.items():
                if yk in self_dec:
                    plan.h2o2_constants[const] = float(self_dec[yk])

        # ---- 9. 燃烧 / 热解燃料 ----
        comb = rec.get("combustion")
        if comb:
            ck: Dict[str, Any] = {}
            # FuelSpec 必填的身份项：YAML 写了就用 YAML 的（新燃料整条构造时
            # 必须有这些），没写的靠 dataclasses.replace 保留模块现值。
            ck["key"] = key
            if "name" in rec:
                ck["name"] = str(rec["name"])
            if rec.get("phase") in PHASES:
                ck["phase"] = str(rec["phase"])
            if "formula" in rec:
                ck["formula"] = str(rec["formula"])
            if "molar_mass_g" in rec:
                ck["molar_mass_g"] = float(rec["molar_mass_g"])
            gas_comps = _pairs(rec.get("gas_components"))
            if gas_comps:
                ck["component"] = gas_comps[0][0]
            if "fluid_type" in rec:
                ck["fluid_type"] = int(rec["fluid_type"])
            if "phase_name" in (rec.get("phreeqc") or {}):
                ck["phase_name"] = str(rec["phreeqc"]["phase_name"])
            if diss and "density_kg_m3" in diss:
                ck["density_kg_m3"] = float(diss["density_kg_m3"])
            if "note" in comb:
                ck["note"] = str(comb["note"])
            direct = {"o2_per_mol": "o2_per_mol", "heat_j_per_mol": "heat_j_per_mol",
                      "ignition_c": "ignition_c", "burn_rate_per_s": "burn_rate_per_s",
                      "water_vapor_per_mol": "water_vapor_per_mol",
                      "lfl_pct": "lfl_pct", "ufl_pct": "ufl_pct",
                      "burn_arrhenius_ea_j_mol": "burn_arrhenius_ea_j_mol",
                      "contact_burn_rate_per_s": "contact_burn_rate_per_s"}
            for yk, fld in direct.items():
                if comb.get(yk) is not None:
                    ck[fld] = float(comb[yk])
            if comb.get("gas_products") is not None:
                ck["gas_products"] = _pairs(comb["gas_products"])
            if comb.get("solid_products") is not None:
                ck["solid_products"] = _pairs(comb["solid_products"])
            if comb.get("flame_temp_c") is not None:
                ck["flame_temp_c"] = float(comb["flame_temp_c"])
            tint = comb.get("flame_tint_rgb")
            if tint is not None:
                ck["flame_tint_rgb"] = (float(tint[0]), float(tint[1]), float(tint[2]))
            py = comb.get("pyrolysis") or {}
            if py:
                if py.get("products") is not None:
                    ck["pyrolysis_products"] = _pairs(py["products"])
                for yk, fld in (("water_vapor_per_mol", "pyrolysis_water_vapor_per_mol"),
                                ("char_per_mol", "pyrolysis_char_per_mol"),
                                ("heat_j_per_mol", "pyrolysis_heat_j_per_mol"),
                                ("rate_per_s", "pyrolysis_rate_per_s")):
                    if yk in py:
                        ck[fld] = float(py[yk])
                if "threshold_c" in py:
                    plan.notes.append(
                        f"{key}: pyrolysis.threshold_c={py['threshold_c']} 未回填"
                        "（FuelSpec 无此字段，热解阈值代码固定在 280℃）")
            plan.fuels[key] = ck

        # ---- 10. 固体氧化剂的化合氧账本（键是相名，不是物质 key）----
        ox = rec.get("oxidizer_oxygen")
        if ox:
            phase_name = str((rec.get("phreeqc") or {}).get("phase_name")
                             or plan.substance_patches.get(key, {}).get("phase_name")
                             or "")
            if not phase_name:
                known = substances_mod.substance_by_key(key) \
                    if key in getattr(substances_mod, "_BY_KEY", {}) else None
                phase_name = str(known.phase_name or "") if known else ""
            if not phase_name:
                plan.notes.append(
                    f"{key}: oxidizer_oxygen 无法解析相名（缺 phreeqc.phase_name），"
                    "这条供氧登记被跳过")
            else:
                plan.oxidizers[phase_name] = {
                    "phase": phase_name,
                    "substance_key": key,
                    "o2_per_mol": float(ox.get("o2_per_mol") or 0.0),
                    "residue": _pairs(ox.get("residue")),
                    "contact_rank": int(ox.get("contact_rank") or 2),
                    "heat_j_per_mol": float(ox.get("heat_j_mol") or 0.0),
                    "label": str(ox.get("label", rec.get("name", key))),
                    "note": str(ox.get("note", "")),
                }

    # ---- 气-气化合通道（顶层段：一条通道牵两种气体，挂在哪个物质下都不合适）----
    for ch in data.get("gas_combinations") or []:
        key = str(ch.get("key", ""))
        if not key:
            continue
        plan.gas_combinations[key] = {
            "label": str(ch.get("label", key)),
            "reactants": _pairs(ch.get("reactants")),
            "gas_products": _pairs(ch.get("gas_products")),
            "smoke_products": _pairs(ch.get("smoke_products")),
            "heat_j_per_mol": float(ch.get("heat_j_mol") or 0.0),
            "rate_molar_per_s": float(ch.get("rate_molar_per_s") or 1.0e8),
            "min_temp_c": float(ch.get("min_temp_c") or 0.0),
            "smoke": bool(ch.get("smoke")),
            "note": str(ch.get("note", "")),
        }

    for key, spec in plan.decompositions.items():
        for env in (spec.wet, spec.dry):
            for name, _ratio in env.residue:
                if (name not in plan.residue_molar_mass
                        and name not in pt.RESIDUE_MOLAR_MASS_G):
                    plan.notes.append(
                        f"{key}: 残渣 {name!r} 没有 g/mol"
                        "（在物质层或 decomposition 层补 residue_molar_mass_g，"
                        "否则质量与热容按 0 计）")
    # 固体燃烧产物：能解析成 PHREEQC 相就变成可继续溶解的真实固相，
    # 否则退化成残渣——那条路同样需要 g/mol。
    known_phases = {s.phase_name for s in substances_mod.ALL_SUBSTANCES
                    if s.phase_name}
    for key, kwargs in plan.fuels.items():
        for name, _ratio in kwargs.get("solid_products", ()):
            if name in known_phases:
                continue
            if (name not in plan.residue_molar_mass
                    and name not in pt.RESIDUE_MOLAR_MASS_G):
                plan.notes.append(
                    f"{key}: 固体产物 {name!r} 既不是库内相也没有 g/mol 残渣"
                    "（补 combustion.solid_products 的名字或 residue_molar_mass_g）")
    # 夺氧后的残渣（KNO2、Mn2O3…）同样要么是真相、要么得有 g/mol，
    # 否则固体质量与热容按 0 计，等于氧化剂夺氧后凭空轻了一块。
    for ox in plan.oxidizers.values():
        for name, _coeff in ox["residue"]:
            if name in known_phases:
                continue
            if (name not in plan.residue_molar_mass
                    and name not in pt.RESIDUE_MOLAR_MASS_G):
                plan.notes.append(
                    f"{ox['substance_key']}: 夺氧残渣 {name!r} 既不是库内相也没有 "
                    "g/mol（补 oxidizer_oxygen.residue 的名字或 residue_molar_mass_g）")
    # 化合通道的反应物必须是已登记的气体组分：名字写错一个字母（Cl2 vs Cl）
    # 不会报错，只会让这条通道永远跑不到，比报错误导得多。
    known_gas = set(substances_mod.all_gas_component_names())
    for rec in data.get("substances") or []:
        # YAML 新登记的气体此刻还没进 GAS_SUBSTANCES（apply 才落库），要一起收进白名单
        known_gas.update(name for name, _r in _pairs(rec.get("gas_components")))
    for ch_key, ch in plan.gas_combinations.items():
        for name, _coeff in ch["reactants"] + ch["gas_products"]:
            if name not in known_gas:
                plan.notes.append(
                    f"{ch_key}: 气体组分 {name!r} 没有物质登记它"
                    "（补一条 phase: gas 的物质，否则这格库存里永远找不到它）")
        for name, _coeff in ch["smoke_products"]:
            if (name not in known_phases
                    and name not in plan.residue_molar_mass
                    and name not in pt.RESIDUE_MOLAR_MASS_G):
                plan.notes.append(
                    f"{ch_key}: 烟粒产物 {name!r} 既不是库内相也没有 g/mol，"
                    "生成的固体不计质量与热容")
    return plan


def apply_backfill(plan: BackFillPlan, *, dry_run: bool = False) -> dict:
    """把覆盖项落到三模块的全局字典。dataclasses.replace 保留未提供字段。

    返回每类写入条数的统计，供验证断言用。dry_run=True 只数不落库。
    """
    substances_mod, pt, combustion_mod, oxidizer_mod, gas_comb_mod = _repo_modules()
    stats: Dict[str, int] = {}
    applied = (lambda *_a, **_k: None) if dry_run else None

    # ---- 物质元组：替换已有、追加新物质，并重建 _BY_KEY ----
    def patch_tuple(tup, new_list):
        out = []
        for s in tup:
            if s.key in plan.substance_patches:
                out.append(dataclasses.replace(s, **plan.substance_patches[s.key]))
            else:
                out.append(s)
        if new_list:
            out.extend(new_list)
        return tuple(out)

    phase_key = {substances_mod.PHASE_SOLID: [], substances_mod.PHASE_LIQUID: [],
                 substances_mod.PHASE_GAS: []}
    for key, kw in plan.new_substances.items():
        # 只读 phase 用来分拣，不能 pop：Substance 的 phase 是必填字段，
        # 拿走它就变成 "missing 1 required positional argument: 'phase'"，
        # 整套回填当场失败（实测：新增 NaNO3/KClO3/NO2 三条时 apply 直接返回
        # False，物质库退回内置值）。
        phase_val = kw.get("phase", substances_mod.PHASE_SOLID)
        phase_key.setdefault(phase_val, [])
        phase_key[phase_val].append(substances_mod.Substance(key=key, **kw))

    new_solid = [x for x in phase_key[substances_mod.PHASE_SOLID]]
    new_liq = phase_key[substances_mod.PHASE_LIQUID]
    new_gas = phase_key[substances_mod.PHASE_GAS]
    n_sub = len(plan.substance_patches) + len(plan.new_substances)

    if not dry_run:
        substances_mod.SOLID_SUBSTANCES = patch_tuple(
            substances_mod.SOLID_SUBSTANCES, new_solid)
        substances_mod.LIQUID_SUBSTANCES = patch_tuple(
            substances_mod.LIQUID_SUBSTANCES, new_liq)
        substances_mod.GAS_SUBSTANCES = patch_tuple(
            substances_mod.GAS_SUBSTANCES, new_gas)
        all_new = tuple(substances_mod.SOLID_SUBSTANCES
                        + substances_mod.LIQUID_SUBSTANCES
                        + substances_mod.GAS_SUBSTANCES
                        # 工具（点火⚡）不是化学物质，但它在 ALL_SUBSTANCES 里
                        # 供 UI 列目录；重建时漏掉它就等于把点火工具从菜单上抹了。
                        + substances_mod.TOOL_SUBSTANCES)
        substances_mod.ALL_SUBSTANCES = all_new
        substances_mod._BY_KEY = {s.key: s for s in all_new}

    # ---- 覆盖式字典：merge（replace 现值）或直接赋值 ----
    def merge_frozen(table, patch, ctor=None):
        for k, kw in patch.items():
            cur = table.get(k)
            if dataclasses.is_dataclass(cur):
                table[k] = dataclasses.replace(cur, **kw)
            else:
                table[k] = ctor(**kw) if ctor else kw

    if not dry_run:
        merge_frozen(substances_mod.SOLID_KINETICS, plan.solid_kinetics,
                     substances_mod.DissolutionKinetics)
        for k, spec in plan.decompositions.items():
            pt.DECOMPOSITIONS[k] = spec
        merge_frozen(pt.VOLATILE_SPECS, plan.volatile_specs, pt.VolatileSpec)
        merge_frozen(pt.SUBLIMATION_SPECS, plan.sublimation_specs,
                     pt.SublimationSpec)
        merge_frozen(combustion_mod.FUELS, plan.fuels, combustion_mod.FuelSpec)
        # 反查表是导入时算的：新燃料/改 component 后必须重建，否则登记了也查不到
        combustion_mod.rebuild_lookup_maps()
        pt.HENRY_298_MOL_L_ATM.update(plan.henry_298)
        pt.HENRY_TEMPERATURE_A_K.update(plan.henry_a)
        pt.H2O2_CATALYST_POTENCY.update(plan.catalysts)
        pt.RESIDUE_MOLAR_MASS_G.update(plan.residue_molar_mass)
        # 供氧账本：同一相名以 YAML 为准（模块里的内置表只是兜底）
        for phase_name, kwargs in plan.oxidizers.items():
            oxidizer_mod.register(phase_name, **{k: v for k, v in kwargs.items()
                                                 if k != "phase"})
        for const, val in plan.h2o2_constants.items():
            setattr(pt, const, val)
        # 气-气化合通道：同一 key 以 YAML 为准，模块里的内置表只是兜底
        for ch_key, kwargs in plan.gas_combinations.items():
            gas_comb_mod.register(ch_key, **kwargs)
        # 液体元素总量：只把 YAML 显式声明的增量写进覆盖表，
        # 由 new_liquid_compositions() 在内置行上叠加生效。
        if plan.liquid_compositions:
            substances_mod.LIQUID_COMPOSITION_OVERRIDES = {
                ft: dict(totals)
                for ft, totals in plan.liquid_compositions.items()}

    stats = {
        "substance": n_sub,
        "solid_kinetics": len(plan.solid_kinetics),
        "decomposition": len(plan.decompositions),
        "volatile_spec": len(plan.volatile_specs),
        "sublimation_spec": len(plan.sublimation_specs),
        "fuel": len(plan.fuels),
        "henry": len(plan.henry_298),
        "catalyst": len(plan.catalysts),
        "liquid_composition": len(plan.liquid_compositions),
        "h2o2_constant": len(plan.h2o2_constants),
        "residue_molar_mass": len(plan.residue_molar_mass),
        "oxidizer": len(plan.oxidizers),
        "gas_combination": len(plan.gas_combinations),
    }
    return stats


def _validate_records(data: dict) -> Report:
    rep = Report()
    defaults = data.get("defaults") or {}
    seen_keys = set()
    for rec in data.get("substances") or []:
        key = str(rec.get("key", "<无 key>"))
        if key in seen_keys:
            rep.error(key, "key 重复")
        seen_keys.add(key)
        validate_record(key, rec, defaults, rep)
    channels = data.get("gas_combinations") or []
    if not isinstance(channels, list):
        rep.error("gas_combinations", "该段需是列表")
    else:
        seen_channels = set()
        for ch in channels:
            key = str(ch.get("key", "<无 key>"))
            if key in seen_channels:
                rep.error(key, "gas_combinations 的 key 重复")
            seen_channels.add(key)
            validate_gas_combination(key, ch, rep)
    return rep


def load_library(path: Optional[str] = None) -> Tuple[dict, List[str]]:
    """读 YAML → 校验 → 回填模块字典。返回 (写入统计, 校验错误列表)。

    校验有错时不落库（宁可整套沿用模块内置值，也不要半套 YAML）。
    缺文件 / 缺 PyYAML 直接抛异常，由调用方决定怎么降级。
    """
    target = path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "substance_library.yaml")
    with open(target, "r", encoding="utf-8") as fh:
        data = _coerce_numbers(yaml.safe_load(fh)) or {}
    if not isinstance(data, dict) or "substances" not in data:
        return {}, [f"{target}: 顶层需为含 'substances' 列表的映射"]
    rep = _validate_records(data)
    if rep.errors:
        return {}, rep.errors
    return apply_backfill(build_backfill(data)), []


_STARTUP_APPLIED = False


def apply_at_startup(path: Optional[str] = None) -> Tuple[bool, str]:
    """游戏/仿真启动时调一次：让 YAML 成为物质库的真相源。幂等。

    返回 (是否生效, 人读说明)。缺 PyYAML、缺文件或校验不过时返回 False，
    三个模块保留代码里的内置值——应用照常能跑，只是物质库没被 YAML 覆盖。
    必须在 PhreeqcRM 建立之前调用：相名与气体组分表决定了 SELECTED_OUTPUT
    和 EQ 块，晚回填就赶不上化学系统的构建了。
    """
    global _STARTUP_APPLIED
    if _STARTUP_APPLIED:
        return True, "本进程已回填过，跳过"
    try:
        stats, errors = load_library(path)
    except Exception as exc:
        return False, f"回填跳过（{type(exc).__name__}: {exc}）"
    if errors:
        return False, "校验未过，整套沿用内置值：" + "; ".join(errors[:6])
    _STARTUP_APPLIED = True
    written = "、".join(f"{name}={n}" for name, n in stats.items() if n)
    return True, written or "YAML 没有可回填项"


def main(argv: List[str]) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(here, "substance_library.yaml")
    parser = argparse.ArgumentParser(
        description="校验 substance_library.yaml，并（--apply）回填到模块字典。")
    parser.add_argument("path", nargs="?", default=default_path,
                        help="YAML 路径，默认 docs/substance_library.yaml")
    parser.add_argument("--apply", action="store_true",
                        help="把 YAML 覆盖写入 substances/phase_transitions/combustion 的字典")
    args = parser.parse_args(argv[1:])

    with open(args.path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    data = _coerce_numbers(raw)
    if not isinstance(data, dict) or "substances" not in data:
        print("YAML 顶层需为含 'substances' 列表的映射", file=sys.stderr)
        return 2
    records = data["substances"] or []
    rep = _validate_records(data)

    print(f"文件：{args.path}")
    print(f"共 {len(records)} 条物质记录。\n")
    for rec in records:
        for line in summarize(str(rec.get("key", "?")), rec):
            print(line)
        print()

    if rep.warnings:
        print("警告：")
        for w in rep.warnings:
            print("  -", w)
    if rep.errors:
        print("错误：")
        for e in rep.errors:
            print("  -", e)
        return 1
    print("校验通过：所有物质记录字段合法。")

    # ---- 回填计划（构建即报，--apply 才落库）----
    print("\n回填映射（YAML → 模块字典）：")
    try:
        plan = build_backfill(data)
    except Exception as exc:  # 模块不可导入（缺 numpy 等）时不影响校验结论
        print(f"  跳过（无法导入回填模块：{exc}）")
        return 0
    for line in plan.describe():
        print(line)

    if args.apply:
        stats = apply_backfill(plan)
        print("\n已回填（--apply）：")
        for name, n in stats.items():
            if n:
                print(f"  {name}: {n}")
    else:
        print("\n（以上是「将写入」摘要；加 --apply 才真正写进模块字典）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
