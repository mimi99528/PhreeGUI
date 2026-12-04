"""物质库加载器（docs/load_substance_library.py）的回归测试。

只碰 Python 侧的模块字典，不启动真实 PhreeqcRM。

覆盖：
  - 一条全新固相（带自定义 PHASES）+ 一条全新气相经 build_backfill →
    apply_backfill 后，真的出现在 substance_by_key / all_solid_phase_names /
    all_gas_component_names / custom_phase_definitions 这四张"下游要读"的表里；
  - 分解块与残渣 g/mol 同样落库，且 apply 之后全局表能被完整还原；
  - 仓库里的 docs/substance_library.yaml 整套 load_library() 零校验错，
    硝酸银/硝酸钠/氯酸钾/NO2 四项登记确实生效；
  - apply_at_startup() 返回 True。

后两条是真正的闸门：实测新增 NaNO3/KClO3/NO2 那三条时，apply_backfill 里
`kw.pop("phase", …)` 把 Substance 的必填字段 phase 从 kwargs 里吃掉，构造当场抛
"missing 1 required positional argument: 'phase'"，apply_at_startup 返回 False，
整套 YAML 静默退回代码里的内置值——当时的 pytest 全绿也发现不了。
"""

import contextlib
import os
import sys
import unittest

import combustion
import gas_combination
import oxidizer_ledger
import phase_transitions as phase
import substances

_ROOT = os.path.dirname(os.path.abspath(__file__))
_DOCS = os.path.join(_ROOT, "docs")
if _DOCS not in sys.path:
    sys.path.insert(0, _DOCS)

import load_substance_library as loader  # noqa: E402

PROBE_SOLID = "_probe_nitrate_s"
PROBE_GAS = "_probe_gas_g"
PROBE_PHASE = "ProbeSalt"
PROBE_COMPONENT = "ProbeGas(g)"

_H2O2_CONSTANTS = ("H2O2_ACTIVATION_J_MOL", "H2O2_PRE_EXPONENTIAL_S",
                   "H2O2_O2_PER_MOL", "H2O2_HEAT_J_MOL", "H2O2_MAX_RATE_S")

# apply_backfill 会写的就地表（clear+update 还原，保住别处可能持有的表引用）
_IN_PLACE_TABLES = (
    (substances, "SOLID_KINETICS"), (substances, "LIQUID_COMPOSITION_OVERRIDES"),
    (phase, "DECOMPOSITIONS"), (phase, "VOLATILE_SPECS"),
    (phase, "SUBLIMATION_SPECS"), (phase, "HENRY_298_MOL_L_ATM"),
    (phase, "HENRY_TEMPERATURE_A_K"), (phase, "H2O2_CATALYST_POTENCY"),
    (phase, "RESIDUE_MOLAR_MASS_G"),
    (combustion, "FUELS"), (oxidizer_ledger, "OXIDIZERS"),
    (gas_combination, "COMBINATIONS"),
)

# apply_backfill 会整只替换的名字（必须 setattr 还原）
_REPLACED_NAMES = ("SOLID_SUBSTANCES", "LIQUID_SUBSTANCES", "GAS_SUBSTANCES",
                   "ALL_SUBSTANCES", "_BY_KEY")


@contextlib.contextmanager
def restored_library():
    """把五个被回填模块的全局状态原样还原，让回填测试不影响同进程其他测试。"""
    saved_replace = [(substances, n) for n in _REPLACED_NAMES]
    saved_values = [getattr(mod, name) for mod, name in saved_replace]
    for const in _H2O2_CONSTANTS:
        saved_replace.append((phase, const))
        saved_values.append(getattr(phase, const))
    saved_tables = [(mod, name, dict(getattr(mod, name)))
                    for mod, name in _IN_PLACE_TABLES]
    applied_flag = loader._STARTUP_APPLIED
    try:
        yield
    finally:
        for ((mod, name), value) in zip(saved_replace, saved_values):
            setattr(mod, name, value)
        for (mod, name, value) in saved_tables:
            table = getattr(mod, name)
            table.clear()
            table.update(value)
        # 反查表是导入/回填时按 FUELS 算的：FUELS 还原后必须跟着重建
        combustion.rebuild_lookup_maps()
        loader._STARTUP_APPLIED = applied_flag


def _probe_records():
    return {"substances": [
        {"key": PROBE_SOLID, "name": "探针硝石", "formula": "K(探针)",
         "molar_mass_g": 101.103, "phase": "solid",
         "phreeqc": {"phase_name": PROBE_PHASE,
                     "phase_reaction": "ProbeSalt = K+ + NO3-",
                     "log_k": -2.5},
         "decomposition": {
             "label": "探针放氧", "activation_j_mol": 130000.0,
             "pre_exponential_s": 3.0e8, "heat_j_mol": -108900.0,
             "dry": {"gas": [(PROBE_COMPONENT, 0.5)], "residue": [["ProbeResidue", 1.0]]},
             "residue_molar_mass_g": {"ProbeResidue": 68.995}}},
        {"key": PROBE_GAS, "name": "探针气", "formula": "P₂",
         "phase": "gas", "molar_mass_g": 30.97,
         "gas_components": [[PROBE_COMPONENT, 1.0]]},
    ]}


class TestBackfillRegistersNewSubstance(unittest.TestCase):
    """新物质必须一路走到下游真正读的那几张表。"""

    def test_new_solid_and_gas_reach_every_downstream_table(self):
        with restored_library():
            self.assertNotIn(PROBE_SOLID, substances._BY_KEY, "探针 key 撞上了真物质")
            stats = loader.apply_backfill(loader.build_backfill(_probe_records()))
            self.assertEqual(stats["substance"], 2)
            self.assertEqual(stats["decomposition"], 1)
            self.assertEqual(stats["residue_molar_mass"], 1)

            sub = substances.substance_by_key(PROBE_SOLID)
            self.assertEqual(sub.phase, substances.PHASE_SOLID)
            self.assertEqual(sub.phase_name, PROBE_PHASE)
            self.assertAlmostEqual(sub.molar_mass, 101.103)
            # 固相名进了 SELECTED_OUTPUT 的相列，place_solid 的闸门也认它
            self.assertIn(PROBE_PHASE, substances.all_solid_phase_names())
            # 自定义相必须拼进 PHREEQC 的 PHASES 块，否则相名建不出来
            blocks = substances.custom_phase_definitions()
            self.assertIn(PROBE_PHASE, blocks)
            self.assertIn("ProbeSalt = K+ + NO3-", blocks)
            self.assertIn("-log_k -2.5", blocks)

            gas = substances.substance_by_key(PROBE_GAS)
            self.assertEqual(gas.phase, substances.PHASE_GAS)
            self.assertIn(PROBE_COMPONENT, substances.all_gas_component_names())

            spec = phase.DECOMPOSITIONS[PROBE_SOLID]
            self.assertEqual(spec.dry.gas, ((PROBE_COMPONENT, 0.5),))
            self.assertEqual(spec.dry.residue, (("ProbeResidue", 1.0),))
            self.assertAlmostEqual(phase.RESIDUE_MOLAR_MASS_G["ProbeResidue"], 68.995)

    def test_apply_backfill_leaves_nothing_behind(self):
        """还原必须是彻底的：否则探针物质会混进同进程后面的化学测试。"""
        with restored_library():
            loader.apply_backfill(loader.build_backfill(_probe_records()))
        self.assertNotIn(PROBE_SOLID, substances._BY_KEY)
        self.assertNotIn(PROBE_GAS, substances._BY_KEY)
        self.assertNotIn(PROBE_PHASE, substances.all_solid_phase_names())
        self.assertNotIn(PROBE_COMPONENT, substances.all_gas_component_names())
        self.assertNotIn(PROBE_PHASE, substances.custom_phase_definitions())
        self.assertNotIn(PROBE_SOLID, phase.DECOMPOSITIONS)
        self.assertNotIn("ProbeResidue", phase.RESIDUE_MOLAR_MASS_G)


class TestRepoLibraryIsApplied(unittest.TestCase):
    """仓库里的 YAML 是物质库的真相源：整套必须无错落地，且本轮新增确实在。"""

    def test_yaml_loads_without_errors_and_registers_the_nitrates(self):
        with restored_library():
            stats, errors = loader.load_library()
            self.assertEqual(errors, [])
            self.assertGreater(stats["substance"], 0)
            self.assertGreater(stats["decomposition"], 0)

            for key in ("agno3_s", "nano3_s", "kclo3_s"):
                self.assertIn(key, phase.DECOMPOSITIONS, f"{key} 的分解没落库")
                self.assertIn(substances.substance_by_key(key).phase_name,
                              substances.all_solid_phase_names(),
                              f"{key} 的固相名进不了 SELECTED_OUTPUT")
            self.assertIn("NO2(g)", substances.all_gas_component_names())
            # 硝酸银是唯一"出金属"的一档，残渣 g/mol 缺了就换不出克数
            self.assertEqual(phase.DECOMPOSITIONS["agno3_s"].dry.gas,
                             (("NO2(g)", 1.0), ("O2(g)", 0.5)))
            self.assertAlmostEqual(phase.RESIDUE_MOLAR_MASS_G["Ag"], 107.87)

    def test_apply_at_startup_succeeds(self):
        """apply_at_startup 吞掉异常只返回 False，所以必须显式断言 True。"""
        with restored_library():
            loader._STARTUP_APPLIED = False
            ok, message = loader.apply_at_startup()
            self.assertTrue(ok, f"启动回填没生效：{message}")
            self.assertIn("substance=", message)
            # 幂等：第二次不再写，也不会把物质加两遍
            ok_again, message_again = loader.apply_at_startup()
            self.assertTrue(ok_again)
            self.assertIn("已回填过", message_again)


if __name__ == "__main__":
    unittest.main(verbosity=2)
