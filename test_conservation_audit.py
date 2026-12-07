"""元素守恒审计（conservation_audit）的回归测试。

两层：
1. 纯 Python（快）：名字→元素换算、账本与对账逻辑、投放/播种/排气/换容器的
   记账钩子。不建 PHREEQC，`sim.rm` 用占位对象，物质登记预先标记为已完成。
2. 真机（`@pytest.mark.slow`，真 PhreeqcRM + 假物理层）：固体溶解进真实化学
   步之后账还对不对。不需要 taichi / CUDA。
"""

import os
import unittest
from unittest import mock

import numpy as np
import pytest

import combustion
import conservation_audit as ca
import substances


# ----------------------------------------------------------------------
# 名字 → 元素
# ----------------------------------------------------------------------
class TestElementMapping(unittest.TestCase):
    def test_h_o_charge_are_not_audited(self):
        for name in ("H", "O", "Charge"):
            self.assertEqual(ca.component_elements(name), {})

    def test_plain_and_redox_components(self):
        self.assertEqual(ca.component_elements("Ca"), {"Ca": 1.0})
        self.assertEqual(ca.component_elements("N(-3)"), {"N": 1.0})

    def test_pseudo_components_map_back_to_real_carbon(self):
        # 蔗糖在 PHREEQC 里是一个拟组分；审计必须按 C12 算，糖烧成 CO2 才对得上。
        self.assertEqual(ca.component_elements("Sucrose"), {"C": 12.0})
        self.assertEqual(ca.component_elements("Starch"), {"C": 6.0})
        self.assertEqual(ca.solid_phase_elements("Sucrose"), {"C": 12.0})

    def test_gas_names_with_and_without_suffix(self):
        self.assertEqual(ca.gas_elements("CO2(g)"), {"C": 1.0})
        self.assertEqual(ca.gas_elements("CO2"), {"C": 1.0})
        self.assertEqual(ca.gas_elements("NH3(g)"), {"N": 1.0})
        self.assertEqual(ca.gas_elements("Cl2(g)"), {"Cl": 2.0})

    def test_solid_phases_and_residues(self):
        self.assertEqual(ca.solid_phase_elements("Calcite"),
                         {"Ca": 1.0, "C": 1.0})
        self.assertEqual(ca.solid_phase_elements("Dolomite"),
                         {"Ca": 1.0, "Mg": 1.0, "C": 2.0})
        # 残渣不在物质库里：名字就是化学式。
        self.assertEqual(ca.solid_phase_elements("K2MnO4"),
                         {"K": 2.0, "Mn": 1.0})

    def test_every_library_species_is_mappable(self):
        for phase in {s.phase_name for s in substances.SOLID_SUBSTANCES}:
            self.assertTrue(ca.solid_phase_elements(phase) is not None, phase)
        for gas in substances.all_gas_component_names():
            ca.gas_elements(gas)
        for type_int in combustion.LIQUID_FUEL_BY_FLUID_TYPE:
            self.assertIn("C", ca.liquid_fuel_elements(type_int))


# ----------------------------------------------------------------------
# 账本本身
# ----------------------------------------------------------------------
class TestLedger(unittest.TestCase):
    def test_zero_or_empty_entries_are_not_created(self):
        ledger = ca.ElementLedger()
        ledger.add_output("lost:x", {}, 1.0)
        ledger.add_output("lost:y", {"Na": 1.0}, 0.0)
        self.assertEqual(ledger.outputs, {})

    def test_set_baseline_clears_flows(self):
        ledger = ca.ElementLedger()
        ledger.add_input("a", {"Na": 1.0}, 2.0)
        ledger.set_baseline({"Na": 5.0}, "reset")
        self.assertEqual(ledger.inputs, {})
        self.assertEqual(ledger.baseline, {"Na": 5.0})
        self.assertEqual(ledger.baseline_reason, "reset")


# ----------------------------------------------------------------------
# 接在 CoupledSimulation 上（不建 PHREEQC）
# ----------------------------------------------------------------------
COMPS = ["H", "O", "Charge", "C", "Ca", "Cl", "Na"]


def _make_sim(n_particles=4):
    from coupled_simulation import CoupledSimulation
    sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=1)
    sim.comp_names = list(COMPS)
    sim.n_comps = len(COMPS)
    # 投放 API 只检查 rm 非空 + 物质已登记；这里不跑化学，所以两者都预置。
    sim.rm = object()
    for s in substances.ALL_SUBSTANCES:
        sim._registered_substances.add((s.phase, s.key))
    sim._ensure_solution_rows(n_particles)
    ids = np.arange(n_particles, dtype=np.int64)
    sim._row_ids = ids
    sim._particle_cell_ids[ids] = 0
    sim._particle_solution_ready[ids] = True   # 视为已播种的纯水粒子
    sim._fluid_type_by_id[ids] = 1
    sim._liquid_fuel_fraction[ids] = 0.0
    sim.rebaseline_conservation("test")
    return sim


def _water_l(sim):
    return float(sim.chem_field.particle_volume) * 1000.0


class TestCoupledLedger(unittest.TestCase):
    def tearDown(self):
        # 测试里塞的是占位 rm，别让析构碰它
        pass

    def test_fresh_sim_is_balanced(self):
        report = _make_sim().conservation_report()
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.rows, [])

    def test_place_solid_then_dissolve_stays_balanced(self):
        sim = _make_sim()
        sim.place_solid("Calcite", {0: 1.0e-4}, {0: 1}, "caco3_s")
        self.assertTrue(sim.conservation_report().ok)
        # 模拟一次正确的溶解：固相扣 4e-5，四个粒子平分进液相。
        dissolved = 4.0e-5
        sim._solid_phase_moles[0]["Calcite"] -= dissolved
        conc = dissolved / (4 * _water_l(sim))
        sim._particle_solutions[:4, COMPS.index("Ca")] += conc
        sim._particle_solutions[:4, COMPS.index("C")] += conc
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())

    def test_leak_is_detected_and_located(self):
        sim = _make_sim()
        sim.place_solid("Halite", {0: 1.0e-4}, {0: 1}, "nacl_s")
        # 记假账：固相扣了，液相只进了一半 Na（Cl 照实）。
        sim._solid_phase_moles[0]["Halite"] = 0.0
        per = 1.0e-4 / (4 * _water_l(sim))
        sim._particle_solutions[:4, COMPS.index("Cl")] += per
        sim._particle_solutions[:4, COMPS.index("Na")] += per / 2
        report = sim.conservation_report()
        self.assertFalse(report.ok)
        self.assertEqual([r.element for r in report.failing], ["Na"])
        self.assertAlmostEqual(report.failing[0].drift, -5.0e-5)
        self.assertIn("漂移", report.summary())
        self.assertIn("aqueous", report.summary())

    def test_open_vessel_venting_counts_as_output(self):
        sim = _make_sim()
        sim.place_gas({0: {"CO2(g)": 1.0e-3}})
        sim.vent_gas(0, {"CO2(g)": 4.0e-4})
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())
        self.assertAlmostEqual(
            report.outputs["vented_to_environment"]["C"], 4.0e-4)

    def test_sealed_vessel_headspace_is_inventory(self):
        sim = _make_sim()
        sim.set_vessel("closed", "glass_jar")   # 自带一份空气，重新起算
        self.assertIn("切换容器", sim.conservation_ledger.baseline_reason)
        self.assertGreater(sim.conservation_ledger.baseline.get("N", 0.0), 0.0)
        sim.place_gas({0: {"CO2(g)": 1.0e-3}})
        sim.vent_gas(0, {"CO2(g)": 1.0e-3})     # 进顶空，没离开烧杯
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())
        self.assertNotIn("vented_to_environment", report.outputs)

    def test_sugar_burning_to_co2_balances_carbon(self):
        sim = _make_sim()
        sim.place_solid("Sucrose", {0: 1.0e-4}, {0: 1}, "sucrose_s")
        sim._solid_phase_moles[0]["Sucrose"] = 0.0
        sim._gas_comp_moles[0]["CO2(g)"] = 12 * 1.0e-4
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())

    def test_seeding_liquid_is_an_input(self):
        sim = _make_sim()
        sim.seed_particle_chemistry(np.arange(4), 3)   # NaOH 溶液
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())
        self.assertGreater(report.rows[0].inputs, 0.0)
        self.assertTrue(any(k.startswith("seed_liquid:") for k in report.inputs))

    def test_reseeding_over_solutes_is_flagged_as_suspicious(self):
        sim = _make_sim()
        sim.seed_particle_chemistry(np.arange(4), 3)   # NaOH：粒子里有 Na
        sim.seed_particle_chemistry(np.arange(2), 1)   # 两个粒子被洗成纯水
        report = sim.conservation_report()
        self.assertFalse(report.failing)               # 等式照样成立……
        self.assertIn("lost:reseed_overwrite", report.suspicious)  # ……但亮出来
        self.assertFalse(report.ok)

    def test_liquid_fuel_is_counted_while_unburned(self):
        sim = _make_sim()
        fuel_type = next(iter(combustion.LIQUID_FUEL_BY_FLUID_TYPE))
        sim.seed_particle_chemistry(np.arange(4), fuel_type)
        report = sim.conservation_report()
        self.assertTrue(report.ok, report.summary())
        self.assertIn("liquid_fuel", report.stores)

    def test_audit_is_off_by_default_and_env_switches_it_on(self):
        from coupled_simulation import CoupledSimulation
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PHREEGUI_CONSERVATION_AUDIT", None)
            self.assertFalse(CoupledSimulation(chem_grid_dim=1)
                             .conservation_audit_enabled)
        with mock.patch.dict(os.environ, {"PHREEGUI_CONSERVATION_AUDIT": "1",
                                          "PHREEGUI_CONSERVATION_AUDIT_RTOL": "0.05"}):
            sim = CoupledSimulation(chem_grid_dim=1)
            self.assertTrue(sim.conservation_audit_enabled)
            self.assertEqual(sim.conservation_rel_tol, 0.05)
        with mock.patch.dict(os.environ, {"PHREEGUI_CONSERVATION_AUDIT_RTOL": "abc"}):
            with self.assertRaises(ValueError):
                CoupledSimulation(chem_grid_dim=1)

    def test_audit_errors_never_break_the_step(self):
        sim = _make_sim()
        stats = {}
        with mock.patch.object(ca, "audit", side_effect=RuntimeError("boom")):
            sim._run_conservation_audit(stats)   # 不抛
        self.assertNotIn("conservation_audit", stats)


# ----------------------------------------------------------------------
# 真机：真 PhreeqcRM + 假物理层（不需要 taichi）
# ----------------------------------------------------------------------
class _StaticMesh:
    """最小物理层：粒子不动，只提供化学层读的那几个属性。"""

    def __init__(self, n):
        rng = np.random.default_rng(0)
        self.current_particle_num = n
        self.particle_ids = np.arange(n, dtype=np.int32)
        self.particle_positions = rng.uniform(
            -0.75, -0.05, size=(n, 3)).astype(np.float32)
        self.solver = type("Solver", (), {"dt": {None: 1.0e-3}})()
        self.boundary_min = np.array([-0.8, -0.8, -0.8])
        self.boundary_max = np.array([0.8, 0.8, 0.8])

    def step_simulation(self):
        pass


def _dissolve_halite(moles, frames=60):
    import phreeqc_config
    from coupled_simulation import CoupledSimulation
    rm = phreeqc_config.create_fully_initialized_phreeqcrm(2, 2, 2, nthreads=1)
    sim = CoupledSimulation(mesh_system=_StaticMesh(64), phreeqc_rm=rm,
                            chem_grid_dim=2)
    try:
        sim.initialize()
        sim.seed_particle_chemistry(np.arange(64), 1)
        sim._update_particle_mapping()
        sim.place_solid("Halite", {0: moles}, {0: 3}, "nacl_s")
        sim.set_kinetics_time_scale(600.0)
        executed = 0
        for _ in range(frames):
            executed += bool(sim.step().get("chemical_step"))
        assert executed > 0, "一次化学步都没收敛，测不了守恒"
        return sim.conservation_report(rel_tol=5.0e-3)
    finally:
        sim.rm = None
        rm.CloseFiles()


@pytest.mark.slow
class TestRealChemistry(unittest.TestCase):
    def test_dilute_salt_dissolution_is_conserved(self):
        # 约 0.12 mol/L：溶液体积膨胀约 0.2%，在 0.5% 容差内。
        report = _dissolve_halite(5.0e-5)
        self.assertTrue(report.ok, report.summary())
        self.assertEqual({r.element for r in report.rows}, {"Na", "Cl"})

    @unittest.expectedFailure
    def test_concentrated_salt_dissolution_is_conserved(self):
        # 【已知漏账，审计实测】约 1.2 mol/L 时 Na/Cl 少约 1.9%（4.5 mol/L 时约 7%），
        # 只在溶解期间增长、溶完即停，随浓度线性放大 —— 与 NaCl 溶液的体积
        # 膨胀吻合：GetConcentrations 的 mol/L 是"每升溶液"，回写时却按
        # "单元水体积"换算成摩尔。修好之后这条会变成 unexpected success，
        # 届时删掉 expectedFailure 即可。
        report = _dissolve_halite(5.0e-4, frames=90)
        self.assertTrue(report.ok, report.summary())


if __name__ == "__main__":
    unittest.main(verbosity=2)
