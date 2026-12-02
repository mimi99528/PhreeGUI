"""溶解/气液传质动力学与化学式计量的回归测试。

这些测试不依赖 PHREEQC：速率模型是纯 Python，失败就说明"算错数"，
不是"接口没接上"。端到端（真 PhreeqcRM）验证见 test_water_activity.py
与 D 盘探针日志，两者分工不要混。
"""

import math
import unittest

import numpy as np

import reaction_kinetics as kinetics
import substances
from reaction_kinetics import GrainState


class TestFormulaParsing(unittest.TestCase):
    def test_parenthesized_groups_are_multiplied(self):
        self.assertEqual(
            substances.formula_elements("Ca(OH)2"),
            {"Ca": 1.0, "O": 2.0, "H": 2.0})
        self.assertEqual(
            substances.formula_elements("CaMg(CO3)2"),
            {"Ca": 1.0, "Mg": 1.0, "C": 2.0, "O": 6.0})
        self.assertEqual(
            substances.formula_elements("KAl(SO4)2"),
            {"K": 1.0, "Al": 1.0, "S": 2.0, "O": 8.0})

    def test_hydrate_middle_dot_and_leading_multiplier(self):
        self.assertEqual(
            substances.formula_elements("CaSO4·2H2O"),
            {"Ca": 1.0, "S": 1.0, "O": 6.0, "H": 4.0})
        self.assertEqual(
            substances.formula_elements("Na2CO3·10H2O"),
            {"Na": 2.0, "C": 1.0, "O": 13.0, "H": 20.0})
        self.assertEqual(
            substances.formula_elements("KAl(SO4)2·12H2O"),
            {"K": 1.0, "Al": 1.0, "S": 2.0, "O": 20.0, "H": 24.0})

    def test_unbalanced_parenthesis_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "化学式"):
            substances.formula_elements("Ca(OH2")


class TestSubstanceCoverage(unittest.TestCase):
    def test_every_placeable_solid_has_kinetics_and_stoichiometry(self):
        for substance in substances.SOLID_SUBSTANCES:
            if not substance.is_placeable:
                continue
            params = substances.solid_kinetics(substance.key)
            self.assertNotEqual(params.model, kinetics.RATE_INERT)
            elements = substances.aqueous_elements_for_phase(
                substance.phase_name)
            self.assertTrue(elements)
            self.assertTrue(all(value > 0.0 for value in elements.values()))

    def test_formerly_unsupported_solids_now_have_real_kinetics(self):
        # 合并库转正后这些物质已可投放：UI 解锁必须配合非 inert 动力学，
        # 否则点了投放却不反应，等于假解锁。
        for key in ("fe_s", "zn_s", "cu_s", "al_s", "agno3_s",
                    "kmno4_s", "i2_s", "c_s"):
            self.assertTrue(substances.substance_by_key(key).is_placeable)
            self.assertNotEqual(
                substances.solid_kinetics(key).model,
                kinetics.RATE_INERT)

    def test_no_substance_is_left_unsupported(self):
        for substance in substances.ALL_SUBSTANCES:
            self.assertTrue(
                substance.is_placeable,
                f"{substance.key} 仍标记为不支持：{substance.unsupported_reason}")

    def test_gypsum_dissolution_includes_crystal_water(self):
        self.assertEqual(
            substances.aqueous_elements("caso4_2h2o_s"),
            {"Ca": 1.0, "S": 1.0, "O": 6.0, "H": 4.0})

    def test_quicklime_uses_portlandite_stoichiometry(self):
        # CaO 入水按 1:1 水化成 Ca(OH)2；注入的是 Portlandite 计量。
        self.assertEqual(
            substances.aqueous_elements("cao_s"),
            {"Ca": 1.0, "O": 2.0, "H": 2.0})


class TestGrainState(unittest.TestCase):
    def test_shrinking_sphere_surface_follows_mass_to_two_thirds(self):
        state = kinetics.grain_state_from_moles(1.0, 100.0, 2000.0, 8)
        self.assertAlmostEqual(state.moles, 1.0)
        self.assertGreater(state.initial_area_m2, 0.0)
        area_initial = state.area_m2()
        state.moles = 0.125  # 质量剩 1/8 -> 面积剩 1/4
        self.assertAlmostEqual(
            state.area_m2() / area_initial, 0.25, places=12)
        state.moles = 0.0
        self.assertEqual(state.area_m2(), 0.0)

    def test_more_grains_mean_larger_total_area(self):
        one = kinetics.grain_state_from_moles(0.1, 58.44, 2170.0, 1)
        many = kinetics.grain_state_from_moles(0.1, 58.44, 2170.0, 128)
        self.assertGreater(many.initial_area_m2, one.initial_area_m2 * 4.0)

    def test_adding_grains_merges_initial_area(self):
        first = kinetics.grain_state_from_moles(0.01, 58.44, 2170.0, 1)
        merged = kinetics.add_grains(
            first, 0.01, 58.44, 2170.0, 1)
        self.assertAlmostEqual(merged.moles, 0.02)
        self.assertAlmostEqual(
            merged.initial_area_m2,
            first.initial_area_m2 + first.initial_area_m2, places=12)


class TestDissolutionRate(unittest.TestCase):
    def test_mass_transfer_stops_at_saturation(self):
        area = 0.001
        kwargs = dict(
            kd_m_s=1.3e-5, solubility_mol_l=6.1, model=kinetics.RATE_MASS_TRANSFER)
        undersaturated = kinetics.dissolution_rate(area, si=None, **kwargs)
        self.assertGreater(undersaturated, 0.0)
        saturated = kinetics.dissolution_rate(
            area, si=0.0, **kwargs)  # SI=0 -> Ω=1
        self.assertEqual(saturated, 0.0)
        supersaturated = kinetics.dissolution_rate(
            area, si=1.0, **kwargs)
        self.assertEqual(supersaturated, 0.0)

    def test_mass_transfer_matches_hand_calculation(self):
        rate = kinetics.dissolution_rate(
            0.0016, kinetics.RATE_MASS_TRANSFER,
            kd_m_s=1.3e-5, solubility_mol_l=6.1)
        expected = 0.0016 * 1.3e-5 * 6100.0
        self.assertAlmostEqual(rate / expected, 1.0, places=12)

    def test_calcite_rate_faster_in_acid(self):
        neutral = kinetics.dissolution_rate(
            1.0, kinetics.RATE_CALCITE_PWP, ph=7.0)
        acidic = kinetics.dissolution_rate(
            1.0, kinetics.RATE_CALCITE_PWP, ph=3.0)
        self.assertGreater(acidic, neutral * 20.0)

    def test_tst_uses_explicit_rate_constant(self):
        rate = kinetics.dissolution_rate(
            2.0, kinetics.RATE_TST, rate_constant_mol_m2_s=2e-14)
        self.assertAlmostEqual(rate, 4e-14)

    def test_inert_never_dissolves(self):
        self.assertEqual(
            kinetics.dissolution_rate(
                1.0, kinetics.RATE_INERT, solubility_mol_l=10.0),
            0.0)


class TestIntegration(unittest.TestCase):
    def test_integration_caps_at_inventory_and_shrinks_area(self):
        state = kinetics.grain_state_from_moles(1.0e-6, 58.44, 2170.0, 1)
        initial_area = state.initial_area_m2
        dissolved = kinetics.integrate_dissolution(
            state, 1.0e6, kinetics.RATE_MASS_TRANSFER,
            kd_m_s=1.0, solubility_mol_l=6.1)
        self.assertAlmostEqual(dissolved, 1.0e-6)
        self.assertEqual(state.moles, 0.0)
        self.assertLess(state.area_m2(), initial_area)

    def test_zero_dt_and_zero_stock_return_zero(self):
        state = kinetics.grain_state_from_moles(0.1, 58.44, 2170.0, 1)
        self.assertEqual(
            kinetics.integrate_dissolution(
                state, 0.0, kinetics.RATE_MASS_TRANSFER,
                kd_m_s=1e-5, solubility_mol_l=6.1), 0.0)
        empty = kinetics.grain_state_from_moles(0.0, 58.44, 2170.0, 1)
        self.assertEqual(
            kinetics.integrate_dissolution(
                empty, 1.0, kinetics.RATE_MASS_TRANSFER,
                kd_m_s=1e-5, solubility_mol_l=6.1), 0.0)


class TestGasTransfer(unittest.TestCase):
    def test_transfer_matches_film_model(self):
        amount = kinetics.gas_liquid_transfer(
            0.001, 0.001,
            area_m2=0.001, bulk_mol_l=0.0,
            henry_mol_l_atm=0.034, dt=1.0)
        # C* = 0.034 mol/L = 34 mol/m³；kL·A·C* = 1.7e-6 mol/s。
        expected = 5.0e-5 * 0.001 * 34.0
        self.assertAlmostEqual(amount / expected, 1.0, places=12)

    def test_transfer_is_limited_by_partial_pressure(self):
        # 一半是 CO2 -> 饱和浓度减半；用大库存避免被 min(n_i, ...) 截断。
        full = kinetics.gas_liquid_transfer(
            10.0, 10.0, area_m2=1.0, bulk_mol_l=0.0,
            henry_mol_l_atm=0.034, dt=1.0)
        half = kinetics.gas_liquid_transfer(
            10.0, 20.0, area_m2=1.0, bulk_mol_l=0.0,
            henry_mol_l_atm=0.034, dt=1.0)
        self.assertAlmostEqual(half / full, 0.5, places=12)

    def test_no_transfer_when_bulk_is_saturated(self):
        amount = kinetics.gas_liquid_transfer(
            0.01, 0.01, area_m2=0.01, bulk_mol_l=0.034,
            henry_mol_l_atm=0.034, dt=1.0)
        self.assertEqual(amount, 0.0)

    def test_no_transfer_without_surface_or_gas(self):
        self.assertEqual(
            kinetics.gas_liquid_transfer(
                0.01, 0.01, area_m2=0.0, bulk_mol_l=0.0,
                henry_mol_l_atm=0.034, dt=1.0), 0.0)
        self.assertEqual(
            kinetics.gas_liquid_transfer(
                0.0, 0.0, area_m2=0.01, bulk_mol_l=0.0,
                henry_mol_l_atm=0.034, dt=1.0), 0.0)


class TestCoupledInjection(unittest.TestCase):
    """不建 PHREEQC：只验证注入量、元素倍比与"提交才扣库存"。"""

    def _make_sim(self):
        from coupled_simulation import CoupledSimulation
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=1)
        sim.comp_names = ["H", "O", "Charge", "Na", "Cl"]
        sim.n_comps = 5
        return sim

    @staticmethod
    def _wet_cell(sim, cell: int, liters: float) -> None:
        """给单元塞够 liters 水对应的粒子数（cell_counts 由粒子表推导）。"""
        n = round(liters / (sim.chem_field.particle_volume * 1000.0))
        sim.chem_field._cell_lists[cell].extend(range(1, n + 1))

    def test_solid_injection_is_stoichiometric_and_not_committed_early(self):
        sim = self._make_sim()
        state = kinetics.grain_state_from_moles(0.1, 58.44, 2170.0, 1)
        sim._solid_kinetics[0]["Halite"] = state
        sim._solid_phase_moles[0]["Halite"] = 0.1
        conc = np.zeros((1, 5))
        conc[0, 0] = 110.68
        conc[0, 1] = 55.35
        # 注入按单元真实水量换算：给单元 0 放够 0.3 L 水的粒子数。
        water_l = 0.3
        self._wet_cell(sim, 0, water_l)

        injected, records = sim._apply_kinetic_injections(
            conc, 0.017, np.array([True]))
        dissolved = records["solids"][0][2]
        self.assertGreater(dissolved, 0.0)
        vol = float(sim._chem_cell_water_liters()[0])
        self.assertAlmostEqual(vol, water_l, delta=vol * 1e-6)
        self.assertAlmostEqual(injected[0, 3], dissolved / vol, places=9)
        self.assertAlmostEqual(injected[0, 4], dissolved / vol, places=9)
        # 注入只是"拟扣"：真库存必须等 RunCells 收敛后由 commit 扣。
        self.assertAlmostEqual(state.moles, 0.1)
        self.assertAlmostEqual(
            sim._solid_phase_moles[0]["Halite"], 0.1)

        sim._commit_kinetic_injections(records)
        self.assertAlmostEqual(state.moles, 0.1 - dissolved)
        self.assertAlmostEqual(
            sim._solid_phase_moles[0]["Halite"], state.moles)

    def test_gas_injection_uses_bulk_and_inventory(self):
        sim = self._make_sim()
        sim.comp_names = ["H", "O", "Charge", "C"]
        sim.n_comps = 4
        sim._gas_comp_moles[0] = {"CO2(g)": 0.01}
        sim._gas_kinetic_cells.add(0)
        sim._gas_transfer_area[0] = 0.001
        conc = np.zeros((1, 4))
        conc[0, 0] = 110.68
        conc[0, 1] = 55.35
        self._wet_cell(sim, 0, 0.3)

        injected, records = sim._apply_kinetic_injections(
            conc, 0.017, np.array([True]))
        transferred = records["gases"][0][2]
        self.assertGreater(transferred, 0.0)
        vol = float(sim._chem_cell_water_liters()[0])
        self.assertAlmostEqual(
            injected[0, 3], transferred / vol, places=9)
        self.assertGreater(injected[0, 1], conc[0, 1])  # O 也按 CO2 倍比注入
        self.assertAlmostEqual(sim._gas_comp_moles[0]["CO2(g)"], 0.01)

        sim._commit_kinetic_injections(records)
        self.assertAlmostEqual(
            sim._gas_comp_moles[0]["CO2(g)"], 0.01 - transferred)

    def test_missing_element_component_fails_loudly(self):
        sim = self._make_sim()
        sim.comp_names = ["H", "O", "Charge"]  # 没有 Na/Cl
        state = kinetics.grain_state_from_moles(0.1, 58.44, 2170.0, 1)
        sim._solid_kinetics[0]["Halite"] = state
        conc = np.zeros((1, 3))
        conc[0, 0] = 110.68
        conc[0, 1] = 55.35
        with self.assertRaisesRegex(RuntimeError, "需要元素"):
            sim._apply_kinetic_injections(
                conc, 0.017, np.array([True]))

    def test_kinetics_time_scale_and_area_validation(self):
        sim = self._make_sim()
        sim.set_kinetics_time_scale(2.5)
        self.assertAlmostEqual(sim._kinetics_time_scale, 2.5)
        with self.assertRaises(ValueError):
            sim.set_kinetics_time_scale(0.0)
        sim.set_gas_transfer_areas({0: 0.02})
        self.assertAlmostEqual(sim._gas_transfer_area[0], 0.02)

    def test_vent_and_relocate_gas_inventory(self):
        from coupled_simulation import CoupledSimulation
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        sim._gas_comp_moles[0] = {"CO2(g)": 0.01}
        sim._gas_kinetic_cells.add(0)
        sim.relocate_gas_inventory([("CO2(g)", 0, 1, 0.004)])
        self.assertAlmostEqual(sim._gas_comp_moles[1]["CO2(g)"], 0.004)
        self.assertAlmostEqual(sim._gas_comp_moles[0]["CO2(g)"], 0.006)
        self.assertIn(1, sim._gas_kinetic_cells)
        sim.vent_gas(1, {"CO2(g)": 0.004})
        self.assertEqual(sim._gas_comp_moles[1], {})
        self.assertNotIn(1, sim._gas_kinetic_cells)


if __name__ == "__main__":
    unittest.main(verbosity=2)