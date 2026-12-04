"""碘的固→气升华通路、显色现象与蔗糖/淀粉登记的单元测试。

覆盖：
  - 碘的固相蒸气压（Antoine）对文献值、三相点，以及登记焓与系数斜率自洽；
  - 升华传质随温度、顶空反压自限、单步封顶（纯固体活度=1，不乘摩尔分数）；
  - CoupledSimulation 的升华接线（固相库存→孔隙薄层、吸热为负、现象文案）；
  - 显色规则（碘遇淀粉变蓝优先于碘水黄褐，且必须真有淀粉固相）；
  - 蔗糖/淀粉按拟元素投放（溶解不注入 C/H/O）与燃烧/热解配平、LHV 量级；
  - 只出炭不出可燃气体的热解闸门（否则糖永远不炭化）。

全部为纯 Python 单元测试，不启动真实 PhreeqcRM。
"""

import math
import unittest
from unittest.mock import MagicMock

import numpy as np

import combustion
import phase_transitions as phase
import substances
from coupled_simulation import CoupledSimulation, WATER_DENSITY_KG_M3
from vessel_model import VesselModel


R_J_MOL_K = 8.314462618
MMHG_TO_PA = 101325.0 / 760.0


def _pascal(temp_c: float) -> float:
    return (phase.sublimation_pressure_bar(phase.SUBLIMATION_SPECS["I2"],
                                           temp_c) * 1.0e5)


class _SimFixture:
    """构造最小 CoupledSimulation（无真实 PhreeqcRM），用于接线测试。"""

    def make_sim(self, comp_names, headings, chem_grid_dim=2):
        n_cells = chem_grid_dim ** 3
        rm = MagicMock()
        sim = CoupledSimulation(phreeqc_rm=rm, chem_grid_dim=chem_grid_dim)
        sim.n_comps = len(comp_names)
        sim.comp_names = list(comp_names)
        self.rm = rm
        self.set_selected_output(sim, headings)
        return sim

    def set_selected_output(self, sim, values_by_heading):
        headings = list(values_by_heading)
        n_cells = sim.chem_field.n_cells
        matrix = np.zeros((n_cells, len(headings)), dtype=np.float64)
        for col, name in enumerate(headings):
            matrix[:, col] = values_by_heading[name]
        rm = self.rm
        rm.GetSelectedOutputCount.return_value = 1
        rm.GetSelectedOutputHeadings.return_value = headings
        rm.GetSelectedOutputRowCount.return_value = n_cells
        rm.GetSelectedOutputColumnCount.return_value = len(headings)
        # PhreeqcRM 0.0.17 实测列主序。
        rm.GetSelectedOutput.return_value = matrix.T.flatten()

    @staticmethod
    def mask(sim, cells):
        mask = np.zeros(sim.chem_field.n_cells, dtype=bool)
        mask[list(cells)] = True
        return mask

    @staticmethod
    def fill_cell(sim, cell, particles):
        """往一格里放若干水粒子，剩下的孔隙就是升华要爬进去的气空间。"""
        for pid in range(particles):
            sim.chem_field.assign_particle(pid, cell)
        return (particles * float(sim.chem_field.particle_volume)
                * WATER_DENSITY_KG_M3)

    def flood_cell(self, sim, cell):
        """灌满一格：水体积 ≥ 格体积，孔隙气空间被压到 0。"""
        per_particle = (float(sim.chem_field.particle_volume)
                        * WATER_DENSITY_KG_M3)
        return self.fill_cell(
            sim, cell, math.ceil(sim.gas_film.cell_volume_l / per_particle) + 1)


class TestSublimationThermodynamics(unittest.TestCase):
    """Antoine 系数必须是实测过的固相蒸气压，不是随手拟合的曲线。"""

    def test_room_temperature_pressure_matches_literature(self):
        # 文献：碘 25 ℃ 蒸气压 40.6 Pa（4.07e-4 bar）
        self.assertAlmostEqual(_pascal(25.0), 40.6, delta=1.5)

    def test_triple_point_pressure_matches_literature(self):
        # 三相点 113.6 ℃、0.121 bar：越过它固体就该熔/沸，不再是升华
        self.assertAlmostEqual(
            phase.antoine_pressure_bar(
                phase.SUBLIMATION_SPECS["I2"].antoine_log10_mmhg, 113.6),
            0.121, delta=0.02)

    def test_pressure_increases_monotonically(self):
        values = [_pascal(t) for t in (0.0, 25.0, 60.0, 100.0)]
        for low, high in zip(values, values[1:]):
            self.assertLess(low, high)
        # 100 ℃ 时约 6 kPa：碘瓶泡热水看得见紫烟，量级必须对得上
        self.assertAlmostEqual(_pascal(100.0) / 1000.0, 6.0, delta=1.0)

    def test_registered_heat_matches_antoine_slope(self):
        # Clausius–Clapeyron：ln(p2/p1) = −ΔH/R·(1/T2 − 1/T1)
        t1, t2 = 15.0, 35.0
        k1, k2 = 1.0 / (t1 + 273.15), 1.0 / (t2 + 273.15)
        implied = (R_J_MOL_K * math.log(_pascal(t2) / _pascal(t1))
                   / (k1 - k2))
        spec = phase.SUBLIMATION_SPECS["I2"]
        self.assertAlmostEqual(float(spec.delta_h_sub_j_mol) / implied,
                               1.0, delta=0.03)
        # 文献 ΔHsub(I2) = 62.4 kJ/mol
        self.assertAlmostEqual(implied / 62400.0, 1.0, delta=0.03)


class TestSublimationTransfer(unittest.TestCase):
    """升华速率：纯水面上方的固体、开口与密闭、封顶。"""

    SPEC = phase.SUBLIMATION_SPECS["I2"]

    def _moved(self, amount, temp_c, p_back, dt):
        return phase.sublimation_transfer_moles(
            amount, temp_c, p_back, dt, self.SPEC)

    def test_open_vessel_sublimes_and_sealed_saturates(self):
        moved_open = self._moved(1.0e-3, 25.0, 0.0, 1.0)
        self.assertGreater(moved_open, 0.0)
        # 升华是慢过程：常温 1 秒只能吃掉表面一点点，不会一格瞬间消失
        self.assertLess(moved_open, 1.0e-3 * self.SPEC.max_fraction_per_step)
        # 顶空已饱和 → 净推动力 0 → 一滴也不升
        saturated = phase.antoine_pressure_bar(
            self.SPEC.antoine_log10_mmhg, 25.0)
        self.assertEqual(self._moved(1.0e-3, 25.0, saturated, 1.0), 0.0)
        self.assertGreater(self._moved(1.0e-3, 25.0, saturated * 0.5, 1.0),
                           0.0)

    def test_hot_solid_sublimes_faster(self):
        cold = self._moved(1.0e-3, 25.0, 0.0, 1.0)
        warm = self._moved(1.0e-3, 60.0, 0.0, 1.0)
        hot = self._moved(1.0e-3, 100.0, 0.0, 1.0)
        self.assertLess(cold, warm)
        self.assertLess(warm, hot)
        # 100 ℃ 一秒约 3%（实测值），必须仍受单步封顶约束
        self.assertLess(hot, 1.0e-3 * self.SPEC.max_fraction_per_step)

    def test_back_pressure_ratio_tracks_distance_from_saturation(self):
        # 远离饱和时 fraction ≈ k·Δp·dt，反压砍掉一半推动力就少升约一半
        p_sat = phase.antoine_pressure_bar(
            self.SPEC.antoine_log10_mmhg, 25.0)
        full = self._moved(1.0e-6, 25.0, 0.0, 0.01)
        half = self._moved(1.0e-6, 25.0, p_sat * 0.5, 0.01)
        self.assertAlmostEqual(half / full, 0.5, delta=0.02)

    def test_guards_on_empty_inputs(self):
        self.assertEqual(self._moved(0.0, 25.0, 0.0, 1.0), 0.0)
        self.assertEqual(self._moved(1.0e-3, 25.0, 0.0, 0.0), 0.0)
        self.assertEqual(self._moved(1.0e-3, 25.0, 0.0, -1.0), 0.0)

    def test_headspace_back_pressure_uses_stored_dry_gas(self):
        closed = VesselModel(mode="closed", headspace_l=0.5)
        closed.add_gas({"I2(g)": 1.0e-5})
        pressure = phase.headspace_partial_pressure_bar(closed, "I2(g)", 25.0)
        # nRT/V = 1e-5·8.314·298.15/5e-4 Pa ≈ 49.7 Pa ≈ 4.9e-4 bar
        self.assertAlmostEqual(pressure, 4.9e-4, delta=1.0e-4)
        open_vessel = VesselModel(mode="open")
        open_vessel.add_gas({"I2(g)": 1.0e-5})
        self.assertEqual(
            phase.headspace_partial_pressure_bar(
                open_vessel, "I2(g)", 25.0), 0.0)


class TestSublimationWiring(_SimFixture, unittest.TestCase):
    """耦合层：固相库存 → 本格孔隙气体，吸热进热学段，现象报给界面。"""

    def _sim_with_iodine(self, temp_c, particles=400, solid=1.0e-3):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "I"),
            {"pH": np.full(n_cells, 7.0), "mass_H2O": np.zeros(n_cells)})
        water_l = self.fill_cell(sim, 0, particles)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 7.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
        })
        sim._solid_phase_moles[0]["I2"] = solid
        sim.thermal.cell_temp[0] = temp_c
        return sim, water_l

    def test_iodine_sublimes_into_cell_gas_and_absorbs_heat(self):
        sim, water_l = self._sim_with_iodine(60.0)
        gas_l = sim.gas_film.gas_volume_l(water_l)
        self.assertGreater(gas_l, 0.0)
        before = float(sim._solid_phase_moles[0]["I2"])

        stats = sim._apply_phase_transitions(
            np.zeros((sim.chem_field.n_cells, 3)), 1.0, self.mask(sim, [0]))

        moved = stats["sublimed_mol"]
        self.assertGreater(moved, 0.0)
        self.assertAlmostEqual(
            sim.gas_film.moles_of(0, "I2(g)"), moved, places=15)
        self.assertAlmostEqual(
            float(sim._solid_phase_moles[0]["I2"]), before - moved, places=15)
        # 升华吸热：热源数组与 phase_heat_w 都必须是负值（约定：放热为正）
        spec = phase.SUBLIMATION_SPECS["I2"]
        self.assertAlmostEqual(
            float(sim._sublimation_heat_w[0]),
            -moved * float(spec.delta_h_sub_j_mol) / 1.0, places=6)
        self.assertLess(stats["phase_heat_w"], 0.0)
        self.assertEqual(sim._frame_observations.get("sublimation_I2"),
                         "紫色碘蒸气")

    def test_flooded_cell_does_not_sublime(self):
        # 固体表面没有气相可升华，进水溶液走上面的亨利挥发通路
        sim, water_l = self._sim_with_iodine(60.0)
        water_l = self.flood_cell(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(sim.chem_field.n_cells, 7.0),
            "mass_H2O": np.where(
                np.arange(sim.chem_field.n_cells) == 0, water_l, 0.0),
        })
        self.assertAlmostEqual(sim.gas_film.gas_volume_l(water_l), 0.0,
                               places=12)
        stats = sim._apply_phase_transitions(
            np.zeros((sim.chem_field.n_cells, 3)), 1.0, self.mask(sim, [0]))
        self.assertEqual(stats["sublimed_mol"], 0.0)
        self.assertAlmostEqual(float(sim._solid_phase_moles[0]["I2"]), 1.0e-3)
        self.assertEqual(sim.gas_film.moles_of(0, "I2(g)"), 0.0)

    def test_saturated_headspace_stops_sublimation(self):
        sim, _water = self._sim_with_iodine(25.0)
        open_moved = phase.sublimation_transfer_moles(
            1.0e-3, 25.0, 0.0, 1.0, phase.SUBLIMATION_SPECS["I2"])
        sim.vessel = VesselModel(mode="closed", headspace_l=0.5)
        # 顶空先装到饱和：n = pV/RT，与升华推动力自洽
        p_sat_pa = phase.antoine_pressure_bar(
            phase.SUBLIMATION_SPECS["I2"].antoine_log10_mmhg,
            25.0) * 1.0e5
        n_sat = p_sat_pa * 0.5e-3 / (R_J_MOL_K * 298.15)
        sim.vessel.add_gas({"I2(g)": n_sat})

        stats = sim._apply_phase_transitions(
            np.zeros((sim.chem_field.n_cells, 3)), 1.0, self.mask(sim, [0]))

        self.assertGreater(open_moved, 0.0)
        self.assertLess(stats["sublimed_mol"], open_moved * 0.1)


class TestColourReactions(_SimFixture, unittest.TestCase):
    """显色只观察、不动库存；表序即优先级，且必须真有那块固相。"""

    def _sim_with_iodine_water(self, molal_i2, starch):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "I"),
            {"pH": np.full(n_cells, 7.0), "mass_H2O": np.zeros(n_cells)})
        water_l = self.fill_cell(sim, 0, 400)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 7.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_I2(mol/kgw)": np.where(
                np.arange(n_cells) == 0, molal_i2, 0.0),
        })
        if starch:
            sim._solid_phase_moles[0]["Starch"] = 1.0e-3
        return sim

    def _observe(self, sim):
        sim._apply_phase_transitions(
            np.zeros((sim.chem_field.n_cells, 3)), 1.0, self.mask(sim, [0]))
        return sim._frame_observations

    def test_starch_turns_the_drop_blue(self):
        seen = self._observe(self._sim_with_iodine_water(1.0e-4, starch=True))
        self.assertEqual(seen.get("iodine_starch"), "碘遇淀粉变蓝")
        # 报表序第一条就收手：变蓝时不该再叠一条"碘水黄褐"
        self.assertNotIn("iodine_brown", seen)

    def test_plain_iodine_water_reads_brown(self):
        seen = self._observe(self._sim_with_iodine_water(1.0e-3, starch=False))
        self.assertEqual(seen.get("iodine_brown"), "碘水呈黄褐")
        self.assertNotIn("iodine_starch", seen)

    def test_below_threshold_reports_nothing(self):
        seen = self._observe(self._sim_with_iodine_water(1.0e-6, starch=True))
        self.assertNotIn("iodine_starch", seen)
        self.assertNotIn("iodine_brown", seen)

    def test_rules_never_touch_inventory(self):
        sim = self._sim_with_iodine_water(1.0e-3, starch=True)
        solid_before = float(sim._solid_phase_moles[0]["Starch"])
        self._observe(sim)
        self.assertAlmostEqual(float(sim._solid_phase_moles[0]["Starch"]),
                               solid_before)

    def test_iodine_crystal_touching_starch_turns_blue(self):
        # 真实 RM 实测：中性含氧水里 m_I2 只有 1.4e-16 mol/kgw（碘被氧化成
        # IO3-/I-），只看溶液浓度这条道，"碘晶体压在粉面上"就不会发蓝。
        sim = self._sim_with_iodine_water(0.0, starch=True)
        sim._solid_phase_moles[0]["I2"] = 1.0e-4
        seen = self._observe(sim)
        self.assertEqual(seen.get("iodine_starch_contact"), "碘遇淀粉变蓝")
        self.assertNotIn("iodine_brown", seen)

    def test_iodine_crystal_without_starch_reports_nothing(self):
        sim = self._sim_with_iodine_water(0.0, starch=False)
        sim._solid_phase_moles[0]["I2"] = 1.0e-4
        seen = self._observe(sim)
        self.assertNotIn("iodine_starch", seen)
        self.assertNotIn("iodine_starch_contact", seen)
        self.assertNotIn("iodine_brown", seen)

    def test_rules_sharing_a_species_are_ordered_by_sensitivity(self):
        # 命中即停，所以"最灵敏的那条"必须排在前面，否则弱信号会被粗规则抢掉。
        by_species: dict = {}
        for rule in substances.COLOUR_REACTIONS:
            if not rule.aq_species:
                continue
            by_species.setdefault(rule.aq_species, []).append(
                float(rule.min_molality_mol_kgw))
        for species, thresholds in by_species.items():
            with self.subTest(species=species):
                self.assertEqual(thresholds, sorted(thresholds),
                                 f"{species} 的规则没按检测限从低到高排")


class TestSugarRegistry(unittest.TestCase):
    """蔗糖/淀粉：拟元素投放、燃烧与热解配平、LHV 量级。"""

    def test_dissolution_injects_the_whole_molecule(self):
        # 按化学式拆会往水里灌 12 C + 11 H + 5 O，等于糖一进溶液就自己矿化了
        self.assertEqual(substances.aqueous_elements("sucrose_s"),
                         {"Sucrose": 1.0})
        self.assertEqual(substances.aqueous_elements("starch_s"),
                         {"Starch": 1.0})
        self.assertEqual(substances.aqueous_elements_for_phase("Sucrose"),
                         {"Sucrose": 1.0})
        self.assertEqual(substances.aqueous_elements_for_phase("Starch"),
                         {"Starch": 1.0})

    def test_phase_names_resolve_to_registered_substances(self):
        for phase_name, key in (("Sucrose", "sucrose_s"),
                                ("Starch", "starch_s"),
                                ("I2", "i2_s")):
            found = substances.solid_substance_for_phase(phase_name)
            self.assertIsNotNone(found, phase_name)
            self.assertEqual(found.key, key)

    def test_pyrolysis_balance_is_char_plus_steam(self):
        # 糖的热解没有可燃气体：C 全进炭，H 全进水汽，O 只够水汽那一份
        expected = {"sucrose_s": (12, 22, 11), "starch_s": (6, 10, 5)}
        for key, (carbon, hydrogen, oxygen) in expected.items():
            spec = combustion.FUELS[key]
            with self.subTest(fuel=key):
                self.assertEqual(spec.pyrolysis_products, ())
                self.assertEqual(spec.pyrolysis_char_per_mol, float(carbon))
                self.assertEqual(spec.pyrolysis_water_vapor_per_mol,
                                 float(oxygen))
                self.assertEqual(2.0 * spec.pyrolysis_water_vapor_per_mol,
                                 float(hydrogen))

    def test_heating_value_per_kg_matches_literature(self):
        # 口径与 ethanol 一致：heat_j_per_mol 是 LHV（产物水为蒸汽）
        literature = {"sucrose_s": 15.07e6, "starch_s": 15.59e6}
        for key, per_kg in literature.items():
            spec = combustion.FUELS[key]
            with self.subTest(fuel=key):
                actual = float(spec.heat_j_per_mol) / (
                    float(spec.molar_mass_g) * 1.0e-3)
                self.assertAlmostEqual(actual / per_kg, 1.0, delta=0.03)

    def test_char_only_fuel_still_pyrolyses(self):
        # 闸门只看 pyrolysis_products 的话，糖这种"只出炭和水汽"的燃料永不炭化
        model = combustion.CombustionModel()
        spec = combustion.FUELS["sucrose_s"]
        temp = model.pyrolysis_threshold_c + 20.0
        result = model.step(
            1.0, np.array([temp]), {0: {"sucrose_s": 1.0e-3}},
            available_oxygen_mol=0.0)
        self.assertEqual(result.combustion_moles, 0.0)
        self.assertGreater(result.pyrolysis_moles, 0.0)
        pyro = result.pyrolysis_moles
        self.assertAlmostEqual(result.cell_char_mol[0],
                               pyro * spec.pyrolysis_char_per_mol, places=15)
        self.assertAlmostEqual(result.cell_water_vapor_mol[0],
                               pyro * spec.pyrolysis_water_vapor_per_mol,
                               places=15)
        self.assertEqual(result.cell_gas_products.get(0, {}).get("CO2"), None)
        self.assertGreater(result.heat_j_by_cell[0], 0.0)

    def test_cold_sugar_does_not_pyrolyse(self):
        model = combustion.CombustionModel()
        result = model.step(
            1.0, np.array([model.pyrolysis_threshold_c - 20.0]),
            {0: {"sucrose_s": 1.0e-3}}, available_oxygen_mol=0.0)
        self.assertEqual(result.pyrolysis_moles, 0.0)
        self.assertEqual(result.cell_char_mol, {})


class TestSublimationRegistration(unittest.TestCase):
    """升华登记本身的形状检查：漏一条就等于这条路静默不存在。"""

    def test_every_spec_names_a_solid_phase_and_a_gas(self):
        for key, spec in phase.SUBLIMATION_SPECS.items():
            with self.subTest(spec=key):
                self.assertEqual(key, spec.key)
                self.assertTrue(spec.gas_name.endswith("(g)"))
                self.assertGreater(float(spec.delta_h_sub_j_mol), 0.0)
                self.assertGreater(float(spec.transfer_coeff_per_bar_s), 0.0)
                self.assertTrue(0.0 < float(spec.max_fraction_per_step) <= 1.0)
                self.assertTrue(spec.observation)
                # 固相侧必须有个能放库存的相名（升华从固相库存里扣）
                self.assertIsNotNone(
                    substances.solid_substance_for_phase(key))


if __name__ == "__main__":
    unittest.main()
