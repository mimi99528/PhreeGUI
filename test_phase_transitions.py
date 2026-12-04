"""相变模型（phase_transitions）与耦合层接线的单元测试。

覆盖：
  - 固相热分解的化学计量配平（KMnO4 干/湿两路、NaHCO3）、Arrhenius 温度
    依赖与摩尔数上限；
  - H2O2 催化分解（催化剂提高表观速率）与放热；
  - CO2 亨利析出（开口/密闭、温度、盐析）；
  - HCl/乙醇/醋酸挥发（分压、顶空反压、摩尔数上限）；
  - CoupledSimulation 的分解/析出/挥发挥发接线（库存、气泡、顶空记账）。

全部为纯 Python 单元测试，不启动真实 PhreeqcRM。
"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import phase_transitions as phase
import substances
from coupled_simulation import CoupledSimulation, WATER_DENSITY_KG_M3
from vessel_model import VesselModel


_SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _atoms(formula: str) -> dict:
    """解析简单化学式（ASCII/Unicode 下标，忽略电荷/括号）。"""
    text = str(formula).replace("(g)", "").translate(_SUBSCRIPT)
    atoms = {}
    token = ""
    index = 0
    while index < len(text):
        ch = text[index]
        if ch.isupper():
            if token:
                _add_atoms(atoms, token)
            token = ch
        elif ch.islower():
            if not token:
                raise ValueError(f"化学式无法解析: {formula!r}")
            token += ch
        elif ch.isdigit():
            start = index
            while index < len(text) and text[index].isdigit():
                index += 1
            if not token:
                raise ValueError(f"化学式无法解析: {formula!r}")
            _add_atoms(atoms, token, int(text[start:index]))
            token = ""
            continue
        else:
            raise ValueError(f"化学式无法解析: {formula!r}")
        index += 1
    if token:
        _add_atoms(atoms, token)
    return atoms


def _add_atoms(atoms: dict, token: str, count: int = 1) -> None:
    atoms[token] = atoms.get(token, 0) + count


def _liquid_water_l(sim: CoupledSimulation, cell: int,
                    particles: int = 1000) -> float:
    for pid in range(particles):
        sim.chem_field.assign_particle(pid, cell)
    return (particles * float(sim.chem_field.particle_volume)
            * WATER_DENSITY_KG_M3)


class TestSolidDecomposition(unittest.TestCase):
    def test_stoichiometry_balances(self):
        for key, spec in phase.DECOMPOSITIONS.items():
            substance = substances.substance_by_key(key)
            base = _atoms(substance.formula)
            for products, wet in ((spec.wet, True), (spec.dry, False)):
                with self.subTest(key=key, wet=wet):
                    rhs = {}
                    for gas_name, ratio in products.gas:
                        for elem, count in _atoms(gas_name).items():
                            rhs[elem] = rhs.get(elem, 0) + count * ratio
                    for phase_name, ratio in products.solids:
                        solid = substances.solid_substance_for_phase(phase_name)
                        self.assertIsNotNone(solid)
                        for elem, count in _atoms(solid.formula).items():
                            rhs[elem] = rhs.get(elem, 0) + count * ratio
                    for name, ratio in products.residue:
                        for elem, count in _atoms(name).items():
                            rhs[elem] = rhs.get(elem, 0) + count * ratio
                    for elem, ratio in products.solution_elements:
                        rhs[elem] = rhs.get(elem, 0) + ratio
                    if products.vapor_mol:
                        for elem, count in _atoms("H2O").items():
                            rhs[elem] = (rhs.get(elem, 0)
                                         + count * products.vapor_mol)
                    lhs = dict(base)
                    if wet:
                        # 湿路多消耗的水由产物侧的 H 缺口反推（KMnO4 需
                        # 0.5 H2O；NaHCO3 的湿路不额外耗水）。
                        water = 0.5 * (
                            rhs.get("H", 0.0) - lhs.get("H", 0.0))
                        self.assertGreaterEqual(
                            water, 0.0, msg=f"{key} 湿路 H 不守恒")
                        lhs["H"] = lhs.get("H", 0.0) + 2.0 * water
                        lhs["O"] = lhs.get("O", 0.0) + water
                    for elem in set(lhs) | set(rhs):
                        self.assertAlmostEqual(
                            float(lhs.get(elem, 0)),
                            float(rhs.get(elem, 0)), places=9,
                            msg=f"{key}（wet={wet}）的 {elem} 不配平")

    def test_kmno4_wet_products_are_mno2_o2_and_koh(self):
        products = phase.DECOMPOSITIONS["kmno4_s"].wet
        self.assertEqual(dict(products.gas)["O2(g)"], 0.75)
        self.assertEqual(dict(products.solids)["Pyrolusite"], 1.0)
        self.assertEqual(dict(products.solution_elements)["K"], 1.0)

    def test_kmno4_dry_products_are_k2mno4_mno2_and_o2(self):
        products = phase.DECOMPOSITIONS["kmno4_s"].dry
        self.assertEqual(dict(products.gas)["O2(g)"], 0.5)
        self.assertEqual(dict(products.solids)["Pyrolusite"], 0.5)
        self.assertEqual(dict(products.residue)["K2MnO4"], 0.5)

    def test_arrhenius_rate_increases_with_temperature(self):
        spec = phase.DECOMPOSITIONS["kmno4_s"]
        cold = spec.rate_constant_s(25.0)
        warm = spec.rate_constant_s(200.0)
        hot = spec.rate_constant_s(300.0)
        self.assertLess(cold, warm)
        self.assertLess(warm, hot)
        # 200 ℃ 附近应在教学时间尺度内明显分解（每秒量级）。
        self.assertGreater(warm, 0.1)

    def test_decomposed_moles_is_bounded_and_dt_zero_is_noop(self):
        spec = phase.DECOMPOSITIONS["nahco3_s"]
        self.assertEqual(phase.decomposed_moles(spec, 1.0, 25.0, 0.0), 0.0)
        self.assertEqual(phase.decomposed_moles(spec, 0.0, 400.0, 1.0), 0.0)
        full = phase.decomposed_moles(spec, 1.0, 2000.0, 3600.0)
        self.assertAlmostEqual(full, 1.0, places=12)


class TestHydrogenPeroxide(unittest.TestCase):
    def test_catalyst_increases_rate(self):
        bare = phase.h2o2_rate_constant_s(25.0)
        catalyzed = phase.h2o2_rate_constant_s(
            25.0, {"KMnO4": 0.01, "Pyrolusite": 0.01})
        self.assertGreater(catalyzed, bare)
        self.assertGreater(catalyzed, 0.2)

    def test_rate_is_capped_and_temperature_monotonic(self):
        rate = phase.h2o2_rate_constant_s(200.0, {"Pyrolusite": 1.0e6})
        self.assertLessEqual(rate, phase.H2O2_MAX_RATE_S)
        self.assertLess(
            phase.h2o2_rate_constant_s(25.0, {"KMnO4": 0.1}),
            phase.h2o2_rate_constant_s(60.0, {"KMnO4": 0.1}))

    def test_decomposition_releases_half_o2_per_mol_and_is_bounded(self):
        self.assertEqual(phase.H2O2_O2_PER_MOL, 0.5)
        moles = phase.h2o2_decomposed_moles(
            0.01, 25.0, {"KMnO4": 1.0}, 0.1)
        self.assertGreater(moles, 0.0)
        self.assertLessEqual(moles, 0.01)
        self.assertEqual(
            phase.h2o2_decomposed_moles(0.01, 25.0, None, 0.0), 0.0)


class TestGasExsolution(unittest.TestCase):
    def test_co2_exsolves_above_henry_saturation_in_open_beaker(self):
        moles = phase.co2_exsolution_moles(
            c_bulk_mol_l=0.05, water_l=0.1, temp_c=25.0,
            p_headspace_co2_bar=phase.ATMOSPHERIC_CO2_PARTIAL_BAR,
            dt=1.0)
        self.assertGreater(moles, 0.0)

    def test_dilute_co2_stays_dissolved(self):
        moles = phase.co2_exsolution_moles(
            c_bulk_mol_l=1.0e-5, water_l=0.1, temp_c=25.0,
            p_headspace_co2_bar=phase.ATMOSPHERIC_CO2_PARTIAL_BAR,
            dt=1.0)
        self.assertEqual(moles, 0.0)

    def test_sealed_headspace_stops_exsolution(self):
        henry = phase.henry_mol_l_atm("CO2(g)", 25.0)
        c_sat_5bar = henry * 5.0
        moles = phase.co2_exsolution_moles(
            c_bulk_mol_l=c_sat_5bar * 0.9, water_l=0.1, temp_c=25.0,
            p_headspace_co2_bar=5.0, dt=1.0)
        self.assertEqual(moles, 0.0)

    def test_henry_solubility_drops_with_temperature_and_salinity(self):
        cold = phase.henry_mol_l_atm("CO2(g)", 25.0)
        hot = phase.henry_mol_l_atm("CO2(g)", 80.0)
        salty = phase.henry_mol_l_atm("CO2(g)", 25.0, salinity_mol_l=6.0)
        self.assertLess(hot, cold)
        self.assertLess(salty, cold)


class TestVolatilization(unittest.TestCase):
    def test_hcl_partial_pressure_grows_with_molality(self):
        dilute = phase.hcl_partial_pressure_bar(0.1, 25.0)
        conc = phase.hcl_partial_pressure_bar(12.0, 25.0)
        self.assertGreater(conc, dilute * 100.0)
        # 12 M 浓盐酸 25 ℃ 约 0.17 bar，明显高于稀酸。
        self.assertGreater(conc, 0.05)

    def test_ethanol_antoine_pressure_is_physical(self):
        # 纯乙醇 25 ℃ 蒸气压约 7.9 kPa ≈ 0.079 bar。
        spec = phase.VOLATILE_SPECS["Ethanol"]
        pure = phase.antoine_pressure_bar(spec.antoine_log10_mmhg, 25.0)
        self.assertAlmostEqual(pure, 0.079, delta=0.02)
        # 等摩尔乙醇/水按 Raoult 定律折半。
        half = phase.volatile_partial_pressure_bar(spec, 55.508, 25.0)
        self.assertAlmostEqual(half, pure * 0.5, delta=1.0e-6)

    def test_transfer_is_bounded_and_stops_at_headspace_pressure(self):
        spec = phase.VOLATILE_SPECS["Ethanol"]
        moved = phase.volatile_transfer_moles(
            1.0, 0.1, 0.0, 1.0, spec)
        self.assertGreater(moved, 0.0)
        self.assertLessEqual(moved, 1.0 * spec.max_fraction_per_step)
        self.assertEqual(
            phase.volatile_transfer_moles(1.0, 0.1, 0.2, 1.0, spec), 0.0)

    def test_headspace_partial_pressure_uses_dry_gas_inventory(self):
        vessel = VesselModel(mode="closed", headspace_l=0.5)
        vessel.add_gas({"HCl(g)": 0.01})
        pressure = phase.headspace_partial_pressure_bar(
            vessel, "HCl(g)", 25.0)
        self.assertAlmostEqual(pressure, 0.496, delta=0.02)
        open_vessel = VesselModel(mode="open")
        open_vessel.add_gas({"HCl(g)": 0.01})
        self.assertEqual(
            phase.headspace_partial_pressure_bar(open_vessel, "HCl(g)", 25.0),
            0.0)

    def test_hcl_gate_requires_acidic_solution(self):
        # 中性盐水的 HCl 分压几乎为零；浓酸显著。
        neutral = phase.hcl_partial_pressure_bar(1.0e-7, 25.0)
        acid = phase.hcl_partial_pressure_bar(12.0, 25.0)
        self.assertLess(neutral, 1.0e-15)
        self.assertGreater(acid, 0.05)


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


class TestDecompositionWiring(_SimFixture, unittest.TestCase):
    def test_dry_kmno4_heats_and_produces_solid_residue_and_gas(self):
        sim = self.make_sim(("K", "Mn", "O"), {"pH": np.zeros(8)})
        sim._solid_phase_moles[0]["KMnO4"] = 1.0
        sim.thermal.cell_temp[0] = 250.0

        stats = sim._step_decompositions(1.0)

        self.assertGreater(stats["decomposition_mol"], 0.0)
        self.assertEqual(stats["decomposition_cells"], 1)
        left = sim._solid_phase_moles[0].get("KMnO4", 0.0)
        self.assertLess(left, 1.0)
        mno2 = sim._solid_phase_moles[0].get("Pyrolusite", 0.0)
        self.assertGreater(mno2, 0.0)
        # 干路：K2MnO4 残渣 + O2。氧不再瞬间逃进顶空，而是先落在本格的孔隙
        # 薄层里（黑火药因此吃得到自己供的氧）；开口杯再由通大气边界把它
        # 交还出去，交出去的部分就是排气记账。
        self.assertGreater(sim._residue_moles[0].get("K2MnO4", 0.0), 0.0)
        made_o2 = sim.gas_film.moles_of(0, "O2(g)")
        self.assertGreater(made_o2, 0.0)
        self.assertAlmostEqual(made_o2, stats["decomposition_mol"] * 0.5,
                               places=15)
        self.assertEqual(sim.vessel.vented_gas_moles, 0.0)
        sim._step_gas_transport(1.0)
        self.assertGreater(sim.vessel.vented_gas_moles, 0.0)

    def test_wet_kmno4_produces_bubble_inventory_and_pending_koh(self):
        n_cells = 8
        sim = self.make_sim(
            ("K", "Mn", "O", "H"),
            {"pH": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.assertGreater(water_l, 0.0)
        sim._solid_phase_moles[0]["KMnO4"] = 1.0
        sim.thermal.cell_temp[0] = 250.0

        stats = sim._step_decompositions(1.0)

        decomposed = stats["decomposition_mol"]
        self.assertGreater(decomposed, 0.0)
        self.assertIn("Pyrolusite", sim._solid_phase_moles[0])
        self.assertGreater(
            sim._gas_comp_moles[0].get("O2(g)", 0.0), 0.0)
        self.assertIn(0, sim._gas_kinetic_cells)
        pending = sim._pending_solution_moles[0]
        self.assertGreater(pending.get("K", 0.0), 0.0)
        self.assertGreater(pending.get("H", 0.0), 0.0)
        self.assertNotIn("K2MnO4", sim._residue_moles[0])

    def test_rocks_without_decomposition_spec_do_nothing(self):
        sim = self.make_sim(("Ca", "C", "O"), {"pH": np.zeros(8)})
        sim._solid_phase_moles[0]["Calcite"] = 5.0
        sim.thermal.cell_temp[0] = 500.0
        stats = sim._step_decompositions(10.0)
        self.assertEqual(stats["decomposition_mol"], 0.0)
        self.assertAlmostEqual(sim._solid_phase_moles[0]["Calcite"], 5.0)


class TestPhaseTransitionWiring(_SimFixture, unittest.TestCase):
    def test_h2o2_is_catalyzed_by_kmno4_and_releases_o2(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "Peroxide"),
            {"pH": np.full(n_cells, 7.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        headings = {
            "pH": np.full(n_cells, 7.0),
            "mass_H2O": np.where(
                np.arange(n_cells) == 0, water_l, 0.0),
        }
        self.set_selected_output(sim, headings)
        sim._solid_phase_moles[0]["KMnO4"] = 0.01
        new_conc = np.zeros((n_cells, 3))
        new_conc[0, 2] = 1.0  # 1 M H2O2

        before = float(new_conc[0, 2])
        stats = sim._apply_phase_transitions(
            new_conc, 0.1, self.mask(sim, [0]))

        self.assertGreater(stats["h2o2_decomposed_mol"], 0.0)
        self.assertLess(float(new_conc[0, 2]), before)
        o2 = sim._gas_comp_moles[0].get("O2(g)", 0.0)
        self.assertAlmostEqual(
            o2, stats["h2o2_decomposed_mol"] * 0.5, places=12)
        self.assertGreater(stats["phase_heat_w"], 0.0)
        self.assertGreater(sim._h2o2_heat_w[0], 0.0)

    def test_h2o2_without_catalyst_is_negligible(self):
        n_cells = 8
        sim = self.make_sim(("H", "O", "Peroxide"), {"pH": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(
            sim, {"pH": np.zeros(n_cells),
                  "mass_H2O": np.where(
                      np.arange(n_cells) == 0, water_l, 0.0)})
        new_conc = np.zeros((n_cells, 3))
        new_conc[0, 2] = 1.0

        stats = sim._apply_phase_transitions(
            new_conc, 0.1, self.mask(sim, [0]))

        self.assertEqual(stats["h2o2_decomposed_mol"], 0.0)
        self.assertEqual(sim._gas_comp_moles[0], {})

    def test_caco3_acid_co2_bubbles_into_cell_inventory(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "C", "Cl"),
            {"pH": np.full(n_cells, 2.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 2.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_CO2(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 0.5, 0.0),
            "m_Cl-(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 12.0, 0.0),
        })
        new_conc = np.zeros((n_cells, 4))
        new_conc[0] = [12.0, 1.0, 0.5, 12.0]

        stats = sim._apply_phase_transitions(
            new_conc, 0.5, self.mask(sim, [0]))

        self.assertGreater(stats["exsolved_gas_mol"], 0.0)
        self.assertGreater(
            sim._gas_comp_moles[0].get("CO2(g)", 0.0), 0.0)
        self.assertIn(0, sim._gas_kinetic_cells)
        # 析出的 CO2 从元素总量里扣除（C 1、O 2）。
        self.assertLess(float(new_conc[0, 2]), 0.5)
        self.assertLess(float(new_conc[0, 1]), 1.0)

    def test_exsolution_is_capped_by_available_carbon(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "C", "Cl"),
            {"pH": np.full(n_cells, 2.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 2.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            # m_CO2 与元素总量故意不一致：析出量必须按 C 库存封顶。
            "m_CO2(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 1.0, 0.0),
            "m_Cl-(mol/kgw)": np.zeros(n_cells),
        })
        new_conc = np.zeros((n_cells, 4))
        new_conc[0] = [1.0, 0.02, 0.01, 0.0]

        stats = sim._apply_phase_transitions(
            new_conc, 0.5, self.mask(sim, [0]))

        available = 0.01 * water_l
        self.assertAlmostEqual(stats["exsolved_gas_mol"], available, places=12)
        self.assertAlmostEqual(float(new_conc[0, 2]), 0.0, places=12)
        self.assertAlmostEqual(float(new_conc[0, 1]), 0.0, places=12)

    def test_hcl_volatilization_capped_by_chloride_inventory(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "Cl"),
            {"pH": np.full(n_cells, -1.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, -1.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            # 读到的 m_Cl- 远高于元素总量：不允许挥发凭空多于库存。
            "m_Cl-(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 12.0, 0.0),
        })
        new_conc = np.zeros((n_cells, 2))
        new_conc[0] = [1.0, 0.001]

        stats = sim._apply_phase_transitions(
            new_conc, 1.0, self.mask(sim, [0]))

        available = 0.001 * water_l
        self.assertGreater(stats["volatilized_mol"], 0.0)
        self.assertLess(stats["volatilized_mol"], available)
        self.assertAlmostEqual(
            float(new_conc[0, 1]),
            (available - stats["volatilized_mol"]) / water_l,
            places=12)

    def test_sealed_vessel_headspace_suppresses_co2_exsolution(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "O", "C", "Cl"),
            {"pH": np.full(n_cells, 2.0),
             "mass_H2O": np.zeros(n_cells)})
        sim.vessel = VesselModel(mode="closed", headspace_l=0.5)
        # 顶空 CO2 分压已足够高（约 149 bar），盐水亨利常数降低后仍饱和。
        sim.vessel.dry_gas_moles["CO2"] = 3.0
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 2.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_CO2(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 0.5, 0.0),
            "m_Cl-(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 12.0, 0.0),
        })
        new_conc = np.zeros((n_cells, 4))
        new_conc[0] = [12.0, 1.0, 0.5, 12.0]

        stats = sim._apply_phase_transitions(
            new_conc, 0.5, self.mask(sim, [0]))

        self.assertEqual(stats["exsolved_gas_mol"], 0.0)
        self.assertEqual(sim._gas_comp_moles[0], {})

    def test_concentrated_hcl_volatilizes_into_closed_headspace(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "Cl"),
            {"pH": np.full(n_cells, -1.0),
             "mass_H2O": np.zeros(n_cells)})
        sim.vessel = VesselModel(mode="closed", headspace_l=0.5)
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, -1.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_Cl-(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 12.0, 0.0),
        })
        new_conc = np.zeros((n_cells, 2))
        new_conc[0] = [12.0, 12.0]

        stats = sim._apply_phase_transitions(
            new_conc, 1.0, self.mask(sim, [0]))

        self.assertGreater(stats["volatilized_mol"], 0.0)
        self.assertGreater(sim.vessel.dry_gas_moles.get("HCl", 0.0), 0.0)
        self.assertLess(float(new_conc[0, 0]), 12.0)
        self.assertLess(float(new_conc[0, 1]), 12.0)

    def test_dilute_hcl_does_not_volatilize_from_neutral_solution(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "Cl"),
            {"pH": np.full(n_cells, 7.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 7.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_Cl-(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 0.1, 0.0),
        })
        new_conc = np.zeros((n_cells, 2))
        new_conc[0] = [1.0e-7, 0.1]

        stats = sim._apply_phase_transitions(
            new_conc, 1.0, self.mask(sim, [0]))

        self.assertLess(stats["volatilized_mol"], 1.0e-15)

    def test_ethanol_and_acetate_volatilize(self):
        n_cells = 8
        sim = self.make_sim(
            ("H", "Ethanol", "Acetate"),
            {"pH": np.full(n_cells, 3.0),
             "mass_H2O": np.zeros(n_cells)})
        water_l = _liquid_water_l(sim, 0)
        self.set_selected_output(sim, {
            "pH": np.full(n_cells, 3.0),
            "mass_H2O": np.where(np.arange(n_cells) == 0, water_l, 0.0),
            "m_Ethanol(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 17.0, 0.0),
            "m_HAcetate(mol/kgw)": np.where(
                np.arange(n_cells) == 0, 1.0, 0.0),
        })
        new_conc = np.zeros((n_cells, 3))
        new_conc[0] = [1.0, 17.0, 1.0]

        stats = sim._apply_phase_transitions(
            new_conc, 1.0, self.mask(sim, [0]))

        self.assertGreater(stats["volatilized_mol"], 0.0)
        self.assertGreater(sim.vessel.vented_gas_moles, 0.0)
        self.assertLess(float(new_conc[0, 1]), 17.0)
        self.assertLess(float(new_conc[0, 2]), 1.0)


class TestPendingSolutionInjection(_SimFixture, unittest.TestCase):
    def test_pending_elements_are_injected_once_per_real_water(self):
        sim = self.make_sim(("K", "Mn", "O", "H"), {"pH": np.zeros(8)})
        water_l = _liquid_water_l(sim, 0)
        sim._pending_solution_moles[0] = {"K": 0.001, "H": 0.001}
        cell_conc = np.zeros((8, 4))

        result, applied = sim._apply_pending_solution_moles(cell_conc)

        self.assertEqual(applied, [0])
        self.assertAlmostEqual(
            float(result[0, 0]), 0.001 / water_l)
        self.assertAlmostEqual(
            float(result[0, 3]), 0.001 / water_l)
        sim._clear_pending_solution_moles(applied)
        self.assertEqual(sim._pending_solution_moles[0], {})

    def test_dry_cell_keeps_pending_moles(self):
        sim = self.make_sim(("K", "Mn", "O", "H"), {"pH": np.zeros(8)})
        sim._pending_solution_moles[0] = {"K": 0.001}
        cell_conc = np.zeros((8, 4))

        result, applied = sim._apply_pending_solution_moles(cell_conc)

        self.assertEqual(applied, [])
        self.assertTrue(np.all(result == 0.0))
        self.assertAlmostEqual(sim._pending_solution_moles[0]["K"], 0.001)

    def test_missing_component_raises_instead_of_silent_loss(self):
        sim = self.make_sim(("K", "Mn", "O", "H"), {"pH": np.zeros(8)})
        _liquid_water_l(sim, 0)
        sim._pending_solution_moles[0] = {"Na": 0.001}
        with self.assertRaises(RuntimeError):
            sim._apply_pending_solution_moles(np.zeros((8, 4)))


class TestGuiBubbleSpawning(unittest.TestCase):
    """GUI：化学层新增气体 → 可见气泡（防止"气只在账上、不在画面里"）。"""

    def _make_host(self, inventories, counts, bubbles=None):
        from types import MethodType

        from coupled_chemistry_physics_gui import SimulationWorker

        coupled = SimpleNamespace(
            _gas_comp_moles=inventories,
            chem_field=SimpleNamespace(
                cell_counts=np.asarray(counts, dtype=np.int64)),
            cell_center=lambda cell: np.array([0.0, 0.2, 0.0]),
            gas_moles=lambda cell: dict(inventories[cell]),
            vent_gas=MagicMock(),
            _position_to_cell_id=lambda pos: np.zeros(
                len(pos), dtype=np.int32),
        )
        host = SimpleNamespace(
            mesh_system=SimpleNamespace(
                boundary_min=np.array([-0.4, 0.0, -0.4]),
                boundary_max=np.array([0.4, 1.2, 0.4])),
            coupled_sim=coupled,
            gas_bubbles_updated=MagicMock(),
            status_message=MagicMock(),
            _bubbles=[] if bubbles is None else bubbles,
            _pending_bubble_clusters=[],
            _bubble_serial=100,
            BUBBLE_MAX_RADIUS=SimulationWorker.BUBBLE_MAX_RADIUS,
            BUBBLE_BATCH_LIMIT=SimulationWorker.BUBBLE_BATCH_LIMIT,
            BUBBLE_ACTIVE_LIMIT=SimulationWorker.BUBBLE_ACTIVE_LIMIT,
        )
        host._bubble_radius_for_moles = (
            SimulationWorker._bubble_radius_for_moles)
        for name in (
                "_bubble_piece_count", "_make_bubble_cluster",
                "_queue_bubble_cluster", "_release_pending_bubble_clusters",
                "_constrain_bubble_cluster", "_sync_bubble_inventories",
                "_spawn_bubbles_for_inventory",
                # 物理后端现在是构造注入的，方法里靠 `_require_mesh()` 取它，
                # 所以这个护栏也得一起绑到假宿主上。
                "_require_mesh"):
            setattr(host, name, MethodType(getattr(SimulationWorker, name), host))
        return host

    def test_new_chemical_gas_spawns_bubbles_only_once(self):
        inventories = [{}, {"CO2(g)": 1.0e-4}]
        host = self._make_host(inventories, [4, 4])

        host._spawn_bubbles_for_inventory(1.2)
        first = len(host._bubbles)
        self.assertGreater(first, 0)
        self.assertEqual(host.coupled_sim.vent_gas.call_count, 0)

        host._spawn_bubbles_for_inventory(1.2)
        self.assertEqual(len(host._bubbles), first)

    def test_dry_cell_gas_vents_without_bubbles(self):
        inventories = [{"O2(g)": 1.0e-4}, {}]
        host = self._make_host(inventories, [0, 4])

        host._spawn_bubbles_for_inventory(1.2)

        self.assertEqual(host._bubbles, [])
        host.coupled_sim.vent_gas.assert_called_once()
        cell, components = host.coupled_sim.vent_gas.call_args[0]
        self.assertEqual(cell, 0)
        self.assertAlmostEqual(components["O2(g)"], 1.0e-4)


if __name__ == "__main__":
    unittest.main()
