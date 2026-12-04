"""动力学析出/成核的单元测试 + CoupledSimulation 注入/提交测试。"""

import unittest

import numpy as np

from coupled_simulation import CoupledSimulation, CHEM_GRID_DIM
from reaction_kinetics import (
    GrainState,
    NUCLEATION_SI_THRESHOLD,
    integrate_precipitation,
    nucleation_state,
    precipitation_rate,
)


class TestPrecipitationKinetics(unittest.TestCase):
    def test_no_precipitation_below_saturation(self):
        state = GrainState(0.01, 0.01, 1.0e-4, 1.0e-4)
        amount = integrate_precipitation(
            state, 1.0, "mass_transfer", si=-0.5,
            kd_m_s=1.3e-5, solubility_mol_l=6.1)
        self.assertEqual(amount, 0.0)
        self.assertEqual(state.moles, 0.01)

    def test_precipitation_grows_grain(self):
        state = GrainState(0.01, 0.01, 1.0e-4, 1.0e-4)
        amount = integrate_precipitation(
            state, 1.0, "mass_transfer", si=1.0,
            kd_m_s=1.3e-5, solubility_mol_l=6.1)
        self.assertGreater(amount, 0.0)
        self.assertAlmostEqual(state.moles, 0.01 + amount, places=15)

    def test_precipitation_respects_available_cap(self):
        state = GrainState(0.01, 0.01, 1.0, 1.0)
        amount = integrate_precipitation(
            state, 1.0, "mass_transfer", si=6.0,
            kd_m_s=1.3e-5, solubility_mol_l=6.1, max_moles=1.0e-5)
        self.assertAlmostEqual(amount, 1.0e-5, places=15)

    def test_nucleation_state_area_and_growth(self):
        state = nucleation_state(1.0e-6, water_liters=0.001)
        self.assertGreater(state.area_m2(), 0.0)
        rate = precipitation_rate(
            state.area_m2(), "mass_transfer", si=1.0,
            kd_m_s=1.3e-5, solubility_mol_l=6.1)
        self.assertGreater(rate, 0.0)

    def test_calcite_pwp_precipitation_positive(self):
        state = GrainState(0.01, 0.01, 1.0e-3, 1.0e-4)
        rate = precipitation_rate(
            state.area_m2(), "calcite_pwp", si=0.8, ph=7.0, co2_molality=1e-3)
        self.assertGreater(rate, 0.0)


class TestCouplingPrecipitation(unittest.TestCase):
    CELL = 0

    def _build_sim(self):
        n_cells = CHEM_GRID_DIM ** 3
        sim = CoupledSimulation(mesh_system=None, phreeqc_rm=None)
        sim.n_comps = 3
        sim.comp_names = ["Ca", "C", "O"]
        sim._chem_mapped_mask = np.zeros(n_cells, dtype=bool)
        sim._chem_mapped_mask[self.CELL] = True
        # cell_counts 是只读 property，必须走 assign_particle 才能改到真数据
        for pid in range(10):
            sim.chem_field.assign_particle(pid, self.CELL)
        return sim, n_cells

    def _matrix(self, n_cells, si):
        matrix = np.zeros((n_cells, 2), dtype=np.float64)
        matrix[self.CELL, 0] = 7.0   # pH
        matrix[self.CELL, 1] = si    # SI Calcite
        return matrix, ["pH", "si_Calcite"]

    def test_existing_grain_precipitates_and_commit_adds_inventory(self):
        sim, n_cells = self._build_sim()
        sim._solid_kinetics[self.CELL]["Calcite"] = GrainState(
            0.01, 0.01, 1.0e-2, 1.0e-4)
        sim._solid_phase_moles[self.CELL]["Calcite"] = 0.01
        sim._selected_output_matrix = lambda: self._matrix(n_cells, 1.0)

        conc = np.zeros((n_cells, 3), dtype=np.float64)
        conc[self.CELL] = [0.01, 0.01, 55.0]  # Ca / C / O（mol/L）
        mask = np.zeros(n_cells, dtype=bool)
        mask[self.CELL] = True

        result, records = sim._apply_kinetic_injections(conc, 1.0, mask)
        self.assertTrue(records["precipitates"])
        cell, phase, amount, is_new = records["precipitates"][0]
        self.assertEqual(phase, "Calcite")
        self.assertFalse(is_new)
        self.assertGreater(amount, 0.0)
        self.assertLess(result[self.CELL, 0], conc[self.CELL, 0])
        self.assertLess(result[self.CELL, 1], conc[self.CELL, 1])
        self.assertGreaterEqual(result[self.CELL, 0], 0.0)

        sim._commit_kinetic_injections(records)
        self.assertGreater(
            sim._solid_phase_moles[self.CELL]["Calcite"], 0.01)

    def test_homogeneous_nucleation_creates_state(self):
        sim, n_cells = self._build_sim()
        # 没有任何固相，但 SI 远超成核阈值
        sim._selected_output_matrix = lambda: self._matrix(
            n_cells, NUCLEATION_SI_THRESHOLD + 1.0)

        conc = np.zeros((n_cells, 3), dtype=np.float64)
        conc[self.CELL] = [0.01, 0.01, 55.0]
        mask = np.zeros(n_cells, dtype=bool)
        mask[self.CELL] = True

        result, records = sim._apply_kinetic_injections(conc, 1.0, mask)
        self.assertTrue(records["precipitates"])
        cell, phase, amount, is_new = records["precipitates"][0]
        self.assertTrue(is_new)
        self.assertGreater(amount, 0.0)
        self.assertGreaterEqual(result[self.CELL, 0], 0.0)

        sim._commit_kinetic_injections(records)
        state = sim._solid_kinetics[self.CELL]["Calcite"]
        self.assertIsNotNone(state)
        self.assertGreater(state.moles, 0.0)
        self.assertAlmostEqual(
            sim._solid_phase_moles[self.CELL]["Calcite"], state.moles)

    def test_precipitation_never_drives_concentration_negative(self):
        sim, n_cells = self._build_sim()
        sim._solid_kinetics[self.CELL]["Calcite"] = GrainState(
            0.01, 0.01, 100.0, 1.0e-4)
        sim._solid_phase_moles[self.CELL]["Calcite"] = 0.01
        sim._selected_output_matrix = lambda: self._matrix(n_cells, 6.0)

        conc = np.zeros((n_cells, 3), dtype=np.float64)
        conc[self.CELL] = [1.0e-6, 1.0e-6, 55.0]
        mask = np.zeros(n_cells, dtype=bool)
        mask[self.CELL] = True

        result, records = sim._apply_kinetic_injections(conc, 3600.0, mask)
        self.assertTrue(records["precipitates"])
        for col in (0, 1):
            self.assertGreaterEqual(result[self.CELL, col], -1.0e-15)
        # 析出量不能超过最紧缺元素（Ca/C 各 1e-6 mol/L × 水量）
        water_l = sim._chem_cell_water_liters()[self.CELL]
        self.assertLessEqual(
            records["precipitates"][0][2], 1.0e-6 * water_l + 1e-15)


if __name__ == "__main__":
    unittest.main()
