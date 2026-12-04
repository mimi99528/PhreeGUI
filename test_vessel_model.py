"""容器模型与爆裂判定单元测试。"""

import unittest

import numpy as np

from thermal_model import saturation_pressure_bar
from vessel_model import VESSEL_PRESETS, VesselModel


class TestVesselModel(unittest.TestCase):
    def test_open_vents_gas_and_keeps_ambient_pressure(self):
        vessel = VesselModel("open")
        self.assertEqual(vessel.add_gas({"CO2(g)": 0.5}), 0.0)
        vessel.add_vapor(0.1)
        self.assertAlmostEqual(
            vessel.update(200.0, 1.0), vessel.ambient_pressure_bar)
        self.assertFalse(vessel.burst)
        self.assertAlmostEqual(vessel.vented_gas_moles, 0.5)
        self.assertAlmostEqual(vessel.vented_vapor_moles, 0.1)

    def test_closed_initial_pressure_is_ambient(self):
        vessel = VesselModel("closed", "autoclave")
        p = vessel.update(25.0, 1.0)
        self.assertAlmostEqual(p, 1.01325, places=3)

    def test_closed_pressure_rises_with_temperature(self):
        vessel = VesselModel("closed", "autoclave")
        p25 = vessel.update(25.0, 1.0)
        p100 = vessel.update(100.0, 1.0)
        self.assertGreater(p100, p25 + 1.0)
        # 100°C：干空气约 1.23 bar + 饱和水蒸气 1.01 bar
        self.assertAlmostEqual(p100, 2.24, delta=0.1)

    def test_glass_jar_bursts_above_limit(self):
        vessel = VesselModel("closed", "glass_jar")
        p = vessel.update(120.0, 1.0)
        self.assertGreater(p, VESSEL_PRESETS["glass_jar"].pressure_limit_bar)
        self.assertTrue(vessel.burst)
        self.assertIn("超压", vessel.burst_reason or "")

    def test_autoclave_survives_glass_jar_pressure(self):
        vessel = VesselModel("closed", "autoclave")
        vessel.update(120.0, 1.0)
        self.assertFalse(vessel.burst)

    def test_added_gas_raises_pressure(self):
        vessel = VesselModel("closed", "autoclave")
        p0 = vessel.update(25.0, 1.0)
        vessel.add_gas({"CO2(g)": 1.0})
        p1 = vessel.update(25.0, 1.0)
        self.assertGreater(p1, p0)
        # 1 mol / 1 L 顶空在 25°C 约 24.4 bar
        self.assertAlmostEqual(p1 - p0, 24.4, delta=0.5)

    def test_water_activity_lowers_vapor_pressure(self):
        vessel = VesselModel("closed", "autoclave")
        p_pure = vessel.update(100.0, 1.0)
        p_salt = vessel.update(100.0, 0.9)
        expected = saturation_pressure_bar(100.0) * 0.1
        self.assertAlmostEqual(p_pure - p_salt, expected, places=3)

    def test_unknown_preset_rejected(self):
        with self.assertRaises(ValueError):
            VesselModel("closed", "paper_bag")


class TestCoupledVesselIntegration(unittest.TestCase):
    def _make_sim(self):
        from coupled_simulation import CoupledSimulation
        return CoupledSimulation(mesh_system=None, phreeqc_rm=None,
                                 chem_grid_dim=2)

    def test_superheated_closed_vessel_fails_experiment(self):
        sim = self._make_sim()
        sim.set_vessel("closed", "glass_jar")
        sim.thermal.cell_temp.fill(150.0)
        sim._step_thermal(0.001)
        self.assertTrue(sim.vessel.burst)
        if sim.failure_reason is None:
            sim.failure_reason = sim.vessel.burst_reason
        stats = sim.step()
        self.assertTrue(stats["experiment_failed"])
        self.assertIn("超压", stats["failure_reason"])

    def test_open_vessel_does_not_accumulate_gas(self):
        sim = self._make_sim()
        sim.set_vessel("open")
        sim.vent_gas(0, {"CO2(g)": 0.25})
        self.assertAlmostEqual(sim.vessel.vented_gas_moles, 0.25)
        self.assertFalse(sim.vessel.burst)

    def test_closed_vent_gas_raises_pressure(self):
        sim = self._make_sim()
        sim.set_vessel("closed", "autoclave", headspace_l=1.0)
        p0 = sim.vessel.update(25.0, 1.0)
        sim.vent_gas(0, {"CO2(g)": 0.1})
        p1 = sim.vessel.update(25.0, 1.0)
        self.assertGreater(p1, p0)
        self.assertAlmostEqual(p1 - p0, 2.44, delta=0.2)


if __name__ == "__main__":
    unittest.main()
