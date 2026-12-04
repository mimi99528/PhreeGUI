"""火焰层 ↔ 耦合层接线的实测测试。

被测对象是真实的 CoupledSimulation + 真实 CombustionModel + 真实 ThermalField。
只有物理层是桩：它在本用例里唯一的职责是"把粒子摆在某处并报出稳定 id"，
不是被测对象。所有数字都来自真跑出来的仿真，没有 mock 断言。
"""

import math
import unittest
from unittest import mock

import numpy as np

import combustion
from coupled_simulation import CoupledSimulation
from modular_mesh_system.utils.config import CONFIG

# 20 cm 见方的域（模拟单位：1 unit = 0.1 m），切成 2×2×2 → 每格 1 cm
DOMAIN_MIN = np.array([-0.1, -0.1, -0.1], dtype=np.float64)
DOMAIN_MAX = np.array([0.1, 0.1, 0.1], dtype=np.float64)
GRID_DIM = 2
# 同一列里排开、间距 2 mm（粒子直径量级）
SPACING_UNITS = 0.002 / float(CONFIG.METERS_PER_UNIT)
START = np.array([-0.05, -0.05, -0.05], dtype=np.float64)


class _StubMesh:
    """物理层替身：只提供位置和稳定 id，不参与任何燃烧判定。"""

    def __init__(self, positions: np.ndarray):
        self.particle_positions = np.asarray(positions, dtype=np.float32)
        self.current_particle_num = int(self.particle_positions.shape[0])
        self.particle_ids = np.arange(
            self.current_particle_num, dtype=np.int32)


def _lattice(count: int) -> np.ndarray:
    pos = np.tile(START, (count, 1)).astype(np.float64)
    pos[:, 0] += SPACING_UNITS * np.arange(count, dtype=np.float64)
    return pos


def _mock_rm(n_cells: int, comp_names) -> mock.MagicMock:
    """PHREEQC 引擎替身：只承担"组分登记"这一件事。

    燃烧产物 CO2(g) 必须先登记成气相组分才能写进单元气相库存，这条路要走
    RunString → FindComponents → GetComponents。替身按同样的顺序把组分表
    长出来（登记块里的物质名一律写成 "名字 1.0e-12"），于是被测的接线
    仍然是真的。化学求解本身不是本文件的被测对象，沿用 test_coupling.py
    对引擎的同一套替身约定。
    """
    rm = mock.MagicMock()
    comps = list(comp_names)
    pending: list = []
    rm.GetComponents.side_effect = lambda: list(comps)
    rm.GetComponentCount.side_effect = lambda: len(comps)
    rm.GetConcentrations.return_value = [0.0] * (n_cells * len(comps))
    rm.RunCells.return_value = 0
    rm.RunString.side_effect = lambda *a: (pending.append(a[-1]), 0)[1]

    def _find_components():
        for block in pending:
            for line in block.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == "1.0e-12"                         and parts[0] not in comps:
                    comps.append(parts[0])
    rm.FindComponents.side_effect = _find_components
    return rm


def _ethanol_sim(count: int, comp_names=("H", "O", "Charge")):
    sim = CoupledSimulation(
        mesh_system=_StubMesh(_lattice(count)),
        phreeqc_rm=_mock_rm(GRID_DIM ** 3, comp_names),
        chem_grid_dim=GRID_DIM,
        domain_min=DOMAIN_MIN,
        domain_max=DOMAIN_MAX,
    )
    sim.n_comps = len(comp_names)
    sim.comp_names = list(comp_names)
    sim._update_particle_mapping()
    ids = sim._row_ids
    sim._ensure_solution_rows(int(ids.max()) + 1)
    ethanol = combustion.FUELS["ethanol_liq"]
    sim._fluid_type_by_id[ids] = int(ethanol.fluid_type)
    # 份额 1.0 = 整粒都是燃料（生产链路由投放时写入）
    sim._liquid_fuel_fraction[ids] = 1.0
    sim.set_fire(enabled=True, spread_speed_mm_s=5.0, reach_mm=8.0,
                 spark_radius_mm=1.0)
    return sim


def _run_frames(sim, frames: int, dt: float = 0.1):
    """按生产顺序跑若干帧：火焰 → 燃烧 → 温度场。"""
    out = []
    for _ in range(frames):
        fire_stats = sim._step_fire(dt)
        comb_stats = sim._step_combustion(dt)
        # 与 step() 同一条热源口径：燃烧放热经 heat_source_w 注入温度场
        heat_w = (np.asarray(sim._combustion_heat_w, dtype=np.float64)
                  + sim._decomposition_heat_w + sim._h2o2_heat_w)
        thermal_stats = sim._step_thermal(dt, heat_source_w=heat_w)
        out.append((fire_stats, comb_stats, thermal_stats))
    return out


class TestSparkThroughSim(unittest.TestCase):
    def test_set_fire_uses_millimetre_units(self):
        sim = _ethanol_sim(1)
        sim.set_fire(spread_speed_mm_s=15.0, reach_mm=20.0,
                     spark_radius_mm=40.0)
        self.assertAlmostEqual(sim.fire.spread_speed_m_s, 0.015, places=12)
        self.assertAlmostEqual(sim.fire.reach_m, 0.020, places=12)
        self.assertAlmostEqual(sim.fire.spark_radius_m, 0.040, places=12)

    def test_spark_lights_only_the_clicked_particle(self):
        sim = _ethanol_sim(5)
        result = sim.spark_at(START)
        self.assertEqual(result["particles_ignited"], 1)
        self.assertEqual(result["fuel_keys"], ["ethanol_liq"])
        sim._step_fire(0.1)
        self.assertEqual(sim.fire.burning_ids().tolist(), [0])
        self.assertEqual(sim._fire_burning_keys, {0: {"ethanol_liq"}})

    def test_spark_in_an_empty_scene_ignites_nothing(self):
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=GRID_DIM)
        result = sim.spark_at((0.0, 0.0, 0.0))
        self.assertEqual(result["particles_ignited"], 0)
        self.assertEqual(result["cells_ignited"], 0)
        self.assertEqual(result["fuel_keys"], [])


class TestIgnitedFuelBurnsCold(unittest.TestCase):
    """核心断言：火头烧到的燃料在 25 °C 也照烧不误（点燃 ≠ 自燃）。"""

    def test_ignited_ethanol_burns_at_ambient_temperature(self):
        sim = _ethanol_sim(1)
        self.assertLess(25.0, combustion.effective_ignition_c(
            combustion.FUELS["ethanol_liq"], math.inf))
        sim.spark_at(START)
        frames = _run_frames(sim, 5)
        burned = sum(f[1]["combustion_burned_mol"] for f in frames)
        self.assertGreater(burned, 0.0)
        self.assertGreater(frames[-1][0]["burning_particles"], 0)

    def test_unignited_ethanol_does_not_burn_at_ambient(self):
        sim = _ethanol_sim(1)
        frames = _run_frames(sim, 5)
        self.assertEqual(sum(f[1]["combustion_burned_mol"] for f in frames), 0.0)
        self.assertEqual(frames[-1][0]["burning_particles"], 0)

    def test_combustion_heat_raises_the_cell_temperature(self):
        """用户要的"对温度场加热"：燃烧放热经 heat_source_w 真的把单元烧热。"""
        sim = _ethanol_sim(1)
        sim.set_heater(0.0, enabled=False)
        ambient = float(sim.thermal.cell_temp.max())
        sim.spark_at(START)
        frames = _run_frames(sim, 5)
        heat_w = sum(f[1]["combustion_heat_w"] for f in frames)
        self.assertGreater(heat_w, 0.0)
        peak = float(sim.thermal.cell_temp.max())
        self.assertGreater(peak, ambient + 1.0)


class TestSpreadThroughSim(unittest.TestCase):
    def test_front_reaches_the_far_particle_only_after_d_over_v(self):
        # 间距 2 mm、延烧 5 mm/s → 每颗 0.4 s；4 次蔓延共 1.6 s
        sim = _ethanol_sim(5)
        sim.set_fire(reach_mm=3.0)
        sim.spark_at(START)
        lit_at = None
        elapsed = 0.0
        for _ in range(200):
            sim._step_fire(0.1)
            elapsed += 0.1
            if sim.fire.is_burning(4):
                lit_at = elapsed
                break
        self.assertIsNotNone(lit_at, "最远那颗始终没被点着")
        self.assertGreaterEqual(lit_at, 1.5)
        self.assertLessEqual(lit_at, 1.8)

    def test_front_advances_one_particle_at_a_time(self):
        """蔓延中的某一帧，火头只覆盖了链的前几颗，不是整条链。"""
        sim = _ethanol_sim(5)
        sim.set_fire(reach_mm=3.0)
        sim.spark_at(START)
        counts = []
        for _ in range(6):
            sim._step_fire(0.1)
            counts.append(int(sim.fire.burning_ids().size))
        self.assertEqual(counts[0], 1)      # 火花瞬间还没蔓延（0.4 s 才跳一颗）
        self.assertEqual(counts[-1], 2)
        self.assertEqual(counts, sorted(counts))   # 只增不减：火不会回头灭

    def test_doubling_speed_halves_arrival_time(self):
        times = {}
        for speed in (5.0, 10.0):
            sim = _ethanol_sim(5)
            sim.set_fire(spread_speed_mm_s=speed, reach_mm=3.0)
            sim.spark_at(START)
            elapsed = 0.0
            for _ in range(200):
                sim._step_fire(0.1)
                elapsed += 0.1
                if sim.fire.is_burning(4):
                    break
            times[speed] = elapsed
        self.assertAlmostEqual(
            times[5.0] / times[10.0], 2.0, delta=0.15)


class TestFlameColorOutput(unittest.TestCase):
    def test_rgb_covers_every_row_and_marks_only_burning_ones(self):
        sim = _ethanol_sim(3)
        colors, burning = sim.get_particle_flame_rgb()
        self.assertEqual(colors.shape, (3, 3))
        self.assertFalse(burning.any())
        sim.spark_at(START)
        sim._step_fire(0.1)
        colors, burning = sim.get_particle_flame_rgb()
        self.assertEqual(burning.tolist(), [True, False, False])
        self.assertGreater(colors[0, 0], colors[0, 2])   # 冷焰是红的
        np.testing.assert_array_equal(colors[1], np.zeros(3))

    def test_sodium_in_the_particle_tints_its_flame(self):
        sim = _ethanol_sim(2, comp_names=("H", "O", "Charge", "Na"))
        sim.spark_at(START)
        sim._step_fire(0.1)
        plain = sim.get_particle_flame_rgb()[0][0].copy()
        na_col = sim.comp_names.index("Na")
        sim._particle_solutions[sim._row_ids[0], na_col] = 0.5
        salty = sim.get_particle_flame_rgb()[0][0]
        self.assertGreater(salty[1], plain[1])
        self.assertLess(salty[0] - salty[1], plain[0] - plain[1])

    def test_no_particles_returns_none(self):
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=GRID_DIM)
        self.assertIsNone(sim.get_particle_flame_rgb())


class TestTemperatureFieldView(unittest.TestCase):
    def test_hot_cell_shows_up_in_its_own_column(self):
        sim = _ethanol_sim(1)
        n = GRID_DIM
        temps = np.asarray(sim.thermal.cell_temp, dtype=np.float64)
        temps[5] = 300.0                       # ix=1, iy=0, iz=1
        sim.thermal.cell_temp[:] = temps
        field = sim.get_2d_field("temperature")
        self.assertEqual(field.shape, (n, n))
        self.assertAlmostEqual(field[1, 1], 300.0, places=9)
        others = np.delete(field.ravel(), 1 * n + 1)
        self.assertLess(float(others.max()), 300.0)

    def test_temperature_ignores_amount_and_pre_chemistry_state(self):
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=GRID_DIM)
        self.assertEqual(sim.n_comps, 0)
        field = sim.get_2d_field("temperature", amount=True)
        self.assertEqual(field.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(field)))


class TestOxygenStarvation(unittest.TestCase):
    def test_sealed_vessel_out_of_oxygen_extinguishes_everything(self):
        sim = _ethanol_sim(3)
        sim.set_vessel(mode="closed", preset="glass_jar", headspace_l=1.0e-4)
        sim.spark_at(START)
        sim._step_fire(0.1)
        self.assertEqual(sim.fire.burning_ids().size, 1)
        taken = sim.vessel.consume_oxygen(
            sim.vessel.available_oxygen_moles())
        self.assertGreater(taken, 0.0)
        stats = sim._step_fire(0.1)
        self.assertTrue(stats["oxygen_starved"])
        self.assertEqual(stats["burning_particles"], 0)


class TestSolidGrainFlame(unittest.TestCase):
    """静止固体晶粒（木炭/硫）的焰色：晶粒只带单元号，靠"单元 + 物质 key"对火头。"""

    def _charcoal_sim(self):
        """把乙醇粒子改成水，只留一份木炭库存当燃料，免得液相抢戏。"""
        sim = _ethanol_sim(1)
        ids = sim._row_ids
        sim._fluid_type_by_id[ids] = 0
        sim._liquid_fuel_fraction[ids] = 0.0
        cell = int(sim._particle_cell_ids[ids[0]])
        sim._solid_phase_moles[cell]["C"] = 0.5
        return sim, cell

    def test_spark_on_charcoal_lights_the_cell_and_the_grain(self):
        sim, cell = self._charcoal_sim()
        report = sim.spark_at(START, radius_mm=30.0)
        self.assertEqual(report["cells_ignited"], 1)
        self.assertEqual(report["fuel_keys"], ["c_s"])
        sim._step_fire(0.1)
        self.assertEqual(sim._fire_burning_keys, {cell: {"c_s"}})
        rgb, burning = sim.get_solid_flame_rgb([cell, cell], ["c_s", ""])
        self.assertEqual(burning.tolist(), [True, False])
        # 木炭没被预热到自燃点，看到的是橙红余烬而不是蓝焰
        self.assertGreater(rgb[0, 0], rgb[0, 2])
        np.testing.assert_array_equal(rgb[1], np.zeros(3))

    def test_cold_grain_outside_the_fire_stays_black(self):
        sim, cell = self._charcoal_sim()
        n = sim.chem_field.n_cells
        rgb, burning = sim.get_solid_flame_rgb(
            [cell, -1, n, cell], ["c_s", "c_s", "c_s", "sulfur_s"])
        self.assertEqual(rgb.shape, (4, 3))
        self.assertFalse(burning.any())
        np.testing.assert_array_equal(rgb, np.zeros((4, 3)))

    def test_other_material_in_the_same_cell_does_not_share_the_flame(self):
        """同一单元里"木炭在烧"不等于硫也在烧：key 必须对上。"""
        sim, cell = self._charcoal_sim()
        sim._solid_phase_moles[cell]["Sulfur"] = 0.5
        sim.spark_at(START, radius_mm=30.0)
        sim._step_fire(0.1)
        self.assertEqual(sim._fire_burning_keys[cell], {"c_s", "sulfur_s"})
        sim._fire_burning_keys[cell] = {"c_s"}   # 只让木炭处在火头下
        rgb, burning = sim.get_solid_flame_rgb(
            [cell, cell], ["c_s", "sulfur_s"])
        self.assertEqual(burning.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
