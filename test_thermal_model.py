"""温度场单元测试。"""

import unittest

import numpy as np

from thermal_model import (
    MAX_TEMPERATURE_C,
    ThermalField,
    boiling_point_c,
    saturation_pressure_bar,
)


class TestSteamTable(unittest.TestCase):
    def test_saturation_pressure_at_100c(self):
        self.assertAlmostEqual(saturation_pressure_bar(100.0), 1.01325, places=2)

    def test_boiling_point_at_1atm(self):
        self.assertAlmostEqual(boiling_point_c(1.01325), 100.0, places=1)

    def test_boiling_point_pressure_dependence(self):
        # 2 bar ≈ 120.2°C；20 bar ≈ 212.4°C（蒸汽表）
        self.assertAlmostEqual(boiling_point_c(2.0), 120.2, delta=1.0)
        self.assertAlmostEqual(boiling_point_c(20.0), 212.4, delta=1.5)

    def test_water_activity_raises_boiling_point(self):
        # a_w=0.983（约 1 mol/kgw NaCl）在 1 atm 下沸点约 100.9°C
        tb = boiling_point_c(1.01325, a_water=0.983)
        self.assertGreater(tb, 100.4)
        self.assertLess(tb, 101.6)


class TestThermalField(unittest.TestCase):
    def test_heater_raises_temperature(self):
        field = ThermalField(3, (0.24, 0.24, 0.24))
        water = np.full(field.n_cells, 0.1)  # 0.1 kg 每单元
        # 9 个底面单元、每个 0.1 kg 水 → 438 J/K；3000 W × 10 s 分给
        # 9 个单元约 7.6 K，留出散热余量后仍应超过 +5 K。
        field.set_heater(3000.0, region_fraction=1.0)
        t0 = field.cell_temp.copy()
        for _ in range(1000):
            field.step(0.01, water_kg=water)
        bottom = field.cell_temp[field.heater_mask]
        self.assertTrue(np.all(bottom > t0[field.heater_mask] + 5.0))

    def test_dry_beaker_5kw_heats_fast(self):
        # 用户实测工况：8×12×8 cm 空烧杯（1000 单元）、5000 W。旧版每单元
        # 拍 20 J/K → 整杯 20 kJ/K，100 s 才升 20 K，与实测"100 秒 20 度"
        # 一致。物理热容 = 玻璃壁 192 J/K + 空气约 0.93 J/K，5 kW 应在
        # 1 s 内把整杯平均温度推高 20 K 以上，而不是 100 s。
        field = ThermalField(10, (0.08, 0.12, 0.08))
        self.assertAlmostEqual(
            field.vessel_wall_capacity_j_k, 192.0, places=6)
        self.assertLess(field.base_capacity_j_k * field.n_cells, 250.0)
        field.set_heater(5000.0, region_fraction=1.0)
        water = np.zeros(field.n_cells)
        for _ in range(100):          # 1.0 s
            field.step(0.01, water_kg=water)
        self.assertGreater(float(np.mean(field.cell_temp)), 45.0)

    def test_ambient_cooling(self):
        field = ThermalField(3, (0.24, 0.24, 0.24))
        water = np.full(field.n_cells, 0.1)
        field.cell_temp.fill(90.0)
        for _ in range(2000):
            field.step(0.01, water_kg=water)
        self.assertTrue(np.all(field.cell_temp < 90.0))

    def test_boiling_plateau_and_vapor(self):
        field = ThermalField(3, (0.24, 0.24, 0.24))
        # 每单元 0.02 kg 水（全盒 0.54 kg）：5000 W × 40 s 足够把水烧开，
        # 0.1 kg/单元时整盒热容太大，40 s 只能升到约 60°C。
        water = np.full(field.n_cells, 0.02)
        field.set_heater(5000.0, region_fraction=1.0)
        total_vapor = 0.0
        for _ in range(4000):
            res = field.step(0.01, water_kg=water, pressure_bar=1.01325)
            total_vapor += float(np.sum(res.vapor_moles))
        self.assertGreater(total_vapor, 0.0)
        wet = field.water_kg > 0.0
        self.assertTrue(np.all(field.cell_temp[wet] <= 100.05))

    def test_temperature_limit(self):
        field = ThermalField(2, (0.16, 0.16, 0.16))
        # 干单元 + 强热源：没有水，不会沸腾，只能靠上限保护
        heat = np.zeros(field.n_cells)
        heat[0] = 1.0e6
        for _ in range(100):
            res = field.step(
                0.01, water_kg=np.zeros(field.n_cells), heat_source_w=heat)
        self.assertLessEqual(float(field.cell_temp.max()), MAX_TEMPERATURE_C)
        self.assertTrue(res.hit_temperature_limit)

    def test_particle_temperatures(self):
        field = ThermalField(2, (0.16, 0.16, 0.16))
        field.cell_temp[3] = 80.0
        ids = np.array([3, 0, -1, 99], dtype=np.int64)
        temps = field.particle_temperatures(ids)
        self.assertEqual(temps[0], 80.0)
        self.assertEqual(temps[1], 25.0)
        self.assertEqual(temps[2], 25.0)  # 非法 id 退回环境温度
        self.assertEqual(temps[3], 25.0)


if __name__ == "__main__":
    unittest.main()
