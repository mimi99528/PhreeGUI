"""火焰层单元测试：火花点火、延烧时序、缺氧/烧尽熄灭、焰色合成。

全部是真实数值断言（没有 mock）：时间点、点亮个数、颜色通道大小关系都是
模型真正算出来的数字。
"""

import math
import unittest

import numpy as np

import combustion
import fire


def _inputs(ids, positions, cells, fuel_keys, cell_temps=None,
            cell_fuel_keys=None, cell_centers=None, dt=0.1,
            oxygen_ready=True):
    """按 FireInputs 的约定拼一份输入（位置单位=米，和耦合层一致）。"""
    n_cells = 8
    return fire.FireInputs(
        dt_s=dt,
        ids=np.asarray(ids, dtype=np.int64),
        positions_m=np.asarray(positions, dtype=np.float64).reshape(-1, 3),
        cells=np.asarray(cells, dtype=np.int64),
        fuel_keys=np.asarray(fuel_keys).astype(str),
        cell_temps_c=(np.full(n_cells, 25.0, dtype=np.float64)
                      if cell_temps is None else np.asarray(cell_temps)),
        cell_fuel_keys=dict(cell_fuel_keys or {}),
        cell_centers_m=(None if cell_centers is None
                        else np.asarray(cell_centers, dtype=np.float64)),
        cell_size_m=0.01,
        oxygen_ready=bool(oxygen_ready),
    )


def _lattice(count, spacing_m, origin=(0.0, 0.0, 0.0)):
    """沿 X 排出一列粒子，用于精确控制间距。"""
    out = []
    for i in range(count):
        out.append((origin[0] + i * spacing_m, origin[1], origin[2]))
    return out


class TestSpark(unittest.TestCase):
    def test_spark_ignites_cold_fuel_without_reaching_autoignition(self):
        """25 °C 的乙醇被火花点着：乙醇自燃点 363 °C，温度场也到不了。"""
        model = fire.FireModel()
        ethanol = combustion.FUELS["ethanol_liq"]
        self.assertGreater(ethanol.ignition_c, 300.0)
        inputs = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                         ["ethanol_liq"] * 2)
        result = model.spark(inputs, (0.0, 0.0, 0.0))
        self.assertEqual(result.particles, 2)
        self.assertTrue(model.is_burning(0))
        self.assertTrue(model.is_burning(1))
        self.assertEqual(result.fuel_keys, ("ethanol_liq",))

    def test_spark_radius_is_respected(self):
        model = fire.FireModel(spark_radius_m=0.03)
        inputs = _inputs([0, 1, 2], _lattice(3, 0.02), [0, 1, 2],
                         ["ethanol_liq"] * 3)
        result = model.spark(inputs, (0.0, 0.0, 0.0))
        # 0 mm 和 20 mm 在 30 mm 半径内，40 mm 在外
        self.assertEqual(result.particles, 2)
        self.assertTrue(model.is_burning(0))
        self.assertTrue(model.is_burning(1))
        self.assertFalse(model.is_burning(2))

    def test_spark_ignites_cell_level_solid_fuel(self):
        """固相燃料只有单元归属、没有逐粒位置：按单元中心判。"""
        centers = np.zeros((8, 3), dtype=np.float64)
        centers[0] = (0.005, 0.005, 0.005)
        centers[1] = (0.015, 0.005, 0.005)
        centers[7] = (0.5, 0.5, 0.5)
        model = fire.FireModel(spark_radius_m=0.03)
        inputs = _inputs([], [], [], [],
                         cell_fuel_keys={0: ["c_s"], 1: ["sulfur_s"],
                                         7: ["c_s"]},
                         cell_centers=centers)
        result = model.spark(inputs, (0.0, 0.0, 0.0))
        self.assertEqual(result.cells, 2)
        self.assertEqual(sorted(model.burning_cell_list()), [0, 1])
        self.assertEqual(result.fuel_keys, ("c_s", "sulfur_s"))
        self.assertEqual(model.burning_keys_by_cell(),
                         {0: {"c_s"}, 1: {"sulfur_s"}})

    def test_spark_registers_flash_that_decays(self):
        model = fire.FireModel()
        inputs = _inputs([], [], [], [])
        model.spark(inputs, (0.01, 0.02, 0.03))
        flashes = model.spark_flashes()
        self.assertEqual(len(flashes), 1)
        np.testing.assert_allclose(flashes[0][0], (0.01, 0.02, 0.03))
        self.assertAlmostEqual(flashes[0][1], 1.0, places=12)
        for _ in range(4):
            model.step(_inputs([], [], [], [], dt=0.1))
        self.assertEqual(model.spark_flashes(), [])
        # 0.4 s > SPARK_LIFETIME_S=0.35 s，闪光必须已经消失
        self.assertGreater(0.4, fire.SPARK_LIFETIME_S)


class TestSpread(unittest.TestCase):
    """蔓延机制。火花半径一律收到 1 mm：默认 30 mm 的火花会把整列燃料
    一起点着，那就测不到"蔓延"了。"""

    SPARK_R = 0.001

    def _chain(self, model, count, spacing_m, dt=0.1):
        ids = list(range(count))
        return _inputs(ids, _lattice(count, spacing_m), [0] * count,
                       ["ethanol_liq"] * count, dt=dt)

    def _ignite_first(self, model, inputs):
        model.spark(inputs, tuple(inputs.positions_m[0]))

    def test_spread_ignites_neighbor_after_distance_over_speed(self):
        """间距 2 mm、延烧速度 1 mm/s → 邻居应在 2 s 左右着火，不能更早。"""
        model = fire.FireModel(spread_speed_m_s=0.001, reach_m=0.01,
                               spark_radius_m=self.SPARK_R)
        inputs = self._chain(model, 2, 0.002)
        self._ignite_first(model, inputs)
        elapsed = 0.0
        while elapsed < 3.0:
            model.step(inputs)
            elapsed += inputs.dt_s
            if model.is_burning(1):
                break
        self.assertTrue(model.is_burning(1), "邻居始终没被点着")
        self.assertGreaterEqual(elapsed, 1.9)
        self.assertLessEqual(elapsed, 2.1)

    def test_spread_speed_is_a_user_parameter(self):
        """速度翻倍 → 蔓延时间减半（这就是"可变延烧速度"的定义）。"""
        times = {}
        for speed in (0.001, 0.002):
            model = fire.FireModel(spread_speed_m_s=speed, reach_m=0.01,
                               spark_radius_m=self.SPARK_R)
            inputs = self._chain(model, 2, 0.002)
            self._ignite_first(model, inputs)
            elapsed = 0.0
            while elapsed < 3.0:
                model.step(inputs)
                elapsed += inputs.dt_s
                if model.is_burning(1):
                    break
            times[speed] = elapsed
        self.assertLess(times[0.002], times[0.001])
        self.assertAlmostEqual(
            times[0.001] / times[0.002], 2.0, delta=0.25)

    def test_zero_speed_means_no_propagation(self):
        model = fire.FireModel(spread_speed_m_s=0.0, reach_m=0.01,
                               spark_radius_m=self.SPARK_R)
        inputs = self._chain(model, 3, 0.002)
        self._ignite_first(model, inputs)
        for _ in range(100):
            model.step(inputs)
        self.assertEqual(model.burning_ids().tolist(), [0])

    def test_flame_cannot_jump_beyond_reach(self):
        model = fire.FireModel(spread_speed_m_s=0.02, reach_m=0.012,
                               spark_radius_m=self.SPARK_R)
        inputs = self._chain(model, 2, 0.02)   # 20 mm > 12 mm 火焰半径
        self._ignite_first(model, inputs)
        for _ in range(200):
            model.step(inputs)
        self.assertFalse(model.is_burning(1))

    def test_front_walks_down_the_chain_one_particle_at_a_time(self):
        """蔓延是逐格推进的：第 k 颗的着火时间应 ≈ k·d/v。"""
        spacing, speed = 0.002, 0.01           # 每颗 0.2 s
        # 火焰半径必须小于两倍间距，否则 0 号能隔着邻居直接点着第 2 颗，
        # 量出来的就不是"逐颗推进"而是火花跨距。
        model = fire.FireModel(spread_speed_m_s=speed, reach_m=0.003,
                               spark_radius_m=self.SPARK_R)
        inputs = self._chain(model, 5, spacing)
        self._ignite_first(model, inputs)
        lit_at = {}
        for step in range(1, 121):
            model.step(inputs)
            for pid in model.burning_ids():
                lit_at.setdefault(int(pid), step * inputs.dt_s)
        for index in range(5):
            self.assertIn(index, lit_at, f"第 {index} 颗没烧起来")
            expected = index * spacing / speed
            self.assertAlmostEqual(lit_at[index], expected, delta=0.25)

    def test_non_fuel_particles_never_light(self):
        """水粒子根本不在燃料清单里，蔓延不会把它算成火头。"""
        model = fire.FireModel(spread_speed_m_s=0.02, reach_m=0.01)
        inputs = _inputs([0], [(0.0, 0.0, 0.0)], [0], ["ethanol_liq"])
        model.spark(inputs, (0.0, 0.0, 0.0))
        for _ in range(50):
            model.step(inputs)
        self.assertEqual(model.burning_ids().tolist(), [0])
        self.assertFalse(model.is_burning(99))

    def test_cell_fuel_spreads_to_nearby_particles(self):
        """单元级火头（比如木炭）也能把附近的乙醇粒子引着。"""
        centers = np.zeros((8, 3), dtype=np.float64)
        centers[0] = (0.0, 0.0, 0.0)
        model = fire.FireModel(spread_speed_m_s=0.002, reach_m=0.02,
                               spark_radius_m=self.SPARK_R)
        inputs = _inputs([5], [(0.004, 0.0, 0.0)], [0], ["ethanol_liq"],
                         cell_fuel_keys={0: ["c_s"]},
                         cell_centers=centers)
        model.spark(inputs, (0.0, 0.0, 0.0))
        # 火花同时点了单元和粒子：先清掉粒子火头，只留单元火头
        model._ignited[:] = False
        model._kindling[:] = 0.0
        self.assertIn(0, model.burning_cell_list())
        elapsed = 0.0
        while elapsed < 5.0 and not model.is_burning(5):
            model.step(inputs)
            elapsed += inputs.dt_s
        self.assertTrue(model.is_burning(5))
        # 距离 4 mm、速度 2 mm/s → 约 2 s
        self.assertAlmostEqual(elapsed, 2.0, delta=0.35)


class TestExtinguish(unittest.TestCase):
    def test_fuel_exhaustion_extinguishes_that_particle(self):
        # 默认火花半径：一次火花点亮两颗，然后烧尽的那颗单独熄火
        model = fire.FireModel(spread_speed_m_s=0.0, reach_m=0.01)
        full = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                       ["ethanol_liq"] * 2)
        model.spark(full, (0.0, 0.0, 0.0))
        self.assertEqual(int(model.burning_ids().size), 2)
        # 下一帧 1 号燃料烧尽，不再出现在清单里
        remaining = _inputs([0], [(0.0, 0.0, 0.0)], [0], ["ethanol_liq"])
        result = model.step(remaining)
        self.assertEqual(result.extinguished_particles, 1)
        self.assertTrue(model.is_burning(0))
        self.assertFalse(model.is_burning(1))

    def test_cell_fuel_key_dropped_individually(self):
        """同一单元木炭烧完、硫还在烧：只摘木炭，不能整格熄灭。"""
        model = fire.FireModel()
        centers = np.zeros((8, 3), dtype=np.float64)
        centers[0] = (0.0, 0.0, 0.0)
        both = _inputs([], [], [], [],
                       cell_fuel_keys={0: ["c_s", "sulfur_s"]},
                       cell_centers=centers)
        model.spark(both, (0.0, 0.0, 0.0))
        self.assertEqual(model.burning_keys_by_cell(), {0: {"c_s", "sulfur_s"}})
        only_sulfur = _inputs([], [], [], [],
                              cell_fuel_keys={0: ["sulfur_s"]},
                              cell_centers=centers)
        model.step(only_sulfur)
        self.assertEqual(model.burning_keys_by_cell(), {0: {"sulfur_s"}})

    def test_no_oxygen_puts_everything_out(self):
        model = fire.FireModel(spread_speed_m_s=0.02)
        inputs = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                         ["ethanol_liq"] * 2)
        model.spark(inputs, (0.0, 0.0, 0.0))
        starved = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                          ["ethanol_liq"] * 2, oxygen_ready=False)
        result = model.step(starved)
        self.assertTrue(result.oxygen_starved)
        self.assertEqual(result.burning_particles, 0)
        self.assertEqual(model.burning_ids().tolist(), [])
        self.assertEqual(model.burning_cell_list(), ())
        self.assertEqual(result.extinguished_particles, 2)

    def test_extinguished_flames_can_be_relit_by_a_new_spark(self):
        model = fire.FireModel(spread_speed_m_s=0.02)
        inputs = _inputs([0], [(0.0, 0.0, 0.0)], [0], ["ethanol_liq"])
        model.step(_inputs([0], [(0.0, 0.0, 0.0)], [0], ["ethanol_liq"],
                           oxygen_ready=False))
        self.assertFalse(model.is_burning(0))
        model.spark(inputs, (0.0, 0.0, 0.0))
        self.assertTrue(model.is_burning(0))


class TestStepGuards(unittest.TestCase):
    def test_non_positive_dt_changes_nothing(self):
        model = fire.FireModel(spread_speed_m_s=0.02, reach_m=0.01)
        inputs = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                         ["ethanol_liq"] * 2)
        model.spark(inputs, (0.0, 0.0, 0.0))
        frozen = model.step(_inputs([0, 1], _lattice(2, 0.002), [0, 0],
                                    ["ethanol_liq"] * 2, dt=0.0))
        self.assertEqual(frozen.burning_particles, 2)
        # dt=0 既不推进蔓延也不改变已有火头
        self.assertTrue(model.is_burning(0))
        self.assertTrue(model.is_burning(1))

    def test_disabled_fire_does_not_spread(self):
        model = fire.FireModel(enabled=False, spread_speed_m_s=0.05,
                               reach_m=0.01)
        inputs = _inputs([0, 1], _lattice(2, 0.002), [0, 0],
                         ["ethanol_liq"] * 2)
        model.spark(inputs, (0.0, 0.0, 0.0))
        model._ignited[1] = False
        for _ in range(50):
            model.step(inputs)
        self.assertEqual(model.burning_ids().tolist(), [0])

    def test_invalid_parameters_are_rejected(self):
        model = fire.FireModel()
        for bad in (-1.0, float("nan")):
            with self.assertRaises(ValueError):
                model.set_spread_speed(bad)
        for bad in (0.0, -0.01, float("nan")):
            with self.assertRaises(ValueError):
                model.set_reach(bad)
            with self.assertRaises(ValueError):
                model.set_spark_radius(bad)

    def test_state_arrays_grow_without_ghost_flames(self):
        """粒子表扩容后，新增段必须全是"没着火"（np.resize 会复制旧内容）。"""
        # 关掉蔓延、火花半径只够点第一颗：这样新增段若冒出火头就是扩容带进来的
        model = fire.FireModel(spread_speed_m_s=0.0, spark_radius_m=0.001)
        small = _inputs([0], [(0.0, 0.0, 0.0)], [0], ["ethanol_liq"])
        model.spark(small, (0.0, 0.0, 0.0))
        big = _inputs([0, 1, 2, 3, 4], _lattice(5, 0.002), [0] * 5,
                      ["ethanol_liq"] * 5)
        model.ensure_capacity(5)
        self.assertEqual(model.burning_ids().tolist(), [0])
        model.step(big)
        self.assertEqual(model.burning_ids().tolist(), [0])


class TestBurningKeysContract(unittest.TestCase):
    """fire → combustion 的接口：火头清单让单元无视点火温度。"""

    def test_keys_cover_both_liquid_and_cell_fuels(self):
        centers = np.zeros((8, 3), dtype=np.float64)
        centers[0] = (0.0, 0.0, 0.0)
        model = fire.FireModel(spread_speed_m_s=0.0)
        inputs = _inputs([3], [(0.001, 0.0, 0.0)], [0], ["ethanol_liq"],
                         cell_fuel_keys={0: ["c_s"]}, cell_centers=centers)
        model.spark(inputs, (0.0, 0.0, 0.0))
        result = model.step(inputs)
        self.assertEqual(result.burning_keys_by_cell,
                         {0: {"ethanol_liq", "c_s"}})

    def test_combustion_burns_listed_fuel_below_autoignition(self):
        model = combustion.CombustionModel()      # 默认只看各自燃点
        cold = np.array([25.0])
        res = model.step(0.1, cold, {0: {"ch4_g": 1.0}})
        self.assertEqual(res.combustion_moles, 0.0)
        res = model.step(0.1, cold, {0: {"ch4_g": 1.0}},
                         burning_keys={0: {"ch4_g"}})
        expected = 1.0 - math.exp(-4.0 * 0.1)
        self.assertAlmostEqual(res.combustion_moles / expected, 1.0, places=9)
        self.assertAlmostEqual(res.heat_j_by_cell[0],
                               res.combustion_moles * 802300.0, places=3)

    def test_combustion_still_respects_oxygen_when_forced(self):
        model = combustion.CombustionModel()
        res = model.step(100.0, np.array([25.0]), {0: {"ch4_g": 1.0}},
                         available_oxygen_mol=0.4,
                         burning_keys={0: {"ch4_g"}})
        # CH4 + 2 O2 → 0.4 mol 氧最多烧 0.2 mol 甲烷
        self.assertAlmostEqual(res.combustion_moles, 0.2, places=9)

    def test_unlisted_fuel_in_the_same_cell_still_needs_temperature(self):
        model = combustion.CombustionModel()
        res = model.step(0.1, np.array([25.0]),
                         {0: {"ch4_g": 1.0, "nh3_g": 1.0}},
                         burning_keys={0: {"ch4_g"}})
        burned = res.fuel_burned.get(0, {})
        self.assertIn("ch4_g", burned)
        self.assertNotIn("nh3_g", burned)


class TestFlameColor(unittest.TestCase):
    ETHANOL = combustion.FUELS["ethanol_liq"]

    def test_blackbody_gets_bluer_and_brighter_with_temperature(self):
        cool = fire.blackbody_rgb(1100.0 + 273.15)
        hot = fire.blackbody_rgb(2500.0 + 273.15)
        self.assertGreater(cool[0], cool[1])
        self.assertGreater(cool[1], cool[2])
        self.assertGreater(hot[2], cool[2])
        self.assertLess(hot[0] - hot[2], cool[0] - cool[2])

    def test_flame_temperature_scales_with_cell_temperature(self):
        cold = fire.flame_temperature_c(self.ETHANOL, 25.0)
        warm = fire.flame_temperature_c(self.ETHANOL, 200.0)
        hot = fire.flame_temperature_c(self.ETHANOL, 400.0)
        self.assertAlmostEqual(cold, 0.45 * 1900.0, places=9)
        self.assertLess(cold, warm)
        self.assertAlmostEqual(hot, 1900.0, places=9)

    def test_cold_burning_particle_renders_red(self):
        """用户要的"红色特效"：刚被火花点着的粒子必须是红色系。"""
        color = fire.flame_rgb(self.ETHANOL, 25.0)
        self.assertEqual(color.shape, (3,))
        self.assertGreater(color[0], 0.5)
        self.assertGreater(color[0], color[1])
        self.assertGreater(color[1], color[2])

    def test_sodium_turns_the_flame_yellow(self):
        plain = fire.flame_rgb(self.ETHANOL, 25.0)
        salty = fire.flame_rgb(self.ETHANOL, 25.0, {"Na": 0.01})
        # 钠黄 = 绿通道抬起来、红绿差距收窄、蓝仍远低于绿。
        # 不查"蓝必须下降"：冷焰黑体本身蓝通道近乎 0，加黄只会把蓝抬离 0。
        self.assertGreater(salty[1], plain[1])
        self.assertLess(salty[0] - salty[1], plain[0] - plain[1])
        self.assertLess(salty[2], salty[1])

    def test_copper_turns_it_green_and_potassium_violet(self):
        copper = fire.flame_rgb(self.ETHANOL, 25.0, {"Cu": 0.02})
        self.assertGreater(copper[1], copper[0])
        potassium = fire.flame_rgb(self.ETHANOL, 25.0, {"K": 0.05})
        self.assertGreater(potassium[2], potassium[1])

    def test_sodium_dominates_potassium_as_real_flames_do(self):
        """钠黄掩盖钾紫：两者都在场时颜色必须偏向黄而不是紫。"""
        both = fire.flame_rgb(self.ETHANOL, 25.0,
                              {"Na": 0.01, "K": 0.05})
        self.assertGreater(both[1], both[2])

    def test_ion_brightness_saturates(self):
        """焰色不是线性变亮：浓度翻倍的变化量必须小于第一次加浓度。"""
        plain = fire.flame_rgb(self.ETHANOL, 25.0)
        once = fire.flame_rgb(self.ETHANOL, 25.0, {"Na": 0.003})
        twice = fire.flame_rgb(self.ETHANOL, 25.0, {"Na": 0.006})
        first = np.linalg.norm(once - plain)
        second = np.linalg.norm(twice - once)
        self.assertGreater(first, second)

    def test_unregistered_elements_do_not_change_color(self):
        plain = fire.flame_rgb(self.ETHANOL, 25.0)
        iron = fire.flame_rgb(self.ETHANOL, 25.0, {"Fe": 0.5, "Charge": 1.0})
        np.testing.assert_allclose(iron, plain, rtol=0.0, atol=0.0)

    def test_hotter_cell_renders_brighter_and_whiter(self):
        cold = fire.flame_rgb(self.ETHANOL, 25.0)
        hot = fire.flame_rgb(self.ETHANOL, 300.0)
        self.assertGreater(np.sum(hot), np.sum(cold))
        self.assertGreater(hot[2], cold[2])

    def test_charcoal_is_an_ember_and_hydrogen_is_blue(self):
        """燃料本色：木炭始终是橙红余烬，氢气烧透后偏蓝。

        冷启动时两者都是黑体红（这才是用户要的红色特效），燃料本色要等
        单元被预热到接近自燃点才逐渐顶替黑体——所以氢气要按"烧透了"取温。
        """
        charcoal = fire.flame_rgb(combustion.FUELS["c_s"], 25.0)
        self.assertGreater(charcoal[0], charcoal[2])
        cold_h2 = fire.flame_rgb(combustion.FUELS["h2_g"], 25.0)
        self.assertGreater(cold_h2[0], cold_h2[2])
        hydrogen = fire.flame_rgb(combustion.FUELS["h2_g"], 500.0)
        self.assertGreater(hydrogen[2], hydrogen[0])
        self.assertGreater(hydrogen[2] / hydrogen[0], charcoal[2] / charcoal[0])

    def test_colors_stay_in_gamut(self):
        for spec in combustion.FUELS.values():
            for temp in (0.0, 25.0, 300.0, 3000.0):
                for ions in ({}, {"Na": 1e-6, "Cu": 5.0}, {"K": 1e9}):
                    color = fire.flame_rgb(spec, temp, ions)
                    self.assertTrue(np.all(color >= 0.0)
                                    and np.all(color <= 1.0),
                                    f"{spec.key} @{temp} {ions} 出界 {color}")
                    self.assertTrue(np.all(np.isfinite(color)))


if __name__ == "__main__":
    unittest.main()
