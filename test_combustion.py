"""燃烧/热解模型与耦合层接线的单元测试。"""

import math
import re
import unittest
from unittest import mock

import numpy as np

import combustion
import gas_transport


_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def _formula_atoms(formula: str) -> dict:
    atoms = {}
    pos = 0
    for match in _FORMULA_TOKEN.finditer(formula):
        if match.start() != pos:
            raise ValueError(f"化学式无法解析: {formula!r}")
        pos = match.end()
        elem = match.group(1)
        count = int(match.group(2)) if match.group(2) else 1
        atoms[elem] = atoms.get(elem, 0) + count
    if pos != len(formula):
        raise ValueError(f"化学式无法解析: {formula!r}")
    return atoms


def _side_atoms(pairs) -> dict:
    atoms = {}
    for formula, ratio in pairs:
        for elem, count in _formula_atoms(formula).items():
            atoms[elem] = atoms.get(elem, 0.0) + count * float(ratio)
    return atoms


class TestFuelRegistry(unittest.TestCase):
    def test_combustion_stoichiometry_balances(self):
        for spec in combustion.FUELS.values():
            with self.subTest(fuel=spec.key):
                left = _formula_atoms(spec.formula)
                left["O"] = left.get("O", 0) + 2.0 * spec.o2_per_mol
                right = _side_atoms(spec.gas_products)
                if spec.water_vapor_per_mol:
                    right["H"] = right.get("H", 0.0) + (
                        2.0 * spec.water_vapor_per_mol)
                    right["O"] = right.get("O", 0.0) + (
                        spec.water_vapor_per_mol)
                elements = set(left) | set(right)
                for elem in elements:
                    self.assertAlmostEqual(
                        float(left.get(elem, 0.0)),
                        float(right.get(elem, 0.0)), places=9,
                        msg=f"{spec.key} 的 {elem} 不配平")

    def test_pyrolysis_stoichiometry_balances(self):
        for spec in combustion.FUELS.values():
            if not spec.pyrolysis_products:
                continue
            with self.subTest(fuel=spec.key):
                left = _formula_atoms(spec.formula)
                right = _side_atoms(spec.pyrolysis_products)
                if spec.pyrolysis_water_vapor_per_mol:
                    right["H"] = right.get("H", 0.0) + (
                        2.0 * spec.pyrolysis_water_vapor_per_mol)
                    right["O"] = right.get("O", 0.0) + (
                        spec.pyrolysis_water_vapor_per_mol)
                if spec.pyrolysis_char_per_mol:
                    right["C"] = right.get("C", 0.0) + (
                        spec.pyrolysis_char_per_mol)
                elements = set(left) | set(right)
                for elem in elements:
                    self.assertAlmostEqual(
                        float(left.get(elem, 0.0)),
                        float(right.get(elem, 0.0)), places=9,
                        msg=f"{spec.key} 热解的 {elem} 不配平")

    def test_ignition_is_min_of_threshold_and_autoignition(self):
        ch4 = combustion.FUELS["ch4_g"]
        self.assertEqual(
            combustion.effective_ignition_c(ch4, 250.0), 250.0)
        self.assertEqual(
            combustion.effective_ignition_c(ch4, 1000.0), 537.0)

    def test_moles_per_particle(self):
        ethanol = combustion.FUELS["ethanol_liq"]
        # 1 cm³ 乙醇 = 0.7893 g / 46.07 g/mol
        expected = 789.3 * 1.0e-6 / 0.04607
        self.assertAlmostEqual(
            ethanol.moles_per_particle(1.0e-6) / expected, 1.0, places=12)
        with self.assertRaises(ValueError):
            ethanol.moles_per_particle(0.0)
        with self.assertRaises(ValueError):
            combustion.FUELS["sulfur_s"].moles_per_particle(1.0e-6)

    def test_threshold_validation(self):
        model = combustion.CombustionModel()
        with self.assertRaises(ValueError):
            model.set_ignition_threshold(0.0)
        with self.assertRaises(ValueError):
            model.set_pyrolysis_threshold(float("nan"))


class TestCellCombustion(unittest.TestCase):
    def _step(self, temp_c, fuel_kg_moles, dt=0.1, **kwargs):
        # 这些用例测的是"外部点火线"口径：一根持续存在的点火源，可以
        # 在自燃点以下点燃燃料。默认（inf）按各燃料自燃点另行覆盖。
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        return model.step(
            dt, np.array([float(temp_c)]),
            {0: dict(fuel_kg_moles)}, **kwargs)

    def test_default_is_per_fuel_autoignition(self):
        # 默认没有外部点火源：300°C 时甲烷（自燃点 537°C）不烧，
        # 硫化氢（自燃点 260°C）自己烧起来。燃点是燃料数据，不是全局拍脑袋。
        model = combustion.CombustionModel()
        self.assertTrue(math.isinf(model.ignition_threshold_c))
        ch4 = model.step(0.1, np.array([300.0]), {0: {"ch4_g": 1.0}})
        self.assertEqual(ch4.combustion_moles, 0.0)
        h2s = model.step(0.1, np.array([300.0]), {0: {"h2s_g": 1.0}})
        self.assertGreater(h2s.combustion_moles, 0.0)

    def test_below_threshold_does_not_burn(self):
        res = self._step(200.0, {"ch4_g": 1.0})
        self.assertEqual(res.combustion_moles, 0.0)
        self.assertEqual(res.active_cells, 0)
        self.assertEqual(res.fuel_burned, {})

    def test_above_threshold_burns_first_order(self):
        res = self._step(300.0, {"ch4_g": 1.0}, dt=0.1)
        expected = 1.0 - math.exp(-4.0 * 0.1)
        self.assertAlmostEqual(
            res.combustion_moles / expected, 1.0, places=9)
        self.assertAlmostEqual(
            res.heat_j_by_cell[0],
            res.combustion_moles * 802300.0, places=3)
        self.assertAlmostEqual(
            res.cell_gas_products[0]["CO2"] / res.combustion_moles,
            1.0, places=9)
        self.assertAlmostEqual(
            res.cell_water_vapor_mol[0] / res.combustion_moles,
            2.0, places=9)

    def test_burn_is_limited_by_oxygen(self):
        # 1 mol CH4 完全燃烧需 2 mol O2；只给 1 mol → 最多烧 0.5 mol。
        res = self._step(
            300.0, {"ch4_g": 1.0}, dt=100.0, available_oxygen_mol=1.0)
        self.assertAlmostEqual(res.combustion_moles, 0.5, places=9)
        self.assertAlmostEqual(res.o2_consumed_mol, 1.0, places=9)

    def test_disabled_model_does_nothing(self):
        model = combustion.CombustionModel(enabled=False)
        res = model.step(
            0.1, np.array([300.0]), {0: {"ch4_g": 1.0}},
            available_oxygen_mol=math.inf)
        self.assertEqual(res.combustion_moles, 0.0)
        self.assertEqual(res.pyrolysis_moles, 0.0)

    def test_autoignition_caps_global_line(self):
        # 全局线抬到 1000°C 后，甲烷 300°C 不该烧（自燃点 537°C），
        # 硫化氢 300°C 该烧（自燃点 260°C）。
        model = combustion.CombustionModel(ignition_threshold_c=1000.0)
        ch4 = model.step(0.1, np.array([300.0]), {0: {"ch4_g": 1.0}})
        self.assertEqual(ch4.combustion_moles, 0.0)
        h2s = model.step(0.1, np.array([300.0]), {0: {"h2s_g": 1.0}})
        self.assertGreater(h2s.combustion_moles, 0.0)


class TestPyrolysis(unittest.TestCase):
    def test_organic_pyrolysis_without_oxygen(self):
        model = combustion.CombustionModel()
        res = model.step(
            0.5, np.array([300.0]), {0: {"ethanol_liq": 10.0}},
            available_oxygen_mol=0.0)
        self.assertEqual(res.combustion_moles, 0.0)
        self.assertGreater(res.pyrolysis_moles, 0.0)
        self.assertGreater(res.cell_gas_products[0]["CH4"], 0.0)

    def test_combustion_has_priority_over_pyrolysis(self):
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        res = model.step(
            0.01, np.array([300.0]), {0: {"ethanol_liq": 10.0}},
            available_oxygen_mol=math.inf)
        self.assertGreater(res.combustion_moles, 0.0)
        self.assertEqual(res.pyrolysis_moles, 0.0)

    def test_no_pyrolysis_below_threshold(self):
        model = combustion.CombustionModel()
        res = model.step(
            0.5, np.array([200.0]), {0: {"ethanol_liq": 10.0}},
            available_oxygen_mol=0.0)
        self.assertEqual(res.pyrolysis_moles, 0.0)


class TestHeadspaceCombustion(unittest.TestCase):
    @staticmethod
    def _headspace(ch4_mol):
        # 0.3 L 玻璃罐 25°C 的干空气约 0.0122 mol
        return {"N2": 0.0097, "O2": 0.00257, "CO2": 5.0e-6,
                "CH4": float(ch4_mol)}

    def test_closed_vessel_burns_flammable_mixture(self):
        # 顶空 300°C 由外部点火源提供；甲烷自燃点 537°C，默认不会自己烧。
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        res = model.step(
            0.1, np.array([25.0]), {},
            headspace_moles=self._headspace(0.001),
            vessel_open=False, available_oxygen_mol=0.00257,
            headspace_temperature_c=300.0,
            headspace_pressure_bar=1.0)
        self.assertGreater(res.combustion_moles, 0.0)
        self.assertIn("CH4", res.headspace_burned)
        self.assertGreater(res.headspace_heat_j, 0.0)
        self.assertGreater(res.headspace_gas_products["CO2"], 0.0)
        self.assertGreater(res.headspace_water_vapor_mol, 0.0)
        # 甲烷 7.5% 在 5–15% 爆炸极限内且烧速 4/s → 爆燃。
        self.assertTrue(res.deflagration)

    def test_below_lfl_does_not_burn(self):
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        res = model.step(
            0.1, np.array([25.0]), {},
            headspace_moles=self._headspace(0.0002),  # ≈1.6%
            vessel_open=False, available_oxygen_mol=0.00257,
            headspace_temperature_c=300.0)
        self.assertEqual(res.combustion_moles, 0.0)
        self.assertFalse(res.deflagration)

    def test_open_vessel_ignores_headspace_fuel(self):
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        res = model.step(
            0.1, np.array([25.0]), {},
            headspace_moles=self._headspace(0.001),
            vessel_open=True, available_oxygen_mol=math.inf,
            headspace_temperature_c=300.0)
        self.assertEqual(res.combustion_moles, 0.0)

    def test_closed_liquid_pool_fire_is_not_deflagration(self):
        model = combustion.CombustionModel(ignition_threshold_c=250.0)
        res = model.step(
            1.0, np.array([300.0]), {0: {"ethanol_liq": 100.0}},
            headspace_moles=self._headspace(0.0),
            vessel_open=False, available_oxygen_mol=0.00257,
            headspace_temperature_c=300.0)
        self.assertGreater(res.combustion_moles, 0.0)
        self.assertFalse(res.deflagration)


class TestCoupledCombustionStep(unittest.TestCase):
    """不建 PHREEQC：只验证燃料识别、库存扣减与失败状态的接线。"""

    def _make_sim(self, closed=False):
        from coupled_simulation import CoupledSimulation
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        sim.comp_names = ["H", "O", "Charge"]
        sim.n_comps = 3
        # 这些用例都在 300°C 以下用外部点火源点燃燃料；默认自燃点更高
        # （H2 585°C、乙醇 363°C、甲烷 537°C），不设线不会烧。
        sim.set_combustion(True, 250.0)
        if closed:
            sim.set_vessel(mode="closed", preset="glass_jar")
        return sim

    def _lit_cell(self, sim, cell=0, temp_c=300.0):
        """把某格加热到点火线以上，并按耦合层第一帧的做法先铺好本格孔隙氧。

        真实运行时播种发生在第一次推进里；测试直接调 _step_combustion 就得自己
        播一次，否则"点火前本格有多少氧"这个基线读出来是 0，断言就没意义。
        """
        sim.thermal.cell_temp[cell] = temp_c
        sim._seed_gas_film_air()
        return float(sim._chem_cell_water_liters()[cell])

    def test_gas_fuel_burns_out_of_cell_inventory(self):
        sim = self._make_sim()
        water_l = self._lit_cell(sim)
        sim._gas_comp_moles[0] = {"H2(g)": 1.0}
        # 点火前本格空气里到底有多少氧：0.512 L 单元在 300°C 下只有 2.28e-3 mol。
        # 1 mol H2 要 0.5 mol 氧，所以这团氢是"富燃缺氧"——它必须把本格氧吃干
        # 之后停下，而不是按烧速烧掉 55%。这正是缺氧自灭的可观测口径。
        avail = sim.gas_film.oxygen_state(0, water_l, 300.0).moles
        self.assertGreater(avail, 0.0)
        stats = sim._step_combustion(0.1)
        self.assertAlmostEqual(stats["combustion_burned_mol"],
                               avail / 0.5, places=12)
        self.assertLess(stats["combustion_burned_mol"], 1.0)
        # 氧被取干净：薄层与气泡都不剩 O2，火因此自己停
        self.assertAlmostEqual(
            sim.gas_film.oxygen_state(0, water_l, 300.0).moles, 0.0, places=15)
        self.assertEqual(sim._gas_comp_moles[0].get("O2(g)", 0.0), 0.0)
        self.assertAlmostEqual(sim._gas_comp_moles[0]["H2(g)"],
                               1.0 - avail / 0.5, places=12)
        self.assertIn(0, sim._pending_gas_cells)
        # H2 只生成水蒸气，不进顶空干气
        self.assertAlmostEqual(
            sim.vessel.vented_vapor_moles,
            stats["combustion_burned_mol"], places=12)
        self.assertAlmostEqual(stats["o2_consumed_mol"],
                               stats["combustion_burned_mol"] * 0.5,
                               places=12)
        # 烧掉的氧全部来自本格孔隙/气泡，不该伸手问顶空要
        self.assertAlmostEqual(stats["o2_from_pore_mol"],
                               stats["o2_consumed_mol"], places=12)
        self.assertGreater(stats["combustion_heat_w"], 0.0)

    def test_gas_fuel_rate_law_when_oxygen_is_in_excess(self):
        # 氧过量时才是"一阶衰减"烧速律：fuel·(1-exp(-k·dt·缺氧因子))。
        # 因子由本格实测氧分压算出，不是硬编码 1。
        sim = self._make_sim()
        water_l = self._lit_cell(sim)
        charge = 1.0e-5
        sim._gas_comp_moles[0] = {"H2(g)": charge}
        state = sim.gas_film.oxygen_state(0, water_l, 300.0)
        factor = gas_transport.oxygen_rate_factor(state.mole_fraction)
        k = combustion.FUELS["h2_g"].burn_rate_per_s
        dt = 0.1
        stats = sim._step_combustion(dt)
        self.assertAlmostEqual(factor, 1.0, places=9)
        self.assertAlmostEqual(
            stats["combustion_burned_mol"],
            charge * (1.0 - math.exp(-k * dt * factor)), places=15)
        # 氧远多于燃料 → 这一格烧完为止，不该被氧掐住
        self.assertGreater(state.moles, charge * 0.5)

    def test_open_cell_flame_is_refed_by_air_frame_after_frame(self):
        # 单帧只能烧掉本格空气里的氧，但敞口杯的火不会因此灭：每帧顶部弛豫
        # 会把氧补回空气值，于是燃料按帧被持续烧掉——这才是"火苗一直在那儿烧"。
        sim = self._make_sim()
        sim.thermal.cell_temp[0] = 300.0
        water_l = float(sim._chem_cell_water_liters()[0])
        sim._gas_comp_moles[0] = {"H2(g)": 0.02}
        per_frame = sim.gas_film.oxygen_state(0, water_l, 300.0).moles / 0.5
        burned = []
        for _ in range(10):
            sim._step_gas_transport(0.1)
            stats = sim._step_combustion(0.1)
            burned.append(stats["combustion_burned_mol"])
        total = sum(burned)
        self.assertGreater(total, 5.0 * per_frame)
        self.assertLess(sim._gas_comp_moles[0]["H2(g)"], 0.02 - total * 0.999)
        # 每帧补气后本格仍有氧可用（敞口不断供），火没把自己饿死
        self.assertGreater(
            sim.gas_film.oxygen_state(0, water_l, 300.0).moles, 0.0)

    def test_solid_fuel_burns_down_and_removes_kinetics(self):
        sim = self._make_sim()
        sim.thermal.cell_temp[0] = 300.0
        import reaction_kinetics as kinetics
        sim._solid_phase_moles[0]["Sulfur"] = 0.01
        sim._solid_kinetics[0]["Sulfur"] = kinetics.grain_state_from_moles(
            0.01, 32.06, 2070.0, 1)
        sim._ensure_gas_component_registered = lambda name: None
        sim._step_combustion(1.0)
        # 硫粉烧速 k≈0.15/s × 1 s → 烧掉约 14%
        k = combustion.FUELS["sulfur_s"].burn_rate_per_s
        self.assertAlmostEqual(
            sim._solid_phase_moles[0]["Sulfur"],
            0.01 * math.exp(-k), places=9)
        self.assertAlmostEqual(
            sim._solid_kinetics[0]["Sulfur"].moles,
            sim._solid_phase_moles[0]["Sulfur"], places=12)
        # 产物 SO2 进入单元气泡库存（无 rm，登记步骤在测试里替换）
        self.assertGreater(sim._gas_comp_moles[0]["SO2(g)"], 0.0)

    def test_solid_oxidizer_feeds_the_flame_without_any_air(self):
        """黑火药的关键缺口：本格一滴游离氧也没有，火靠 KNO3 的化合氧继续烧。

        8 mm 单元的空气只含 6.6e-6 mol O2，1 g 黑火药要 9e-3 mol——差三个数量级，
        所以没有氧化剂账本，模型里的黑火药只能闪一下就灭（见旁边对照组）。
        """
        sim = self._make_sim()
        sim._ensure_gas_component_registered = lambda name: None
        sim.thermal.cell_temp[0] = 300.0
        sim._seed_gas_film_air()
        for cell in range(sim.gas_film.n_cells):
            sim.gas_film.species_moles[cell].pop("O2(g)", None)
            sim._gas_comp_moles[cell].pop("O2(g)", None)
        sim._solid_phase_moles[0]["C"] = 1.0e-3
        sim._solid_phase_moles[0]["Niter"] = 1.0e-3
        # 300 ℃ 低于碳的自燃点（350 ℃），靠"火头已经烧到这里"点着
        sim._fire_burning_keys = {0: {"c_s"}}

        stats = sim._step_combustion(1.0)
        burned = float(stats["combustion_burned_mol"])
        self.assertGreater(burned, 0.0)
        # 供氧全部来自固体账本：游离氧一开始就是 0
        self.assertAlmostEqual(float(stats["o2_from_solid_mol"]), burned,
                               places=12)
        self.assertAlmostEqual(float(stats["o2_from_pore_mol"]), 0.0, places=15)
        # 氧化剂被真实扣掉，残渣按燃料语境的 B 口径
        # 2 KNO3 -> K2O + N2 + 2.5 O2 生成，即 1.25 mol O2 / mol KNO3
        left = float(sim._solid_phase_moles[0]["Niter"])
        self.assertLess(left, 1.0e-3)
        used = 1.0e-3 - left
        self.assertAlmostEqual(used, burned / 1.25, places=12)
        self.assertAlmostEqual(sim._residue_moles[0]["K2O"], used * 0.5,
                               places=15)
        # 把氧从晶格里挖出来要吸热：这份成本不在碳的 ΔHc 里，单独入账
        self.assertLess(float(stats["oxidizer_heat_w"]), 0.0)
        self.assertAlmostEqual(
            float(stats["oxidizer_heat_w"]),
            -used * 312800.0 / 1.0, places=9)

    def test_solid_fuel_without_oxidizer_starves_in_airless_cell(self):
        """对照组：同样缺氧但没有氧化剂，就一格也烧不动——账本才是原因。"""
        sim = self._make_sim()
        sim._ensure_gas_component_registered = lambda name: None
        sim.thermal.cell_temp[0] = 300.0
        sim._seed_gas_film_air()
        for cell in range(sim.gas_film.n_cells):
            sim.gas_film.species_moles[cell].pop("O2(g)", None)
            sim._gas_comp_moles[cell].pop("O2(g)", None)
        sim._solid_phase_moles[0]["C"] = 1.0e-3
        sim._fire_burning_keys = {0: {"c_s"}}
        stats = sim._step_combustion(1.0)
        self.assertAlmostEqual(float(stats["combustion_burned_mol"]),
                               0.0, places=15)
        self.assertAlmostEqual(float(stats["o2_from_solid_mol"]), 0.0, places=15)
        self.assertAlmostEqual(float(sim._solid_phase_moles[0]["C"]),
                               1.0e-3, places=15)

    def test_oxidizer_next_to_fuel_is_reduced_not_thermally_cracked(self):
        """同格有燃料时，放氧型氧化剂不做热解放氧——氧由燃料直接夺走。

        KNO3 的热解 Arrhenius 在火焰温度下 k≈350/s，不门控的话它每一步都抢在
        燃烧前把库存吃掉，产量停在第一级的 0.5 O2/mol、残渣记成 KNO2。实测
        20 g 黑火药因此有 76% 的氧得从空气里借（敞口炮药变成"靠吸氧才烧动"）。
        三个条件缺一就放行，所以逐个反例都验一遍。
        """
        import phase_transitions as phase
        sim = self._make_sim()
        o2_release = phase.DecompositionProducts(gas=(("O2(g)", 0.5),))
        both = {"Niter": 1.0e-3, "C": 1.0e-3}
        only_oxidizer = {"Niter": 1.0e-3}
        # 有燃料 + 放氧 + 是氧化剂 → 交给接触还原（B 口径 1.25 O2）
        self.assertTrue(
            sim._oxygen_held_for_nearby_fuel("Niter", o2_release, both))
        # 本格没燃料：单纯加热，照旧热解放氧
        self.assertFalse(
            sim._oxygen_held_for_nearby_fuel("Niter", o2_release,
                                             only_oxidizer))
        # 放的不是氧（同样的氧化剂，产物只写 CO2）：拦不到，照旧热解
        self.assertFalse(sim._oxygen_held_for_nearby_fuel(
            "Niter", phase.DecompositionProducts(gas=(("CO2(g)", 1.0),)),
            both))
        # 不在氧化剂账本里的相（蔗糖自己会热解）：拦不到它
        self.assertFalse(
            sim._oxygen_held_for_nearby_fuel("Sucrose", o2_release, both))
        # 同格的"燃料"得真的有量，烧完的残渣不算
        self.assertFalse(sim._oxygen_held_for_nearby_fuel(
            "Niter", o2_release, {"Niter": 1.0e-3, "C": 0.0}))

    def test_liquid_fuel_fraction_and_exhaustion(self):
        sim = self._make_sim()
        sim._ensure_solution_rows(2)
        sim._row_ids = np.array([0, 1], dtype=np.int64)
        sim._particle_cell_ids[:2] = 0
        sim._fluid_type_by_id[:2] = 15  # 乙醇
        sim._liquid_fuel_fraction[:2] = 1.0
        sim.thermal.cell_temp[0] = 300.0
        sim._ensure_gas_component_registered = lambda name: None
        seeded = []
        sim.seed_particle_chemistry = (
            lambda ids, fluid_type, molarity=None: seeded.append(
                (list(np.asarray(ids)), int(fluid_type))) or len(ids))
        stats = sim._step_combustion(1000.0)  # 足够烧尽
        self.assertGreater(stats["combustion_burned_mol"], 0.0)
        self.assertTrue(np.all(sim._liquid_fuel_fraction[:2] < 1.0e-6))
        self.assertEqual(seeded[0][1], 1)
        self.assertEqual(sorted(seeded[0][0]), [0, 1])

    def test_closed_vessel_headspace_counts_in_inventory(self):
        # 密闭时初始空气也是整杯物质的一部分：顶空 N2/O2（及水蒸气）
        # 必须出现在物质总量里；开口时气体散逸，不计入。
        sim = self._make_sim(closed=True)
        n_cells = sim.chem_field.n_cells
        sim._cell_water_mass_map = lambda: np.zeros(n_cells)
        sim._aggregate_cell_concentrations = lambda: np.zeros(
            (n_cells, sim.n_comps))
        sim._selected_output_matrix = lambda: (None, [])
        inv = sim.get_beaker_inventory()
        head = inv["headspace"]
        self.assertIn("N2(g)", head)
        self.assertIn("O2(g)", head)
        self.assertGreater(head["N2(g)"], head["O2(g)"])
        self.assertAlmostEqual(
            inv["headspace_total_mol"], sum(head.values()), places=12)
        self.assertGreaterEqual(
            inv["gas_total_mol"], inv["headspace_total_mol"])

        open_sim = self._make_sim(closed=False)
        open_sim._cell_water_mass_map = lambda: np.zeros(n_cells)
        open_sim._aggregate_cell_concentrations = lambda: np.zeros(
            (n_cells, open_sim.n_comps))
        open_sim._selected_output_matrix = lambda: (None, [])
        self.assertEqual(open_sim.get_beaker_inventory()["headspace"], {})

    def test_closed_vessel_headspace_burn_sets_failure(self):
        sim = self._make_sim(closed=True)
        sim.vessel.add_gas({"CH4": 0.001})
        before = float(sim.vessel.gas_composition()["CH4"])
        sim.vessel.last_temperature_c = 300.0
        sim.thermal.cell_temp.fill(300.0)
        stats = sim._step_combustion(0.05)
        self.assertTrue(stats["deflagration"])
        self.assertIsNotNone(sim.failure_reason)
        self.assertIn("烧杯碎裂", sim.failure_reason)
        self.assertTrue(sim.vessel.burst)
        after = float(sim.vessel.gas_composition().get("CH4", 0.0))
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
