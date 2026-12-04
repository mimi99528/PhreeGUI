"""气-气化合通道（H2+Cl2、NH3+HCl 白烟）与耦合层接线的单元测试。

不建 PHREEQC：这一层是纯 Python，输入"这格有哪些气体"，输出"吃掉多少、吐出什么"。
"""

import unittest

import numpy as np

import gas_combination
import substances


class TestCombinationKinetics(unittest.TestCase):
    """通道自身的口径：温度闸门、体积口径、封顶、不重复花同一份气体。"""

    def test_h2_cl2_frozen_until_ignition(self):
        spec = gas_combination.COMBINATIONS["h2_cl2"]
        mix = {"H2(g)": 1.0e-6, "Cl2(g)": 1.0e-6}
        self.assertEqual(spec.extent(mix, 0.512, 25.0), 0.0)
        self.assertEqual(spec.extent(mix, 0.512, spec.min_temp_c - 0.1), 0.0)
        self.assertGreater(spec.extent(mix, 0.512, 250.0), 0.0)

    def test_nh3_hcl_runs_at_room_temperature(self):
        spec = gas_combination.COMBINATIONS["nh3_hcl"]
        self.assertGreater(
            spec.extent({"NH3(g)": 1.0e-8, "HCl(g)": 1.0e-8}, 0.512, 25.0), 0.0)

    def test_concentration_uses_gas_volume(self):
        # 同一团气体关进一半体积：浓度各翻倍 → 二级速率 ×4，但体积 ×½，
        # 所以进度只 ×2。拿水量当体积会把这条规律整个抹掉（浓度差三四个量级）。
        # 摩尔数取到 1e-12 是为了避开"进度不得超过现存摩尔"这道封顶，
        # 否则两条通道都会撞到同一个上限，比值就看不出体积了。
        spec = gas_combination.COMBINATIONS["h2_cl2"]
        mix = {"H2(g)": 1.0e-12, "Cl2(g)": 1.0e-12}
        whole = spec.extent(mix, 0.512, 250.0)
        half = spec.extent(mix, 0.256, 250.0)
        self.assertGreater(whole, 0.0)
        self.assertLess(whole, 1.0e-12)
        self.assertAlmostEqual(half / whole, 2.0, places=9)

    def test_water_filled_cell_does_not_react(self):
        # 气空间为 0 的格子里那些分子已经溶在水里，气相化合无从发生
        spec = gas_combination.COMBINATIONS["nh3_hcl"]
        self.assertEqual(
            spec.extent({"NH3(g)": 1.0e-8, "HCl(g)": 1.0e-8}, 0.0, 25.0), 0.0)

    def test_extent_capped_by_limiting_reactant(self):
        # 体积极小 → k·c²·V 是天文数字，封顶必须落在"不足的那一方还剩多少"上
        spec = gas_combination.COMBINATIONS["h2_cl2"]
        got = spec.extent({"H2(g)": 3.0e-7, "Cl2(g)": 1.0e-6}, 1.0e-9, 250.0)
        self.assertAlmostEqual(got, 3.0e-7, places=15)

    def test_missing_reactant_gives_zero(self):
        for key in ("h2_cl2", "nh3_hcl"):
            spec = gas_combination.COMBINATIONS[key]
            solo = {spec.reactants[0][0]: 1.0e-6}
            self.assertEqual(spec.extent(solo, 0.512, 2000.0), 0.0)

    def test_products_are_not_reused_in_the_same_step(self):
        # H2+Cl2 生成的 HCl 不能在同一个物理步里立刻被 NH3 抢走：
        # 一步一份纹据，否则"点火当帧就顺手把氨也吃掉"会凭空加快。
        res = gas_combination.step_cell(
            {"H2(g)": 1.0e-6, "Cl2(g)": 1.0e-6, "NH3(g)": 1.0e-6},
            0.512, 250.0, 0.1)
        keys = [item.key for item in res]
        self.assertEqual(keys, ["h2_cl2"])

    def test_shared_reactant_cannot_be_spent_twice(self):
        # 两条通道都抢 HCl：后一条只能吃前一条剩下的，两边加起来不得超支。
        # k=1e10 时一秒就把限量方吃光，所以 dt=1 只有前一条能成纹据；
        # dt=0.1 时两条都走量（一秒只走 10%），这时靠"已扣余量"顺序保证不超支。
        before = dict(gas_combination.COMBINATIONS)

        def restore():
            gas_combination.COMBINATIONS.clear()
            gas_combination.COMBINATIONS.update(before)

        self.addCleanup(restore)
        gas_combination.COMBINATIONS.clear()
        gas_combination.register(
            "a_probe", label="探针A",
            reactants=(("HCl(g)", 1.0), ("NH3(g)", 1.0)),
            gas_products=(("X(g)", 1.0),), rate_molar_per_s=1.0e10,
            min_temp_c=0.0)
        gas_combination.register(
            "b_probe", label="探针B",
            reactants=(("HCl(g)", 1.0), ("H2(g)", 1.0)),
            gas_products=(("Y(g)", 1.0),), rate_molar_per_s=1.0e10,
            min_temp_c=0.0)
        mix = {"HCl(g)": 1.0e-8, "NH3(g)": 1.0e-6, "H2(g)": 1.0e-6}
        full = gas_combination.step_cell(mix, 0.512, 25.0, 1.0)
        self.assertEqual([item.key for item in full], ["a_probe"])
        self.assertAlmostEqual(dict(full[0].consumed)["HCl(g)"], 1.0e-8,
                               places=15)
        split = gas_combination.step_cell(mix, 0.512, 25.0, 0.1)
        self.assertEqual([item.key for item in split], ["a_probe", "b_probe"])
        spent = sum(dict(item.consumed)["HCl(g)"] for item in split)
        self.assertLessEqual(spent, 1.0e-8)
        self.assertGreater(spent, 0.0)

    def test_heat_is_exothermic_and_matches_hess(self):
        h2_cl2 = gas_combination.COMBINATIONS["h2_cl2"]
        nh3_hcl = gas_combination.COMBINATIONS["nh3_hcl"]
        self.assertGreater(h2_cl2.heat_j_per_mol, 0.0)
        self.assertGreater(nh3_hcl.heat_j_per_mol, 0.0)
        # 2×ΔHf(HCl,g) = 2×92.31 kJ/mol
        self.assertAlmostEqual(h2_cl2.heat_j_per_mol, 2 * 92310.0, delta=200.0)
        # ΔHf(NH4Cl) − ΔHf(NH3) − ΔHf(HCl) = 176.4 − 45.9 − 92.31 kJ/mol
        self.assertAlmostEqual(
            nh3_hcl.heat_j_per_mol, (176400.0 - 45900.0 - 92310.0), delta=200.0)

    def test_step_reports_heat_as_extent_times_molar_heat(self):
        spec = gas_combination.COMBINATIONS["nh3_hcl"]
        res = gas_combination.step_cell(
            {"NH3(g)": 1.0e-9, "HCl(g)": 1.0e-9}, 0.512, 25.0, 0.1)[0]
        self.assertAlmostEqual(
            res.heat_j, res.extent_mol * spec.heat_j_per_mol, places=15)

    def test_smoke_channels_lists_only_smoky_ones(self):
        self.assertEqual(gas_combination.smoke_channels(), ("nh3_hcl",))

    def test_may_react_skips_air_only_cells(self):
        self.assertFalse(gas_combination.may_react({"O2(g)": 1.0, "N2(g)": 4.0}))
        self.assertTrue(gas_combination.may_react({"NH3(g)": 1.0e-12}))

    def test_register_overrides_existing_key(self):
        before = gas_combination.COMBINATIONS["h2_cl2"]
        self.addCleanup(
            lambda: gas_combination.COMBINATIONS.__setitem__("h2_cl2", before))
        gas_combination.register("h2_cl2", label="覆盖",
                                 reactants=(("H2(g)", 1.0), ("Cl2(g)", 1.0)),
                                 gas_products=(("HCl(g)", 2.0),),
                                 heat_j_per_mol=1.0, rate_molar_per_s=1.0,
                                 min_temp_c=0.0)
        self.assertEqual(gas_combination.COMBINATIONS["h2_cl2"].label, "覆盖")

    def test_channel_species_are_registered_substances(self):
        # 组分名写错不会报错，只会让通道永远跑不到——这条测试就是拦这个的
        names = set(substances.all_gas_component_names())
        for key, spec in gas_combination.COMBINATIONS.items():
            for name, _coeff in spec.reactants + spec.gas_products:
                self.assertIn(name, names, f"{key} 的气体组分 {name} 没登记")
            for name, _coeff in spec.smoke_products:
                self.assertIsNotNone(
                    substances.solid_substance_for_phase(name),
                    f"{key} 的烟粒 {name} 在库里没有对应固相")


class TestCoupledGasCombinations(unittest.TestCase):
    """耦合层接线：扣哪本账、烟粒去哪、热量进不进温度场。"""

    def _make_sim(self):
        from coupled_simulation import CoupledSimulation
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        sim.comp_names = ["H", "O", "N", "Cl", "Charge"]
        sim.n_comps = 5
        return sim

    def test_heat_array_matches_grid_and_starts_at_zero(self):
        sim = self._make_sim()
        self.assertEqual(sim._gas_combination_heat_w.shape,
                         (sim.chem_field.n_cells,))
        stats = sim._step_gas_combinations(0.1)
        self.assertEqual(stats["gas_combination_mol"], 0.0)
        self.assertEqual(stats["gas_combination_cells"], 0)
        self.assertEqual(float(np.sum(sim._gas_combination_heat_w)), 0.0)

    def test_white_smoke_needs_no_ignition(self):
        sim = self._make_sim()
        sim.gas_film.add(0, "NH3(g)", 1.0e-8)
        sim.gas_film.add(0, "HCl(g)", 1.0e-8)
        stats = sim._step_gas_combinations(1.0)
        self.assertGreater(stats["smoke_extent_mol"], 0.0)
        self.assertAlmostEqual(stats["gas_combination_channels"]["nh3_hcl"],
                               stats["smoke_extent_mol"], places=15)
        # k 比扩散快得多：一秒这个尺度上，同一格里的两路气体直接见底
        self.assertEqual(sim.gas_film.moles_of(0, "HCl(g)"), 0.0)
        self.assertEqual(sim.gas_film.moles_of(0, "NH3(g)"), 0.0)
        # 烟粒落成库内固相（Salammoniac 会接着溶解），不是只挂个计数
        self.assertAlmostEqual(
            sim._solid_phase_moles[0]["Salammoniac"], 1.0e-8, places=12)
        self.assertGreater(stats["gas_combination_heat_w"], 0.0)
        self.assertAlmostEqual(
            float(sim._gas_combination_heat_w[0]),
            1.0e-8 * gas_combination.COMBINATIONS["nh3_hcl"].heat_j_per_mol,
            places=12)

    def test_smoke_band_lags_behind_diffusion(self):
        # 一个真实帧长只吃掉一小份：烟带因此跟着扩散前沿走，
        # 而不是两路气体一照面就瞬间清空（那会把烟压成一条零厚度的线）。
        sim = self._make_sim()
        sim.gas_film.add(0, "NH3(g)", 1.0e-8)
        sim.gas_film.add(0, "HCl(g)", 1.0e-8)
        stats = sim._step_gas_combinations(0.03)
        fraction = float(stats["smoke_extent_mol"]) / 1.0e-8
        self.assertGreater(fraction, 0.0)
        self.assertLess(fraction, 0.2)

    def test_one_sided_gas_reacts_with_nothing(self):
        sim = self._make_sim()
        sim.gas_film.add(0, "NH3(g)", 1.0e-8)
        stats = sim._step_gas_combinations(0.1)
        self.assertEqual(stats["gas_combination_mol"], 0.0)
        self.assertAlmostEqual(sim.gas_film.moles_of(0, "NH3(g)"), 1.0e-8,
                               places=15)

    def test_h2_burns_in_cl2_only_above_its_gate(self):
        sim = self._make_sim()
        sim.gas_film.add(0, "H2(g)", 2.0e-6)
        sim.gas_film.add(0, "Cl2(g)", 2.0e-6)
        cold = sim._step_gas_combinations(0.1)          # 默认 25 ℃
        self.assertEqual(cold["gas_combination_mol"], 0.0)
        self.assertAlmostEqual(sim.gas_film.moles_of(0, "Cl2(g)"), 2.0e-6,
                               places=15)
        sim.thermal.cell_temp[0] = 300.0
        hot = sim._step_gas_combinations(0.1)
        self.assertGreater(hot["gas_combination_mol"], 0.0)
        # 氯守恒：进来的 Cl 原子 = 剩下的 Cl2×2 + 生成的 HCl
        made = sim.gas_film.moles_of(0, "HCl(g)")
        left = sim.gas_film.moles_of(0, "Cl2(g)")
        self.assertAlmostEqual(2.0 * left + made, 4.0e-6, places=15)
        self.assertAlmostEqual(
            made, 2.0 * (2.0e-6 - left), places=15)   # 系数 1:1:2
        self.assertGreater(float(sim._gas_combination_heat_w[0]), 0.0)

    def test_smoke_falls_into_the_cell_where_the_gases_meet(self):
        # 只有 1 格里两路都到齐，别格只有氨——烟只在该格出现，不会满网格撒
        sim = self._make_sim()
        n_cells = sim.chem_field.n_cells
        for cell in range(n_cells):
            sim.gas_film.add(cell, "NH3(g)", 1.0e-8)
        sim.gas_film.add(2, "HCl(g)", 1.0e-8)
        stats = sim._step_gas_combinations(1.0)
        self.assertEqual(stats["gas_combination_cells"], 1)
        self.assertEqual(stats["gas_combination_mol"], stats["smoke_extent_mol"])
        for cell in range(n_cells):
            amount = float(sim._solid_phase_moles[cell].get("Salammoniac", 0.0))
            self.assertEqual(amount, 1.0e-8 if cell == 2 else 0.0)

    def test_take_cell_gas_deducts_film_then_bubbles(self):
        sim = self._make_sim()
        sim.gas_film.add(0, "Cl2(g)", 1.0e-6)
        sim._gas_comp_moles[0]["Cl2(g)"] = 3.0e-6
        taken = sim._take_cell_gas(0, "Cl2(g)", 5.0e-6)
        self.assertAlmostEqual(taken, 4.0e-6, places=15)
        self.assertEqual(sim.gas_film.moles_of(0, "Cl2(g)"), 0.0)
        # 扣干净就删键：留着 0.0 会让 may_react 白扫一遍
        self.assertNotIn("Cl2(g)", sim._gas_comp_moles[0])
        self.assertEqual(sim._take_cell_gas(0, "Cl2(g)", 1.0e-6), 0.0)

    def test_take_cell_gas_leaves_the_remainder(self):
        sim = self._make_sim()
        sim.gas_film.add(0, "HCl(g)", 2.0e-6)
        self.assertAlmostEqual(sim._take_cell_gas(0, "HCl(g)", 5.0e-7), 5.0e-7,
                               places=15)
        self.assertAlmostEqual(sim.gas_film.moles_of(0, "HCl(g)"), 1.5e-6,
                               places=15)

    def test_heat_reaches_the_temperature_field(self):
        # step() 把这份数组并进 heat_source_w；这里验它确实被并进而不是各算各的
        sim = self._make_sim()
        sim.gas_film.add(0, "NH3(g)", 1.0e-8)
        sim.gas_film.add(0, "HCl(g)", 1.0e-8)
        sim._step_gas_combinations(0.1)
        combined = (
            np.asarray(sim._combustion_heat_w, dtype=np.float64)
            + sim._oxidizer_heat_w
            + sim._decomposition_heat_w
            + sim._h2o2_heat_w
            + sim._gas_combination_heat_w)
        self.assertGreater(float(combined[0]), 0.0)
        self.assertAlmostEqual(float(combined[0]),
                               float(sim._gas_combination_heat_w[0]), places=15)


if __name__ == "__main__":
    unittest.main()
