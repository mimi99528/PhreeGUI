# -*- coding: utf-8 -*-
"""`CoupledSimulation.reset_state()` 的单元测试（docs/REVIEW_FIX_DESIGN §3.2-B / §3.4）。

两类用例，各自拦不同的错：

1. 记账类（MagicMock rm，快）：重置必须清干净的字段、必须保留的东西、
   以及"清相只能靠空块、不能用 -1"这条 rm 调用契约。
2. 真机类（`@pytest.mark.slow`，真 PhreeqcRM）：SelectedOutput 里固相列与
   气相列**读回精确 0**。这条才是"重置真的清掉了"的证据 —— 记账全对但
   机制选错（例如又改回 `[-1]*n`）时，第 1 类用例照样全绿。

   机制本身的来源是 2026-12-04 的独立探针 `_scratch_reset_probe.py`
   （`[-1]` 分配与 `SetGasCompMoles` 写零都清不动气相，只有"指向空块"可以）。
"""

import unittest
from unittest.mock import MagicMock

import pytest
import numpy as np

from coupled_simulation import (
    CoupledSimulation,
    _EMPTY_EQ_BLOCK_INDEX,
    _EMPTY_GAS_BLOCK_INDEX,
)

CHEM_GRID_DIM = 2
N_CELLS = CHEM_GRID_DIM ** 3
COMPS = ["H", "O", "Charge"]
# 中性水组分表里的实测值（mol/L），只用来让 mock 的返回长度与布局正确
NEUTRAL = [110.68, 55.34, 0.0]


def _stub_rm(n_cells=N_CELLS, comp_names=COMPS):
    """最小可用的 PhreeqcRM 替身：所有调用返回 0，浓度按 component-major 回真值。"""
    rm = MagicMock()
    rm.RunString.return_value = 0
    rm.RunCells.return_value = 0
    rm.SetConcentrations.return_value = 0
    rm.InitialEquilibriumPhases2Module.return_value = 0
    rm.InitialGasPhases2Module.return_value = 0
    values = np.asarray(NEUTRAL[:len(comp_names)], dtype=np.float64)
    rm.GetConcentrations.return_value = np.repeat(values, n_cells).tolist()
    # phreeqc_config.mark_rm_mapped 写的就是这个自记属性
    rm._phreeqcrm_mapped_by = "test_stub"
    return rm


def _sim_with_stub_rm():
    rm = _stub_rm()
    sim = CoupledSimulation(phreeqc_rm=rm, chem_grid_dim=CHEM_GRID_DIM)
    sim.rm = rm
    sim.n_comps = len(COMPS)
    sim.comp_names = list(COMPS)
    sim._initial_equilibrium_conc = np.tile(
        np.asarray(NEUTRAL, dtype=np.float64), (N_CELLS, 1))
    sim.pure_water_cells = np.ones(N_CELLS, dtype=bool)
    return sim, rm


def _stuff_state(sim):
    """把上一次投放会留下的状态全部填上，重置后逐项检查是否被清掉。"""
    for cell in range(N_CELLS):
        sim._solid_phase_moles[cell]["Sylvite"] = 1.5
        sim._gas_comp_moles[cell]["N2(g)"] = 2.0e-4
        sim._residue_moles[cell]["C"] = 0.25
        sim._pending_solution_moles[cell]["K"] = 0.1
    sim._solid_kinetics[1]["Sylvite"] = object()      # 类型不重要，只查是否被清
    sim._pending_phase_cells.add(1)
    sim._pending_gas_cells.add(2)
    sim._gas_kinetic_cells.add(3)
    sim._equilibrium_phase_assignment[:] = 12345
    sim._gas_phase_assignment[:] = 6789
    sim._gas_transfer_area[:] = 0.7
    sim._phase_molar_mass_g["Sylvite"] = 74.55
    sim._fire_burning_keys[1] = {"Sylvite"}
    sim._water_activity_by_cell[:] = 0.4
    sim._last_vapor_moles[:] = 3.0
    sim._oxidizer_o2_used_mol = 0.9
    for name in ("_combustion_heat_w", "_oxidizer_heat_w",
                 "_gas_combination_heat_w", "_decomposition_heat_w",
                 "_h2o2_heat_w", "_sublimation_heat_w"):
        getattr(sim, name).fill(11.0)
    sim._last_phase_transition_stats["sublimed_mol"] = 0.3
    sim._frame_observations["smoke"] = "白烟"
    sim._particle_solutions = np.zeros((8, len(COMPS)))
    sim._particle_solution_ready = np.zeros(8, dtype=bool)
    sim._particle_cell_ids = np.zeros(8, dtype=np.int32)
    sim._row_ids = np.arange(8)
    sim._fluid_type_by_id = np.zeros(8, dtype=np.int32)
    sim._liquid_fuel_fraction = np.ones(8)
    sim._chem_mapped_mask = np.ones(N_CELLS, dtype=bool)
    sim._chem_mapped_frame = 17
    sim._chem_step_executed = True
    sim.chem_field.assign_particle(0, 0)
    sim.chem_field.reaction_dt = 1.25
    sim.frame_count = 42
    sim.accumulated_chem_dt = 0.5
    sim._physics_time_since_chem = 0.25
    sim.gas_film.species_moles[0]["O2(g)"] = 1.0e-3
    sim._gas_film_seeded = True
    sim.failure_reason = "上一次的不收敛"


class TestResetClearsState(unittest.TestCase):
    """§3.2-B 清单：该清的必须清干净。"""

    def test_inventories_and_kinetics_cleared_per_cell(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        for cell in range(N_CELLS):
            self.assertEqual(sim._solid_phase_moles[cell], {}, f"单元 {cell} 固相库存没清")
            self.assertEqual(sim._gas_comp_moles[cell], {}, f"单元 {cell} 气相库存没清")
            self.assertEqual(sim._solid_kinetics[cell], {})
            self.assertEqual(sim._residue_moles[cell], {})
            self.assertEqual(sim._pending_solution_moles[cell], {})
        self.assertEqual(sim._pending_phase_cells, set())
        self.assertEqual(sim._pending_gas_cells, set())
        self.assertEqual(sim._gas_kinetic_cells, set())
        self.assertEqual(sim._phase_molar_mass_g, {})
        self.assertEqual(sim._fire_burning_keys, {})

    def test_phase_assignment_arrays_back_to_minus_one(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        self.assertTrue((sim._equilibrium_phase_assignment == -1).all())
        self.assertTrue((sim._gas_phase_assignment == -1).all())

    def test_clock_frame_and_chem_bookkeeping_reset(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        self.assertEqual(sim.frame_count, 0)
        self.assertEqual(sim.accumulated_chem_dt, 0.0)
        self.assertEqual(sim._physics_time_since_chem, 0.0)
        self.assertEqual(sim.chem_field.reaction_dt, 0.0)
        self.assertEqual(sim.chem_field.cell_counts.sum(), 0)
        self.assertIsNone(sim._chem_mapped_mask)
        self.assertEqual(sim._chem_mapped_frame, -1)
        self.assertFalse(sim._chem_step_executed)
        self.assertIsNone(sim.failure_reason)

    def test_particle_state_released_not_zeroed(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        # 置 None 而不是清零：粒子已经没了，留着旧行等于把上一次的浓度当真相
        for name in ("_particle_solutions", "_particle_solution_ready",
                     "_particle_cell_ids", "_row_ids",
                     "_fluid_type_by_id", "_liquid_fuel_fraction"):
            self.assertIsNone(getattr(sim, name), f"{name} 没有释放")

    def test_heat_arrays_and_observations_zeroed(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        for name in ("_combustion_heat_w", "_oxidizer_heat_w",
                     "_gas_combination_heat_w", "_decomposition_heat_w",
                     "_h2o2_heat_w", "_sublimation_heat_w", "_last_vapor_moles"):
            arr = getattr(sim, name)
            self.assertTrue(np.all(arr == 0.0), f"{name} 没归零")
        self.assertEqual(sim._oxidizer_o2_used_mol, 0.0)
        self.assertTrue(np.all(sim._water_activity_by_cell == 1.0))
        self.assertEqual(sim._frame_observations, {})
        self.assertTrue(all(v == 0.0 for v in sim._last_phase_transition_stats.values()),
                        "相变统计没重置：%s" % sim._last_phase_transition_stats)
        self.assertTrue(np.all(sim._gas_transfer_area == 0.0))

    def test_thermal_vessel_fire_reset_and_pressure_follows_vessel(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        for model in (sim.thermal, sim.vessel, sim.fire):
            model.reset = MagicMock(wraps=None)
        sim.reset_state()
        for model in (sim.thermal, sim.vessel, sim.fire):
            model.reset.assert_called_once_with()
        # 顶空压力必须跟着 vessel.reset() 之后的值，不能停在旧读数上
        self.assertEqual(sim.headspace_pressure_bar, sim.vessel.last_pressure_bar)

    def test_gas_film_cleared_and_oseeding_rearmed(self):
        sim, _rm = _sim_with_stub_rm()
        _stuff_state(sim)
        sim.reset_state()
        for cell in range(N_CELLS):
            self.assertEqual(sim.gas_film.species_moles[cell], {})
        self.assertFalse(sim._gas_film_seeded)


class TestResetKeepsRmIdentity(unittest.TestCase):
    """必须保留的东西（决策 D7 + rm 块号只增不减）。"""

    def test_components_registrations_and_block_counters_survive(self):
        sim, _rm = _sim_with_stub_rm()
        sim._registered_substances.add(("solid", "sylvite"))
        sim._next_solid_block = 77
        sim._next_gas_block = 88
        sim.reset_state()
        self.assertEqual(sim.comp_names, COMPS)
        self.assertEqual(sim.n_comps, len(COMPS))
        self.assertEqual(sim._registered_substances, {("solid", "sylvite")})
        # 回退号段会撞上 rm 里已定义的历史块，所以计数器只能保持单调
        self.assertEqual(sim._next_solid_block, 77)
        self.assertEqual(sim._next_gas_block, 88)

    def test_rm_instance_is_reused_not_rebuilt(self):
        sim, rm = _sim_with_stub_rm()
        sim.reset_state()
        self.assertIs(sim.rm, rm)
        self.assertEqual(rm.CloseFiles.call_count, 0)

    def test_domain_and_thermal_geometry_unchanged(self):
        sim, _rm = _sim_with_stub_rm()
        domain_min = sim.domain_min.copy()
        domain_max = sim.domain_max.copy()
        sim.reset_state()
        self.assertTrue(np.array_equal(sim.domain_min, domain_min))
        self.assertTrue(np.array_equal(sim.domain_max, domain_max))


class TestPhreeqcClearingContract(unittest.TestCase):
    """rm 调用契约：清相只能靠空块。改回 `[-1]*n` 必须由这里拦住。"""

    def test_empty_blocks_are_defined_on_every_reset(self):
        sim, rm = _sim_with_stub_rm()
        sim.reset_state()
        sim.reset_state()          # 用户连按两次重置
        defined = [c.args[3] for c in rm.RunString.call_args_list]
        for text in defined:
            self.assertIn("EQUILIBRIUM_PHASES %d" % _EMPTY_EQ_BLOCK_INDEX, text)
            self.assertIn("GAS_PHASE %d" % _EMPTY_GAS_BLOCK_INDEX, text)
        self.assertGreaterEqual(len(defined), 2,
                                "空块必须每次重置都重发（探针实测同号重复定义被接受）")

    def test_gas_cleared_with_empty_block_not_minus_one(self):
        sim, rm = _sim_with_stub_rm()
        sim.reset_state()
        gas_arg = rm.InitialGasPhases2Module.call_args.args[0]
        self.assertEqual(list(gas_arg), [_EMPTY_GAS_BLOCK_INDEX] * N_CELLS,
                         "InitialGasPhases2Module([-1]*n) 实测清不动气相")
        eq_arg = rm.InitialEquilibriumPhases2Module.call_args.args[0]
        self.assertEqual(list(eq_arg), [_EMPTY_EQ_BLOCK_INDEX] * N_CELLS)

    def test_mapping_restored_to_full_before_clearing(self):
        sim, rm = _sim_with_stub_rm()
        # 上一步化学留下的稀疏映射：只有单元 1 参与
        sim._chem_mapped_mask = np.zeros(N_CELLS, dtype=bool)
        sim._chem_mapped_mask[1] = True
        sim.reset_state()
        mapping = rm.CreateMapping.call_args.args[0]
        self.assertEqual(list(mapping), list(range(N_CELLS)),
                         "被置 -1 的单元收不到 Initial*2Module，重置必须先恢复全映射")
        # 下发顺序：CreateMapping 必须在两个 Initial*2Module 之前
        order = [c[0] for c in rm.mock_calls]
        self.assertLess(
            next(i for i, name in enumerate(order) if "CreateMapping" in name),
            next(i for i, name in enumerate(order)
                 if "InitialGasPhases2Module" in name))

    def test_phreeqc_rejection_is_a_hard_failure(self):
        for failing, label in (("RunString", "空块定义"),
                               ("InitialEquilibriumPhases2Module", "清固相"),
                               ("InitialGasPhases2Module", "清气相")):
            sim, rm = _sim_with_stub_rm()
            getattr(rm, failing).return_value = 7
            with self.assertRaises(RuntimeError) as ctx:
                sim.reset_state()
            self.assertIn("status=7", str(ctx.exception),
                          "%s 失败必须硬失败（决策 D4）" % label)

    def test_reset_without_rm_hard_fails(self):
        sim, _rm = _sim_with_stub_rm()
        sim.rm = None
        with self.assertRaises(RuntimeError):
            sim.reset_state()


def _phreeqc_available():
    try:
        import phreeqc_config                                    # noqa: F401
        from phreeqcrm import PhreeqcRM                          # noqa: F401
    except Exception:
        return False
    return bool(phreeqc_config.find_phreeqc_database())


def _selected_output_cells(rm):
    """(headings, (n_cells, n_cols) float64)。

    SelectedOutput 返回的 1-D 数组是**列主序**（实测），必须
    reshape((n_cols, n_rows)).T 才是 (单元, 列)。
    """
    headings = [str(h) for h in rm.GetSelectedOutputHeadings()]
    n_rows = int(rm.GetSelectedOutputRowCount())
    n_cols = int(rm.GetSelectedOutputColumnCount())
    raw = np.asarray(rm.GetSelectedOutput(), dtype=np.float64)
    return headings, raw.reshape((n_cols, n_rows)).T


@pytest.mark.slow
@unittest.skipUnless(_phreeqc_available(), "PhreeqcRM 或数据库不可用")
class TestRealRmReset(unittest.TestCase):
    """真机：SelectedOutput 读回精确 0 —— 这才是"清掉了"的证据。

    标 slow 的原因：真 PhreeqcRM + 真合并数据库，单例守卫决定了同一进程里
    这一组用例只能有一个存活 rm（setUp/tearDown 负责释放）。
    """

    @classmethod
    def setUpClass(cls):
        import phreeqc_config
        cls.rm = phreeqc_config.create_fully_initialized_phreeqcrm(1, 1, 1)

    @classmethod
    def tearDownClass(cls):
        # 单例登记用的是 weakref，丢掉最后一个引用即释放名额（phreeqc_config:92）
        cls.rm.CloseFiles()
        cls.rm = None

    def setUp(self):
        import reaction_kinetics as kinetics
        from substances import all_gas_component_names
        block_path = [
            name for name in sorted(all_gas_component_names())
            if name not in kinetics.GAS_KINETIC_COMPONENTS]
        if not block_path:
            self.skipTest("物质库里没有走 GAS_PHASE 平衡的气体组分")
        self.gas_name = block_path[0]

    def _cell_row(self):
        headings, table = _selected_output_cells(self.rm)
        idx = {name: i for i, name in enumerate(headings)}
        return table[0], idx

    def test_reset_zeroes_gas_and_legacy_solid_inventories(self):
        sim = CoupledSimulation(
            phreeqc_rm=self.rm, chem_grid_dim=1,
            domain_min=np.array([0.0, 0.0, 0.0]),
            domain_max=np.array([1.0, 1.0, 1.0]))
        sim.initialize()
        startup = sim._initial_equilibrium_conc.copy()
        startup_names = list(sim.comp_names)
        gas_col = "g_" + self.gas_name

        # 判据是"含单元里有粒子"（_significant_cells_mask），所以要先占一格
        sim.chem_field.assign_particle(7, 0)
        sim.place_gas({0: {self.gas_name: 1.0e-3}})
        # 旧式固相库存：先正常投放（顺带把 Sylvite 的 K/Cl 注册成组分），
        # 再抽走动力学条目 —— 落沙搬移之后的库存就是这个形状。
        sim.place_solid("Sylvite", {0: 20.0})
        sim._solid_kinetics[0].pop("Sylvite", None)
        sim._pending_phase_cells.add(0)

        sim._run_chemical_step(sim._initial_equilibrium_conc.copy(), 0.05)
        row, idx = self._cell_row()
        self.assertIn(gas_col, idx, "SELECTED_OUTPUT 里没有 %s 列" % gas_col)
        self.assertIn("Sylvite", idx)
        before_gas, before_solid = float(row[idx[gas_col]]), float(row[idx["Sylvite"]])
        self.assertGreater(before_gas, 0.0, "投放后气相没建起来，判据无意义")
        self.assertGreater(before_solid, 0.0, "投放后固相库存没建起来，判据无意义")

        sim.reset_state()

        # 重置自己会在全映射下跑一次 RunCells，所以这里读到的就是 rm 的当前状态
        row, idx = self._cell_row()
        self.assertEqual(float(row[idx[gas_col]]), 0.0,
                         "重置后 %s 仍为 %.4e mol（清空气相只有'指向空块'这条路）"
                         % (gas_col, float(row[idx[gas_col]])))
        self.assertEqual(float(row[idx["Sylvite"]]), 0.0,
                         "重置后 Sylvite 库存仍为 %.4e mol" % float(row[idx["Sylvite"]]))
        self.assertEqual(sim._solid_phase_moles[0], {})
        self.assertEqual(sim._gas_comp_moles[0], {})

        # 背景必须回到中性水。判据按组分性质分三档（2026-12-04 实测，
        # _scratch_reset_charge.py：启动 Charge=-2.2056e-22，第一次重置后
        # -2.6689e-16，第二次重置后 2.2086e-22；H/O 与启动逐位相同）：
        #   · H/O —— 相对偏差 <1e-3（水相会被 PHREEQC 重新配平，允许可忽略漂移）
        #   · Charge —— 绝对值 <1e-9。它是电中性残差而不是组分，随组分表
        #     在 1e-22~1e-16 之间跳，按相对判会报 1e-3 量级的假失败
        #   · 其余溶质组分 —— 精确 0
        # 组分表按 D7 只增不减（投放 CO2/Sylvite 多出 C/Cl/K），所以按名字对齐，
        # 不能比 shape；启动时不存在的新组分基线就是 0。
        now = sim._initial_equilibrium_conc
        base_col = {name: i for i, name in enumerate(startup_names)}
        for col, name in enumerate(sim.comp_names):
            base = (startup[:, base_col[name]] if name in base_col
                    else np.zeros(now.shape[0], dtype=np.float64))
            delta = float(np.max(np.abs(now[:, col] - base)))
            scale = float(np.max(np.abs(base)))
            if name == "Charge":
                self.assertLess(float(np.max(np.abs(now[:, col]))), 1.0e-9,
                                "重置后电荷残差 %.3e 未回到中性水"
                                % float(np.max(np.abs(now[:, col]))))
            elif scale == 0.0:
                self.assertEqual(delta, 0.0, "重置后组分 %s 残留 %.3e" % (name, delta))
            else:
                self.assertLess(delta / scale, 1e-3,
                                "重置后水量 %s 相对偏差 %.3e" % (name, delta / scale))

        # 复用：重置后必须还能重新投放并继续算（rm 不是一次性的）
        sim.chem_field.assign_particle(8, 0)
        sim.place_gas({0: {self.gas_name: 1.0e-3}})
        sim._run_chemical_step(sim._initial_equilibrium_conc.copy(), 0.05)
        row, idx = self._cell_row()
        self.assertGreater(float(row[idx[gas_col]]), 0.0,
                           "重置后重新投放的气体没建起来，rm 已被用废")
        sim.rm = None


if __name__ == "__main__":
    unittest.main()
