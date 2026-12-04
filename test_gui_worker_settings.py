"""GUI 热学/容器/燃烧控件与失败提示的回归测试。

不初始化 PHREEQC、不启动 worker 线程、不创建 3D 网格：
只验证 worker 设置槽的参数转发与校验、主窗口控件发出的请求，
以及"实验失败只提示一次"的停表逻辑。
"""

import math
import unittest
from types import SimpleNamespace

import numpy as np

try:
    from PySide6.QtWidgets import QApplication, QWidget
    import coupled_chemistry_physics_gui as gui
    _GUI_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - 仅在没有 GUI 依赖时跳过
    _GUI_IMPORT_ERROR = exc


class _StubMesh:
    """投放请求只做边界裁剪和查容量要用 mesh，不需要真物理引擎。"""

    def __init__(self):
        self.boundary_min = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        self.boundary_max = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self.current_particle_num = 0

    def capacity(self):
        return 10000


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestWorkerThermalControls(unittest.TestCase):
    """worker 侧设置槽：转发到 CoupledSimulation，非法输入不改状态。"""

    def _make(self):
        from coupled_simulation import CoupledSimulation
        worker = gui.SimulationWorker()
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        worker.coupled_sim = sim
        return worker, sim

    def test_heater_forwarded_and_validated(self):
        worker, sim = self._make()
        worker.set_heater(500.0, 0.5, True)
        self.assertAlmostEqual(sim.thermal.heater_power_w, 500.0)
        self.assertGreater(int(sim.thermal.heater_mask.sum()), 0)
        worker.set_heater(-5.0, 0.5, True)  # 非法功率被拒
        self.assertAlmostEqual(worker.heater_power_w, 500.0)
        self.assertAlmostEqual(sim.thermal.heater_power_w, 500.0)
        worker.set_heater(0.0, 0.5, False)
        self.assertEqual(sim.thermal.heater_power_w, 0.0)

    def test_vessel_switch_and_validation(self):
        worker, sim = self._make()
        self.assertTrue(sim.vessel.is_open)
        worker.set_vessel("closed", "autoclave")
        self.assertFalse(sim.vessel.is_open)
        self.assertEqual(sim.vessel.pressure_limit_bar, 20.0)
        worker.set_vessel("weird", "glass_jar")  # 非法模式被拒
        self.assertEqual(worker.vessel_mode, "closed")
        self.assertEqual(sim.vessel.pressure_limit_bar, 20.0)
        worker.set_vessel("closed", "no_such_preset")  # 未知预设被拒
        self.assertEqual(worker.vessel_preset, "autoclave")

    def test_combustion_threshold(self):
        worker, sim = self._make()
        worker.set_combustion(False, 320.0)
        self.assertFalse(sim.combustion.enabled)
        self.assertAlmostEqual(sim.combustion.ignition_threshold_c, 320.0)
        worker.set_combustion(True, 0.0)  # 非法阈值被拒
        self.assertAlmostEqual(worker.ignition_threshold_c, 320.0)
        self.assertFalse(sim.combustion.enabled)

    def test_apply_settings_on_new_simulation(self):
        worker, _sim = self._make()
        worker.set_heater(750.0, 0.25, True)
        worker.set_vessel("closed", "plastic_bottle")
        worker.set_combustion(True, 275.0)
        from coupled_simulation import CoupledSimulation
        fresh = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        worker.coupled_sim = fresh
        worker._apply_chem_settings()
        self.assertAlmostEqual(fresh.thermal.heater_power_w, 750.0)
        self.assertEqual(fresh.vessel.mode, "closed")
        self.assertEqual(fresh.vessel.pressure_limit_bar, 4.0)
        self.assertAlmostEqual(fresh.combustion.ignition_threshold_c, 275.0)

    def test_failure_reported_once(self):
        worker = gui.SimulationWorker()
        reasons = []
        worker.experiment_failed.connect(reasons.append)
        stats = {
            "experiment_failed": True,
            "failure_reason": "烧杯碎裂：爆燃",
        }
        self.assertTrue(worker._report_failure_if_needed(stats))
        self.assertTrue(worker._failure_reported)
        self.assertEqual(reasons, ["烧杯碎裂：爆燃"])
        # 同一失败状态不再重复提示（否则每帧弹一次窗）。
        self.assertFalse(worker._report_failure_if_needed(stats))
        self.assertEqual(len(reasons), 1)
        # 非失败帧不提示；重新开始后允许再次提示。
        worker._failure_reported = False
        self.assertFalse(worker._report_failure_if_needed(
            {"experiment_failed": False}))


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestWorkerFireControls(unittest.TestCase):
    """火焰蔓延面板 → worker → CoupledSimulation.fire 的转发、校验与补发。"""

    def _make(self):
        from coupled_simulation import CoupledSimulation
        worker = gui.SimulationWorker()
        sim = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        worker.coupled_sim = sim
        return worker, sim

    def _state(self, worker, sim):
        return (sim.fire.enabled, sim.fire.spread_speed_m_s,
                sim.fire.reach_m, sim.fire.spark_radius_m,
                worker.fire_enabled, worker.fire_spread_mm_s,
                worker.fire_reach_mm, worker.fire_spark_mm)

    def test_fire_parameters_forwarded_in_metres(self):
        worker, sim = self._make()
        worker.set_fire(True, 15.0, 20.0, 40.0)
        # 界面用 mm/s 与 mm，模型内部一律米：换算只在 coupled_sim.set_fire 做一次
        self.assertTrue(sim.fire.enabled)
        self.assertAlmostEqual(sim.fire.spread_speed_m_s, 0.015)
        self.assertAlmostEqual(sim.fire.reach_m, 0.020)
        self.assertAlmostEqual(sim.fire.spark_radius_m, 0.040)
        # worker 自己留一份 mm 口径，新建仿真时按原样补发
        self.assertAlmostEqual(worker.fire_spread_mm_s, 15.0)
        self.assertAlmostEqual(worker.fire_reach_mm, 20.0)
        self.assertAlmostEqual(worker.fire_spark_mm, 40.0)

    def test_invalid_fire_values_rejected(self):
        worker, sim = self._make()
        worker.set_fire(True, 15.0, 20.0, 40.0)
        snapshot = self._state(worker, sim)
        # 负延烧速度 / NaN / 半径为 0 都会让火焰前沿算不出速率，整条拒收
        for args in ((True, -1.0, 20.0, 40.0),
                     (True, float("nan"), 20.0, 40.0),
                     (True, 15.0, 0.0, 40.0),
                     (True, 15.0, 20.0, 0.0),
                     (True, "fast", 20.0, 40.0)):
            self.assertEqual(self._state(worker, sim), snapshot)
            worker.set_fire(*args)
            self.assertEqual(self._state(worker, sim), snapshot,
                             f"{args} 应被拒收")

    def test_zero_spread_and_disable_are_legal(self):
        worker, sim = self._make()
        worker.set_fire(True, 15.0, 20.0, 40.0)
        # 延烧速度 0 有意义：火只烧当场点到的那些，不再往外蔓延
        worker.set_fire(True, 0.0, 20.0, 40.0)
        self.assertEqual(sim.fire.spread_speed_m_s, 0.0)
        self.assertTrue(sim.fire.enabled)
        worker.set_fire(False, 15.0, 20.0, 40.0)
        self.assertFalse(sim.fire.enabled)
        self.assertTrue(worker.fire_enabled is False)

    def test_fire_settings_reapplied_to_new_simulation(self):
        worker, _sim = self._make()
        worker.set_fire(True, 33.0, 9.0, 25.0)
        from coupled_simulation import CoupledSimulation
        fresh = CoupledSimulation(phreeqc_rm=None, chem_grid_dim=2)
        worker.coupled_sim = fresh
        worker._apply_chem_settings()
        self.assertTrue(fresh.fire.enabled)
        self.assertAlmostEqual(fresh.fire.spread_speed_m_s, 0.033)
        self.assertAlmostEqual(fresh.fire.reach_m, 0.009)
        self.assertAlmostEqual(fresh.fire.spark_radius_m, 0.025)

    def _spark_worker(self, report):
        """把 worker 搭到"能打火花"的最小状态：无引擎、无化学。"""
        worker, sim = self._make()
        sim._initialized = True
        worker.main_window = SimpleNamespace(mesh_system=_StubMesh())
        anchors = []

        def _spark_at(anchor, radius_mm=None):
            anchors.append(np.asarray(anchor, dtype=np.float64).copy())
            return report

        sim.spark_at = _spark_at
        # 工具物质不该往烧杯里加粒子，加粒子的入口一旦被调用就要报出来
        spawned = []
        worker.add_particles_request = lambda *args: spawned.append(args)
        worker._spawned = spawned
        messages = []
        worker.status_message.connect(messages.append)
        return worker, sim, anchors, messages

    def test_spark_tool_ignites_instead_of_adding_particles(self):
        worker, _sim, anchors, messages = self._spark_worker({
            "particles_ignited": 3, "cells_ignited": 1,
            "fuel_keys": ["ethanol_liq"], "spark_radius_mm": 30.0})
        worker.place_substance_request(np.array([0.0, 0.0, 0.0]), "spark", 1.0)
        self.assertEqual(len(anchors), 1, "火花必须落到点击处")
        self.assertEqual(worker._spawned, [], "点火不该投放任何粒子")
        self.assertEqual(len(messages), 1)
        self.assertIn("火花点燃 3 颗燃料粒子", messages[0])
        self.assertIn("1 个燃料单元", messages[0])
        self.assertIn("乙醇", messages[0])
        self.assertIn("半径 30 mm", messages[0])

    def test_spark_on_empty_beaker_says_so(self):
        worker, _sim, anchors, messages = self._spark_worker({
            "particles_ignited": 0, "cells_ignited": 0,
            "fuel_keys": [], "spark_radius_mm": 12.0})
        worker.place_substance_request(np.array([0.0, 0.0, 0.0]), "spark", 1.0)
        self.assertEqual(len(anchors), 1)
        self.assertEqual(worker._spawned, [])
        self.assertIn("火花落空", messages[0])
        self.assertIn("半径 12 mm", messages[0])


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestControlTab(unittest.TestCase):
    """主窗口控件：请求信号内容、状态标签与失败弹窗。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self):
        from unittest.mock import patch
        patches = [
            patch.object(gui.CoupledSimulationMainWindow,
                         "initialize_chemistry_system", lambda self: None),
            patch.object(gui.CoupledSimulationMainWindow,
                         "setup_simulation_thread", lambda self: None),
            patch.object(gui.CoupledSimulationMainWindow,
                         "create_right_panel", lambda self: QWidget()),
            patch.object(gui.CoupledSimulationMainWindow,
                         "create_substance_dock", lambda self: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        win = gui.CoupledSimulationMainWindow()
        self.addCleanup(win.deleteLater)
        return win

    def test_controls_emit_requests(self):
        win = self._make_window()
        calls = []
        win.worker_heater_requested.connect(
            lambda *a: calls.append(("heater",) + a))
        win.worker_vessel_requested.connect(
            lambda *a: calls.append(("vessel",) + a))
        win.worker_combustion_requested.connect(
            lambda *a: calls.append(("combustion",) + a))

        win.heater_check.setChecked(True)
        win.heater_power_spin.setValue(450.0)
        win.heater_region_combo.setCurrentIndex(2)  # 50%
        win.vessel_closed_check.setChecked(True)
        win.vessel_preset_combo.setCurrentIndex(1)  # 密封塑料瓶
        win.combustion_check.setChecked(False)

        self.assertIn(("heater", 450.0, 0.5, True), calls)
        self.assertIn(("vessel", "closed", "plastic_bottle"), calls)
        # 默认"按燃料自燃点"：外部点火线用 inf 表示不启用。
        self.assertIn(("combustion", False, math.inf), calls)
        # 密封时预设可选；关闭燃烧时外部点火线禁用。
        self.assertTrue(win.vessel_preset_combo.isEnabled())
        self.assertFalse(win.ignition_threshold_spin.isEnabled())

        # 打开燃烧并取消"按自燃点"：外部点火线可编辑，默认 250°C。
        win.combustion_check.setChecked(True)
        win.ignition_auto_check.setChecked(False)
        self.assertTrue(win.ignition_threshold_spin.isEnabled())
        self.assertIn(("combustion", True, 250.0), calls)
        win.ignition_threshold_spin.setValue(300.0)
        self.assertIn(("combustion", True, 300.0), calls)
        # 重新勾选自燃点：外部线不再生效，回到 inf。
        win.ignition_auto_check.setChecked(True)
        self.assertIn(("combustion", True, math.inf), calls)

    def test_status_labels_and_failure_dialog(self):
        from unittest.mock import patch
        win = self._make_window()
        win.on_simulation_update({
            "frame": 3,
            "n_particles": 100,
            "chemical_step": True,
            "chem_time": 1.5,
            "temperature_max_c": 123.4,
            "vessel_pressure_bar": 1.3,
            "vessel_peak_pressure_bar": 1.4,
            "vessel_mode": "closed",
            "vessel_limit_bar": 1.5,
            "combustion_heat_w": 12.5,
            "experiment_failed": False,
            "failure_reason": None,
        })
        self.assertEqual(win.temperature_label.text(), "123.4 °C")
        self.assertEqual(win.pressure_label.text(), "1.30 / 1.50 bar")
        self.assertEqual(win.combustion_heat_label.text(), "12.5 W")
        self.assertEqual(win.vessel_state_label.text(), "密封 ≤1.5 bar")

        shown = []
        with patch.object(gui, "QMessageBox") as box:
            box.critical.side_effect = lambda *a, **k: shown.append(a)
            win.on_experiment_failed("烧杯碎裂：爆燃")
        self.assertTrue(shown)
        self.assertIn("实验失败", win.status_bar.currentMessage())

    def test_partial_stats_do_not_crash(self):
        # 状态发送失败时 worker 会发 safe_stats（没有温度/压力键）。
        win = self._make_window()
        win.on_simulation_update({"frame": 1, "n_particles": 0})
        self.assertEqual(win.temperature_label.text(), "25.0 °C")

    def test_fire_panel_emits_requests(self):
        import fire as fire_module
        win = self._make_window()
        calls = []
        win.worker_fire_requested.connect(lambda *a: calls.append(("fire",) + a))
        spread = fire_module.DEFAULT_SPREAD_SPEED_M_S * 1000.0
        reach = fire_module.DEFAULT_REACH_M * 1000.0
        spark = fire_module.DEFAULT_SPARK_RADIUS_M * 1000.0

        win.fire_check.setChecked(False)
        self.assertIn(("fire", False, spread, reach, spark), calls)
        win.fire_check.setChecked(True)
        win.fire_spread_spin.setValue(45.0)
        self.assertIn(("fire", True, 45.0, reach, spark), calls)
        win.fire_reach_spin.setValue(6.0)
        win.fire_spark_spin.setValue(50.0)
        self.assertIn(("fire", True, 45.0, 6.0, 50.0), calls)
        # 面板数字就是 mm 口径，不能在这里偷偷换算
        self.assertAlmostEqual(win.fire_spread_spin.value(), 45.0)

    def test_fire_status_label(self):
        win = self._make_window()
        base = {"frame": 1, "n_particles": 10, "experiment_failed": False}

        win.on_simulation_update(dict(base, fire_enabled=False))
        self.assertIn("未启用", win.fire_label.text())

        win.on_simulation_update(dict(base, fire_enabled=True,
                                      burning_particles=4, burning_cells=2))
        self.assertEqual(win.fire_label.text(),
                         "4 颗燃料粒子 · 2 个燃料单元在烧")

        win.on_simulation_update(dict(base, fire_enabled=True,
                                      burning_particles=0, burning_cells=0,
                                      oxygen_starved=True))
        self.assertEqual(win.fire_label.text(), "缺氧熄灭")

        win.on_simulation_update(dict(base, fire_enabled=True))
        self.assertIn("无火", win.fire_label.text())


class _LabelHost:
    """只借主窗口的分布图标题方法，不必把整个窗口搭起来。"""

    def __init__(self, viz):
        self.concentration_viz = viz

    def _field_display_name(self, kind):
        return gui.CoupledSimulationMainWindow._FIELD_LABELS.get(kind, kind)

    def refresh(self, kind, amount=False):
        cls = gui.CoupledSimulationMainWindow
        cls._update_field_label(self, kind, amount)


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestTemperatureHeatMap(unittest.TestCase):
    """分布图切到温度场：单位、量程与"没升温就别显成着火"。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_temperature_label_and_fixed_range(self):
        viz = gui.ChemistryVisualizationWidget()
        host = _LabelHost(viz)
        host.refresh("temperature")
        self.assertEqual(viz._field_label, "温度 (°C，柱内最高)")
        self.assertEqual(viz._value_range, gui.TEMPERATURE_FIELD_RANGE_C)
        # 切回化学指标必须把固定量程撤掉，否则浓度场会被按 25–300 上色
        host.refresh("solute", True)
        self.assertEqual(viz._value_range, (None, None))
        self.assertEqual(viz._field_label, "自动溶质（物质量 mol）")

    def test_uniform_25c_does_not_look_like_a_fire(self):
        viz = gui.ChemistryVisualizationWidget()
        viz.set_field_label("温度 (°C，柱内最高)", gui.TEMPERATURE_FIELD_RANGE_C)
        # 散热噪声级别：整场 25.0 与 25.3。自动量程会把它拉成整幅蓝→红，
        # 固定量程下两者都贴在最冷端，肉眼一致 —— 这才叫"没烧起来"。
        viz.update_concentration_data(np.full((10, 10), 25.3))
        self.assertEqual((viz._min_val, viz._max_val),
                         (gui.TEMPERATURE_FIELD_RANGE_C))
        rgb = viz._image_rgb
        self.assertTrue(np.array_equal(rgb[0, 0], rgb[9, 9]))
        # 色带最冷端是纯蓝；窜到中段就会长出绿通道。0.3 °C 必须停在蓝端。
        self.assertTrue(np.all(rgb[..., 0] < 30) and np.all(rgb[..., 1] < 30),
                        "25 °C 附近应停在色带最冷端，不能显示成中温的绿")
        hot = np.full((10, 10), 25.0)
        hot[5, 5] = gui.TEMPERATURE_FIELD_RANGE_C[1]
        viz.update_concentration_data(hot)
        # 10×10 会被放大到显示网格，逐格下标对不上，只查"最冷/最热两端都出现了"
        painted = viz._image_rgb
        self.assertTrue(np.any(np.all(painted == viz._LUT[255], axis=-1)),
                        "300 °C 的火头必须画到色带最热端")
        self.assertTrue(np.any(np.all(painted == rgb[0, 0], axis=-1)),
                        "其余 25 °C 的格子应保持在最冷端")


if __name__ == "__main__":
    unittest.main()
