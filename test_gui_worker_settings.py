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
        worker.mesh_system = _StubMesh()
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


class _ResetStubMesh:
    """`worker.reset_all()` 只用到 `clear_all()`：记录调用顺序，可配置成抛错。"""

    def __init__(self, order=None, removed=12, raises=None):
        self.order = order
        self.removed = removed
        self.raises = raises
        self.clear_calls = 0

    def clear_all(self):
        self.clear_calls += 1
        if self.order is not None:
            self.order.append("mesh")
        if self.raises is not None:
            raise self.raises
        return self.removed


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestWorkerResetAll(unittest.TestCase):
    """`worker.reset_all()`：清场顺序、ack、失败语义与"回到开机基线"。

    不起线程、不碰 PhreeqcRM（rm 侧清空的真机验证在 `test_reset_state.py`，
    后端清空在 `test_clear_all.py`）。这里要证明的是 worker 这一层的编排。
    """

    def _make(self, mesh, with_sim=True):
        from unittest.mock import MagicMock
        worker = gui.SimulationWorker(mesh_system=mesh)
        # MagicMock 只为让 reset_state/_apply_chem_settings 走得动；
        # 它干了什么是 test_reset_state.py 的事。
        worker.coupled_sim = MagicMock() if with_sim else None
        events = []
        worker.reset_completed.connect(lambda ok, msg: events.append(("ack", ok, msg)))
        worker.error_occurred.connect(lambda msg: events.append(("error", msg)))
        worker.particles_updated.connect(
            lambda arr: events.append(("particles", int(len(arr)))))
        return worker, events

    def test_clears_in_order_and_acks(self):
        order = []
        mesh = _ResetStubMesh(order=order)
        worker, events = self._make(mesh)
        worker.is_running = True
        worker.simulation_timer = None       # 线程归属：单测里没有定时器
        worker._solid_batches.append({"pos_by_pid": {}})
        worker._bubbles.append({"x": 1})
        worker._pending_bubble_clusters.append({"y": 2})
        worker._bubble_serial = 7
        worker._failure_reported = True
        for key in worker.ph_accounting:
            worker.ph_accounting[key] = 5
        worker.heater_enabled = True         # 用户改过的设备设置
        worker.vessel_mode = "closed"

        worker.reset_all()

        self.assertEqual(order, ["mesh"], "必须先清物理：reset_state 的前置条件是 0 粒子")
        self.assertEqual(mesh.clear_calls, 1)
        self.assertEqual(worker.coupled_sim.reset_state.call_count, 1)
        self.assertFalse(worker.is_running)
        self.assertEqual(worker._solid_batches, [])
        self.assertEqual(worker._bubbles, [])
        self.assertEqual(worker._pending_bubble_clusters, [])
        self.assertEqual(worker._bubble_serial, 0)
        self.assertFalse(worker._failure_reported)
        self.assertTrue(all(v == 0 for v in worker.ph_accounting.values()))
        # 裁决 3：设备设置回到开机基线，不只是清运行状态
        self.assertFalse(worker.heater_enabled)
        self.assertEqual(worker.vessel_mode, "open")
        self.assertEqual(dict(worker.liquid_molarity), {})
        acks = [e for e in events if e[0] == "ack"]
        self.assertEqual(len(acks), 1)
        self.assertTrue(acks[0][1], acks[0][2])
        self.assertIn("12 个粒子", acks[0][2])
        # 空粒子帧必须在 ack 之前发出：queued 信号按发射顺序投递，
        # 主线程收到 ack 时界面数据已经先是空的，不会被旧帧刷回去。
        kinds = [e[0] for e in events]
        self.assertLess(kinds.index("particles"), kinds.index("ack"))
        self.assertIn(("particles", 0), events)

    def test_tolerates_missing_coupled_sim(self):
        """启动初始化还没跑完时也能重置：没有化学状态可清，但不是错误。"""
        mesh = _ResetStubMesh()
        worker, events = self._make(mesh, with_sim=False)
        worker.reset_all()
        acks = [e for e in events if e[0] == "ack"]
        self.assertEqual(len(acks), 1)
        self.assertTrue(acks[0][1], acks[0][2])
        self.assertIn("化学系统尚未就绪", acks[0][2])
        self.assertFalse([e for e in events if e[0] == "error"])

    def test_backend_failure_acks_false_and_keeps_scene(self):
        """决策 D4：清场失败不能装作成功。ack 带 False + error_occurred。"""
        mesh = _ResetStubMesh(raises=RuntimeError("taichi 清空失败"))
        worker, events = self._make(mesh)
        worker.heater_enabled = True
        worker.reset_all()
        acks = [e for e in events if e[0] == "ack"]
        self.assertEqual(len(acks), 1)
        self.assertFalse(acks[0][1])
        self.assertIn("taichi 清空失败", acks[0][2])
        self.assertEqual([e[1] for e in events if e[0] == "error"],
                         [acks[0][2]], "同一个原因只报一次")
        self.assertNotIn("particles", [e[0] for e in events],
                         "清空失败就不该补发空帧，界面要保留现场")

    def test_missing_backend_acks_false(self):
        worker, events = self._make(_ResetStubMesh())
        worker.mesh_system = None      # 还没有注入物理后端
        worker.reset_all()
        acks = [e for e in events if e[0] == "ack"]
        self.assertFalse(acks[0][1])
        self.assertIn("物理后端尚未就绪", acks[0][2])

    def test_default_baseline_follows_ui_injection(self):
        """重置基线必须是"界面补发之后"的值，否则重置会悄悄改慢仿真。

        开机时界面会补发 substeps=4（worker 字面量是 3）与加热 300 W
        （worker 字面量 0 W）。按 `__init__` 那份恢复就等于每次重置改一次速度。
        """
        worker = gui.SimulationWorker()
        self.assertEqual(int(worker._default_settings["physics_substeps"]),
                         int(worker.physics_substeps))
        worker.physics_substeps = 4
        worker.heater_power_w = 300.0
        worker.capture_default_settings()
        worker.physics_substeps = 3
        worker.heater_power_w = 0.0
        worker._restore_default_settings()
        self.assertEqual(int(worker.physics_substeps), 4)
        self.assertAlmostEqual(float(worker.heater_power_w), 300.0)


@unittest.skipIf(_GUI_IMPORT_ERROR is not None,
                 f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}")
class TestResetUiAckOrdering(unittest.TestCase):
    """界面只在收到 ack 后才归零；确认框、看门狗与失败路径。"""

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
        # setup_simulation_thread 被 patch 掉了，这里给个占位 worker，
        # reset_simulation 只用它判空，真正的清空由测试手动喂 ack。
        win.simulation_worker = object()
        return win

    def _dirty(self, win):
        win.on_simulation_update({"frame": 12, "n_particles": 37,
                                  "chemical_step": True, "chem_time": 4.0})
        win.last_ph_data = np.zeros(5)
        win.heater_check.setChecked(True)
        win.heater_power_spin.setValue(900.0)
        win.speed_slider.setValue(20)
        self.assertEqual(win.particle_label.text(), "37")

    def test_ui_zeroes_only_after_ack(self):
        win = self._make_window()
        self._dirty(win)
        requests = []
        win.worker_reset_requested.connect(lambda: requests.append("reset"))

        win.reset_simulation()

        self.assertEqual(requests, ["reset"])
        # 关键断言：请求已发出，但界面一个数字都没动（旧帧还在路上）
        self.assertEqual(win.particle_label.text(), "37")
        self.assertEqual(win.frame_label.text(), "12")
        self.assertTrue(win._reset_watchdog.isActive(), "8 s 看门狗必须起表")
        self.assertFalse(win.reset_btn.isEnabled(), "RESETTING 期间按钮全禁用")
        self.assertTrue(win.heater_check.isChecked(),
                        "设备控件也要等 ack 才动，否则旧帧会把界面刷回去")

        win.on_reset_completed(True, "已重置：37 个粒子已清空")

        self.assertFalse(win._reset_watchdog.isActive(), "ack 到了就要停表")
        self.assertEqual(win.particle_label.text(), "0")
        self.assertEqual(win.frame_label.text(), "0")
        self.assertIsNone(win.last_ph_data)
        self.assertEqual(win.inventory_table.rowCount(), 0)
        # 裁决 3：设备控件回到开机快照，且沿控件自己的信号重新下发
        self.assertFalse(win.heater_check.isChecked())
        self.assertAlmostEqual(win.heater_power_spin.value(),
                               float(win._default_control_values["heater_power_spin"]))
        self.assertEqual(int(win.speed_slider.value()),
                         int(win._default_control_values["speed_slider"]))
        self.assertEqual(win.speed_label.text(), "1.0x")
        self.assertTrue(win.start_btn.isEnabled())
        self.assertFalse(win.stop_btn.isEnabled())
        # §3.6：EMPTY 没有内容可清，重置该熄灭；暂停同理
        self.assertFalse(win.reset_btn.isEnabled(),
                         "空场还让点重置，就是再排一次无意义的清空")
        self.assertFalse(win.pause_btn.isEnabled())
        self.assertEqual(win.pause_btn.text(), "暂停")
        self.assertIn("已重置", win.status_bar.currentMessage())

    def test_button_states_derive_from_ui_state_only(self):
        """四个按钮的可点性只有一张派生表（§3.6），逐状态钉住。

        以前 start/stop/toggle_pause/重置 各自手工 setEnabled，加一个状态要改
        四五处；这张表就是把那五处收进 `_apply_ui_state()` 之后的验收单。
        """
        win = self._make_window()
        table = {
            gui.UiState.NOT_READY: (False, False, False, False),
            gui.UiState.EMPTY: (True, False, False, False),
            gui.UiState.RUNNING: (False, True, True, True),
            gui.UiState.PAUSED: (False, True, True, True),
            gui.UiState.STOPPED: (True, False, False, True),
            gui.UiState.RESETTING: (False, False, False, False),
        }
        for state, expect in table.items():
            win._set_ui_state(state)
            got = tuple(w.isEnabled() for w in (win.start_btn, win.pause_btn,
                                                win.stop_btn, win.reset_btn))
            self.assertEqual(got, expect, "%s 的（开始,暂停,停止,重置）" % state)
        win._set_ui_state(gui.UiState.PAUSED)
        self.assertEqual(win.pause_btn.text(), "继续")
        win._set_ui_state(gui.UiState.RUNNING)
        self.assertEqual(win.pause_btn.text(), "暂停")

    def test_failed_init_does_not_light_up_start(self):
        """NOT_READY 期间（含初始化失败）四个按钮都不给点。"""
        win = self._make_window()
        self.assertEqual(win.ui_state, gui.UiState.NOT_READY)
        for btn in (win.start_btn, win.pause_btn, win.stop_btn, win.reset_btn):
            self.assertFalse(btn.isEnabled())
        win.stop_simulation()   # 报错路径也会调停表，不能把 NOT_READY 抬成 STOPPED
        self.assertEqual(win.ui_state, gui.UiState.NOT_READY)
        self.assertFalse(win.start_btn.isEnabled())
        win.on_simulation_initialized(True)
        self.assertEqual(win.ui_state, gui.UiState.EMPTY)
        self.assertTrue(win.start_btn.isEnabled())

    def test_failure_ack_keeps_the_scene(self):
        win = self._make_window()
        self._dirty(win)
        win.on_reset_completed(False, "重置失败：RuntimeError: 清空失败")
        self.assertEqual(win.particle_label.text(), "37", "失败时不能显示假干净的 0")
        self.assertIsNotNone(win.last_ph_data)
        self.assertTrue(win.heater_check.isChecked(), "失败时设备设置也不动")
        self.assertFalse(win._reset_watchdog.isActive())
        self.assertIn("重置失败", win.status_bar.currentMessage())

    def test_watchdog_timeout_does_not_pretend_success(self):
        win = self._make_window()
        self._dirty(win)
        win.reset_simulation()
        self.assertTrue(win._reset_watchdog.isActive())
        win._on_reset_timeout()
        self.assertEqual(win.particle_label.text(), "37")
        self.assertIn("重置超时", win.status_bar.currentMessage())
        self.assertTrue(win.reset_btn.isEnabled(), "超时后要能重试")

    def test_requests_are_refused_before_worker_exists(self):
        win = self._make_window()
        win.simulation_worker = None
        win.reset_simulation()
        self.assertIn("仿真线程尚未就绪", win.status_bar.currentMessage())
        self.assertFalse(win._reset_watchdog.isActive())


class TestModuleSplitKeepsOneDefinition(unittest.TestCase):
    """§8.5 拆分纪律：搬出去的东西只能有一份定义，主文件里不许留下副本。

    拆分本身很容易"拆了一半"：新模块建好了，主文件里那份嵌套类还留着，
    两边都能跑，改的却是没人用的那份。所以这里钉两件事——主窗口用的类
    必须就是新模块里那个对象，以及主文件源码里不得再出现同名定义。
    """

    def test_gl_widget_lives_only_in_gui_opengl_widget(self):
        import inspect
        import coupled_chemistry_physics_gui as main_mod
        from gui import opengl_widget
        from gui.panels import right_panel
        # P4 之后主文件不再直接碰 QOpenGLWrapper：用它的是
        # gui/panels/right_panel.py，所以判"用的是同一个对象"要对着真正的消费者。
        self.assertIs(right_panel.QOpenGLWrapper, opengl_widget.QOpenGLWrapper,
                      "gui/panels/right_panel.py 用的和 gui/opengl_widget.py 里的"
                      "不是同一个类：多半是某处又留了一份副本，改一份等于没改")
        self.assertNotIn("class QOpenGLWrapper", inspect.getsource(right_panel),
                         "gui/panels/right_panel.py 里又定义了 QOpenGLWrapper，"
                         "gui/opengl_widget.py 那份就成了死代码")
        src = inspect.getsource(main_mod)
        self.assertNotIn("class QOpenGLWrapper", src,
                         "主文件里又出现了 QOpenGLWrapper 的定义，"
                         "gui/opengl_widget.py 那份就成了死代码")
        # 行数钉在这里是为了让"再往主文件里塞回一大坨"变成一次可见的回归：
        # 5713（拆前）→ 5248（P2 搬 wrapper）→ 2989（P3 搬 worker）
        # → 1939（P4 搬六个面板构建器 + 两个控件）。
        self.assertLess(len(src.splitlines()), 2100,
                        "主文件行数又涨回拆分前的量级，先确认是不是复制而非引用")

    def test_panel_builders_live_in_their_own_modules_and_main_only_delegates(self):
        """§8.5 拆分纪律的 P4 版：页签本体只有一份，主文件里那行必须只是委托。

        拆面板最容易出的岔子是"主文件里那份没删干净，两份都能跑"，或者反过来
        把面板的控件搬进面板对象、主窗口那几十处按名字的读写全落空。所以这里钉三条：
        构建器本体在新模块、主窗口的 create_xxx 方法体只有一条 return、
        面板不许反向 import 主文件（那是 import 环）。
        """
        import ast
        import inspect
        import coupled_chemistry_physics_gui as main_mod
        from gui.panels import (chemistry_tab, control_tab, left_panel,
                                monitoring_tab, right_panel, substance_dock)
        owners = {
            "create_substance_dock": (substance_dock, "build_substance_dock"),
            "create_concentration_group": (substance_dock,
                                           "build_concentration_group"),
            "create_control_tab": (control_tab, "build_control_tab"),
            "create_chemistry_tab": (chemistry_tab, "build_chemistry_tab"),
            "create_left_panel": (left_panel, "build_left_panel"),
            "create_scenario_tab": (left_panel, "build_scenario_tab"),
            "create_monitoring_tab": (monitoring_tab, "build_monitoring_tab"),
            "create_right_panel": (right_panel, "build_right_panel"),
            "create_placeholder_panel": (right_panel, "build_placeholder_panel"),
        }
        for method_name, (module, builder_name) in owners.items():
            builder = getattr(module, builder_name, None)
            self.assertIsNotNone(builder,
                                 f"{module.__name__} 里没有 {builder_name}")
            method = getattr(main_mod.CoupledSimulationMainWindow, method_name)
            parsed = ast.parse(inspect.getsource(method).lstrip())
            statements = [
                stmt for stmt in parsed.body[0].body
                if not (isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str))
            ]
            self.assertEqual(len(statements), 1,
                             f"{method_name} 已经不只是委托，本体可能有两份")
            self.assertIsInstance(statements[0], ast.Return,
                                  f"{method_name} 应当只 return 那个构建器")
            self.assertIn(builder_name, ast.dump(statements[0]),
                          f"{method_name} 转的不是 {builder_name}")
            self.assertNotIn(f"def {method_name}", inspect.getsource(module),
                             f"{module.__name__} 里又留下了 {method_name} 的定义")
        for module in (chemistry_tab, control_tab, left_panel, monitoring_tab,
                       right_panel, substance_dock):
            for node in ast.parse(inspect.getsource(module)).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [alias.name for alias in node.names]
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                    self.assertNotIn(
                        "coupled_chemistry_physics_gui", names,
                        f"{module.__name__} 反向 import 了主文件，"
                        "主文件也 import 它 —— 这就是 import 环")

    def test_worker_lives_in_its_own_module_and_needs_no_main_window(self):
        """worker 搬出去的意义就在于它不再回头看主窗口，这条把住回潮。

        搬完之后 `SimulationWorker` 的全部外部依赖只有构造期注入的
        `mesh_system` 与 `rm_provider`（见 gui/simulation_worker.py 的 `__init__`）。
        只要再出现一次 `self.main_window`，"worker 可以脱离 GUI 单测"这个收益就
        当场作废，而且主文件与新模块会出现两份都能跑的类。
        """
        import inspect
        import coupled_chemistry_physics_gui as main_mod
        from gui import simulation_worker
        self.assertIs(main_mod.SimulationWorker,
                      simulation_worker.SimulationWorker,
                      "主文件与 gui/simulation_worker.py 各有一份 SimulationWorker")
        self.assertNotIn("class SimulationWorker",
                         inspect.getsource(main_mod),
                         "主文件里又留下了 SimulationWorker 的定义")
        worker_src = inspect.getsource(simulation_worker)
        self.assertNotIn("self.main_window", worker_src,
                         "worker 又开始拿主窗口了：它应该只用构造注入的 "
                         "mesh_system / rm_provider")
        # 注入必须在构造期就看得见，不是靠事后塞属性
        sig = inspect.signature(simulation_worker.SimulationWorker.__init__)
        self.assertIn("mesh_system", sig.parameters)
        self.assertIn("rm_provider", sig.parameters)
        # 行数：worker 那 2234 行搬走后主文件 5248 → 2989 行
        self.assertLess(len(inspect.getsource(main_mod).splitlines()), 3200,
                        "主文件又涨回 worker 搬迁前的量级")

    def test_optional_imports_live_in_gui_deps(self):
        """四段可选导入只有一份（gui/deps.py）。两边各抄一遍迟早会降级行为不一致。"""
        import inspect
        import coupled_chemistry_physics_gui as main_mod
        from gui import deps
        main_src = inspect.getsource(main_mod)
        for pattern in ("from coupled_simulation import",
                        "from vessel_model import",
                        "from modular_mesh_system.core.mesh_factory import",
                        "from phreeqc_config import ("):
            self.assertNotIn(pattern, main_src,
                             "主文件里又自己写了一段受保护导入（%s），"
                             "gui/deps.py 的降级规则就成了两套" % pattern)
        # 化学初始化那一条是故意留在主窗口的：建 PhreeqcRM 是主窗口的职责，
        # 它不属于"可选导入"，缺了就是硬失败，没有降级分支。
        self.assertIn("from phreeqc_config import create_fully_initialized_phreeqcrm",
                      main_src)
        # 降级时名字必须是 None/{} 而不是"根本不存在"，否则 import 这些名字的
        # 模块会在导入期就 NameError。
        for name in ("CoupledSimulation", "CONFIG", "create_mesh_system",
                     "QOpenGLWrapper"):
            self.assertTrue(hasattr(deps, name),
                            "gui/deps.py 缺名字 %s：导入失败时会是 NameError" % name)


if __name__ == "__main__":
    unittest.main()
