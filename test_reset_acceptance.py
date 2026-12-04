# -*- coding: utf-8 -*-
"""重置的整机验收：设计文档 §3.7 的 A3 / A4 / A5（真后端、真 GUI、headless）。

`test_gui_worker_settings.py` 用 mock 钉住的是**接线**：ack 之前不动界面、失败
ack 保留现场、看门狗不装成功。本文件钉的是**整条路上真的东西都回来了**：CUDA
引擎退回墙粒子数、PhreeqcRM 的化学状态清空、渲染器两个计数归零、20 个设备控件
与相机回到开机那一刻的值、重置后还能再投放并步进。

判据是"和刚开机一模一样"，所以基线在开机时抄一份（worker 镜像 + 控件快照），
而不是在测试里另写一套期望值 —— 界面写 300 W、worker 写 0 W 那种"两套默认"
正是这次要修掉的东西，测试若再抄第三套就永远测不出漂移。

【为什么整段 GUI 流程跑在子进程里】
`phreeqc_config._register_rm` 硬约束"本进程只允许一条化学初始化路径"（弱引用
台账，但顶层 QWidget 会把窗口 → worker → coupled_sim → rm 整条链一直留活），
所以真机 GUI 测试若和 `test_water_activity.py`、`test_reset_state.py` 这些也要
自建 rm 的模块同进程，后来者会被守卫拒掉（实测 4 failed + 1 error）。子进程跑
流程、把测量结果 dump 成 JSON 回来，父进程只做断言：既保住逐条 pytest 用例名，
又不跟 rm 台账抢进程。

两种跑法：
  # 逐条断言（走子进程）
  PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen \\
      ./.venv/Scripts/python.exe -m pytest test_reset_acceptance.py -o addopts= -v
  # 只要人看的逐项判定
  PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen ./.venv/Scripts/python.exe test_reset_acceptance.py
"""

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox
    import coupled_chemistry_physics_gui as gui
    from modular_mesh_system.utils.config import CONFIG
    _GUI_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - 没有 GUI/引擎依赖时整文件跳过
    _GUI_IMPORT_ERROR = exc

pytestmark = [
    pytest.mark.skipif(_GUI_IMPORT_ERROR is not None,
                       reason=f"GUI 依赖不可用: {_GUI_IMPORT_ERROR}"),
    # 真 CUDA 粒子引擎 + 真 PhreeqcRM + 完整主窗口（子进程实测 7 s 量级）
    pytest.mark.slow,
]

CHEM_READY_S = 180.0
RUN_TO_FRAME_S = 120.0
# ack 之后继续排空事件队列的时间：渲染定时器是 16 ms 一拍，300 ms 足够它走上十几拍
SETTLE_S = 0.3
CHILD_TIMEOUT_S = 900.0
# 本用例故意拧歪、且必须被"恢复默认"覆盖的控件。清单漏一项就会让下面两个
# 基线比对用例假绿（因为"根本没被要求恢复"），所以它自己也要有一条用例钉住。
TWISTED_CONTROLS = {"speed_slider", "particle_scale_combo", "heater_check",
                    "heater_power_spin", "vessel_closed_check",
                    "fire_spread_spin", "chem_step_ratio", "grain_radius_spin"}


def pump(app, predicate, deadline_s):
    """边跑事件循环边等条件。

    worker 在 QThread 里，控件的槽把请求排进**那条线程**的队列；只调
    `app.processEvents()` 排不到它，所以必须带截止时间反复泵。
    """
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _same(a, b):
    """按类型比较设置值：inf（自动点火阈值）不能走减法，inf-inf=nan。"""
    if isinstance(b, float) or isinstance(a, float):
        fa, fb = float(a), float(b)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) < 1e-12
    return a == b


def _widget_value(window, name):
    widget = getattr(window, name)
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    if isinstance(widget, QComboBox):
        return widget.currentData()
    return widget.value()


def run_flow():
    """开机 → 投 27 个盐酸粒子 → 跑 30 帧 → 设备与相机拧歪 → 点重置 → 再投放步进。

    返回一个纯 JSON 的测量字典（父进程按它逐条断言）。中途条件不满足就直接
    RuntimeError，连同已打印的现场一起交给调用方。
    """
    app = QApplication.instance() or QApplication(sys.argv)
    window = gui.CoupledSimulationMainWindow()
    worker = window.simulation_worker
    mesh = window.mesh_system
    renderer = window.opengl_renderer

    if not pump(app, lambda: getattr(worker, "coupled_sim", None) is not None,
                CHEM_READY_S):
        raise RuntimeError("化学系统没就绪")
    sim = worker.coupled_sim
    # 初始化完成的 ack 是 queued 信号，GUI 侧要等它投递完才有"可开始"的资格
    if not pump(app, lambda: window.ui_state is gui.UiState.EMPTY, 20.0):
        raise RuntimeError("初始化完成后界面没进 EMPTY（开始按钮不该点亮）：%s"
                           % window.ui_state)

    # ---- 开机基线 ---------------------------------------------------------
    # worker 镜像此刻已经是"界面补发之后"的值（子步数 4、加热 300 W），
    # 这正是重置该回去的地方，而不是 worker.__init__ 里的字面量。
    baseline = {name: getattr(worker, name)
                for name in gui.SimulationWorker.SETTING_FIELDS}
    if int(baseline["physics_substeps"]) != int(window._physics_substeps):
        raise RuntimeError(
            "界面补发没生效：worker 子步 %s != 界面 %s，重置基线抓的是错的一刻"
            % (baseline["physics_substeps"], window._physics_substeps))
    print("开机基线 worker: substeps=%s heater=%s/%sW vessel=%s/%s chem_ratio=%s"
          % (baseline["physics_substeps"], baseline["heater_enabled"],
             baseline["heater_power_w"], baseline["vessel_mode"],
             baseline["vessel_preset"], baseline["chem_step_ratio"]))
    control_defaults = dict(window._default_control_values)

    # ---- 投放并跑起来 -----------------------------------------------------
    anchor = ((np.asarray(mesh.boundary_min, dtype=np.float64)
               + np.asarray(mesh.boundary_max, dtype=np.float64)) * 0.5)
    before = int(mesh.current_particle_num)
    window.opengl_widget.particles_requested.emit(anchor.astype(np.float32), 2, 27)
    if not pump(app, lambda: int(mesh.current_particle_num) > before, 30.0):
        raise RuntimeError("粒子没生成")

    first = {}
    worker.simulation_updated.connect(lambda s: first.update(s or {}))
    # 走真实用户路径（点"开始仿真"），顺带验一遍状态机 EMPTY → RUNNING
    window.start_simulation()
    assert window.ui_state is gui.UiState.RUNNING, \
        "点开始之后状态应是 RUNNING，实际 %s" % window.ui_state
    if not pump(app, lambda: int(first.get("frame", 0)) >= 30, RUN_TO_FRAME_S):
        raise RuntimeError("30 帧没跑到，只到 %s" % first.get("frame"))
    print("跑起来 frame=%s n=%s 化学时间=%s"
          % (first.get("frame"), first.get("n_particles"), first.get("chem_time")))

    # ---- 把设备设置和相机拧到非默认 ---------------------------------------
    window.heater_check.setChecked(True)
    window.heater_power_spin.setValue(1234.0)
    window.speed_slider.setValue(25)
    window.vessel_closed_check.setChecked(True)
    window.fire_spread_spin.setValue(99.0)
    window.chem_step_ratio.setValue(7)
    window.grain_radius_spin.setValue(2.5)
    window._liquid_molarity[2] = 0.9
    window.particle_scale_combo.setCurrentIndex(1)          # 线性
    renderer.camera_distance = 9.9
    renderer.camera_angle_x = 1.23
    app.processEvents()
    if not pump(app, lambda: (abs(worker.heater_power_w - 1234.0) < 1e-9
                              and worker.vessel_mode == "closed"
                              and abs(worker.speed_factor - 2.5) < 1e-9
                              and int(worker.chem_step_ratio) == 7), 20.0):
        raise RuntimeError(
            "设备改动没下发到 worker：heater=%s vessel=%s speed=%s ratio=%s"
            % (worker.heater_power_w, worker.vessel_mode, worker.speed_factor,
               worker.chem_step_ratio))

    # ---- 记下发射次序与载荷，只作诊断 --------------------------------------
    # 判"ack 有没有抢在清空帧之前落地"靠的是下面两组现场读数：收到 ack 那一刻
    # （`after`）与再排空 300 ms 之后（`settled`）界面是不是空的。这串 lambda 探针
    # 在**发射**时刻被调用（非 QObject 槽一律 Direct），所以它记的是发射次序，
    # 分不出投递早晚：实测修复前后、以及把连接改回 Direct 的负例里，这串序列
    # 一模一样。它只能用来看"哪一帧带了几个东西"，顺序判据在下面两条断言里。
    order = []

    def _spy(name, *args):
        # 每个通道的第一个参数就是"画出去的东西"：粒子位置、固体位置、气泡位置、
        # 火焰颜色数组、库存字典。它的长度即"这一帧带着几个东西"。
        payload = args[0] if args else None
        order.append((name, len(payload) if payload is not None else 0))

    for sig_name in ("particles_updated", "static_solids_updated",
                     "gas_bubbles_updated", "particle_flame_updated",
                     "inventory_updated"):
        getattr(worker, sig_name).connect(
            lambda *args, _name=sig_name: _spy(_name, *args))
    worker.reset_completed.connect(lambda ok, msg: order.append(
        ("reset_completed", ok)))

    # ---- 点重置，只认 ack -------------------------------------------------
    ack = {}
    window.simulation_worker.reset_completed.connect(
        lambda ok, msg: ack.update(ok=ok, msg=msg))
    window.reset_simulation()
    if not pump(app, lambda: "ok" in ack, 60.0):
        raise RuntimeError("没收到 reset_completed ack")
    print("ack: ok=%s msg=%s" % (ack["ok"], ack["msg"]))
    if not ack["ok"]:
        raise RuntimeError("重置失败：%s" % ack["msg"])
    # 界面恢复控件后会再推一遍设置（queued 到 worker），等它稳定下来再比对
    pump(app, lambda: all(_same(getattr(worker, k), v)
                          for k, v in baseline.items()), 10.0)
    # 标签是 queued 帧刷出来的，等界面和引擎数一致了才判 A5
    pump(app, lambda: window.particle_label.text()
         == str(int(mesh.current_particle_num)), 10.0)

    after = {
        "mesh_fluid": int(mesh.current_particle_num),
        "mesh_static": int(mesh.static_particle_count),
        "engine_rows": int(mesh.ps.particle_num[None]),
        "n_boundary": int(mesh._n_boundary),
        "frame_count": int(sim.frame_count),
        "accumulated_chem_dt": float(sim.accumulated_chem_dt),
        "particle_solutions_none": sim._particle_solutions is None,
        "renderer_count": int(renderer.particle_count),
        "renderer_colored": int(renderer.colored_particle_count),
        "particle_label": window.particle_label.text(),
        "frame_label": window.frame_label.text(),
        "inventory_rows": int(window.inventory_table.rowCount()),
        "last_ph_data_none": window.last_ph_data is None,
        "camera_distance": float(renderer.camera_distance),
        "camera_angle_x": float(renderer.camera_angle_x),
        "running": bool(worker.is_running),
        "ui_state_name": window.ui_state.name,
        "start_enabled": bool(window.start_btn.isEnabled()),
        "stop_enabled": bool(window.stop_btn.isEnabled()),
        "reset_enabled": bool(window.reset_btn.isEnabled()),
        "worker_liquid": dict(worker.liquid_molarity),
        "ui_liquid": dict(window._liquid_molarity),
        "worker_values": {k: getattr(worker, k)
                          for k in sorted(gui.SimulationWorker.SETTING_FIELDS)},
        "widget_values": {name: _widget_value(window, name)
                          for name in sorted(control_defaults)},
    }

    # ---- ack 之后再排空一遍事件，界面必须"还是空的" -----------------------
    # 补发的空帧全部排在 ack 前面投递（`reset_completed` 是显式 QueuedConnection，
    # 见 setup_simulation_thread 的说明），所以收到 ack 的那一刻现场就已经刷成空场，
    # 之后不该再有哪一帧把粒子画回来。继续排 300 ms（覆盖渲染定时器 16 ms 的十几拍）
    # 再读一遍：非零就说明有一帧跑到 ack 后面去了——实测过 Direct 连接下界面
    # 归完零紧接着被旧帧刷回去，正是这条断言抓到的。
    settle_end = time.monotonic() + SETTLE_S
    while time.monotonic() < settle_end:
        app.processEvents()
        time.sleep(0.005)
    # 发射次序只打印不判（理由见上面探针处的说明）：真正钉住顺序的是下面
    # `after`/`settled` 两组现场读数——负例（ack 走 Direct）下它们里的
    # "界面读数归零"和"再排空后仍是空场"会挂出库存表残留 1 行。
    ack_at = max(i for i, entry in enumerate(order) if entry[0] == "reset_completed")
    empty_frames_before_ack = [e for e in order[:ack_at]
                               if e[0] != "reset_completed" and e[1] == 0]
    frames_after_ack = [e for e in order[ack_at + 1:]
                        if e[0] != "reset_completed" and e[1] > 0]
    print("worker→界面 发射次序（重置段）：%s" % order[ack_at - 8 if ack_at >= 8 else 0:])
    print("ack 之前发过 %d 发空载荷补发帧；ack 之后发的非空载荷帧 %s"
          % (len(empty_frames_before_ack), frames_after_ack))
    settled = {
        "empty_frames_before_ack": len(empty_frames_before_ack),
        "frames_after_ack": frames_after_ack,
        "order_tail": order[-10:],
        "renderer_count": int(renderer.particle_count),
        "renderer_colored": int(renderer.colored_particle_count),
        "particle_label": window.particle_label.text(),
        "frame_label": window.frame_label.text(),
        "inventory_rows": int(window.inventory_table.rowCount()),
        "last_ph_data_none": window.last_ph_data is None,
        # 设备设置也必须在排空后停在成套的默认值上：成对控件（加热开关+功率）逐只
        # 回位时，先回的开关会拿同伴的旧值推一发，靠 `_resend_device_settings()`
        # 整批重发才能保证"最后一发是对的"。
        "heater_power_w": float(worker.heater_power_w),
        "heater_enabled": bool(worker.heater_enabled),
    }

    # ---- 重置后再投放、再步进（A4 / A5）----------------------------------
    fresh = {}
    worker.simulation_updated.connect(lambda s: fresh.update(s or {}))
    window.opengl_widget.particles_requested.emit(anchor.astype(np.float32), 2, 8)
    placed = pump(app, lambda: int(mesh.current_particle_num) >= 8, 30.0)
    if placed:
        window.start_simulation()
        pump(app, lambda: int(fresh.get("frame", 0)) >= 5, RUN_TO_FRAME_S)
        pump(app, lambda: window.particle_label.text()
             == str(int(mesh.current_particle_num)), 10.0)
    n_after = int(mesh.current_particle_num)
    again = {
        "placed": bool(placed),
        "frame": int(fresh.get("frame", 0)),
        "n_particles": int(fresh.get("n_particles", -1)),
        "n_engine": n_after,
        "label": window.particle_label.text(),
        "n_boundary": int(mesh._n_boundary),
        # 导出顺序是引擎行序（每帧被 counting_sort 打乱），排序后才是 id 集合
        "ids_sorted": sorted(int(p) for p in mesh.particle_ids[:n_after]),
    }
    print("再投放后 label=%r n_engine=%d stats.n=%s ids=%s（A4/A5）"
          % (again["label"], again["n_engine"], again["n_particles"],
             again["ids_sorted"]))

    window.close()
    app.processEvents()
    return {"baseline": baseline, "defaults": control_defaults,
            "ack_msg": ack["msg"], "after": after, "settled": settled,
            "again": again}


def _itemized_verdict(data):
    """把测量字典逐条判一遍并打印，供人直接跑本文件时看。"""
    a, again = data["after"], data["again"]
    s = data["settled"]
    base = data["baseline"]
    checks = [
        ("引擎只剩墙粒子", a["mesh_fluid"] == 0 and a["mesh_static"] == 0
         and a["engine_rows"] == a["n_boundary"]),
        ("化学帧数与化学时间归零", a["frame_count"] == 0
         and a["accumulated_chem_dt"] == 0.0),
        ("_particle_solutions 已置 None", a["particle_solutions_none"]),
        ("渲染器两个计数归零 particle_count=%r colored=%r"
         % (a["renderer_count"], a["renderer_colored"]),
         a["renderer_count"] == 0 and a["renderer_colored"] == 0),
        ("界面读数归零 label=%r frame=%r 库存行数=%r last_ph_data=%s"
         % (a["particle_label"], a["frame_label"], a["inventory_rows"],
            "None" if a["last_ph_data_none"] else "还在"),
         a["particle_label"] == "0" and a["frame_label"] == "0"
         and a["inventory_rows"] == 0 and a["last_ph_data_none"]),
        ("相机回默认", _same(a["camera_distance"], CONFIG.CAMERA_DISTANCE)
         and _same(a["camera_angle_x"], CONFIG.CAMERA_ANGLE_X)),
        ("worker 已停表、状态 EMPTY、按钮态正确", not a["running"]
         and a["ui_state_name"] == "EMPTY" and a["start_enabled"]
         and not a["reset_enabled"] and not a["stop_enabled"]),
        ("液体浓度回到表里缺席", a["worker_liquid"] == {}
         and a["ui_liquid"] == {}),
        ("再排空 %.0f ms 后仍是空场 渲染=%r/%r label=%r 库存=%r ph=%s 加热=%s/%sW"
         % (SETTLE_S * 1000, s["renderer_count"], s["renderer_colored"],
            s["particle_label"], s["inventory_rows"],
            "None" if s["last_ph_data_none"] else "还在",
            s["heater_enabled"], s["heater_power_w"]),
         s["renderer_count"] == 0 and s["renderer_colored"] == 0
         and s["particle_label"] == "0" and s["frame_label"] == "0"
         and s["inventory_rows"] == 0 and s["last_ph_data_none"]
         and _same(s["heater_power_w"], base["heater_power_w"])
         and s["heater_enabled"] == base["heater_enabled"]),
        ("重置后再投放并步进", again["placed"] and again["frame"] >= 5),
        ("id 从 _n_boundary 重新连续", again["ids_sorted"]
         == list(range(again["n_boundary"],
                       again["n_boundary"] + again["n_engine"]))),
        ("A5 标签 == 引擎 == stats", int(again["label"]) == again["n_engine"]
         == again["n_particles"]),
    ]
    checks += [
        ("worker.%s 回基线(%r) 实际(%r)" % (k, v, a["worker_values"][k]),
         _same(v, a["worker_values"][k]))
        for k, v in sorted(data["baseline"].items())]
    checks += [
        ("控件 %s 回默认(%r) 实际(%r)" % (k, v, a["widget_values"][k]),
         _same(v, a["widget_values"][k]))
        for k, v in sorted(data["defaults"].items())]
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print("  %s %s" % ("ok  " if ok else "FAIL", name))
    print("\n=== 判定 ===")
    print("ALL PASS" if not failed else "FAIL: " + "；".join(failed))
    return failed


def _run_child(dump_path):
    code = 0
    try:
        data = run_flow()
        failed = _itemized_verdict(data)
        if dump_path:
            with open(dump_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
        code = 0 if not failed else 1
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("=== 判定 ===\nFAIL: %s: %s" % (type(exc).__name__, exc))
        code = 2
    sys.stdout.flush()
    # 真 CUDA 引擎 + QThread 的退出路径会卡住解释器，判定已经打印并落盘了，
    # 直接退进程（和 verify.py 同样的手法）。
    os._exit(code)


@pytest.fixture(scope="module")
def data():
    """在子进程里跑完整 GUI 流程，读回它的测量字典。"""
    if _GUI_IMPORT_ERROR is not None:
        pytest.skip("GUI 依赖不可用: %s" % _GUI_IMPORT_ERROR)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "measure.json")
        env = dict(os.environ, PYTHONIOENCODING="utf-8",
                   QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", dump],
            capture_output=True, env=env, cwd=ROOT, timeout=CHILD_TIMEOUT_S)
        text = proc.stdout.decode("utf-8", "replace")
        if proc.returncode != 0 or not os.path.exists(dump):
            # 不截断：子进程的逐项判定和引擎噪声一起交出来，验收的人不用再跑一遍
            pytest.fail("子进程没有交出判定（exit=%d）：\n%s\n%s"
                        % (proc.returncode, text,
                           proc.stderr.decode("utf-8", "replace")))
        with open(dump, encoding="utf-8") as fh:
            return json.load(fh)


class TestA3ResetWipesTheScene:
    def test_engine_back_to_wall_only(self, data):
        a = data["after"]
        assert a["mesh_fluid"] == 0, "重置后引擎里还有流体粒子"
        assert a["mesh_static"] == 0, "重置后还有静止固体"
        # 墙一段不少：清空只删用户行（pid < _n_boundary 的那些）
        assert a["engine_rows"] == a["n_boundary"]

    def test_chemistry_and_time_back_to_zero(self, data):
        a = data["after"]
        assert a["frame_count"] == 0
        assert a["accumulated_chem_dt"] == 0.0
        # 按稳定 id 索引的化学行：粒子没了就该置 None，
        # 留着旧浓度等于把上一场当成真相
        assert a["particle_solutions_none"]

    def test_display_and_renderer_zeroed(self, data):
        a = data["after"]
        assert a["particle_label"] == "0"
        assert a["frame_label"] == "0"
        assert a["inventory_rows"] == 0
        # 只清渲染不清缓存，下一次"重画整帧"会拿上一场的旧数据
        assert a["last_ph_data_none"]
        assert a["renderer_count"] == 0
        assert a["renderer_colored"] == 0, (
            "colored 不清零，下一批粒子满足不了 n > colored，不会补「无数据」色")

    def test_camera_and_buttons(self, data):
        a = data["after"]
        assert _same(a["camera_distance"], CONFIG.CAMERA_DISTANCE), (
            "相机距离没回默认：%s" % a["camera_distance"])
        assert _same(a["camera_angle_x"], CONFIG.CAMERA_ANGLE_X), (
            "相机俯仰没回默认：%s" % a["camera_angle_x"])
        assert a["running"] is False, "重置后 worker 还在跑表"
        assert a["ui_state_name"] == "EMPTY", \
            "重置成功后状态该是 EMPTY，实际 %s" % a["ui_state_name"]
        assert a["start_enabled"], "重置后该能重新开始"
        # §3.6：EMPTY 没有内容可清，重置按钮该熄灭（不是 bug）
        assert not a["reset_enabled"], "空场还让点重置，就是再排一次无意义的清空"
        assert not a["stop_enabled"]

    def test_liquid_concentration_returns_to_absence(self, data):
        # 浓度的默认是"表里没有这一号"（= 用 phreeqc_config 的默认成分），
        # 回填一个数字不等于恢复默认
        assert data["after"]["worker_liquid"] == {}
        assert data["after"]["ui_liquid"] == {}


class TestAckArrivesAfterTheScreenIsCleared:
    """ack 只能在"界面已经被清空帧刷成空场"之后才作数。

    `reset_completed` 与界面之间的连接类型决定了这件事。实测这台机器上 worker 的槽
    是在主线程的事件循环里跑的（对象归属是仿真线程，执行线程却是主线程），默认的
    AutoConnection 因此判成"同线程"走 Direct：ack 在 `reset_all()` 里面就地触发，
    排在前面的清空帧还没投递，界面归完零紧接着就被在途帧画回去。把连接改回
    `Qt.DirectConnection` 跑本用例（负例）就是这么挂的：收到 ack 时库存表还剩 1 行、
    再排空 300 ms 后那一行仍在。现在改成显式 QueuedConnection，由本组用例钉住。

    注意：发射次序（上面那串 `order` 探针）在修复前后一模一样，分不出好坏，
    所以判据只能是"ack 到手时和排空后，界面上到底有没有东西"。
    """

    def test_screen_is_empty_the_moment_the_ack_lands(self, data):
        a = data["after"]
        stale = {}
        if a["renderer_count"] or a["renderer_colored"]:
            stale["renderer"] = (a["renderer_count"], a["renderer_colored"])
        if a["particle_label"] != "0" or a["frame_label"] != "0":
            stale["labels"] = (a["particle_label"], a["frame_label"])
        if a["inventory_rows"]:
            stale["inventory_rows"] = a["inventory_rows"]
        if not a["last_ph_data_none"]:
            stale["last_ph_data"] = "还在"
        assert stale == {}, (
            "收到 ack 的那一刻界面上还留着 %s：清空帧是在 ack 之后才投递的，"
            "用户看到的是「重置完屏幕上还留着上一批粒子」。"
            "ack 与界面之间必须显式用 QueuedConnection，让清空帧一定排在它前面"
            % (stale,))

    def test_scene_stays_empty_after_the_queue_drains(self, data):
        s = data["settled"]
        stale = {k: v for k, v in s.items()
                 if k in ("renderer_count", "renderer_colored", "particle_label",
                          "frame_label", "inventory_rows") and v not in (0, "0")}
        if not s["last_ph_data_none"]:
            stale["last_ph_data"] = "还在"
        assert stale == {}, (
            "ack 之后再排空 %.0f ms，这些又被在途帧填回去了（说明 ack 抢在清空帧之前）：%s；"
            "发射次序尾部 %s"
            % (SETTLE_S * 1000, stale, s["order_tail"]))

    def test_device_settings_settle_on_the_coherent_default(self, data):
        # 成对控件（加热开关 + 功率）逐只回位时，先回的开关会拿同伴的旧值推一发；
        # `_resend_device_settings()` 的整批重发保证队列里最后一发是成套的默认值
        s, base = data["settled"], data["baseline"]
        assert _same(s["heater_power_w"], base["heater_power_w"]), (
            "排空后 worker 的加热功率停在 %s W，开机默认是 %s W："
            "恢复默认时开关先回位、把还没回位的功率旧值又推了一遍"
            % (s["heater_power_w"], base["heater_power_w"]))
        assert s["heater_enabled"] == base["heater_enabled"], (
            "排空后加热开关停在 %s，默认 %s"
            % (s["heater_enabled"], base["heater_enabled"]))


class TestDeviceSettingsFollowStartupBaseline:
    """裁决 3：重置 = 连设备/器具设置一起回默认，且默认只有一份真源。"""

    def test_worker_mirrors_back_to_baseline(self, data):
        a = data["after"]
        drift = {k: (v, a["worker_values"][k])
                 for k, v in data["baseline"].items()
                 if not _same(v, a["worker_values"][k])}
        assert drift == {}, "这些设置没回到开机基线（旧值, 重置后）：%s" % drift

    def test_widgets_back_to_snapshot(self, data):
        a = data["after"]
        drift = {k: (v, a["widget_values"][k])
                 for k, v in data["defaults"].items()
                 if not _same(v, a["widget_values"][k])}
        assert drift == {}, "这些控件没回到开机快照（旧值, 重置后）：%s" % drift

    def test_snapshot_covers_the_twisted_controls(self, data):
        # 防"恢复清单漏项"：本用例故意拧过的每一项都必须在清单里，
        # 否则上面两个用例会因为"根本没被要求恢复"而假绿
        missing = TWISTED_CONTROLS - set(data["defaults"])
        assert missing == set(), "拧过但不在恢复清单里的控件：%s" % sorted(missing)


class TestA4PlaceAfterReset:
    def test_can_place_and_step_again(self, data):
        again = data["again"]
        assert again["placed"], "重置后再投放投不进去"
        assert again["frame"] >= 5, "重置后跑不起来，只到 %s" % again["frame"]

    def test_ids_restart_at_boundary_uniquely(self, data):
        again = data["again"]
        expect = list(range(again["n_boundary"],
                            again["n_boundary"] + again["n_engine"]))
        assert again["ids_sorted"] == expect, (
            "重置后 id 没有从 _n_boundary=%d 重新连续分配，实际 %s"
            % (again["n_boundary"], again["ids_sorted"]))


class TestA5LabelsMatchEngine:
    def test_label_matches_engine_and_frame_stats(self, data):
        again = data["again"]
        assert int(again["label"]) == again["n_engine"], (
            "particle_label=%s 但引擎有 %d 个" % (again["label"], again["n_engine"]))
        assert int(again["label"]) == again["n_particles"], (
            "particle_label=%s 但最近一帧 stats['n_particles']=%s"
            % (again["label"], again["n_particles"]))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        _run_child(sys.argv[2])
    else:
        _run_child(None)
