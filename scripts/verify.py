# -*- coding: utf-8 -*-
"""改动后的一键自检三件套：导入自检 → 全量 pytest → headless 真机冒烟。

跑法：
    ./.venv/Scripts/python.exe scripts/verify.py
    ./.venv/Scripts/python.exe scripts/verify.py --skip-smoke   # 只跑前两件

第 3 件走 offscreen Qt + 真 PhreeqcRM + 真 Taichi 后端，跑的是"启动 → 投放 →
推进 60 帧"这条主链路。拆主文件时它是"结构没拆坏"的最低门槛：单测全是 stub，
只有这条路会真的把 Qt 信号表、moveToThread 顺序、后端与化学系统的装配跑一遍。
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
# 脚本在 scripts/ 下，sys.path[0] 就是 scripts/，项目根不在搜索路径里，
# 直接 import 主模块会 ModuleNotFoundError（实测踩过）。
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _run(argv, timeout):
    """在项目根跑一条子命令，回显最后几行，返回 (返回码, 输出)。

    `encoding="utf-8"` 必须显式写：子进程按 PYTHONIOENCODING=utf-8 吐字节，
    而 `text=True` 不带 encoding 时父进程按系统区域编码（这台机器是 GBK）解码，
    输出里只要出现一个中文，读线程就抛 UnicodeDecodeError、stdout 直接变成 None，
    这一步于是"永远 FAIL"，判据失真（实测：403 passed 的那次也被判 FAIL）。
    """
    proc = subprocess.run(argv, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                          capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = [ln for ln in out.splitlines() if ln.strip()][-8:]
    return proc.returncode, out, tail


def check_import():
    """GUI 模块能被 import —— 拆分后 import 环/re-export 漏了会在这一跳暴露。"""
    code, _, tail = _run([PY, "-c", "import coupled_chemistry_physics_gui"], timeout=300)
    for line in tail:
        print("    " + line)
    return code == 0


def check_pytest():
    """全量 pytest（pytest.ini 已排除 vendored 测试目录，不再需要手敲 --ignore）。"""
    code, out, tail = _run([PY, "-m", "pytest"], timeout=3600)
    for line in tail:
        print("    " + line)
    return code == 0


def check_smoke(n_frames=60, init_timeout=180.0, run_timeout=240.0):
    """真机冒烟：建窗 → 等化学就绪 → 投放 27 个盐酸粒子 → 推进到 n_frames 帧。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import numpy as np

    from PySide6.QtWidgets import QApplication

    import coupled_chemistry_physics_gui as gui

    def pump(app, predicate, deadline_s):
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            app.processEvents()
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    app = QApplication.instance() or QApplication(sys.argv)
    window = gui.CoupledSimulationMainWindow()
    worker = window.simulation_worker

    if not pump(app, lambda: getattr(worker, "coupled_sim", None) is not None, init_timeout):
        print("    化学系统在 %.0f s 内没有就绪（coupled_sim 仍是 None）" % init_timeout)
        return False

    mesh = window.mesh_system
    anchor = (np.asarray(mesh.boundary_min, dtype=np.float64)
              + np.asarray(mesh.boundary_max, dtype=np.float64)) * 0.5
    before = int(mesh.current_particle_num)
    window.opengl_widget.particles_requested.emit(anchor.astype(np.float32), 2, 27)
    if not pump(app, lambda: int(mesh.current_particle_num) > before, 30.0):
        print("    粒子没有生成（mesh.current_particle_num 仍是 %d）" % before)
        return False
    print("    投放后粒子数 %d → %d" % (before, int(mesh.current_particle_num)))

    last = {}
    chem_steps = [0]

    def on_stats(stats):
        if stats:
            last.update(stats)
            if stats.get("chemical_step"):
                chem_steps[0] += 1

    worker.simulation_updated.connect(on_stats)
    window.worker_start_requested.emit()
    reached = pump(app, lambda: int(last.get("frame", 0)) >= n_frames, run_timeout)
    print("    frame=%s n_particles=%s 化学步 %d 次 chem_time=%.3f s"
          % (last.get("frame"), last.get("n_particles"), chem_steps[0],
             float(last.get("chem_time", 0.0))))
    reason = last.get("failure_reason")
    if not reached:
        print("    %.0f s 内没跑到 %d 帧（只到 %s 帧）" % (run_timeout, n_frames, last.get("frame")))
        return False
    if reason:
        print("    仿真自报失败：%s" % reason)
        return False
    if int(last.get("n_particles", 0)) <= 0:
        print("    推进后粒子数为 0，投放的粒子没活下来")
        return False
    return True


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-smoke", action="store_true", help="只跑 import + pytest")
    parser.add_argument("--frames", type=int, default=60, help="冒烟要推进的帧数")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):      # Windows 控制台默认 GBK
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    checks = [("import coupled_chemistry_physics_gui", check_import),
              ("pytest（全量）", check_pytest)]
    if not args.skip_smoke:
        checks.append(("headless 冒烟 %d 帧" % args.frames,
                       lambda: check_smoke(args.frames)))

    failed = []
    for index, (name, fn) in enumerate(checks, start=1):
        print("\n[%d] %s" % (index, name))
        ok = False
        try:
            ok = bool(fn())
        except subprocess.TimeoutExpired as exc:
            print("    超时 %.0f s 未返回" % (exc.timeout or 0))
        except Exception as exc:                       # noqa: BLE001 - 自检要把任何异常都算失败
            print("    %s: %s" % (type(exc).__name__, exc))
        print("    → %s" % ("PASS" if ok else "FAIL"))
        if not ok:
            failed.append(name)

    print("\n=== 自检判定 ===")
    print("  " + ("ALL PASS" if not failed else "FAIL: " + "；".join(failed)))
    return 0 if not failed else 1


if __name__ == "__main__":
    code = main(sys.argv[1:])
    # taichi/Qt 的析构在退出时会卡住甚至崩溃，自检结论已经打出来了，直接落退。
    # os._exit 不冲缓冲，重定向到文件/管道时会把输出全丢掉，必须先 flush。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
