# -*- coding: utf-8 -*-
"""两个物理后端的 `clear_all()` 与渲染器的 `reset_particles()`（§3.2-C / §3.2-D）。

清空是"重置"和"删除粒子"两条路的共同底座，判据都很硬：

1. Taichi 后端：清空后引擎行数必须退回 `_n_boundary`（墙还在、用户粒子没了），
   公开数组两个计数都归零，且下一批新粒子的 id **从 `_n_boundary` 重新开始**
   （A4 的实测口径：Taichi 的用户 id 不是从 0 开始）。
   还要钉住"只把 fluid_particle_num 置 0 是不够的"这条 —— 清空后重新投放，
   静止固体掩码必须没残留，否则复用的行号会被画成固体、并躲开压力求解。
2. CPU 后端：清空走 `setNumActiveParticles0(0)` → `reset()` → 邻域搜索，
   判据是引擎自己报的 `numActiveParticles()==0`，不是我们这边的镜像计数。
3. 渲染器：`particle_count` 与 `colored_particle_count` 必须一起归零。只清前者
   时，GUI 的 `n > colored` 门槛（coupled_chemistry_physics_gui.py:5176）在新一批
   上不成立，不会补「无数据」色，而着色渲染门 `colored >= particle_count` 照样放行，
   于是重置后第一批粒子顶着上一批的颜色。

真后端两个类都是 `@pytest.mark.slow`：要 ti.init/CUDA 或真 SPlisHSPlasH 场景。
"""

import unittest

import numpy as np
import pytest

from modular_mesh_system.renderer.opengl_renderer import OpenGLRenderer


def _center(mesh_system) -> np.ndarray:
    """容器几何中心，形状 (1,3)，方便加偏移摆一小排粒子。"""
    lo = np.asarray(mesh_system.boundary_min, dtype=np.float64)
    hi = np.asarray(mesh_system.boundary_max, dtype=np.float64)
    return ((lo + hi) * 0.5)[None, :]


def _row(center, n: int, step: float) -> np.ndarray:
    """沿 x 方向排开的 n 个点（间距 step 米），保证互不重合。"""
    return center + np.column_stack([
        step * np.arange(n, dtype=np.float64),
        np.zeros(n), np.zeros(n)])


class _RendererShell(OpenGLRenderer):
    """不经 GL 上下文的渲染器壳子：只跑需要构造 reset_particles 碰到的字段。

    OpenGLRenderer.__init__ 要 moderngl 上下文（headless CI 里未必有），而
    reset_particles 只做簿记，逐字段自己铺一遍即可。字段清单来自
    opengl_renderer.py:101-115，漏一个就是漏测。
    """

    def __init__(self):
        self.particle_count = 0
        self.colored_particle_count = 0
        self.solid_positions = np.zeros((0, 3), dtype=np.float32)
        self.solid_radii = np.zeros(0, dtype=np.float32)
        self.solid_flame_rgb = np.zeros((0, 3), dtype=np.float32)
        self.solid_burning = np.zeros(0, dtype=bool)
        self.gas_positions = np.zeros((0, 3), dtype=np.float32)
        self.gas_radii = np.zeros(0, dtype=np.float32)


class TestRendererResetParticles(unittest.TestCase):
    def test_clears_both_particle_counters(self):
        r = _RendererShell()
        # 上一批 27 个粒子留下的状态
        r.particle_count = 27
        r.colored_particle_count = 27
        r.reset_particles()
        self.assertEqual(r.particle_count, 0)
        # 这一条才是重点：colored 不清零的话，重置后 5 个新粒子满足不了
        # n(5) > colored(27)，不会补「无数据」色，却仍通过着色渲染门
        self.assertEqual(r.colored_particle_count, 0)
        self.assertGreater(5, r.colored_particle_count,
                           "新批次应当触发 fill_new_particle_colors")

    def test_clears_solid_and_gas_draw_lists(self):
        r = _RendererShell()
        r.solid_positions = np.ones((4, 3), dtype=np.float32)
        r.solid_radii = np.ones(4, dtype=np.float32)
        r.solid_flame_rgb = np.ones((4, 3), dtype=np.float32)
        r.solid_burning = np.ones(4, dtype=bool)
        r.gas_positions = np.ones((9, 3), dtype=np.float32)
        r.gas_radii = np.ones(9, dtype=np.float32)
        r.reset_particles()
        for name in ("solid_positions", "gas_positions", "solid_flame_rgb"):
            self.assertEqual(getattr(r, name).shape[0], 0, "%s 没有清空" % name)
        for name in ("solid_radii", "gas_radii", "solid_burning"):
            self.assertEqual(int(getattr(r, name).size), 0, "%s 没有清空" % name)

    def test_idempotent_when_already_empty(self):
        r = _RendererShell()
        r.reset_particles()
        r.reset_particles()
        self.assertEqual(r.particle_count, 0)
        self.assertEqual(r.colored_particle_count, 0)


def _taichi_available():
    try:
        from modular_mesh_system.core.taichi_mesh_system import TaichiMeshSystem  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.slow
@unittest.skipUnless(_taichi_available(), "taichi 不可用")
class TestTaichiClearAll(unittest.TestCase):
    """真 Taichi 后端：清空 → 引擎行数退回墙粒子数 → 重新投放 id 从墙后开始。"""

    @classmethod
    def setUpClass(cls):
        from modular_mesh_system.core.taichi_mesh_system import TaichiMeshSystem
        cls.ms = TaichiMeshSystem()

    @classmethod
    def tearDownClass(cls):
        cls.ms = None

    def setUp(self):
        ms = type(self).ms
        # 用例之间共享同一个后端实例，所以每个用例开头必须先清干净；
        # 基线容量要在清空之后再取，否则会被上一个用例的残留固体压低
        ms.clear_all()
        self.n_boundary = int(ms._n_boundary)
        self.capacity_before_clear = ms.capacity()

    def _place_lots(self):
        """投一批流体 + 一批静止固体，返回 (流体 ids, 固体 ids)。"""
        ms = type(self).ms
        center = _center(ms)
        fluid_pos = _row(center, 8, 0.005)
        solid_pos = center + np.column_stack([
            np.zeros(5), 0.005 * np.arange(5), 0.005 * np.arange(5)])
        fluid_ids = ms.add_particles(fluid_pos.astype(np.float32), fluid_type=2)
        solid_ids = ms.add_static_particles(solid_pos.astype(np.float32))
        return fluid_ids, solid_ids

    def test_clear_zeroes_engine_rows_and_both_counters(self):
        ms = type(self).ms
        fluid_ids, solid_ids = self._place_lots()
        self.assertEqual(len(fluid_ids), 8)
        self.assertEqual(ms.current_particle_num, 8)
        self.assertEqual(ms.static_particle_count, 5)

        removed = ms.clear_all()

        self.assertEqual(removed, 13)
        self.assertEqual(ms.current_particle_num, 0)
        self.assertEqual(ms.static_particle_count, 0)
        self.assertEqual(int(ms.ps.fluid_particle_num), 0)
        # 墙必须一根没少：清空只删用户行，不是把引擎拆了
        self.assertEqual(int(ms.ps.particle_num[None]), self.n_boundary)
        self.assertEqual(ms._static_count, 0)
        self.assertEqual(len(ms._static_row_by_pid), 0)
        self.assertEqual(ms.capacity(), self.capacity_before_clear)

    def test_reuse_after_clear_restarts_ids_at_boundary(self):
        """清空后重新投放：id 从 `_n_boundary` 重新开始，且不被旧掩码污染。

        `_static_pid_mask` 若没清，这批复用同一批行号的粒子会被 `_export_static`
        认成静止固体（画成固体、且躲开流体压力求解）。
        """
        ms = type(self).ms
        self._place_lots()
        ms.clear_all()

        new_ids = ms.add_particles(
            _row(_center(ms), 3, 0.006).astype(np.float32), fluid_type=3)

        self.assertEqual(new_ids, [self.n_boundary, self.n_boundary + 1,
                                   self.n_boundary + 2],
                         "Taichi 的用户粒子 id 应当从墙粒子数开始重新分配")
        self.assertEqual(ms.current_particle_num, 3)
        self.assertEqual(ms.static_particle_count, 0,
                         "旧的静止固体掩码残留，把新流体粒子当成固相导出了")
        self.assertEqual(ms.particle_types[:3].tolist(), [3, 3, 3],
                         "复用同一批行号后，按 id 存流体类型这条通道失效")

    def _wall_positions(self):
        """墙粒子的位置，按 **pid** 排好序返回（行序每帧被 sort 打乱）。

        pid < `_n_boundary` 就是墙：墙是初始化时的第 0 段，pid = 当时的行号，
        之后 pid 跟着粒子搬、永不改变。所以按 pid 索引就能跨任意 sort 对齐。
        """
        ms = type(self).ms
        n = int(ms.ps.particle_num[None])
        pids = ms.ps.pid.to_numpy()[:n].astype(np.int64)
        pos = ms.ps.x.to_numpy()[:n]
        wall = pids < ms._n_boundary
        return pos[wall][np.argsort(pids[wall])]

    def test_clear_after_stepping_keeps_only_the_wall(self):
        """跑过物理步再清空 —— 旧版"把 particle_num 切回 _n_boundary"漏的那条。

        `solver.step()` 开头就调 `ps.initialize_particle_system()` → counting_sort
        按网格格重排**全部**行，一两帧之后用户粒子的行号已经散进墙段里。截断
        行段砍掉的是随机 13 行（多半是墙），留下的还是那 13 个用户粒子：
        实测投 8+5 跑两步后截断，sync 出来仍是 8 个流体 + 5 个静止固体。
        未跑物理步时截断"碰巧"正确，所以旧用例（投放后立刻清空）是绿的。
        """
        ms = type(self).ms
        fluid_ids, solid_ids = self._place_lots()
        wall_before = self._wall_positions()

        ms.step_simulation()
        ms.step_simulation()

        # 前置条件：物理确实跑了、行序确实乱过，否则这条退化成上一条用例
        self.assertEqual(ms.current_particle_num, 8)
        self.assertEqual(ms.static_particle_count, 5)
        n_now = int(ms.ps.particle_num[None])
        pids_now = ms.ps.pid.to_numpy()[:n_now].astype(np.int64)
        self.assertFalse(np.array_equal(pids_now, np.arange(n_now)),
                         "跑过两步却仍是行序=pid 序，说明物理步没生效，这条用例失去意义")

        removed = ms.clear_all()

        self.assertEqual(removed, 13)
        self.assertEqual(ms.current_particle_num, 0)
        self.assertEqual(ms.static_particle_count, 0)
        self.assertEqual(int(ms.ps.fluid_particle_num), 0)
        self.assertEqual(int(ms.ps.particle_num[None]), self.n_boundary)
        # 墙一段不少、一处不挪：清空只删用户行，剩下的行必须正好是墙
        self.assertEqual(len(self._wall_positions()), self.n_boundary)
        self.assertTrue(np.array_equal(self._wall_positions(), wall_before),
                        "清空搬动了墙粒子（或把用户粒子当成了墙）")
        self.assertEqual(ms.capacity(), self.capacity_before_clear)

    def test_clear_twice_is_safe(self):
        ms = type(self).ms
        ms.clear_all()
        self.assertEqual(ms.clear_all(), 0)
        self.assertEqual(int(ms.ps.particle_num[None]), self.n_boundary)


def _cpu_available():
    try:
        from modular_mesh_system.utils.config import CONFIG
        if not bool(getattr(CONFIG, "PYSPLISH_AVAILABLE", False)):
            return False
        from modular_mesh_system.core.mesh_system import MeshSystem  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.slow
@unittest.skipUnless(_cpu_available(), "PySPlisHSPlasH 不可用")
class TestCpuClearAll(unittest.TestCase):
    """真 SPlisHSPlasH：判据用引擎自己的 numActiveParticles，不用我们的镜像。"""

    @classmethod
    def setUpClass(cls):
        from modular_mesh_system.core.mesh_system import MeshSystem
        cls.ms = MeshSystem()

    @classmethod
    def tearDownClass(cls):
        cls.ms = None

    def test_clear_reports_zero_from_engine(self):
        ms = type(self).ms
        ms.clear_all()
        ids = ms.add_particles(
            _row(_center(ms), 6, 0.02).astype(np.float32), fluid_type=1)
        self.assertEqual(len(ids), 6)
        self.assertEqual(ms.current_particle_num, 6)
        self.assertEqual(int(ms.pysplish_fluid_model.numActiveParticles()), 6)

        removed = ms.clear_all()

        self.assertEqual(removed, 6)
        self.assertEqual(int(ms.pysplish_fluid_model.numActiveParticles()), 0,
                         "引擎侧没清空（reset/邻域搜索没生效）")
        self.assertEqual(ms.current_particle_num, 0)
        self.assertEqual(ms._skip_physics_count, 0,
                         "add_particles 的稳定期没清，重置后第一帧物理会被跳过")
        self.assertEqual(ms.current_frame, 0)

    def test_reuse_after_clear(self):
        """清空后必须还能再投：CPU 后端的 id 恒等于行号（z-sort 已断言关闭）。"""
        ms = type(self).ms
        ms.clear_all()
        ids = ms.add_particles(
            _row(_center(ms), 4, 0.02).astype(np.float32), fluid_type=1)
        self.assertEqual(ids, [0, 1, 2, 3])
        self.assertEqual(int(ms.pysplish_fluid_model.numActiveParticles()), 4)
        self.assertEqual(ms.clear_all(), 4)


if __name__ == "__main__":
    unittest.main()
