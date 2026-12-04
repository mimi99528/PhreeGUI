"""静止固体投放/落沙的回归测试（不初始化 Taichi 运行时）。

覆盖两处曾经出问题的地方：
  1. add_static_particles 必须在返回前刷新 pid→行号表。否则没有流体、
     step_simulation 提前返回时，worker 对刚投放的 pid 调
     move_static_particles 会报"不在本帧导出集合中"（KMnO4+C 崩溃）。
  2. 落沙必须会侧滑：两层以上的落差会把颗粒推向支撑最低的方向；
     一层台阶保持稳定，不能整块料乱摊。
"""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    from modular_mesh_system.core.taichi_mesh_system import TaichiMeshSystem
    import coupled_chemistry_physics_gui as gui
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - 仅在没有 Taichi/GUI 依赖时跳过
    _IMPORT_ERROR = exc


class _Scalar:
    """模拟 Taichi field 的标量访问 `field[None]`。"""

    def __init__(self, value=0):
        self.value = value

    def __getitem__(self, key):
        return self.value


class _FakeParticleSystem:
    def __init__(self, particle_max=64):
        self.particle_max_num = particle_max
        self.particle_num = _Scalar(0)
        self.fluid_particle_num = 0
        self.m_V0 = 6.4e-9
        self.m_V = np.zeros(particle_max, dtype=np.float32)
        self.material_solid = 2
        self.added = []

    def add_particles(self, object_id, n, pos, *args):
        first = int(self.particle_num[None])
        self.added.append((object_id, int(n), np.asarray(pos).copy()))
        self.particle_num.value = first + int(n)


@unittest.skipIf(_IMPORT_ERROR is not None, f"依赖不可用: {_IMPORT_ERROR}")
class TestAddStaticParticles(unittest.TestCase):
    def _make_mesh(self):
        mesh = TaichiMeshSystem.__new__(TaichiMeshSystem)
        mesh.ps = _FakeParticleSystem(64)
        mesh._capacity = 64
        mesh._static_count = 0
        mesh._static_pid_mask = np.zeros(64, dtype=bool)
        mesh._bind_ctx = lambda: None
        mesh.sync_calls = 0

        def _sync():
            mesh.sync_calls += 1

        mesh.sync_particle_data = _sync
        return mesh

    def test_syncs_identity_table_immediately(self):
        # 没有流体时 step_simulation 会提前返回、不会 sync；投放函数自己
        # 必须同步，否则同一帧的 move_static_particles 找不到 pid。
        mesh = self._make_mesh()
        ids = mesh.add_static_particles(
            np.array([[0.0, 0.1, 0.0]], dtype=np.float64))
        self.assertEqual(ids, [0])
        self.assertEqual(mesh.sync_calls, 1)
        self.assertTrue(mesh._static_pid_mask[0])
        self.assertEqual(mesh._static_count, 1)

    def test_boundary_radius_scales_volume(self):
        # 0.05 mm 晶粒的边界体积 = (0.05/1)³ 个 1 mm 颗粒，而不是一样大。
        mesh = self._make_mesh()
        mesh.add_static_particles(
            np.array([[0.0, 0.1, 0.0]], dtype=np.float64),
            boundary_radius=0.0005)
        scale = (0.0005 / 0.01) ** 3
        self.assertAlmostEqual(
            float(mesh.ps.m_V[0]) / float(mesh.ps.m_V0), scale, places=10)


@unittest.skipIf(_IMPORT_ERROR is not None, f"依赖不可用: {_IMPORT_ERROR}")
class TestSolidSliding(unittest.TestCase):
    SPACING = 0.02
    RADIUS = 0.01
    FLOOR_Y = 4 * RADIUS

    def _make_worker(self):
        mesh = SimpleNamespace(
            boundary_min=np.array([-0.4, 0.0, -0.4], dtype=np.float64),
            boundary_max=np.array([0.4, 1.2, 0.4], dtype=np.float64),
            particle_spacing=self.SPACING,
        )
        moved = {}
        mesh.move_static_particles = (
            lambda moves: moved.update(moves) or len(moves))
        # 物理后端现在是构造注入的（worker 不再揣主窗口），所以直接把假后端给它。
        worker = gui.SimulationWorker(mesh_system=mesh)
        worker.coupled_sim = SimpleNamespace(
            _position_to_cell_id=lambda positions: np.zeros(
                len(positions), dtype=np.int64),
            relocate_solid_inventory=lambda transfers: None,
        )
        return worker, moved

    def _batch(self):
        y0 = self.FLOOR_Y
        positions = {
            0: np.array([0.0, y0, 0.0]),
            1: np.array([0.0, y0 + self.SPACING, 0.0]),
            2: np.array([0.0, y0 + 2.0 * self.SPACING, 0.0]),
        }
        return {
            "ids": [0, 1, 2],
            "phase": "Sulfur",
            "cell_by_pid": {0: 0, 1: 0, 2: 0},
            "initial": {0: 1.0},
            "remaining": {0: 1.0},
            "pos_by_pid": positions,
            "vel_by_pid": {0: 0.0, 1: 0.0, 2: 0.0},
        }

    def test_top_grain_slides_off_two_layer_cliff(self):
        # 0、1 在 x=0 叠两层；旁边一列是空的。顶层颗粒（2）当前支撑面
        # 比旁边低 2 个 spacing → 触发侧滑；中间颗粒只差 1 层 → 稳定。
        worker, moved = self._make_worker()
        batch = self._batch()
        worker._solid_batches = [batch]
        for _ in range(120):
            worker._settle_solids(0.01)
        top = batch["pos_by_pid"][2]
        middle = batch["pos_by_pid"][1]
        self.assertGreater(
            float(np.hypot(top[0], top[2])), 0.01,
            "顶层颗粒没有侧滑出原列")
        self.assertLess(float(top[1]), self.FLOOR_Y + 2.0 * self.SPACING)
        self.assertAlmostEqual(float(middle[0]), 0.0, places=9)
        self.assertAlmostEqual(float(middle[2]), 0.0, places=9)
        self.assertIn(2, moved)


if __name__ == "__main__":
    unittest.main()
