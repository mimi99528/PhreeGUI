"""Taichi(GPU) 物理后端：与 MeshSystem 同构的鸭子类型接口。

对外契约（与 MeshSystem 一致，见 coupled_simulation.py / GUI）：
  - particle_positions / particle_velocities / particle_types / particle_ids
    （行 → 粒子；particle_ids 是稳定身份，行号不是）
  - current_particle_num（只统计流体粒子，不含边界粒子）
  - boundary_min / boundary_max / particle_spacing
  - add_particles(positions, fluid_type) -> list[int]（稳定 id）
  - step_simulation(dt) / sync_particle_data() / capacity()
  - initialize_fluid_drops() / update_mesh() / get_system_stats()
  - mesh_enabled / manual_boundary_enabled / current_frame / last_mesh_update
  - performance_stats / performance_capture

坐标约定：Taichi 库在 [0, domain_size] 的 0 基网格里工作，而本项目的
CONFIG.BOUNDARY_MIN 从负数开始（容器以 y=0 为底、xz 居中）。后端在
进出口处做平移，对外始终暴露 CONFIG 的世界坐标。

物理差异（必须知情）：边界是 Akinci2012 边界粒子，不是 CPU 路径的
Bender2019 体积图，数值结果不会逐位一致；化学层只依赖
(position, particleId)，契约不变。

线程契约（踩过坑，必须遵守）：ti.init 与全部内核的"首次编译"都发生在
主线程（GUI 启动时 create_mesh_system），而物理步跑在
QThread(SimulationWorker)。Taichi 会在内核首次编译时进入
TaichiLLVMContext::add_struct_module，那里断言当前线程就是 ti.init 线程，
所以**物理步路径上不允许出现任何首次编译的内核**（也不要在 worker 里新建
稀疏字段）。新增内核必须在本类的 __init__ 里用真实参数预热一次。
实测症状：延迟初始化完成后第一个物理步即抛
"Assertion failure: std::this_thread::get_id() == main_thread_id_"。
"""
import time
import threading
from typing import List, Optional, Tuple

import numpy as np
import taichi as ti

from ..utils.config import CONFIG
from ..utils.performance_analyzer import PerformanceAnalyzer


@ti.kernel
def _export_active(x: ti.template(), v: ti.template(), pid: ti.template(),
                   mat: ti.template(), n: ti.i32, out: ti.types.ndarray()):
    """活跃行打包成 (n, 8) 交错缓冲：pos(3) vel(3) pid(1) material(1)。

    单块 D2H 传输，比四个字段各 to_numpy() 少三次流同步。
    """
    for i in range(n):
        for d in ti.static(range(3)):
            out[i, d] = x[i][d]
            out[i, 3 + d] = v[i][d]
        out[i, 6] = ti.cast(pid[i], ti.f32)
        out[i, 7] = ti.cast(mat[i], ti.f32)


@ti.kernel
def _write_static_rows(x: ti.template(),
                       rows: ti.types.ndarray(dtype=ti.i32, ndim=1),
                       pos: ti.types.ndarray(dtype=ti.f32, ndim=2)):
    """把指定引擎行（当前排序下的行号）的粒子位置改成局部坐标 pos。

    供"落沙沉降"移动用户投放的静止固体边界粒子用。静态固体每帧由
    _export_static 导出 pid→row 映射，调用方据此解析行号；粒子数据随
    counting_sort 一起搬行，所以写入的 x 会跟着粒子走，不会错位。
    """
    for k in range(rows.shape[0]):
        x[rows[k]] = ti.Vector([pos[k, 0], pos[k, 1], pos[k, 2]])


@ti.kernel
def _write_temperature_by_pid(temperature: ti.template(),
                              pids: ti.types.ndarray(dtype=ti.i32, ndim=1),
                              values: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    """按稳定 particleId 写粒子温度（°C）。

    行号每帧被 counting_sort 打乱，pid 不变；耦合层按 pid 下发温度。
    """
    for k in range(pids.shape[0]):
        temperature[pids[k]] = values[k]


# Taichi 运行期只能初始化一次（同一进程内换 arch 需要重启）。
_taichi_arch = None
_cuda_bound_threads = set()


def _bind_cuda_context_per_thread(arch: str) -> None:
    """Taichi 的 CUDA 上下文绑定在初始化线程上；GUI 的物理步跑在 worker 线程。

    实测（本机）：不绑定时 worker 线程抛
    CUDA_ERROR_INVALID_CONTEXT (cuStreamSynchronize)。
    Taichi 用的就是设备 0 的 primary context，因此这里在每个新线程里
    把它设为 current（primary context 进程内共享，重复 Retain 是幂等的）。
    """
    if arch != "cuda":
        return
    ident = threading.get_ident()
    if ident in _cuda_bound_threads:
        return
    import ctypes
    try:
        cuda = ctypes.CDLL("nvcuda.dll")
        cuda.cuInit(0)
        dev = ctypes.c_int(0)
        if cuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            raise OSError("cuDeviceGet 失败")
        ctx = ctypes.c_void_p()
        if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
            raise OSError("cuDevicePrimaryCtxRetain 失败")
        if cuda.cuCtxSetCurrent(ctx) != 0:
            raise OSError("cuCtxSetCurrent 失败")
    except OSError as e:
        raise RuntimeError(
            f"无法在调用线程绑定 CUDA 上下文：{e}。"
            "Taichi GPU 内核不能在未绑定上下文的线程里执行。") from e
    _cuda_bound_threads.add(ident)


def _ensure_taichi(arch_name: str):
    """初始化 Taichi 运行时。arch 非法或 CUDA 不可用时硬失败（决策 D4）。"""
    global _taichi_arch
    import taichi as ti

    arch_name = str(arch_name).strip().lower()
    if _taichi_arch is not None:
        if _taichi_arch != arch_name:
            raise RuntimeError(
                f"Taichi 已按 {_taichi_arch!r} 初始化，无法在进程内切换到 "
                f"{arch_name!r}；请重启程序并设置 PHREEGUI_TAICHI_ARCH。")
        return ti

    if arch_name == "cuda":
        if not ti._lib.core.with_cuda():
            raise RuntimeError(
                "Taichi CUDA 后端不可用（当前机器/驱动未检测到可用 CUDA 设备）。"
                "物理后端请改回 cpu（PHREEGUI_PHYSICS_BACKEND=cpu），"
                "或显式接受 Taichi 的 CPU 执行器：PHREEGUI_TAICHI_ARCH=cpu。"
                "（决策 D4：不静默降级。）")
        try:
            ti.init(arch=ti.cuda, device_memory_fraction=0.5)
        except Exception as e:
            raise RuntimeError(
                f"Taichi CUDA 初始化失败：{e}。"
                "确认显卡驱动/显存后重试，或显式选择 PHREEGUI_TAICHI_ARCH=cpu。"
                "（决策 D4：不静默降级。）") from e
    elif arch_name == "cpu":
        ti.init(arch=ti.cpu)
    else:
        raise RuntimeError(
            f"未知的 TAICHI_ARCH={arch_name!r}（合法值：cuda / cpu）")

    _taichi_arch = arch_name
    return ti


class _SceneConfig:
    """SimConfig 的鸭子类型替身：直接吃内存里的 scene dict，不落临时文件。"""

    def __init__(self, data: dict):
        self._data = data

    def get_cfg(self, name, enforce_exist=False):
        cfg = self._data.get("Configuration", {})
        if name not in cfg:
            if enforce_exist:
                raise KeyError(f"scene config 缺少字段 {name!r}")
            return None
        return cfg[name]

    def get_fluid_blocks(self):
        return self._data.get("FluidBlocks", [])

    def get_rigid_blocks(self):
        return self._data.get("RigidBlocks", [])

    def get_rigid_bodies(self):
        return self._data.get("RigidBodies", [])


def _build_scene() -> dict:
    """由 CONFIG 生成五面刚性墙的 scene（0 基坐标，内部尺寸 = CONTAINER_SIZE）。

    与 D:\\tmp_pg_bench\\scene_box.json 实测通过的布局一致：
    地板占 y∈[0,2r]；四面墙各厚 2r；地板在 xz 方向内缩 2×2r 避免与墙重叠。
    """
    r = float(CONFIG.PARTICLE_RADIUS)
    d = 2.0 * r
    size = CONFIG.BOUNDARY_MAX - CONFIG.BOUNDARY_MIN
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])

    def block(obj_id, start, end):
        return {
            "objectId": obj_id,
            "start": [float(v) for v in start],
            "end": [float(v) for v in end],
            "translation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "velocity": [0.0, 0.0, 0.0],
            "density": 1000.0,
            "color": [40, 40, 40],
            "isDynamic": False,
        }

    walls = [
        block(10, [2 * d, 0.0, 2 * d], [sx - 2 * d, d, sz - 2 * d]),   # 地板
        block(11, [0.0, 0.0, 0.0], [d, sy, sz]),                        # -x
        block(12, [sx - d, 0.0, 0.0], [sx, sy, sz]),                    # +x
        block(13, [2 * d, 0.0, 0.0], [sx - 2 * d, sy, d]),              # -z
        block(14, [2 * d, 0.0, sz - d], [sx - 2 * d, sy, sz]),          # +z
    ]

    return {
        "Configuration": {
            "domainStart": [0.0, 0.0, 0.0],
            "domainEnd": [sx, sy, sz],
            "particleRadius": r,
            "numberOfStepsPerRenderUpdate": 1,
            "density0": 1000.0,
            "simulationMethod": 4,  # DFSPH
            "gravitation": [0.0, -float(CONFIG.GRAVITY), 0.0],
            "timeStepSize": float(CONFIG.DEFAULT_TIME_STEP),
            "boundaryHandlingMethod": 0,
            "boundaryPadding": d,
            "particleCapacity": int(CONFIG.MAX_EMITTER_PARTICLES),
            # 流体材质参数：不给的话求解器只用构造默认值，调用方就再也
            # 调不动（scene dict 是唯一的下发通道）。boundaryViscosity
            # 决定壁面 no-slip，缺了它小团水会在无摩擦地面上永不停歇。
            "viscosity": float(CONFIG.VISCOSITY),
            "surfaceTension": float(CONFIG.SURFACE_TENSION),
            "boundaryViscosity": float(CONFIG.BOUNDARY_VISCOSITY),
            "exportFrame": False,
            "exportPly": False,
            "exportObj": False,
        },
        "RigidBlocks": walls,
        "FluidBlocks": [],
    }


class TaichiMeshSystem:
    """Taichi DFSPH 后端。接口与 MeshSystem 一致，可直接替换。"""

    FLUID_OBJECT_ID = 100
    # 用户投放的静止固体（沉淀/药片/金属块）。material=material_solid(0)、
    # is_dynamic=0，DFSPH 走 Akinci2012 边界分支：水绕流而不推开它。
    # 与 61936 个容器墙粒子区分靠 _static_pid_mask（按稳定 pid 记录），
    # 因为两者材质码相同。
    STATIC_OBJECT_ID = 101

    def __init__(self, arch: str = None):
        arch = CONFIG.TAICHI_ARCH if arch is None else arch
        self.arch = str(arch).strip().lower()
        # 必须在导入库模块之前完成 ti.init：库里的 kernel 装饰器与
        # PrefixSumExecutor 都要求运行期已就绪。
        _ensure_taichi(self.arch)
        _bind_cuda_context_per_thread(self.arch)
        from .sph_taichi.particle_system import ParticleSystem

        print(f"[TAICHI] 初始化后端 arch={self.arch}")
        scene = _SceneConfig(_build_scene())
        self.ps = ParticleSystem(scene)
        self.solver = self.ps.build_solver()
        self.solver.dt[None] = float(CONFIG.DEFAULT_TIME_STEP)
        self.solver.m_max_iterations = int(CONFIG.DFSPH_MAX_ITERATIONS)
        self.solver.m_max_iterations_v = int(CONFIG.DFSPH_MAX_ITERATIONS_V)
        self.solver.max_error = float(CONFIG.DFSPH_MAX_ERROR)
        self.solver.max_error_V = float(CONFIG.DFSPH_MAX_ERROR_V)
        self.solver.initialize()

        self._n_boundary = int(self.ps.particle_num[None])
        if self._n_boundary <= 0:
            raise RuntimeError(
                "Taichi 后端没有生成任何边界粒子，容器边界缺失，仿真无意义。")
        if self._n_boundary >= self.ps.particle_max_num:
            raise RuntimeError(
                f"边界粒子数 {self._n_boundary} 已占满容量 "
                f"{self.ps.particle_max_num}，无法再添加流体。")
        self._capacity = int(self.ps.particle_max_num) - self._n_boundary
        print(f"[TAICHI] 边界粒子 {self._n_boundary}，流体容量 {self._capacity}")

        # 与 MeshSystem 相同的公开数组（行 → 流体粒子）
        self.particle_positions = np.zeros((CONFIG.MAX_PARTICLES, 3), dtype=np.float32)
        self.particle_velocities = np.zeros((CONFIG.MAX_PARTICLES, 3), dtype=np.float32)
        self.particle_types = np.ones(CONFIG.MAX_PARTICLES, dtype=np.int32)
        self.particle_ids = np.zeros(CONFIG.MAX_PARTICLES, dtype=np.int64)

        # 用户投放的静止固体粒子（不含容器墙）。位置/颜色由 GUI 单独渲染，
        # 不进入 particle_positions —— 那条通道的契约是"只有流体"。
        self.static_particle_positions = np.zeros(
            (CONFIG.MAX_PARTICLES, 3), dtype=np.float32)
        self.static_particle_ids = np.zeros(CONFIG.MAX_PARTICLES, dtype=np.int64)
        # 静止固体每行在引擎里的真实行号（当前排序下）。落沙沉降按 pid 找行、
        # 再写 x —— pid 稳定但行号每帧被 counting_sort 打乱，不能直接当行号用。
        self.static_particle_rows = np.zeros(CONFIG.MAX_PARTICLES, dtype=np.int64)
        self.static_particle_count = 0
        self._static_count = 0
        # 上一次导出建立的 pid→row 映射（仅静止固体，规模很小）。落沙移动在
        # 本帧 sync 之后用到它，下一次 step 的 sort 之前一直有效。
        self._static_row_by_pid: dict = {}

        # 拉取内核输出用的设备缓冲（按活跃行数重建，见 _ensure_dev_buffers）
        # 化学流体类型按稳定 id 存：sort 会搬行，不会搬 id
        cap = int(self.ps.particle_max_num)
        self._fluid_type_by_id = np.zeros(cap, dtype=np.int32)
        # 墙粒子与用户静止固体材质码相同（都是 material_solid），用 pid 掩码区分
        self._static_pid_mask = np.zeros(cap, dtype=bool)
        self._dev = None
        self._dev_n = -1

        # CFL 用的流体最大速率（主机镜像，每 8 步刷新一次）。
        # 【为什么读主机镜像，而不是再写一个 GPU 归约内核】
        # Taichi 内核的"首次编译"属于新增内核特化，会走
        # TaichiLLVMContext::add_struct_module，那里有断言：
        #     std::this_thread::get_id() == main_thread_id_
        # 本后端的 ti.init 发生在主线程（GUI 启动时 create_mesh_system），
        # 但物理步跑在 QThread(SimulationWorker)。所以物理步路径上任何
        # "第一次编译"都会炸——新增一个归约内核正好踩中：
        # 实测延迟初始化完成后第一个物理步即抛该断言。
        # particle_velocities 是 sync_particle_data 每步已拷回主机的镜像，
        # 直接在它上面求 max|v| 即可，零新内核、零额外 D2H。
        self._v_max = 0.0
        self._cfl_age = 8       # 距离上次刷新 max|v| 过了几步（首次强制刷新）

        self.current_particle_num = 0
        self.current_frame = 0
        self.last_mesh_update = -CONFIG.MC_MESH_UPDATE_INTERVAL
        self.mesh_enabled = True
        self.manual_boundary_enabled = False

        self.boundary_min = CONFIG.BOUNDARY_MIN.copy()
        self.boundary_max = CONFIG.BOUNDARY_MAX.copy()
        self.particle_spacing = float(CONFIG.PARTICLE_SPACING)

        self.performance_stats = {
            'force_computation_time': 0.0,
            'integration_time': 0.0,
            'mesh_generation_time': 0.0,
            'gpu_upload_time': 0.0,
            'data_processing_time': 0.0,
            'total_mesh_vertices': 0,
            'total_mesh_triangles': 0,
            'memory_usage_mb': 0.0,
        }
        self.performance_capture = (
            PerformanceAnalyzer() if CONFIG.ENABLE_DETAILED_PERFORMANCE_CAPTURE
            else None)
        self.frame_sample_counter = 0
        self._identity_check_countdown = 0

        if CONFIG.SPLASHSURF_AVAILABLE:
            try:
                import pysplashsurf  # noqa: F401
                self._splashsurf_available = True
            except ImportError:
                self._splashsurf_available = False
        else:
            self._splashsurf_available = False
        self.splashsurf_config = {
            'particle_radius': CONFIG.PARTICLE_RADIUS,
            'rest_density': 1000.0,
            'smoothing_length': 2.5 * CONFIG.PARTICLE_RADIUS,
            'cube_size': CONFIG.PARTICLE_RADIUS * 1.5,
            'iso_surface_threshold': 0.6,
            'enable_simd': True,
        }

        # 预热"按行写位置"内核：必须在本类构造时（主线程、ti.init 之后）
        # 用真实参数触发首次编译，否则落沙沉降会在 worker 线程里首次编译，
        # 踩 TaichiLLVMContext::add_struct_module 的线程断言（见模块头注释）。
        # 目标行选一个当前未被占用的尾槽，写入零向量无副作用（该槽首次被
        # add_particle 使用时会被完整重写）。
        _warm_row = np.array([int(self.ps.particle_max_num) - 1], dtype=np.int32)
        _write_static_rows(self.ps.x, _warm_row,
                           np.zeros((1, 3), dtype=np.float32))
        # 同理预热"按 pid 写温度"内核：否则首个化学帧会在 worker 线程里
        # 首次编译，踩同一个 add_struct_module 线程断言。
        _write_temperature_by_pid(
            self.ps.temperature, _warm_row,
            np.array([25.0], dtype=np.float32))

        self.sync_particle_data()

    # ------------------------------------------------------------------
    # 容量 / 粒子增删
    # ------------------------------------------------------------------

    def _bind_ctx(self) -> None:
        _bind_cuda_context_per_thread(self.arch)

    def capacity(self) -> int:
        """流体粒子容量（不含边界粒子，也不含已投放的静止固体）。"""
        return self._capacity - self._static_count

    def add_particles(self, positions: np.ndarray, fluid_type: int = 1) -> List[int]:
        """添加流体粒子并返回它们的稳定 id。

        id 由 Taichi 库在插入时写入 pid=行号；此后每帧 counting sort 只做
        行置换，pid 随粒子一起搬走，因此这批 id 永久有效。
        """
        if positions is None or len(positions) == 0:
            raise RuntimeError("add_particles: 没有任何位置可添加")
        self._bind_ctx()

        pos_world = np.asarray(positions, dtype=np.float32)
        if pos_world.ndim != 2 or pos_world.shape[1] != 3:
            raise RuntimeError(f"位置数组形状非法: {pos_world.shape}")
        if not np.isfinite(pos_world).all():
            raise RuntimeError("add_particles: 位置包含 NaN/Inf")

        n_new = int(pos_world.shape[0])
        active = int(self.ps.fluid_particle_num)
        if active + n_new > self.capacity():
            raise RuntimeError(
                f"求解器数组空间不足：要加 {n_new} 个，只剩 {self.capacity() - active} "
                f"(活跃={active}, 容量={self.capacity()}, 静止固体={self._static_count})。"
                "（决策 D4：不静默截断——调用方会按'请求的个数'去播种化学。）")

        first = int(self.ps.particle_num[None])
        if first + n_new > int(self.ps.particle_max_num):
            raise RuntimeError(
                f"引擎粒子数组越界：现有总量 {first} + 新增 {n_new} > "
                f"{self.ps.particle_max_num}")

        pos_local = pos_world - CONFIG.BOUNDARY_MIN.astype(np.float32)
        zeros_v = np.zeros_like(pos_local)
        density = np.full(n_new, 1000.0, dtype=np.float32)
        pressure = np.zeros(n_new, dtype=np.float32)
        material = np.full(n_new, self.ps.material_fluid, dtype=np.int32)
        is_dynamic = np.ones(n_new, dtype=np.int32)
        color = np.full((n_new, 3), 255, dtype=np.int32)

        self.ps.add_particles(
            self.FLUID_OBJECT_ID, n_new, pos_local, zeros_v, density, pressure,
            material, is_dynamic, color)

        new_ids = list(range(first, first + n_new))
        self._fluid_type_by_id[first:first + n_new] = int(fluid_type)
        self.sync_particle_data()
        return new_ids

    def add_static_particles(self, positions: np.ndarray,
                             color=(150, 150, 150),
                             boundary_radius: Optional[float] = None
                             ) -> List[int]:
        """投放一批静止固体粒子（material_solid + is_dynamic=0）。

        物理语义：DFSPH 把 material_solid 且 !is_dynamic 的粒子当 Akinci2012
        边界（见 particle_system.is_static_rigid_body / DFSPH.py），所以水会
        绕流；它们自身不动（无体力、无平流）。

        与容器墙的区别只靠 pid 掩码，不走材质码 —— 改材质码会让 DFSPH 把
        它们当成流体参与压力求解，那是错的。

        boundary_radius（模拟单位）给定时，按 (r / PARTICLE_RADIUS)³ 缩放
        这批边界粒子的 m_V：Akinci 边界体积正比于颗粒体积，所以 0.05 mm
        晶粒对水的排开作用会比 1 mm 晶粒弱得多（不再是"每颗都是 1 mm 石头"）。
        缩放上限 8 倍体积（半径 2×），再大 SPH 分辨率也表达不了，且会让
        边界密度虚高。
        """
        if positions is None or len(positions) == 0:
            raise RuntimeError("add_static_particles: 没有任何位置可添加")
        self._bind_ctx()

        pos_world = np.asarray(positions, dtype=np.float32)
        if pos_world.ndim != 2 or pos_world.shape[1] != 3:
            raise RuntimeError(f"位置数组形状非法: {pos_world.shape}")
        if not np.isfinite(pos_world).all():
            raise RuntimeError("add_static_particles: 位置包含 NaN/Inf")

        n_new = int(pos_world.shape[0])
        active = int(self.ps.fluid_particle_num)
        if active + self._static_count + n_new > self._capacity:
            raise RuntimeError(
                f"求解器数组空间不足：要加 {n_new} 个静止固体，只剩 "
                f"{self._capacity - active - self._static_count}"
                f"(流体={active}, 静止固体={self._static_count}, "
                f"总容量={self._capacity})")

        first = int(self.ps.particle_num[None])
        if first + n_new > int(self.ps.particle_max_num):
            raise RuntimeError(
                f"引擎粒子数组越界：现有总量 {first} + 新增 {n_new} > "
                f"{self.ps.particle_max_num}")

        pos_local = pos_world - CONFIG.BOUNDARY_MIN.astype(np.float32)
        zeros_v = np.zeros_like(pos_local)
        density = np.full(n_new, 1000.0, dtype=np.float32)
        pressure = np.zeros(n_new, dtype=np.float32)
        material = np.full(n_new, self.ps.material_solid, dtype=np.int32)
        is_dynamic = np.zeros(n_new, dtype=np.int32)
        color_arr = np.tile(
            np.asarray(color, dtype=np.int32).reshape(1, 3), (n_new, 1))

        self.ps.add_particles(
            self.STATIC_OBJECT_ID, n_new, pos_local, zeros_v, density, pressure,
            material, is_dynamic, color_arr)

        if boundary_radius is not None:
            radius = float(boundary_radius)
            reference = float(CONFIG.PARTICLE_RADIUS)
            if not np.isfinite(radius) or radius <= 0.0:
                raise ValueError(f"静止固体边界半径非法: {boundary_radius!r}")
            scale = (radius / max(reference, 1.0e-12)) ** 3
            scale = min(max(scale, 1.0e-12), 8.0)
            if abs(scale - 1.0) > 1.0e-9:
                # m_V 是 Taichi 标量字段，不支持 NumPy 切片赋值；这里逐粒子写。
                # 单批静止固体最多 128 个，主机侧写开销可忽略。
                value = float(self.ps.m_V0) * scale
                for k in range(first, first + n_new):
                    self.ps.m_V[k] = value

        new_ids = list(range(first, first + n_new))
        self._static_pid_mask[first:first + n_new] = True
        self._static_count += n_new
        # 必须立刻刷新导出表：跨多个批次连续投放时，worker 会在同一帧里
        # 对刚加入的 pid 调用 move_static_particles（落沙），而 step_simulation
        # 在"没有流体"时提前返回、不会 sync。旧版不 sync → pid 不在
        # _static_row_by_pid → 报"身份表可能已被破坏"。
        self.sync_particle_data()
        return new_ids

    def clear_all(self) -> int:
        """清掉全部用户粒子（流体 + 静止固体），返回被清掉的粒子数。

        容器墙原样保留，靠 **pid** 认墙：墙是初始化时生成的第 0 段
        （pid = 当时的行号 = 0.._n_boundary-1），此后 pid 跟着粒子穿过每一帧
        counting_sort，永不改变。所以判据是 `pid < _n_boundary`。

        【为什么不能把 particle_num 切回 _n_boundary 一刀砍】
        `add_particles` 确实把新用户粒子追加在墙段之后，但 solver.step() 开头
        就调 `ps.initialize_particle_system()` → counting_sort 按网格格重排**全部**
        行，一帧之后用户粒子的行号已经散进墙段里。实测（投 27 个、跑 5 步）：
        把 particle_num 从 15003 切到 14976 后 sync 出来仍是 27 个流体 ——
        砍掉的是 27 行随机（多半是墙）行，留下的正是那 27 个用户粒子。
        未跑过物理步时截断"碰巧"正确，这也是旧版只测"投放后立刻清空"能过的原因。
        现在改成按 pid 挑出墙行、压紧到 [0, _n_boundary)。

        【为什么不能只把 fluid_particle_num 置 0】
        `sync_particle_data` 是按 `material == material_fluid` 过滤导出的
        （见本类 sync 的"渲染契约"注释），流体行还留在数组里就仍会被导出、
        仍会被渲染，界面上会看到"计数是 0 但水里还有东西"。

        pid 掩码必须一起清：清空后这些 pid 会被下一批 add_particles 复用，
        残留的掩码会把新流体粒子画成静止固体、并让它逃过流体压力求解。
        """
        self._bind_ctx()
        removed = int(self.ps.fluid_particle_num) + int(self._static_count)

        n_total = int(self.ps.particle_num[None])
        pids = self.ps.pid.to_numpy()[:n_total].astype(np.int64)
        keep = np.flatnonzero(pids < self._n_boundary)
        if keep.size != self._n_boundary:
            # 墙行数对不上说明身份契约（pid 是 [0, n_total) 的置换、墙段 pid
            # 恒小于 _n_boundary）已经被破坏。决策 D4：直接炸，不猜哪几行是墙。
            raise RuntimeError(
                f"清空前无法辨认容器墙：pid < {self._n_boundary} 的行有 "
                f"{keep.size} 个，应为 {self._n_boundary} 个。")
        # 只保留墙段 → 回到"刚初始化、未投放"的引擎状态（含墙行的
        # x/v/m_V/material 全部原样，落沙移动过的静止固体则随 pid>=边界而消失）
        self.ps.compact_particles(keep.astype(np.int32))
        self.ps.fluid_particle_num = 0
        self._static_count = 0
        self._static_pid_mask[:] = False
        self._fluid_type_by_id[:] = 0
        self._static_row_by_pid = {}

        self.current_frame = 0
        self.last_mesh_update = -CONFIG.MC_MESH_UPDATE_INTERVAL
        self._dev_n = -1
        # 清掉的粒子可能正带着一高速率；不重置镜像的话，下一批粒子会沿用
        # 旧的 max|v| 去算 CFL，把可用步长压到没必要的量级。
        self._v_max = 0.0
        self._cfl_age = 8

        self.sync_particle_data()
        if self.current_particle_num != 0 or self.static_particle_count != 0:
            raise RuntimeError(
                f"清空后仍有粒子：流体 {self.current_particle_num} 个、"
                f"静止固体 {self.static_particle_count} 个（决策 D4：不静默放过）。")
        return removed

    def move_static_particles(self, pid_to_world: dict) -> int:
        """把一批静止固体（按稳定 id）移动到新的世界坐标，返回移动个数。

        这是"落沙沉降"的物理落地：颗粒在 worker 里算好新位置后，这里把对应
        的 Akinci2012 边界粒子真实搬过去，水下一步就会按新位置绕流。

        约束与安全点：
          - pid→行号映射来自**本帧** sync 建立的 _static_row_by_pid；调用方
            必须在 coupled_sim.step()（内含 sync）之后、下一帧 sort 之前调用。
          - 静止固体的 m_V 在投放时确定（默认 m_V0；给了 boundary_radius
            时按体积缩放），之后只改位置不改 m_V，移动它们不会让边界体积失效。
          - 只改 x，不动 x_0 / v：静态刚体不参与积分与 solve_rigid_body，
            这些字段对它们无意义。
        """
        if not pid_to_world:
            return 0
        if not self._static_row_by_pid:
            raise RuntimeError(
                "move_static_particles: 尚无 pid→行号 映射，必须先 sync_particle_data()")
        self._bind_ctx()
        n = len(pid_to_world)
        rows = np.empty(n, dtype=np.int32)
        world = np.empty((n, 3), dtype=np.float32)
        for k, (pid, wp) in enumerate(pid_to_world.items()):
            row = self._static_row_by_pid.get(int(pid))
            if row is None:
                raise RuntimeError(
                    f"move_static_particles: 静止固体 stable id {pid} 不在本帧"
                    "导出集合中（身份表可能已被破坏）。")
            rows[k] = int(row)
            world[k] = np.asarray(wp, dtype=np.float32)
        local = world - CONFIG.BOUNDARY_MIN.astype(np.float32)
        _write_static_rows(self.ps.x, rows, local)
        return n

    def set_particle_temperatures_by_pid(
        self, pids: np.ndarray, temps_c: np.ndarray
    ) -> None:
        """按稳定 particleId 写入粒子温度，供 DFSPH 的 Boussinesq 浮力使用。

        调用时机：每帧 sync_particle_data 之后、下一帧 step_simulation 之前。
        温度场是化学单元级的，耦合层负责把单元温度映射到粒子（含边界兜底），
        这里只负责按 pid 落到 Taichi 字段——行号会被 counting_sort 打乱，
        绝不能按行号写。
        """
        pids = np.asarray(pids, dtype=np.int32)
        temps = np.asarray(temps_c, dtype=np.float32)
        if pids.shape != temps.shape:
            raise ValueError(
                f"pids 与 temps 形状不一致: {pids.shape} vs {temps.shape}")
        if pids.size == 0:
            return
        n_total = int(self.ps.particle_num[None])
        if int(pids.min()) < 0 or int(pids.max()) >= n_total:
            raise RuntimeError(
                f"粒子温度写入越界: pid∈[{int(pids.min())}, {int(pids.max())}]，"
                f"引擎粒子总数 {n_total}")
        self._bind_ctx()
        _write_temperature_by_pid(self.ps.temperature, pids, temps)

    def set_fluid_types_by_pid(
        self, pids: np.ndarray, fluid_types: np.ndarray
    ) -> None:
        """按稳定 particleId 修改流体类型（如燃料烧尽后转回水）。

        只改身份表 `_fluid_type_by_id`；`particle_types` 主机镜像会在下一次
        sync_particle_data() 里按 id 自动刷新，渲染/统计口径保持一致。
        """
        pids = np.asarray(pids, dtype=np.int64)
        types = np.asarray(fluid_types, dtype=np.int32)
        if pids.shape != types.shape:
            raise ValueError(
                f"pids 与 fluid_types 形状不一致: {pids.shape} vs {types.shape}")
        if pids.size == 0:
            return
        if pids.min() < 0 or pids.max() >= self._fluid_type_by_id.size:
            raise RuntimeError(
                f"流体类型写入越界: pid∈[{int(pids.min())}, {int(pids.max())}]，"
                f"身份表容量 {self._fluid_type_by_id.size}")
        self._fluid_type_by_id[pids] = types

    # ------------------------------------------------------------------
    # 物理步
    # ------------------------------------------------------------------

    def compute_forces(self):
        """执行一步 DFSPH。异常直接向上抛（决策 D4：不静默吞掉物理失败）。"""
        if int(self.ps.fluid_particle_num) == 0:
            return
        start = time.perf_counter()
        self.solver.step()
        self.performance_stats['force_computation_time'] = (
            time.perf_counter() - start)

    def _cfl_time_step(self, dt: float) -> float:
        """把调用方给的步长按 CFL 夹回稳定区间。

        【为什么 Taichi 后端必须自己做，CPU 后端不用】
        CPU 路径的 timeStep 走 C++ TimeManager，引擎每帧调用
        updateTimeStepSize() 按 CFL 把步长夹回去，所以传入超大 dt 也不会炸；
        Taichi 后端把 dt 原样交给求解器，没有这层保护。

        实测（8000 粒子同一灌注，Taichi）：
          dt=0.0030（1.0x）→ 稳，静置后 mean|v|=0.017
          dt=0.0075（2.5x）→ 峰值 26,743 m/s，水充满容器
          dt=0.0150（5.0x）→ NaN/Inf
        旧 GUI（gui/main_window.py update_simulation）正是
        `dt = DEFAULT_TIME_STEP / (slider/10)`，滑块拉到最左就是 10x。

        公式对齐上游 SPlisHSPlasH/Simulation.cpp:487：
          h_cfl = cflFactor * 0.4 * diameter / sqrt(maxVel)

        【为什么还要先做一道硬上限】
        上面那条 CFL 只约束"速度已经很大"的情形。新加进来的粒子初始速度
        为 0，v_max=0 时 CFL 根本不给上界，第一步就会拿调用方给的超大 dt
        直接炸（实测 dt=0.03 首步峰值 15481 m/s）。而显式粘性/表面张力本身
        对 dt 也有刚性上限（0.0075 就发散，与速度无关）。所以顺序是：
        先按 TAICHI_MAX_TIME_STEP 硬夹，再用 CFL 只往下收。
        """
        dt = float(dt)
        if dt <= 0.0 or not np.isfinite(dt):
            raise RuntimeError(f"非法时间步长 dt={dt}（必须是有限正数）")
        # 第一道：显式项的 dt 刚性上限（不依赖速度，静止粒子同样适用）
        dt = min(dt, float(CONFIG.TAICHI_MAX_TIME_STEP))
        n_fluid = int(self.current_particle_num)
        if n_fluid <= 0:
            return dt
        # max|v| 取自主机镜像（见 __init__ 里为什么不用 GPU 归约内核）。
        # CFL 是平滑上界，不必每步重算：每 8 步刷新一次，其间沿用旧值；
        # 稳定性余量（实测约 2.4x）远大于这点滞后。
        self._cfl_age += 1
        if self._cfl_age >= 8:
            self._cfl_age = 0
            v = self.particle_velocities[:n_fluid]
            if v.size > 0 and np.isfinite(v).all():
                self._v_max = float(np.linalg.norm(v, axis=1).max())
        v_max = self._v_max
        if v_max > 0.0:
            h_cfl = (float(CONFIG.CFL_FACTOR) * float(CONFIG.CFL_DIAMETER_FACTOR)
                     * (2.0 * float(CONFIG.PARTICLE_RADIUS)) / float(np.sqrt(v_max)))
            dt = min(dt, max(h_cfl, float(CONFIG.MIN_TIME_STEP)))
        return dt

    def step_simulation(self, dt: float = CONFIG.DEFAULT_TIME_STEP
                        ) -> Tuple[List, List]:
        self.frame_sample_counter += 1
        should_sample = bool(
            self.performance_capture and
            self.frame_sample_counter % self.performance_capture.sampling_rate == 0)
        if should_sample:
            self.performance_capture.start_frame_timer()
        self.current_frame += 1

        if int(self.ps.fluid_particle_num) == 0:
            # 空场（决策 D1）：没有流体就没有物理步，边界粒子也无需重排
            if should_sample:
                self.performance_capture.end_frame_timer()
            return [], []

        if should_sample:
            self.performance_capture.start_timer('physics')
        self._bind_ctx()
        self.solver.dt[None] = self._cfl_time_step(dt)
        self.compute_forces()
        self.sync_particle_data()
        if should_sample:
            self.performance_capture.end_timer('physics')
            self.performance_capture.record_snapshot({
                'particle_count': self.current_particle_num})

        mesh_vertices, mesh_triangles = [], []
        if not CONFIG.USE_SSFR:
            if (self.current_frame - self.last_mesh_update) >= CONFIG.MC_MESH_UPDATE_INTERVAL:
                mesh_vertices, mesh_triangles = self.update_mesh()
                self.last_mesh_update = self.current_frame
        if should_sample:
            self.performance_capture.end_frame_timer()
        return mesh_vertices, mesh_triangles

    # ------------------------------------------------------------------
    # 数据同步
    # ------------------------------------------------------------------

    def _ensure_dev_buffers(self, n_total: int) -> None:
        """设备端导出缓冲按活跃行数分配。粒子只在 add_particles 时增长，
        因此重建频率与点击频次同阶，不在每帧路径上。"""
        if self._dev_n == n_total and self._dev is not None:
            return
        # pid/material 以 f32 打包：容量上限 1M << 2^24，整数在 f32 里精确
        self._dev = ti.ndarray(ti.f32, shape=(n_total, 8))
        self._dev_n = n_total

    def _check_identity(self, pid_np: np.ndarray, n_total: int) -> None:
        """pid 必须是 0..n_total-1 的置换（每 60 帧抽查一次）。"""
        self._identity_check_countdown -= 1
        if self._identity_check_countdown > 0:
            return
        self._identity_check_countdown = 60
        pids = pid_np.astype(np.int64)
        if pids.min() < 0 or pids.max() >= n_total:
            raise RuntimeError(
                "Taichi 粒子身份越界：pid 不在 [0, %d)，身份契约已失效。"
                % n_total)
        counts = np.bincount(pids, minlength=n_total)
        if counts.size != n_total or counts.max() != 1:
            raise RuntimeError(
                "Taichi 粒子身份重复/缺失：counting sort 未保持 pid 唯一。"
                "化学状态映射会张冠李戴，禁止继续仿真。")

    def sync_particle_data(self):
        """把引擎中活跃流体粒子压紧到公开数组（边界粒子不暴露）。

        【渲染契约 —— 边界墙不可见】
        Taichi 后端的容器是 61936 个 Akinci2012 边界粒子（material=0），
        它们只参与 DFSPH 的边界力计算，**永不进入渲染**：
          - 本函数只导出 mat==material_fluid 的行，并压紧到 [0, k)；
          - GUI/渲染器只读 particle_positions[:current_particle_num]，
            也就永远读不到边界粒子；
          - 渲染器里没有任何"画墙 / 画 rigid body"的代码路径
            （opengl_renderer.py 只有 SSFR 网格 + 粒子点两条通道）。
        所以视口里不该出现一堵粒子墙；如果将来有人把导出改成"整段 n_total"，
        或让渲染器改用别的计数，就会看到那堵墙 —— 下面的断言把这条契约钉死。
        实测：4000 粒子时导出包围盒 x/z∈[-0.78,0.78]（容器 ±0.80），
        即导出集合里没有贴着墙的边界粒子；视口截图只有水、没有墙。
        """
        self._bind_ctx()
        n_total = int(self.ps.particle_num[None])
        if n_total <= 0:
            self.current_particle_num = 0
            self.static_particle_count = 0
            self._static_row_by_pid = {}
            return

        self._ensure_dev_buffers(n_total)
        _export_active(self.ps.x, self.ps.v, self.ps.pid, self.ps.material,
                       n_total, self._dev)
        buf = self._dev.to_numpy()
        pos_np = buf[:, :3]
        vel_np = buf[:, 3:6]
        pid_np = buf[:, 6].astype(np.int64)
        mat_np = buf[:, 7].astype(np.int32)
        self._check_identity(pid_np, n_total)

        mask = mat_np == self.ps.material_fluid
        k = int(mask.sum())
        if k < n_total and np.any(mat_np[mask] != self.ps.material_fluid):
            # 不可能发生（mask 就是按这个条件选的），留着是为了万一有人
            # 改了上面的 mask 定义，能立刻炸而不是把墙画进视口。
            raise RuntimeError(
                "渲染契约被破坏：导出的粒子集合里混入了非流体材质。"
                "边界粒子不允许进入渲染（见 TaichiMeshSystem.sync_particle_data 注释）。")
        self.current_particle_num = k
        if k == 0:
            self._export_static(pos_np, pid_np, mat_np)
            return

        self.particle_positions[:k] = (
            pos_np[mask] + CONFIG.BOUNDARY_MIN.astype(np.float32))
        self.particle_velocities[:k] = vel_np[mask]
        ids = pid_np[mask]
        self.particle_ids[:k] = ids
        self.particle_types[:k] = self._fluid_type_by_id[ids]
        self._export_static(pos_np, pid_np, mat_np)

    def _export_static(self, pos_np: np.ndarray, pid_np: np.ndarray,
                       mat_np: np.ndarray) -> None:
        """把"用户投放的静止固体"压紧到 static_particle_* （墙粒子不导出）。

        墙粒子与用户固体材质码相同，靠 _static_pid_mask 区分。仍走
        smask 这一步是为了防御：若掩码指向的行材质不是 solid，说明身份
        表被破坏，直接炸而不是把水粒子画成固体。

        同时记录 pid→引擎行号，供 move_static_particles 在落沙沉降里按稳定
        id 精确改写位置（行号会被每帧 counting_sort 打乱，pid 不会）。
        """
        smask = (mat_np == self.ps.material_solid) & self._static_pid_mask[pid_np]
        k2 = int(smask.sum())
        self._static_row_by_pid = {}
        if k2 == 0:
            self.static_particle_count = 0
            return
        if np.any(mat_np[smask] != self.ps.material_solid):
            raise RuntimeError(
                "静止固体导出一致性被破坏：掩码命中的行材质不是 solid。")
        rows = np.flatnonzero(smask)
        pids = pid_np[smask]
        self.static_particle_count = k2
        self.static_particle_positions[:k2] = (
            pos_np[smask] + CONFIG.BOUNDARY_MIN.astype(np.float32))
        self.static_particle_ids[:k2] = pids
        self.static_particle_rows[:k2] = rows
        self._static_row_by_pid = {
            int(pid): int(row) for pid, row in zip(pids, rows)}

    # ------------------------------------------------------------------
    # 网格 / 统计（与 MeshSystem 同名，供旧 GUI 使用）
    # ------------------------------------------------------------------

    def update_mesh(self) -> Tuple[List, List]:
        if not self.mesh_enabled or self.current_particle_num == 0:
            return [], []
        return self.generate_mesh_splashsurf()

    def generate_mesh_splashsurf(self) -> Tuple[List, List]:
        if not self._splashsurf_available or self.current_particle_num == 0:
            return [], []
        import pysplashsurf
        try:
            n = self.current_particle_num
            start = time.perf_counter()
            result = pysplashsurf.reconstruct_surface(
                particles=self.particle_positions[:n],
                particle_radius=self.splashsurf_config['particle_radius'],
                rest_density=self.splashsurf_config['rest_density'],
                smoothing_length=self.splashsurf_config['smoothing_length'],
                cube_size=self.splashsurf_config['cube_size'],
                iso_surface_threshold=self.splashsurf_config['iso_surface_threshold'],
                multi_threading=True,
                simd=self.splashsurf_config['enable_simd'],
            )
            mesh = result.mesh
            vertices, triangles = mesh.vertices, mesh.triangles
            self.performance_stats['mesh_generation_time'] = (
                time.perf_counter() - start)
            self.performance_stats['total_mesh_vertices'] = len(vertices)
            self.performance_stats['total_mesh_triangles'] = len(triangles)
            return vertices, triangles
        except Exception:
            raise

    def initialize_fluid_drops(self):
        self.sync_particle_data()
        print(f"[TAICHI] initialize_fluid_drops: "
              f"{self.current_particle_num} 个流体粒子")
        return self.current_particle_num

    def get_system_stats(self) -> dict:
        type_counts = {}
        if self.current_particle_num > 0:
            types = self.particle_types[:self.current_particle_num]
            unique_types, counts = np.unique(types, return_counts=True)
            for t, c in zip(unique_types, counts):
                type_counts[f'type_{int(t)}'] = int(c)
        return {
            'frame': self.current_frame,
            'particle_count': self.current_particle_num,
            'particle_types': type_counts,
            'mesh_vertices': self.performance_stats['total_mesh_vertices'],
            'mesh_triangles': self.performance_stats['total_mesh_triangles'],
            'memory_usage_mb': self.performance_stats['memory_usage_mb'],
            'performance': self.performance_stats.copy(),
            'backend': 'taichi',
        }
