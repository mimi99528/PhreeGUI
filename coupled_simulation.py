"""
化学-物理耦合模块
Chemistry-Physics Coupling Prototype Module

将 modular_mesh_system（SPH物理系统）与 core_simulation.py（PHREEQCRM化学系统）整合，
暂时只做液相。

核心设计：
  - 粒子→反应单元映射：粗网格哈希（CHEM_GRID_DIM^3 个单元，当前 10^3=1000）
  - 化学时间步 = 物理步的 N 倍（N=2，可配置）
  - 若 PHREEQCRM 不收敛，自动减半 dt_chem 重试，最多 3 次
  - 浓度同步：体积加权平均（cell→粒子广播）
  - 负浓度自动截断并标记，写入 chemical_warnings.log

粒子身份约定（决策 D3）：化学状态一律以引擎的稳定 particleId 为主键，
_particle_solutions 的第 i 行属于"id == i 的那个粒子"，而不是"当前排在第 i
行的那个粒子"。物理层的行序由 MeshSystem.particle_ids 逐帧给出映射。
"""

import logging
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import phreeqcrm
import combustion
import conservation_audit
import fire
import gas_combination
import gas_transport
import oxidizer_ledger
import phase_transitions as phase
import reaction_kinetics as kinetics
import substances
from modular_mesh_system.utils.config import CONFIG
from thermal_model import CHEM_MAX_TEMPERATURE_C, ThermalField
from vessel_model import VESSEL_PRESETS, VesselModel
from utils import build_consecutive_mapping
from phreeqc_config import (
    WATER_COMPOSITIONS,
    build_component_major_concentrations,
    build_equilibrium_phases_block_input,
    build_gas_phase_input,
    composition_values,
    initial_equilibrium_block_count,
    initial_gas_block_count,
    liquid_composition,
    mark_rm_mapped,
    neutral_water_values,
    register_substance_components,
    require_components,
    require_rm_mapped,
    selected_output_species,
)

# 专用"清空平衡相"块号：把某个化学单元指向一个空的 EQUILIBRIUM_PHASES 块，
# 会把该单元里所有固相摩尔数归 0（真实 PhreeqcRM 探针实测：放 0.01 mol
# Calcite 后指向空块，SelectedOutput 的 Calcite 列回到 0.0）。落沙沉降把固体
# 搬离某个单元后，用它把源单元的残留固相抹掉，否则源单元会继续"溶解"一块
# 已经不存在的固体。块号取一个远超 _next_solid_block 增长速率的常量，
# 保证会话内永不与正常投放块号冲突。
_EMPTY_EQ_BLOCK_INDEX = 2_000_000


def _empty_equilibrium_phases_block_input(block_index: int) -> str:
    """构造一个"没有任何相"的 EQUILIBRIUM_PHASES 块，用于清空某单元的固相。"""
    return "EQUILIBRIUM_PHASES %d\nEND\n" % int(block_index)


# 清空 GAS_PHASE 用的空块，语义与上面的空平衡相块完全对称。
# 【2026-12-04 真机探针 _scratch_reset_probe.py 实测】清空气相**只有这一条路**：
#   - InitialGasPhases2Module([-1]*n) 返回 0、RunCells 也 0，但 g_O2(g) 分毫未动
#     （跑两次 RunCells 一样，没有延迟生效）；
#   - SetGasCompMoles([0.0]*n) 返回 0，下一次 RunCells 又从水相氧库里再生
#     1.05e-07 mol，还伴随成串 "WARNING: 1 delta equal NaN"；
#   - 指向 GAS_PHASE 空块 → g_O2 精确 0.0000e+00，且块号可同号重复 RunString。
# 空块连 -fixed_volume 都不写，GetGasPhaseVolume 随之读回 0.0（保留
# -fixed_volume 的"零摩尔块"会把空腔体积留在原值，按单元记气相体积时是脏数据）。
_EMPTY_GAS_BLOCK_INDEX = 3_000_000


def _empty_gas_phase_block_input(block_index: int) -> str:
    """构造一个"没有任何气体组分"的 GAS_PHASE 块，用于清空某单元的气相。"""
    return "GAS_PHASE %d\nEND\n" % int(block_index)


# ==================== 日志配置 ====================
# 原实现每帧写数十条 DEBUG 诊断，实测 26 s 追加 3.4 MB，历史文件已到 100 MB。
# 现在 DEBUG 一律不落盘（需要时 PHREEGUI_LOG_LEVEL=DEBUG 显式打开），
# 默认 INFO 只保留每帧 2 条决策级证据：
#   "本步下发反应的化学单元: n/1000"（D7 判据）
#   "化学步执行完成"
# 控制台默认只出 WARNING/ERROR。
_LOG_LEVEL_NAME = os.environ.get("PHREEGUI_LOG_LEVEL", "INFO").upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_NAME, logging.WARNING)
_chem_logger = logging.getLogger("chemical_warnings")
if not _chem_logger.handlers:
    _chem_logger.setLevel(logging.DEBUG)
    _fh = logging.FileHandler("chemical_warnings.log", encoding='utf-8')
    _fh.setLevel(_LOG_LEVEL)
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    _chem_logger.addHandler(_fh)
    # 根 logger 在 GUI 里也挂了控制台 handler；不关传播会把每条记录再写一遍控制台。
    _chem_logger.propagate = False
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.WARNING)
    _ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    _chem_logger.addHandler(_ch)

# ==================== 默认配置 ====================
CHEM_GRID_DIM: int = 10          # 化学单元网格边长（10×10×10 = 1000 个单元）
CHEM_STEP_RATIO: int = 3        # 每 N 帧物理步执行一次化学步
# 默认化学时间步（秒）—— 仅在手动固定步长模式下使用。
# 【时间基准 2026-12-02】物理是主时钟：每个物理步真实推进
# CONFIG.DEFAULT_TIME_STEP（默认 1.581 ms，还要被 CFL 进一步截小），
# 化学/热学/燃烧只能按"累计的物理时间"推进。旧实现用墙钟计时，实测
# 3.5–11 倍的化学/物理时差（物理 0.285× 实时，化学 1× 实时），
# 同一实验在不同机器上结果不同。
# 自动模式下 chem_dt = 距上次化学步累计的物理时间；这里的 0.067 只在
# CoupledSimulation 单独使用、且未开启自动模式时生效。
DEFAULT_CHEM_DT: float = 0.067
CHEM_MAX_RETRIES: int = 3       # PHREEQCRM.RunCells() 失败时最大重试次数
GAS_MOLAR_VOLUME_L: float = 24.465  # 25℃、1 atm 理想气体摩尔体积（L/mol）
DEFAULT_PARTICLE_RADIUS: float = float(CONFIG.PARTICLE_RADIUS_METERS)
DEFAULT_PARTICLE_VOLUME: float = float(CONFIG.PARTICLE_VOLUME_METERS)

# 动力学积分步长 = 化学步 × 该倍率。1.0 = 真实化学时间；
# GUI 可放大到 60×/600× 让慢矿物在演示里可见。它只放大"多快接近平衡"，
# 不改变 PHREEQC 的平衡态本身。
DEFAULT_KINETICS_TIME_SCALE: float = 1.0
# 水密度 kg/m³。单元真实水体积 = 单元内粒子数 × 单粒子等效体积，
# 再乘此密度得 kg（数值上等于升）。化学单元的 porosity、溶解/传质
# 注入的 mol→mol/L 换算、整杯库存全部按这个真实体积记账。
# 旧的固定记账（RV=1.0 L × porosity=0.3 → 0.2997 kg/单元）比真实
# 烧杯格（≈0.4 g）大约 700 倍，已废弃，见 _chem_cell_water_liters。
WATER_DENSITY_KG_M3: float = 1000.0

# 化学单元间的等效扩散系数（m²/s）。溶质焊在粒子上随流体走，但
# 沉降后的 DFSPH 水体几乎静止（实测：倒纯水 60 s，Cl 团簇标准差
# 与质心纹丝不动），分子扩散真实值 NaCl≈1.6e-9 在演示尺度
# （8 mm 格、8 cm 杯）要几十小时才可见。这个默认值是"分子扩散 +
# 倒入扰动/涡流"的有效混合系数，让盐团在分钟级化学时间里铺开；
# 调成 1.6e-9 即回到纯分子扩散。稳定性由逐步传递量封顶保证。
DEFAULT_CHEM_DIFFUSION_M2_S: float = 1.0e-5
# 显式扩散的稳定性上限：单次传递体积不得超过双方较小水体积的这个份额。
_CHEM_DIFFUSION_MAX_FRACTION: float = 0.4


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    value = float(raw)  # 写错就当场报错，不静默退回默认值（决策 D4）
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"环境变量 {name}={raw!r} 不是非负有限数")
    return value


last_data = None

# ==================== 数据结构 ====================

@dataclass
class Particle:
    """
    粒子数据结构（含化学属性扩展）

    Attributes:
        pid:      粒子唯一 ID
        position: 三维坐标 (x, y, z)，float32
        velocity: 三维速度 (vx, vy, vz)，float32
        solution: 液相化学组成 {element: molality}
        cell_id:  所属化学反应单元 ID（-1 表示未分配）
    """
    pid: int
    position: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    solution: Dict[str, float] = field(default_factory=dict)
    cell_id: int = -1

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float32)
        self.velocity = np.asarray(self.velocity, dtype=np.float32)


class ChemicalField:
    """
    全局化学状态管理

    Attributes:
        n_cells:        反应单元总数 (n_chem_cells_per_dim^3)
        cell_particles: 每个单元包含的粒子 ID（批量登记时是 numpy 视图，
                        单粒子登记时是 Python list；两者都支持 len / in / 迭代）
        cell_volume:    单元体积（粒子数 × 粒子体积）
        phreeqc_conc:   PHREEQCRM 输入/输出缓冲区（n_cells × n_comps，展平）
        reaction_dt:    化学时间步累计（秒）
    """

    def __init__(
        self,
        n_chem_cells_per_dim: int = CHEM_GRID_DIM,
        particle_volume: float = DEFAULT_PARTICLE_VOLUME,
    ):
        self.n_chem_cells_per_dim: int = n_chem_cells_per_dim
        self.n_cells: int = n_chem_cells_per_dim ** 3
        self.particle_volume: float = particle_volume

        # 两种登记方式共用一个出口（cell_particles 属性）：
        #   单粒子 assign_particle -> _cell_lists（Python list，测试/小场景用）
        #   批量 assign_particles_bulk -> CSR（_bulk_offsets + _bulk_ids）
        # 批量路径绝不物化 Python int：10M 粒子时 .tolist() 要造 10M 个
        # PyObject（约 360 MB）并逐个写入 list，实测占整帧 glue 的 72%。
        # 生产代码只读 len()/占用与否，numpy 视图完全够用。
        self._cell_lists: List[List[int]] = [[] for _ in range(self.n_cells)]
        self._bulk_ids: Optional[np.ndarray] = None
        self._bulk_offsets: Optional[np.ndarray] = None
        self.cell_volume: np.ndarray = np.zeros(self.n_cells, dtype=np.float64)
        self.phreeqc_conc: Optional[np.ndarray] = None  # 由外部初始化后填充
        self.reaction_dt: float = 0.0

    @property
    def cell_particles(self):
        """每个单元的粒子 ID 序列（长度 n_cells）。"""
        if self._bulk_ids is not None:
            off = self._bulk_offsets
            ids = self._bulk_ids
            return [ids[off[c]:off[c + 1]] for c in range(self.n_cells)]
        return self._cell_lists

    @property
    def cell_counts(self) -> np.ndarray:
        """(n_cells,) int64，每个单元的粒子数。"""
        if self._bulk_offsets is not None:
            return np.diff(self._bulk_offsets)
        return np.fromiter((len(c) for c in self._cell_lists),
                           dtype=np.int64, count=self.n_cells)

    def reset_cell_assignments(self) -> None:
        """清空粒子→单元分配，每次重新建立映射前调用。"""
        self._bulk_ids = None
        self._bulk_offsets = None
        for cell_list in self._cell_lists:
            cell_list.clear()
        self.cell_volume[:] = 0.0

    def assign_particle(self, pid: int, cell_id: int) -> None:
        """将粒子注册到指定化学单元，并累加单元体积。"""
        if self._bulk_ids is not None:
            # 单粒子追加只出现在测试/小场景。先把批量结果落成 list 再追加，
            # 保证两种登记方式混用时 cell_particles 仍然是同一份真相。
            self._cell_lists = [list(v) for v in self.cell_particles]
            self._bulk_ids = None
            self._bulk_offsets = None
        self._cell_lists[cell_id].append(int(pid))
        self.cell_volume[cell_id] += self.particle_volume

    def assign_particles_bulk(self, ids: np.ndarray, cell_ids: np.ndarray) -> None:
        """批量登记粒子→单元，结果与逐个 assign_particle 完全一致。

        逐粒子 append 是 O(N) 次 Python 调用，外加 O(N) 次 numpy 标量读改写
        （cell_volume[c] += v 每次都要进出 numpy）。这里改成一次排序分组。

        【为什么不用 argsort(kind="stable")】numpy 没有基数 argsort，stable
        argsort 退化成归并排序：实测 10M 粒子要 3231 ms，是当时整帧 glue
        （5808 ms）里最大的单项。
        改为把 (cell, 行号) 打包成一个**唯一**的 int64 键再 np.sort：
          - 键唯一 ⇒ 任何正确的排序都给出同一个顺序，稳定性不再需要，
            于是可以用最快的 introsort（实测 10M 只要 158 ms，快 20×）；
          - 低 shift 位就是行号，掩码取回即得与 stable argsort 逐位相同的 order
            （已用 100K/1M/10M 三档对照验证）。
        单元内粒子顺序仍按传入顺序（与 append 顺序一致）。
        """
        ids = np.asarray(ids)
        n = int(ids.size)
        counts = np.bincount(cell_ids, minlength=self.n_cells)
        self.cell_volume = counts * self.particle_volume
        self._bulk_offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(counts, dtype=np.int64)))
        if n == 0:
            self._bulk_ids = np.zeros(0, dtype=ids.dtype)
            return

        shift = max(1, n.bit_length())
        mask = np.int64((1 << shift) - 1)
        # 原地构造键，少两块 N*8 的瞬时分配
        key = np.asarray(cell_ids, dtype=np.int64).copy()
        key <<= shift
        key |= np.arange(n, dtype=np.int64)
        key.sort()
        self._bulk_ids = ids[key & mask]


# ==================== 耦合仿真主类 ====================

class CoupledSimulation:
    """
    化学-物理耦合仿真系统（液相原型）

    执行流程（每帧）：
        1. 物理步：调用 MeshSystem.step_simulation()
        2. 更新粒子→单元映射（基于新粒子位置）
        3. 化学步（每 chem_step_ratio 帧执行一次）：
           a. 聚合单元浓度（体积加权平均）
           b. 调用 PHREEQCRM.RunCells()（含重试）
           c. 将新浓度广播回单元内所有粒子
           d. 累计化学时间步

    Args:
        mesh_system:      modular_mesh_system.core.MeshSystem 实例（可为 None）
        phreeqc_rm:       phreeqcrm.PhreeqcRM 实例（可为 None，用于测试）
        domain_min:       仿真域最小坐标
        domain_max:       仿真域最大坐标
        chem_step_ratio:  化学步频率（每 N 帧物理步执行一次）
        chem_grid_dim:    化学粗网格边长（默认 CHEM_GRID_DIM=10，即 10×10×10=1000 cells）
        particle_volume:  单个粒子体积（m³）
        chem_dt:          化学时间步长（秒，默认 86400 s = 1 day）
    """

    def __init__(
        self,
        mesh_system=None,
        phreeqc_rm=None,
        domain_min: Optional[np.ndarray] = None,
        domain_max: Optional[np.ndarray] = None,
        chem_step_ratio: int = CHEM_STEP_RATIO,
        chem_grid_dim: int = CHEM_GRID_DIM,
        particle_volume: float = DEFAULT_PARTICLE_VOLUME,
        chem_dt: float = DEFAULT_CHEM_DT,
        chem_diffusion_m2_s: float = DEFAULT_CHEM_DIFFUSION_M2_S,
    ):
        self.mesh_system = mesh_system
        self.rm: Optional[phreeqcrm.PhreeqcRM] = phreeqc_rm
        if self.rm is not None:
            self.rm.SetFilePrefix("coupled_simulation")
            self.rm.SetPrintChemistryOn(True, True, True)
            self.rm.OpenFiles()
        # 仿真域边界
        if domain_min is None:
            domain_min = np.array([-0.8, -0.8, -0.8], dtype=np.float64)
        if domain_max is None:
            domain_max = np.array([0.8, 0.8, 0.8], dtype=np.float64)
        self.domain_min: np.ndarray = np.asarray(domain_min, dtype=np.float64)
        self.domain_max: np.ndarray = np.asarray(domain_max, dtype=np.float64)
        self.domain_size: np.ndarray = self.domain_max - self.domain_min

        # 化学步配置
        self.chem_step_ratio: int = chem_step_ratio
        self.chem_dt: float = chem_dt
        self.chem_diffusion_m2_s: float = float(chem_diffusion_m2_s)
        # 化学时间＝物理时间（GUI 默认打开）：每个物理步把实际用的 dt
        # （CFL 截断后的 solver.dt）累加进来，化学步执行时把累计值作为 chem_dt。
        # 这样化学/物理永远是同一个时钟，卡顿、粒子数、机器快慢都不会改变比值。
        self.chem_real_time: bool = False
        self._physics_time_since_chem: float = 0.0
        self.accumulated_chem_dt: float = 0.0

        # 化学场
        self.chem_field = ChemicalField(chem_grid_dim, particle_volume)

        # ── 温度场 ──
        # 与化学场同网格、同域：1000 单元、每单元一份温度/水量/固体量。
        # 物理步每帧推进（dt = 实际物理 dt），化学步把 cell_temp 下发给
        # PhreeqcRM，物理层通过 particle_temperatures() 拿 Boussinesq 浮力。
        # 温度场几何必须用物理米：domain_size 此刻是模拟单位
        # （1 unit = 0.1 m），initialize() 对齐容器后还会按真实尺寸重建。
        self.thermal = ThermalField(
            n_cells_per_dim=chem_grid_dim,
            domain_size=tuple(
                float(v) * float(CONFIG.METERS_PER_UNIT)
                for v in self.domain_size),
        )
        # 容器顶空压力（bar 绝压）。开口容器 = 环境压力；密封容器由
        # vessel_model 累加气体、按顶空理想气体 + 饱和水蒸气压算。
        self.vessel = VesselModel()
        self.headspace_pressure_bar: float = self.vessel.last_pressure_bar
        self.failure_reason: Optional[str] = None

        # ── 燃烧 / 热解 ──
        # 每帧在温度推进之前跑：燃烧放热作为热源注入温度场，热解气与
        # 燃烧产物进入单元气泡库存或顶空。燃料三路来源见 _step_combustion。
        self.combustion = combustion.CombustionModel()
        self._combustion_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        # 固体氧化剂被夺氧这一步的吸/放热（J/帧·单元）与累计取氧量（mol）。
        # KNO3 交氧要吸 124.8 kJ/mol，所以硝酸钾推进剂比纯氧烧得凉——这一项
        # 不记进温度场，火焰温度就会凭空偏高。
        self._oxidizer_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        self._oxidizer_o2_used_mol = 0.0
        # 气-气化合（H2+Cl2、NH3+HCl 白烟）的本帧放热，W/单元，每帧在
        # _step_gas_combinations 开头归零。
        self._gas_combination_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)

        # ── 火焰层（火头状态）──
        # 温度场硬钳在 300 °C，而各燃料的自燃点是 232–651 °C：只靠"把温度
        # 场烧高"永远点不着第二颗。所以"火现在烧到哪里"必须显式记状态：
        # 火花点亮火头，火头按延烧速度向周边推进，烧到的单元把燃料 key
        # 交给燃烧模型（burning_keys，无视温度直接烧）。热量仍只由
        # combustion 记一次账，本层不额外放热，邻域升温走温度场传导。
        self.fire = fire.FireModel()
        self._fire_burning_keys: Dict[int, Set[str]] = {}
        self._cell_centers_m_cache: Optional[np.ndarray] = None
        self._cell_centers_m_key: Tuple = ()
        # 焰色用的离子列缓存：(元素名, comp_names 下标)，组分表变了要重算
        self._flame_ion_col_cache: List[Tuple[str, int]] = []
        self._flame_ion_columns_key: Tuple = ()
        # 液相燃料按稳定 particleId 记账：流体类型 + 剩余燃料份额。
        # 份额 = -1 表示"尚未解析"，首次燃烧扫描时按流体类型补 1/0。
        self._fluid_type_by_id: Optional[np.ndarray] = None
        self._liquid_fuel_fraction: Optional[np.ndarray] = None
        self._last_vapor_moles: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        # 上一次收敛 RunCells 的水活度（(n_cells,)，纯水=1）。沸腾判据用
        # a_w·P_sat = P_total 定沸点；化学步更新，热学场每帧读。
        self._water_activity_by_cell: np.ndarray = np.ones(
            self.chem_field.n_cells, dtype=np.float64)
        self._warned_missing_a_h2o: bool = False
        # 固相摩尔质量缓存（相名 → g/mol），用于温度场固体热容。
        # 同一相名可能对应多个物质（CaO/Ca(OH)2 都是 Portlandite），
        # 这里只影响热容的近似程度，取最后一次投放的物质。
        self._phase_molar_mass_g: Dict[str, float] = {}

        # 化学组分信息（由 initialize() 填充）
        self.n_comps: int = 0
        self.comp_names: List[str] = []

        # 粒子化学数据（【决策 D3】按稳定 particleId 索引，不是按引擎行号）
        # _particle_solutions shape: (max_particle_id + 1, n_comps)，第 i 行属于 id==i 的粒子
        self._particle_solutions: Optional[np.ndarray] = None
        # _particle_solution_ready[i]：id==i 的粒子是否已被播种过（避免重复初始化覆盖结果）
        self._particle_solution_ready: Optional[np.ndarray] = None
        # _particle_cell_ids: 同上，按 particleId 索引，值 = 所属化学单元
        self._particle_cell_ids: Optional[np.ndarray] = None
        # _row_ids: 本帧"引擎行号 -> particleId"的映射（每帧从 MeshSystem 刷新）
        self._row_ids: Optional[np.ndarray] = None

        self.frame_count: int = 0

        # 初始平衡浓度缓存（用于空单元填充和回退）
        self._initial_equilibrium_conc: Optional[np.ndarray] = None
        # (n_cells,) bool：该单元的初始平衡场里没有任何次要组分 = 纯水
        self.pure_water_cells: np.ndarray = np.zeros(0, dtype=bool)

        # 【实测驱动的新增，决策 D4】上一次"收敛成功"的 RunCells 里，究竟哪些
        # 单元真的参与了化学计算。独立探针（D:\tmp_pg_verify\impl\
        # selout_probe_utf8.log，exit 0）实测：CreateMappingSWIG 置 -1 的单元
        # 在 GetConcentrations() 里是 1e30（生产代码已在 :878 还原），但在
        # GetSelectedOutput() 里是**恒 0.0**，且 997/997 全部如此。
        # 也就是说 SelectedOutput 的 1000 行里，"本步没算的单元"给的是 0 这个
        # 具体数字，不是 NaN —— 直接取用就等于把"没算"画成"pH=0 的强酸"。
        #  None = 本次运行还没有任何一次收敛的 RunCells，此时 1000 行全是
        #  initialize_grid_distribution 的平衡值。
        #  【决策 D8 后重测，run17/run18 两次 e2e 的"点击前"探针】
        #  旧的实测区间 min=2.0404 / max=11.9493 属于** acid/base 预铺时代 **：
        #  那是 180 个酸性单元 + 80 个碱性单元被预先铺进化学场的结果，
        #  D8 之后启动布局只有背景溶液，1000 行 pH 恒等于 6.997394
        #  （min=max=mean=median，Cl/Na 全 0，全零行 0 个），
        #  见 D:\tmp_pg_verify\impl\e2e2\run17_neutral_final.txt 的阶段0(D8) 行。
        self._chem_mapped_mask: Optional[np.ndarray] = None
        self._chem_mapped_frame: int = -1
        # 【收尾 1 —— 领队 seq 26】本帧 _run_chemical_step 是否**真的**跑了一次
        # 收敛的 RunCells。原来 step() 无条件打印"化学步执行完成"并把
        # stats["chemical_step"] 置 True，于是"跳过化学计算"的帧在日志和界面上
        # 都显示为"化学步已执行"（决策 D4：假成功比失败更危险）。
        # （上面 :207-208 引用的 min=2.0404/max=11.9493 是**决策 D8 之前**酸/碱
        #  预铺时的实测；D8 改为全中性背景后这个区间不再成立，本轮重测并记录。）
        self._chem_step_executed: bool = False

        # 固相 / 气相库存按化学单元保存，不随粒子重排而移动。投放时只累加
        # “当前剩余量 + 新增量”，避免把已溶解的相重新加回去。
        self._solid_phase_moles: List[Dict[str, float]] = [
            {} for _ in range(self.chem_field.n_cells)
        ]
        self._gas_comp_moles: List[Dict[str, float]] = [
            {} for _ in range(self.chem_field.n_cells)
        ]
        self._pending_phase_cells: set = set()
        self._pending_gas_cells: set = set()
        # ── 元素守恒审计（只观察，不改状态；见 conservation_audit 模块头）──
        # 账本总是记（投放/播种时各一次加法，开销可忽略），对账默认关闭：
        # 设 PHREEGUI_CONSERVATION_AUDIT=1 后每个收敛的化学步对一次账，
        # 结果进 stats["conservation_audit"]，有漂移时打一条 warning。
        self.conservation_ledger = conservation_audit.ElementLedger()
        self.conservation_audit_enabled: bool = _env_flag(
            "PHREEGUI_CONSERVATION_AUDIT")
        self.conservation_rel_tol: float = _env_float(
            "PHREEGUI_CONSERVATION_AUDIT_RTOL",
            conservation_audit.DEFAULT_REL_TOL)
        self._conservation_last_flagged: frozenset = frozenset()
        self._equilibrium_phase_assignment = np.full(
            self.chem_field.n_cells, -1, dtype=np.int32)
        self._gas_phase_assignment = np.full(
            self.chem_field.n_cells, -1, dtype=np.int32)
        self._next_solid_block = initial_equilibrium_block_count()
        self._next_gas_block = initial_gas_block_count()
        self._registered_substances: set = set()

        # ── 溶解/传质动力学状态 ──
        # 固相：每单元每相一个等效球群（moles / m0 / A0 / r0）。
        # 与 _solid_phase_moles 的区别：_solid_phase_moles 只保存"剩余摩尔数"
        # （GUI 渲染与整杯库存读它），这里额外保存初始质量与初始面积，
        # 用于 shrinking-sphere 面积衰减。两者必须同步：任何动力学提交都
        # 同时写回 _solid_phase_moles。
        self._solid_kinetics: List[Dict[str, kinetics.GrainState]] = [
            {} for _ in range(self.chem_field.n_cells)
        ]
        # 走动力学传质的气相单元（只支持 CO2/O2；其余气体继续用
        # PHREEQC 的 GAS_PHASE 平衡，原因见 place_gas 的注释）。
        self._gas_kinetic_cells: set = set()
        # 气泡液侧传质面积（m²/单元，由 GUI 每帧按可见气泡半径统计）。
        self._gas_transfer_area: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        self._kinetics_time_scale: float = DEFAULT_KINETICS_TIME_SCALE

        # ── 单元孔隙气体薄层（扩散 + 局域氧池）──
        # 燃烧不再从"全局一个氧标量"扣氧：每格自己的一份空气决定这格能烧多快、
        # 还能不能烧。见 gas_transport 模块头的分工说明（薄层只管输运与供氧，
        # 不进 PHREEQC；气泡库存仍是化学与渲染的真相源）。
        n_dim = int(self.chem_field.n_chem_cells_per_dim)
        edges_m = (np.asarray(self.domain_size, dtype=np.float64)
                   / float(max(1, n_dim)) * float(CONFIG.METERS_PER_UNIT))
        self.gas_film = gas_transport.GasFilmModel(
            self.chem_field.n_cells, n_dim, edges_m)
        self._gas_film_seeded = False

        # ── 相变模型状态 ──
        # 惰性分解残渣（K2MnO4 等数据库里没有对应相的产物）：只计质量和热容，
        # 不参与溶解/平衡。真实固相产物（Pyrolusite）走 _solid_kinetics。
        self._residue_moles: List[Dict[str, float]] = [
            {} for _ in range(self.chem_field.n_cells)
        ]
        # 分解产物里进入液相的元素的待注入量（元素 → mol）。下一次化学步
        # 在 CreateMapping 前按真实水量换算成 mol/L 注入；RunCells 不收敛时
        # 不清零，留到下一次重试。
        self._pending_solution_moles: List[Dict[str, float]] = [
            {} for _ in range(self.chem_field.n_cells)
        ]
        # 固相分解本帧放热（W/单元）与 H2O2 分解在下一个化学间隔内的
        # 平均放热（W/单元）。
        self._decomposition_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        self._h2o2_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        # 升华吸热（W/单元）：升华焓按定义吸热，数组里存的是负值，
        # 于是可以直接和其它放热数组相加进热学段。
        self._sublimation_heat_w: np.ndarray = np.zeros(
            self.chem_field.n_cells, dtype=np.float64)
        # 本帧现象（key -> 界面文案）：升华、显色、气相化合各记一次，
        # 每个物理帧开头清空。化学层负责判断"发生了什么"，GUI 只渲染文案。
        self._frame_observations: Dict[str, str] = {}
        # 上一次化学步的相变统计（分解/析出/挥发），供 GUI 读。
        self._last_phase_transition_stats: Dict[str, float] = {
            "h2o2_decomposed_mol": 0.0,
            "exsolved_gas_mol": 0.0,
            "volatilized_mol": 0.0,
            "sublimed_mol": 0.0,
            "phase_heat_w": 0.0,
        }

    def _ensure_substance_components(self, substance) -> None:
        key = (substance.phase, substance.key)
        if key in self._registered_substances:
            return
        if self.rm is None:
            raise RuntimeError("化学系统未初始化，不能登记物质元素")
        register_substance_components(self.rm, substance)
        self._registered_substances.add(key)
        self._sync_components()

    # ------------------------------------------------------------------
    # 固相 / 气相投放与库存
    # ------------------------------------------------------------------

    def place_solid(self, phase_name: str,
                    cell_moles: Dict[int, float],
                    cell_grains: Optional[Dict[int, int]] = None,
                    substance_key: Optional[str] = None) -> float:
        """向指定化学单元投放松散固体，返回总摩尔数。

        与旧版的关键差别：**不再把固体塞进 EQUILIBRIUM_PHASES**。
        平衡相会在下一次 RunCells 里瞬间溶到饱和，完全抹掉"溶解要多快"
        这个信息。现在固体是 Python 侧的动力学库存：
          - `_solid_phase_moles` 保存剩余摩尔（GUI 渲染/整杯库存沿用）；
          - `_solid_kinetics` 保存初始质量与初始比表面；
          - 每个化学步按 reaction_kinetics 的速率注入元素，PHREEQC 只负责
            物种分配与饱和指数（SI 会反过来刹住速率）。
        这样既不需要每步重建平衡相块，也不会被 CreateMappingSWIG 清掉状态。

        Args:
            phase_name: PHREEQC 相名（必须来自 substances 库）
            cell_moles: {化学单元: 加入的摩尔数}
            cell_grains: {化学单元: 该批投放的颗粒个数}；缺省按 1 个等效球
                处理（测试/脚本路径），GUI 会传入真实静止颗粒数。
            substance_key: 具体物质 key。相名可能一对多（CaO 与
                Ca(OH)2 都写成 Portlandite），传 key 才能用对密度/摩尔质量
                计算初始比表面；缺省按相名反查。
        """
        if self.rm is None:
            raise RuntimeError("化学系统未初始化，不能投放固体")
        phase_name = str(phase_name)
        valid_phases = set(substances.all_solid_phase_names())
        if phase_name not in valid_phases:
            raise ValueError(
                f"未知固相 {phase_name!r}；可选 {sorted(valid_phases)}")
        if substance_key is None:
            substance = substances.solid_substance_for_phase(phase_name)
        else:
            substance = substances.substance_by_key(str(substance_key))
            if substance.phase != substances.PHASE_SOLID:
                raise ValueError(f"{substance_key!r} 不是固相物质")
            if substance.phase_name != phase_name:
                raise ValueError(
                    f"物质 {substance_key!r} 的相名是 {substance.phase_name!r}，"
                    f"与请求的 {phase_name!r} 不一致")
        if substance is None:
            raise RuntimeError(f"相名 {phase_name!r} 没有对应物质定义")
        kinetics_params = substances.solid_kinetics(substance.key)
        if kinetics_params.model == kinetics.RATE_INERT:
            raise RuntimeError(
                f"{substance.name} 的动力学模型登记为 inert，不能投放")
        # 登记元素：register_substance_components 会建一个含该相痕量的
        # 注册块并 FindComponents，确保 Ca/C/Na/Cl 等成为真实组分；
        # 否则后面往 SetConcentrations 里注入这些元素会直接失败。
        self._ensure_substance_components(substance)
        if not cell_moles:
            return 0.0
        self._phase_molar_mass_g[phase_name] = float(substance.molar_mass)

        normalized: Dict[int, float] = {}
        for raw_cell, raw_moles in cell_moles.items():
            cell = int(raw_cell)
            moles = float(raw_moles)
            if cell < 0 or cell >= self.chem_field.n_cells:
                raise ValueError(f"化学单元号越界: {cell}")
            if not np.isfinite(moles) or moles < 0.0:
                raise ValueError(f"单元 {cell} 的固相摩尔数非法: {moles!r}")
            if moles > 0.0:
                normalized[cell] = normalized.get(cell, 0.0) + moles
                if not np.isfinite(normalized[cell]):
                    raise ValueError(f"单元 {cell} 的固相摩尔数累加溢出")

        total = sum(normalized.values(), 0.0)
        if not np.isfinite(total):
            raise ValueError("固相摩尔数总和溢出")

        grain_counts = {} if cell_grains is None else {
            int(c): int(n) for c, n in cell_grains.items()}
        for cell, moles in normalized.items():
            inventory = self._solid_phase_moles[cell]
            new_total = float(inventory.get(phase_name, 0.0)) + moles
            if not np.isfinite(new_total):
                raise ValueError("固相库存累加溢出")
            inventory[phase_name] = new_total
            previous = self._solid_kinetics[cell].get(phase_name)
            self._solid_kinetics[cell][phase_name] = kinetics.add_grains(
                previous,
                moles,
                substance.molar_mass,
                kinetics_params.density_kg_m3,
                max(1, int(grain_counts.get(cell, 1))),
            )
        self.conservation_ledger.add_input(
            f"place_solid:{phase_name}",
            conservation_audit.solid_phase_elements(phase_name, substance.key),
            total)
        return total

    def place_gas(self, cell_gas_moles: Dict[int, Dict[str, float]]) -> float:
        """向指定化学单元加入气体组分，返回总摩尔数。

        两条路径（按气体组分决定，同一单元内不允许混用）：
          1. CO2(g) / O2(g)：Python 侧气液传质动力学。气体摩尔数保存在
             `_gas_comp_moles`，每个化学步按 kL·A·(Cs-Cb) 注入元素，
             不会在 RunCells 里瞬间溶完。
          2. 其它气体（N2/CH4/H2S/NH3/H2 等）：继续用 PHREEQC 的
             GAS_PHASE 平衡。原因不是偷懒，而是这些气体的溶解态必须
             带独立氧化态（N(-3)/C(-4)/S(-2)），当前"每单元一个溶液 +
             SetConcentrations(元素总量)"的架构无法在注入后保持价态；
             而它们要么溶解度极高（NH3/H2S，动力学限制可忽略），
             要么几乎不溶（N2/CH4/H2），平衡近似不会带来数量级误差。
        """
        if self.rm is None:
            raise RuntimeError("化学系统未初始化，不能投放气体")
        valid_components = set(substances.all_gas_component_names())
        if not cell_gas_moles:
            return 0.0

        normalized: Dict[int, Dict[str, float]] = {}
        for raw_cell, raw_components in cell_gas_moles.items():
            cell = int(raw_cell)
            if cell < 0 or cell >= self.chem_field.n_cells:
                raise ValueError(f"化学单元号越界: {cell}")
            components: Dict[str, float] = {}
            for raw_name, raw_moles in raw_components.items():
                name = str(raw_name)
                moles = float(raw_moles)
                if name not in valid_components:
                    raise ValueError(
                        f"未知气体组分 {name!r}；可选 {sorted(valid_components)}")
                if not np.isfinite(moles) or moles < 0.0:
                    raise ValueError(
                        f"单元 {cell} 的气体 {name} 摩尔数非法: {moles!r}")
                if moles > 0.0:
                    components[name] = components.get(name, 0.0) + moles
                    if not np.isfinite(components[name]):
                        raise ValueError(
                            f"单元 {cell} 的气体 {name} 摩尔数累加溢出")
            if components:
                merged = normalized.setdefault(cell, {})
                for name, moles in components.items():
                    merged[name] = merged.get(name, 0.0) + moles
                    if not np.isfinite(merged[name]):
                        raise ValueError(
                            f"单元 {cell} 的气体 {name} 摩尔数累加溢出")

        requested_gases = {
            name for components in normalized.values() for name in components
        }
        for gas in substances.GAS_SUBSTANCES:
            gas_names = {name for name, _ratio in gas.gas_components}
            if requested_gases & gas_names:
                self._ensure_substance_components(gas)
            requested_gases -= gas_names
            if not requested_gases:
                break

        kinetic_names = set(kinetics.GAS_KINETIC_COMPONENTS)
        kinetic_by_cell: Dict[int, bool] = {}
        for cell, components in normalized.items():
            all_kinetic = set(components) <= kinetic_names
            existing_kinetic = cell in self._gas_kinetic_cells
            has_inventory = bool(self._gas_comp_moles[cell])
            if all_kinetic and has_inventory and not existing_kinetic:
                raise RuntimeError(
                    f"单元 {cell} 已有走平衡 GAS_PHASE 的气体，"
                    "不能再混投 CO2/O2 动力学气体（两条路径的库存语义不同）。"
                    "请分单元投放。")
            if (not all_kinetic) and existing_kinetic and has_inventory:
                raise RuntimeError(
                    f"单元 {cell} 已有 CO2/O2 动力学气体，"
                    "不能再混投其它气体（价态无法用元素总量表示）。"
                    "请分单元投放。")
            kinetic_by_cell[cell] = bool(all_kinetic)

        total = sum(
            (moles for components in normalized.values()
             for moles in components.values()), 0.0)
        if not np.isfinite(total):
            raise ValueError("气体摩尔数总和溢出")
        updates: Dict[int, Dict[str, float]] = {}
        for cell, components in normalized.items():
            inventory = self._gas_comp_moles[cell]
            updates[cell] = {
                name: inventory.get(name, 0.0) + moles
                for name, moles in components.items()
            }
            if any(not np.isfinite(value)
                   for value in updates[cell].values()):
                raise ValueError(f"单元 {cell} 的气体库存累加溢出")
        for cell, components in normalized.items():
            self._gas_comp_moles[cell].update(updates[cell])
            for name, moles in components.items():
                self.conservation_ledger.add_input(
                    "place_gas", conservation_audit.gas_elements(name), moles)
            if kinetic_by_cell[cell]:
                self._gas_kinetic_cells.add(cell)
            else:
                self._pending_gas_cells.add(cell)
        return total

    def solid_moles(self, cell_id: int,
                    phase_name: Optional[str] = None) -> Dict[str, float]:
        """返回某单元固相库存副本；省略相名时返回整个库存。"""
        cell = int(cell_id)
        if cell < 0 or cell >= self.chem_field.n_cells:
            raise ValueError(f"化学单元号越界: {cell}")
        inventory = self._solid_phase_moles[cell]
        if phase_name is None:
            return dict(inventory)
        return {str(phase_name): float(inventory.get(str(phase_name), 0.0))}

    def gas_moles(self, cell_id: int) -> Dict[str, float]:
        """返回某单元气相库存副本。"""
        cell = int(cell_id)
        if cell < 0 or cell >= self.chem_field.n_cells:
            raise ValueError(f"化学单元号越界: {cell}")
        return dict(self._gas_comp_moles[cell])

    def cell_center(self, cell_id: int) -> np.ndarray:
        """化学单元中心坐标（模拟单位，与粒子位置同一坐标系）。"""
        cell = int(cell_id)
        if cell < 0 or cell >= self.chem_field.n_cells:
            raise ValueError(f"化学单元号越界: {cell}")
        n = int(self.chem_field.n_chem_cells_per_dim)
        ix = cell % n
        iy = (cell // n) % n
        iz = cell // (n * n)
        fraction = (np.array([ix, iy, iz], dtype=np.float64) + 0.5) / float(n)
        return self.domain_min + fraction * self.domain_size

    def set_gas_transfer_areas(self, cell_areas: Dict[int, float]) -> None:
        """登记每个化学单元里可见气泡的总表面积（m²），供传质使用。

        GUI 每帧按 Σ4πr² 统计；未列出的单元面积归 0（气泡不可见 =
        没有液侧界面，传质自然为 0）。
        """
        areas = np.zeros(self.chem_field.n_cells, dtype=np.float64)
        for raw_cell, raw_area in cell_areas.items():
            cell = int(raw_cell)
            area = float(raw_area)
            if cell < 0 or cell >= self.chem_field.n_cells:
                continue
            if not np.isfinite(area) or area < 0.0:
                raise ValueError(f"单元 {cell} 的气液传质面积非法: {raw_area!r}")
            areas[cell] = area
        self._gas_transfer_area = areas

    def set_kinetics_time_scale(self, scale: float) -> None:
        """设置动力学加速倍率（1.0 = 真实化学时间）。"""
        value = float(scale)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"动力学倍率必须为正: {scale!r}")
        self._kinetics_time_scale = value

    def set_heater(
        self,
        power_w: float,
        region_fraction: float = 1.0,
        enabled: bool = True,
    ) -> int:
        """设置底部加热器：功率（W）与区域（占底面积比例），返回覆盖单元数。"""
        return self.thermal.set_heater(power_w, region_fraction, enabled)

    def set_vessel(
        self,
        mode: str = "open",
        preset: str = "glass_jar",
        headspace_l: Optional[float] = None,
    ) -> VesselModel:
        """切换容器开口/密封与耐压预设；会重置顶空库存与压力。"""
        self.vessel = VesselModel(
            mode=mode, preset=preset, headspace_l=headspace_l)
        self.headspace_pressure_bar = self.vessel.last_pressure_bar
        # 新容器自带一份新空气、排气计数归零：守恒账从这里重新起算。
        self.rebaseline_conservation(f"切换容器 {mode}/{preset}")
        return self.vessel

    def set_combustion(
        self,
        enabled: bool = True,
        ignition_threshold_c: Optional[float] = None,
        pyrolysis_threshold_c: Optional[float] = None,
    ) -> combustion.CombustionModel:
        """设置燃烧开关与点火线/热解线；None = 保持当前阈值。"""
        self.combustion.enabled = bool(enabled)
        if ignition_threshold_c is not None:
            self.combustion.set_ignition_threshold(float(ignition_threshold_c))
        if pyrolysis_threshold_c is not None:
            self.combustion.set_pyrolysis_threshold(
                float(pyrolysis_threshold_c))
        return self.combustion

    def set_fire(
        self,
        enabled: bool = True,
        spread_speed_mm_s: Optional[float] = None,
        reach_mm: Optional[float] = None,
        spark_radius_mm: Optional[float] = None,
    ) -> fire.FireModel:
        """设置火焰蔓延开关与参数；None = 保持当前值。

        GUI 用毫米口径（mm/s、mm），模型内部一律用米，换算只在这里做一次。
        """
        self.fire.enabled = bool(enabled)
        if spread_speed_mm_s is not None:
            self.fire.set_spread_speed(float(spread_speed_mm_s) / 1000.0)
        if reach_mm is not None:
            self.fire.set_reach(float(reach_mm) / 1000.0)
        if spark_radius_mm is not None:
            self.fire.set_spark_radius(float(spark_radius_mm) / 1000.0)
        return self.fire

    def _ensure_gas_component_registered(self, component_name: str) -> None:
        """确保燃烧产物的气相组分已登记（PHREEQC 只认注册过的气体组分）。"""
        name = str(component_name)
        for gas in substances.GAS_SUBSTANCES:
            if any(comp == name for comp, _ratio in gas.gas_components):
                self._ensure_substance_components(gas)
                return
        raise RuntimeError(
            f"燃烧产物气相组分 {name!r} 没有对应的气体物质定义，"
            f"不能写入 GAS_PHASE 库存")

    def _step_thermal(self, dt: float,
                      heat_source_w: Optional[np.ndarray] = None) -> Dict[str, float]:
        """按物理时间推进温度场，返回本帧热学统计。

        每帧在粒子→单元映射之后调用：粒子移动带来的单元水量变化会
        立即反映到热容里。固体质量从 _solid_phase_moles × 摩尔质量缓存
        换算，投放/溶解/析出后自动跟上，不需要额外记账。
        """
        n_cells = self.chem_field.n_cells
        counts = np.asarray(self.chem_field.cell_counts, dtype=np.float64)
        water_kg = (counts * float(self.chem_field.particle_volume)
                    * WATER_DENSITY_KG_M3)
        solid_kg = np.zeros(n_cells, dtype=np.float64)
        for cell, inventory in enumerate(self._solid_phase_moles):
            total_g = 0.0
            for phase, moles in inventory.items():
                mm = self._phase_molar_mass_g.get(phase)
                if mm is not None:
                    total_g += float(moles) * mm
            if not total_g:
                continue
            solid_kg[cell] = total_g / 1000.0
        # 分解残渣（K2MnO4 等）同样占质量和热容，不能因为不参与化学就漏掉。
        for cell, inventory in enumerate(self._residue_moles):
            for name, moles in inventory.items():
                mm = self._phase_molar_mass_g.get(name)
                if mm is not None:
                    solid_kg[cell] += float(moles) * mm / 1000.0

        result = self.thermal.step(
            dt,
            water_kg=water_kg,
            solid_kg=solid_kg,
            pressure_bar=self.headspace_pressure_bar,
            a_water=self._water_activity_by_cell,
            heat_source_w=heat_source_w,
        )
        # 本帧蒸发量留给容器模型（闭口时进顶空、开口时逸出）。
        self._last_vapor_moles = result.vapor_moles
        total_vapor = float(np.sum(result.vapor_moles))
        self.vessel.add_vapor(total_vapor)

        # 用含水单元的水量加权温升与平均水活度更新顶空压力（0D 模型）。
        wet = water_kg > 0.0
        if np.any(wet):
            weights = water_kg[wet]
            mean_temp = float(np.average(self.thermal.cell_temp[wet],
                                         weights=weights))
            mean_aw = float(np.average(self._water_activity_by_cell[wet],
                                       weights=weights))
        else:
            mean_temp = float(np.mean(self.thermal.cell_temp))
            mean_aw = 1.0
        self.headspace_pressure_bar = self.vessel.update(mean_temp, mean_aw)
        if self.vessel.burst and self.failure_reason is None:
            self.failure_reason = self.vessel.burst_reason

        return {
            "temperature_max_c": float(self.thermal.cell_temp.max()),
            "temperature_mean_c": float(self.thermal.cell_temp.mean()),
            "evaporated_kg": float(self.thermal.evaporated_kg.sum()),
            "boiling_cells": int(np.count_nonzero(result.boiling_cells)),
            "temperature_limited": bool(result.hit_temperature_limit),
            "vapor_moles": total_vapor,
            "vessel_pressure_bar": float(self.headspace_pressure_bar),
            "vessel_peak_pressure_bar": float(self.vessel.peak_pressure_bar),
            "vessel_mode": "open" if self.vessel.is_open else "closed",
            "vessel_limit_bar": (
                None if self.vessel.is_open
                else float(self.vessel.pressure_limit_bar)),
            "experiment_failed": self.failure_reason is not None,
            "failure_reason": self.failure_reason,
        }

    def _cell_centers_meters(self) -> np.ndarray:
        """化学单元中心（米），(n_cells, 3)。域变了才重算。"""
        n = int(self.chem_field.n_chem_cells_per_dim)
        key = (n, tuple(np.round(self.domain_min, 9)),
               tuple(np.round(self.domain_size, 9)))
        if self._cell_centers_m_key == key and self._cell_centers_m_cache is not None:
            return self._cell_centers_m_cache
        flat = np.arange(n * n * n, dtype=np.float64)
        frac = np.stack([flat % n, (flat // n) % n, flat // (n * n)],
                        axis=1) + 0.5
        frac /= float(n)
        self._cell_centers_m_cache = (
            self.domain_min[None, :] + frac * self.domain_size[None, :]
        ) * float(CONFIG.METERS_PER_UNIT)
        self._cell_centers_m_key = key
        return self._cell_centers_m_cache

    def _fire_inputs(self, dt: float) -> Optional[fire.FireInputs]:
        """把当前粒子/单元状态打包成火焰层的一帧输入。

        液相燃料按粒子逐个给（火头要在粒子之间蔓延），固相和气相燃料按
        单元给（它们是库存不是粒子，只能以单元中心为位置）。
        """
        n_cells = self.chem_field.n_cells
        ids = self._row_ids
        if ids is None:
            ids = np.zeros(0, dtype=np.int64)
        positions_units = self._get_particle_positions()
        if positions_units is None:
            positions_units = np.zeros((0, 3), dtype=np.float64)
        positions_units = np.asarray(positions_units, dtype=np.float64)
        if ids.size != positions_units.shape[0]:
            # 位置和 id 行数对不上说明物理层刚被替换，本帧不推进火焰
            return None

        cells = np.full(ids.size, -1, dtype=np.int64)
        types = np.zeros(ids.size, dtype=np.int32)
        fracs = np.full(ids.size, -1.0, dtype=np.float64)
        if ids.size:
            if self._particle_cell_ids is not None:
                cells[:] = self._particle_cell_ids[ids]
            if self._fluid_type_by_id is not None:
                # 三张按 id 索引的表同生同长，扩容只能走同一个入口
                self._ensure_solution_rows(int(ids.max()) + 1)
                types[:] = self._fluid_type_by_id[ids]
            if self._liquid_fuel_fraction is not None:
                fracs[:] = self._liquid_fuel_fraction[ids]

        fuel_keys = np.zeros(ids.size, dtype="<U16")
        for type_int, spec in combustion.LIQUID_FUEL_BY_FLUID_TYPE.items():
            fuel_keys[types == type_int] = spec.key
        # 份额 -1 表示"还没解析过"（燃烧扫描才会补值）：按流体类型认燃料，
        # 不能因为份额没解析就把火头挡在外面。
        live = (fracs > 0.0) | ((fracs < 0.0) & (fuel_keys != ""))
        keep = (cells >= 0) & (cells < n_cells) & live & (fuel_keys != "")

        cell_fuel_keys: Dict[int, List[str]] = {}
        for cell, inventory in enumerate(self._gas_comp_moles):
            for comp, moles in inventory.items():
                spec = combustion.GAS_FUEL_BY_COMPONENT.get(str(comp))
                if spec is not None and float(moles) > 0.0:
                    cell_fuel_keys.setdefault(cell, []).append(spec.key)
        for cell, inventory in enumerate(self._solid_phase_moles):
            for phase_name, moles in inventory.items():
                spec = combustion.SOLID_FUEL_BY_PHASE.get(str(phase_name))
                if spec is not None and float(moles) > 0.0:
                    cell_fuel_keys.setdefault(cell, []).append(spec.key)

        n_dim = int(self.chem_field.n_chem_cells_per_dim)
        cell_size_m = float(np.max(self.domain_size)) / float(n_dim) \
            * float(CONFIG.METERS_PER_UNIT)
        # 罐里还有游离氧才算"有氧可烧"；但黑火药/硝糖这类燃料自己带氧化剂，
        # 空气烧干了火也不该灭——只要燃料颗粒旁边还锁着化合氧。少了这一条，
        # 密闭罐里的黑火药会在顶空氧吃干后凭空熄灭。
        oxygen_ready = bool(self.vessel.is_open
                            or self.vessel.available_oxygen_moles() > 0.0)
        if not oxygen_ready:
            for cell in cell_fuel_keys:
                if oxidizer_ledger.available_o2((
                        self._solid_phase_moles[cell],
                        self._residue_moles[cell])) > 0.0:
                    oxygen_ready = True
                    break
        return fire.FireInputs(
            dt_s=float(dt),
            ids=ids[keep].astype(np.int64, copy=False),
            positions_m=positions_units[keep] * float(CONFIG.METERS_PER_UNIT),
            cells=cells[keep].astype(np.int32, copy=False),
            fuel_keys=fuel_keys[keep],
            cell_temps_c=self.thermal.cell_temp,
            cell_fuel_keys=cell_fuel_keys,
            cell_centers_m=self._cell_centers_meters(),
            cell_size_m=cell_size_m,
            oxygen_ready=bool(self.vessel.is_open
                              or self.vessel.available_oxygen_moles() > 0.0),
        )

    def spark_at(self, position_units, radius_mm: Optional[float] = None) -> Dict:
        """在点击处（模拟单位，与粒子位置同坐标系）打一个火花。

        明火直接点燃半径内的燃料，不看温度场 —— 25 °C 的乙醇也被点着，
        这就是酒精灯的工作方式。半径缺省用面板上设的"火花半径"。
        """
        inputs = self._fire_inputs(0.0)
        if inputs is None:
            raise RuntimeError("物理层还没就绪，无法打火花")
        if radius_mm is not None:
            self.fire.set_spark_radius(float(radius_mm) / 1000.0)
        center_m = (np.asarray(position_units, dtype=np.float64).reshape(3)
                    * float(CONFIG.METERS_PER_UNIT))
        result = self.fire.spark(inputs, center_m)
        return {
            "particles_ignited": int(result.particles),
            "cells_ignited": int(result.cells),
            "fuel_keys": list(result.fuel_keys),
            "spark_radius_mm": float(self.fire.spark_radius_m) * 1000.0,
        }

    # ------------------------------------------------------------------
    # 单元孔隙气体薄层：播种空气、通大气判定、每帧输运、按单元扣氧
    # ------------------------------------------------------------------
    WATER_SEALS_AIR_L = 1.0e-12

    def _seed_gas_film_air(self) -> None:
        """第一次推进时给每个有气空间的单元铺一层氧。

        只播一次：之后气空间变大（水蒸发/流走）腾出的空间，敞口杯由通大气
        边界弛豫补回，密闭内部保持原有氧——这才是"密闭罐头的氧会被烧光"、
        "水底下的火自己灭"的正确方向。

        开口容器：空气无限，每格直接按空气含氧量铺。
        密封容器：孔隙气顶和容器顶空是**同一份空气**的两个视图，不能各存一份。
        所以这层氧不是白撒的，而是从顶空那份氧里按体积比例搬过来的：孔隙气空间
        占多少体积就拿多少份额，剩下的留在顶空由顶空里的火直接用。曾经先按空气
        量硬撒一遍再从顶空扣，孔隙体积比顶空大时扣过头会把顶空氧清零——于是
        密闭罐里的甲烷明明有氧却点不着。
        """
        if self._gas_film_seeded:
            return
        water_l = self._chem_cell_water_liters()
        temp_c = self.thermal.cell_temp
        air_per_cell = [
            gas_transport.atmospheric_o2_moles(
                self.gas_film.gas_volume_l(float(water_l[cell])),
                float(temp_c[cell]))
            for cell in range(self.gas_film.n_cells)]
        pore_capacity = float(sum(air_per_cell))
        head_capacity = gas_transport.atmospheric_o2_moles(
            float(self.vessel.headspace_l),
            float(self.vessel.last_temperature_c))
        if self.vessel.is_open:
            fraction = 1.0
            moved = 0.0
        else:
            available = self.vessel.available_oxygen_moles()
            total_capacity = pore_capacity + head_capacity
            # 同一份空气按体积分：孔隙与顶空谁的气空间大谁多拿。注意这隐含
            # "顶空体积 + 孔隙体积 = 容器里全部气空间"，两者口径不一致时
            # （例如域 4 L 却设了 0.3 L 顶空）氧会被摊薄，这是口径问题不是模型问题。
            fraction = (available / total_capacity
                        if total_capacity > 0.0 else 0.0)
            moved = min(available, pore_capacity * fraction)
        for cell in range(self.gas_film.n_cells):
            moles = air_per_cell[cell] * fraction
            if moles > 0.0:
                self.gas_film.add(cell, "O2(g)", moles)
        self._gas_film_seeded = True
        if not self.vessel.is_open and moved > 0.0:
            self.vessel.consume_oxygen(moved)

    def _gas_exposed_mask(self, water_l: np.ndarray) -> np.ndarray:
        """该单元上方有没有水封住：从顶往下扫，一旦某层含水，其下全部失连。

        固体不算封堵——粉末堆的颗粒之间本来就是连通的孔隙，黑火药摊在桌面上
        当然能烧；只有水会真的把气堵死（这也是水下火焰自灭的原因）。
        """
        n = int(self.chem_field.n_chem_cells_per_dim)
        stride = n * n
        exposed = np.ones(self.gas_film.n_cells, dtype=bool)
        sealed_column = np.zeros(stride, dtype=bool)
        for z in range(n - 1, -1, -1):
            layer = slice(z * stride, (z + 1) * stride)
            exposed[layer] = ~sealed_column
            wet = np.asarray(water_l[layer], dtype=np.float64) > self.WATER_SEALS_AIR_L
            sealed_column = sealed_column | wet
        return exposed

    def _step_gas_transport(self, dt: float) -> Dict[str, float]:
        """推进薄层：分解放的氧先摊开，再让燃烧去取（顺序见 step()）。"""
        self._seed_gas_film_air()
        if not self.gas_film.enabled:
            return {"gas_diffused_mol": 0.0, "gas_vented_mol": 0.0}
        water_l = self._chem_cell_water_liters()
        # 密封罐：薄层与顶空是同一罐空气，氧的交换目标取顶空的实际氧分压。
        # 敞口杯传 None，薄层自己钉在空气值上（无限空气，不用向谁要）。
        o2_target_fraction: Optional[float] = None
        if not self.vessel.is_open:
            dry = self.vessel.gas_composition()
            total_dry = float(sum(dry.values()))
            o2_target_fraction = (
                float(dry.get("O2", 0.0)) / total_dry if total_dry > 0.0 else 0.0)
        vent_sink: Dict[str, float] = {}
        stats = self.gas_film.step(
            float(dt), water_l, self._gas_exposed_mask(water_l),
            self.thermal.cell_temp, vent_sink,
            atmosphere_open=bool(self.vessel.is_open),
            o2_target_fraction=o2_target_fraction)
        for name, moles in vent_sink.items():
            # add_gas 自己分辨开口（记排气）与密封（进顶空），这里不改口径。
            self.vessel.add_gas({str(name): float(moles)})
        # 密封罐补进薄层的氧得从顶空扣——不扣就是无中生有。扣不干净的那点
        # 记在 o2_unpaid_mol 里亮出来（顶空快见底时才会出现，量级 < 一格空气）。
        intake = float(stats.get("o2_intake_mol", 0.0))
        if intake > 0.0:
            taken = self.vessel.consume_oxygen(intake)
            stats["o2_unpaid_mol"] = max(0.0, intake - float(taken))
        return stats

    def _cell_oxygen_states(self,
                            cells) -> Dict[int, gas_transport.CellOxygen]:
        """给有燃料的单元各准备一份 CellOxygen（现成氧 + 氧分压 + 化合氧）。

        固体氧化剂只加进"还能烧多少"（moles），不加进"烧得多快"：本格只要还
        有氧化剂，粉末磨在一起就是直接接触，速率就按该燃料自己的燃速走。
        """
        self._seed_gas_film_air()
        water_l = self._chem_cell_water_liters()
        temp_c = self.thermal.cell_temp
        states: Dict[int, gas_transport.CellOxygen] = {}
        for raw_cell in cells:
            cell = int(raw_cell)
            bubble = float(self._gas_comp_moles[cell].get("O2(g)", 0.0))
            state = self.gas_film.oxygen_state(
                cell, float(water_l[cell]), float(temp_c[cell]), bubble)
            solid_o2 = oxidizer_ledger.available_o2((
                self._solid_phase_moles[cell], self._residue_moles[cell]))
            state.solid_o2_moles = solid_o2
            if solid_o2 > 0.0:
                # 本格空气之外还有化合氧可烧，燃烧上限要一起算。
                # 这里以前拿 solid_o2/need（"库存够不够把这格燃料全氧化"）
                # 顶替本地氧分压：黑火药 0.238、硝糖 0.076。再经
                # gas_transport.oxygen_rate_factor = min(1, frac/0.2095) 折算，
                # 高于 0.2095 的黑火药被钳回 1.0（毫无影响），硝糖在缺氧格
                # 只剩 0.076/0.2095=0.363 —— 整个燃烧过程慢 2.75×。可真实的
                # 富燃混合物本来就喂不满全部化学计量需氧，它照样按自己的燃速
                # 烧，只是烧不满、余下 CO 和黑烟。"够不够"是总量封顶该管的
                # （combustion._burn_amount 的 limit），不该管速率。
                state.moles += solid_o2
                state.mole_fraction = max(
                    state.mole_fraction, gas_transport.AIR_O2_FRACTION)
            states[cell] = state
        return states

    def _take_cell_oxygen(self, cell: int, moles: float) -> float:
        """按单元扣氧：先夺固体氧化剂的化合氧，再扣薄层，最后扣气泡库存。

        顺序按"谁离反应面最近"：本格有固体氧化剂时先夺晶格氧（氧化剂就嵌在
        燃料中间，预制混合物不等空气），氧化剂断了才吃薄层与气泡库存里的游离
        氧。反过来先扣薄层，在名义步长下火焰永远吃得到新鲜空气，实测 KNO3 的
        贡献从 50 ms 步长的 1.0e-2 mol 一路掉到 1.6 ms 步长的 0——火药在画面
        里变成"吸氧"。返回扣不到的差额。
        """
        cell = int(cell)
        want = max(0.0, float(moles))
        if want <= 0.0:
            return 0.0
        taken = 0.0
        remaining = want
        bill = oxidizer_ledger.withdraw(remaining, (
            self._solid_phase_moles[cell], self._residue_moles[cell]))
        if bill.o2_moles > 0.0:
            for _, _, residue_phase, residue_moles in bill.consumed:
                self._add_solid_product(cell, residue_phase, residue_moles)
            self._oxidizer_o2_used_mol += bill.o2_moles
            self._oxidizer_heat_w[cell] = (
                float(self._oxidizer_heat_w[cell]) + bill.heat_j)
            taken += bill.o2_moles
            remaining -= bill.o2_moles
        if remaining > 1.0e-15:
            got = self.gas_film.take_oxygen(cell, remaining)
            remaining -= got
            taken += got
        if remaining > 1.0e-15:
            inventory = self._gas_comp_moles[cell]
            have = float(inventory.get("O2(g)", 0.0))
            use = min(have, remaining)
            if use > 0.0:
                left = have - use
                if left <= 1.0e-15:
                    inventory.pop("O2(g)", None)
                else:
                    inventory["O2(g)"] = left
                taken += use
                remaining -= use
        return max(0.0, remaining)

    def _take_cell_gas(self, cell: int, name: str, moles: float) -> float:
        """按单元扣一种游离气体：先扣孔隙薄层，再扣本格气泡库存。返回实扣摩尔数。

        顺序是薄的先扣，因为它就是身边那层气。扣不到就是真没有——Cl2/NH3/HCl
        没有在晶格里的另一本账，不像氧气那样还能回头夺固体氧化剂。
        """
        cell = int(cell)
        target = str(name)
        want = max(0.0, float(moles))
        if want <= 0.0:
            return 0.0
        taken = 0.0
        for inventory in (self.gas_film.species_moles[cell],
                          self._gas_comp_moles[cell]):
            remaining = want - taken
            if remaining <= 1.0e-15:
                break
            have = float(inventory.get(target, 0.0))
            use = min(have, remaining)
            if use <= 0.0:
                continue
            left = have - use
            if left <= 1.0e-15:
                inventory.pop(target, None)
            else:
                inventory[target] = left
            taken += use
        return taken

    def _step_gas_combinations(self, dt: float) -> Dict[str, object]:
        """气-气化合：同一格里撞上的两种气体变成第三种东西（放热、出烟）。

        跑在输运之后、燃烧之前：刚扩散进本格的 NH3 与 HCl 要当帧成烟，刚生成的
        HCl 也要在这一帧被邻格扩散过来的氨看见。浓度口径用**孔隙气体积**而不是
        水量（气相反应发生在气相里），体积与扣账口径都和 gas_transport 同一个数。

        只处理单元侧（薄层 + 气泡）。顶空是 0-D 单格，它自己那层的化合等于
        "整罐空气立即混匀"，在顶空里做白烟看不到烟带，所以不做。
        HCl 生成在水下时先进薄层，它溶回水的那一步由 phase_transitions 的
        HCl 挥发/吸收通路处理，本层不重复扣。
        """
        n_cells = self.chem_field.n_cells
        self._gas_combination_heat_w = np.zeros(n_cells, dtype=np.float64)
        stats: Dict[str, object] = {
            "gas_combination_mol": 0.0,
            "gas_combination_heat_w": 0.0,
            "gas_combination_cells": 0,
            "smoke_extent_mol": 0.0,
            "gas_combination_channels": {},
        }
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return stats
        water_l = self._chem_cell_water_liters()
        temps = self.thermal.cell_temp
        touched = 0
        for cell in range(n_cells):
            film = self.gas_film.species_moles[cell]
            if not gas_combination.may_react(film):
                continue
            bubbles = self._gas_comp_moles[cell]
            pooled: Dict[str, float] = dict(film)
            for gas_name, moles in bubbles.items():
                pooled[str(gas_name)] = (
                    float(pooled.get(str(gas_name), 0.0)) + float(moles))
            results = gas_combination.step_cell(
                pooled, self.gas_film.gas_volume_l(water_l[cell]),
                float(temps[cell]), dt)
            if not results:
                continue
            touched += 1
            for result in results:
                spec = gas_combination.COMBINATIONS[result.key]
                # 实扣到的摩尔数可能少于纹据（薄层和气泡的总和就是 pooled，
                # 正常恰好相等；不等只说明有别的路径同帧动过这两本账），
                # 那就按实扣比例产物，绝不产出扣不上的那部分。
                scale = 1.0
                for gas_name, want in result.consumed:
                    got = self._take_cell_gas(cell, gas_name, want)
                    if want > 0.0:
                        scale = min(scale, got / want)
                if scale <= 0.0:
                    continue
                for gas_name, made in result.gas_products:
                    self._add_gas_product(
                        cell, gas_name, made * scale, water_l[cell])
                for phase_name, made in result.smoke_products:
                    self._add_solid_product(cell, phase_name, made * scale)
                extent = result.extent_mol * scale
                heat_w = result.heat_j * scale / dt
                self._gas_combination_heat_w[cell] = (
                    float(self._gas_combination_heat_w[cell]) + heat_w)
                stats["gas_combination_mol"] = (
                    float(stats["gas_combination_mol"]) + extent)
                stats["gas_combination_channels"][spec.key] = (
                    float(stats["gas_combination_channels"].get(spec.key, 0.0))
                    + extent)
                if spec.smoke:
                    stats["smoke_extent_mol"] = (
                        float(stats["smoke_extent_mol"]) + extent)
                # 扣账成功才报现象；多格同通道只留一条（渲染只需要"本帧发生过"）。
                self._frame_observations["combination_" + spec.key] = spec.label
        stats["gas_combination_cells"] = touched
        stats["gas_combination_heat_w"] = float(
            np.sum(self._gas_combination_heat_w))
        return stats

    def _step_fire(self, dt: float) -> Dict[str, object]:
        """按物理时间推进火头：延烧、熄灭，并产出本帧 burning_keys。

        必须在 _step_combustion 之前调用：燃烧模型要靠这份 key 清单
        知道"哪些单元的火已经烧到了"，从而无视 300 °C 上限直接烧。
        """
        stats: Dict[str, object] = {
            "fire_enabled": bool(self.fire.enabled and self.combustion.enabled),
            "burning_particles": 0,
            "burning_cells": 0,
            "newly_ignited_particles": 0,
            "newly_ignited_cells": 0,
            "extinguished_particles": 0,
            "extinguished_cells": 0,
            "oxygen_starved": False,
        }
        self._fire_burning_keys = {}
        if not (self.fire.enabled and self.combustion.enabled):
            return stats
        inputs = self._fire_inputs(dt)
        if inputs is None:
            return stats
        result = self.fire.step(inputs)
        self._fire_burning_keys = result.burning_keys_by_cell
        stats.update({
            "burning_particles": int(result.burning_particles),
            "burning_cells": len(result.burning_cells),
            "newly_ignited_particles": int(result.newly_ignited_particles.size),
            "newly_ignited_cells": len(result.newly_ignited_cells),
            "extinguished_particles": int(result.extinguished_particles),
            "extinguished_cells": int(result.extinguished_cells),
            "oxygen_starved": bool(result.oxygen_starved),
        })
        return stats

    def _flame_ion_columns(self) -> List[Tuple[str, int]]:
        """焰色要读的离子列 [(元素, comp_names 下标)]，组分表变了才重算。"""
        key = tuple(self.comp_names)
        if self._flame_ion_columns_key != key:
            self._flame_ion_col_cache = [
                (name, self.comp_names.index(name))
                for name in fire.FLAME_EMISSIONS
                if name in self.comp_names]
            self._flame_ion_columns_key = key
        return self._flame_ion_col_cache

    def get_particle_flame_rgb(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """引擎行序的火焰颜色与掩码：((N,3) 0..1, (N,) 是否在烧)。

        颜色由"燃料本色 + 单元预热程度（黑体色温）+ 该粒子里的焰色反应
        离子"三样合成（见 fire.flame_rgb）。没在烧的粒子颜色无意义，
        调用方按掩码取用。
        """
        ids = self._row_ids
        if ids is None or ids.size == 0:
            return None
        burning = self.fire.burning_mask(ids)
        colors = np.zeros((ids.size, 3), dtype=np.float64)
        if not np.any(burning):
            return colors, burning

        types = self._fluid_type_by_id[ids] if self._fluid_type_by_id is not None \
            else np.zeros(ids.size, dtype=np.int32)
        cells = self._particle_cell_ids[ids] if self._particle_cell_ids is not None \
            else np.full(ids.size, -1, dtype=np.int32)
        solutions = self._particle_solutions
        ion_cols = self._flame_ion_columns()
        for row in np.flatnonzero(burning):
            spec = combustion.LIQUID_FUEL_BY_FLUID_TYPE.get(int(types[row]))
            cell = int(cells[row])
            if spec is None or not 0 <= cell < self.chem_field.n_cells:
                continue
            emissions = None
            if solutions is not None and ion_cols:
                emissions = {
                    name: float(solutions[ids[row], col])
                    for name, col in ion_cols}
            colors[row] = fire.flame_rgb(
                spec, float(self.thermal.cell_temp[cell]), emissions)
        return colors, burning

    def get_solid_flame_rgb(self, cells, substance_keys):
        """静止固体晶粒的火焰色与在烧掩码（两者按晶粒顺序对齐输入）。

        静止晶粒不在引擎的流体行里，火头对固相是按化学单元记账的，所以
        这里按"该晶粒所在单元里这种燃料已被火头烧到"判定；焰色只看燃料
        本色和单元温度（固相没有自己的溶液，离子焰色无从谈起）。
        """
        cells = np.asarray(cells, dtype=np.int64).reshape(-1)
        keys = np.asarray(substance_keys, dtype="<U16").reshape(-1)
        colors = np.zeros((cells.size, 3), dtype=np.float64)
        burning = np.zeros(cells.size, dtype=bool)
        n_cells = int(self.chem_field.n_cells)
        for index in range(cells.size):
            cell = int(cells[index])
            key = str(keys[index])
            if not 0 <= cell < n_cells:
                continue
            if key not in self._fire_burning_keys.get(cell, ()):
                continue
            spec = combustion.FUELS.get(key)
            if spec is None:
                continue
            burning[index] = True
            colors[index] = fire.flame_rgb(
                spec, float(self.thermal.cell_temp[cell]))
        return colors, burning

    def _step_combustion(self, dt: float) -> Dict[str, float]:
        """按物理时间推进燃烧/热解，返回本帧燃烧统计。

        燃料来源三路：
          - 气相：_gas_comp_moles 里的可燃组分（H2/CH4/H2S/NH3，气泡库存）；
          - 固相：_solid_phase_moles 里的 Sulfur / C（动力学库存）；
          - 液相：按稳定 particleId 记录的燃料粒子剩余份额。
        密封容器的顶空可燃气体由 CombustionModel 单独处理（LFL/UFL 判据）。

        放热经 heat_source_w 交给温度场；单元燃烧产物留在气泡库存里继续
        参与化学（例如 SO2 溶解），水蒸气与顶空产物直接进容器模型。
        爆燃（燃烧速率/升压速率超阈）按"烧杯碎裂"记入 failure_reason。
        """
        n_cells = self.chem_field.n_cells
        stats: Dict[str, float] = {
            "combustion_enabled": bool(self.combustion.enabled),
            "combustion_burned_mol": 0.0,
            "pyrolysis_burned_mol": 0.0,
            "combustion_heat_w": 0.0,
            "combustion_active_cells": 0,
            "o2_consumed_mol": 0.0,
            # 本帧从固体氧化剂晶格里夺走的氧（J 与 mol），黑火药/硝糖的命脉
            "o2_from_solid_mol": 0.0,
            "oxidizer_heat_w": 0.0,
            "deflagration": False,
            "deflagration_reason": None,
            # 本帧各燃料的消耗速率 {中文名: mol/s}，GUI 用它显示"谁在烧"。
            "combustion_fuel_rates": {},
        }
        self._combustion_heat_w = np.zeros(n_cells, dtype=np.float64)
        # 夺氧账本按帧归零：_take_cell_oxygen 往里累加本帧的焦耳与摩尔数
        self._oxidizer_heat_w = np.zeros(n_cells, dtype=np.float64)
        self._oxidizer_o2_used_mol = 0.0
        if not self.combustion.enabled:
            return stats
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return stats

        cell_fuel_moles: Dict[int, Dict[str, float]] = {}

        # ── 气相燃料（单元气泡库存）──
        for cell, inventory in enumerate(self._gas_comp_moles):
            for comp, moles in inventory.items():
                spec = combustion.GAS_FUEL_BY_COMPONENT.get(str(comp))
                if spec is None or moles <= 0.0:
                    continue
                cell_fuel_moles.setdefault(cell, {})[spec.key] = float(moles)

        # ── 固相燃料（动力学库存）──
        for cell, inventory in enumerate(self._solid_phase_moles):
            for phase, moles in inventory.items():
                spec = combustion.SOLID_FUEL_BY_PHASE.get(str(phase))
                if spec is None or moles <= 0.0:
                    continue
                cell_fuel_moles.setdefault(cell, {})[spec.key] = float(moles)

        # ── 液相燃料（按 particleId 的剩余份额）──
        liquid_targets: Dict[
            int, Dict[str, Tuple[combustion.FuelSpec, np.ndarray, float]]] = {}
        ids = self._row_ids
        if (ids is not None and ids.size > 0
                and self._particle_cell_ids is not None):
            self._ensure_solution_rows(int(ids.max()) + 1)
            cells = self._particle_cell_ids[ids]
            types = self._fluid_type_by_id[ids]
            fracs = np.array(
                self._liquid_fuel_fraction[ids], dtype=np.float64, copy=True)
            unknown = fracs < 0.0
            if np.any(unknown):
                unk_ids = ids[unknown]
                unk_types = types[unknown]
                resolved = np.zeros(unk_ids.size, dtype=np.float64)
                for type_int in combustion.LIQUID_FUEL_BY_FLUID_TYPE:
                    resolved[unk_types == type_int] = 1.0
                self._liquid_fuel_fraction[unk_ids] = resolved
                fracs[unknown] = resolved
            valid = (cells >= 0) & (cells < n_cells) & (fracs > 0.0)
            if np.any(valid):
                volume = float(self.chem_field.particle_volume)
                for type_int, spec in combustion.LIQUID_FUEL_BY_FLUID_TYPE.items():
                    mask = valid & (types == type_int)
                    if not np.any(mask):
                        continue
                    mpp = spec.moles_per_particle(volume)
                    v_ids = ids[mask]
                    v_cells = cells[mask]
                    v_fracs = fracs[mask]
                    for cell in np.unique(v_cells):
                        sel = v_cells == cell
                        frac_sum = float(np.sum(v_fracs[sel]))
                        if frac_sum <= 0.0:
                            continue
                        cell_key = int(cell)
                        fuels = cell_fuel_moles.setdefault(cell_key, {})
                        fuels[spec.key] = (
                            fuels.get(spec.key, 0.0) + frac_sum * mpp)
                        liquid_targets.setdefault(cell_key, {})[spec.key] = (
                            spec, v_ids[sel], frac_sum)

        # 每格自己的氧：孔隙薄层 + 气泡库存 + 固体氧化剂的化合氧。摩尔数封顶
        # "还能烧多少"，摩尔分数决定"烧得多快"——这就是缺氧自灭与火靠氧爬的
        # 机制入口。
        cell_o2 = (self._cell_oxygen_states(cell_fuel_moles.keys())
                   if self.gas_film.enabled else None)

        result = self.combustion.step(
            dt,
            self.thermal.cell_temp,
            cell_fuel_moles,
            headspace_moles=self.vessel.gas_composition(),
            vessel_open=self.vessel.is_open,
            available_oxygen_mol=self.vessel.available_oxygen_moles(),
            headspace_temperature_c=float(self.vessel.last_temperature_c),
            headspace_pressure_bar=float(self.headspace_pressure_bar),
            # 火头已经烧到的单元无视温度直接烧（温度场钳在 300 °C，
            # 等不到自燃点）；不在清单里的燃料仍按原来的温度判据点火。
            burning_keys=self._fire_burning_keys,
            cell_o2=cell_o2,
        )

        stats["combustion_burned_mol"] = float(result.combustion_moles)
        stats["pyrolysis_burned_mol"] = float(result.pyrolysis_moles)
        stats["o2_consumed_mol"] = float(result.o2_consumed_mol)
        stats["combustion_active_cells"] = int(result.active_cells)
        stats["deflagration"] = bool(result.deflagration)
        stats["deflagration_reason"] = result.deflagration_reason

        # ── 扣减三路燃料库存 ──
        exhausted: List[int] = []
        burned_by_fuel: Dict[str, float] = {}
        for cell, amounts in result.fuel_burned.items():
            for key, raw_amount in amounts.items():
                spec = combustion.FUELS[str(key)]
                amount = float(raw_amount)
                if amount <= 0.0:
                    continue
                burned_by_fuel[spec.name] = (
                    burned_by_fuel.get(spec.name, 0.0) + amount)
                if spec.phase == combustion.PHASE_GAS:
                    inventory = self._gas_comp_moles[cell]
                    have = float(inventory.get(spec.component, 0.0))
                    left = max(0.0, have - amount)
                    if left <= 1.0e-14:
                        inventory.pop(spec.component, None)
                    else:
                        inventory[spec.component] = left
                    if cell not in self._gas_kinetic_cells:
                        # 必须重建 GAS_PHASE 块：否则下一次 RunCells 后
                        # GetGasCompMoles 会把烧掉的气体"复活"进 Python 库存。
                        self._pending_gas_cells.add(cell)
                    if not inventory:
                        self._gas_phase_assignment[cell] = -1
                elif spec.phase == combustion.PHASE_SOLID:
                    phase = spec.phase_name
                    have = float(self._solid_phase_moles[cell].get(phase, 0.0))
                    left = max(0.0, have - amount)
                    state = self._solid_kinetics[cell].get(phase)
                    if state is not None:
                        state.moles = min(float(state.moles), left)
                    if left <= 1.0e-14:
                        self._solid_phase_moles[cell].pop(phase, None)
                        self._solid_kinetics[cell].pop(phase, None)
                    else:
                        self._solid_phase_moles[cell][phase] = left
                else:
                    target = liquid_targets.get(cell, {}).get(str(key))
                    if target is None:
                        raise RuntimeError(
                            f"单元 {cell} 的液相燃料 {key!r} 不在本帧燃料清单里，"
                            "不能扣减（内部状态不一致）")
                    spec_l, target_ids, frac_sum = target
                    mpp = spec_l.moles_per_particle(
                        float(self.chem_field.particle_volume))
                    capacity = frac_sum * mpp
                    scale = (0.0 if capacity <= 0.0
                             else max(0.0, 1.0 - amount / capacity))
                    self._liquid_fuel_fraction[target_ids] *= scale
                    burned_out = target_ids[
                        self._liquid_fuel_fraction[target_ids] <= 1.0e-6]
                    if burned_out.size:
                        exhausted.extend(int(i) for i in burned_out)

        if exhausted:
            done = np.asarray(sorted(set(exhausted)), dtype=np.int64)
            # 烧尽的燃料粒子变回中性水（液体类型 1）：位置/速度不变，
            # 化学浓度重置为水基线，物理层身份表同步改类型。
            self.seed_particle_chemistry(done, 1)
            pusher = getattr(self.mesh_system, "set_fluid_types_by_pid", None)
            if pusher is not None:
                pusher(done.astype(np.int32),
                       np.full(done.size, 1, dtype=np.int32))

        # ── 产物的去向：单元气泡继续参与化学，顶空产物直接进容器 ──
        product_component = {
            "CO2": "CO2(g)", "SO2": "SO2(g)",
            "N2": "N2(g)", "CH4": "CH4(g)",
        }
        for cell, products in result.cell_gas_products.items():
            for name, raw_moles in products.items():
                moles = float(raw_moles)
                if moles <= 0.0:
                    continue
                comp = product_component.get(str(name))
                if comp is None:
                    raise RuntimeError(
                        f"燃烧产物 {name!r} 没有对应的气相组分名")
                self._ensure_gas_component_registered(comp)
                inventory = self._gas_comp_moles[cell]
                inventory[comp] = float(inventory.get(comp, 0.0)) + moles
                if cell not in self._gas_kinetic_cells:
                    self._pending_gas_cells.add(cell)
        for raw_moles in result.cell_water_vapor_mol.values():
            self.vessel.add_vapor(float(raw_moles))
        for name, raw_moles in result.headspace_gas_products.items():
            self.vessel.add_gas({str(name): float(raw_moles)})
        self.vessel.add_vapor(float(result.headspace_water_vapor_mol))

        # 热解残炭计入固相库存（C 相），后续可继续按固体燃料燃烧。
        if result.cell_char_mol:
            char_substance = substances.substance_by_key("c_s")
            self._ensure_substance_components(char_substance)
            char_params = substances.solid_kinetics("c_s")
            for cell, raw_moles in result.cell_char_mol.items():
                char_moles = float(raw_moles)
                if char_moles <= 0.0:
                    continue
                self._solid_phase_moles[cell]["C"] = (
                    float(self._solid_phase_moles[cell].get("C", 0.0))
                    + char_moles)
                previous = self._solid_kinetics[cell].get("C")
                self._solid_kinetics[cell]["C"] = kinetics.add_grains(
                    previous, char_moles, char_substance.molar_mass,
                    char_params.density_kg_m3, 1)

        # ── 金属等燃料的固体氧化物产物 ──
        # 相名能在库里解析就用真实固相（会继续溶解/反应），否则退化成残渣。
        for cell, products in result.cell_solid_products.items():
            for name, raw_moles in products.items():
                moles = float(raw_moles)
                if moles > 0.0:
                    self._add_solid_product(int(cell), str(name), moles)

        # ── 耗氧与顶空燃料扣减 ──
        # 分两路记账：从本格孔隙/气泡取的氧扣在单元侧，剩下的才是问顶空要的。
        local_used = result.o2_consumed_by_cell or {}
        charged_local = float(sum(local_used.values()))
        for cell, raw_moles in local_used.items():
            self._take_cell_oxygen(int(cell), float(raw_moles))
        # 燃烧层只说"这格要多少氧"，真正从哪儿拿由 _take_cell_oxygen 决定：
        # 先薄层、再气泡，最后才夺固体的化合氧。所以这两条账要按实拿拆开，
        # 不能把夺了晶格氧的那部分也算成"来自孔隙空气"。
        stats["o2_from_solid_mol"] = float(self._oxidizer_o2_used_mol)
        stats["o2_from_pore_mol"] = charged_local - stats["o2_from_solid_mol"]
        requested_o2 = float(result.o2_consumed_mol) - charged_local
        o2_taken = self.vessel.consume_oxygen(requested_o2)
        if math.isfinite(requested_o2) and o2_taken + 1.0e-12 < requested_o2:
            raise RuntimeError(
                f"燃烧耗氧 {requested_o2:.3e} mol 超过顶空可用氧 "
                f"{o2_taken:.3e} mol（燃烧模型应按可用氧自限）")
        for name, raw_moles in result.headspace_burned.items():
            self.vessel.consume_gas(str(name), float(raw_moles))
            spec = combustion.GAS_FUEL_BY_NAME.get(str(name))
            amount = float(raw_moles)
            if spec is not None and amount > 0.0:
                burned_by_fuel[spec.name] = (
                    burned_by_fuel.get(spec.name, 0.0) + amount)

        # ── 放热进入温度场 ──
        heat_w = np.asarray(
            result.heat_j_by_cell, dtype=np.float64) / dt
        if result.headspace_heat_j > 0.0:
            # 顶空火焰的热量经杯壁传给水体：按单元水量分配；没有水就丢弃。
            counts = np.asarray(self.chem_field.cell_counts, dtype=np.float64)
            total = float(np.sum(counts))
            if total > 0.0:
                heat_w = heat_w + (
                    float(result.headspace_heat_j) / dt * counts / total)
        self._combustion_heat_w = heat_w
        stats["combustion_heat_w"] = float(np.sum(heat_w))
        # 夺氧这一步的焓单独入账：KNO3 把氧交给燃料要吸 124.8 kJ/mol，
        # 所以硝酸钾推进剂比在纯氧里烧得凉——这份成本不在燃料的 ΔHc 里。
        # _take_cell_oxygen 累加的是本帧焦耳，这里换算成功率。
        self._oxidizer_heat_w = self._oxidizer_heat_w / dt
        stats["oxidizer_heat_w"] = float(np.sum(self._oxidizer_heat_w))
        stats["combustion_fuel_rates"] = {
            name: moles / dt
            for name, moles in burned_by_fuel.items() if moles > 0.0}

        if result.deflagration and self.failure_reason is None:
            self.vessel.burst = True
            self.vessel.burst_pressure_bar = float(self.headspace_pressure_bar)
            self.vessel.burst_reason = result.deflagration_reason
            self.failure_reason = f"烧杯碎裂：{result.deflagration_reason}"

        return stats

    def _push_particle_temperatures(self) -> None:
        """把单元温度按稳定 particleId 下发给物理层（Boussinesq 浮力用）。

        旧 CPU 后端没有粒子温度字段，直接跳过；Taichi 后端按 pid 写
        device 字段。行号每帧被 counting_sort 打乱，不能用行号。
        """
        pusher = getattr(
            self.mesh_system, "set_particle_temperatures_by_pid", None)
        if pusher is None:
            return
        ids = self._row_ids
        if ids is None or ids.size == 0 or self._particle_cell_ids is None:
            return
        cells = self._particle_cell_ids[ids]
        temps = self.thermal.particle_temperatures(cells)
        pusher(ids, temps)

    def reset_chem_clock(self) -> None:
        """物理时间累加器重新起算（开始/恢复运行时调用）。

        暂停期间物理步不跑，本来就不会累计；这里清零是为了让恢复后的
        第一次化学步只拿到恢复之后的那几个物理步。
        """
        self._physics_time_since_chem = 0.0

    def _arm_real_time_chem_step(self) -> Optional[float]:
        """自动模式：把 chem_dt 改成"距上次化学步累计的物理时间"。

        只读累加器、不在这里清零：化学步失败时累计时间必须保留到下一次
        成功的化学步，否则这段时间里的物理演化就丢了。
        """
        if not self.chem_real_time:
            return None
        # 上限 2 s：化学步连续失败或长时间没有可算单元时，累加器会一直涨；
        # 截住避免一次化学步把几分钟的物理演化压成一个巨大的 dt。
        self.chem_dt = min(max(self._physics_time_since_chem, 1.0e-6), 2.0)
        return self.chem_dt

    def relocate_gas_inventory(self, transfers) -> None:
        """把气泡随上浮迁移的气体库存从一个化学单元搬到另一个。

        transfers: [(组分名, from_cell, to_cell, moles), ...]。
        与固相不同，气体库存没有 (m0, A0) 状态，只搬摩尔数。
        """
        if not transfers:
            return
        n_cells = self.chem_field.n_cells
        for name, from_cell, to_cell, moles in transfers:
            frm = int(from_cell)
            to = int(to_cell)
            amount = float(moles)
            if frm == to or amount <= 0.0:
                continue
            if not (0 <= frm < n_cells and 0 <= to < n_cells):
                raise ValueError(f"气相迁移单元越界: {frm}->{to}")
            src = self._gas_comp_moles[frm]
            have = float(src.get(str(name), 0.0))
            moved = min(have, amount)
            if moved <= 0.0:
                continue
            left = have - moved
            if left <= 1.0e-14:
                src.pop(str(name), None)
            else:
                src[str(name)] = left
            dst = self._gas_comp_moles[to]
            dst[str(name)] = float(dst.get(str(name), 0.0)) + moved
            if not src:
                self._gas_kinetic_cells.discard(frm)
                self._gas_phase_assignment[frm] = -1
            # 迁移只发生在动力学气体路径；目标单元必须按动力学继续处理。
            if str(name) in kinetics.GAS_KINETIC_COMPONENTS:
                self._gas_kinetic_cells.add(to)

    def vent_gas(self, cell_id: int, components: Dict[str, float]) -> None:
        """气泡破散到空气：把这些摩尔数从化学库存里移除。

        不做这一步的话，气泡到水面消失后气体仍留在单元里，下一帧又会被
        `_sync_bubble_inventories` 当作"不可见库存"，永远不参与也不消失。
        """
        cell = int(cell_id)
        if cell < 0 or cell >= self.chem_field.n_cells:
            return
        # 气泡破散的位置就是"气体离开液相"的位置：开口容器排到环境，
        # 密封容器进入顶空（决定后续压力与爆裂判定）。
        self.vessel.add_gas(components)
        inventory = self._gas_comp_moles[cell]
        for raw_name, raw_moles in components.items():
            name = str(raw_name)
            amount = float(raw_moles)
            if not np.isfinite(amount) or amount <= 0.0:
                continue
            left = max(0.0, float(inventory.get(name, 0.0)) - amount)
            if left <= 1.0e-14:
                inventory.pop(name, None)
            else:
                inventory[name] = left
        if not inventory:
            self._gas_kinetic_cells.discard(cell)
            self._gas_phase_assignment[cell] = -1

    def relocate_solid_inventory(self, transfers) -> None:
        """把固相库存随固体颗粒的竖向位移在化学单元之间搬运。

        transfers: [(phase_name, from_cell, to_cell, moles), ...]；每项表示把
        该相的 moles 摩尔从 from_cell 挪到 to_cell，只搬运、不改变总量。
        源单元被搬空时会在下一次 _flush_pending_phase_assignments 里指向
        空相块，真正把 PHREEQC 里的残留固相清零（真实探针已验证）。

        为什么必须跟着搬：化学只对"含粒子的单元"求平衡，固相库存若一直
        锚定在投放单元，固体掉进水里后库存仍留在原来的干单元，永远不进
        化学步——表现为"固体明明在水里却不溶解"。
        """
        if self.rm is None or not transfers:
            return
        n_cells = self.chem_field.n_cells
        touched = set()
        for phase_name, from_cell, to_cell, moles in transfers:
            frm = int(from_cell)
            to = int(to_cell)
            amount = float(moles)
            if frm == to or amount <= 0.0:
                continue
            if not (0 <= frm < n_cells and 0 <= to < n_cells):
                raise ValueError(f"固相迁移单元越界: {frm}->{to}")
            src = self._solid_phase_moles[frm]
            have = float(src.get(str(phase_name), 0.0))
            moved = min(have, amount)
            if moved <= 0.0:
                continue
            left = have - moved
            if left <= 1.0e-14:
                src.pop(str(phase_name), None)
            else:
                src[str(phase_name)] = left
            dst = self._solid_phase_moles[to]
            dst[str(phase_name)] = float(dst.get(str(phase_name), 0.0)) + moved

            # 动力学库存是 (m0, A0) 的等效球群：搬运 x% 的剩余摩尔数，
            # 就把 x% 的初始质量与初始面积一起搬走，等效半径不变。
            state = self._solid_kinetics[frm].pop(str(phase_name), None)
            if state is not None:
                fraction = moved / have if have > 0.0 else 0.0
                moved_m0 = state.initial_moles * fraction
                moved_a0 = state.initial_area_m2 * fraction
                state.moles = max(0.0, state.moles - moved)
                state.initial_moles = max(0.0, state.initial_moles - moved_m0)
                state.initial_area_m2 = max(0.0, state.initial_area_m2 - moved_a0)
                if state.moles > 1.0e-14 and state.initial_moles > 0.0:
                    self._solid_kinetics[frm][str(phase_name)] = state
                target = self._solid_kinetics[to].get(str(phase_name))
                if target is None:
                    self._solid_kinetics[to][str(phase_name)] = (
                        kinetics.GrainState(
                            moles=moved,
                            initial_moles=moved_m0,
                            initial_area_m2=moved_a0,
                            initial_radius_m=state.initial_radius_m))
                else:
                    target.moles += moved
                    target.initial_moles += moved_m0
                    target.initial_area_m2 += moved_a0
            else:
                # 旧式平衡相库存（测试/历史数据）仍需要重发相块。
                touched.add(frm)
                touched.add(to)
        for cell in touched:
            self._pending_phase_cells.add(cell)

    def _flush_pending_phase_assignments(self) -> None:
        """定义待投放的相块并记录单元分配；映射建立后再真正下发。"""
        if not self._pending_phase_cells and not self._pending_gas_cells:
            return

        blocks: List[str] = []
        empty_block_needed = False

        for cell in sorted(self._pending_phase_cells):
            amounts = sorted(
                (name, moles) for name, moles in self._solid_phase_moles[cell].items()
                if moles > 0.0)
            if not amounts:
                self._equilibrium_phase_assignment[cell] = _EMPTY_EQ_BLOCK_INDEX
                empty_block_needed = True
                continue
            self._next_solid_block += 1
            blocks.append(build_equilibrium_phases_block_input(
                self._next_solid_block, amounts))
            self._equilibrium_phase_assignment[cell] = self._next_solid_block

        if empty_block_needed:
            blocks.insert(0, _empty_equilibrium_phases_block_input(
                _EMPTY_EQ_BLOCK_INDEX))

        for cell in sorted(self._pending_gas_cells):
            amounts = sorted(
                (name, moles) for name, moles in self._gas_comp_moles[cell].items()
                if moles > 0.0)
            if not amounts:
                self._gas_phase_assignment[cell] = -1
                continue
            volume_l = max(0.001, sum(moles for _, moles in amounts)
                           * GAS_MOLAR_VOLUME_L)
            self._next_gas_block += 1
            blocks.append(build_gas_phase_input(
                self._next_gas_block, volume_l, amounts))
            self._gas_phase_assignment[cell] = self._next_gas_block

        if blocks:
            # 【与 phreeqc_config.register_substance_components 同因修复】
            # 只定义、不执行：RunString(workers=True) 会把没有配套单元的
            # 裸 GAS_PHASE/EQUILIBRIUM_PHASES 按块号挂进 worker 状态，块号
            # 一旦落在紧凑单元序号区间（稀疏映射后 0..显著单元数-1），
            # 就会溶进一个无关单元。定义为 InitialPhreeqc 后由
            # InitialGasPhases2Module/InitialEquilibriumPhases2Module 迁移。
            status = self.rm.RunString(False, True, True, "\n".join(blocks))
            if status != 0:
                raise RuntimeError(
                    f"投放固相/气相的 PHREEQC 输入被拒绝 (status={status})")

        self._pending_phase_cells.clear()
        self._pending_gas_cells.clear()

    def _reapply_phase_assignments(self) -> None:
        """稀疏映射会重建 reaction module，必须在映射后重发全部相分配。"""
        equilibrium_assignment = np.full(
            self.chem_field.n_cells, -1, dtype=np.int32)
        gas_assignment = np.full(
            self.chem_field.n_cells, -1, dtype=np.int32)
        for cell in range(self.chem_field.n_cells):
            eq_block = int(self._equilibrium_phase_assignment[cell])
            # 动力学固相不走 EQUILIBRIUM_PHASES：它们的剩余量由 Python 积分，
            # 交给 PHREEQC 只会被瞬间溶到饱和。只有旧式库存才重发相块。
            legacy_solids = {
                name for name in self._solid_phase_moles[cell]
                if name not in self._solid_kinetics[cell]
            }
            if legacy_solids:
                if eq_block < 0 or eq_block == _EMPTY_EQ_BLOCK_INDEX:
                    raise RuntimeError(f"单元 {cell} 有固相但没有有效相块分配")
                equilibrium_assignment[cell] = eq_block
            elif eq_block == _EMPTY_EQ_BLOCK_INDEX:
                equilibrium_assignment[cell] = eq_block

            if cell in self._gas_kinetic_cells:
                continue
            gas_block = int(self._gas_phase_assignment[cell])
            if self._gas_comp_moles[cell]:
                if gas_block < 0:
                    raise RuntimeError(f"单元 {cell} 有气相但没有有效相块分配")
                gas_assignment[cell] = gas_block

        if np.any(equilibrium_assignment >= 0):
            status = self.rm.InitialEquilibriumPhases2Module(
                equilibrium_assignment.tolist())
            if status != 0:
                raise RuntimeError(
                    f"分配平衡相失败 (status={status})")
        if np.any(gas_assignment >= 0):
            status = self.rm.InitialGasPhases2Module(gas_assignment.tolist())
            if status != 0:
                raise RuntimeError(f"分配气相失败 (status={status})")

    def _update_phase_inventories(self, mapped_mask: np.ndarray) -> None:
        """只更新本步真正参与反应的单元，未映射行的 0 不是库存值。"""
        mapped_cells = [int(cell) for cell in np.flatnonzero(mapped_mask)]
        solid_cells = [
            cell for cell in mapped_cells
            if any(name not in self._solid_kinetics[cell]
                   for name in self._solid_phase_moles[cell])
        ]
        gas_cells = [
            cell for cell in mapped_cells
            if self._gas_comp_moles[cell]
            and cell not in self._gas_kinetic_cells
        ]
        if solid_cells:
            matrix, headings = self._selected_output_matrix()
            if matrix is None:
                raise RuntimeError("化学步已收敛，但无法读取 SelectedOutput 更新相库存")
            heading_index = {name: i for i, name in enumerate(headings)}
            for cell in solid_cells:
                for phase_name in list(self._solid_phase_moles[cell]):
                    if phase_name in self._solid_kinetics[cell]:
                        # 动力学库存只由 _commit_kinetic_injections 更新；
                        # SelectedOutput 里这个相没有 EQUILIBRIUM_PHASES 行。
                        continue
                    col = heading_index.get(phase_name)
                    if col is None:
                        raise RuntimeError(
                            f"SelectedOutput 缺少已投放固相列 {phase_name!r}")
                    moles = float(matrix[cell, col])
                    if not np.isfinite(moles) or moles < -1.0e-8:
                        raise RuntimeError(
                            f"单元 {cell} 的 {phase_name} 剩余量非法: {moles!r}")
                    if moles <= 1.0e-14:
                        del self._solid_phase_moles[cell][phase_name]
                    else:
                        self._solid_phase_moles[cell][phase_name] = moles
                if not self._solid_phase_moles[cell]:
                    self._equilibrium_phase_assignment[cell] = -1

        if not gas_cells:
            return
        gas_names = [str(name) for name in self.rm.GetGasComponents()]
        n_gas = len(gas_names)
        raw = np.asarray(self.rm.GetGasCompMoles(), dtype=np.float64)
        if raw.size != n_gas * self.chem_field.n_cells:
            raise RuntimeError(
                f"GetGasCompMoles 长度 {raw.size} != {n_gas}×"
                f"{self.chem_field.n_cells}")
        gas_matrix = raw.reshape((n_gas, self.chem_field.n_cells)).T
        for cell in gas_cells:
            row = gas_matrix[cell]
            if np.any(~np.isfinite(row)) or np.any(row < -1.0):
                raise RuntimeError(f"单元 {cell} 的气体库存含非法值: {row.tolist()}")
            inventory = {
                name: float(moles) for name, moles in zip(gas_names, row)
                if moles > 1.0e-14
            }
            self._gas_comp_moles[cell] = inventory
            if not inventory:
                self._gas_phase_assignment[cell] = -1

    # ------------------------------------------------------------------

    def _active_ids(self) -> np.ndarray:
        """本帧所有活跃粒子的稳定 particleId（int64，按引擎当前行序）。

        【修复 b3】旧代码把"引擎行号"当"粒子号"用。引擎每 stepsPerZSort 帧会做一次
        z-sort，把 position/velocity/.../particleId 一起重排（见
        SPlisHSPlasH/SPlisHSPlasH/FluidModel.cpp:330 performNeighborhoodSearchSort），
        行号与粒子就不再是一回事。这里显式向 MeshSystem 要 id，绝不假设 row==id。

        实测说明：本应用运行时 sim.zSortEnabled() == False，所以今天 row 恰好
        等于 id；但那是配置巧合，不是契约，代码不再依赖它。
        """
        if self.mesh_system is None:
            return np.zeros(0, dtype=np.int64)

        n = int(self.mesh_system.current_particle_num)
        if n <= 0:
            return np.zeros(0, dtype=np.int64)

        ids = getattr(self.mesh_system, "particle_ids", None)
        if ids is None:
            raise RuntimeError(
                "MeshSystem 未暴露 particle_ids，化学层无法建立稳定的粒子身份。"
                "（决策 D4：禁止退回'行号当粒子号'的旧假设。）")

        ids = np.asarray(ids[:n], dtype=np.int64)
        if ids.size != n:
            raise RuntimeError(
                f"particle_ids 长度不足: 需要 {n}，只有 {ids.size}")
        if np.any(ids < 0):
            raise RuntimeError(
                f"particle_ids 含负值（最小 {int(ids.min())}），引擎身份缓冲区异常")
        return ids

    def _ensure_solution_rows(self, n_rows: int) -> None:
        """把按 id 索引的化学数组扩到至少 n_rows 行（行号 == particleId）。"""
        if self.n_comps == 0 or not self.comp_names:
            self._sync_components()

        n_rows = int(n_rows)
        comps = self.n_comps

        if self._particle_solutions is None:
            self._particle_solutions = np.zeros((n_rows, comps), dtype=np.float64)
            self._particle_solution_ready = np.zeros(n_rows, dtype=bool)
            # 同一分支里必须把按 id 索引的单元归属也建出来：_update_particle_mapping
            # 在"已有粒子时才 initialize"的路径上（重启/先点粒子再开始）会紧接着
            # 写 _particle_cell_ids[ids]，早返回会留下 None 直接 TypeError。
            self._particle_cell_ids = np.full(n_rows, -1, dtype=np.int32)
            # 液相燃料身份表同生同长（见函数末尾的生长分支）。
            grow_to = max(n_rows, 8)
            self._fluid_type_by_id = np.full(grow_to, -1, dtype=np.int32)
            self._liquid_fuel_fraction = np.full(
                grow_to, -1.0, dtype=np.float64)
            _chem_logger.debug("创建粒子溶液数组: (%d, %d)", n_rows, comps)
            return

        n_have = int(self._particle_solutions.shape[0])

        # 【不变量 I1，决策 D4】_particle_solutions 与 _particle_solution_ready
        # 必须同生同长。二者在正常链路里只会被本方法 :244-246 成对创建、
        # 被 seed_particle_chemistry :319-321 成对使用。一旦只有一边可信，
        # "未播种掩码"就不可信，两种猜法都是投毒：
        #   当成"全未播种" -> _initialize_new_particles(:681) 用中性水覆盖
        #                     已经跑过反应的老粒子（b4/b5 明令禁止的行为）；
        #   当成"全已播种" -> 漏播种的粒子永远保持零浓度喂给 PHREEQC。
        # 所以这里只能硬失败，不能兜底重建。
        ready = self._particle_solution_ready
        if ready is None or int(ready.shape[0]) != n_have:
            raise RuntimeError(
                "化学层内部状态不一致：_particle_solutions 有 %d 行，"
                "_particle_solution_ready 却是 %s。未播种掩码不可信，"
                "继续运行必然在\"中性水覆盖已反应粒子\"和\"零浓度喂 PHREEQC\""
                "之间二选一，两者都是静默降级。请检查是否有代码绕过 "
                "seed_particle_chemistry()/_ensure_solution_rows() 单独赋值了"
                "浓度数组。（决策 D4：禁止兜底重建。）"
                % (n_have, "None（从未创建）" if ready is None
                   else "只有 %d 行" % int(ready.shape[0])))

        if self._particle_solutions.shape[1] != comps:
            self._sync_components()
            comps = self.n_comps
        if self._particle_solutions.shape[1] != comps:
            raise RuntimeError(
                f"粒子浓度数组列数 {self._particle_solutions.shape[1]} != 组分数 {comps}："
                "组分定义在运行中发生变化后仍无法按名称保留旧数据。")

        if n_have < n_rows:
            grow_to = max(n_rows, n_have * 2, 8)
            old = self._particle_solutions
            grown = np.zeros((grow_to, comps), dtype=np.float64)
            grown[:n_have, :] = old
            self._particle_solutions = grown

            # 上面已断言 ready 与 old 等长，老粒子的"已播种"标记原样搬过去，
            # 新扩出来的行一律 False（= 未播种），由 _initialize_new_particles 兜底。
            grown_ready = np.zeros(grow_to, dtype=bool)
            grown_ready[:n_have] = ready
            self._particle_solution_ready = grown_ready
            _chem_logger.debug("扩展粒子溶液数组: %s -> (%d, %d)",
                               old.shape, grow_to, comps)
            ready = grown_ready

        if self._particle_cell_ids is None or self._particle_cell_ids.shape[0] < n_rows:
            old_ids = self._particle_cell_ids
            cell_ids = np.full(n_rows, -1, dtype=np.int32)
            if old_ids is not None:
                keep = min(old_ids.shape[0], n_rows)
                cell_ids[:keep] = old_ids[:keep]
            self._particle_cell_ids = cell_ids

        # 液相燃料身份表与化学行同步生长；新行一律"未解析"（-1），
        # 由 seed_particle_chemistry 或首次燃烧扫描按真实流体类型填值。
        if (self._fluid_type_by_id is None
                or self._fluid_type_by_id.shape[0] < n_rows):
            old_types = self._fluid_type_by_id
            old_fracs = self._liquid_fuel_fraction
            if old_types is not None and old_fracs is None:
                raise RuntimeError(
                    "燃料身份表状态不一致：_fluid_type_by_id 已存在但 "
                    "_liquid_fuel_fraction 缺失（二者必须同生同长）")
            grow_to = max(
                n_rows, 8 if old_types is None else old_types.shape[0] * 2)
            types = np.full(grow_to, -1, dtype=np.int32)
            fracs = np.full(grow_to, -1.0, dtype=np.float64)
            if old_types is not None:
                keep = min(old_types.shape[0], grow_to)
                types[:keep] = old_types[:keep]
                fracs[:keep] = old_fracs[:keep]
            self._fluid_type_by_id = types
            self._liquid_fuel_fraction = fracs

    def seed_particle_chemistry(self, particle_ids: Iterable[int],
                                fluid_type: int,
                                molarity: Optional[float] = None) -> int:
        """【修复 b1/b4/b5 + 决策 D6/D7】全仓库唯一的"给新粒子设定初始水化学"入口。

        Args:
            particle_ids: 新增粒子的稳定 particleId（必须由物理层真实返回）
            fluid_type:   液体类型，对应 phreeqc_config.WATER_COMPOSITIONS
            molarity:     溶质摩尔浓度 mol/L；None = 用该液体的默认浓度。
                          浓度只改溶质那一块的元素总量（按化学计量补差值），
                          水基线与默认表逐位不变，见
                          phreeqc_config.liquid_composition。

        Returns:
            实际播种的粒子数。

        这里刻意不做任何"兜底"：组分表拿不到、类型未知、值为全零，一律抛异常，
        由调用方给用户看（决策 D4）。
        """
        ids = np.asarray(list(particle_ids), dtype=np.int64) if not isinstance(
            particle_ids, np.ndarray) else np.asarray(particle_ids, dtype=np.int64)
        if ids.size == 0:
            return 0

        try:
            table = liquid_composition(int(fluid_type), molarity)
        except KeyError as exc:
            raise RuntimeError(
                f"未知流体类型 {fluid_type!r}；phreeqc_config.WATER_COMPOSITIONS "
                f"只登记了 {sorted(WATER_COMPOSITIONS)}") from exc
        except ValueError as exc:
            # 浓度越界/非法：这是用户输入，必须让他看见，不能退回默认浓度
            raise RuntimeError(str(exc)) from exc
        substance = next(
            (s for s in substances.LIQUID_SUBSTANCES
             if int(s.fluid_type) == int(fluid_type)), None)
        if substance is None:
            raise RuntimeError(f"流体类型 {fluid_type!r} 没有对应物质定义")
        self._ensure_substance_components(substance)
        if ids.min() < 0:
            raise RuntimeError(f"particle_ids 含负值: {ids[:8].tolist()}")

        if self.n_comps == 0 or not self.comp_names:
            self._sync_components()

        values = np.asarray(
            composition_values(self.comp_names, table, _chem_logger),
            dtype=np.float64)
        if not np.any(values > 0.0):
            raise RuntimeError(
                f"流体类型 {fluid_type} 的组分表对真实组分 {self.comp_names} "
                "一个都没给出正浓度——等于'没有水'，喂给 PHREEQC 必然不收敛。"
                "请补全 phreeqc_config 里的组分表。")

        self._ensure_solution_rows(int(ids.max()) + 1)
        self._record_seed_in_ledger(ids, int(fluid_type), values, substance.name)
        self._particle_solutions[ids, :] = values
        self._particle_solution_ready[ids] = True
        # 液相燃料身份：新播种的粒子按流体类型登记；非燃料份额记 0。
        self._fluid_type_by_id[ids] = int(fluid_type)
        self._liquid_fuel_fraction[ids] = (
            1.0 if int(fluid_type) in combustion.LIQUID_FUEL_BY_FLUID_TYPE
            else 0.0)

        _chem_logger.info(
            "按 particleId 播种 %d 个粒子（流体类型 %s，浓度 %s mol/L）: %s",
            ids.size, fluid_type,
            "默认" if molarity is None else "%.6g" % float(molarity),
            ", ".join("%s=%.6g" % (n, v) for n, v in zip(self.comp_names, values)))
        return int(ids.size)

    def _record_seed_in_ledger(self, ids: np.ndarray, fluid_type: int,
                               values: np.ndarray, label: str) -> None:
        """播种 = 往烧杯里倒液体：记输入；若覆盖了已有化学状态，记"可疑去向"。

        燃料烧尽的粒子会被重新播种成中性水（_step_combustion），那一刻它原本
        溶着的 Na/Cl/C 等整行被抹掉。这不是真实的边界通量，所以记成
        ``lost:reseed_overwrite``：守恒等式照样成立，但报告里会单独亮出来。
        """
        ledger = self.conservation_ledger
        unique_ids = np.unique(ids)
        water_l = float(self.chem_field.particle_volume) * 1000.0
        elements = [conservation_audit.component_elements(n)
                    for n in self.comp_names]
        ready = np.asarray(self._particle_solution_ready[unique_ids], dtype=bool)
        old_ids = unique_ids[ready]
        lost = conservation_audit.SUSPICIOUS_OUTPUT_PREFIX + "reseed_overwrite"
        if old_ids.size:
            old_moles = self._particle_solutions[old_ids].sum(axis=0) * water_l
            for col, elems in enumerate(elements):
                ledger.add_output(lost, elems, float(old_moles[col]))
            old_types = self._fluid_type_by_id[old_ids]
            old_fracs = self._liquid_fuel_fraction[old_ids]
            volume_m3 = float(self.chem_field.particle_volume)
            for type_int, spec in combustion.LIQUID_FUEL_BY_FLUID_TYPE.items():
                # ≤1e-6 是 _step_combustion 判"烧尽"的同一阈值：那点余量是
                # 烧尽的定义本身，不算漏账。
                mask = (old_types == type_int) & (old_fracs > 1.0e-6)
                if np.any(mask):
                    ledger.add_output(
                        lost + "_fuel",
                        conservation_audit.liquid_fuel_elements(type_int),
                        float(np.sum(old_fracs[mask]))
                        * spec.moles_per_particle(volume_m3))
        n = float(unique_ids.size)
        for col, elems in enumerate(elements):
            ledger.add_input(f"seed_liquid:{label}", elems,
                             float(values[col]) * water_l * n)
        spec = combustion.LIQUID_FUEL_BY_FLUID_TYPE.get(int(fluid_type))
        if spec is not None:
            ledger.add_input(
                f"seed_liquid_fuel:{label}",
                conservation_audit.liquid_fuel_elements(fluid_type),
                spec.moles_per_particle(float(self.chem_field.particle_volume)) * n)

    def rebaseline_conservation(self, reason: str) -> None:
        """以当前库存为守恒审计的新起点（初始化/重置/换容器之后）。"""
        stores = conservation_audit.store_snapshot(self)
        self.conservation_ledger.set_baseline(
            conservation_audit.total_elements(stores), reason)
        self._conservation_last_flagged = frozenset()

    def conservation_report(
            self, rel_tol: Optional[float] = None,
            abs_tol: float = conservation_audit.DEFAULT_ABS_TOL,
    ) -> "conservation_audit.AuditReport":
        """对一次账（纯读）。``report.summary()`` 是人读的表。"""
        return conservation_audit.audit(
            self, self.conservation_rel_tol if rel_tol is None else rel_tol,
            abs_tol)

    def _run_conservation_audit(self, stats: Dict) -> None:
        """化学步收敛后对账；审计自身出错只记日志，绝不打断仿真。"""
        try:
            report = self.conservation_report()
        except Exception as exc:  # 审计是观察者，不能让它把仿真弄挂
            _chem_logger.error("Frame %d: 元素守恒审计自身出错: %s",
                               self.frame_count, exc)
            return
        stats["conservation_audit"] = report.to_dict()
        flagged = (frozenset(r.element for r in report.failing)
                   | frozenset(report.suspicious))
        # 同一组问题只报一次，变化了再报，免得每个化学步刷屏。
        if flagged and flagged != self._conservation_last_flagged:
            _chem_logger.warning("Frame %d: 元素守恒审计发现问题\n%s",
                                 self.frame_count, report.summary())
        self._conservation_last_flagged = flagged

    def _other_comp_indices(self) -> List[int]:
        """按组分名（不是列号）挑出"次要组分"列下标。

        原来三处硬写 major_components = [0, 1, 2]  # H, O, Charge ——
        那是把当次数据库恰好的前三列当成了语义。现在按名字取，
        H/O/Charge 不在组分表里时返回空列表，由调用方走"任意正浓度"分支。
        """
        major = ("H", "O", "Charge")
        return [i for i, name in enumerate(self.comp_names) if name not in major]

        
    def _reset_cell_field_to_background(self) -> np.ndarray:
        """把整个化学场刷回"中性水瞬时平衡"，并刷新纯水背景缓存。

        `initialize()` 与 `reset_state()` 共用这一份：两者要的结果本来就一样 ——
        `_initial_equilibrium_conc` 是后续每一步空单元的化学背景，
        `pure_water_cells` 是"这一格本来就什么都没有"的判据（§3.4 第 5 步）。
        返回 (n_cells, n_comps) 平衡浓度，供粒子播种直接取用。

        注意这只刷**浓度**。2026-12-04 探针实测：SetTime+SetConcentrations+
        RunCells 之后固相库存仍是 1.76e+01 mol、气相仍是 2.53e-03 mol，
        所以"清空库存"必须另外走 `_clear_phreeqc_inventories()`，别指望刷浓度。
        """
        # 【发现 1 修复】读写浓度/跑反应之前必须先确认 rm 已经 CreateMapping。
        # 实测在未映射的 rm 上调 GetConcentrations() 是进程级段错误
        # （exit 139，D:\tmp_pg_verify\impl\raw_raw.log），Python 层拦不住，
        # 只能在这种合法调用序列的入口先拦下来。
        if self.rm is None:
            raise RuntimeError(
                "PhreeqcRM 实例不可用，无法计算中性水背景平衡场。"
                "（决策 D4：禁止退回到手写死浓度继续跑。）")
        require_rm_mapped(self.rm, "CoupledSimulation._reset_cell_field_to_background")

        self.rm.SetTime(0.0)
        self.rm.SetTimeStep(0.0)          # 瞬时平衡
        self.rm.SetConcentrations(self._create_initial_concentration_array_for_phreeqcrm())

        status = self.rm.RunCells()
        if status != 0:
            raise RuntimeError(
                f"初始平衡计算 RunCells 失败 (status={status})。"
                "此时后续每一步化学都没有合法的纯水背景可用，禁止继续。")

        equilibrium_conc = np.array(self.rm.GetConcentrations(), dtype=np.float64)
        n_cells = self.chem_field.n_cells
        if equilibrium_conc.size != n_cells * self.n_comps:
            raise RuntimeError(
                f"初始平衡返回长度不匹配: 期望 {n_cells * self.n_comps}, "
                f"实际 {equilibrium_conc.size}")

        # GetConcentrations 与 SetConcentrations 同为 component-major
        cell_conc = equilibrium_conc.reshape((self.n_comps, n_cells)).T
        self._initial_equilibrium_conc = cell_conc.copy()

        other_idx = self._other_comp_indices()
        self.pure_water_cells = (
            np.all(cell_conc[:, other_idx] == 0.0, axis=1)
            if other_idx else np.ones(n_cells, dtype=bool))
        _chem_logger.info("中性水背景平衡场就绪：%d/%d 个单元是纯水",
                          int(np.sum(self.pure_water_cells)), n_cells)
        return cell_conc

    def _initialize_particle_chemistry(self) -> None:
        """计算初始平衡场（供空单元背景使用），并为已存在的粒子播种化学状态。

        【修复 b7 / 决策 D1】原实现第一件事就是"没粒子就直接 return"。
        在"点一下才生成粒子"的新形态下，启动时永远是 0 个粒子，于是
        _initial_equilibrium_conc 永远是 None，_run_chemical_step 只能走
        那条手写死值（1.433e-25）的兜底分支——第一批粒子必然把 PHREEQC 打死。
        现在：单元场的平衡计算无条件做（它只依赖单元浓度，与粒子无关），
        只有"把结果广播给粒子"这一步才按粒子存在与否跳过。
        """
        ids = self._active_ids()
        n_particles = int(ids.size)

        _chem_logger.info(
            "初始化化学状态：当前活跃粒子 %d 个，ids=%s",
            n_particles, ids[:16].tolist())

        if self.n_comps == 0 or not self.comp_names:
            self._sync_components()

        # ── 1) 单元场：无条件算一次瞬时平衡，缓存成"纯水背景" ──
        cell_conc = self._reset_cell_field_to_background()

        # ── 2) 粒子：只给"已存在且尚未播种"的粒子按稳定 id 补中性水初值 ──
        if n_particles > 0:
            self._update_particle_mapping()
            # 先保证按 id 索引的化学数组与"已播种"掩码存在且等长，
            # 才能安全读取未播种掩码（不变量 I1）。
            self._ensure_solution_rows(int(ids.max()) + 1)
            # 【顺序修复】用户可能在点"开始仿真"之前就左键生成了粒子并按
            # fluid_type 播种过化学（酸/碱）。initialize() 的背景平衡值只能
            # 补给未播种的 id，不能整片回写，否则刚播好的流体类型会被洗成中性。
            unsown_mask = ~self._particle_solution_ready[ids]
            unsown_ids = ids[unsown_mask]
            self._initialize_new_particles()
            if unsown_ids.size > 0:
                self._broadcast_to_particles(cell_conc, particle_ids=unsown_ids)
            seeded = self._particle_solutions[ids]
            _chem_logger.info(
                "%d 个粒子化学状态就绪，范围 [%.3e, %.3e]",
                n_particles, float(seeded.min()), float(seeded.max()))
            if np.allclose(seeded, 0.0):
                raise RuntimeError(
                    "粒子化学状态全零：真实组分 "
                    f"{self.comp_names} 没有任何一列被中性水组分表覆盖。")
        else:
            _chem_logger.info("启动时无粒子（决策 D1），化学状态将在点击生成时按 id 播种")

    def _create_initial_concentration_array_for_phreeqcrm(self) -> list:
        """创建用于 PHREEQCRM 的初始浓度数组（component-major 布局）。

        【修复 b1/b2/b4/b5】原实现有两处致命约定错误：
        1) 键写的是"物种名" H+/OH-/Na+/Cl-，而真实组分名是
           H/O/Charge/Cl/Na（rm.GetComponents() 实测）→ 每个 .get() 都落到
           默认分支 → 传进 SetConcentrations 的是全零数组（连水都没有）→
           PhreeqcRM 报 "Oxygen Mass of oxygen has not converged"、
           RunCells 失败并让整进程 exit(127)。
        2) 注释写着 component-major，循环却是"单元在外层"（cell-major）。
           PhreeqcRM 的约定是 component-major，与 _run_chemical_step 里
           full_conc.T.flatten() 的写法一致 —— 本轮统一到 component-major。
           （旧写法"看不出错"只是因为当时初始值全零/对称，转置不可见。）
        """
        n_cells = self.chem_field.n_cells

        flat = build_component_major_concentrations(
            self.comp_names, n_cells, _chem_logger)

        for comp_name, conc in zip(self.comp_names,
                                   neutral_water_values(self.comp_names, _chem_logger)):
            _chem_logger.debug(f"  组分 {comp_name}: 初始浓度 {conc:.2e} mol/L")

        _chem_logger.info(
            f"创建了PHREEQCRM初始浓度数组，长度: {len(flat)}, "
            f"布局: component-major ({self.n_comps}, {n_cells})")
        return flat.tolist()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        初始化化学系统并建立粒子→单元映射。

        必须在 PHREEQCRM 完成 FindComponents() 后调用。
        """
        _chem_logger.info("开始初始化化学系统...")

        # 化学域必须与 SPH 容器的真实内部尺寸一致。
        # 之前一直用 __init__ 的默认 ±0.8，而容器是 4x6x4、粒子活动范围是
        # x,z∈[-2,2]、y∈[0,6] —— 绝大多数粒子落在化学域之外，被 clip 到
        # 边界单元里，浓度分布图自然只剩边缘一条竖线。现在从 mesh_system 取。
        self._sync_domain_with_mesh()

        if self.rm is not None:
            # 【修复 b1/D7】组分名唯一来源 = rm.GetComponentCount() + rm.GetComponents()。
            # 拿不到就硬失败：猜一份 ['H+','OH-','Na+','Cl-'] 会让后面所有
            # dict.get(真实组分名) 落到默认分支，把"没有水"的零浓度喂给 PhreeqcRM，
            # 表现为 RunCells 失败 + 进程 exit(127)，而不是明确的组分不匹配错误。
            self._sync_components()

            n_cells = self.chem_field.n_cells
            self.chem_field.phreeqc_conc = np.zeros(
                n_cells * self.n_comps, dtype=np.float64
            )

            _chem_logger.info(f"化学系统初始化完成: {self.n_comps} 个组分 - {self.comp_names}")
        else:
            raise RuntimeError(
                "ChemistryPhysicsCoupling.initialize(): rm 为 None，"
                "无法确定化学组分。组分必须来自 PhreeqcRM，不允许降级到硬编码列表。")

        # 先更新粒子映射（确保cell_particles有正确的粒子分配）
        _chem_logger.info("更新粒子映射...")
        self._update_particle_mapping()

        # 验证粒子映射结果
        total_assigned_particles = int(self.chem_field.cell_counts.sum())
        _chem_logger.info(f"粒子映射完成: 分配了 {total_assigned_particles} 个粒子到化学单元")

        # 【修复 b7/D1】无条件初始化：单元场的瞬时平衡与"有没有粒子"无关，
        # 它算出的 _initial_equilibrium_conc 是后续每一步空单元的化学背景。
        # 原来用 total_assigned_particles > 0 当门槛，在"点一下才有粒子"的形态下
        # 永远为假 → 背景永远是 None → 首个化学步走手写死值的兜底分支。
        _chem_logger.info("初始化化学平衡场与粒子化学状态...")
        self._initialize_particle_chemistry()
        self.rebaseline_conservation("initialize")

        _chem_logger.info("化学系统初始化完毕")

    # ------------------------------------------------------------------
    # 重置（§3.1 契约 / §3.2-B 状态清单）
    # ------------------------------------------------------------------

    def _clear_phreeqc_inventories(self) -> None:
        """把 rm 里所有单元的固相/气相库存清空（复用实例，绝不重建，决策 D7）。

        三步的机制全部来自 2026-12-04 真机探针（`_scratch_reset_probe.py`，
        结论表在 docs/REVIEW_FIX_DESIGN_2026-12-03.md §3.4）：

        1. 空块可以同号重复 `RunString` 定义（实测连发三次返回 `[0,0,0]`），
           所以"每次重置都重发一遍"是安全的，不需要"只定义一次"的状态机。
        2. 清相只能靠"把单元指向空块"：`InitialGasPhases2Module([-1]*n)` 实测
           清不动气相（RunCells 跑两次也一样），`SetGasCompMoles` 写零会在下一次
           RunCells 从水相氧库里再生 1.05e-07 mol。
        3. 下发之前必须先恢复**全映射**：上一步化学用的是稀疏映射
           （`_run_chemical_step:3795` 把不显著单元置 -1），而那些单元正是
           库存最可能残留在 rm 里的地方 —— 置 -1 的单元收不到
           `Initial*2Module`，只恢复 Python 侧数组就等于没清。
        """
        n_cells = self.chem_field.n_cells
        if self.rm is None:
            raise RuntimeError(
                "CoupledSimulation.reset_state 需要 PhreeqcRM；rm 为 None 时"
                "无法清空相库存。（决策 D7/D4：不静默跳过。）")
        require_rm_mapped(self.rm, "CoupledSimulation._clear_phreeqc_inventories")

        status = self.rm.RunString(False, True, True,
            _empty_equilibrium_phases_block_input(_EMPTY_EQ_BLOCK_INDEX)
            + _empty_gas_phase_block_input(_EMPTY_GAS_BLOCK_INDEX))
        if status != 0:
            raise RuntimeError(
                f"重置用的空相块被 PHREEQC 拒绝 (status={status})")

        self.rm.CreateMapping(list(range(n_cells)))
        mark_rm_mapped(self.rm, "CoupledSimulation._clear_phreeqc_inventories")

        for label, assign, block in (
            ("平衡相", self.rm.InitialEquilibriumPhases2Module, _EMPTY_EQ_BLOCK_INDEX),
            ("气相", self.rm.InitialGasPhases2Module, _EMPTY_GAS_BLOCK_INDEX),
        ):
            status = assign([block] * n_cells)
            if status != 0:
                raise RuntimeError(
                    f"重置清空{label}失败 (status={status})，块号={block}")

    def reset_state(self) -> None:
        """恢复到"刚 initialize 完、尚未投放"的状态。

        与 `initialize()` 的差别只有三处，其余状态一律回到初始化后的样子：

        - 不重建 PhreeqcRM（决策 D7：全进程只允许一个实例，销毁重建会撞
          `_register_rm` 单例守卫）；
        - 不重画化学域与温度场几何（容器没变，`_sync_domain_with_mesh` 的结果保留）；
        - 组分表、已定义的相块与块号计数器只增不减：`_registered_substances`、
          `_next_solid_block`、`_next_gas_block`、`n_comps`、`comp_names` 全部保留，
          回退号段会撞上 rm 里已经定义过的历史块。

        设备**配置**（加热器、容器、燃烧、火焰、浓度设置）不在这里恢复默认 ——
        配置的单一真源在界面控件里，由重置入口把默认值回灌后重新下发
        （用户裁决 3："全恢复默认"）。本函数只保证"模型里不再有上一次投放的
        残留状态"，否则新配置会被旧库存继续污染。

        前置：物理侧的粒子已由 worker 清掉（`MeshSystem.clear_all()`），
        本函数之后引擎里必须已经 0 个粒子。
        """
        n_cells = self.chem_field.n_cells

        # ── 1) rm 侧：清库存 → 全映射 → 重建中性水背景 ──
        self._clear_phreeqc_inventories()
        self._reset_cell_field_to_background()

        # ── 2) 粒子化学状态（决策 D3：按稳定 particleId 索引）──
        # 置 None 而不是清零：粒子已经没了，留着只是把上一次的浓度当成真相。
        # 下次投放时 _ensure_solution_rows 会按需重建。
        self._particle_solutions = None
        self._particle_solution_ready = None
        self._particle_cell_ids = None
        self._row_ids = None
        self._fluid_type_by_id = None
        self._liquid_fuel_fraction = None

        # ── 3) 化学单元场与相分配 ──
        self.chem_field.reset_cell_assignments()
        self.chem_field.reaction_dt = 0.0
        self.chem_field.phreeqc_conc = np.zeros(
            n_cells * self.n_comps, dtype=np.float64)
        self._chem_mapped_mask = None
        self._chem_mapped_frame = -1
        self._chem_step_executed = False

        # ── 4) 固/气/残渣/待注入库存：每单元回到空字典 ──
        self._solid_phase_moles = [{} for _ in range(n_cells)]
        self._gas_comp_moles = [{} for _ in range(n_cells)]
        self._solid_kinetics = [{} for _ in range(n_cells)]
        self._residue_moles = [{} for _ in range(n_cells)]
        self._pending_solution_moles = [{} for _ in range(n_cells)]
        # 待下发集合必须一起清：_reapply_phase_assignments 会跳过
        # _gas_kinetic_cells 里的单元，残留的 key 会让重置后第一次投放漏下发。
        self._pending_phase_cells.clear()
        self._pending_gas_cells.clear()
        self._gas_kinetic_cells.clear()
        # Python 侧数组回到 -1（"该单元没有相块"）。rm 侧已经是空块，
        # 之后任何一次 _reapply_phase_assignments 传 -1 都不会把它改回来。
        self._equilibrium_phase_assignment = np.full(n_cells, -1, dtype=np.int32)
        self._gas_phase_assignment = np.full(n_cells, -1, dtype=np.int32)
        self._gas_transfer_area = np.zeros(n_cells, dtype=np.float64)
        self._phase_molar_mass_g = {}

        # ── 5) 时钟与帧号 ──
        self.frame_count = 0
        self.accumulated_chem_dt = 0.0
        self.reset_chem_clock()

        # ── 6) 热学 / 容器 / 火头 / 燃烧：状态清零，配置留给界面回灌 ──
        self.thermal.reset()
        self.vessel.reset()
        self.fire.reset()
        self._fire_burning_keys = {}
        self.headspace_pressure_bar = self.vessel.last_pressure_bar
        self._water_activity_by_cell = np.ones(n_cells, dtype=np.float64)
        self._warned_missing_a_h2o = False
        self._last_vapor_moles = np.zeros(n_cells, dtype=np.float64)

        # ── 7) 放热与相变统计 ──
        for name in ("_combustion_heat_w", "_oxidizer_heat_w",
                     "_gas_combination_heat_w", "_decomposition_heat_w",
                     "_h2o2_heat_w", "_sublimation_heat_w"):
            getattr(self, name).fill(0.0)
        self._oxidizer_o2_used_mol = 0.0
        self._last_phase_transition_stats = {
            key: 0.0 for key in self._last_phase_transition_stats}
        self._frame_observations = {}

        # ── 8) 孔隙气体薄层：下一帧按大气重新铺氧 ──
        self.gas_film.species_moles = [{} for _ in range(n_cells)]
        self._gas_film_seeded = False

        self.failure_reason = None
        self.rebaseline_conservation("reset_state")
        _chem_logger.info(
            "耦合系统已重置：0 粒子、%d 单元全部回到中性水背景（纯水单元 %d），"
            "组分 %d 个与相块号段按 D7 保留",
            n_cells, int(np.sum(self.pure_water_cells)), self.n_comps)

    # ------------------------------------------------------------------
    # 粒子位置获取
    # ------------------------------------------------------------------

    def _sync_domain_with_mesh(self) -> None:
        """把化学域对齐到 SPH 容器的真实内部边界（唯一真源 = MeshSystem）。

        为什么必须有这一步：_position_to_cell_id 会把域外坐标 clip 到最近单元，
        域配错不会报错，只会让分布图静默变成一条边。容器 4x6x4 时代化学域是
        ±0.8 立方体，等于把 90% 以上的粒子塞进网格边缘，看起来"浓度分布不像
        真实分布"。现在域跟着容器走，并补一点点余量吸收数值越界。
        """
        if self.mesh_system is None:
            _chem_logger.debug(
                "[_sync_domain_with_mesh] mesh_system 为 None，沿用默认化学域 "
                "x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]",
                self.domain_min[0], self.domain_max[0],
                self.domain_min[1], self.domain_max[1],
                self.domain_min[2], self.domain_max[2])
            return

        bmin = getattr(self.mesh_system, "boundary_min", None)
        bmax = getattr(self.mesh_system, "boundary_max", None)
        if bmin is None or bmax is None:
            raise RuntimeError(
                "MeshSystem 未暴露 boundary_min/boundary_max，化学域无法与容器对齐。"
                "（决策 D4：宁可硬失败，也不沿用与容器不一致的默认域。）")
        self.domain_min = np.asarray(bmin, dtype=np.float64).copy()
        self.domain_max = np.asarray(bmax, dtype=np.float64).copy()
        self.domain_size = self.domain_max - self.domain_min
        if np.any(self.domain_size <= 0.0):
            raise RuntimeError(
                f"化学域尺寸非法: min={self.domain_min.tolist()} "
                f"max={self.domain_max.tolist()}")

        _chem_logger.info(
            "化学域已对齐容器: x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]",
            self.domain_min[0], self.domain_max[0],
            self.domain_min[1], self.domain_max[1],
            self.domain_min[2], self.domain_max[2])
        self._rebuild_thermal_for_domain()

    def _rebuild_thermal_for_domain(self) -> None:
        """按物理米制重建温度场，并保留当前加热器设置。

        ThermalField 的单元体积、环境散热面积、玻璃壁热容都由
        domain_size 推导。domain 是模拟单位（1 unit = 0.1 m），必须乘
        METERS_PER_UNIT；否则 8×12×8 cm 的烧杯会被当成 0.8×1.2×0.8 m，
        散热面积大 100 倍（≈154 W/K），5 kW 加热也到不了 100°C。
        """
        old = getattr(self, "thermal", None)
        ambient = float(old.ambient_c) if old is not None else 25.0
        domain_m = tuple(
            float(v) * float(CONFIG.METERS_PER_UNIT) for v in self.domain_size)
        self.thermal = ThermalField(
            n_cells_per_dim=int(self.chem_field.n_chem_cells_per_dim),
            domain_size=domain_m,
            ambient_c=ambient,
        )
        if (old is not None and old.heater_power_w > 0.0
                and np.any(old.heater_mask)):
            self.thermal.set_heater(
                float(old.heater_power_w),
                float(old.heater_region_fraction),
                True)
        _chem_logger.info(
            "温度场已按物理尺寸重建: %.3f×%.3f×%.3f m，"
            "基础热容 %.4g J/K（含玻璃壁 %.4g J/K）",
            domain_m[0], domain_m[1], domain_m[2],
            self.thermal.base_capacity_j_k * self.thermal.n_cells,
            self.thermal.vessel_wall_capacity_j_k)

    def _get_particle_positions(self) -> np.ndarray:
        """
        从 MeshSystem 获取当前粒子位置。

        Returns:
            positions: (N, 3) float32 数组；若无粒子则返回 (0, 3) 空数组。
        """
        _chem_logger.debug(f"[_get_particle_positions] mesh_system is None: {self.mesh_system is None}")
        
        if self.mesh_system is not None:
            n = self.mesh_system.current_particle_num
            _chem_logger.debug(f"[_get_particle_positions] current_particle_num: {n}")
            
            if n > 0:
                positions = self.mesh_system.particle_positions[:n]
                _chem_logger.debug(f"[_get_particle_positions] 返回 {n} 个粒子位置，形状: {positions.shape}")
                return positions
            else:
                _chem_logger.debug("[_get_particle_positions] 粒子数量为0")
        else:
            _chem_logger.debug("[_get_particle_positions] mesh_system 为 None")
            
        return np.zeros((0, 3), dtype=np.float32)

    # ------------------------------------------------------------------
    # 粒子→单元映射
    # ------------------------------------------------------------------

    def _position_to_cell_id(self, positions: np.ndarray) -> np.ndarray:
        """
        将粒子位置批量映射到化学单元 ID（粗网格哈希）。

        采用类欧拉视角的固定化学网格：将仿真域等分为
        n_chem_cells_per_dim^3 个单元，按三维线性索引编号。

        Args:
            positions: (N, 3) 粒子坐标数组

        Returns:
            cell_ids: (N,) int32 化学单元 ID 数组
        """
        n_dim = self.chem_field.n_chem_cells_per_dim
        n = int(positions.shape[0])
        cell_ids = np.zeros(n, dtype=np.int32)
        if n == 0:
            return cell_ids

        # 逐轴算，不物化 (N,3) float64。原写法是
        #   positions.astype(f64) -> 减 -> 除 -> clip -> 乘 -> astype(i32) -> clip
        # 每一步都新分配一整块 N*3*8 字节：10M 粒子时约 1.5 GB 瞬时分配，
        # 分配器/缺页开销让这一项比排序本身还贵。逐轴后峰值只有 ~2*N*8。
        # 运算顺序与标量版逐字一致（先减后除、clip 到 1-1e-9、再乘 n_dim、
        # 截断成 int32、再 clip 到 n_dim-1），所以结果逐位相同。
        pos64 = np.empty(n, dtype=np.float64)
        for ax, stride in enumerate((1, n_dim, n_dim * n_dim)):
            np.subtract(positions[:, ax], self.domain_min[ax],
                        out=pos64, dtype=np.float64, casting="unsafe")
            pos64 /= self.domain_size[ax]
            np.clip(pos64, 0.0, 1.0 - 1e-9, out=pos64)
            pos64 *= n_dim
            grid = pos64.astype(np.int32)
            np.clip(grid, 0, n_dim - 1, out=grid)
            cell_ids += grid * np.int32(stride)
        return cell_ids

    def _update_particle_mapping(self) -> None:
        """按当前粒子位置重算"粒子 → 化学单元"归属。

        【修复 b3 / 决策 D3】chem_field 里登记的键、以及 _particle_cell_ids /
        _particle_solutions 的行号，一律是引擎的稳定 particleId，不再是行号。
        每帧从 MeshSystem.particle_ids 取"行号 → id"映射后再登记。
        """
        _chem_logger.debug("[_update_particle_mapping] 开始更新粒子映射")

        ids = self._active_ids()
        positions = self._get_particle_positions()
        n = int(ids.size)

        if positions.shape[0] != n:
            raise RuntimeError(
                f"粒子身份与位置长度不一致: ids={n}, positions={positions.shape[0]}。"
                "MeshSystem 在本帧内被改过（计数与缓冲区不同步），继续算会张冠李戴。")

        self._row_ids = ids

        # 重置单元分配
        self.chem_field.reset_cell_assignments()

        if n == 0:
            # 【修复 b3】不再把 _particle_cell_ids 截成空数组：那是按 id 索引的
            # 状态，截断等于把已存在粒子的归属抹掉。粒子暂时为 0 不代表将来为 0。
            _chem_logger.debug("[_update_particle_mapping] 当前无活跃粒子，保留既有 id 状态")
            return

        if self.n_comps == 0 or not self.comp_names:
            self._sync_components()
        self._ensure_solution_rows(int(ids.max()) + 1)

        # 计算并存储单元 ID（按 id 落位，而不是按行号）
        cell_ids = self._position_to_cell_id(positions)
        self._particle_cell_ids[ids] = cell_ids

        # 注册粒子到化学单元（键 = 稳定 particleId）
        self.chem_field.assign_particles_bulk(ids, cell_ids)

        _chem_logger.debug(
            "[_update_particle_mapping] %d 个粒子登记到化学单元，id 范围 [%d, %d]",
            n, int(ids.min()), int(ids.max()))

    # ------------------------------------------------------------------
    # 浓度聚合（粒子→单元）
    # ------------------------------------------------------------------

    def _aggregate_cell_concentrations(self) -> np.ndarray:
        """
        体积加权平均：将粒子浓度聚合到各化学单元。

        由于每个粒子体积相同，体积加权平均等于算术平均。
        空单元格使用背景浓度值，避免传递负数浓度给PHREEQCRM。

        Returns:
            cell_conc: (n_cells, n_comps) float64 每个单元的平均浓度
        """
        n_cells = self.chem_field.n_cells
        # 使用非常小的正数作为背景浓度，而不是负数
        background_conc = 0.0000
        cell_conc = np.full((n_cells, self.n_comps), background_conc, dtype=np.float64)

        if self._particle_solutions is None or self.n_comps == 0:
            _chem_logger.debug("[_aggregate_cell_concentrations] 粒子溶液数据未初始化或组分数量为0")
            return cell_conc

        # 【修复 b3/D3】cell_particles 里存的已经是稳定 particleId，
        # 合法性只能拿"化学数组的行数（= max_id+1）"来判，不能再拿粒子个数判。
        n_rows = int(self._particle_solutions.shape[0])
        if n_rows == 0:
            _chem_logger.debug("[_aggregate_cell_concentrations] 化学数组为空，返回背景浓度矩阵")
            return cell_conc

        # 聚合浓度：等体积粒子的体积加权平均 == 算术平均，用 bincount 一次算完。
        # 数据源与 cell_particles 同源：两者都由 _update_particle_mapping 建立，
        # ids = 本帧活跃粒子，cells = 它们各自的单元号。
        # 原实现是"遍历 1000 个单元 × 逐粒子列表推导 + mean"，O(N) 次 Python 操作。
        ids = self._row_ids
        if ids is None or ids.size == 0:
            _chem_logger.debug("[_aggregate_cell_concentrations] 本帧无活跃粒子")
            return cell_conc

        cells = self._particle_cell_ids[ids]
        valid = (ids >= 0) & (ids < n_rows) & (cells >= 0) & (cells < n_cells)
        dropped = int(np.count_nonzero(~valid))
        if dropped:
            _chem_logger.error(
                "[_aggregate_cell_concentrations] 有 %d 个粒子的 id 超出化学数组行数 %d，"
                "它们的浓度没参与聚合——播种路径漏了，请查 seed_particle_chemistry 调用点",
                dropped, n_rows)
        if not np.any(valid):
            return cell_conc

        vid = ids[valid]
        vcell = cells[valid]
        counts = np.bincount(vcell, minlength=n_cells)
        occupied = counts > 0
        inv_n = np.zeros(n_cells, dtype=np.float64)
        inv_n[occupied] = 1.0 / counts[occupied]
        for c in range(self.n_comps):
            sums = np.bincount(vcell, weights=self._particle_solutions[vid, c],
                               minlength=n_cells)
            cell_conc[:, c] = sums * inv_n

        _chem_logger.debug(
            "[_aggregate_cell_concentrations] 成功聚合 %d 个粒子到 %d 个化学单元",
            int(vid.size), int(np.count_nonzero(occupied)))
        return cell_conc

    def _diffuse_cell_concentrations(self, cell_conc: np.ndarray,
                                     dt: float) -> np.ndarray:
        """相邻（6 邻）湿单元之间的 Fick 扩散交换，摩尔数守恒。

        溶质焊在粒子上随流体走（半拉格朗日平流），但沉降后的水体里
        粒子几乎不动——实测倒纯水 60 s，Cl 的粒子间标准差与高 Cl 团
        质心纹丝不动。这一步在单元场做有效扩散，化学步结束后的
        "广播回粒子"会自然把混合结果带上粒子。只在含水的湿单元
        之间进行；浓度全 0 的干单元不参与。

        稳定性：每对单元的传递体积封顶为双方较小水体积的固定份额
        （_CHEM_DIFFUSION_MAX_FRACTION），再叠加末尾的非负截断；
        大 dt 下最多退化为"相邻格一步混匀"，不会出负数或震荡。
        """
        d = float(self.chem_diffusion_m2_s)
        n = int(self.chem_field.n_chem_cells_per_dim)
        if d <= 0.0 or dt <= 0.0 or n < 2 or self.n_comps == 0:
            return cell_conc
        water_l = self._chem_cell_water_liters()
        wet = water_l > 0.0
        if int(np.count_nonzero(wet)) < 2:
            return cell_conc
        edge = np.asarray(self.domain_size, dtype=np.float64) / float(n)
        conc = cell_conc.copy()
        n_cells = n ** 3
        idx = np.arange(n_cells)
        # 线性索引 = ix + iy*n + iz*n²；三轴各自取"低侧配对"避免重复
        axes = (
            (1, (idx % n) != n - 1, edge[1] * edge[2], edge[0]),
            (n, (idx % (n * n)) < n * n - n, edge[0] * edge[2], edge[1]),
            (n * n, idx < n_cells - n * n, edge[0] * edge[1], edge[2]),
        )
        for stride, in_range, area_m2, dx_m in axes:
            if dx_m <= 0.0:
                continue
            low = idx[in_range]
            high = low + stride
            pair = wet[low] & wet[high]
            if not np.any(pair):
                continue
            i, j = low[pair], high[pair]
            vi, vj = water_l[i], water_l[j]
            # 体积通量 = D·A·dt/Δx（m³ ×1000 → L），封顶防失稳
            flux_l = d * 1000.0 * float(area_m2) * float(dt) / float(dx_m)
            transfer = np.minimum(
                np.full(i.shape, flux_l, dtype=np.float64),
                _CHEM_DIFFUSION_MAX_FRACTION * np.minimum(vi, vj))
            dmol = transfer[:, None] * (conc[i] - conc[j])  # L × mol/L = mol
            np.add.at(conc, i, -dmol / vi[:, None])
            np.add.at(conc, j, dmol / vj[:, None])
        np.clip(conc, 0.0, None, out=conc)
        return conc

    # ------------------------------------------------------------------
    def _initialize_new_particles(self) -> None:
        """给"引擎里已存在、但化学层还没播种过"的粒子补一份中性水初值。

        【修复 b3/D3】不再用"粒子数量的增量"猜哪些是新粒子：那假设了行号==粒子号，
        而且一旦有粒子被移除/重排就会把老粒子的浓度覆盖掉。现在按
        _particle_solution_ready 掩码精确挑出未播种的 id。

        正常路径下 GUI 在生成粒子时就调 seed_particle_chemistry() 播过种了，
        这里只会兜住"物理层凭空多出来的粒子"（例如引擎 Emitter）。
        """
        ids = self._active_ids()
        if ids.size == 0:
            return

        self._ensure_solution_rows(int(ids.max()) + 1)
        ready = self._particle_solution_ready
        unseeded = ids[~ready[ids]]
        if unseeded.size == 0:
            return

        _chem_logger.warning(
            "%d 个粒子（ids=%s...）没有经过播种就出现在物理层，按中性水兜底",
            unseeded.size, unseeded[:8].tolist())
        self.seed_particle_chemistry(unseeded, 1)

    def _sync_components(self) -> List[str]:
        """【修复 b1 / 决策 D7】组分名唯一入口；拿不到就硬失败。

        原先这里有 5 处各写一遍 ['H+','OH-','Na+','Cl-'] 的"兜底"。
        那不是兜底而是投毒：物种名 ≠ 组分名，真实组分是 H/O/Charge/Cl/Na，
        于是所有按组分名查表的代码全部落到默认分支，浓度变成全零。
        """
        names = require_components(self.rm)
        old_names = list(self.comp_names)
        if names == old_names:
            self.n_comps = len(names)
            return names

        old_index = {name: i for i, name in enumerate(old_names)}
        new_n = len(names)
        if self._particle_solutions is not None:
            old = self._particle_solutions
            grown = np.zeros((old.shape[0], new_n), dtype=np.float64)
            for col, name in enumerate(names):
                if name in old_index:
                    grown[:, col] = old[:, old_index[name]]
            self._particle_solutions = grown

        n_cells = self.chem_field.n_cells
        if (self._initial_equilibrium_conc is not None
                and self._initial_equilibrium_conc.shape[0] == n_cells):
            old = self._initial_equilibrium_conc
            grown = np.zeros((n_cells, new_n), dtype=np.float64)
            for col, name in enumerate(names):
                if name in old_index:
                    grown[:, col] = old[:, old_index[name]]
            self._initial_equilibrium_conc = grown
            other_idx = [
                i for i, name in enumerate(names)
                if name not in ("H", "O", "Charge")
            ]
            self.pure_water_cells = (
                np.all(grown[:, other_idx] == 0.0, axis=1)
                if other_idx else np.ones(n_cells, dtype=bool))

        if (self.chem_field.phreeqc_conc is not None
                and self.chem_field.phreeqc_conc.size == len(old_names) * n_cells):
            old = self.chem_field.phreeqc_conc.reshape(len(old_names), n_cells)
            grown = np.zeros((new_n, n_cells), dtype=np.float64)
            for col, name in enumerate(names):
                if name in old_index:
                    grown[col] = old[old_index[name]]
            self.chem_field.phreeqc_conc = grown.ravel()

        self.comp_names = names
        self.n_comps = new_n
        _chem_logger.info("组分取自 PhreeqcRM: %d 个 - %s", self.n_comps, self.comp_names)
        return names

    def _set_default_initial_concentrations(self, particle_ids: Iterable[int]) -> int:
        """中性水兜底播种：只给指定 id 播种，绝不按行号整片覆盖。

        【修复 b4/b5 / 缺陷 9-3】原实现按"列号 0..3"硬塞
        [1.006e-07, 1.006e-07, 0.0, 0.0]，而真实列序是 H,O,Charge,Cl,Na
        —— 结果 O 列被写成 1e-7（应是 55.35），Cl 列拿到本想给 Na 的值，
        Na 列永远是 0。现在按组分名取值，并且只碰传进来的那批 id：
        以前"发现零浓度就把前 n 行全刷成默认值"会连带抹掉已经算过化学反应
        的老粒子状态，属于用掩盖代替修复。
        """
        return self.seed_particle_chemistry(particle_ids, 1)
    
    def _significant_cells_mask(self, cell_conc: np.ndarray) -> np.ndarray:
        """本步要交给 PHREEQC 求平衡的单元 —— 唯一判据，禁止在别处再写一遍。

        【决策 D7 用户裁决】判据是 **"含粒子"**（不再要求次要组分非 0，
        否则中性水永远不进化学步）。唯一保留的下限是"该行有组成"：
        整行 0 意味着没有水，PHREEQC 必然不收敛（见 :348-352 的同一条不变量）。

        以前 `_run_chemical_step` 与 `_identify_inactive_cells` 各写了一份
        判据，改一处就会让另一处变成过期真相；现在两者共用本函数。

        Returns:
            (n_cells,) bool，True = 本步下发给 PHREEQC。
        """
        has_particles = self.chem_field.cell_counts > 0
        has_composition = np.any(cell_conc > 0.0, axis=1)
        return has_particles & has_composition

    def _chem_cell_water_liters(self) -> np.ndarray:
        """(n_cells,) 单元内真实水体积（L）= 粒子数 × 等效体积 × 水密度。

        实测确证 PhreeqcRM 的 representative_volume 单位是升（探针
        _scratch_rv_probe.py：RV=1.0/por=0.3 → mass_H2O=0.299 kg；
        RV=5.12e-4 → 0.51 g）。因此保持 RV=1.0，把逐单元 porosity
        设成这个真实水体积，SelectedOutput 的 mass_H2O 就是真实 kg。
        """
        counts = np.asarray(self.chem_field.cell_counts, dtype=np.float64)
        water_l = (counts * float(self.chem_field.particle_volume)
                   * WATER_DENSITY_KG_M3)
        # 沸腾蒸发掉的水不再参与化学：按蒸发比例缩小单元水体积。
        # 热学场还没跑过（water_kg 全 0）时 evaporation_fraction 返回 0，
        # 不影响初始化/单元测试里的纯化学路径。
        return water_l * (1.0 - self.thermal.evaporation_fraction())

    # ------------------------------------------------------------------
    # 相变：固相热分解 / H2O2 催化 / 气体析出 / 挥发
    # ------------------------------------------------------------------

    def _consume_solid(self, cell: int, phase_name: str, moles: float) -> None:
        """从固相库存里扣掉 decomposition 消耗的摩尔数（含动力学状态）。"""
        cell = int(cell)
        amount = max(0.0, float(moles))
        if amount <= 0.0:
            return
        inventory = self._solid_phase_moles[cell]
        state = self._solid_kinetics[cell].get(phase_name)
        if state is not None:
            state.moles = max(0.0, float(state.moles) - amount)
            if state.moles <= 1.0e-14:
                state.moles = 0.0
                self._solid_kinetics[cell].pop(phase_name, None)
                inventory.pop(phase_name, None)
                return
            inventory[phase_name] = state.moles
            return
        left = max(0.0, float(inventory.get(phase_name, 0.0)) - amount)
        if left <= 1.0e-14:
            inventory.pop(phase_name, None)
        else:
            inventory[phase_name] = left

    def _add_solid_product(self, cell: int, phase_name: str,
                           moles: float) -> None:
        """把分解产生的真实固相（如 Pyrolusite）加入动力学库存。"""
        amount = float(moles)
        if amount <= 0.0:
            return
        substance = substances.solid_substance_for_phase(phase_name)
        if substance is None:
            self._add_residue(cell, phase_name, amount)
            return
        params = substances.solid_kinetics(substance.key)
        self._phase_molar_mass_g[phase_name] = float(substance.molar_mass)
        previous = self._solid_kinetics[cell].get(phase_name)
        existing = float(self._solid_phase_moles[cell].get(phase_name, 0.0))
        if previous is None and existing > 0.0:
            previous = kinetics.add_grains(
                None, existing, substance.molar_mass,
                params.density_kg_m3, 1)
        state = kinetics.add_grains(
            previous, amount, substance.molar_mass,
            params.density_kg_m3, 1)
        self._solid_kinetics[cell][phase_name] = state
        self._solid_phase_moles[cell][phase_name] = float(state.moles)

    def _add_residue(self, cell: int, name: str, moles: float) -> None:
        """分解残渣（数据库没有对应相）只计质量与热容。"""
        amount = float(moles)
        if amount <= 0.0:
            return
        inventory = self._residue_moles[int(cell)]
        inventory[name] = float(inventory.get(name, 0.0)) + amount
        if name not in self._phase_molar_mass_g:
            mass = phase.RESIDUE_MOLAR_MASS_G.get(name)
            if mass is not None:
                self._phase_molar_mass_g[name] = float(mass)

    def _add_gas_product(self, cell: int, gas_name: str,
                         moles: float, water_l: float) -> None:
        """分解/析出产生的气体：一律先落在**本格**的孔隙气体薄层里。

        为什么不直接记进容器顶空：KNO3/KMnO4/KClO4 分解出来的氧本来就是在这格
        固体旁边诞生的，直接进顶空等于让它瞬间越过火头逃掉——黑火药因此永远
        得不到自己供的氧。落进薄层后由输运层决定去向：本格的火先吃掉，吃不完
        的再扩散/被敞口边界交还顶空（密封罐里则留在罐内）。这一改同时让
        "水下制氧、导管导出"这类场景有了正确的空间起点。
        """
        amount = float(moles)
        if amount <= 0.0:
            return
        cell = int(cell)
        name = str(gas_name)
        if water_l > 1.0e-12 and name in kinetics.GAS_KINETIC_COMPONENTS:
            # 水下的 CO2/O2 有 Python 侧的气液传质路径：进气泡库存，让 PHREEQC
            # 那侧的气泡平衡照常看得见它（燃烧侧也能从气泡里取氧，见
            # _cell_oxygen_states），不另存一份进薄层，免得同一份氧被数两遍。
            inventory = self._gas_comp_moles[cell]
            inventory[name] = float(inventory.get(name, 0.0)) + amount
            self._gas_kinetic_cells.add(cell)
            return
        self.gas_film.add(cell, name, amount)

    def _add_pending_solution_moles(self, cell: int, element: str,
                                    moles: float) -> None:
        amount = float(moles)
        if amount <= 0.0:
            return
        pending = self._pending_solution_moles[int(cell)]
        pending[str(element)] = float(pending.get(str(element), 0.0)) + amount

    def _apply_pending_solution_moles(self, cell_conc: np.ndarray):
        """把分解产物中的溶解元素注入浓度场；返回 (新场, 已应用单元)。"""
        applied: List[int] = []
        if not any(self._pending_solution_moles):
            return cell_conc, applied
        result = cell_conc.copy()
        comp_index = {name: i for i, name in enumerate(self.comp_names)}
        water_l = self._chem_cell_water_liters()
        for cell, elements in enumerate(self._pending_solution_moles):
            if not elements:
                continue
            if water_l[cell] <= 1.0e-12:
                # 单元暂时无水：元素留到水回来再注入，绝不按 1e-12 L 记账。
                continue
            vol_l = float(water_l[cell])
            for element, moles in elements.items():
                col = comp_index.get(element)
                if col is None:
                    raise RuntimeError(
                        f"分解产物元素 {element!r} 不在 PHREEQC 组分里 "
                        f"({self.comp_names})；拒绝静默丢弃这部分溶解量")
                result[cell, col] += float(moles) / vol_l
            applied.append(cell)
        return result, applied

    def _clear_pending_solution_moles(self, cells: Iterable[int]) -> None:
        for cell in cells:
            self._pending_solution_moles[int(cell)] = {}

    @staticmethod
    def _oxygen_held_for_nearby_fuel(
        phase_name: str, products, inventory: Dict[str, float]
    ) -> bool:
        """本格既有固体氧化剂又有燃料时，氧化剂走接触还原而不是热解放氧。

        两条通道抢同一份库存，谁先到谁定产量：热解只有第一级（KNO3 的
        0.5 O2、残渣 KNO2），接触还原按燃料语境的终点（1.25 O2、残渣 K2O）。
        火焰温度下 Arrhenius 热解几乎瞬间完成，不设这条的话 B 口径永远轮
        不上，富燃混合物只能转头去借空气。
        """
        if not oxidizer_ledger.is_oxidizer(phase_name):
            return False
        if not any(str(name) == "O2(g)" for name, _ in products.gas):
            return False
        return any(name != phase_name
                   and name in combustion.SOLID_FUEL_BY_PHASE
                   and float(moles) > 0.0
                   for name, moles in inventory.items())

    def _step_decompositions(self, dt: float) -> Dict[str, float]:
        """按物理时间推进固相热分解，返回本帧统计。

        一级 Arrhenius 速率；湿单元与干单元走不同产物。本格有燃料时，放氧型
        固体氧化剂不在这里放氧——它的氧由燃料直接夺走（oxidizer_ledger 接触
        还原），见 _oxygen_held_for_nearby_fuel。产物分四路：
          - 气体 → 单元气泡库存（干单元直接进顶空）；
          - 真实固相（Pyrolusite）→ 动力学库存；
          - 惰性残渣（K2MnO4）→ _residue_moles；
          - 溶解元素（KOH）→ 待下一次化学步注入。
        """
        n_cells = self.chem_field.n_cells
        self._decomposition_heat_w = np.zeros(n_cells, dtype=np.float64)
        stats = {"decomposition_mol": 0.0, "decomposition_cells": 0}
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return stats
        water_l = self._chem_cell_water_liters()
        touched_cells = 0
        for cell in range(n_cells):
            inventory = self._solid_phase_moles[cell]
            if not inventory:
                continue
            temp_c = float(self.thermal.cell_temp[cell])
            if not math.isfinite(temp_c):
                continue
            wet = water_l[cell] > 1.0e-12
            cell_touched = False
            for phase_name, moles in list(inventory.items()):
                substance = substances.solid_substance_for_phase(phase_name)
                if substance is None:
                    continue
                spec = phase.decomposition_for(substance.key)
                if spec is None:
                    continue
                products = spec.wet if wet else spec.dry
                if self._oxygen_held_for_nearby_fuel(
                        phase_name, products, inventory):
                    # 旁边就是燃料时，氧化剂的氧是被燃料直接夺走的（接触还原，
                    # 走 oxidizer_ledger 的 1.25/1.5 口径），不会先热解成
                    # KNO2/KCl + 游离 O2。让热解放氧抢在前面，等于把供氧量打
                    # 回第一级的 0.5 口径、残渣记成 KNO2——这正是"火药反而吸
                    # 氧"的一半来源（另一半是扣氧顺序）。
                    continue
                decomposed = phase.decomposed_moles(
                    spec, moles, temp_c, dt)
                if decomposed <= 0.0:
                    continue
                self._consume_solid(cell, phase_name, decomposed)
                for gas_name, ratio in products.gas:
                    self._add_gas_product(
                        cell, gas_name, decomposed * ratio, water_l[cell])
                for solid_phase, ratio in products.solids:
                    self._add_solid_product(
                        cell, solid_phase, decomposed * ratio)
                for residue_name, ratio in products.residue:
                    self._add_residue(cell, residue_name, decomposed * ratio)
                for element, ratio in products.solution_elements:
                    self._add_pending_solution_moles(
                        cell, element, decomposed * ratio)
                if products.vapor_mol:
                    self.vessel.add_vapor(decomposed * products.vapor_mol)
                if spec.heat_j_mol:
                    self._decomposition_heat_w[cell] += (
                        decomposed * spec.heat_j_mol / dt)
                stats["decomposition_mol"] += decomposed
                cell_touched = True
            if cell_touched:
                touched_cells += 1
        stats["decomposition_cells"] = touched_cells
        return stats

    def _apply_phase_transitions(
        self,
        new_conc: np.ndarray,
        dt: float,
        significant_cells_mask: np.ndarray,
    ) -> Dict[str, float]:
        """化学步收敛后：H2O2 催化分解、CO2 析出、HCl/乙醇/醋酸挥发、
        固体升华，最后判一遍显色反应并把现象报给界面。

        直接改写 new_conc（随后广播回粒子），气体进单元库存/顶空。
        """
        stats = {
            "h2o2_decomposed_mol": 0.0,
            "exsolved_gas_mol": 0.0,
            "volatilized_mol": 0.0,
            "sublimed_mol": 0.0,
            "phase_heat_w": 0.0,
        }
        n_cells = self.chem_field.n_cells
        self._h2o2_heat_w = np.zeros(n_cells, dtype=np.float64)
        self._sublimation_heat_w = np.zeros(n_cells, dtype=np.float64)
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            self._last_phase_transition_stats = stats
            return stats
        cells = np.flatnonzero(significant_cells_mask)
        if cells.size == 0:
            self._last_phase_transition_stats = stats
            return stats

        water_l = self._chem_cell_water_liters()
        water_kg = self._cell_water_mass_map()
        if water_kg is not None and water_kg.shape[0] != n_cells:
            water_kg = None
        matrix, headings = self._selected_output_matrix()
        headings = headings or []
        heading_index = {str(h): i for i, h in enumerate(headings)}
        comp_index = {name: i for i, name in enumerate(self.comp_names)}

        def _species(name: str) -> Optional[np.ndarray]:
            prefix = "m_" + str(name) + "("
            col = next(
                (i for i, h in enumerate(headings)
                 if str(h).startswith(prefix)), None)
            if matrix is None or col is None:
                return None
            vals = np.array(matrix[:, col], dtype=np.float64, copy=True)
            vals[~significant_cells_mask] = np.nan
            return vals

        def _kgw(cell: int) -> float:
            if water_kg is not None and np.isfinite(water_kg[cell]):
                return max(0.0, float(water_kg[cell]))
            return max(0.0, float(water_l[cell]))

        # ── H2O2 催化分解 ──
        peroxide_col = comp_index.get("Peroxide")
        if peroxide_col is not None:
            mno4_vals = _species("MnO4-")
            heat_j_by_cell = np.zeros(n_cells, dtype=np.float64)
            for cell in cells:
                cell = int(cell)
                vol_l = float(water_l[cell])
                if vol_l <= 1.0e-12:
                    continue
                moles = max(0.0, float(new_conc[cell, peroxide_col])) * vol_l
                if moles <= 0.0:
                    continue
                catalysts: Dict[str, float] = {}
                if (mno4_vals is not None
                        and np.isfinite(mno4_vals[cell])):
                    catalysts["MnO4-"] = max(0.0, float(mno4_vals[cell]))
                for solid_name in ("KMnO4", "Pyrolusite"):
                    solid_moles = float(
                        self._solid_phase_moles[cell].get(solid_name, 0.0))
                    if solid_moles > 0.0:
                        catalysts[solid_name] = solid_moles / vol_l
                if not catalysts:
                    continue
                decomposed = phase.h2o2_decomposed_moles(
                    moles, float(self.thermal.cell_temp[cell]),
                    catalysts, dt)
                if decomposed <= 0.0:
                    continue
                new_conc[cell, peroxide_col] = max(
                    0.0,
                    float(new_conc[cell, peroxide_col]) - decomposed / vol_l)
                self._add_gas_product(
                    cell, "O2(g)", decomposed * phase.H2O2_O2_PER_MOL, vol_l)
                heat_j = decomposed * phase.H2O2_HEAT_J_MOL
                heat_j_by_cell[cell] += heat_j
                stats["h2o2_decomposed_mol"] += decomposed
            positive = heat_j_by_cell > 0.0
            self._h2o2_heat_w[positive] = heat_j_by_cell[positive] / dt
            stats["phase_heat_w"] = float(np.sum(heat_j_by_cell) / dt)

        # ── CO2 析出 ──
        co2_vals = _species("CO2")
        cl_vals = _species("Cl-")
        carbon_col = comp_index.get("C")
        oxygen_col = comp_index.get("O")
        if (co2_vals is not None and carbon_col is not None
                and oxygen_col is not None):
            for cell in cells:
                cell = int(cell)
                vol_l = float(water_l[cell])
                if vol_l <= 1.0e-12 or not np.isfinite(co2_vals[cell]):
                    continue
                m_co2 = max(0.0, float(co2_vals[cell]))
                if m_co2 <= 0.0:
                    continue
                temp_c = float(self.thermal.cell_temp[cell])
                p_head = (
                    phase.ATMOSPHERIC_CO2_PARTIAL_BAR
                    if self.vessel.is_open
                    else phase.headspace_partial_pressure_bar(
                        self.vessel, "CO2(g)", temp_c))
                chloride = (max(0.0, float(cl_vals[cell]))
                            if cl_vals is not None
                            and np.isfinite(cl_vals[cell]) else 0.0)
                c_bulk = m_co2 * _kgw(cell) / vol_l
                exsolved = phase.co2_exsolution_moles(
                    c_bulk, vol_l, temp_c, p_head, chloride, dt)
                # 按元素库存封顶：m_CO2 与元素总量来自两次不同口径的读数，
                # 水量不一致时 m×kgw 可能略大于单元里真实存在的 C/O。
                available_c = max(
                    0.0, float(new_conc[cell, carbon_col])) * vol_l
                available_o = max(
                    0.0, float(new_conc[cell, oxygen_col])) * vol_l
                exsolved = min(exsolved, available_c, 0.5 * available_o)
                if exsolved <= 0.0:
                    continue
                new_conc[cell, carbon_col] = max(
                    0.0,
                    float(new_conc[cell, carbon_col]) - exsolved / vol_l)
                new_conc[cell, oxygen_col] = max(
                    0.0,
                    float(new_conc[cell, oxygen_col]) - 2.0 * exsolved / vol_l)
                self._add_gas_product(cell, "CO2(g)", exsolved, vol_l)
                stats["exsolved_gas_mol"] += exsolved

        # ── 挥发组分 ──
        ph_vals = (
            np.array(matrix[:, heading_index["pH"]], dtype=np.float64)
            if matrix is not None and "pH" in heading_index else None)
        h_col = comp_index.get("H")
        cl_col = comp_index.get("Cl")

        def _volatilize(
            cell: int,
            spec: "phase.VolatileSpec",
            molality: float,
            amount_mol: float,
            removal: Dict[int, float],
        ) -> float:
            vol_l = float(water_l[cell])
            if amount_mol <= 0.0 or vol_l <= 1.0e-12:
                return 0.0
            # 按元素库存封顶（m×kgw 与元素总量口径不完全一致）。
            available = vol_l * min(
                max(0.0, float(new_conc[cell, col])) / ratio
                for col, ratio in removal.items() if ratio > 0.0)
            amount_mol = min(float(amount_mol), available)
            if amount_mol <= 0.0:
                return 0.0
            p_eq = phase.volatile_partial_pressure_bar(
                spec, molality, float(self.thermal.cell_temp[cell]))
            p_head = phase.headspace_partial_pressure_bar(
                self.vessel, spec.gas_name,
                float(self.thermal.cell_temp[cell]))
            moved = phase.volatile_transfer_moles(
                amount_mol, p_eq, p_head, dt, spec)
            if moved <= 0.0:
                return 0.0
            for col, ratio in removal.items():
                new_conc[cell, col] = max(
                    0.0,
                    float(new_conc[cell, col]) - moved * ratio / vol_l)
            self.vessel.add_gas({spec.gas_name: moved})
            stats["volatilized_mol"] += moved
            return moved

        # HCl：用总 Cl 乘酸度门控近似未解离 HCl；浓盐酸才显著挥发。
        hcl_spec = phase.VOLATILE_SPECS["HCl"]
        if (cl_vals is not None and ph_vals is not None
                and h_col is not None and cl_col is not None):
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(ph_vals[cell]) or not np.isfinite(
                        cl_vals[cell]):
                    continue
                chloride = max(0.0, float(cl_vals[cell]))
                if chloride <= 0.0:
                    continue
                m_h = 10.0 ** (-float(ph_vals[cell]))
                gate = m_h / (m_h + 0.01)
                effective = chloride * gate
                if effective <= 0.0:
                    continue
                _volatilize(
                    cell, hcl_spec, effective,
                    effective * _kgw(cell),
                    {h_col: 1.0, cl_col: 1.0})

        ethanol_spec = phase.VOLATILE_SPECS["Ethanol"]
        ethanol_col = comp_index.get("Ethanol")
        ethanol_vals = _species("Ethanol")
        if ethanol_col is not None and ethanol_vals is not None:
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(ethanol_vals[cell]):
                    continue
                molality = max(0.0, float(ethanol_vals[cell]))
                _volatilize(
                    cell, ethanol_spec, molality,
                    molality * _kgw(cell), {ethanol_col: 1.0})

        acetate_spec = phase.VOLATILE_SPECS["Acetate"]
        acetate_col = comp_index.get("Acetate")
        acetate_vals = _species("HAcetate")
        if (acetate_col is not None and acetate_vals is not None
                and h_col is not None):
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(acetate_vals[cell]):
                    continue
                molality = max(0.0, float(acetate_vals[cell]))
                _volatilize(
                    cell, acetate_spec, molality,
                    molality * _kgw(cell),
                    {acetate_col: 1.0, h_col: 1.0})

        # —— 溶解气体挥发（亨利定律）——
        # SO2：读亚硫酸的未电离形态 m_SO2(aq)（合并库 S(IV)），酸性越强
        # SO2(aq) 占比越高、挥发越猛；每摩尔 SO2 带走 1 摩尔 S。
        so2_spec = phase.VOLATILE_SPECS["SO2"]
        so2_col = comp_index.get("S")
        so2_vals = _species("SO2")
        if so2_col is not None and so2_vals is not None:
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(so2_vals[cell]):
                    continue
                molality = max(0.0, float(so2_vals[cell]))
                _volatilize(
                    cell, so2_spec, molality,
                    molality * _kgw(cell), {so2_col: 1.0})

        # NH3：只读去质子化的 m_NH3(aq)（不是总 N），碱性才跑氨味；
        # 每摩尔 NH3 带走 1 摩尔 N，质子平衡交给下一步 PHREEQC 重新分配。
        nh3_spec = phase.VOLATILE_SPECS["NH3"]
        n_col = comp_index.get("N")
        nh3_vals = _species("NH3")
        if n_col is not None and nh3_vals is not None:
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(nh3_vals[cell]):
                    continue
                molality = max(0.0, float(nh3_vals[cell]))
                _volatilize(
                    cell, nh3_spec, molality,
                    molality * _kgw(cell), {n_col: 1.0})

        # I2：读单质碘水 m_I2(aq)（合并库 I(0)），每摩尔 I2 带走 2 摩尔 I
        # （removal 比例=2，封顶口径按元素库存自动成立）。
        i2_spec = phase.VOLATILE_SPECS["I2"]
        i_col = comp_index.get("I")
        i2_vals = _species("I2")
        if i_col is not None and i2_vals is not None:
            for cell in cells:
                cell = int(cell)
                if not np.isfinite(i2_vals[cell]):
                    continue
                molality = max(0.0, float(i2_vals[cell]))
                _volatilize(
                    cell, i2_spec, molality,
                    molality * _kgw(cell), {i_col: 2.0})

        # —— 固体直接升华（碘）：固相库存 → 本格孔隙气体 ——
        # 只有固相库存动得了，PHREEQC 那边由 _consume_solid 的既有通路跟上。
        # 完全被水淹没的格子跳过：固体表面没有气相可升华，碘进水溶液走
        # 上面那条亨利挥发。
        for phase_name, spec in phase.SUBLIMATION_SPECS.items():
            solid_moles = [float(self._solid_phase_moles[c].get(phase_name, 0.0))
                           for c in cells]
            if not any(solid_moles):
                continue
            for cell in cells:
                cell = int(cell)
                amount = float(self._solid_phase_moles[cell].get(phase_name, 0.0))
                if amount <= 0.0:
                    continue
                temp_c = float(self.thermal.cell_temp[cell])
                gas_l = self.gas_film.gas_volume_l(float(water_l[cell]))
                if gas_l <= 1.0e-12:
                    continue
                moved = phase.sublimation_transfer_moles(
                    amount, temp_c,
                    phase.headspace_partial_pressure_bar(
                        self.vessel, spec.gas_name, temp_c),
                    dt, spec)
                if moved <= 0.0:
                    continue
                self._consume_solid(cell, phase_name, moved)
                self._add_gas_product(cell, spec.gas_name, moved,
                                      float(water_l[cell]))
                # 升华焓吸热：数组里存负值，热学段按"放热为正"直接相加。
                self._sublimation_heat_w[cell] = (
                    float(self._sublimation_heat_w[cell])
                    - moved * float(spec.delta_h_sub_j_mol) / dt)
                stats["sublimed_mol"] += moved
                if spec.observation:
                    self._frame_observations[
                        "sublimation_" + spec.key] = spec.observation

        # —— 显色反应：只观察，不动任何库存 ——
        self._report_colour_reactions(cells, _species)

        # 升华吸热并入相变热统计（H2O2 那份上面已经按原口径给过了）
        stats["phase_heat_w"] += float(self._sublimation_heat_w.sum())
        self._last_phase_transition_stats = stats
        return stats

    def _report_colour_reactions(self, cells, species_getter) -> None:
        """按 substances.COLOUR_REACTIONS 逐格判显色，命中一条就停。

        表序即优先级，且只报一条：一格里看得见的是"最灵敏的那一种"颜色，
        把"变蓝"和"碘水黄褐"叠在一起报等于没判断。显色不改库存，所以没有
        质量账要平；`aq_species` 为空的规则只看固相共存（固体直接接触）。
        """
        for rule in substances.COLOUR_REACTIONS:
            molal = None
            if rule.aq_species:
                molal = species_getter(rule.aq_species)
                if molal is None:
                    continue
            required = tuple(p for p in (rule.solid_phase,
                                         rule.also_solid_phase) if p)
            for cell in cells:
                cell = int(cell)
                if molal is not None:
                    if (not np.isfinite(molal[cell])
                            or float(molal[cell])
                            < float(rule.min_molality_mol_kgw)):
                        continue
                if any(float(self._solid_phase_moles[cell].get(name, 0.0))
                       <= 0.0 for name in required):
                    continue
                self._frame_observations[rule.key] = rule.label
                return

    # ------------------------------------------------------------------
    # 动力学注入（溶解 / 气液传质）
    # ------------------------------------------------------------------

    def _apply_kinetic_injections(
        self,
        cell_conc: np.ndarray,
        dt: float,
        significant_cells_mask: np.ndarray,
    ):
        """按本步速率把固相溶解与气泡传质注入单元浓度。

        Returns:
            (new_cell_conc, records)
            records = {
                "solids": [(cell, phase, mol)],
                "gases": [(cell, comp, mol)],
                "precipitates": [(cell, phase, mol, is_new)],
            }
            只有 RunCells 收敛后才允许调用 _commit_kinetic_injections；
            失败重试时这些元素并没有真正进出溶液，库存不能改。

        速率反馈来自**上一次**收敛的 SelectedOutput：
          - 固相用该相的 SI 刹住接近饱和的溶解；
          - 气体用 m_CO2 / m_O2 作为液侧本体浓度。
        第一次化学步还没有 SI，按 Ω=0（纯水）处理。
        """
        records = {"solids": [], "gases": [], "precipitates": []}
        cells = np.flatnonzero(significant_cells_mask)
        if cells.size == 0:
            return cell_conc, records
        dt_kin = float(dt) * float(self._kinetics_time_scale)
        if not np.isfinite(dt_kin) or dt_kin <= 0.0:
            return cell_conc, records

        matrix, headings = self._selected_output_matrix()
        mask = self._chem_mapped_mask
        headings = headings or []

        def _values(col: Optional[int]) -> Optional[np.ndarray]:
            if col is None or matrix is None:
                return None
            vals = np.array(matrix[:, col], dtype=np.float64, copy=True)
            if mask is not None and mask.shape[0] == vals.size:
                vals[~mask] = np.nan
            return vals

        heading_index = {str(h): i for i, h in enumerate(headings)}
        ph_values = _values(heading_index.get("pH"))
        co2_col = next(
            (i for i, h in enumerate(headings) if str(h).startswith("m_CO2(")),
            None)
        co2_values = _values(co2_col)
        si_columns = {}
        for i, h in enumerate(headings):
            text = str(h)
            if text.lower().startswith("si_"):
                si_columns[text[3:]] = i
        # 每个相的 SI 只取一次；下面按单元循环时直接复用。
        # 否则 1000 单元 × 20 相 = 每化学步 2 万次数组拷贝。
        si_arrays = {name: _values(col) for name, col in si_columns.items()}

        has_solids = any(self._solid_kinetics[int(c)] for c in cells)
        gas_cells = [int(c) for c in cells if int(c) in self._gas_kinetic_cells]
        # 没有晶种也可能析出：只要有一个相的 SI 超过成核阈值就要进循环。
        nucleation_possible = any(
            arr is not None
            and np.any(arr[cells] > kinetics.NUCLEATION_SI_THRESHOLD)
            for arr in si_arrays.values())
        if not has_solids and not gas_cells and not nucleation_possible:
            return cell_conc, records

        def _species_values(name: str) -> Optional[np.ndarray]:
            prefix = "m_" + str(name) + "("
            col = next(
                (i for i, h in enumerate(headings)
                 if str(h).startswith(prefix)), None)
            return _values(col)

        comp_index = {name: i for i, name in enumerate(self.comp_names)}
        result = cell_conc.copy()
        water_l = self._chem_cell_water_liters()

        def _inject(cell: int, elements, moles: float, label: str) -> None:
            # 摩尔数按该单元的真实水量换算 mol/L（旧版统一按 0.3 L 记账，
            # 比真实格水量大约 700 倍，一滴水也能溶出"半桶浓度"）。
            vol_l = max(float(water_l[cell]), 1e-12)
            for elem, count in elements.items():
                col = comp_index.get(elem)
                if col is None:
                    raise RuntimeError(
                        f"{label} 需要元素 {elem}，但 PHREEQC 组分里没有它 "
                        f"({self.comp_names})。说明投放时的元素登记没生效，"
                        "拒绝静默丢弃这部分溶解量。")
                result[cell, col] += float(moles) * float(count) / vol_l

        def _available_moles(cell: int, elements) -> float:
            """本单元当前还能析出多少摩尔（按最紧缺的溶解元素算）。

            直接用 result 里的元素总量，而不是上一次 SelectedOutput 的
            物种浓度：同一化学步里先析出的相已经把 result 改小了，后一个
            相必须看到这个变化，否则多相共沉淀会把某种元素压成负数。
            """
            vol_l = max(float(water_l[cell]), 1e-12)
            available = float("inf")
            for elem, count in elements.items():
                count = float(count)
                if count <= 0.0:
                    continue
                col = comp_index.get(elem)
                if col is None:
                    continue
                available = min(
                    available, max(float(result[cell, col]), 0.0) * vol_l / count)
            return 0.0 if available == float("inf") else max(0.0, available)

        # ── 固相溶解 ──
        for cell in cells:
            cell = int(cell)
            states = self._solid_kinetics[cell]
            ph = (float(ph_values[cell])
                  if ph_values is not None and np.isfinite(ph_values[cell])
                  else 7.0)
            co2 = (float(co2_values[cell])
                   if co2_values is not None and np.isfinite(co2_values[cell])
                   else 0.0)
            for phase_name, state in list(states.items()):
                if state.moles <= 0.0:
                    continue
                substance = substances.solid_substance_for_phase(phase_name)
                if substance is None:
                    raise RuntimeError(
                        f"相名 {phase_name!r} 找不到物质定义，无法按化学式注入")
                params = substances.solid_kinetics(substance.key)
                si_vals = si_arrays.get(phase_name)
                si = (float(si_vals[cell])
                      if si_vals is not None and np.isfinite(si_vals[cell])
                      else None)
                # integrate_dissolution 会边积分边缩小面积（收缩球），
                # 但它改的是**副本**：真库存只由 _commit_kinetic_injections
                # 在 RunCells 收敛后扣一次。直接传活对象会扣两次，且失败
                # 重试的帧会白掉库存。
                probe = kinetics.GrainState(
                    moles=state.moles,
                    initial_moles=state.initial_moles,
                    initial_area_m2=state.initial_area_m2,
                    initial_radius_m=state.initial_radius_m)
                dissolved = kinetics.integrate_dissolution(
                    probe, dt_kin, params.model,
                    si=si, ph=ph, co2_molality=co2,
                    kd_m_s=params.kd_m_s,
                    solubility_mol_l=params.solubility_mol_l,
                    rate_constant_mol_m2_s=params.rate_constant_mol_m2_s,
                    temperature_c=float(self.thermal.cell_temp[cell]),
                    arrhenius_ea_j_mol=params.arrhenius_ea_j_mol,
                )
                elements = substances.aqueous_elements_for_phase(phase_name)
                if dissolved > 0.0:
                    _inject(cell, elements, dissolved,
                            f"固相 {substance.name}")
                    records["solids"].append((cell, phase_name, dissolved))

                # ── 析出/晶粒生长（SI>0）──
                # 与溶解共用同一套速率常数，只把驱动力换成过饱和方向。
                # 已有晶种没有成核势垒，SI 刚过 0 就会长。
                if si is not None and si > 0.0:
                    precip_probe = kinetics.GrainState(
                        moles=state.moles,
                        initial_moles=state.initial_moles,
                        initial_area_m2=state.initial_area_m2,
                        initial_radius_m=state.initial_radius_m)
                    precipitated = kinetics.integrate_precipitation(
                        precip_probe, dt_kin, params.model,
                        si=si, ph=ph, co2_molality=co2,
                        kd_m_s=params.kd_m_s,
                        solubility_mol_l=params.solubility_mol_l,
                        rate_constant_mol_m2_s=params.rate_constant_mol_m2_s,
                        temperature_c=float(self.thermal.cell_temp[cell]),
                        arrhenius_ea_j_mol=params.arrhenius_ea_j_mol,
                        max_moles=_available_moles(cell, elements),
                    )
                    if precipitated > 1.0e-18:
                        _inject(cell, elements, -precipitated,
                                f"析出 {substance.name}")
                        records["precipitates"].append(
                            (cell, phase_name, precipitated, False))

            # ── 均相成核：没有晶种但 SI 超过阈值 ──
            # 候选相来自 SELECTED_OUTPUT 的 SI 列（已注册全部固相），
            # 因此混合两种溶液产生过饱和时会自动出现新固相。
            handled = set(states.keys())
            for phase_name, si_vals in si_arrays.items():
                if phase_name in handled:
                    continue
                if si_vals is None or not np.isfinite(si_vals[cell]):
                    continue
                if float(si_vals[cell]) <= kinetics.NUCLEATION_SI_THRESHOLD:
                    continue
                substance = substances.solid_substance_for_phase(phase_name)
                if substance is None:
                    continue
                try:
                    params = substances.solid_kinetics(substance.key)
                except KeyError:
                    continue
                if params.model == kinetics.RATE_INERT:
                    continue
                area = kinetics.NUCLEATION_AREA_M2_PER_L * max(
                    float(water_l[cell]), 1e-12)
                # GrainState.area_m2() 在 moles=0 时返回 0；用极小种子让
                # 首步就有成核等效面积，析出量由积分器真实累加。
                seed = kinetics.GrainState(0.0, 0.0, area, 0.0)
                elements = substances.aqueous_elements_for_phase(phase_name)
                precipitated = kinetics.integrate_precipitation(
                    seed, dt_kin, params.model,
                    si=float(si_vals[cell]), ph=ph, co2_molality=co2,
                    kd_m_s=params.kd_m_s,
                    solubility_mol_l=params.solubility_mol_l,
                    rate_constant_mol_m2_s=params.rate_constant_mol_m2_s,
                    temperature_c=float(self.thermal.cell_temp[cell]),
                    arrhenius_ea_j_mol=params.arrhenius_ea_j_mol,
                    max_moles=_available_moles(cell, elements),
                    fixed_area_m2=area,
                )
                if precipitated <= 1.0e-18:
                    continue
                _inject(cell, elements, -precipitated,
                        f"成核 {substance.name}")
                records["precipitates"].append(
                    (cell, phase_name, precipitated, True))

        # ── 气泡 → 液相传质 ──
        for cell in gas_cells:
            inventory = self._gas_comp_moles[cell]
            if not inventory:
                continue
            total_gas = float(sum(inventory.values()))
            area = float(self._gas_transfer_area[cell])
            if total_gas <= 0.0 or area <= 0.0:
                continue
            for name, moles in list(inventory.items()):
                if name not in kinetics.GAS_KINETIC_COMPONENTS:
                    continue
                species = kinetics.GAS_DISSOLVED_SPECIES[name]
                bulk_vals = _species_values(species)
                bulk = (float(bulk_vals[cell])
                        if bulk_vals is not None
                        and np.isfinite(bulk_vals[cell]) else 0.0)
                transferred = kinetics.gas_liquid_transfer(
                    moles, total_gas,
                    area_m2=area,
                    bulk_mol_l=bulk,
                    henry_mol_l_atm=kinetics.GAS_HENRY_MOL_L_ATM[name],
                    dt=dt_kin,
                )
                if transferred <= 0.0:
                    continue
                elements = dict(kinetics.GAS_DISSOLVED_ELEMENTS[name])
                _inject(cell, elements, transferred, f"气体 {name}")
                records["gases"].append((cell, name, transferred))

        if records["solids"] or records["gases"] or records["precipitates"]:
            _chem_logger.debug(
                "Frame %d 动力学注入: 溶解 %d 项 / 气相 %d 项 / 析出 %d 项"
                "（dt=%.3g s，倍率 %.1f×）", self.frame_count,
                len(records["solids"]), len(records["gases"]),
                len(records["precipitates"]),
                dt_kin, self._kinetics_time_scale)
        return result, records

    def _commit_kinetic_injections(self, records) -> None:
        """RunCells 收敛后扣减动力学库存。

        固相与气相都只在本函数里递减；`_solid_phase_moles` 必须与
        GrainState.moles 保持一致，GUI 的剩余量/半径渲染读的是前者。
        """
        for cell, phase_name, moles in records.get("solids", ()):
            cell = int(cell)
            amount = float(moles)
            state = self._solid_kinetics[cell].get(phase_name)
            if state is None:
                raise RuntimeError(
                    f"单元 {cell} 的动力学固相 {phase_name!r} 状态丢失，"
                    "无法提交溶解量")
            state.moles = max(0.0, state.moles - amount)
            if state.moles <= 1.0e-14:
                state.moles = 0.0
                self._solid_kinetics[cell].pop(phase_name, None)
                self._solid_phase_moles[cell].pop(phase_name, None)
            else:
                self._solid_phase_moles[cell][phase_name] = state.moles
        for cell, name, moles in records.get("gases", ()):
            cell = int(cell)
            inventory = self._gas_comp_moles[cell]
            left = max(0.0, float(inventory.get(name, 0.0)) - float(moles))
            if left <= 1.0e-14:
                inventory.pop(name, None)
            else:
                inventory[name] = left
            if not inventory:
                self._gas_kinetic_cells.discard(cell)
                self._gas_phase_assignment[cell] = -1
        # ── 析出/成核：RunCells 收敛后才把固相库存加上去 ──
        # 与溶解同一原则：失败重试的帧里元素并没有真正离开溶液。
        water_l = None
        for cell, phase_name, moles, is_new in records.get("precipitates", ()):
            cell = int(cell)
            amount = float(moles)
            if amount <= 0.0:
                continue
            state = self._solid_kinetics[cell].get(phase_name)
            if state is None:
                if not is_new:
                    raise RuntimeError(
                        f"单元 {cell} 的动力学固相 {phase_name!r} 状态丢失，"
                        "无法提交析出量")
                if water_l is None:
                    water_l = self._chem_cell_water_liters()
                state = kinetics.nucleation_state(amount, float(water_l[cell]))
                self._solid_kinetics[cell][phase_name] = state
            else:
                state.moles += amount
            self._solid_phase_moles[cell][phase_name] = state.moles

    # ------------------------------------------------------------------

    def _run_chemical_step(
        self, cell_conc: np.ndarray, dt: float
    ) -> np.ndarray:
        """
        调用 PHREEQCRM 执行化学反应，含自动减半 dt 重试机制。
    
        修改说明：
        1. 始终构建完整的 nxyz × ncomps 浓度数组传给 SetConcentrations
        2. 用 CreateMappingSWIG 标记非活跃单元为 -1
        3. 非活跃单元填入合理的背景值（纯水浓度），避免 H/O 为零
        4. 从 GetConcentrations 解析返回值时，按完整 nxyz × ncomps 处理
    
        Args:
            cell_conc: (n_cells, n_comps) 输入浓度矩阵
            dt:        化学时间步（秒）
    
        Returns:
            new_conc: (n_cells, n_comps) 更新后的完整网格浓度矩阵
                      负浓度已被截断为 0，并记录到 chemical_warnings.log。
        """
        if self.rm is None:
            self._chem_step_executed = False
            return cell_conc.copy()

        # 【收尾 1】每次进入先清零：只有走到"RunCells 收敛且输出解析成功"
        # 这一条路径末尾才会置 True。下面的每一个提前 return 都代表
        # "本帧确实没有发生化学反应"，调用方必须照此诚实报告。
        self._chem_step_executed = False

        n_cells = self.chem_field.n_cells

        # ── 识别本步要交给 PHREEQC 的单元 ──
        # 【决策 D7 —— 用户裁决：中性水也必须进化学步】
        # 原判据是"含粒子 且 次要组分(Cls/Na 之类)非 0"。中性水的 Cl/Na 按
        # D6 就是 0，于是默认点击路径（fluid_type=1）下上一轮实测 502 帧
        # **100% 命中"没有显著浓度的化学单元，跳过化学计算"**，一次 RunCells
        # 都没跑 —— "仿真在跑"其实是假的，pH 显示的也只是初始平衡值。
        # 现在判据改成"含粒子就求平衡"，纯水也交给 PHREEQC。
        # 仍然只对**含粒子**的单元跑，不退化成每帧算全部 1000 个单元（性能）。
        # 唯一的例外：浓度行整行为 0 的单元。那不是"纯水"，是"没有水"——
        # 本文件 :348-352 对同一条不变量已有硬失败措辞（"喂给 PHREEQC 必然不
        # 收敛"），所以这种单元仍不下发，并把数量打进日志（决策 D4：不许静默）。
        significant_cells_mask = self._significant_cells_mask(cell_conc)

        n_significant = int(np.sum(significant_cells_mask))
        if n_significant == 0:
            _chem_logger.info(
                f"Frame {self.frame_count}: 本步没有任何含粒子且有组成的单元，"
                "化学步确实未执行（不是'跳过'当装饰）")
            return cell_conc.copy()

        # 相/气体必须先在有逐单元身份时分配；随后本函数再建立稀疏映射，
        # PhreeqcRM 会把这些库存随解算单元搬迁，不会把它们写到错误粒子格。
        self._flush_pending_phase_assignments()

        # ── 动力学注入（固相溶解 / 气泡传质）──
        # 必须发生在 CreateMappingSWIG **之前**：速率反馈（SI、m_CO2）取自
        # 上一次收敛的 SelectedOutput，建新映射时它还没有被重算。
        # base_conc 是"没有注入"的原始聚合浓度：所有失败路径都返回它，
        # 因为那些元素并没有被 PHREEQC 接受，库存也不能扣（见 commit 注释）。
        # 先做单元间有效扩散：分子已经物理挪了位置，即使后面反应失败/
        # 不收敛，这部分混合也必须保留（base_conc 取扩散之后的场）。
        cell_conc = self._diffuse_cell_concentrations(cell_conc, dt)

        base_conc = cell_conc
        # 固相热分解产生的溶解元素（如 KOH）在上一次物理帧已记账，
        # 这里注入本步浓度场；RunCells 失败时 base_conc 不含它们，待注入量
        # 也不会清掉，下一次重试继续生效。
        cell_conc, pending_applied = self._apply_pending_solution_moles(
            cell_conc)
        cell_conc, kinetic_records = self._apply_kinetic_injections(
            cell_conc, dt, significant_cells_mask)

        # ── 创建映射 ──
        swig_mapping = [-1] * n_cells
        c = 0
        for i in range(n_cells):
            if significant_cells_mask[i]:
                swig_mapping[i] = c
                c += 1
        
        try:
            self.rm.CreateMappingSWIG(swig_mapping)
        except Exception as e:
            _chem_logger.error(f"Frame {self.frame_count}: CreateMappingSWIG 失败: {e}")
            return base_conc.copy()
        # 【实测更正】原注释说"SelectedOutput 的行数会随映射变化"——端到端实测
        # 证伪了它：行数恒等于 chem_field.n_cells（run9 562 次采样全部 =1000，
        # 同期显著单元数在 2~97 之间）。真正的后果不是行数，而是**被置 -1 的
        # 单元那一行恒为 0.0**（独立探针 selout_probe_utf8.log，exit 0）。
        # 所以这里记下本步真实参与化学计算的单元，pH 只信这些行。
        mark_rm_mapped(self.rm, "CoupledSimulation._run_chemical_step")
        self._reapply_phase_assignments()

        # ── 构建完整的 nxyz × ncomps 浓度数组 ──
        # 非活跃单元填入缓存的初始平衡浓度（纯水值），避免 H/O 为零
        full_conc = cell_conc.copy()  # (n_cells, n_comps)

        if self._initial_equilibrium_conc is None:
            raise RuntimeError(
                "本步要用纯水背景填充非活跃单元，但 _initial_equilibrium_conc 是 None："
                "initialize() 的初始平衡场没能算出来。"
                "（决策 D4：禁止退回手写死浓度——原来这里写的是 full_conc[i,0]=1.433e-25，"
                "一个全仓库查不到出处的数，注释却写着 'H ≈ 110.68'。）")

        # 用初始化时缓存的平衡浓度中的"纯水"行作为背景
        pure_water_row = None
        if np.any(self.pure_water_cells):
            first_pw_idx = int(np.where(self.pure_water_cells)[0][0])
            pure_water_row = self._initial_equilibrium_conc[first_pw_idx]

        if pure_water_row is None:
            # 一个纯水单元都没有（全被溶质污染）时，用初始平衡场的逐单元值兜底
            pure_water_row = self._initial_equilibrium_conc[0]
            _chem_logger.warning(
                "Frame %d: 初始平衡场里没有纯水单元，空单元背景退回 0 号单元值",
                self.frame_count)

        full_conc[~significant_cells_mask] = pure_water_row

        # SetConcentrations 要求 component-major 布局:
        # [comp0_cell0, comp0_cell1, ..., comp0_cellN, comp1_cell0, ...]
        # 即 (n_comps, n_cells) 展平
        conc_flat_full = full_conc.T.flatten().tolist()  # 长度 = n_comps * n_cells
        
        # ── 设置时间参数和物理参数 ──
        # RV=1.0 L（实测单位是升），逐单元 porosity = 单元内真实水体积(L)。
        # 干单元（无粒子、不参与本步化学）沿用 0.3 的历史占位值。
        self.rm.SetTime(self.accumulated_chem_dt)
        self.rm.SetSaturationUser([1.0] * n_cells)
        water_l = self._chem_cell_water_liters()
        porosity = np.where(water_l > 0.0, np.maximum(water_l, 1e-9), 0.3)
        self.rm.SetRepresentativeVolume([1.0] * n_cells)
        self.rm.SetPorosity(porosity.astype(np.float64).tolist())
        # 温度/压力取自热学场与容器顶空。PHREEQC 的温度单位是 °C；
        # -20°C 的防冻下限对液相数据库无意义，抬到 1°C 起算；
        # 化学步单独截在 CHEM_MAX_TEMPERATURE_C（合并库实测可信上限），
        # 物理温度场可到 2000°C，但水早已超临界、库外推不可信，
        # 高温现象由 Python 侧的分解/燃烧层表达，不喂给 PHREEQC。
        temps = np.clip(self.thermal.cell_temp, 1.0, CHEM_MAX_TEMPERATURE_C)
        self.rm.SetTemperature(temps.astype(np.float64).tolist())
        pressure = float(self.headspace_pressure_bar)
        self.rm.SetPressure([pressure] * n_cells)
    
        # ── 重试逻辑 ──
        current_dt = dt
        converged = False
        last_error_msg = ""
            
        for retry in range(CHEM_MAX_RETRIES):
            self.rm.SetTimeStep(current_dt)
            try:
                # 【关键】传入完整数组！
                self.rm.SetConcentrations(conc_flat_full)
                status = self.rm.RunCells()
                if status == 0:
                    converged = True
                    break
                else:
                    current_dt *= 0.5
                    last_error_msg = f"RunCells status={status}"
                    _chem_logger.warning(
                        f"[CoupledSim] Frame {self.frame_count} RunCells status={status}, "
                        f"retry {retry + 1}/{CHEM_MAX_RETRIES} with dt={current_dt:.2f}s"
                    )
            except Exception as e:
                current_dt *= 0.5
                last_error_msg = str(e)
                _chem_logger.warning(
                    f"[CoupledSim] Frame {self.frame_count} RunCells error: {e}, "
                    f"retry {retry + 1}/{CHEM_MAX_RETRIES} with dt={current_dt:.2f}s"
                )
    
        if not converged:
            _chem_logger.error(
                f"Frame {self.frame_count}: RunCells 未收敛，错误信息: {last_error_msg}"
            )
            _chem_logger.error(
                f"输入浓度统计: min={np.min(base_conc):.2e}, max={np.max(base_conc):.2e}, "
                f"mean={np.mean(base_conc):.2e}"
            )
            return base_conc.copy()
    
        # ── 解析返回值（也是完整 nxyz × ncomps） ──
        result_flat = np.array(self.rm.GetConcentrations(), dtype=np.float64)
        expected_len = n_cells * self.n_comps
        if len(result_flat) != expected_len:
            _chem_logger.warning(f"Frame {self.frame_count}: 返回长度不匹配: 期望 {expected_len}, 实际 {len(result_flat)}")
            return base_conc.copy()

        # GetConcentrations 也是 component-major 布局
        new_conc = result_flat.reshape((self.n_comps, n_cells)).T  # (n_cells, n_comps)

        # 非活跃单元的值被 PHREEQCRM 设为 1e30，还原为原始值
        for i in range(n_cells):
            if not significant_cells_mask[i]:
                new_conc[i] = base_conc[i]

        # SelectedOutput / GetGasCompMoles 只对本次映射内的单元有现值。
        # 在任何“化学步成功”标记之前完成库存回读，读失败就不能报假成功。
        self._update_phase_inventories(significant_cells_mask)

        # 【动力学】注入的元素已经真正进入溶液并完成平衡，到这里才允许
        # 扣减固相/气相库存。上面任何一条提前 return 都不能走到这里。
        self._commit_kinetic_injections(kinetic_records)

        # 本步真实参与化学计算的单元到此确定。SelectedOutput 只有这些行的值是
        # 算出来的，其余行恒为 0.0（实测，见 __init__ 里 _chem_mapped_mask 的注）；
        # 放在收敛且长度校验之后，保证掩码和当前 GetSelectedOutput() 同源。
        self._chem_mapped_mask = significant_cells_mask.copy()
        self._chem_mapped_frame = self.frame_count
        # 分解产物元素已经真实进入本步溶液并在 RunCells 中平衡过，可以清除。
        self._clear_pending_solution_moles(pending_applied)
        # 相变（H2O2 催化分解 / CO2 析出 / 挥发）：直接改 new_conc，
        # 气体进单元气泡库存或容器顶空。
        self._apply_phase_transitions(
            new_conc, dt, significant_cells_mask)
        # 水活度：化学步刚算出的 aH2O 用于沸腾点升高（依数性）。
        self._update_water_activity()
        # 【收尾 1】到这里才叫"化学步真的执行了"：RunCells 返回 0，
        # 且 GetConcentrations 长度校验通过。
        self._chem_step_executed = True

        # 负浓度截断
        np.clip(new_conc, 0.0, None, out=new_conc)
        
        _chem_logger.debug(f"Frame {self.frame_count}: 化学步执行完成，输出浓度范围: [{np.min(new_conc):.2e}, {np.max(new_conc):.2e}]")
        
        return new_conc

    # ------------------------------------------------------------------
    # 浓度广播（单元→粒子）
    # ------------------------------------------------------------------

    def _broadcast_to_particles(self, cell_conc: np.ndarray,
                                particle_ids: Optional[Iterable[int]] = None) -> None:
        """将化学单元浓度广播回单元内粒子（可按 id 限定范围）。

        【修复 b3/D3】cell_particles 里的键是稳定 particleId，
        _particle_solutions 的行号也是 particleId —— 两边天然对齐，
        不需要（也绝不能）再假设"第几行就是第几个粒子"。

        Args:
            cell_conc: (n_cells, n_comps) 更新后的单元浓度
            particle_ids: 只回写这些 id；None = 回写全部粒子。
                initialize() 用它把"背景平衡值"只补给尚未播种的粒子，
                不再覆盖用户点击时按 fluid_type 播种的酸/碱化学状态。
        """
        if self._particle_solutions is None or self.n_comps == 0:
            return
        ids = self._row_ids
        if ids is None or ids.size == 0:
            return
        n_rows = int(self._particle_solutions.shape[0])
        n_cells = self.chem_field.n_cells

        cells = self._particle_cell_ids[ids]
        valid = (ids >= 0) & (ids < n_rows) & (cells >= 0) & (cells < n_cells)
        skipped = int(np.count_nonzero((ids >= n_rows) | (ids < 0)))
        if particle_ids is not None:
            allowed = np.asarray(list(particle_ids), dtype=np.int64)
            valid &= np.isin(ids, allowed)

        if skipped:
            _chem_logger.error(
                "[_broadcast_to_particles] %d 个粒子的 id 超出化学数组行数 %d，"
                "反应结果没有回写到它们身上", skipped, n_rows)

        if not np.any(valid):
            _chem_logger.debug("[_broadcast_to_particles] 回写 0 个粒子")
            return

        vid = ids[valid]
        vcell = cells[valid]
        # 逐列散射：避免一次性物化 (N, n_comps) 的中间数组
        for c in range(self.n_comps):
            self._particle_solutions[vid, c] = cell_conc[vcell, c]
        self._particle_solution_ready[vid] = True

        _chem_logger.debug("[_broadcast_to_particles] 回写 %d 个粒子", int(vid.size))

    def _identify_inactive_cells(self, cell_conc: np.ndarray) -> np.ndarray:
        """
        识别不活跃的化学单元（复用_run_chemical_step中的逻辑）

        Args:
            cell_conc: (n_cells, n_comps) 单元浓度矩阵

        Returns:
            inactive_mask: (n_cells,) bool数组，True表示不活跃单元
        """
        # 【决策 D7】判据唯一来源是 _significant_cells_mask，这里只做取反。
        # 原来本函数自己又写了一遍"含粒子且次要组分非 0"，与化学步那份一起
        # 构成了"两处真相"；任何一处改动都会让另一处变成过期结论。
        return ~self._significant_cells_mask(cell_conc)
        
    # ------------------------------------------------------------------
    # 粒子化学状态访问
    # ------------------------------------------------------------------

    def get_particle_ph(self) -> Optional[np.ndarray]:
        """按稳定 particleId 返回每个活跃粒子的 pH；拿不到就返回 None。

        【修复 b6 / 决策 D4，并按探针 b7A 实测更正】原来这条路径是"编造"而不是
        "降级"：它走 `_calculate_ph_from_concentrations`，算的是
        -log10(元素 H 的总量)。H 总量按 D6 是 110.68 mol/L，于是界面画出来的
        "中性水 pH ≈ -2.04" 是个假数；而且它把 H 列当成 'H+'（组分名 vs 物种名）。
        该方法已删除，现在只返回 PHREEQC 真正产出的 SelectedOutput。

        实测更正（D:\\tmp_pg_verify\\impl\\b7a.log，独立子进程，exit 0）：
          GetSelectedOutputCount() == 1，GetSelectedOutputHeadings() == ['pH']，
          GetSelectedOutput() 返回 ndarray，形状 (单元数, 1)。
        当时写的"RunCells 后 pH 取值 2.0404 ~ 11.9493、无 NaN"是**不完整的**：
        那次探针映射了全部单元，所以看不到另一半真相。后续探针
        （D:\\tmp_pg_verify\\impl\\selout_probe_utf8.log，独立子进程，exit 0）
        只映射 3 个单元做 RunCells，结果 1000 行里 997 行恒等于 0.0 —— 未参与
        本步化学的单元，PHREEQC 给的是常量 0 而不是"没数"。所以本函数现在会
        按 _chem_mapped_mask 把这些行改成 NaN，见下面的 Returns。
        也就是说 pH 走的是 setup_default_chemical_system 里 RunString 注入的
        `SELECTED_OUTPUT 1 / -pH / END`，不需要改 phreeqc.dat，也不需要
        SetSelectedOutputOn —— 之前注释里写的"生产路径永远取不到 pH"是错的。

        Returns:
            ph_array: (n_active_particles,) float64。
                      **顺序契约**：第 k 个元素对应"引擎当前第 k 行"的粒子，
                      即 self._active_ids()[k]（= mesh_system.particle_ids[k]）。
                      不是按 particleId 升序，也不是按单元号，调用方不得再排序；
                      需要 id 时请与 _active_ids() 成对使用。
                      **取值契约**：NaN = 该粒子所在单元本步没有参与化学计算，
                      不等于 pH=0（决策 D4：宁可不给，不可给假数）。调用方若因
                      子存在 NaN 而整帧丢弃 pH，是显示层的取舍，不得改成"把 NaN
                      当 0 画"。
                      完全不可用时返回 None。
        """
        if self.rm is None or self._particle_solutions is None:
            return None

        ids = self._active_ids()
        if ids.size == 0:
            return None

        try:
            n_sel = int(self.rm.GetSelectedOutputCount())
        except Exception as e:
            _chem_logger.error("GetSelectedOutputCount 失败，pH 不可用: %r", e)
            return None

        if n_sel <= 0:
            self._warn_no_ph_once()
            return None

        try:
            headings = [str(h) for h in self.rm.GetSelectedOutputHeadings()]
        except Exception as e:
            _chem_logger.error("GetSelectedOutputHeadings 失败，pH 不可用: %r", e)
            return None

        if 'pH' not in headings:
            _chem_logger.error(
                "SelectedOutput 里没有 pH 列（现有列: %s）——"
                "需要在化学输入里加 SELECTED_OUTPUT 定义，"
                "而不是由程序猜一个 pH。", headings)
            return None
        ph_col = headings.index('pH')

        # 【列主序修复】GetSelectedOutput() 返回的是一维数组，长度 =
        # RowCount × ColumnCount，布局是"列在外层"：先 n_cells 个 pH、再
        # n_cells 个 pe …… 直接 reshape((-1, 1)) 会把 8 列 × 1000 行读成
        # 8000 行，随后"行数 != 单元总数"报错、pH 整条链路失效。
        # 统一走 _selected_output_matrix()（同一处 reshape + 同一处形状校验）。
        matrix, _heads = self._selected_output_matrix()
        if matrix is None:
            return None
        if ph_col >= matrix.shape[1]:
            _chem_logger.error("SelectedOutput 矩阵列数 %d <= pH 列号 %d",
                               matrix.shape[1], ph_col)
            return None
        selected_output = matrix

        # SelectedOutput 的行序约定 —— 已实测定死，不保留"两条都接受"的猜测分支。
        # 证据一（端到端 run9：真实 GUI 对象图、酸性流体、256 粒子、562 次采样，
        # D:\tmp_pg_verify\impl\e2e2\run9_acid_post_harden.txt）：
        #   行数恒 == 1000 == chem_field.n_cells，而同步"显著单元数"在 2~97 之间
        #   变化 —— CreateMappingSWIG 把非显著单元置 -1 **不会**改变行数。
        #   所以原先的 (b) 分支（行数==显著单元数）从来没成立过；更糟的是万一某步
        #   恰好 n_significant == n_cells，它会把整场 pH 张冠李戴且毫不报错。
        # 证据二（独立子进程探针，exit 0，D:\tmp_pg_verify\impl\selout_probe_utf8.log）：
        #   只映射 3 个单元跑 RunCells 之后，1000 行里被置 -1 的 997 行**全部恒等于
        #   0.0**；同样这些单元在 GetConcentrations() 里给的是 1e30（生产已在
        #   _run_chemical_step 里逐单元还原）。也就是说"行数对得上"并不等于"值可用"：
        #   整场取用等于把"这格本步没算"画成"pH=0 的强酸"，run9 里 GUI 收到的
        #   [0.000, 3.014] 就是它。
        # 处置（决策 D4：宁可不给，不可给假数）：只信上一次收敛的 RunCells 真正算过
        #   的行（_chem_mapped_mask），其余置 NaN。掩码为 None 说明本次运行还没跑过
        #   任何收敛的化学步，此时 1000 行全是 initialize_grid_distribution 的平衡值；
        #   决策 D8 之后启动布局只有背景溶液，那一批值实测恒为 6.997394（run17 探针），
        #   预铺时代的 2.0404/11.9493 已不存在，可以整体取用。
        n_rows = selected_output.shape[0]
        if n_rows != self.chem_field.n_cells:
            _chem_logger.error(
                "SelectedOutput 行数(%d) != 单元总数(%d)。端到端实测的约定是"
                "\"每个单元出一行、与 CreateMapping 的 -1 排除无关\"，现在这个数"
                "对不上，说明 PhreeqcRM 版本/输入定义发生了变化，pH 无法安全对回"
                "单元，本次不提供 pH。（决策 D4：禁止退回按显著单元数对齐的旧猜测。）",
                n_rows, self.chem_field.n_cells)
            return None

        ph_by_cell = selected_output[:, ph_col].copy()
        mask = self._chem_mapped_mask
        if mask is None:
            _chem_logger.debug(
                "SelectedOutput 行数实测=%d == 单元总数 %d；本次运行尚无收敛的 "
                "RunCells，全部行按初始化平衡值取用；n_sel=%d headings=%s",
                n_rows, self.chem_field.n_cells, n_sel, headings)
        elif mask.size != self.chem_field.n_cells:
            _chem_logger.error(
                "化学步参与掩码长度(%d) != 单元总数(%d)：无法判断 SelectedOutput 的"
                "哪些行是真算出来的，本次不提供 pH。（决策 D4）",
                mask.size, self.chem_field.n_cells)
            return None
        else:
            n_unmapped = int((~mask).sum())
            ph_by_cell[~mask] = np.nan
            _chem_logger.debug(
                "SelectedOutput 行数实测=%d == 单元总数 %d；其中第 %d 帧收敛的 "
                "RunCells 真正算过的单元=%d，其余 %d 行是 PHREEQC 给未映射单元的"
                "常量 0.0，已按 D4 置 NaN（不画成 pH=0）；n_sel=%d headings=%s",
                n_rows, self.chem_field.n_cells, self._chem_mapped_frame,
                int(mask.sum()), n_unmapped, n_sel, headings)

        # 粒子 -> 单元 -> pH（_particle_cell_ids 按 particleId 索引）
        # 【待办 3 / 返回顺序契约】ids 来自 _active_ids()，它按引擎行序取
        # mesh_system.particle_ids[:n] —— 第 k 个元素就是"引擎第 k 行"的粒子号。
        # 所以 ph_values[k] 天然对应引擎行 k，调用方（pH 着色）可以直接按行号用，
        # 不需要也不能再排一次序。z-sort 关闭时行序恒等于 id 序（D3' 前提锁死），
        # 两种情况下本函数的返回顺序都是"当前引擎行序"。
        cells = self._particle_cell_ids[ids] if self._particle_cell_ids is not None \
            else np.full(ids.shape, -1, dtype=np.int32)
        ph_values = np.full(ids.shape, np.nan, dtype=np.float64)
        ok = (cells >= 0) & (cells < self.chem_field.n_cells)
        ph_values[ok] = ph_by_cell[cells[ok]]

        n_missing = int(np.isnan(ph_values).sum())
        if n_missing:
            _chem_logger.debug("%d/%d 个粒子所在单元未参与化学计算，pH 记为 NaN",
                               n_missing, ids.size)

        # 返回顺序 == 当前引擎行序（见上），长度 == 活跃粒子数
        return ph_values

    def _warn_no_ph_once(self) -> None:
        if getattr(self, '_ph_missing_warned', False):
            return
        self._ph_missing_warned = True
        _chem_logger.error(
            "PHREEQC 本轮没有产出任何 SelectedOutput，pH 图层将显示为'无数据'。"
            "实测可用路径：phreeqc_config.setup_default_chemical_system 的 RunString "
            "里带了 `SELECTED_OUTPUT 1 / -pH / END`，独立探针下 "
            "GetSelectedOutputCount()==1（见 D:\\tmp_pg_verify\\impl\\b7a.log）。"
            "所以这里为 0 说明走的是没注入该定义的化学初始化分支，"
            "不是 pH 本身不可求。补法：在自定义化学输入里加 selected_output 定义，"
            "不要改 phreeqc.dat 的化学内容。")

    def get_cell_concentrations(self) -> np.ndarray:
        """
        获取当前化学单元浓度矩阵（聚合但未执行化学步）。

        Returns:
            cell_conc: (n_cells, n_comps) float64
        """
        return self._aggregate_cell_concentrations()

    # 溶质组分：H/O 是水本身的元素总量（110.68 / 55.35 mol/L），
    # 把它们画进"浓度分布"只会得到一整片饱和色，看不出任何反应。
    # 真正的溶质是电荷载体 Cl/Na 这类组分。Fe 是氧化还原示例的主角。
    _SOLUTE_COMPONENT_NAMES = ('Cl', 'Na', 'S', 'C', 'Fe', 'Ca', 'Mg', 'K', 'N')

    def get_solute_component_index(self) -> int:
        """返回"最值得画"的溶质组分列号；没有溶质时返回 0。

        H/O 不是溶质，所以优先在 _SOLUTE_COMPONENT_NAMES 里挑；
        挑了也没有任何非零值时，说明当前只有纯水，返回 -1 让调用方
        画"无溶质"而不是画一片假热区。
        """
        if not self.comp_names:
            return -1
        silent = {'H', 'O', 'Charge'}
        for name in self._SOLUTE_COMPONENT_NAMES:
            if name in self.comp_names:
                return self.comp_names.index(name)
        for idx, name in enumerate(self.comp_names):
            if name not in silent:
                return idx
        return -1

    def get_2d_temperature(self) -> np.ndarray:
        """温度场沿 Y 取"柱内最高温度"，返回 (iz, ix) °C。

        浓度按柱积分（总量有意义）、pH 取最偏离中性的值；温度两样都不对：
        一根水柱里 1 cm³ 的 300 °C 热点被同柱 10 cm³ 的 25 °C 水平均下来就
        看不见火了。取柱内最大值才能把火头/加热区的位置显示出来。
        """
        n = int(self.chem_field.n_chem_cells_per_dim)
        temps = np.asarray(self.thermal.cell_temp, dtype=np.float64)
        if temps.size != n * n * n:
            # 温度场和化学场不同网格（域刚被容器对齐过），本帧画不了
            return np.full((n, n), np.nan, dtype=np.float64)
        return temps.reshape((n, n, n)).max(axis=1)

    def get_2d_field(self, kind: str = "solute",
                     amount: bool = False) -> Optional[np.ndarray]:
        """把 3D 化学网格在 Y 方向积分（求和）成 2D 场，供分布图直接显示。

        为什么是"沿 Y 求和"：如果把 1000 个单元按线性索引抽稀成 50x50，
        X 轴会变成"x + y*10 + z*100"的大杂烩，同一个像素上叠着不同高度、
        不同深度的单元，看起来就是一团不像分布的噪点。
        沿 Y 求和后 X/Z 平面才是真正的空间分布：某个 (x,z) 位置有多少溶质，
        就是该竖直柱子里所有单元的溶质总量。

        Args:
            kind: 'solute' = 溶质浓度柱积分；'ph' = 该柱子的 pH 极值；
                  'temperature' = 该柱子的最高温度（°C，见 get_2d_temperature）；
                  也可以是组分名（'C' / 'Fe' …）或 SelectedOutput 里的物种名
                  （'Fe+2' / 'HCO3-' …），后两者都按柱积分显示。
                  pH 的极性必须按"最偏离中性"取（酸取最小、碱取最大），
                  否则一杯 pH 3 的酸被柱子里中性单元平均一下就变成 pH 6。
            amount: True 时把 mol/kgw 乘以单元水质量，显示 X-Z 柱内总摩尔数；
                    pH 不支持物质量，调用方应保持 amount=False。

        Returns:
            field2d: (n_dim, n_dim) float64，行 = iz、列 = ix；无数据时返回 None。
        """
        if kind == "temperature":
            # 温度场不依赖化学（没跑化学步也有温度），必须在组分检查之前返回
            return self.get_2d_temperature()
        if self.n_comps == 0 or not self.comp_names:
            return None

        cell_conc = self._aggregate_cell_concentrations()
        n_cells = self.chem_field.n_cells
        if cell_conc.shape[0] != n_cells:
            return None
        n_dim = self.chem_field.n_chem_cells_per_dim
        water_grid = None
        if amount:
            if kind == "ph":
                return None
            water_by_cell = self._cell_water_mass_map()
            if water_by_cell is None:
                return None
            water_grid = water_by_cell.reshape((n_dim, n_dim, n_dim))
            occupied_grid = (self.chem_field.cell_counts > 0).reshape(
                (n_dim, n_dim, n_dim))
            if np.any(occupied_grid & ~np.isfinite(water_grid)):
                return None
            water_grid = np.where(occupied_grid, water_grid, 0.0)

        if kind == "ph":
            ph_flat = self._cell_ph_map()
            if ph_flat is None:
                return None
            # 线性索引 ix + iy*n + iz*n^2 对应reshape后的 (iz, iy, ix)
            grid = ph_flat.reshape((n_dim, n_dim, n_dim))
            empty_col = np.all(~np.isfinite(grid), axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 整柱 NaN 是正常状态
                acid = np.nanmin(grid, axis=1)
                base = np.nanmax(grid, axis=1)
            field2d = np.where(np.abs(acid - 7.0) >= np.abs(base - 7.0), acid, base)
            field2d[empty_col] = np.nan  # 整个竖直柱都没数据
            return field2d  # (iz, ix)

        # 指定组分名：直接取该元素总量的柱积分（例如 'Fe' = 溶解态总铁）
        if kind in self.comp_names:
            idx = self.comp_names.index(kind)
            grid = cell_conc[:, idx].reshape((n_dim, n_dim, n_dim))
            if water_grid is not None:
                grid = grid * water_grid
            return grid.sum(axis=1)

        # 指定物种名：取 SelectedOutput 的 -molalities 列（例如 'Fe+2'）
        species_flat = self._cell_species_map(kind)
        if species_flat is not None:
            grid = species_flat.reshape((n_dim, n_dim, n_dim))
            if water_grid is not None:
                grid = grid * water_grid
            # 未参与本步化学的单元是 NaN，按 0 计，避免整柱因一格没数据变 NaN
            return np.nansum(grid, axis=1)

        idx = self.get_solute_component_index()
        if idx < 0:
            return None
        grid = cell_conc[:, idx].reshape((n_dim, n_dim, n_dim))
        if water_grid is not None:
            grid = grid * water_grid
        # 沿 Y（轴 1）求和 => (iz, ix)：正好是"俯视 X-Z 平面"的显示方向
        return grid.sum(axis=1)

    def _selected_output_matrix(self):
        """返回 ((n_cells, n_cols) 矩阵, headings)；不可用时 (None, None)。

        实测（_probe_chem_species10）：GetSelectedOutput() 返回的是**列主序**
        一维数组 —— 先是 n_cells 个 pH、再是 n_cells 个 pe …… 长度 =
        n_cells × n_cols。原来 _cell_ph_map 把它 reshape 成 (N,1) 再取
        [:n_cells, 0]，只因 pH 恰好是第 0 列才碰巧正确。加入 -pe / -molalities
        之后必须按行列数还原，否则取到的会是错列。
        """
        if self.rm is None:
            return None, None
        try:
            if int(self.rm.GetSelectedOutputCount()) <= 0:
                return None, None
            headings = [str(h) for h in self.rm.GetSelectedOutputHeadings()]
            raw = np.asarray(self.rm.GetSelectedOutput(), dtype=np.float64)
        except Exception as e:
            _chem_logger.error("读取 SelectedOutput 失败: %r", e)
            return None, None

        n_cells = self.chem_field.n_cells
        n_h = len(headings)

        # 形状一：二维数组（部分封装版本直接返回 (rows, cols)）。
        # 只要第一维就是单元数，就是行主序矩阵，直接用。
        if raw.ndim == 2:
            if raw.shape[0] == n_cells and raw.shape[1] == n_h:
                return raw, headings
            if raw.shape[1] == n_cells and raw.shape[0] == n_h:
                return raw.T, headings
            _chem_logger.error(
                "SelectedOutput 二维形状 %s 与化学网格(%d 单元, %d 列)不符；"
                "本帧按无数据处理（决策 D4）", raw.shape, n_cells, n_h)
            return None, None

        # 形状二（实测 PhreeqcRM 0.0.17）：列主序一维数组，
        # 长度 = RowCount × ColumnCount。行列数必须来自 API。
        try:
            n_rows = int(self.rm.GetSelectedOutputRowCount())
            n_cols = int(self.rm.GetSelectedOutputColumnCount())
        except Exception as e:
            _chem_logger.error("读取 SelectedOutput 行列数失败: %r", e)
            return None, None
        if n_rows != n_cells or n_cols != n_h:
            _chem_logger.error(
                "SelectedOutput 形状不符: rows=%d cols=%d headings=%d，"
                "化学网格=%d 单元；本帧按无数据处理（决策 D4）",
                n_rows, n_cols, n_h, n_cells)
            return None, None
        if raw.size != n_rows * n_cols:
            _chem_logger.error(
                "SelectedOutput 长度 %d != %d×%d", raw.size, n_rows, n_cols)
            return None, None
        return raw.reshape((n_cols, n_rows)).T, headings

    def _update_water_activity(self) -> None:
        """从 SelectedOutput 的 aH2O 列更新逐单元水活度。

        数据来源是 phreeqc_config 里 USER_PUNCH 的 `PUNCH ACT("H2O")`。
        未参与本步化学的单元（SelectedOutput 恒 0）保持上一次的值；
        缺列时只警告一次并继续按纯水（a_w=1）处理，不阻断仿真。
        """
        matrix, headings = self._selected_output_matrix()
        if matrix is None or not headings:
            return
        try:
            col = headings.index("aH2O")
        except ValueError:
            if not self._warned_missing_a_h2o:
                self._warned_missing_a_h2o = True
                _chem_logger.warning(
                    "SelectedOutput 缺少 aH2O 列，沸点升高暂按纯水处理")
            return
        vals = np.array(matrix[:, col], dtype=np.float64, copy=True)
        good = np.isfinite(vals) & (vals > 0.0) & (vals <= 1.0001)
        mask = self._chem_mapped_mask
        if mask is not None and mask.shape[0] == vals.size:
            good &= mask
        if np.any(good):
            self._water_activity_by_cell[good] = np.clip(
                vals[good], 0.01, 1.0)

    def _cell_ph_map(self) -> Optional[np.ndarray]:
        """(n_cells,) 的单元 pH 场；未参与本步化学的单元是 NaN。

        直接复用 get_particle_ph 的同一份 SelectedOutput + 掩码逻辑，
        但按"单元"口径返回，而不是按粒子重排——分布图要的是场，不是粒子。
        """
        matrix, headings = self._selected_output_matrix()
        if matrix is None or 'pH' not in headings:
            return None
        ph = np.array(matrix[:, headings.index('pH')], dtype=np.float64, copy=True)
        mask = self._chem_mapped_mask
        if mask is not None and mask.shape[0] == ph.size:
            ph[~mask] = np.nan
        else:
            ph[~(ph > 0.0)] = np.nan
        ph[np.isinf(ph)] = np.nan
        return ph

    def _cell_species_map(self, species_name: str) -> Optional[np.ndarray]:
        """(n_cells,) 的指定物种 molality 场；列名形如 m_Fe+2(mol/kgw)。"""
        matrix, headings = self._selected_output_matrix()
        if matrix is None:
            return None
        prefix = "m_" + str(species_name) + "("
        col = next((i for i, h in enumerate(headings) if h.startswith(prefix)), None)
        if col is None:
            _chem_logger.debug(
                "SelectedOutput 里没有物种 %r（现有列: %s）", species_name, headings)
            return None
        vals = np.array(matrix[:, col], dtype=np.float64, copy=True)
        mask = self._chem_mapped_mask
        if mask is not None and mask.shape[0] == vals.size:
            vals[~mask] = np.nan
        vals[np.isinf(vals)] = np.nan
        return vals

    def _cell_water_mass_map(self) -> Optional[np.ndarray]:
        """(n_cells,) 单元水质量 kg；未参与本步化学的单元记为 NaN。"""
        matrix, headings = self._selected_output_matrix()
        if matrix is None or "mass_H2O" not in headings:
            return None
        vals = np.array(matrix[:, headings.index("mass_H2O")],
                        dtype=np.float64, copy=True)
        mask = self._chem_mapped_mask
        if mask is not None and mask.shape[0] == vals.size:
            vals[~mask] = np.nan
        vals[~np.isfinite(vals) | (vals < 0.0)] = np.nan
        return vals

    def get_available_species(self) -> List[str]:
        """返回当前 SelectedOutput 实际注册、可用于分布和着色的物种。"""
        _matrix, headings = self._selected_output_matrix()
        return selected_output_species(headings) if headings else []

    def get_particle_field(self, kind: str = "ph") -> Optional[np.ndarray]:
        """返回当前引擎行序的粒子标量场，用于 pH 或组分/基团浓度着色。"""
        if kind == "ph":
            return self.get_particle_ph()
        if self._particle_solutions is None or self.n_comps == 0:
            return None

        ids = self._active_ids()
        if ids.size == 0:
            return None
        if kind in self.comp_names:
            col = self.comp_names.index(kind)
            return np.array(self._particle_solutions[ids, col],
                            dtype=np.float64, copy=True)

        by_cell = self._cell_species_map(kind)
        if by_cell is None:
            return None
        cells = (self._particle_cell_ids[ids]
                 if self._particle_cell_ids is not None
                 else np.full(ids.shape, -1, dtype=np.int32))
        values = np.full(ids.shape, np.nan, dtype=np.float64)
        valid = (cells >= 0) & (cells < self.chem_field.n_cells)
        values[valid] = by_cell[cells[valid]]
        values[np.isinf(values)] = np.nan
        return values

    def get_beaker_inventory(self) -> Dict:
        """汇总当前烧杯内的水、溶解组分/物种、固相与气相库存。

        水相浓度当前为 mol/kgw，必须乘以 SelectedOutput 的单元水质量才能
        得到整杯摩尔数；只统计有粒子的化学单元，排除预置的背景化学场。
        """
        n_cells = self.chem_field.n_cells
        occupied = self.chem_field.cell_counts > 0
        water = self._cell_water_mass_map()
        if water is None:
            raise RuntimeError(
                "SelectedOutput 缺少 mass_H2O，无法把 mol/kgw 换算为整杯摩尔数")
        if water.shape[0] != n_cells:
            raise RuntimeError(
                f"水质量场长度 {water.shape[0]} != 化学单元数 {n_cells}")
        valid = occupied & np.isfinite(water)
        if np.any(occupied & ~np.isfinite(water)):
            raise RuntimeError("有粒子的化学单元缺少有效水质量，拒绝提交不完整库存")

        cell_conc = self._aggregate_cell_concentrations()
        component_totals = np.sum(
            cell_conc[valid] * water[valid, None], axis=0, dtype=np.float64)
        aqueous_components = {
            name: float(value)
            for name, value in zip(self.comp_names, component_totals)
            if name not in {"H", "O", "Charge"} and float(value) > 0.0
        }

        matrix, headings = self._selected_output_matrix()
        aqueous_species: Dict[str, float] = {}
        if matrix is not None and headings:
            mask = self._chem_mapped_mask
            for species in selected_output_species(headings):
                col = next(i for i, heading in enumerate(headings)
                           if heading.startswith(f"m_{species}("))
                vals = np.array(matrix[:, col], dtype=np.float64, copy=True)
                if mask is not None and mask.shape[0] == vals.size:
                    vals[~mask] = np.nan
                species_valid = valid & np.isfinite(vals) & (vals >= 0.0)
                total = float(np.sum(vals[species_valid] * water[species_valid],
                                     dtype=np.float64))
                if total > 0.0:
                    aqueous_species[species] = total

        solids: Dict[str, float] = {}
        gases: Dict[str, float] = {}
        for inventory in self._solid_phase_moles:
            for name, moles in inventory.items():
                solids[name] = solids.get(name, 0.0) + float(moles)
        # 分解残渣也是固相库存的一部分（只是不参与溶解平衡）。
        for inventory in self._residue_moles:
            for name, moles in inventory.items():
                solids[name] = solids.get(name, 0.0) + float(moles)
        for inventory in self._gas_comp_moles:
            for name, moles in inventory.items():
                gases[name] = gases.get(name, 0.0) + float(moles)

        # 密封容器的顶空也是整杯物质的一部分：初始空气 + 逸入的不可凝
        # 气体 + 水蒸气。只统计单元气泡会漏掉这部分（用户看到的"总量"
        # 就少了顶空空气和燃烧产物）。开口容器气体直接逸出，不记账。
        headspace: Dict[str, float] = {}
        if not self.vessel.is_open:
            for name, moles in self.vessel.gas_composition().items():
                value = float(moles)
                if value > 0.0:
                    headspace[f"{name}(g)"] = value
            vapor = float(self.vessel.vapor_moles_total)
            if vapor > 0.0:
                headspace["H2O(g)"] = vapor

        return {
            "particle_count": int(self.chem_field.cell_counts.sum()),
            "occupied_cells": int(occupied.sum()),
            "water_mass_kg": float(np.sum(water[valid], dtype=np.float64)),
            "aqueous_components": aqueous_components,
            "aqueous_species": aqueous_species,
            "solid": solids,
            "gas": gases,
            "headspace": headspace,
            "solid_total_mol": float(sum(solids.values(), 0.0)),
            "headspace_total_mol": float(sum(headspace.values(), 0.0)),
            "gas_total_mol": float(sum(gases.values(), 0.0)
                                   + sum(headspace.values(), 0.0)),
        }


    def force_update_mapping(self) -> None:
        """
        强制重新更新粒子映射（用于调试和故障排除）
        """
        _chem_logger.info("强制更新粒子映射...")
        self._update_particle_mapping()
        total_assigned_particles = int(self.chem_field.cell_counts.sum())
        _chem_logger.info(f"强制更新完成: 分配了 {total_assigned_particles} 个粒子到化学单元")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def step(self) -> Dict:
        """
        执行一帧耦合仿真。

        Returns:
            stats: 帧统计字典，包含：
                - frame: 帧号
                - chemical_step: 本帧是否执行了化学步
                - chem_time: 化学时间累计（秒，仅化学步帧）
                - n_particles: 当前活跃粒子数
        """
        _chem_logger = logging.getLogger("chemical_warnings")
        global last_data
        self.frame_count += 1
        self._frame_observations.clear()
        stats: Dict = {
            "frame": self.frame_count,
            "chemical_step": False,
            "n_particles": 0,
            "chem_time": 0.0,
            "temperature_max_c": float(self.thermal.cell_temp.max()),
            "temperature_mean_c": float(self.thermal.cell_temp.mean()),
            "evaporated_kg": float(self.thermal.evaporated_kg.sum()),
            "boiling_cells": 0,
            "temperature_limited": False,
            "vapor_moles": 0.0,
            "vessel_pressure_bar": float(self.headspace_pressure_bar),
            "vessel_peak_pressure_bar": float(self.vessel.peak_pressure_bar),
            "vessel_mode": "open" if self.vessel.is_open else "closed",
            "vessel_limit_bar": (
                None if self.vessel.is_open
                else float(self.vessel.pressure_limit_bar)),
            "combustion_enabled": bool(self.combustion.enabled),
            "combustion_burned_mol": 0.0,
            "pyrolysis_burned_mol": 0.0,
            "combustion_heat_w": 0.0,
            "combustion_active_cells": 0,
            "o2_consumed_mol": 0.0,
            "deflagration": False,
            "deflagration_reason": None,
            "decomposition_mol": 0.0,
            "decomposition_cells": 0,
            "h2o2_decomposed_mol": 0.0,
            "exsolved_gas_mol": 0.0,
            "volatilized_mol": 0.0,
            "sublimed_mol": 0.0,
            "phase_heat_w": 0.0,
            # 本帧现象 [(key, 文案), ...]：化学层判断，GUI 只渲染。
            "observations": (),
            "fire_enabled": bool(self.fire.enabled and self.combustion.enabled),
            "burning_particles": 0,
            "burning_cells": 0,
            "newly_ignited_particles": 0,
            "newly_ignited_cells": 0,
            "extinguished_particles": 0,
            "extinguished_cells": 0,
            "oxygen_starved": False,
            "experiment_failed": self.failure_reason is not None,
            "failure_reason": self.failure_reason,
        }
        if self.failure_reason is not None:
            # 容器已经爆裂：不再推进物理/化学，只把失败状态持续报给 GUI。
            return stats
        
        # ── 物理步（每帧执行）──
        nominal_dt = float(CONFIG.DEFAULT_TIME_STEP)
        physics_dt = nominal_dt
        if self.mesh_system is not None:
            try:
                self.mesh_system.step_simulation()
                # 实际步长会被 CFL 截小（见 _cfl_time_step），化学时钟必须
                # 用真正走过的 dt，而不是名义值，否则又会出现时差。
                # _cfl_time_step 只会取 min(名义值, CFL 上限)，因此合理范围是
                # (0, 名义值]；越界说明读到了替身/失效字段，退回名义值。
                raw_dt = float(self.mesh_system.solver.dt[None])
                if np.isfinite(raw_dt) and 0.0 < raw_dt <= nominal_dt:
                    physics_dt = raw_dt
            except Exception as e:
                _chem_logger.error(f"物理步执行失败: {e}")
        if self.chem_real_time:
            self._physics_time_since_chem += max(physics_dt, 0.0)

        # ── 更新粒子→单元映射 ──
        # 【修复 b3/D3】不再用"粒子数量增量"识别新粒子：那假设了行号==粒子号。
        # 每帧重新取一次稳定 id，再按 _particle_solution_ready 掩码兜住漏播种的粒子。
        self._update_particle_mapping()
        self._initialize_new_particles()

        # ── 温度场 / 燃烧（跟随物理时间，每帧推进）──
        # 放在映射之后：粒子移动改变了单元水量，热容必须用新水量。
        # 燃烧先于温度场：本帧放热作为 heat_source_w 注入，同帧生效。
        try:
            # 固相热分解先于燃烧：分解可能放出可燃/助燃气体，本帧就能参与。
            stats.update(self._step_decompositions(physics_dt))
            # 气体输运在燃烧之前：分解刚放出的氧要先摊到邻近单元，
            # 燃烧才拿得到"本格实际能用的氧"。
            stats.update(self._step_gas_transport(physics_dt))
            # 气-气化合紧跟输运：扩散刚把两种气体送进同一格，这一帧就要化合
            # （白烟、H2 在 Cl2 里燃烧都是"到了一起就反应"，没有等待期）。
            stats.update(self._step_gas_combinations(physics_dt))
            # 火焰层先于燃烧：它算出的 burning_keys 决定"哪些单元的燃料
            # 已经被火头烧到、无视温度直接烧"。
            stats.update(self._step_fire(physics_dt))
            stats.update(self._step_combustion(physics_dt))
            heat_source_w = (
                np.asarray(self._combustion_heat_w, dtype=np.float64)
                + self._oxidizer_heat_w
                + self._decomposition_heat_w
                + self._h2o2_heat_w
                + self._gas_combination_heat_w
                + self._sublimation_heat_w)
            stats.update(self._step_thermal(
                physics_dt, heat_source_w=heat_source_w))
            stats["phase_heat_w"] = float(np.sum(
                self._decomposition_heat_w + self._h2o2_heat_w
                + self._sublimation_heat_w))
            self._push_particle_temperatures()
        except Exception as e:
            _chem_logger.error(f"温度场/燃烧/分解推进失败 (Frame {self.frame_count}): {e}")

        # 记录活跃粒子数（口径唯一：就是本帧的稳定 id 集合）
        ids = self._row_ids if self._row_ids is not None else np.zeros(0, dtype=np.int64)
        n_active = int(ids.size)
        stats["n_particles"] = n_active

        # 一致性检查：物理层每个活跃粒子都必须有一行"已播种"的化学状态
        if n_active > 0:
            if self._particle_solution_ready is None or \
                    not bool(self._particle_solution_ready[ids].all()):
                raise RuntimeError(
                    f"Frame {self.frame_count}: 有活跃粒子没有已播种的化学行，"
                    "化学结果将不完整（决策 D4：不做静默补零）")

        # 调试信息
        _chem_logger.debug(f"Frame {self.frame_count}: 活跃粒子数 = {n_active}")

        # 【修复 b4】删掉"每帧抽查前 3 行，发现零浓度就把前 n 行全刷成默认值"的
        # 所谓紧急修复。它有两重罪：一是抽查行号（行≠粒子，抽查结果本身就不代表
        # 任何具体粒子），二是整片覆盖会把已经算过反应的老粒子打回初始水。
        # 现在由 _initialize_new_particles() 精确兜底"未播种的那几个 id"，
        # 播种缺失会打 warning，而不是被静默改写。

        # ── 化学步（每 chem_step_ratio 帧执行）──
        if self.frame_count % self.chem_step_ratio == 0 and self.rm is not None:
            try:
                _chem_logger.debug(f"Frame {self.frame_count}: 开始执行化学步")
                
                # 1. 聚合单元浓度（体积加权平均）
                cell_conc = self._aggregate_cell_concentrations()
                
                # 详细调试信息
                # 【收尾 1 的同一条诚实原则延伸 —— 领队 seq 26 未点名，主动报备】
                # 老代码 "有效化学单元数 = ~(整行都是 -1)" 是 -1 占位符时代的遗产：
                # _aggregate_cell_concentrations 早就改成用 0.0 作背景浓度
                # （见 :660 的 background_conc），-1 再也不会出现，于是这句
                # **每个化学帧都报 1000/1000**，读日志的人会以为"全场都在算化学"。
                # 实际参与反应的单元远小于 1000（本轮实测：run22 728 个粒子时
                # 每帧 18~130 个；run19 256 个粒子时 2~97 个，1000 单元），
                # 也就是说
                # 决策 D7"只退化到含粒子单元、不每帧算满 1000 单元"这条约束本身
                # 是成立的，但旧日志把它表达成了反面的样子。
                # 这是和"化学步执行完成"同一类的假成功信号，故一并改成直接引用
                # D7 的唯一判据 _significant_cells_mask。只改日志，不改任何算法。
                if cell_conc.size > 0:
                    _sig = self._significant_cells_mask(cell_conc)
                    n_sig = int(np.sum(_sig))
                    _chem_logger.info(
                        f"Frame {self.frame_count}: 本步下发反应的化学单元: "
                        f"{n_sig}/{self.chem_field.n_cells}"
                        f"（决策 D7 判据 = 含粒子且有组成）")
                    _chem_logger.debug(
                        f"聚合浓度统计: min={np.min(cell_conc):.2e}, "
                        f"max={np.max(cell_conc):.2e}, "
                        f"mean={np.mean(cell_conc):.2e}")
                
                # 2. 调用 PHREEQCRM.RunCells()
                # 自动模式在这最后一刻才取时间：上面聚合浓度可能花掉上百毫秒，
                # 那也算"距上次化学步的真实间隔"，必须计入化学时间。
                self._arm_real_time_chem_step()
                new_conc = self._run_chemical_step(cell_conc, self.chem_dt)
                # 【收尾 1 —— 领队 seq 26 二.1】_run_chemical_step 有多条提前
                # return 的路径（rm=None / 本步无可算单元 / CreateMappingSWIG 失败 /
                # RunCells 不收敛 / 返回长度不匹配）。原代码不区分，一律把
                # stats["chemical_step"] 置 True 并打印"化学步执行完成"——
                # run11 实测 502 帧全部"跳过化学计算"却帧帧报"执行完成"，
                # 日志在说谎。现在照实际执行结果说话。
                if not self._chem_step_executed:
                    _chem_logger.debug(
                        f"Frame {self.frame_count}: 化学步**未执行**"
                        "（本帧没有任何一次收敛的 RunCells，原因见上面的逐条日志）")
                    stats["chem_time"] = float(self.accumulated_chem_dt)
                else:
                    # 3. 广播回单元内所有粒子
                    self._broadcast_to_particles(new_conc)

                    # 4. 累计化学时间步；物理时间累加器只在化学步成功后才清零，
                    # 失败期间走过的物理时间会并入下一次化学步。
                    self.accumulated_chem_dt += self.chem_dt
                    self.chem_field.reaction_dt += self.chem_dt
                    self._physics_time_since_chem = 0.0
                    stats["chem_dt_used"] = float(self.chem_dt)

                    # 【收尾 3 —— 领队 seq 26 二.3】原来这里为了一条 debug 日志
                    # 额外调用 get_particle_ph()：它要遍历全部粒子、查 SelectedOutput
                    # 掩码、按 id 重排，每个化学帧纯浪费一次。
                    # pH 的真实消费方是 GUI worker（coupled_chemistry_physics_gui.py
                    # :482，每帧都要发给渲染器），那一处保留；这里删除。

                    stats["chemical_step"] = True
                    stats["chem_time"] = float(self.accumulated_chem_dt)  # 转换为Python float类型
                    # 相变统计只在真正跑过化学步的帧上报；phase_heat_w
                    # 已经由热学段按实际放热数组给出，不重复叠加。
                    for key in ("h2o2_decomposed_mol", "exsolved_gas_mol",
                                "volatilized_mol", "sublimed_mol"):
                        stats[key] = float(
                            self._last_phase_transition_stats.get(key, 0.0))

                    _chem_logger.info(f"Frame {self.frame_count}: 化学步执行完成")
                    if self.conservation_audit_enabled:
                        self._run_conservation_audit(stats)
                
            except Exception as e:
                _chem_logger.error(f"化学步执行失败 (Frame {self.frame_count}): {e}")
                import traceback
                _chem_logger.error(traceback.format_exc())
        else:
            _chem_logger.debug(f"Frame {self.frame_count}: 不执行化学步")
            # 即使不执行化学步，也要保持累计的化学时间
            stats["chem_time"] = float(self.accumulated_chem_dt)  # 转换为Python float类型
            # # 直接获取初始浓度值作为浓度（注意：PHREEQCRM返回component-major布局）
            # concentrations = np.array(self.rm.GetConcentrations(), dtype=np.float64)
            # print(f"原始浓度形状: {concentrations.shape}")
            # print(f"目标形状: ({self.chem_field.n_cells}, {self.n_comps})")
            #
            # # PHREEQCRM返回的是component-major布局：[comp0_cell0, comp0_cell1, ..., comp1_cell0, comp1_cell1, ...]
            # # 需要reshape为(n_comps, n_cells)然后转置得到(n_cells, n_comps)
            # cell_conc = concentrations.reshape((self.n_comps, self.chem_field.n_cells)).T
            # print(f"重塑后形状: {cell_conc.shape}")
            #
            # self._broadcast_to_particles(cell_conc)

        # 现象文案在这一刻才发布：化学段（升华/显色/气体化合）只往
        # _frame_observations 里写，无论走哪条分支都只发布一次。
        stats["observations"] = tuple(self._frame_observations.items())
        return stats

    def run(self, n_frames: int) -> List[Dict]:
        """
        运行 n_frames 帧耦合仿真。

        Args:
            n_frames: 仿真帧数

        Returns:
            history: 每帧统计信息列表
        """
        history = []
        # self.rm.SetComponentH2O(False)
        for _ in range(n_frames):
            stats = self.step()
            history.append(stats)
        return history