"""`SimulationWorker`：跑在仿真线程上的物理/化学步进循环。

原来它和主窗口同居在 `coupled_chemistry_physics_gui.py` 里（302-2535 行）。这次
搬出来是**移动 + 换依赖来源**两件事，别的都没动：

* 移动：66 个方法、13 个信号、全部常量与实现原样搬过去。
* 换依赖来源：以前它揣着整个主窗口（19 处 `main_window.` 引用，17 处只要
  `mesh_system`、2 处只要 `rm`），现在这两样在构造期注入（见 `__init__`）。

留在主窗口那边的是装配：信号连接表（`setup_simulation_thread`）、以及"界面才是
配置真源"的那批补发。worker 不反向依赖 GUI，也不再看 `main_window`。
"""

import logging
import math
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np

from PySide6.QtCore import QObject, QTimer, Signal, Slot

import combustion
import fire
import substances

from gui.deps import (
    CHEM_STEP_RATIO, CONFIG, COUPLED_SIM_AVAILABLE, CoupledSimulation,
    DEFAULT_CHEM_DT, FLUID_TYPE_NAMES, GAS_MOLAR_VOLUME_L, VESSEL_PRESETS,
    WATER_COMPOSITIONS, liquid_molarity_bounds)

# 注意：日志名会带上本模块名，主文件里那些 "coupled_chemistry_physics_gui.xxx"
# 的日志前缀因此变成 "gui.simulation_worker.xxx"——只有前缀变了，内容没变。
logger = logging.getLogger(__name__)

class SimulationWorker(QObject):
    """仿真工作线程 - 修复版：异步非阻塞执行"""
    
    # 信号定义
    simulation_updated = Signal(dict)  # 发送仿真状态
    concentration_updated = Signal(np.ndarray)  # 发送浓度数据
    field_metadata_updated = Signal(str, bool)  # 实际指标、是否物质量
    ph_data_updated = Signal(np.ndarray)  # 保留 pH 信号契约
    particle_field_updated = Signal(str, np.ndarray)  # 指标名与粒子着色标量场
    particle_flame_updated = Signal(np.ndarray, np.ndarray)  # 火焰颜色与在烧掩码
    inventory_updated = Signal(dict)  # 整杯物料库存
    error_occurred = Signal(str)  # 发送错误信息
    experiment_failed = Signal(str)  # 实验失败原因（容器碎裂/爆燃）
    simulation_initialized = Signal(bool)  # 仿真初始化完成信号
    particles_updated = Signal(np.ndarray)  # 粒子数据更新信号
    static_solids_updated = Signal(np.ndarray, np.ndarray, np.ndarray,
                                   np.ndarray)  # 固体位置/半径/火焰色/在烧掩码
    gas_bubbles_updated = Signal(np.ndarray, np.ndarray)  # 气泡位置与半径
    status_message = Signal(str)  # worker 线程 -> 主线程状态栏（跨线程只能走信号）
    # 重置完成 ack。主线程只有在收到它之后才允许把界面归零：重置前已经排队的
    # particles_updated/simulation_updated 会按 FIFO 先于本信号投递，提前归零
    # 会被那些旧帧再刷回上一个数字。
    reset_completed = Signal(bool, str)

    # 设备/演示设置的 worker 镜像字段名（重置时整批恢复默认）。
    # `liquid_molarity` 不在其中：它的默认是"字典里没这一号"（= 用
    # phreeqc_config 里该液体的默认浓度），回填数字不等于恢复默认。
    SETTING_FIELDS = (
        "speed_factor", "physics_substeps", "kinetics_time_scale",
        "chem_step_ratio", "chem_dt", "chem_real_time",
        "solid_grain_radius_m", "heater_power_w", "heater_region_fraction",
        "heater_enabled", "vessel_mode", "vessel_preset",
        "combustion_enabled", "ignition_threshold_c", "fire_enabled",
        "fire_spread_mm_s", "fire_reach_mm", "fire_spark_mm",
        "field_kind", "field_amount", "particle_field", "particle_log_scale",
    )
    
    def __init__(self, mesh_system=None, rm_provider=None):
        """物理后端和化学 RM 都在构造期注入，worker 不再回头抓主窗口。

        以前这里揣着整个主窗口：19 处对它取属性的引用里有 17 处只是在绕路要
        `mesh_system`，另外两处要 `rm`。绕这一圈的代价是 worker 没法脱离主窗口单独
        构造（单测只能塞一个 `SimpleNamespace(mesh_system=...)` 的假主窗口），而且
        "worker 到底需要主窗口的什么"在代码里读不出来。

        `rm_provider` 是"现在能把 PhreeqcRM 给我吗"的可调用对象，不是 rm 本身：
        rm 的命周期归主窗口的化学初始化管，worker 构造那一刻它可能还不存在，每次用
        都得重新问一次——以前每次 `getattr(窗口, 'rm', None)` 就是这个语义，换成存
        对象会缓存出一个过期的 None。
        """
        super().__init__()
        self.mesh_system = mesh_system
        self._rm_provider = rm_provider
        self.is_running = False
        self.is_paused = False
        self.coupled_sim = None
        self.speed_factor = 1.0
        self.frame_delay = 0.016  # 基础帧延迟(16ms ≈ 60FPS)
        # 每个 UI 帧跑几次物理步。名义 dt=1.581 ms（还要被 CFL 截小），
        # 60FPS 时 1 子步 ≈ 0.095× 实时、3 子步 ≈ 0.285× 实时；
        # 物理无法在现有分辨率追上墙钟，化学/热学只能跟随物理累计时间。
        self.physics_substeps = 3
        # 溶解 / 气液传质的时间倍率（1.0 = 按真实化学时间积分）。
        # 它只乘在动力学速率上，不改 PHREEQC 的平衡计算和物理 dt。
        self.kinetics_time_scale = 1.0
        # 化学步频率与化学时间步：界面默认值与 CoupledSimulation 的真实
        # 默认值一致（以前界面写死 2 帧 / 3600 s，却从未下发，纯装饰）。
        self.chem_step_ratio = CHEM_STEP_RATIO
        self.chem_dt = DEFAULT_CHEM_DT
        # 化学时间默认跟随物理累计时间：每个物理步把 CFL 后的实际 dt 累加，
        # 化学步用它作 chem_dt。物理/化学永远是同一个时钟，卡顿、粒子数、
        # 机器快慢都不会改变比值（旧墙钟实现实测有 3.5–11 倍时差）。
        self.chem_real_time = True
        # 每种液体的溶质摩尔浓度 mol/L（界面浓度滑块写入）。
        # 缺席 = 用 phreeqc_config 里该液体的默认浓度，绝不自己猜一个。
        self.liquid_molarity: Dict[int, float] = {}
        # 投放固体时的等效反应颗粒半径（米）；0 = 按静止颗粒数自动算。
        self.solid_grain_radius_m: float = 0.0
        # 底部加热器（界面镜像；0 W 或未启用 = 关闭）
        self.heater_power_w: float = 0.0
        self.heater_region_fraction: float = 1.0
        self.heater_enabled: bool = False
        # 容器开口/密封与耐压预设（密封时按预设极限判定碎裂）
        self.vessel_mode: str = "open"
        self.vessel_preset: str = "glass_jar"
        # 燃烧：默认按每种燃料自己的自燃点点火（inf = 不启用外部点火线）。
        self.combustion_enabled: bool = True
        self.ignition_threshold_c: float = math.inf
        # 火焰蔓延（火头层）：延烧速度/火焰半径/火花半径都用 mm 口径，
        # 与界面一致；coupled_sim.set_fire 内部换算成米。
        self.fire_enabled: bool = True
        self.fire_spread_mm_s: float = fire.DEFAULT_SPREAD_SPEED_M_S * 1000.0
        self.fire_reach_mm: float = fire.DEFAULT_REACH_M * 1000.0
        self.fire_spark_mm: float = fire.DEFAULT_SPARK_RADIUS_M * 1000.0
        # 实验失败只提示一次；重新开始才允许再次提示。
        self._failure_reported: bool = False
        self.simulation_timer = None  # 在 worker 线程的 start_simulation 里创建

        # 分布图指标：由场景决定（'solute' / 'ph' / 'Fe' / 'C' 或组分名）。
        # 默认为 'solute'，主窗口切换场景时通过 worker_field_kind_requested 改。
        self.field_kind = "solute"
        self.field_amount = False
        self.particle_field = "ph"
        self.particle_log_scale = True
        self._solid_batches: List[Dict] = []
        self._bubbles: List[Dict] = []
        self._pending_bubble_clusters: List[Dict] = []
        self._bubble_serial = 0

        # 【决策 D9】pH 账目。闭合式：
        #   frames_emitted + frames_no_data_at_all + fetch_failed
        #       == 尝试取 pH 的帧数
        # values_ok / values_no_data 是"按粒子"口径：无数据的粒子照常发送，
        # 由渲染器画「无数据」色（不再有"整帧丢弃"这一项，它恒为 0）。
        self.ph_accounting = {
            "frames_emitted": 0,        # 真的发出 pH 数组的帧数
            "frames_no_data_at_all": 0,  # get_particle_ph 返回 None/空（还没点粒子）
            "fetch_failed": 0,           # 取数抛异常
            "values_ok": 0,              # 有 pH 值的粒子个数（累计）
            "values_no_data": 0,         # 本步没参与化学反应 → NaN 的粒子个数（累计）
            "inf_as_no_data": 0,         # ±inf 被并入"无数据"的个数（累计）
        }
        
        # 异步执行相关
        # 【线程归属】QTimer 只能在其所属线程里 start/stop。本对象随后会被
        # moveToThread 到仿真线程，所以定时器不能在 __init__（主线程）里建，
        # 必须在 worker 线程里创建（见 _start_initialization_timer）。
        self.pending_initialization = True
        self.initialization_timer = None

        # 用户裁决 3：重置 = 连设备设置一起恢复默认。这些默认值的真源就是
        # __init__ 上面那几行赋值（一部分取自 CHEM_STEP_RATIO / fire.DEFAULT_* 等
        # 常量），所以在赋值完成时抓一份快照复用，而不是在重置代码里再抄一遍
        # 字面量——加新设置时只有一处要改，抄写的那份会悄悄过期。
        # 这份只是兜底：真正的开机基线由 `capture_default_settings()` 在界面补发
        # 之后重抓（见下面的说明）。
        self._default_settings = {
            name: getattr(self, name) for name in self.SETTING_FIELDS
        }

    def _current_rm(self):
        """当下可用的 PhreeqcRM，没有就返回 None（rm 的命周期在主窗口那边）。"""
        if self._rm_provider is None:
            return None
        return self._rm_provider()

    def _require_mesh(self, doing=""):
        """物理后端必须在场才能做的事的统一护栏：漏注入就在这里炸，别拖到点击时。

        `doing` 只用来把话说清楚（"无法添加粒子"）；语义和以前那两条
        `raise RuntimeError("网格系统未初始化…")` 一模一样。
        """
        if self.mesh_system is None:
            raise RuntimeError("网格系统未初始化" + ("，" + doing if doing else ""))
        return self.mesh_system

    @Slot()
    def capture_default_settings(self) -> None:
        """把"开机时的实际配置"记成重置基线（界面补发完那一队之后排队执行）。

        `__init__` 里的快照只是 worker 自己的字面量默认值，而程序真正的开机配置
        是"worker 默认 + 界面补发"：子步数界面推 4（worker 写死 3）、加热功率界面
        推 300 W（worker 写死 0 W）。按 `__init__` 那份恢复会让重置悄悄改掉仿真
        速度，所以主窗口在补发队列末尾排这一发：queued 信号 FIFO，此刻读到的
        就是补发之后的值，重置才能真的"回到刚启动"。
        """
        self._default_settings = {
            name: getattr(self, name) for name in self.SETTING_FIELDS
        }
        logger.info("重置基线已记录：%s",
                    {k: self._default_settings[k] for k in
                     ("physics_substeps", "heater_power_w", "vessel_mode",
                      "chem_step_ratio")})

    @Slot()
    def _start_initialization_timer(self):
        """由 QThread.started 触发，在本对象所属线程里创建初始化检查定时器。"""
        if self.initialization_timer is not None:
            return
        self.initialization_timer = QTimer(self)
        self.initialization_timer.timeout.connect(self._check_initialization)
        self.initialization_timer.setSingleShot(False)
        self.initialization_timer.setInterval(100)  # 100ms检查间隔
        self.initialization_timer.start()

    def _check_initialization(self):
        """检查并完成仿真初始化"""
        if self.pending_initialization:
            try:
                self.initialize_simulation()
                self.pending_initialization = False
                self.initialization_timer.stop()
                self.simulation_initialized.emit(True)
                logger.info("仿真工作线程初始化完成")
            except Exception as e:
                logger.error(f"仿真初始化失败: {e}")
                self.simulation_initialized.emit(False)
                self.initialization_timer.stop()
    
    def initialize_simulation(self):
        """初始化耦合仿真系统 - 异步版本"""
        try:
            if COUPLED_SIM_AVAILABLE:
                # 【顺序修复】rm 缺失必须硬失败，不能把 None 传给 CoupledSimulation：
                # 那样会留下一个"看起来建好了、实际没有化学"的耦合系统，
                # 之后既无法播种粒子，又会在点开始时再走一次初始化路径。
                rm = self._current_rm()
                if rm is None:
                    raise RuntimeError(
                        "化学系统尚未就绪（MainWindow.rm 为 None）。"
                        "拒绝创建没有 PhreeqcRM 的耦合仿真系统。")
                # 创建耦合仿真实例，传入PHREEQCRM实例
                self.coupled_sim = CoupledSimulation(phreeqc_rm=rm)
                # 注意：这里不立即调用initialize()，避免阻塞
                logger.info("耦合仿真系统实例创建成功")
            else:
                raise ImportError("耦合仿真模块不可用")
        except Exception as e:
            logger.error(f"初始化仿真系统失败: {e}")
            raise
    
    def _setup_phreeqcrm_for_coupled_sim(self) -> None:
        """复用主窗口已初始化的 PhreeqcRM，绝不在此处新建第二个实例。

        【决策 D7 / 顺序修复】本函数原先自己 new 一个 PhreeqcRM，是第二条
        化学初始化路径。它只在"worker 拿到的 rm 是 None"时被调用，而那正是
        主线程还没完成化学初始化的竞态窗口：于是既造出第二个实例被守卫拦下
        （点"开始仿真"弹窗），又让已生成的粒子无法播种化学。
        现在收敛为唯一正确行为：
          - 主窗口 rm 可用 -> 直接复用；
          - 主窗口 rm 不可用 -> 明确硬失败，不再偷偷造实例。
        """
        rm = self._current_rm()
        if rm is None:
            raise RuntimeError(
                "主窗口化学系统未就绪（rm 为 None）。本进程只允许一条化学初始化"
                "路径（决策 D7），worker 线程不会再创建第二个 PhreeqcRM。"
                "请检查 MainWindow.initialize_chemistry_system() 的日志。")
        if self.coupled_sim is None:
            raise RuntimeError("耦合仿真系统未创建，无法注入 PhreeqcRM")

        # 与 CoupledSimulation.__init__ 传入 rm 时保持一致的文件输出配置。
        rm.SetFilePrefix("coupled_simulation")
        rm.SetPrintChemistryOn(True, True, True)
        rm.OpenFiles()
        self.coupled_sim.rm = rm
        logger.info("worker 复用主窗口已初始化的 PhreeqcRM（未新建实例）")

    def lazy_initialize_simulation(self):
        """延迟初始化仿真系统（在第一次仿真步骤时执行）"""
        if self.coupled_sim and not hasattr(self.coupled_sim, '_initialized'):
            try:
                # 若未设置PhreeqcRM，先初始化化学模型
                if self.coupled_sim.rm is None:
                    self._setup_phreeqcrm_for_coupled_sim()

                # 将mesh_system注入到耦合仿真（由coupled_sim.step()统一管理物理步）
                if self.coupled_sim.mesh_system is None and self.mesh_system is not None:
                    self.coupled_sim.mesh_system = self.mesh_system

                # 执行实际的初始化
                self.coupled_sim.initialize()
                self.coupled_sim._initialized = True
                # 界面在 worker 就绪前就可能改过化学设置，这里统一补发。
                self._apply_chem_settings()
                logger.info("耦合仿真系统延迟初始化完成")
            except Exception as e:
                logger.error(f"延迟初始化失败: {e}")
                raise
    
    @Slot()
    def start_simulation(self):
        """开始仿真 - 异步非阻塞版本。

        【线程归属】本槽由主窗口通过排队信号调用，执行在 worker 线程；
        因此这里创建的 QTimer 也归 worker 线程（tick 直接在本线程调用
        _simulation_step），pause/stop/set_speed 同样排队过来改它，
        不再出现"主线程停不掉 worker 的定时器"。
        """
        if self.simulation_timer is None:
            self.simulation_timer = QTimer(self)
            self.simulation_timer.timeout.connect(self._simulation_step)

        self.is_running = True
        self.is_paused = False
        # 重新开始：物理时间累加器清零，第一次化学步只拿启动之后走过的物理时间。
        self._reset_chem_clock()
        self._failure_reported = False
        if not self.simulation_timer.isActive():
            self.simulation_timer.start(int(self.frame_delay * 1000 / self.speed_factor))

        # 流体初始化也要在 worker 线程做：它读 C++ 粒子缓冲，放主线程会和
        # 本线程正在跑的步骤抢同一个 MeshSystem。
        if self.mesh_system is not None:
            try:
                particle_count = self.mesh_system.initialize_fluid_drops()
                self.status_message.emit(f"仿真开始 - 粒子数: {particle_count}")
            except Exception as e:
                logger.error(f"初始化流体失败: {e}")
                self.status_message.emit(f"仿真开始 - 流体初始化失败: {str(e)}")
        else:
            self.status_message.emit("仿真开始 - 无3D渲染")

        logger.info("仿真开始执行")
    
    @Slot()
    def _simulation_step(self):
        """单步仿真执行 - 在Qt事件循环中异步执行 - 增强安全性版本"""
        if not self.is_running or self.is_paused:
            return
            
        try:
            # 确保仿真系统已初始化
            if self.coupled_sim and not hasattr(self.coupled_sim, '_initialized'):
                self.lazy_initialize_simulation()
            
            # 执行仿真步骤（物理+化学由coupled_sim.step()统一管理）
            if self.coupled_sim:
                substeps = max(1, min(8, int(getattr(self, 'physics_substeps', 1))))
                steps_run = 0
                for _ in range(substeps):
                    stats = self.coupled_sim.step()
                    steps_run += 1
                    if not self.is_running or self.is_paused:
                        break
                if isinstance(stats, dict):
                    # 自动模式的实际步长在 coupled_sim 的化学步执行处算，
                    # 这里只把"最近一次用的步长"报给界面显示。
                    stats["chem_dt_used"] = float(self.coupled_sim.chem_dt)
                elapsed_dt = float(CONFIG.DEFAULT_TIME_STEP) * steps_run
                self._step_bubbles(elapsed_dt)
                # 落沙沉降放在物理/化学步之后：本帧 sync 已建立 pid→行号映射，
                # 此刻把落下的固体写回求解器，下一帧水就会按新位置绕流。
                self._step_solids(elapsed_dt)
                # 发送粒子数据更新信号
                if self.mesh_system is not None and self.coupled_sim:
                    # 直接从mesh_system获取最新的粒子位置，确保数据同步
                    n_particles = self.mesh_system.current_particle_num
                    if n_particles > 0:
                        # 安全地复制粒子位置，避免数组索引错误
                        try:
                            particle_positions = self.mesh_system.particle_positions[:n_particles].copy()
                            if len(particle_positions) > 0:
                                # 验证粒子位置数据的有效性
                                # isfinite 一次扫完 NaN 和 ±inf；原来 isnan+isinf
                                # 是两趟全数组扫描，10M 粒子时每帧多读 240 MB。
                                if np.all(np.isfinite(particle_positions)):
                                    self.particles_updated.emit(particle_positions)
                                else:
                                    logger.warning("粒子位置包含无效值，跳过更新")
                                    self.particles_updated.emit(np.zeros((0, 3), dtype=np.float32))
                        except Exception as e:
                            logger.error(f"复制粒子位置失败: {e}")
                            # 发送空数组作为回退
                            self.particles_updated.emit(np.zeros((0, 3), dtype=np.float32))
                
                self._emit_distribution_data()
                self._emit_particle_data()
                self._emit_inventory()
                
                # 检查数据同步状态
                if self.mesh_system is not None:
                    mesh_particles = self.mesh_system.current_particle_num
                    # 如果数据不同步，以物理层为准
                    if mesh_particles != stats['n_particles']:
                        stats['n_particles'] = mesh_particles

                # 容器碎裂/爆燃：先让本帧状态照常发出去，再停表并提示一次。
                # coupled_sim 之后每一步都只返回失败状态，重新开始会再次提示。
                self._report_failure_if_needed(stats)
                
                # 每帧一条：端到端验收驱动按此行统计"仿真状态帧"，用于
                # 校验 D9 的 pH 账目闭合。每帧仅 1 行（约 25 行/秒），
                # 不是原先每帧上百条的诊断洪泛。
                print("准备发送仿真状态")
                try:
                    self.simulation_updated.emit(stats)
                except Exception as e:
                    print(f"仿真状态发送失败: {e}")
                    # 【收尾 4 —— 本轮实测驱动】这里原来有一句函数内
                    # `import traceback`。Python 把函数体内任何位置的赋值/导入
                    # 都当作整个函数的局部名，于是外层 except 里
                    # `print(traceback.format_exc())`（本函数 :579 之后那句）
                    # 在局部 import 之前执行时会抛
                    # UnboundLocalError: cannot access local variable 'traceback'，
                    # **把真正的异常（本例：粒子身份与位置长度不一致）整条盖掉**。
                    # 模块级 :23 早已 `import traceback`，删掉这句局部 import 即可。
                    print(traceback.format_exc())
                    # 尝试发送一个简化的状态
                    safe_stats = {
                        "frame": int(stats.get("frame", 0)),
                        "chemical_step": bool(stats.get("chemical_step", False)),
                        "n_particles": int(stats.get("n_particles", 0)),
                        "chem_time": float(stats.get("chem_time", 0.0))
                    }
                    print(f"尝试发送安全状态: {safe_stats}")
                    try:
                        self.simulation_updated.emit(safe_stats)
                        print("安全状态发送成功")
                    except Exception as e2:
                        print(f"安全状态也发送失败: {e2}")
                        # 最后尝试发送空字典
                        self.simulation_updated.emit({})
            
        except Exception as e:
            print(traceback.format_exc())
            logger.error(f"仿真步骤执行错误: {e}")
            self.error_occurred.emit(f"仿真错误: {str(e)}")
            self.stop_simulation()

    def _emit_distribution_data(self) -> None:
        if self.coupled_sim is None or not hasattr(self.coupled_sim, "get_2d_field"):
            return
        try:
            kind = self.field_kind or "solute"
            amount = bool(self.field_amount) and kind not in ("ph", "temperature")
            field = self.coupled_sim.get_2d_field(kind, amount=amount)
            has_finite = (field is not None and field.size > 0
                          and np.any(np.isfinite(field)))
            if kind == "solute" and not (
                    has_finite and float(np.nanmax(np.abs(field))) > 1e-9):
                kind = "ph"
                amount = False
                field = self.coupled_sim.get_2d_field(kind)
                has_finite = (field is not None and field.size > 0
                              and np.any(np.isfinite(field)))
            if not has_finite:
                n = self.coupled_sim.chem_field.n_chem_cells_per_dim
                field = np.full((n, n), np.nan, dtype=np.float64)
            self.field_metadata_updated.emit(kind, amount)
            self.concentration_updated.emit(
                np.asarray(field, dtype=np.float64))
        except Exception as e:
            logger.error("获取化学空间分布失败: %s", e)
            logger.error(traceback.format_exc())

    def _emit_particle_data(self) -> None:
        if self.coupled_sim is None or not hasattr(self.coupled_sim, "get_particle_field"):
            return
        kind = self.particle_field or "ph"
        self._emit_particle_flame()
        try:
            raw = self.coupled_sim.get_particle_field(kind)
            if raw is None or raw.size == 0:
                if kind == "ph":
                    self.ph_accounting["frames_no_data_at_all"] += 1
                self.particle_field_updated.emit(kind, np.zeros(0, dtype=np.float64))
                return
            values = np.array(raw, dtype=np.float64, copy=True)
            inf_mask = np.isinf(values)
            if np.any(inf_mask):
                values[inf_mask] = np.nan
                if kind == "ph":
                    self.ph_accounting["inf_as_no_data"] += int(inf_mask.sum())
            if kind == "ph":
                n_no_data = int(np.isnan(values).sum())
                self.ph_accounting["frames_emitted"] += 1
                self.ph_accounting["values_ok"] += int(values.size) - n_no_data
                self.ph_accounting["values_no_data"] += n_no_data
                self.ph_data_updated.emit(values)
            self.particle_field_updated.emit(kind, values)
        except Exception as e:
            if kind == "ph":
                self.ph_accounting["fetch_failed"] += 1
            logger.error("获取粒子着色标量场失败: %s", e)
            logger.error(traceback.format_exc())

    def _emit_particle_flame(self) -> None:
        """在烧粒子的火焰颜色（引擎行序），盖在化学着色之上画。

        没在烧的粒子传回空掩码，主窗口就完全沿用 pH/浓度着色。
        """
        getter = getattr(self.coupled_sim, "get_particle_flame_rgb", None)
        if getter is None:
            return
        try:
            pair = getter()
        except Exception as e:
            logger.error("获取火焰颜色失败: %s", e)
            return
        if pair is None:
            self.particle_flame_updated.emit(
                np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=bool))
            return
        rgb, mask = pair
        self.particle_flame_updated.emit(
            np.asarray(rgb, dtype=np.float64),
            np.asarray(mask, dtype=bool))

    def _emit_inventory(self) -> None:
        if self.coupled_sim is None or not hasattr(self.coupled_sim, "get_beaker_inventory"):
            return
        try:
            self.inventory_updated.emit(self.coupled_sim.get_beaker_inventory())
        except Exception as e:
            logger.error("获取整杯物料库存失败: %s", e)
            logger.error(traceback.format_exc())

    @Slot()
    def pause_simulation(self):
        """暂停/继续仿真（在 worker 线程执行，定时器也归本线程）"""
        self.is_paused = not self.is_paused
        # 暂停期间物理步不跑、累加器本来就不会增长；这里清零只是让恢复后
        # 第一次化学步从恢复时刻重新算起。
        self._reset_chem_clock()
        if self.simulation_timer is not None:
            if self.is_paused:
                self.simulation_timer.stop()
            else:
                self.simulation_timer.start(int(self.frame_delay * 1000 / self.speed_factor))

    @Slot()
    def stop_simulation(self):
        """停止仿真（在 worker 线程执行）"""
        self.is_running = False
        self.is_paused = False

        # 停止定时器。不能 del：本方法可能由 _simulation_step 的 except 分支
        # 直接调用，删掉属性后 start_simulation 还得重建；保留对象更简单。
        if self.simulation_timer is not None:
            self.simulation_timer.stop()

    def _report_failure_if_needed(self, stats: dict) -> bool:
        """实验失败只提示一次；返回本次是否新触发（会顺手停表）。"""
        if not stats.get("experiment_failed") or self._failure_reported:
            return False
        self._failure_reported = True
        reason = str(stats.get("failure_reason") or "容器已失效")
        self.experiment_failed.emit(reason)
        self.stop_simulation()
        return True

    @Slot(float)
    def set_speed(self, speed: float):
        """设置仿真速度（在 worker 线程执行，改的是本线程定时器的间隔）"""
        self.speed_factor = max(0.1, min(3.0, speed))
        if self.simulation_timer is not None and self.simulation_timer.isActive():
            self.simulation_timer.setInterval(int(self.frame_delay * 1000 / self.speed_factor))

    @Slot(int)
    def set_physics_substeps(self, n: int):
        """设置每 UI 帧的物理子步数（worker 线程执行，下一 tick 即生效）。"""
        self.physics_substeps = max(1, min(8, int(n)))

    @Slot(float)
    def set_kinetics_time_scale(self, scale: float):
        """设置溶解/气液传质的加速倍率（1.0 = 真实化学时间）。

        只影响反应速率积分，不影响 PHREEQC 平衡、物理 dt 或化学步频率；
        它是"演示加速"旋钮，界面上必须如实标注。
        """
        try:
            value = float(scale)
        except (TypeError, ValueError):
            return
        if not np.isfinite(value) or value <= 0.0:
            return
        self.kinetics_time_scale = value
        setter = getattr(self.coupled_sim, "set_kinetics_time_scale", None)
        if setter is not None:
            setter(value)

    @Slot(int)
    def set_chem_step_ratio(self, n: int):
        """设置每 N 帧物理步执行一次化学步（下一化学帧生效）。"""
        self.chem_step_ratio = max(1, int(n))
        if self.coupled_sim is not None:
            self.coupled_sim.chem_step_ratio = self.chem_step_ratio

    @Slot(float)
    def set_chem_dt(self, dt: float):
        """设置化学时间步长（秒）；正数校验，下一化学帧生效。"""
        try:
            value = float(dt)
        except (TypeError, ValueError):
            return
        if not np.isfinite(value) or value <= 0.0:
            return
        self.chem_dt = value
        if self.coupled_sim is not None:
            self.coupled_sim.chem_dt = value

    @Slot(bool)
    def set_chem_real_time(self, enabled: bool):
        """化学时间是否跟随物理累计时间（True=自动，False=用界面设定的固定 chem_dt）。"""
        self.chem_real_time = bool(enabled)
        if self.coupled_sim is not None:
            self.coupled_sim.chem_real_time = self.chem_real_time
            if not self.chem_real_time:
                # 自动模式每次化学步都会覆写 coupled_sim.chem_dt；切回手动必须
                # 立刻把用户设定的固定值交还回去，否则还按最后那个自动值跑。
                self.coupled_sim.chem_dt = float(self.chem_dt)
            self._reset_chem_clock()

    @Slot(int, float)
    def set_liquid_molarity(self, fluid_type: int, molarity: float):
        """记住某号液体的溶质摩尔浓度（界面浓度滑块/输入框写入）。

        只对**之后新合成**的粒子生效：已经存在的水滴化学状态不动，
        否则用户调一下滑块就会把整杯水的历史抹掉。
        """
        try:
            fluid_type = int(fluid_type)
            value = float(molarity)
        except (TypeError, ValueError):
            return
        if not np.isfinite(value) or value < 0.0:
            return
        if liquid_molarity_bounds is None:
            # phreeqc_config 没导入成功（纯物理模式）：没有浓度概念，忽略
            return
        _default, upper, stoich = liquid_molarity_bounds(fluid_type)
        if not stoich:
            return          # 纯水没有溶质，滑块对它无意义
        self.liquid_molarity[fluid_type] = min(value, float(upper))

    def _molarity_for(self, fluid_type: int) -> Optional[float]:
        """该液体本次播种用的浓度；没设过就是 None（= 用 phreeqc_config 默认值）。"""
        return self.liquid_molarity.get(int(fluid_type))

    @Slot(float)
    def set_solid_grain_radius(self, radius_mm: float):
        """设置投放固体时的等效反应晶粒半径（毫米）。

        0 或非正数 = 恢复默认：每颗投放的静止颗粒算一颗晶粒。
        同时改反应表面积、渲染半径与物理边界体积（新投放的批次按该半径
        缩放 m_V；已投放批次的边界体积不会追溯修改，但会按新半径重画）。
        """
        try:
            value = float(radius_mm)
        except (TypeError, ValueError):
            return
        if not np.isfinite(value) or value <= 0.0:
            self.solid_grain_radius_m = 0.0
        else:
            # 1 µm 以下已经比任何真实粉体都细，再小只是把溶解推到瞬间
            self.solid_grain_radius_m = min(value, 50.0) * 1.0e-3
        # 已投放的固体也立即按新半径重画，用户调参时画面马上有反馈
        if self._solid_batches:
            self._emit_static_solids()

    @Slot(float, float, bool)
    def set_heater(self, power_w: float, region_fraction: float,
                   enabled: bool):
        """底部加热器：功率（W）、区域（底面积占比）与开关。

        设置保存在 worker 侧，耦合系统就绪后由 _apply_chem_settings 补发；
        运行中修改立即生效（热学场每帧读 heater 状态）。
        """
        try:
            power = float(power_w)
            fraction = float(region_fraction)
        except (TypeError, ValueError):
            return
        if not np.isfinite(power) or power < 0.0:
            return
        if not np.isfinite(fraction) or fraction <= 0.0:
            return
        self.heater_power_w = power
        self.heater_region_fraction = min(max(fraction, 0.0), 1.0)
        self.heater_enabled = bool(enabled)
        if self.coupled_sim is None:
            return
        try:
            cells = self.coupled_sim.set_heater(
                self.heater_power_w, self.heater_region_fraction,
                self.heater_enabled)
        except Exception as e:
            logger.error(f"设置加热器失败: {e}")
            self.error_occurred.emit(f"设置加热器失败: {e}")
            return
        if self.heater_enabled and self.heater_power_w > 0.0:
            self.status_message.emit(
                f"底部加热：{self.heater_power_w:g} W，"
                f"区域 {self.heater_region_fraction * 100:g}%（{cells} 个化学单元）")
        else:
            self.status_message.emit("底部加热已关闭")

    @Slot(str, str)
    def set_vessel(self, mode: str, preset: str):
        """切换开口/密封容器与耐压预设；会重置顶空库存与压力。"""
        mode = str(mode).strip().lower()
        if mode not in ("open", "closed"):
            return
        preset = str(preset).strip().lower()
        if preset not in VESSEL_PRESETS:
            return
        self.vessel_mode = mode
        self.vessel_preset = preset
        if self.coupled_sim is None:
            return
        try:
            vessel = self.coupled_sim.set_vessel(mode, preset)
        except Exception as e:
            logger.error(f"设置容器失败: {e}")
            self.error_occurred.emit(f"设置容器失败: {e}")
            return
        if vessel.is_open:
            self.status_message.emit("容器：开口（气体直接逸出）")
        else:
            self.status_message.emit(
                f"容器：{VESSEL_PRESETS[preset].label}，"
                f"耐压 {vessel.pressure_limit_bar:g} bar")

    @Slot(bool, float)
    def set_combustion(self, enabled: bool, ignition_threshold_c: float):
        """燃烧开关与外部点火线（°C）；inf = 按燃料自燃点。

        运行中修改下一帧生效。外部点火线只负责"提前点燃"自燃点以下的
        燃料，不能阻止燃料在自燃点自己烧起来。
        """
        try:
            threshold = float(ignition_threshold_c)
        except (TypeError, ValueError):
            return
        if math.isnan(threshold) or threshold <= 0.0:
            return
        self.combustion_enabled = bool(enabled)
        self.ignition_threshold_c = threshold
        if self.coupled_sim is None:
            return
        try:
            self.coupled_sim.set_combustion(
                self.combustion_enabled, self.ignition_threshold_c)
        except Exception as e:
            logger.error(f"设置燃烧参数失败: {e}")
            self.error_occurred.emit(f"设置燃烧参数失败: {e}")

    @Slot(bool, float, float, float)
    def set_fire(self, enabled: bool, spread_mm_s: float,
                 reach_mm: float, spark_mm: float):
        """火焰蔓延开关与参数（mm/s、mm、mm），运行中下一帧生效。"""
        try:
            spread = float(spread_mm_s)
            reach = float(reach_mm)
            spark = float(spark_mm)
        except (TypeError, ValueError):
            return
        if math.isnan(spread) or spread < 0.0 or reach <= 0.0 or spark <= 0.0:
            return
        self.fire_enabled = bool(enabled)
        self.fire_spread_mm_s = spread
        self.fire_reach_mm = reach
        self.fire_spark_mm = spark
        if self.coupled_sim is None:
            return
        try:
            self.coupled_sim.set_fire(
                self.fire_enabled, spread, reach, spark)
        except Exception as e:
            logger.error(f"设置火焰蔓延参数失败: {e}")
            self.error_occurred.emit(f"设置火焰蔓延参数失败: {e}")
            return
        if self.combustion_enabled:
            if math.isinf(self.ignition_threshold_c):
                self.status_message.emit("燃烧/热解：开启，按燃料自燃点")
            else:
                self.status_message.emit(
                    f"燃烧/热解：开启，外部点火线 "
                    f"{self.ignition_threshold_c:g} °C")
        else:
            self.status_message.emit("燃烧/热解已关闭")

    def _apply_chem_settings(self) -> None:
        """把 worker 侧保存的化学设置写进新建的耦合仿真实例。"""
        if self.coupled_sim is None:
            return
        self.coupled_sim.chem_step_ratio = int(self.chem_step_ratio)
        self.coupled_sim.chem_dt = float(self.chem_dt)
        # 物理时间口径由 coupled_sim 在化学步执行处自己算，这里只下发开关。
        self.coupled_sim.chem_real_time = bool(self.chem_real_time)
        setter = getattr(self.coupled_sim, "set_kinetics_time_scale", None)
        if setter is not None:
            setter(self.kinetics_time_scale)
        # 热学/容器/燃烧：界面可能在 worker 就绪前就改过，统一补发。
        self.coupled_sim.set_heater(
            self.heater_power_w, self.heater_region_fraction,
            self.heater_enabled)
        self.coupled_sim.set_vessel(self.vessel_mode, self.vessel_preset)
        self.coupled_sim.set_combustion(
            self.combustion_enabled, self.ignition_threshold_c)
        self.coupled_sim.set_fire(
            self.fire_enabled, self.fire_spread_mm_s,
            self.fire_reach_mm, self.fire_spark_mm)

    def _reset_chem_clock(self) -> None:
        """物理时间累加器重新起算：启动、恢复、切手动时都要调。"""
        reset = getattr(self.coupled_sim, "reset_chem_clock", None)
        if reset is not None:
            reset()

    @Slot(str)
    def set_field_kind(self, kind: str):
        """设置分布图取哪个量（worker 线程执行，下一 tick 即生效）。

        切换场景只改"之后画什么"，不动化学状态、不重建 PhreeqcRM。
        """
        kind = (kind or "").strip()
        if not kind:
            return
        self.field_kind = kind
        if getattr(self.coupled_sim, "_initialized", False):
            self._emit_distribution_data()

    @Slot(bool)
    def set_field_amount(self, amount: bool):
        self.field_amount = bool(amount)
        if getattr(self.coupled_sim, "_initialized", False):
            self._emit_distribution_data()

    @Slot(str)
    def set_particle_field(self, kind: str):
        kind = (kind or "").strip()
        if not kind:
            return
        self.particle_field = kind
        if getattr(self.coupled_sim, "_initialized", False):
            self._emit_particle_data()

    @Slot(bool)
    def set_particle_log_scale(self, log_scale: bool):
        self.particle_log_scale = bool(log_scale)
        if getattr(self.coupled_sim, "_initialized", False):
            self._emit_particle_data()

    def cleanup(self):
        """清理资源。必须在本对象所属线程调用（主窗口用 BlockingQueuedConnection）。"""
        self.stop_simulation()
        if self.initialization_timer is not None:
            self.initialization_timer.stop()
        self._solid_batches.clear()
        self._bubbles.clear()
        self._emit_static_solids()
        self._emit_bubbles()

    def _restore_default_settings(self) -> None:
        """worker 侧的设备/演示设置回到启动时的默认值，并下发给耦合系统。

        配置的单一真源在界面控件里，界面会在收到重置 ack 后把控件也恢复默认并
        重新下发（用户裁决 3）；这里同步 worker 镜像，是为了让"重置完成"那一刻
        模型侧已经是默认配置，不依赖界面随后那一推。
        """
        for name, value in self._default_settings.items():
            setattr(self, name, value)
        self.liquid_molarity = {}
        self._apply_chem_settings()

    @Slot()
    def reset_all(self) -> None:
        """重置场景：销毁全部粒子与化学/热学/火头状态，回到"刚初始化、未投放"。

        必须在 worker 线程执行（由主窗口的 queued 信号驱动）：物理步、化学步和
        投放请求都排在这同一条事件队列上，所以清空期间不会有人在读这些状态。

        三条硬性顺序：
          1. 先停表，否则清到一半下一个 tick 就进来；
          2. 先清物理再清化学 —— `CoupledSimulation.reset_state()` 的前置条件
             就是"引擎里已经 0 个粒子"；
          3. 先补发空数据、最后才发 `reset_completed` —— queued 信号按发射顺序
             投递，主线程因此一定先收到空帧、再收到 ack，UI 不会被旧帧刷回去。

        `coupled_sim` 还没就绪时照样可以重置：投放粒子本来就要求化学先行
        （决策 D4），此时引擎里必然还是空的，只是没有化学状态要清。
        """
        try:
            self.stop_simulation()

            mesh_system = self.mesh_system
            if mesh_system is None:
                raise RuntimeError("物理后端尚未就绪，无法清空粒子")
            removed = int(mesh_system.clear_all())

            chemistry_note = ""
            if self.coupled_sim is None:
                chemistry_note = "（化学系统尚未就绪，没有化学状态可清）"
            else:
                self.coupled_sim.reset_state()
            self._restore_default_settings()

            self._solid_batches.clear()
            self._bubbles.clear()
            self._pending_bubble_clusters.clear()
            self._bubble_serial = 0
            self._failure_reported = False
            for key in self.ph_accounting:
                self.ph_accounting[key] = 0

            # 补发空数据属于"刷新显示"，不是"重置是否成功"。物理与化学此刻
            # 已经清干净了，任何一发补发抛错都不能把 ack 翻成 False —— 那会让
            # 界面保留一个其实已经空掉的杯子，用户重试还是"失败"。
            # 顺序仍然重要：这几发排在 reset_completed 之前，主线程按 FIFO 一定
            # 先收到空帧、再收到 ack。
            try:
                self.particles_updated.emit(np.zeros((0, 3), dtype=np.float32))
                self._emit_static_solids()
                self._emit_bubbles()
                self._emit_particle_flame()
                self._emit_distribution_data()
                self._emit_inventory()
            except Exception as exc:
                note = "（部分显示刷新失败：%s: %s）" % (type(exc).__name__, exc)
                logger.warning("reset_all 清场成功但补发空数据失败: %s", note)
                logger.warning(traceback.format_exc())
                chemistry_note += note

            message = "已重置：%d 个粒子与全部化学/热学状态已清空%s" % (
                removed, chemistry_note)
            logger.info("reset_all: %s", message)
            self.reset_completed.emit(True, message)
        except Exception as exc:
            # 决策 D4：重置半途失败不能装作成功。ack 带 False，界面保留现场
            # 让用户重试，而不是显示一个"看起来干净"的 0。
            reason = "重置失败：%s: %s" % (type(exc).__name__, exc)
            logger.error("reset_all 失败: %s", reason)
            logger.error(traceback.format_exc())
            self.reset_completed.emit(False, reason)
            self.error_occurred.emit(reason)

    @Slot(object, int, int)
    def add_particles_request(self, position, fluid_type: int, count: int):
        """【竞态修复】在主线程（鼠标事件）只算世界坐标，真正的粒子生成在这里做。

        物理步（_simulation_step）与化学步都在 worker 线程；此槽同样由
        worker 线程的排队事件调用，因此和物理/化学串行执行，不会出现
        "读 ids(n) 之后、读 positions(n+8) 之前被加上一批粒子"的撕裂。
        """
        try:
            mesh_system = self._require_mesh("无法添加粒子")

            # 决策 D4：化学系统必须先行就绪，不允许"只出粒子不出化学"
            if self.coupled_sim is None:
                raise RuntimeError("化学耦合系统未初始化，拒绝只生成没有化学的粒子")

            if int(fluid_type) not in WATER_COMPOSITIONS:
                raise RuntimeError(
                    f"未知的流体类型: {fluid_type!r}（合法值 "
                    f"{sorted(WATER_COMPOSITIONS)}，见 phreeqc_config.WATER_COMPOSITIONS）")

            count = int(count)
            if count < 1:
                raise RuntimeError(f"粒子数量必须 >= 1（收到 {count}）")
            if count > self.SPAWN_MAX_COUNT:
                raise RuntimeError(
                    f"单次最多生成 {self.SPAWN_MAX_COUNT} 个粒子（收到 {count}）；"
                    "超过这个量实测会把水打飞，需要更多请分多次点击")
            capacity = int(mesh_system.capacity())
            active = int(mesh_system.current_particle_num)
            if active + count > capacity:
                raise RuntimeError(
                    f"引擎容量不足：现有 {active} + 本次 {count} > 上限 {capacity}")

            anchor = np.asarray(position, dtype=np.float64)

            # 大批量分块"灌注"：一次把上万个粒子以静止实心块塞进水里，
            # 等价于瞬移一块水，DFSPH 只能靠压力把它推开。实测 50000 个
            # 一次加：max|v|=16.5 m/s，水柱冲到 1.66 m。现在按"逐层浇在
            # 料堆表面"投递：每块不超过约 SPAWN_CHUNK_TARGET 个粒子且共用
            # 同一足迹，块与块之间跑几帧物理让它落定。总量不变。
            n_xy, _ = self._lattice_plan(count, mesh_system)
            cells = n_xy * n_xy
            layers_per_chunk = max(
                1, int(np.ceil(self.SPAWN_CHUNK_TARGET / float(cells))))
            chunk = min(count, layers_per_chunk * cells)

            particle_count_before = int(mesh_system.current_particle_num)
            total_added = 0
            total_seeded = 0
            try:
                remaining = count
                while remaining > 0:
                    n_now = min(chunk, remaining)
                    positions_array = self._build_lattice_particles(
                        mesh_system, anchor, n_now, n_xy=n_xy)
                    if positions_array.shape[0] != n_now:
                        raise RuntimeError(
                            f"点阵生成数量不符：请求 {n_now}，"
                            f"实际 {positions_array.shape[0]}")
                    if (np.any(np.isnan(positions_array))
                            or np.any(np.isinf(positions_array))):
                        raise RuntimeError("粒子位置包含 NaN/Inf")

                    # 先入物理引擎、拿回稳定 particleId，再按 id 播种化学（决策 D3/D7）
                    new_ids = mesh_system.add_particles(positions_array, fluid_type)
                    if not new_ids:
                        raise RuntimeError("add_particles 没有返回任何 particleId")
                    total_seeded += self.coupled_sim.seed_particle_chemistry(
                        new_ids, fluid_type, self._molarity_for(fluid_type))
                    total_added += len(new_ids)
                    remaining -= n_now

                    # 【可操作性修复】未开始仿真时也要能看见刚生成的粒子：
                    # 渲染器只认主线程 on_particles_updated() 推送的位置。
                    # 每块推一次，用户能看到"正在灌注"而不是界面一动不动。
                    n_active = int(mesh_system.current_particle_num)
                    if n_active > 0:
                        self.particles_updated.emit(
                            mesh_system.particle_positions[:n_active].copy())

                    if remaining > 0:
                        # add_particles 设了 _skip_physics_count=1：
                        # 第一次 step 只做数据同步，实际物理步 = 次数 - 1。
                        for _ in range(self.SPAWN_SETTLE_STEPS):
                            mesh_system.step_simulation()
                        self.status_message.emit(
                            f"正在灌注 {count - remaining}/{count} 个粒子…")
            except Exception:
                if total_added:
                    # 部分成功必须说清楚：引擎里已经有这些粒子了
                    self.status_message.emit(
                        f"灌注中断：已加入 {total_added}/{count} 个粒子")
                raise

            particle_count_after = int(mesh_system.current_particle_num)
            print(f"[OK] 流体类型 {fluid_type}: 添加 {total_added} 个粒子，"
                  f"粒子数 {particle_count_before} -> {particle_count_after}，"
                  f"化学播种 {total_seeded} 个，分块 {chunk} 个/批")
            self.status_message.emit(
                f"已生成 {total_added} 个粒子（总粒子数 {particle_count_after}）"
                f" · {self._liquid_label(fluid_type)}")
        except Exception as e:
            msg = f"生成粒子失败：{e}"
            print(f"[FAIL] {msg}")
            traceback.print_exc()
            self.status_message.emit(msg)

    def _liquid_label(self, fluid_type: int) -> str:
        """液体显示名 + 本次实际生效的摩尔浓度（没设过就报默认值）。"""
        name = FLUID_TYPE_NAMES.get(int(fluid_type), f"{fluid_type} 号液体")
        molarity = self._molarity_for(int(fluid_type))
        if molarity is None and liquid_molarity_bounds is not None:
            try:
                molarity = liquid_molarity_bounds(int(fluid_type))[0]
            except KeyError:
                molarity = None
        if molarity is None:
            return name
        if molarity <= 0.0:
            return name
        return f"{name} {molarity:.4g} mol/L"

    @staticmethod
    def _particle_count_for_mass(grams: float, density_kg_m3: float) -> int:
        mass_per_particle_g = (
            float(density_kg_m3) * float(CONFIG.PARTICLE_VOLUME_METERS) * 1000.0)
        return max(1, int(round(float(grams) / mass_per_particle_g)))

    # 等效晶粒数上限：半径调到 1 µm 时 1 g 食盐会折出 6e10 颗，面积已经到
    # 平方米量级，再多只是把速率推到"瞬间溶解"，没有物理意义。
    MAX_GRAINS_PER_CELL = 1.0e12

    @classmethod
    def _grain_counts_for_radius(cls, substance, cell_moles, radius_m):
        """按目标等效晶粒半径，把每单元的摩尔数折算成"该单元有几颗晶粒"。

        place_solid 用 (摩尔数, 摩尔质量, 密度, 颗粒数) 反推初始比表面，所以
        "更小的颗粒 = 更大的表面积 = 溶得更快"只需要改这里的颗粒数。
        3D 里静止颗粒仍是点阵投放（相距 SPH 间距），但每颗的 Akinci 边界
        体积与渲染半径都按这个化学半径缩放（见 place_substance_request /
        _solid_visual_radius），做到画面上看到的大小就是化学里用的大小。
        """
        density_kg_m3 = float(
            substances.solid_kinetics(substance.key).density_kg_m3)
        radius_m = float(radius_m)
        volume_per_grain = 4.0 / 3.0 * math.pi * radius_m ** 3
        counts = {}
        for cell, moles in cell_moles.items():
            total_volume_m3 = (
                float(moles) * float(substance.molar_mass) / 1000.0
                / density_kg_m3)
            n = int(round(total_volume_m3 / volume_per_grain))
            counts[int(cell)] = max(1, min(int(cls.MAX_GRAINS_PER_CELL), n))
        return counts

    @Slot(object, str, float)
    def place_substance_request(self, position, key: str, moles: float):
        """在 worker 线程投放物质库选中物质，物理与化学共用同一摩尔数。"""
        try:
            substance = substances.substance_by_key(str(key))
            if not substance.is_placeable:
                raise RuntimeError(substance.unsupported_reason)
            moles = float(moles)
            if not np.isfinite(moles) or moles <= 0.0:
                raise RuntimeError(f"物质的量必须为正（收到 {moles!r} mol）")
            if self.coupled_sim is None:
                raise RuntimeError("化学耦合系统未初始化")
            if not getattr(self.coupled_sim, "_initialized", False):
                self.lazy_initialize_simulation()

            mesh_system = self._require_mesh()
            anchor = np.asarray(position, dtype=np.float64).copy()
            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise RuntimeError(f"投放位置非法: {anchor!r}")
            radius = float(CONFIG.PARTICLE_RADIUS)
            for axis in range(3):
                anchor[axis] = np.clip(
                    anchor[axis],
                    float(mesh_system.boundary_min[axis]) + radius,
                    float(mesh_system.boundary_max[axis]) - radius)
            cell = int(self.coupled_sim._position_to_cell_id(
                anchor.reshape(1, 3))[0])
            grams = substance.molar_mass * moles

            if substance.phase == substances.PHASE_TOOL:
                # 点火：不往烧杯里加任何东西，只在点击处打一个明火火花。
                # 半径内的燃料（液相粒子 + 固/气库存单元）当场着火，之后
                # 由火焰层按"延烧速度"往外蔓延。
                report = self.coupled_sim.spark_at(anchor)
                names = [combustion.FUELS[key].name
                         for key in report["fuel_keys"]]
                if report["particles_ignited"] or report["cells_ignited"]:
                    self.status_message.emit(
                        f"火花点燃 {report['particles_ignited']} 颗燃料粒子、"
                        f"{report['cells_ignited']} 个燃料单元"
                        f"（{'、'.join(names) if names else '无'}），"
                        f"半径 {report['spark_radius_mm']:.0f} mm")
                else:
                    self.status_message.emit(
                        f"火花落空：半径 {report['spark_radius_mm']:.0f} mm 内"
                        "没有可燃物（可燃液体/木炭/硫/可燃气体）")
                return

            if substance.phase == substances.PHASE_LIQUID:
                count = self._particle_count_for_mass(grams, 1000.0)
                if count > self.SPAWN_MAX_COUNT:
                    raise RuntimeError(
                        f"这次液体约需 {count} 个粒子，超过单次上限 "
                        f"{self.SPAWN_MAX_COUNT}；请减少质量后分次投放")
                self.add_particles_request(anchor, int(substance.fluid_type), count)
                return

            if substance.phase == substances.PHASE_SOLID:
                requested = self._particle_count_for_mass(grams, 2000.0)
                count = min(requested, 128)
                capacity = int(mesh_system.capacity())
                active = int(mesh_system.current_particle_num)
                if active + count > capacity:
                    raise RuntimeError(
                        f"引擎容量不足：现有流体 {active} + 固体 {count} > "
                        f"可用上限 {capacity}")
                positions = self._build_lattice_particles(
                    mesh_system, anchor, count, include_static=True)
                cells = self.coupled_sim._position_to_cell_id(positions)
                unique, counts = np.unique(cells, return_counts=True)
                cell_moles = {
                    int(c): moles * float(n) / float(count)
                    for c, n in zip(unique, counts)
                }
                self._sync_static_solid_inventories()
                before = {
                    int(c): float(self.coupled_sim.solid_moles(
                        int(c), substance.phase_name).get(
                            substance.phase_name, 0.0))
                    for c in unique
                }
                pending_before = {
                    int(c): int(c) in self.coupled_sim._pending_phase_cells
                    for c in unique
                }
                kinetics_before = {
                    int(c): self.coupled_sim._solid_kinetics[int(c)].get(
                        substance.phase_name)
                    for c in unique
                }
                # 每颗静止颗粒就是一颗等效晶粒：传给它所在单元的颗粒数，
                # 收缩球模型才能从"质量 / 密度 / 颗粒数"反推出真实比表面。
                # 用户设了等效晶粒半径时，改用半径折出来的颗粒数（这才是
                # "研得越细溶得越快"那条通路）；没设就跟着投放颗粒数走。
                cell_grains = {
                    int(c): int(n) for c, n in zip(unique, counts)
                }
                grain_radius = float(self.solid_grain_radius_m)
                if grain_radius > 0.0:
                    cell_grains = self._grain_counts_for_radius(
                        substance, cell_moles, grain_radius)
                self.coupled_sim.place_solid(
                    substance.phase_name, cell_moles,
                    cell_grains=cell_grains, substance_key=substance.key)
                # 物理边界体积跟着化学晶粒半径走：0.05 mm 晶粒的 Akinci
                # 边界体积只有 1 mm 颗粒的 1.25e-4，不会让一小撮粉末像
                # 一堆 1 mm 石头那样把水排开。自动模式仍用默认 m_V0。
                boundary_radius = None
                if grain_radius > 0.0:
                    boundary_radius = grain_radius / float(
                        CONFIG.METERS_PER_UNIT)
                try:
                    if boundary_radius is None:
                        ids = mesh_system.add_static_particles(positions)
                    else:
                        ids = mesh_system.add_static_particles(
                            positions, boundary_radius=boundary_radius)
                except Exception:
                    for c in cell_moles:
                        inventory = self.coupled_sim._solid_phase_moles[int(c)]
                        remaining = before[int(c)]
                        if remaining <= 1.0e-14:
                            inventory.pop(substance.phase_name, None)
                        else:
                            inventory[substance.phase_name] = remaining
                        # 动力学状态也必须回滚：物理颗粒没加进引擎，
                        # 库存却留着的话，下一次投放会凭空多出一批晶粒。
                        state = kinetics_before[int(c)]
                        if state is None:
                            self.coupled_sim._solid_kinetics[int(c)].pop(
                                substance.phase_name, None)
                        else:
                            self.coupled_sim._solid_kinetics[int(c)][
                                substance.phase_name] = state
                        if pending_before[int(c)]:
                            self.coupled_sim._pending_phase_cells.add(int(c))
                        else:
                            self.coupled_sim._pending_phase_cells.discard(int(c))
                    raise
                self._solid_batches.append({
                    "ids": [int(pid) for pid in ids],
                    "phase": substance.phase_name,
                    "cell_by_pid": {
                        int(pid): int(cell)
                        for pid, cell in zip(ids, cells)
                    },
                    "initial": {
                        int(c): cell_moles[int(c)]
                        for c in unique
                    },
                    "remaining": {
                        int(c): cell_moles[int(c)]
                        for c in unique
                    },
                    # 落沙沉降的归属位置/竖直速度（按稳定 id）。渲染与物理移动
                    # 都以这里的 pos_by_pid 为唯一真源，避免与引擎排序后的行号
                    # 混淆。初始位置就是点阵投放位置，此时静止不落。
                    "pos_by_pid": {
                        int(pid): np.asarray(positions[k], dtype=np.float64).copy()
                        for k, pid in enumerate(ids)
                    },
                    "vel_by_pid": {int(pid): 0.0 for pid in ids},
                })
                self._emit_static_solids()
                grains_note = (
                    f"晶粒半径 {grain_radius * 1000.0:.3g} mm"
                    "（物理边界与渲染同尺寸）"
                    if grain_radius > 0.0 else f"静止固体 {count} 粒")
                self.status_message.emit(
                    f"已放置 {substance.name} {grams:.3g} g（{moles:.3g} mol），"
                    f"{grains_note}；水流入所在格后参与反应")
                return

            if substance.phase == substances.PHASE_GAS:
                components = {
                    str(name): moles * float(ratio)
                    for name, ratio in substance.gas_components if ratio > 0.0
                }
                total_moles = sum(components.values(), 0.0)
                ideal_radius = self._bubble_radius_for_moles(total_moles)
                surface_y = self._water_surface_y()
                # 投放点在水下就拆成小泡；理想父泡只用于计算尺寸，不能因它
                # 顶穿水面而把水下投放误判成空气。
                underwater = (
                    surface_y is not None
                    and float(anchor[1]) < surface_y - 1.0e-9)
                pieces = self._bubble_piece_count(total_moles)

                self._sync_bubble_inventories()
                placed_total = self.coupled_sim.place_gas({cell: components})
                if placed_total <= 0.0:
                    raise RuntimeError("气相投放没有产生有效库存")
                if underwater:
                    children, pieces = self._queue_bubble_cluster(
                        anchor, cell, components)
                    self._constrain_bubble_cluster(children, surface_y)
                    self._bubbles.extend(children)
                    child_radius = ideal_radius / (pieces ** (1.0 / 3.0))
                    pending_note = (
                        f"，其余 {pieces - len(children)} 个将分批生成"
                        if pieces > len(children) else "")
                    self.status_message.emit(
                        f"已放置 {substance.name} {grams:.3g} g"
                        f"（{moles:.3g} mol），水中生成 {pieces} 个气泡"
                        f"{pending_note}，单泡半径约 "
                        f"{child_radius * 1000.0:.1f} mm")
                else:
                    self.status_message.emit(
                        f"已放置 {substance.name} {grams:.3g} g"
                        f"（{moles:.3g} mol），投放点在空气中，"
                        "气体散布到空气里（未生成气泡）")
                self._emit_bubbles()
                return

            raise RuntimeError(f"未知物质相态: {substance.phase!r}")
        except Exception as e:
            msg = f"投放 {key} 失败：{e}"
            logger.error(msg)
            self.status_message.emit(msg)

    def _sync_static_solid_inventories(self) -> None:
        groups = {}
        for batch in self._solid_batches:
            phase = str(batch["phase"])
            for cell in batch["remaining"]:
                groups.setdefault((int(cell), phase), []).append(batch)
        for (cell, phase), batches in groups.items():
            actual = max(0.0, float(self.coupled_sim.solid_moles(
                cell, phase).get(phase, 0.0)))
            tracked = sum(
                max(0.0, float(batch["remaining"][cell]))
                for batch in batches)
            if tracked > 1.0e-15:
                scale = actual / tracked
                for batch in batches:
                    batch["remaining"][cell] = max(
                        0.0, float(batch["remaining"][cell])) * scale
            elif actual > 1.0e-15:
                batches[-1]["remaining"][cell] = actual
            else:
                for batch in batches:
                    batch["remaining"][cell] = 0.0

    def _solid_visual_radius(self) -> float:
        """固体颗粒的渲染半径（模拟单位）= 用户设置的化学晶粒半径。

        用户设了等效晶粒半径时，渲染半径不做任何缩放/夹取：画面上看到
        多大，化学里就是多大（物理边界体积也在 add_static_particles 里
        按同一半径缩放）。自动模式没有化学半径可言，沿用物理粒子半径的
        1.35 倍，保证可见。0.05 mm 晶粒在这里约 0.0005 unit，投影后可能
        不足 1 像素，渲染器有 2 px 下限，仍能看到一个小点。
        """
        phys = float(CONFIG.PARTICLE_RADIUS)
        grain_radius_m = float(self.solid_grain_radius_m)
        if grain_radius_m <= 0.0:
            return max(phys * 1.35, 0.008)
        return grain_radius_m / float(CONFIG.METERS_PER_UNIT)

    def _emit_static_solids(self) -> None:
        """把当前仍然可见的固体位置/半径发给渲染器。

        位置来自本进度的 _solid_batches[...]["pos_by_pid"]（落沙沉降维护的
        真源），不再从引擎导出集合里取：一方面引擎行号每帧被 counting_sort
        打乱、与 pid 不对应，另一方面颗粒落下后引擎镜像要等下一帧 sync 才更新，
        直接用 worker 侧的位置才能让"渲染"和"我们写进物理的坐标"严格一致。
        """
        if not self._solid_batches:
            self.static_solids_updated.emit(
                np.zeros((0, 3), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros(0, dtype=bool))
            return
        self._sync_static_solid_inventories()
        visible_positions = []
        visible_radii = []
        visible_cells = []
        visible_keys = []
        base_radius = self._solid_visual_radius()
        for batch in self._solid_batches:
            # 火头对固相是按"化学单元 + 物质 key"记的，晶粒只带相名，
            # 所以要经 SOLID_FUEL_BY_PHASE 反查回燃料 key 才能对上火头。
            fuel = combustion.SOLID_FUEL_BY_PHASE.get(str(batch["phase"]))
            fuel_key = fuel.key if fuel is not None else ""
            for pid in batch["ids"]:
                int_pid = int(pid)
                cell = int(batch["cell_by_pid"][int_pid])
                remaining = float(batch["remaining"].get(cell, 0.0))
                initial = float(batch["initial"].get(cell, 0.0))
                fraction = min(1.0, max(0.0, remaining / max(initial, 1e-30)))
                if fraction <= 1.0e-8:
                    continue
                pos = batch["pos_by_pid"].get(int_pid)
                if pos is None:
                    continue
                visible_positions.append(pos)
                visible_radii.append(base_radius * float(np.cbrt(fraction)))
                visible_cells.append(cell)
                visible_keys.append(fuel_key)
        rgb, burning = self.coupled_sim.get_solid_flame_rgb(
            visible_cells, visible_keys)
        self.static_solids_updated.emit(
            np.asarray(visible_positions, dtype=np.float32).reshape(-1, 3),
            np.asarray(visible_radii, dtype=np.float32),
            np.asarray(rgb, dtype=np.float32).reshape(-1, 3),
            np.asarray(burning, dtype=bool))

    @staticmethod
    def _bubble_radius_for_moles(moles: float) -> float:
        """由总摩尔数反推理想气体球半径（模拟单位）。"""
        volume_m3 = max(0.0, float(moles)) * GAS_MOLAR_VOLUME_L / 1000.0
        radius_m = float(np.cbrt(
            3.0 * volume_m3 / (4.0 * math.pi)))
        return radius_m / float(CONFIG.METERS_PER_UNIT)

    def _water_surface_y(self) -> Optional[float]:
        """流体粒子的最高点；无流体时返回 None（此时不应有气泡）。"""
        mesh_system = self._require_mesh()
        n_fluid = int(getattr(mesh_system, "current_particle_num", 0))
        if n_fluid <= 0:
            return None
        ys = np.asarray(
            mesh_system.particle_positions[:n_fluid, 1], dtype=np.float64)
        finite = ys[np.isfinite(ys)]
        if finite.size == 0:
            return None
        return float(np.max(finite))

    def _bubble_piece_count(self, moles: float) -> int:
        radius = self._bubble_radius_for_moles(moles)
        return max(1, int(math.ceil(
            (radius / self.BUBBLE_MAX_RADIUS) ** 3)))

    def _make_bubble_cluster(self, anchor: np.ndarray, cell: int,
                             components: Dict[str, float],
                             age: float = 0.0, start: int = 0,
                             limit: Optional[int] = None,
                             planned_pieces: Optional[int] = None,
                             piece_components: Optional[Dict[str, float]] = None
                             ) -> List[Dict]:
        """把一份气体拆成总摩尔数守恒、单泡不超上限的一簇气泡。"""
        positive = {
            str(name): max(0.0, float(moles))
            for name, moles in components.items()
            if float(moles) > 0.0
        }
        pieces = (self._bubble_piece_count(sum(positive.values(), 0.0))
                  if planned_pieces is None
                  else max(1, int(planned_pieces)))
        if piece_components is None:
            total = sum(positive.values(), 0.0)
            if total <= 1.0e-12:
                return []
            child_components = {
                name: moles / float(pieces) for name, moles in positive.items()
            }
        else:
            child_components = {
                str(name): max(0.0, float(moles))
                for name, moles in piece_components.items()
                if float(moles) > 0.0
            }
            total = sum(child_components.values(), 0.0) * pieces
            if total <= 1.0e-12:
                return []
        start = max(0, int(start))
        count = pieces - start
        if limit is not None:
            count = min(count, max(0, int(limit)))
        if count <= 0:
            return []
        child_radius = self._bubble_radius_for_moles(total / pieces)
        anchor = np.asarray(anchor, dtype=np.float64).copy()

        if pieces == 1:
            positions = [anchor]
        else:
            # 斐波那契球面：子泡中心落在"父球半径 - 子泡半径"的球面上，
            # 所以整簇仍然包络在父球内，不会因拆泡而炸出容器。
            cluster_radius = max(
                0.0, self._bubble_radius_for_moles(total) - child_radius)
            golden_angle = math.pi * (3.0 - math.sqrt(5.0))
            positions = []
            for i in range(start, start + count):
                z = 1.0 - 2.0 * (i + 0.5) / float(pieces)
                radial = math.sqrt(max(0.0, 1.0 - z * z))
                theta = golden_angle * i
                offset = cluster_radius * np.array([
                    radial * math.cos(theta), z, radial * math.sin(theta)
                ])
                positions.append(anchor + offset)

        children = []
        for position in positions:
            self._bubble_serial += 1
            children.append({
                "position": np.asarray(position, dtype=np.float64).copy(),
                "radius": child_radius,
                "cell": int(cell),
                "components": dict(child_components),
                "remaining_components": dict(child_components),
                "age": float(age),
                "phase": float(self._bubble_serial) * 0.73,
            })
        return children

    def _queue_bubble_cluster(self, anchor: np.ndarray, cell: int,
                              components: Dict[str, float],
                              age: float = 0.0) -> Tuple[List[Dict], int]:
        positive = {
            str(name): max(0.0, float(moles))
            for name, moles in components.items()
            if float(moles) > 0.0
        }
        pieces = self._bubble_piece_count(sum(positive.values(), 0.0))
        slots = max(0, self.BUBBLE_ACTIVE_LIMIT - len(self._bubbles))
        count = min(pieces, self.BUBBLE_BATCH_LIMIT, slots)
        children = self._make_bubble_cluster(
            anchor, cell, positive, age=age, limit=count)
        if count < pieces:
            self._pending_bubble_clusters.append({
                "anchor": np.asarray(anchor, dtype=np.float64).copy(),
                "cell": int(cell),
                "remaining_components": {
                    name: moles * (pieces - count) / float(pieces)
                    for name, moles in positive.items()
                },
                "piece_components": {
                    name: moles / float(pieces)
                    for name, moles in positive.items()
                },
                "age": float(age),
                "pieces": pieces,
                "next": count,
            })
        return children, pieces

    def _release_pending_bubble_clusters(self, surface_y: float) -> None:
        while (self._pending_bubble_clusters
               and len(self._bubbles) < self.BUBBLE_ACTIVE_LIMIT):
            cluster = self._pending_bubble_clusters[0]
            slots = self.BUBBLE_ACTIVE_LIMIT - len(self._bubbles)
            count = min(slots, self.BUBBLE_BATCH_LIMIT,
                        cluster["pieces"] - cluster["next"])
            children = self._make_bubble_cluster(
                cluster["anchor"], cluster["cell"],
                cluster["remaining_components"], age=cluster["age"],
                start=cluster["next"], limit=count,
                planned_pieces=cluster["pieces"],
                piece_components=cluster["piece_components"])
            if not children:
                self._pending_bubble_clusters.pop(0)
                continue
            self._constrain_bubble_cluster(children, surface_y)
            self._bubbles.extend(children)
            remaining_before = cluster["pieces"] - cluster["next"]
            cluster["next"] += len(children)
            remaining_fraction = (
                (cluster["pieces"] - cluster["next"])
                / float(remaining_before))
            for name in cluster["remaining_components"]:
                cluster["remaining_components"][name] = max(
                    0.0, cluster["remaining_components"][name]
                    * remaining_fraction)
            if cluster["next"] >= cluster["pieces"]:
                self._pending_bubble_clusters.pop(0)

    def _constrain_bubble_cluster(self, children: List[Dict],
                                  surface_y: float) -> None:
        mesh_system = self._require_mesh()
        minimum_radius = max(float(CONFIG.PARTICLE_RADIUS) * 1.5, 0.008)
        for child in children:
            pos = child["position"]
            radius = max(minimum_radius, float(child["radius"]))
            pos[0] = float(np.clip(
                pos[0], mesh_system.boundary_min[0] + radius,
                mesh_system.boundary_max[0] - radius))
            pos[2] = float(np.clip(
                pos[2], mesh_system.boundary_min[2] + radius,
                mesh_system.boundary_max[2] - radius))
            pos[1] = min(float(surface_y) - radius - 1.0e-6,
                         max(float(mesh_system.boundary_min[1]) + radius,
                             float(pos[1])))

    def _sync_bubble_inventories(self) -> Dict[Tuple[int, str], float]:
        groups = {}
        tracked_gas = list(self._bubbles) + list(
            self._pending_bubble_clusters)
        for gas in tracked_gas:
            cell = int(gas["cell"])
            for name in gas["remaining_components"]:
                groups.setdefault((cell, str(name)), []).append(gas)
        inventories = {}
        for (cell, name), gas_items in groups.items():
            if cell not in inventories:
                inventories[cell] = self.coupled_sim.gas_moles(cell)
            actual = max(0.0, float(inventories[cell].get(name, 0.0)))
            tracked = sum(
                max(0.0, float(gas["remaining_components"][name]))
                for gas in gas_items)
            if tracked > 1.0e-15:
                # 只缩不涨：气泡到水面破散后，单元里会留下"已排到空气中"的
                # 不可见库存；若强行把它摊回存活气泡，幸存气泡就会无限变大。
                scale = min(1.0, actual / tracked)
                for gas in gas_items:
                    gas["remaining_components"][name] = max(
                        0.0,
                        float(gas["remaining_components"][name])) * scale
                    if "piece_components" in gas:
                        gas["piece_components"][name] = max(
                            0.0, float(gas["piece_components"][name])) * scale
            elif actual <= 1.0e-15:
                for gas in gas_items:
                    gas["remaining_components"][name] = 0.0
                    if "piece_components" in gas:
                        gas["piece_components"][name] = 0.0
        return {
            key: sum(max(0.0, float(gas["remaining_components"][key[1]]))
                     for gas in gas_items)
            for key, gas_items in groups.items()
        }

    def _spawn_bubbles_for_inventory(
            self, surface_y: float,
            tracked: Optional[Dict[Tuple[int, str], float]] = None) -> None:
        """化学层新生气体（分解/析出）→ 可见气泡。

        只把"单元实际库存 − 已在气泡/待生成簇里登记的量"当作新气体，
        因此手动投放（投放时已经同步建泡）不会被重复生成。气体量不到
        一个最小气泡（半径 0.008 模拟单位）时先攒着，避免每帧刷小泡。
        干单元或水面以上的气体直接排进顶空，不生成水下气泡。
        """
        inventories = getattr(self.coupled_sim, "_gas_comp_moles", None)
        if inventories is None:
            return
        if tracked is None:
            tracked = self._sync_bubble_inventories()
        minimum_radius = max(float(CONFIG.PARTICLE_RADIUS) * 1.5, 0.008)
        min_moles = max(
            1.0e-9,
            (4.0 / 3.0) * math.pi * (
                minimum_radius * float(CONFIG.METERS_PER_UNIT)) ** 3
            * 1000.0 / GAS_MOLAR_VOLUME_L)
        counts = getattr(
            getattr(self.coupled_sim, "chem_field", None), "cell_counts", None)
        center = getattr(self.coupled_sim, "cell_center", None)
        vent = getattr(self.coupled_sim, "vent_gas", None)
        if center is None:
            return
        for cell, inventory in enumerate(inventories):
            excess = {}
            for name, moles in inventory.items():
                extra = float(moles) - float(tracked.get((cell, str(name)), 0.0))
                if extra > 0.0:
                    excess[str(name)] = extra
            if not excess:
                continue
            if sum(excess.values()) < min_moles:
                continue
            anchor = np.asarray(center(cell), dtype=np.float64)
            dry = (counts is not None
                   and int(counts[cell]) <= 0)
            above = float(anchor[1]) >= float(surface_y) - minimum_radius
            if dry or above:
                if vent is not None:
                    vent(int(cell), excess)
                continue
            children, _pieces = self._queue_bubble_cluster(
                anchor, int(cell), excess)
            if not children:
                continue
            self._constrain_bubble_cluster(children, surface_y)
            self._bubbles.extend(children)

    def _vent_bubble(self, bubble: Dict) -> None:
        """气泡破散进空气：把它的剩余气体从化学单元库存里正式扣掉。

        不扣的话，气泡到水面消失后气体仍留在单元里，下一帧
        `_sync_bubble_inventories` 会把它当成"不可见库存"永远滞留在账上。
        SimpleNamespace 测试替身没有 vent_gas，此时只清气泡账，不碰库存。
        """
        vent = getattr(self.coupled_sim, "vent_gas", None)
        remaining = {
            str(name): float(moles)
            for name, moles in bubble["remaining_components"].items()
            if float(moles) > 0.0
        }
        if vent is not None and remaining:
            vent(int(bubble["cell"]), remaining)
        for name in list(bubble["remaining_components"]):
            bubble["remaining_components"][name] = 0.0

    def _bubble_cell_for_position(self, position, fallback: int) -> int:
        """气泡当前所在化学单元；没有映射能力时保持原单元。"""
        mapper = getattr(self.coupled_sim, "_position_to_cell_id", None)
        if mapper is None:
            return int(fallback)
        try:
            cell = int(mapper(
                np.asarray(position, dtype=np.float64).reshape(1, 3))[0])
        except Exception as e:
            logger.warning("气泡单元映射失败，保持原单元 %s: %s", fallback, e)
            return int(fallback)
        return cell

    def _push_gas_transfer_areas(self, area_by_cell: Dict[int, float]) -> None:
        """把可见气泡的液侧表面积交给化学层（m²，物理单位）。

        SimpleNamespace 测试替身没有该接口时直接跳过；真实耦合系统里
        未列出的单元面积会被清零（没有气泡 = 没有气液界面）。
        """
        setter = getattr(self.coupled_sim, "set_gas_transfer_areas", None)
        if setter is None:
            return
        setter({
            int(cell): float(area)
            for cell, area in area_by_cell.items() if area > 0.0
        })

    def _emit_bubbles(self) -> None:
        self._sync_bubble_inventories()
        positions = []
        radii = []
        area_by_cell: Dict[int, float] = {}
        meters_per_unit = float(
            getattr(CONFIG, "METERS_PER_UNIT", 0.1))
        minimum_radius = max(float(CONFIG.PARTICLE_RADIUS) * 1.5, 0.008)
        surface_y = self._water_surface_y()
        submerged = []
        for bubble in self._bubbles:
            remaining = sum(bubble["remaining_components"].values())
            if remaining <= 1.0e-12:
                continue
            bubble["radius"] = max(
                minimum_radius, self._bubble_radius_for_moles(remaining))
            # 没水或泡顶已露出水面：气体视为已散布进空气，不再渲染气泡。
            if (surface_y is None
                    or float(bubble["position"][1]) + bubble["radius"]
                    >= surface_y + 1.0e-9):
                self._vent_bubble(bubble)
                continue
            submerged.append(bubble)
            positions.append(bubble["position"])
            radii.append(bubble["radius"])
            radius_m = float(bubble["radius"]) * meters_per_unit
            area = 4.0 * math.pi * radius_m * radius_m
            cell = int(bubble["cell"])
            area_by_cell[cell] = area_by_cell.get(cell, 0.0) + area
        self._bubbles = submerged
        self._push_gas_transfer_areas(area_by_cell)
        self.gas_bubbles_updated.emit(
            np.asarray(positions, dtype=np.float32).reshape(-1, 3),
            np.asarray(radii, dtype=np.float32))

    def _step_bubbles(self, dt: float) -> None:
        if dt <= 0.0:
            self._emit_bubbles()
            return
        tracked = self._sync_bubble_inventories()
        surface_y = self._water_surface_y()
        if surface_y is None:
            # 没有水就没有气泡；气体库存保留在化学场里，但不渲染成泡泡。
            self._bubbles = []
            self._pending_bubble_clusters = []
            self._emit_bubbles()
            return

        # 后续气体注入可能让某个气泡长大到上限；先按体积守恒拆成一簇，
        # 再执行本帧上浮，避免"生成一个巨大的气泡"。
        expanded = []
        for bubble in self._bubbles:
            remaining = sum(bubble["remaining_components"].values())
            if remaining <= 1.0e-12:
                continue
            target = self._bubble_radius_for_moles(remaining)
            if target > self.BUBBLE_MAX_RADIUS * (1.0 + 1.0e-6):
                children, _pieces = self._queue_bubble_cluster(
                    bubble["position"], bubble["cell"],
                    bubble["remaining_components"], age=bubble["age"])
                expanded.extend(children)
            else:
                expanded.append(bubble)
        self._bubbles = expanded
        self._release_pending_bubble_clusters(surface_y)
        # 化学步新生成的气体（分解/析出）在本帧变成可见气泡或直接排入顶空。
        spawn = getattr(self, "_spawn_bubbles_for_inventory", None)
        if spawn is not None:
            spawn(surface_y, tracked)

        mesh_system = self._require_mesh()
        bmin = np.asarray(mesh_system.boundary_min, dtype=np.float64)
        bmax = np.asarray(mesh_system.boundary_max, dtype=np.float64)
        minimum_radius = max(float(CONFIG.PARTICLE_RADIUS) * 1.5, 0.008)
        survivors = []
        for bubble in self._bubbles:
            bubble["age"] += dt
            pos = bubble["position"]
            remaining = sum(bubble["remaining_components"].values())
            if remaining <= 1.0e-12:
                continue
            radius = max(minimum_radius,
                         self._bubble_radius_for_moles(remaining))
            bubble["radius"] = radius
            surface_limit = float(surface_y) - radius
            if float(pos[1]) >= surface_limit - 1.0e-9:
                # 泡顶抵达水面：破散到空气中，化学库存同步扣减。
                self._vent_bubble(bubble)
                continue
            speed_mps = min(
                0.65, 0.10 + 1.2 * math.sqrt(
                    radius * float(CONFIG.METERS_PER_UNIT)))
            speed = speed_mps / float(CONFIG.METERS_PER_UNIT)
            pos[1] = min(surface_limit, pos[1] + speed * dt)
            if pos[1] >= surface_limit - 1.0e-9:
                # 泡顶抵达水面：破散到空气中，而不是贴在容器顶盖上。
                self._vent_bubble(bubble)
                continue
            wobble = 0.018 * math.sin(bubble["age"] * 3.1 + bubble["phase"])
            pos[0] = float(np.clip(pos[0] + wobble * dt,
                                   bmin[0] + radius, bmax[0] - radius))
            pos[2] = float(np.clip(
                pos[2] + 0.012 * math.cos(bubble["age"] * 2.7
                                          + bubble["phase"]) * dt,
                bmin[2] + radius, bmax[2] - radius))
            # 上浮跨越化学单元：气泡的气体库存必须跟着它走，否则气体会在
            # 原单元（可能已无水）被动力学消耗，而它其实在一个新单元里冒泡。
            new_cell = self._bubble_cell_for_position(
                pos, int(bubble["cell"]))
            old_cell = int(bubble["cell"])
            if new_cell != old_cell:
                relocate = getattr(
                    self.coupled_sim, "relocate_gas_inventory", None)
                if relocate is not None:
                    relocate([
                        (str(name), old_cell, new_cell, float(moles))
                        for name, moles in bubble["remaining_components"].items()
                        if float(moles) > 0.0
                    ])
                bubble["cell"] = new_cell
            survivors.append(bubble)
        self._bubbles = survivors
        self._emit_bubbles()

    def _step_solids(self, dt: float) -> None:
        """固体"落沙"步：失去支撑的颗粒在重力下沉降，并把新位置同步进物理。

        每一帧做三件事：
          1. 在 worker 里对存活颗粒做重力 + 支撑 + 堆叠沉降（_settle_solids）；
          2. 颗粒跨化学单元时同步迁移固相库存，水源变化后才会参与反应；
          3. 把新位置写进 Taichi 求解器的静止固体边界粒子，让水对落下的颗粒
             绕流（move_static_particles），然后刷新渲染。
        没有固体批次时直接返回，不创建任何 kernel/开销。
        """
        if not self._solid_batches:
            return
        self._sync_static_solid_inventories()
        if dt > 0.0:
            self._settle_solids(dt)
        self._emit_static_solids()

    def _migrate_solid_cell_inventory(self) -> None:
        """颗粒落到新化学单元后，把对应的固相库存也搬过去。

        化学只对"含粒子的单元"求平衡；库存不跟着固体走时，固体掉进水里
        后，它的库存仍留在原投放单元（往往在空气中），于是永远不参与反应。
        这里按每个存活 pid 的新位置重算化学单元，再按 pid 数把该单元的
        剩余量/初始量按比例拆分到新单元，保持"总摩尔数不变 + 质量分数不变"。
        """
        transfers = []
        for batch in self._solid_batches:
            pos_map = batch["pos_by_pid"]
            cell_map = batch["cell_by_pid"]
            old_remaining = batch["remaining"]
            old_initial = batch["initial"]
            phase = str(batch["phase"])

            alive_pids = []
            alive_old_cells = []
            for pid in batch["ids"]:
                int_pid = int(pid)
                old_cell = int(cell_map[int_pid])
                remaining = float(old_remaining.get(old_cell, 0.0))
                initial = float(old_initial.get(old_cell, 0.0))
                if initial <= 0.0 or remaining / initial <= 1.0e-8:
                    continue
                pos = pos_map.get(int_pid)
                if pos is None:
                    continue
                alive_pids.append(int_pid)
                alive_old_cells.append(old_cell)

            if not alive_pids:
                batch["remaining"] = {}
                batch["initial"] = {}
                continue

            positions = np.asarray(
                [pos_map[pid] for pid in alive_pids], dtype=np.float64)
            new_cells = self.coupled_sim._position_to_cell_id(positions)
            by_old = {}
            for pid, old_cell, new_cell in zip(
                    alive_pids, alive_old_cells, new_cells):
                by_old.setdefault(int(old_cell), []).append(
                    (int(pid), int(new_cell)))

            new_remaining = {}
            new_initial = {}
            for old_cell, items in by_old.items():
                total = float(len(items))
                counts = {}
                for _pid, new_cell in items:
                    counts[new_cell] = counts.get(new_cell, 0) + 1
                remaining = float(old_remaining.get(old_cell, 0.0))
                initial = float(old_initial.get(old_cell, 0.0))
                for new_cell, count in counts.items():
                    share = float(count) / total
                    rem_share = remaining * share
                    ini_share = initial * share
                    new_remaining[new_cell] = (
                        new_remaining.get(new_cell, 0.0) + rem_share)
                    new_initial[new_cell] = (
                        new_initial.get(new_cell, 0.0) + ini_share)
                    if new_cell != old_cell and rem_share > 0.0:
                        transfers.append(
                            (phase, old_cell, new_cell, rem_share))
                for pid, new_cell in items:
                    cell_map[pid] = new_cell

            batch["remaining"] = new_remaining
            batch["initial"] = new_initial

        if transfers:
            self.coupled_sim.relocate_solid_inventory(transfers)

    def _settle_solids(self, dt: float) -> None:
        """对全部存活固体颗粒做一次"落沙"沉降：重力下落 + 侧向滑塌。

        模型：
        - 竖直：按重力积分、封顶到 SOLID_TERMINAL_SPEED；下方有其它存活
          颗粒或地板就停在支撑面，触底即停，大 dt 也不会穿透。
        - 侧向：在 8 个水平方向、1×spacing 处探测目标落点；目标支撑面比
          当前低出 SOLID_SLIDE_DROP×spacing 以上时，朝最低方向侧移，单帧
          不超过半格。底部溶解出空洞后上层会向侧面塌，而不是悬空竖直下坠；
          平坦料面和一层台阶不触发（阈值 > 1 格），不会无故乱滑。
        - 支撑查询用空间桶（桶宽 = spacing，扫 3×3），每颗只查附近，
          颗粒多时是 O(N) 而不是 O(N²)。
        """
        mesh_system = self._require_mesh()
        bmin = np.asarray(mesh_system.boundary_min, dtype=np.float64)
        bmax = np.asarray(mesh_system.boundary_max, dtype=np.float64)
        spacing = float(getattr(mesh_system, 'particle_spacing',
                                CONFIG.PARTICLE_SPACING))
        radius = float(CONFIG.PARTICLE_RADIUS)
        floor_y = float(bmin[1]) + self.SPAWN_CLEARANCE * radius
        min_y = float(bmin[1]) + radius
        top_limit = float(bmax[1]) - radius
        horiz2 = (self.SOLID_SUPPORT_HORIZ * spacing) ** 2
        # 侧滑不能把颗粒推出墙粒子层：沿用出生点同一套墙距。
        margin = self._spawn_wall_margin()
        x_min = float(bmin[0]) + margin
        x_max = float(bmax[0]) - margin
        z_min = float(bmin[2]) + margin
        z_max = float(bmax[2]) - margin
        # 已溶解颗粒的"坟场"：挪到域外一拳的角落。网格会把它们钳进边角单元，
        # 但它到任何水的距离都远大于支撑半径，于是完全不参与邻域求和。这样做
        # 是为了防止上层的存活颗粒落到"已死颗粒的原位"时两者边界粒子重合，
        # 让附近水的边界密度虚高一倍、无端乱跳。
        grave = bmin - 0.5

        moves = {}            # pid -> 新世界坐标（活颗粒沉降 + 死颗粒下葬）
        grains = []
        for batch in self._solid_batches:
            pos_map = batch["pos_by_pid"]
            vel_map = batch["vel_by_pid"]
            for pid in batch["ids"]:
                int_pid = int(pid)
                cell = int(batch["cell_by_pid"][int_pid])
                remaining = float(batch["remaining"].get(cell, 0.0))
                initial = float(batch["initial"].get(cell, 0.0))
                if remaining / max(initial, 1e-30) <= 1.0e-8:
                    cur = pos_map.get(int_pid)
                    if cur is None or not np.allclose(cur, grave, atol=1e-6):
                        pos_map[int_pid] = grave.copy()
                        moves[int_pid] = grave
                    continue
                grains.append([batch, int_pid, cell,
                               float(vel_map.get(int_pid, 0.0))])

        if grains:
            # 按当前 y 升序，保证每颗颗粒结算支撑时，正下方那颗都已算完。
            grains.sort(key=lambda g: (
                float(g[0]["pos_by_pid"][g[1]][1]), int(g[1])))
            g_acc = float(CONFIG.GRAVITY)
            term = self.SOLID_TERMINAL_SPEED
            probe = spacing * float(self.SOLID_SLIDE_PROBE)
            slide_step_max = 0.5 * spacing
            slide_drop = float(self.SOLID_SLIDE_DROP) * spacing
            inv_cell = 1.0 / max(spacing, 1.0e-12)
            bucket = {}
            directions = []
            for di in (-1.0, 0.0, 1.0):
                for dj in (-1.0, 0.0, 1.0):
                    if di == 0.0 and dj == 0.0:
                        continue
                    norm = math.hypot(di, dj)
                    directions.append((di / norm, dj / norm))

            def _key(x, z):
                return (int(math.floor(x * inv_cell)),
                        int(math.floor(z * inv_cell)))

            def _register(x, z, y):
                bucket.setdefault(_key(x, z), []).append((x, z, y))

            def _support_at(x, z, y_limit):
                """(x,z) 处不高于 y_limit 的最高支撑面。"""
                ix, iz = _key(x, z)
                best = floor_y
                for ox in (-1, 0, 1):
                    for oz in (-1, 0, 1):
                        for sx, sz, sy in bucket.get((ix + ox, iz + oz), ()):
                            if (x - sx) ** 2 + (z - sz) ** 2 < horiz2:
                                cand = sy + spacing
                                # 只认"顶面不高于 y_limit"的支撑：正常点阵里
                                # 正下方那颗的顶面正好等于本颗粒 y（等于放行），
                                # 下落中的更低（放行）；异常重合的高个子不能把
                                # 本颗粒往上顶，直接忽略。
                                if best < cand <= y_limit + 1.0e-6:
                                    best = cand
                return best

            for batch, int_pid, cell, vy in grains:
                pos = batch["pos_by_pid"][int_pid]
                x0 = float(pos[0])
                y = float(pos[1])
                z0 = float(pos[2])
                x = x0
                z = z0
                rest_y = _support_at(x, z, y)

                # 侧滑：找 8 个方向里支撑面最低的一个；只有比当前支撑面
                # 低出阈值（> 一格）才挪，平地与一层台阶保持稳定。
                lowest = rest_y
                slide_dir = None
                for dx, dz in directions:
                    tx = x + dx * probe
                    tz = z + dz * probe
                    if tx < x_min or tx > x_max or tz < z_min or tz > z_max:
                        continue
                    target_rest = _support_at(tx, tz, y)
                    if target_rest < lowest:
                        lowest = target_rest
                        slide_dir = (dx, dz)
                if slide_dir is not None and rest_y - lowest > slide_drop:
                    step = min(self.SOLID_SLIDE_SPEED * dt, slide_step_max)
                    x = float(np.clip(x + slide_dir[0] * step, x_min, x_max))
                    z = float(np.clip(z + slide_dir[1] * step, z_min, z_max))
                    rest_y = _support_at(x, z, y)

                vy -= g_acc * dt
                if vy < -term:
                    vy = -term
                new_y = y + vy * dt
                if new_y < rest_y:
                    new_y = rest_y
                    vy = 0.0
                if new_y < min_y:
                    new_y = min_y
                    vy = 0.0
                if new_y > top_limit:
                    new_y = top_limit
                    vy = 0.0
                if (abs(new_y - y) > 1.0e-9
                        or abs(x - x0) > 1.0e-12
                        or abs(z - z0) > 1.0e-12):
                    new_pos = np.array([x, new_y, z], dtype=np.float64)
                    batch["pos_by_pid"][int_pid] = new_pos
                    moves[int_pid] = new_pos
                batch["vel_by_pid"][int_pid] = vy
                _register(x, z, new_y)

        if moves:
            if not hasattr(mesh_system, 'move_static_particles'):
                raise RuntimeError(
                    "当前物理后端不支持移动静止固体边界粒子"
                    "（落沙沉降需要 Taichi 后端）。")
            mesh_system.move_static_particles(moves)

        # 位置已经定稿：把随之下沉的固相库存从旧单元搬到新单元。
        # 即使本帧没有位移也走一次，保证 cell_by_pid 始终对应当前位置。
        self._migrate_solid_cell_inventory()

    # ------------------------------------------------------------------
    # 粒子生成：指定数量的近立方点阵 + 就地堆叠
    # ------------------------------------------------------------------
    # 间距 = PARTICLE_SPACING = 2r（supportRadius 的一半，与 FluidBlock 采样
    # 密度一致），N 个粒子按最接近立方体的方式排布，例如 8 -> 2x2x2、
    # 1000 -> 10x10x10。空场第一次落点离地板 SPAWN_CLEARANCE*r。
    #
    # 为什么不是贴地 1r：Bender2019 的边界体积图只在 0 < SDF < h 的壳层里
    # 给密度贡献体积，1r 出生时首帧密度虚高数倍，DFSPH 压力把整片水打成
    # 喷泉。实测 13500 粒子、底面贴地出生：max|v|=16.5 m/s、maxY 顶到 2.39 m
    # 的盒盖、3000 帧里 2294 帧超速；底面抬到 h=4r 后 maxY 0.19 m。
    SPAWN_CLEARANCE = 4.0    # 出生底面离地板的最小高度（以半径为单位的 h）

    # 超限按体积守恒拆簇；单帧/活跃数量仅用于有界分批释放。
    # 1 unit = 0.1 m，所以 0.06 unit ≈ 6 mm 半径（直径约 1.2 cm）。
    BUBBLE_MAX_RADIUS = 0.06
    BUBBLE_BATCH_LIMIT = 256
    BUBBLE_ACTIVE_LIMIT = 1024

    # 固体"落沙"沉降参数（模拟单位：1 unit = METERS_PER_UNIT 米）。
    # 重力在 _settle_solids 里运行时读 CONFIG.GRAVITY（≈98.1 unit/s²，与物理
    # 引擎同款）；下落速度封顶到 0.3 m/s 左右，呈现固体块在水里缓慢下沉、
    # 而非自由落体的观感。这些常量刻意不碰 CONFIG，免得 CONFIG 导入失败时
    # 类定义期就 NameError、把整个 GUI 模块带崩。
    SOLID_TERMINAL_SPEED = 3.0        # unit/s ≈ 0.3 m/s
    # 支撑的水平作用范围（以 spacing 为单位，< 1 以排除同层左右邻）。
    SOLID_SUPPORT_HORIZ = 0.8
    # 侧滑：在 8 个水平方向、1×spacing 处探测目标落点。目标支撑面比当前
    # 低出 SOLID_SLIDE_DROP×spacing 以上才滑；阈值 > 1 使"一层台阶"保持
    # 稳定，不会把整块料瞬间摊成一粒厚的薄饼，但溶解出两格以上的空洞时
    # 上层会向侧面塌。侧移速度封顶 0.12 m/s、单帧不超过半格。
    SOLID_SLIDE_PROBE = 1.0
    SOLID_SLIDE_DROP = 1.02
    SOLID_SLIDE_SPEED = 1.2           # unit/s ≈ 0.12 m/s

    # 侧墙安全间距。实测（Taichi/Akinci2012 边界粒子，+x 墙层在 x=0.78，
    # 静止密度 1000、容器中心孤立粒子 254）出生密度随"到墙粒子层的距离"
    # 变化：1r→2768、2r→1273、3r→592、4r→510。旧 clip 值 bmax-radius 恰好
    # 是 1r，而空场点击的落点就在前墙面上，于是点阵外沿压在墙粒子层上：
    # 实测 8 个粒子 spawn rho_max=3747、第一步 max|v|=738 m/s，整团飞出容器。
    # Taichi 墙块厚 2r、墙粒子层在 AABB 面内缩 2r，所以从面算起要留 2r+3r。
    SPAWN_WALL_CLEARANCE = 3.0   # 到墙粒子层的最小距离（以半径为单位）
    SPAWN_WALL_INSET = 2.0       # 墙粒子层相对容器 AABB 面的内缩（以半径为单位）

    # 每块灌注的粒子数上限（按整层取整，实际值可能略大）。
    # 单块越小越温和；块间跑 SPAWN_SETTLE_STEPS 帧物理让它落定。
    SPAWN_CHUNK_TARGET = 2000
    SPAWN_SETTLE_STEPS = 20
    # 单次请求的粒子数上限。实测（真实 MeshSystem + 真 add_particles 路径）：
    #   20000 个一次灌注 = 1~2 s，水面最高被顶到 0.4 m，没有粒子出界；
    #   30000~40000 个仍有局部 3~4×密度0 的瞬态；
    #   50000 个会在静置几百帧后失控（max|v|=55 m/s、粒子顶到 2.4 m 盒盖、
    #   有粒子跑出容器）。这个上限取在实测安全区的上沿，再多请分多次点击。
    SPAWN_MAX_COUNT = 20000

    def _spawn_wall_margin(self) -> float:
        """粒子中心到容器 AABB 面的最小距离（米），点阵足迹整体不得越界。

        按 Taichi 墙粒子层的真实位置取（面内缩 2r）再加 3r 安全距离。
        CPU 后端的墙面就在 AABB 面上，这个值只是更保守一些。
        """
        radius = float(CONFIG.PARTICLE_RADIUS)
        return (self.SPAWN_WALL_INSET + self.SPAWN_WALL_CLEARANCE) * radius

    def _lattice_plan(self, count: int, mesh_system) -> Tuple[int, float]:
        """返回正方点阵的每层边长 n_xy 与半宽 half（米）。

        放不进容器时先摊平（层数换面积），再放不进就明确失败。
        大批量灌注需要整批共用的足迹，所以单独抽出来。
        """
        spacing = float(getattr(mesh_system, 'particle_spacing',
                                CONFIG.PARTICLE_SPACING))
        margin = self._spawn_wall_margin()
        bmin = np.asarray(mesh_system.boundary_min, dtype=np.float64)
        bmax = np.asarray(mesh_system.boundary_max, dtype=np.float64)
        count = int(count)

        n_xy = max(1, int(np.ceil(count ** (1.0 / 3.0))))
        while n_xy ** 3 < count:
            n_xy += 1
        half = 0.5 * (n_xy - 1) * spacing

        max_half_x = 0.5 * (bmax[0] - bmin[0]) - margin
        max_half_z = 0.5 * (bmax[2] - bmin[2]) - margin
        if half > max_half_x or half > max_half_z:
            n_xy = int(np.ceil(np.sqrt(count)))
            half = 0.5 * (n_xy - 1) * spacing
            if half > max_half_x or half > max_half_z:
                raise RuntimeError(
                    f"{count} 个粒子放不进容器：单层需要 "
                    f"{2 * half:.2f}×{2 * half:.2f} m，扣除侧墙安全间距后"
                    f"只有 {2 * max_half_x:.2f}×{2 * max_half_z:.2f} m"
                    f"（容器 {bmax[0] - bmin[0]:.2f}×"
                    f"{bmax[2] - bmin[2]:.2f} m）")
        return n_xy, half

    def _build_lattice_particles(self, mesh_system, anchor: np.ndarray,
                                 count: int,
                                 n_xy: Optional[int] = None,
                                 include_static: bool = False) -> np.ndarray:
        """在 anchor 处生成恰好 count 个粒子（间距 2r 的点阵），返回坐标。

        落点规则：
        - 底面高度不低于 bmin + 4r（见 SPAWN_CLEARANCE）。
        - x/z 足迹整体离侧墙至少 SPAWN_WALL_INSET+SPAWN_WALL_CLEARANCE 个半径
          （见 _spawn_wall_margin）：空场点击的落点就在墙面上，贴墙出生会与
          边界粒子重叠，首帧密度暴涨后被压力弹飞。
        - 只认"本批足迹内"的料堆顶。以前回看半宽 + 1 个间距，会把刚生成、
          还在下落的那一批也算成料堆：连续快速点击时出生点一次比一次高
          （实测 25 次点击爬到 0.46 m），最后几批从高处砸进水里，水面
          连续喷出粒子。
        - 出生前检查与现有粒子的最小间距，必要时整批上抬。完全重合的两个
          粒子会让核函数除零（NaN），邻域搜索随后卡死。

        n_xy 由调用方给出时（大批量灌注），本批沿用整批的足迹，
        只改变层数，这样每块都是一张薄板而不是一个独立的立方体。
        """
        spacing = float(getattr(mesh_system, 'particle_spacing',
                                CONFIG.PARTICLE_SPACING))
        radius = float(CONFIG.PARTICLE_RADIUS)
        bmin = np.asarray(mesh_system.boundary_min, dtype=np.float64)
        bmax = np.asarray(mesh_system.boundary_max, dtype=np.float64)
        count = int(count)

        if n_xy is None:
            n_xy, _ = self._lattice_plan(count, mesh_system)
        n_layers = int(np.ceil(count / float(n_xy * n_xy)))
        half = 0.5 * (n_xy - 1) * spacing
        margin = self._spawn_wall_margin()

        cx = float(np.clip(anchor[0], bmin[0] + margin + half,
                           bmax[0] - margin - half))
        cz = float(np.clip(anchor[2], bmin[2] + margin + half,
                           bmax[2] - margin - half))

        base_y = float(bmin[1] + self.SPAWN_CLEARANCE * radius)
        max_base = float(bmax[1] - radius - (n_layers - 1) * spacing)
        if base_y > max_base:
            raise RuntimeError(
                f"{count} 个粒子叠起来 {n_layers} 层，超出容器高度")

        n = int(getattr(mesh_system, 'current_particle_num', 0))
        pos = mesh_system.particle_positions[:n] if n > 0 else None
        if include_static:
            n_static = int(getattr(mesh_system, 'static_particle_count', 0))
            if n_static > 0:
                static_pos = mesh_system.static_particle_positions[:n_static]
                pos = (static_pos if pos is None else
                       np.concatenate((pos, static_pos), axis=0))
        if pos is not None:
            # 引擎缓冲是 float32；只取 x/z 做足迹筛选、y 做最大值，
            # 不整块转 float64（1M 粒子时要多分配 24 MB）。
            px = pos[:, 0].astype(np.float64)
            pz = pos[:, 2].astype(np.float64)
            py = pos[:, 1].astype(np.float64)
            near = np.abs(px - cx) <= half + radius
            near &= np.abs(pz - cz) <= half + radius
            near &= py > bmin[1] - 0.5
            if np.any(near):
                base_y = max(base_y, float(py[near].max()) + spacing)
                if base_y > max_base:
                    raise RuntimeError(
                        f"料堆顶已经到 {base_y:.2f} m，这批 {count} 个粒子"
                        f"（{n_layers} 层）放不下")

            # 与现有粒子的重叠规避：本批体积内出现任何粒子就把整批上抬。
            for _ in range(12):
                win = np.abs(px - cx) <= half + spacing
                win &= np.abs(pz - cz) <= half + spacing
                win &= py >= base_y - 0.75 * spacing
                win &= py <= base_y + (n_layers - 1) * spacing + 0.75 * spacing
                if not np.any(win):
                    break
                base_y += 0.5 * spacing
                if base_y > max_base:
                    raise RuntimeError(
                        f"{count} 个粒子在该位置与已有粒子重叠，"
                        "上抬后超出容器高度")

        # y 轴最慢 → 截断 count 时先填满每层，最后一层留残缺。
        offsets = np.arange(n_xy) * spacing - half
        gy, gx, gz = np.meshgrid(
            np.arange(n_layers) * spacing, offsets, offsets, indexing='ij')
        lattice = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)[:count]
        lattice[:, 0] += cx
        lattice[:, 1] += base_y
        lattice[:, 2] += cz

        # 兜底：上面的 cx/cz 已保证整块足迹在安全区内，这里只防浮点溢出。
        # 阈值必须与生成边界一致，否则会把粒子推回墙粒子层上。
        lattice[:, 0] = np.clip(lattice[:, 0], bmin[0] + margin, bmax[0] - margin)
        lattice[:, 1] = np.clip(lattice[:, 1], bmin[1] + radius, bmax[1] - radius)
        lattice[:, 2] = np.clip(lattice[:, 2], bmin[2] + margin, bmax[2] - margin)
        return lattice.astype(np.float32)
