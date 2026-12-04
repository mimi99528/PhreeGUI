#!/usr/bin/env python3
"""
化学-物理耦合模拟GUI应用
Coupled Chemistry-Physics Simulation GUI Application

整合模块化网格系统和化学反应模块，提供直观的GUI界面进行
化学-物理耦合仿真实验。

Features:
- 实时化学浓度可视化
- 物理SPH流体仿真
- 多种化学反应场景
- 参数调节和实时监控
- 性能分析和数据导出
"""

import sys
import os
import logging
import math
import traceback
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import fire
import substances
from thermal_model import MAX_TEMPERATURE_C

# 物质库回填器：docs/substance_library.yaml 是物质库的真相源，启动时覆盖进
# substances / phase_transitions / combustion 三个模块的字典（见 main()）。
# docs/ 不是包，按路径导入；缺 PyYAML 时应用照跑，沿用代码里的内置数值。
_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
if _DOCS_DIR not in sys.path:
    sys.path.insert(0, _DOCS_DIR)
try:
    import load_substance_library as substance_library
except Exception:
    substance_library = None

# 温度场色条用固定量程（环境温 25 °C → 温度场硬钳上限），不用自动量程：
# 整杯 25 °C 时自动量程会把零点几度的散热噪声拉成整幅蓝→红，
# 看上去像"已经烧起来了"，真烧起来反而看不出量级差。
TEMPERATURE_FIELD_RANGE_C = (25.0, MAX_TEMPERATURE_C)


def _force_utf8_streams():
    """见 launch_coupled_simulation.py 中同名函数说明。
    本文件可直接作为入口运行（见文件末尾 __main__），
    因此必须自己把 stdout/stderr 切到 UTF-8，否则 GBK 控制台下
    中文/对勾 print 会抛 UnicodeEncodeError 并把启动过程打崩。"""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_force_utf8_streams()

# Qt相关导入
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QLabel,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QSplitter,
    QDoubleSpinBox,
    QMessageBox,
    QTableWidgetItem,
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot, QThread, QSignalBlocker
# QOpenGLWidget 不再在这里导入：3D 控件本体已经搬到 gui/opengl_widget.py。

# 项目内部模块的可选择导入集中在 gui/deps.py（网格系统 / 耦合层 / 容器预设 /
# phreeqc_config 四段保护导入都在那边，主窗口与 worker 共用同一批降级规则）。
from gui.simulation_worker import SimulationWorker
# 只列主窗口自己用得上的那些；worker 用的那批由 gui.simulation_worker 直接问
# gui.deps 要，不经过这里。
from gui.deps import (
    CONFIG,
    CHEM_STEP_RATIO,
    DEFAULT_CHEM_DT,
    FLUID_TYPE_NAMES,
    MODULAR_MESH_AVAILABLE,
    liquid_molarity_bounds,
    selected_output_species,
)

# 面板与控件本体（P4 拆出）。这些 build_* 只造控件、不拥有状态：控件照样挂在
# 主窗口身上，所以主窗口里的槽、`_capture_control_settings`、
# `_restore_device_controls`、`_apply_ui_state` 全都按原名字读写它们。
from gui.panels.chemistry_tab import build_chemistry_tab
from gui.panels.control_tab import build_control_tab
from gui.panels.left_panel import build_left_panel, build_scenario_tab
from gui.panels.monitoring_tab import build_monitoring_tab
from gui.panels.right_panel import build_placeholder_panel, build_right_panel
from gui.panels.substance_dock import (
    SUBSTANCE_PHASE_TABS, build_concentration_group, build_substance_dock)
# test_gui_worker_settings.py 按 `gui.ChemistryVisualizationWidget` 取这个类，
# 主文件继续 re-export；MolaritySpinBox 没有外部使用者，就不在这里留名字。
from gui.widgets.concentration_viz import ChemistryVisualizationWidget  # noqa: F401

# 配置日志：默认 INFO；诊断时用 PHREEGUI_LOG_LEVEL=DEBUG 启动
logging.basicConfig(
    level=getattr(logging, os.environ.get("PHREEGUI_LOG_LEVEL", "INFO").upper(),
                  logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ChemicalScenario:
    """化学反应场景配置。

    fluid_types 决定这个场景下 Ctrl+滚轮能切到哪些液体（只影响**新生成**的
    粒子，已有粒子的化学状态保持不动）；field_kind 决定分布图显示哪个量。
    """
    name: str
    description: str
    initial_conditions: Dict
    parameters: Dict
    chemical_components: List[str]
    fluid_types: List[int] = field(default_factory=lambda: [1, 2, 3])
    default_fluid_type: int = 1
    field_kind: str = "solute"





class UiState(Enum):
    """主窗口四个控制按钮的唯一状态源（设计文档 §3.6）。

    以前"能不能点"散在 start/stop/toggle_pause/重置 里手工 `setEnabled`，加一个
    状态就得同时改四五处，漏改一处就是"重置进行中还能点开始"这类 bug；主窗口的
    `is_running`/`is_paused` 也只是没人读的影子副本。现在按钮态全部由
    `CoupledSimulationMainWindow._apply_ui_state()` 从这一个枚举派生。
    """

    NOT_READY = auto()   # 化学/物理还在初始化：四个按钮都不给点
    EMPTY = auto()       # 初始化完成、还没投放或刚重置完：只能开始
    RUNNING = auto()
    PAUSED = auto()
    STOPPED = auto()     # 跑过又停下、进度还在：可继续跑，也可重置
    RESETTING = auto()   # 等 worker 的清空 ack：全禁用，重复点会排第二次清空


class CoupledSimulationMainWindow(QMainWindow):
    """化学-物理耦合仿真主窗口"""

    # 【竞态修复】worker 的定时器/粒子生成只在 worker 线程执行，
    # 主线程一律通过排队信号请求，不再直接调 worker 方法。
    worker_start_requested = Signal()
    worker_pause_requested = Signal()
    worker_stop_requested = Signal()
    worker_reset_requested = Signal()  # 重置场景：worker 清场后回 reset_completed ack
    # 让 worker 把"补发之后的配置"记成重置基线（见 capture_default_settings）
    worker_settings_baseline_requested = Signal()
    worker_speed_requested = Signal(float)
    worker_substeps_requested = Signal(int)
    worker_kinetics_scale_requested = Signal(float)
    worker_chem_ratio_requested = Signal(int)
    worker_chem_dt_requested = Signal(float)
    worker_chem_real_time_requested = Signal(bool)
    worker_liquid_concentration_requested = Signal(int, float)
    worker_grain_radius_requested = Signal(float)
    worker_heater_requested = Signal(float, float, bool)
    worker_vessel_requested = Signal(str, str)
    worker_combustion_requested = Signal(bool, float)
    worker_fire_requested = Signal(bool, float, float, float)
    worker_field_kind_requested = Signal(str)
    worker_field_amount_requested = Signal(bool)
    worker_particle_field_requested = Signal(str)
    worker_particle_scale_requested = Signal(bool)
    worker_cleanup_requested = Signal()

    # 浓度滑块：对数刻度，整条跨 6 个数量级（稀端到浓端），输入框允许手输
    # 到 1e-8 mol/L 这种比滑块最稀端还低的值。
    CONC_SLIDER_STEPS = 1000
    CONC_SLIDER_DECADES = 6.0
    CONC_DECIMALS = 8
    # 固体晶粒半径（毫米）：0 = 按投放的静止颗粒数自动取
    GRAIN_RADIUS_MAX_MM = 50.0
    # 重置 ack 的等待上限。worker 一帧最长是"3 子步物理 + 一次化学 RunCells"，
    # 10k 粒子实测约 160 ms，8 s 已是几百倍余量；超只可能是 worker 卡住了，
    # 那时界面保持原样，不能显示一个"看起来干净"的 0。
    RESET_ACK_TIMEOUT_MS = 8000
    # 重置时要回到"刚开机"值的控件（裁决 3：设备/器具设置一并恢复默认）。
    # 默认值不在这里写死：开机时从控件本身抄一份（_capture_control_settings）。
    # 以前界面写 300 W、worker 写 0 W，两套硬编码默认值各说各话。
    # 液体浓度不在表内（默认是"浓度表里缺席"，见 _restore_device_controls）；
    # 分布指标也不在（它跟着当前场景，见 _apply_scenario_field）；
    # 物质库的"下次投放多少克/摩尔"是投放量，不是器具配置，同样不动。
    DEFAULT_RESTORED_CONTROLS = (
        "speed_slider", "particle_field_combo", "particle_scale_combo",
        "heater_check", "heater_power_spin", "heater_region_combo",
        "vessel_closed_check", "vessel_preset_combo",
        "combustion_check", "ignition_auto_check", "ignition_threshold_spin",
        "fire_check", "fire_spread_spin", "fire_reach_spin", "fire_spark_spin",
        "chem_step_ratio", "chem_dt_spinbox", "chem_real_time_check",
        "kinetics_scale_spinbox", "grain_radius_spin",
    )

    def __init__(self):
        super().__init__()
        self.simulation_worker = None
        self.simulation_thread = None
        # 按钮态的唯一真源；init_ui() 之前按钮还不存在，所以先记状态，
        # 等四个按钮都建好后由 _apply_ui_state() 一次性铺开。
        self.ui_state = UiState.NOT_READY
        
        # 预定义化学场景
        self.scenarios = self.create_scenarios()
        self.current_scenario = None
        
        # 化学-物理耦合相关
        self.enable_ph_color_rendering = True  # 是否启用pH颜色渲染
        self.last_ph_data = None  # 缓存最后的pH数据
        self.last_particle_field = None
        # 火焰覆盖层：worker 每帧发"哪些粒子在烧 + 火焰颜色"（引擎行序）
        self._flame_rgb = np.zeros((0, 3), dtype=np.float64)
        self._flame_mask = np.zeros(0, dtype=bool)
        self.particle_field = "ph"
        self.particle_log_scale = True
        self.field_amount = False
        self._physics_substeps = 4
        # 动力学加速倍率（只乘在溶解/传质速率上；1.0 = 真实化学时间）
        self._kinetics_time_scale = 1.0
        # 化学步设置：默认值与 CoupledSimulation 真实默认值一致
        self._chem_step_ratio = CHEM_STEP_RATIO
        self._chem_dt = DEFAULT_CHEM_DT
        # 化学时间口径开关：True = 每步推进真实经过的秒数（默认，用户裁决）
        self._chem_real_time = True
        # 界面侧的液体浓度与固体晶粒半径（worker 同名状态的镜像，worker 重建后补发）。
        # 浓度表里缺席 = 没调过 = 用 phreeqc_config 的默认浓度。
        self._liquid_molarity: Dict[int, float] = {}
        self._grain_radius_mm = 0.0
        # 热学/容器/燃烧设置的界面镜像（worker 重建后补发）。
        # 默认：加热器关闭（300 W 待命）、开口玻璃罐、燃烧开启
        # （按燃料自燃点；250°C 只是外部点火线取消勾选后的记忆值）。
        self._heater_enabled = False
        self._heater_power_w = 300.0
        self._heater_region_fraction = 1.0
        self._vessel_mode = "open"
        self._vessel_preset = "glass_jar"
        self._combustion_enabled = True
        self._ignition_auto = True
        # 火焰蔓延（火头层）默认参数，与 fire.py 的 DEFAULT_* 一致：
        # 20 mm/s 的液面蔓延量级、火焰能到 12 mm、一次火花点亮 30 mm 半径。
        self._fire_enabled = True
        self._fire_spread_mm_s = fire.DEFAULT_SPREAD_SPEED_M_S * 1000.0
        self._fire_reach_mm = fire.DEFAULT_REACH_M * 1000.0
        self._fire_spark_mm = fire.DEFAULT_SPARK_RADIUS_M * 1000.0
        self._ignition_threshold_c = 250.0
        # 温度压力标签的警示配色只在状态变化时切换样式表（避免每帧重解析 CSS）
        self._pressure_warn = False
        self._vessel_burst_shown = False
        # 相变累计量（分解 / H2O2 催化 / 析气 / 挥发 / 升华），只增不减用于界面展示
        self._phase_totals = {
            "decomposition_mol": 0.0,
            "h2o2_decomposed_mol": 0.0,
            "exsolved_gas_mol": 0.0,
            "volatilized_mol": 0.0,
            "sublimed_mol": 0.0,
        }
        # 浓度控件当前对应的液体类型与其刻度范围（默认, 上限, 滑块下限）
        self._conc_fluid: Optional[int] = None
        self._conc_bounds: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        
        # PHREEQCRM配置
        self.rm = None  # PHREEQCRM实例
        self.chem_initialized = False
        
        self.init_ui()
        # 设备/参数控件的"刚开机"值快照，重置时恢复到这里（裁决 3）。
        # 必须在 setup_simulation_thread() 之前取：此刻还没有任何用户输入，
        # 也没有任何 worker 反馈能改到这些控件。
        self._default_control_values = self._capture_control_settings()
        # 重置 ack 看门狗（reset_simulation 起表，on_reset_completed 停表）
        self._reset_watchdog = QTimer(self)
        self._reset_watchdog.setSingleShot(True)
        self._reset_watchdog.timeout.connect(self._on_reset_timeout)
        # 【顺序修复】化学系统必须先于仿真线程就绪。
        # setup_simulation_thread() 会立刻启动 worker 线程，worker 的初始化
        # 定时器 100ms 后就会读 self.rm 去构造 CoupledSimulation。
        # 若化学初始化更慢（磁盘/杀软/低配机器），worker 读到的 rm 还是 None，
        # CoupledSimulation 就被建成"无 rm"状态：左键生成粒子在播种化学时
        # 直接失败，点"开始仿真"又会走 lazy 路径去造第二个 PhreeqcRM 被守卫拦下。
        # 先把 rm 建好，worker 线程启动时读到的必然是可用的实例。
        self.initialize_chemistry_system()
        self.setup_simulation_thread()

        # 【性能】渲染与物理解耦。原来 paintGL 只由 worker 的 particles_updated
        # 信号触发，而 10k 粒子时一个 worker tick 实测 ~160ms（化学 ~95ms 串行
        # + 物理 3×~20ms），界面帧率被仿真帧率绑架到 ~6fps。这里用独立的 60fps
        # 定时器驱动重绘，worker 信号只负责更新 VBO 数据；仿真慢时界面依然流畅。
        # 注意：粒子运动的平滑度仍受物理帧率限制，本改动解决的是 UI/相机卡顿。
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(16)
        self.render_timer.timeout.connect(self._render_tick)
        
    def create_scenarios(self) -> List[ChemicalScenario]:
        """创建预定义化学反应场景。

        每个场景都绑定到 phreeqc_config.WATER_COMPOSITIONS 里的真实液体类型，
        数值来自 _probe_chem_species10 的实测（生产路径 CreateMapping+RunCells）：
          1 中性水   pH 6.997 / pe 13.94
          2 酸性 HCl pH 3.014 / pe 17.93
          3 碱性 NaOH pH 10.98 / pe 9.96
          4 碳酸水   pH 4.680，碳形态 CO2 9.8e-4（占 98%）
          5 碳酸氢钠 pH 8.269，碳形态 HCO3- 9.8e-4（占 98%）
          6 亚铁水   pH 6.291 / pe -1.96，Fe 全部是 Fe2+（无沉淀）
          7 曝气水   pH 6.997 / pe 13.95，O2 5.5e-3
        6+7 混合实测 pH 3.61 / pe 17.26：Fe2+ 被氧化成 Fe3+，溶解态铁
        从 5e-4 降到 ~1e-5（其余水解成 Fe(OH)3 沉淀）。
        """
        return [
            ChemicalScenario(
                name="酸碱中和",
                description="HCl + NaOH → NaCl + H₂O\n"
                            "Ctrl+滚轮在 水/酸性/碱性 之间切换；"
                            "两种水在同一化学单元里相遇即按电荷平衡重新计算 pH。",
                initial_conditions={
                    "left_concentration": 0.01,  # 左侧H+浓度
                    "right_concentration": 0.01, # 右侧OH-浓度
                    "domain_split": 0.0          # 分割平面x坐标
                },
                parameters={
                    "reaction_rate": 1.0,
                    "diffusion_coefficient": 1e-9,
                    "temperature": 25.0
                },
                chemical_components=["H+", "OH-", "Na+", "Cl-"],
                fluid_types=[1, 2, 3],
                default_fluid_type=2,
                field_kind="ph",
            ),
            ChemicalScenario(
                name="碳酸盐平衡",
                description="CO₂ + H₂O ⇌ H₂CO₃ ⇌ H⁺ + HCO₃⁻ ⇌ 2H⁺ + CO₃²⁻\n"
                            "碳酸水(4)：pH≈4.68，98% 碳以 CO₂ 存在；\n"
                            "碳酸氢钠水(5)：pH≈8.27，98% 碳以 HCO₃⁻ 存在。\n"
                            "两者等量混合实测 pH≈6.34，碳形态按平衡重新分配成\n"
                            "CO₂:HCO₃⁻ ≈ 50:50。分布图画 pH：酸区与碱区之间出现过渡带。",
                initial_conditions={
                    "co2_concentration": 1e-3,
                    "water_ph": 7.0
                },
                parameters={
                    "equilibrium_constant": 4.3e-7,
                    "carbonic_acid_k1": 4.3e-7,
                    "bicarbonate_k2": 5.6e-11
                },
                chemical_components=["CO₂", "H₂CO₃", "H+", "HCO₃⁻", "CO₃²⁻"],
                fluid_types=[4, 5],
                default_fluid_type=4,
                field_kind="ph",
            ),
            ChemicalScenario(
                name="氧化还原反应",
                description="4Fe²⁺ + O₂ + 10H₂O → 4Fe(OH)₃↓ + 8H⁺\n"
                            "亚铁水(6)：pH≈6.29 / pe≈-2.12，Fe 全为 Fe²⁺；\n"
                            "曝气水(7)：pH≈7.00 / pe≈+14.0，含溶解氧 O₂≈1.0e-2。\n"
                            "混合后实测 pH≈3.61 / pe≈+17.3，Fe²⁺ 从 1e-3 降到\n"
                            "≈4e-10（氧化成 Fe³⁺ 后水解沉淀）。\n"
                            "分布图画「溶解态 Fe²⁺」：亚铁水那侧有颜色，被氧化处归零。\n"
                            "注意组分总量 Fe 不会降（沉淀仍计入总量），别拿它当指标。",
                initial_conditions={
                    "fe2_concentration": 1e-3,
                    "o2_concentration": 1.0e-2
                },
                parameters={
                    "redox_potential": 0.77,   # Fe3+/Fe2+ 标准电极电位 (V)
                    "reaction_order": 1.0
                },
                chemical_components=["Fe²⁺", "Fe³⁺", "O₂", "Fe(OH)₃"],
                fluid_types=[6, 7],
                default_fluid_type=6,
                field_kind="Fe+2",
            )
        ]
    
    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("化学-物理耦合仿真系统")
        # 增大默认窗口尺寸以更好地显示两个面板
        self.setGeometry(100, 100, 1600, 900)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(5)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # 左侧面板 - 控制和可视化
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        splitter.setStretchFactor(0, 1)
        
        # 右侧面板 - 3D渲染（如果可用）
        if MODULAR_MESH_AVAILABLE:
            right_panel = self.create_right_panel()
            splitter.addWidget(right_panel)
            splitter.setStretchFactor(1, 2)
            # 设置合理的初始大小比例
            splitter.setSizes([400, 800])
        else:
            # 如果没有3D渲染，隐藏右侧面板但仍保持布局
            right_panel = self.create_placeholder_panel()
            splitter.addWidget(right_panel)
            splitter.setStretchFactor(1, 0)
            splitter.setSizes([1200, 200])
        
        # 右侧物质库：按固 / 液 / 气分组，替代原来的实时调试面板。
        if MODULAR_MESH_AVAILABLE:
            self.create_substance_dock()
            if hasattr(self, 'opengl_widget'):
                self._apply_substance_selection()

        # 状态栏
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("系统就绪 - 请选择化学反应场景")

        # 【顺序修复】create_scenario_tab 里已经调过一次 on_scenario_changed，
        # 但那时右侧面板（opengl_widget / fluid_desc_layout）还没建，
        # 液体白名单和分布图标题都没落到位。这里在两侧面板都建好之后
        # 按当前场景再应用一次（幂等：只改"之后生成什么水/画什么量"）。
        combo = getattr(self, 'scenario_combo', None)
        if combo is not None:
            self.on_scenario_changed(combo.currentText())
    
    def create_substance_dock(self):
        """物质库停靠面板：本体在 gui/panels/substance_dock.build_substance_dock。"""
        return build_substance_dock(self)

    def _on_substance_tab_changed(self, index: int):
        phase = SUBSTANCE_PHASE_TABS[index]
        list_widget = self._substance_lists[phase]
        item = list_widget.currentItem()
        if item is None or not (item.flags() & Qt.ItemIsEnabled):
            item = next(
                (list_widget.item(row) for row in range(list_widget.count())
                 if list_widget.item(row).flags() & Qt.ItemIsEnabled),
                None)
        if item is None:
            return
        with QSignalBlocker(list_widget):
            list_widget.setCurrentItem(item)
        self._on_substance_selected(item)

    def _select_substance_by_key(self, key: str):
        substance = substances.substance_by_key(str(key))
        if not substance.is_placeable:
            return
        phase_index = SUBSTANCE_PHASE_TABS.index(substance.phase)
        with QSignalBlocker(self.substance_tabs):
            self.substance_tabs.setCurrentIndex(phase_index)
        list_widget = self._substance_lists[substance.phase]
        for row in range(list_widget.count()):
            item = list_widget.item(row)
            if item.data(Qt.UserRole) == substance.key:
                with QSignalBlocker(list_widget):
                    list_widget.setCurrentItem(item)
                self._on_substance_selected(item)
                return

    def _on_substance_selected(self, item):
        if item is None or not (item.flags() & Qt.ItemIsEnabled):
            return
        substance = substances.substance_by_key(str(item.data(Qt.UserRole)))
        self.selected_substance_key = substance.key
        self._selected_substance = substance
        default_grams = 0.01 if substance.phase == substances.PHASE_GAS else 1.0
        self._quantity_updating = True
        try:
            self.substance_grams_spin.setValue(default_grams)
            moles = substances.moles_from_grams(
                substance.key, default_grams)
            self.substance_moles_spin.setValue(moles)
        finally:
            self._quantity_updating = False
        self._apply_substance_selection()

    def _on_grams_changed(self, grams: float):
        if self._quantity_updating or self._selected_substance is None:
            return
        moles = substances.moles_from_grams(
            self.selected_substance_key, float(grams))
        self._quantity_updating = True
        try:
            self.substance_moles_spin.setValue(moles)
        finally:
            self._quantity_updating = False
        self._apply_substance_selection()

    def _on_moles_changed(self, moles: float):
        if self._quantity_updating or self._selected_substance is None:
            return
        grams = substances.grams_from_moles(
            self.selected_substance_key, float(moles))
        self._quantity_updating = True
        try:
            self.substance_grams_spin.setValue(grams)
        finally:
            self._quantity_updating = False
        self._apply_substance_selection()

    def _apply_substance_selection(self):
        substance = getattr(self, '_selected_substance', None)
        if substance is None:
            return
        capability = substances.CAPABILITY_LABELS[substance.capability]
        self.substance_name_label.setText(
            f"{substance.name}  {substance.formula}")
        detail = capability
        if substance.note:
            detail += f"\n{substance.note}"
        self.substance_capability_label.setText(detail)
        # 晶粒半径只对固体有意义（液体/气体没有"反应表面积"这个量）
        if hasattr(self, 'grain_radius_spin'):
            self.grain_radius_spin.setEnabled(
                substance.phase == substances.PHASE_SOLID)
        # 工具（点火）不是物质，"投多少克/摩尔"对它没有意义
        if hasattr(self, 'substance_grams_spin'):
            is_tool = substance.phase == substances.PHASE_TOOL
            self.substance_grams_spin.setEnabled(not is_tool)
            self.substance_moles_spin.setEnabled(not is_tool)
        if hasattr(self, 'opengl_widget'):
            self.opengl_widget.set_substance_selection(
                substance.key, float(self.substance_moles_spin.value()))

    def create_left_panel(self) -> QWidget:
        """左侧面板：本体在 gui/panels/left_panel.build_left_panel。"""
        return build_left_panel(self)
    
    def create_control_tab(self) -> QWidget:
        """仿真控制页签：本体在 gui/panels/control_tab.build_control_tab。"""
        return build_control_tab(self)
    
    def create_scenario_tab(self) -> QWidget:
        """场景设置页签：本体在 gui/panels/left_panel.build_scenario_tab。"""
        return build_scenario_tab(self)
    
    def create_chemistry_tab(self) -> QWidget:
        """化学参数页签：本体在 gui/panels/chemistry_tab.build_chemistry_tab。"""
        return build_chemistry_tab(self)
    
    def on_kinetics_scale_changed(self, value: float) -> None:
        """把溶解/传质倍率排队发给 worker；仿真中立即生效。"""
        self._kinetics_time_scale = max(0.1, float(value))
        self.worker_kinetics_scale_requested.emit(self._kinetics_time_scale)

    def on_chem_step_ratio_changed(self, value: int) -> None:
        self._chem_step_ratio = max(1, int(value))
        self.worker_chem_ratio_requested.emit(self._chem_step_ratio)

    def on_chem_dt_changed(self, value: float) -> None:
        self._chem_dt = max(1.0e-3, float(value))
        self.worker_chem_dt_requested.emit(self._chem_dt)

    def on_chem_real_time_toggled(self, enabled: bool) -> None:
        """化学时间口径：自动（=物理累计时间）或手动固定步长。"""
        self._chem_real_time = bool(enabled)
        self.chem_dt_spinbox.setEnabled(not self._chem_real_time)
        if self._chem_real_time:
            self.chem_dt_auto_label.setText("自动值: 等待仿真运行")
        else:
            self.chem_dt_auto_label.setText(
                f"手动值: {self._chem_dt:g} s/步（化学快慢会随机器负载变化）")
        self.worker_chem_real_time_requested.emit(self._chem_real_time)

    @classmethod
    def _conc_slider_to_molarity(cls, step: int, lower: float, upper: float) -> float:
        """滑块格数 → 摩尔浓度（对数插值）。"""
        if upper <= 0.0 or lower <= 0.0 or upper <= lower:
            return max(0.0, float(upper))
        ratio = min(max(int(step), 0), cls.CONC_SLIDER_STEPS) / float(cls.CONC_SLIDER_STEPS)
        return float(lower) * (float(upper) / float(lower)) ** ratio

    @classmethod
    def _molarity_to_conc_slider(cls, molarity: float, lower: float, upper: float) -> int:
        """摩尔浓度 → 滑块格数（对数刻度的反函数，越界夹到端点）。"""
        value = float(molarity)
        if upper <= 0.0 or lower <= 0.0 or upper <= lower or value <= 0.0:
            return 0
        if value >= upper:
            return cls.CONC_SLIDER_STEPS
        span = math.log(float(upper) / float(lower))
        return int(round(cls.CONC_SLIDER_STEPS * math.log(value / lower) / span))

    def on_liquid_molarity_changed(self, value: float) -> None:
        """浓度数字框改动：记住这个液体的浓度，并让滑块跟上。"""
        fluid_type = self._conc_fluid
        if fluid_type is None:
            return
        _default, upper, lower = self._conc_bounds
        molarity = min(max(float(value), 0.0), upper)
        self._liquid_molarity[fluid_type] = molarity
        with QSignalBlocker(self.liquid_conc_slider):
            self.liquid_conc_slider.setValue(
                self._molarity_to_conc_slider(molarity, lower, upper))
        self.worker_liquid_concentration_requested.emit(fluid_type, molarity)

    def on_liquid_conc_slider_moved(self, step: int) -> None:
        """滑块改动：算出浓度、写进数字框显示，再走同一条上报路径。"""
        fluid_type = self._conc_fluid
        _default, upper, lower = self._conc_bounds
        if fluid_type is None or upper <= 0.0:
            return
        molarity = self._conc_slider_to_molarity(step, lower, upper)
        with QSignalBlocker(self.liquid_conc_spin):
            self.liquid_conc_spin.setValue(molarity)
        self.on_liquid_molarity_changed(molarity)

    def _sync_conc_controls(self, fluid_type: int) -> None:
        """把浓度滑块/输入框换到当前液体的量程（Ctrl+滚轮换液体时调用）。

        只改控件、不发信号：没被用户调过的液体在浓度表里保持缺席，播种时
        沿用 phreeqc_config 那张实测过的默认成分表，不因切一次液体就固化一个值。
        """
        spin, slider = self.liquid_conc_spin, self.liquid_conc_slider
        name = FLUID_TYPE_NAMES.get(int(fluid_type), f"液体 {fluid_type}")
        self._conc_fluid = None
        if liquid_molarity_bounds is None:
            spin.setEnabled(False)
            slider.setEnabled(False)
            self.liquid_conc_hint.setText("PHREEQC 不可用（纯物理模式），没有浓度可调。")
            return
        try:
            default_m, upper, stoich = liquid_molarity_bounds(fluid_type)
        except KeyError as exc:
            spin.setEnabled(False)
            slider.setEnabled(False)
            self.liquid_conc_hint.setText(f"{name} 浓度不可调：{exc}")
            return
        if not stoich:
            spin.setEnabled(False)
            slider.setEnabled(False)
            self.liquid_conc_hint.setText(f"{name} 里没有溶质，浓度只对溶液可调。")
            return
        lower = max(upper / (10.0 ** self.CONC_SLIDER_DECADES), 1e-8)
        self._conc_fluid = int(fluid_type)
        self._conc_bounds = (default_m, upper, lower)
        # 记下当前浓度，再把量程换掉（换量程会把越界的旧值夹掉）
        molarity = min(max(self._liquid_molarity.get(int(fluid_type), default_m), 0.0), upper)
        with QSignalBlocker(spin), QSignalBlocker(slider):
            spin.setRange(0.0, upper)
            spin.setSingleStep(max(1e-8, upper / 100.0))
            spin.setValue(molarity)
            slider.setValue(self._molarity_to_conc_slider(molarity, lower, upper))
            spin.setEnabled(True)
            slider.setEnabled(True)
        self.liquid_conc_hint.setText(
            f"默认 {default_m:g} mol/L，可调 0 ~ {upper:g} mol/L。"
            f"滑块是对数刻度（{lower:g} ~ {upper:g}），更稀的值直接在框里输入。"
            "只对之后新放入的液体粒子生效。")

    def create_concentration_group(self) -> QGroupBox:
        """液体浓度组：本体在 gui/panels/substance_dock.build_concentration_group。"""
        return build_concentration_group(self)

    def on_grain_radius_changed(self, value: float) -> None:
        """投放固体的等效晶粒半径（毫米，0=自动）；只影响之后投放的固体。"""
        self._grain_radius_mm = max(0.0, float(value))
        self.worker_grain_radius_requested.emit(self._grain_radius_mm)

    def create_monitoring_tab(self) -> QWidget:
        """实时监控页签：本体在 gui/panels/monitoring_tab.build_monitoring_tab。"""
        return build_monitoring_tab(self)

    _FIELD_LABELS = {
        "solute": "自动溶质",
        "ph": "pH",
        "temperature": "温度 (°C，柱内最高)",
        "H+": "H⁺",
        "OH-": "OH⁻",
        "Na+": "Na⁺",
        "Cl-": "Cl⁻",
        "Ca+2": "Ca²⁺",
        "SO4-2": "SO₄²⁻",
        "NH4+": "NH₄⁺",
        "NO3-": "NO₃⁻",
        "CO2": "CO₂(aq)",
        "HCO3-": "HCO₃⁻",
        "CO3-2": "CO₃²⁻",
        "Fe+2": "Fe²⁺",
        "Fe+3": "Fe³⁺",
        "O2": "O₂(aq)",
        "Fe": "溶解态铁（Fe 总量）",
        "C": "溶解态碳（C 总量）",
    }

    def _field_display_name(self, kind: str) -> str:
        return self._FIELD_LABELS.get(kind, kind)

    def _populate_visualization_choices(self) -> None:
        if self.rm is None:
            return
        components = [str(name) for name in self.rm.GetComponents()
                      if str(name) not in {"H", "O", "Charge"}]
        species = selected_output_species(self.rm.GetSelectedOutputHeadings())
        field_items = ([("自动溶质", "solute"), ("pH", "ph"),
                        ("温度场 (°C)", "temperature")]
                       + [(self._field_display_name(name), name)
                          for name in components]
                       + [(self._field_display_name(name), name)
                          for name in species])
        particle_items = ([("pH", "ph")]
                          + [(self._field_display_name(name), name)
                             for name in components]
                          + [(self._field_display_name(name), name)
                             for name in species])
        field_current = (self.current_scenario.field_kind
                         if self.current_scenario is not None else "solute")
        particle_current = self.particle_field
        for combo, items, current in (
                (self.field_combo, field_items, field_current),
                (self.particle_field_combo, particle_items, particle_current)):
            blocker = QSignalBlocker(combo)
            combo.clear()
            for label, value in items:
                combo.addItem(label, value)
            index = combo.findData(current)
            combo.setCurrentIndex(index if index >= 0 else 0)
            del blocker
        self._update_field_label(field_current, self.field_amount)
        self._update_particle_color_legend()

    def _on_distribution_field_changed(self):
        kind = self.field_combo.currentData()
        if not kind:
            return
        # pH 和温度都不是"物质量"，选它们时把显示口径强制回浓度
        if kind in ("ph", "temperature") and self.field_mode_combo.currentData():
            blocker = QSignalBlocker(self.field_mode_combo)
            self.field_mode_combo.setCurrentIndex(0)
            del blocker
            self.field_amount = False
            self.worker_field_amount_requested.emit(False)
        self._update_field_label(kind, self.field_amount)
        self.worker_field_kind_requested.emit(kind)

    def _on_distribution_mode_changed(self):
        amount = bool(self.field_mode_combo.currentData())
        if self.field_combo.currentData() in ("ph", "temperature"):
            amount = False
        self.field_amount = amount
        self._update_field_label(self.field_combo.currentData(), amount)
        self.worker_field_amount_requested.emit(amount)

    def _on_particle_field_changed(self):
        kind = self.particle_field_combo.currentData()
        if not kind:
            return
        self.particle_field = kind
        self.worker_particle_field_requested.emit(kind)
        self._update_particle_color_legend()

    def _on_particle_scale_changed(self):
        self.particle_log_scale = bool(self.particle_scale_combo.currentData())
        self.worker_particle_scale_requested.emit(self.particle_log_scale)
        self._update_particle_color_legend()

    def _update_particle_color_legend(self):
        values = self.last_particle_field
        name = self._field_display_name(self.particle_field)
        if self.particle_field == "ph":
            scale = "pH"
        else:
            scale = "对数" if self.particle_log_scale else "线性"
        if values is None or values.size == 0:
            detail = "等待粒子数据"
        else:
            arr = np.asarray(values, dtype=np.float64)
            valid = np.isfinite(arr)
            if self.particle_field != "ph":
                valid &= arr >= 0.0
            if np.any(valid):
                detail = f"{float(np.min(arr[valid])):.3g} – {float(np.max(arr[valid])):.3g}"
                if self.particle_field != "ph":
                    detail += " mol/kgw"
            else:
                detail = "当前无有效数据"
        self.particle_color_legend.setText(
            f"当前：{name}（{scale}）；{detail}；蓝 → 绿 → 红；灰色表示无数据")

    @Slot(str, bool)
    def on_field_metadata_updated(self, kind: str, amount: bool):
        self._update_field_label(kind, amount)

    @Slot(dict)
    def on_inventory_updated(self, inventory: Dict):
        rows = [("液相", "H₂O", float(inventory.get("water_mass_kg", 0.0)), "kg")]
        rows.extend(("液相", f"{name}（元素总量）", value, "mol")
                    for name, value in sorted(
                        inventory.get("aqueous_components", {}).items()))
        rows.extend(("液相", f"{self._field_display_name(name)}（物种）", value, "mol")
                    for name, value in sorted(
                        inventory.get("aqueous_species", {}).items()))
        rows.extend(("固相", name, value, "mol")
                    for name, value in sorted(inventory.get("solid", {}).items()))
        rows.extend(("气相", name, value, "mol")
                    for name, value in sorted(inventory.get("gas", {}).items()))
        rows.extend(("气相（顶空）", name, value, "mol")
                    for name, value in sorted(
                        inventory.get("headspace", {}).items()))
        self.inventory_table.setRowCount(len(rows))
        for row, (phase, name, value, unit) in enumerate(rows):
            for col, text in enumerate((phase, name, f"{value:.6g}", unit)):
                item = QTableWidgetItem(text)
                if col == 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.inventory_table.setItem(row, col, item)
        headspace_total = float(inventory.get("headspace_total_mol", 0.0))
        headspace_note = (f"（顶空 {headspace_total:.6g}）"
                          if headspace_total > 0.0 else "")
        self.inventory_summary.setText(
            f"{inventory.get('particle_count', 0)} 个粒子 · "
            f"{inventory.get('occupied_cells', 0)} 个含水化学单元 · "
            f"水 {inventory.get('water_mass_kg', 0.0):.6g} kg · "
            f"固相 {inventory.get('solid_total_mol', 0.0):.6g} mol · "
            f"气相 {inventory.get('gas_total_mol', 0.0):.6g} mol"
            f"{headspace_note}")

    @Slot(str, np.ndarray)
    def on_particle_field_updated(self, kind: str, values: np.ndarray):
        if kind != self.particle_field:
            return
        self.last_particle_field = (np.asarray(values, dtype=np.float64).copy()
                                    if values is not None else None)
        self._update_particle_color_legend()
        self._apply_particle_colors()

    @Slot(np.ndarray, np.ndarray)
    def on_particle_flame_updated(self, rgb: np.ndarray, mask: np.ndarray):
        """记住"哪些粒子在烧、烧成什么颜色"，然后重画粒子。"""
        rgb = np.asarray(rgb, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        self._flame_rgb = rgb if rgb.ndim == 2 and rgb.shape[1] == 3 \
            else np.zeros((0, 3), dtype=np.float64)
        self._flame_mask = mask if mask.ndim == 1 else np.zeros(0, dtype=bool)
        self._apply_particle_colors()

    def _apply_particle_colors(self) -> None:
        """化学着色 + 火焰覆盖 = 最终粒子颜色（两者谁后到都会重画）。"""
        if not hasattr(self, "opengl_renderer") or self.opengl_renderer is None:
            return
        if not hasattr(self, "opengl_widget") or not self.opengl_widget.isValid():
            return
        count = self.opengl_renderer.particle_count
        if count <= 0 or self.last_particle_field is None:
            return
        if self.last_particle_field.size < count:
            return
        subset = self.last_particle_field[:count]
        try:
            if self.particle_field == "ph":
                colors = self.opengl_renderer.convert_ph_to_color(subset)
            else:
                colors = self.opengl_renderer.convert_concentration_to_color(
                    subset, log_scale=self.particle_log_scale)
            colors = np.asarray(colors, dtype=np.float64)
            burning = self._flame_mask[:count]
            if burning.size == count and np.any(burning):
                # 在烧的粒子改画火焰颜色（黑体色温 + 燃料本色 + 焰色反应离子），
                # 化学浓度色让位：火苗本来就把底下的液体盖住了。
                rgb = self._flame_rgb[:count][burning]
                if rgb.shape[0] == int(burning.sum()):
                    colors[burning] = np.clip(rgb, 0.0, 1.0)
            self.safe_update_particle_colors(colors)
            self.opengl_widget.update()
        except Exception as e:
            logger.error("粒子浓度着色失败: %s", e)
            logger.error(traceback.format_exc())

    def create_placeholder_panel(self) -> QWidget:
        """无 3D 时的占位面板：本体在 gui/panels/right_panel.build_placeholder_panel。"""
        return build_placeholder_panel(self)
    
    def create_right_panel(self) -> QWidget:
        """右侧 3D 面板：本体在 gui/panels/right_panel.build_right_panel。"""
        return build_right_panel(self)
    
    def initialize_chemistry_system(self):
        """初始化化学系统

        【决策 D4】原来这里 `except Exception: 记一条 error 就完了`，
        self.rm 保持 None、chem_initialized=False，界面照常起来，用户以为在跑
        化学耦合仿真，其实一层化学都没算；更糟的是 worker 随后会走第二条
        路径再造一个 PhreeqcRM（实测半初始化的 rm 上读浓度是 exit 139 段错误）。
        现在失败就显式报错并上抛，状态栏同步给出人话。
        """
        try:
            from phreeqc_config import create_fully_initialized_phreeqcrm

            self.status_bar.showMessage("正在初始化化学系统...")
            QApplication.processEvents()  # 更新UI

            # 创建初始化的PHREEQCRM实例
            # nx/ny/nz=10 与 coupled_simulation.CHEM_GRID_DIM=10 对齐（10^3=1000）
            self.rm = create_fully_initialized_phreeqcrm(nx=10, ny=10, nz=10)

            if self.rm is None:
                # create_fully_initialized_phreeqcrm 已改为失败即上抛；
                # 真返回 None 只可能是 phreeqcrm 不可用这条分支。
                raise RuntimeError(
                    "create_fully_initialized_phreeqcrm 返回 None —— "
                    "PHREEQC 不可用（PHREEQC_AVAILABLE=%r）"
                    % (getattr(__import__('phreeqc_config'),
                               'PHREEQC_AVAILABLE', None),))

            self.chem_initialized = True
            self._populate_visualization_choices()
            self.status_bar.showMessage("化学系统初始化完成")
            logger.info("PHREEQCRM化学系统初始化成功")
        except Exception as e:
            self.chem_initialized = False
            self.rm = None
            msg = f"化学系统初始化失败，仿真不能启动: {e}"
            self.status_bar.showMessage(msg, 10000)
            logger.error(msg)
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def _resend_device_settings(self) -> None:
        """把界面当前的设备/演示设置整批排队发给 worker（"界面才是真源"这条的落地）。

        这批有两个调用点，正因为它们是同一件事才必须共用一份代码：

        * 开机：控件在 `init_ui` 里就带着默认值建好了，worker 却是在那之后才存在，
          所以要在建完线程后整批补发一遍（浓度、子步数这些标签页甚至在 worker 之前
          就被用户回调过）。
        * 重置：控件已经逐只恢复到默认，但**成对的控件**（加热开关 + 功率、容器
          开关 + 预设、燃烧开关 + 点火温度、火焰开关 + 三个蔓延参数）是逐只恢复的，
          先恢复开关时它的同伴还是上一轮的旧值，于是开关的槽会把那个旧值推一遍。
          正常情况下随后恢复同伴时会再推一次把它盖掉，但这中间存在一个"worker 上
          是 1234 W、界面已经是 300 W"的窗口（实测被整机验收抓到过）。整批重发把
          "最后一发一定是成套的正确值"变成硬性顺序，而不是指望控件的恢复顺序。
        """
        self.worker_substeps_requested.emit(self._physics_substeps)
        # 动力学倍率同样补发：化学标签页在 worker 存在之前就已构建。
        self.worker_kinetics_scale_requested.emit(self._kinetics_time_scale)
        self.worker_chem_ratio_requested.emit(self._chem_step_ratio)
        self.worker_chem_dt_requested.emit(self._chem_dt)
        self.worker_chem_real_time_requested.emit(self._chem_real_time)
        # 浓度与晶粒半径同理：化学标签页/物质面板在 worker 存在之前就已构建，
        # 用户可能在 start_simulation_thread 之前就来回调过滑块。
        for fluid_type, molarity in sorted(self._liquid_molarity.items()):
            self.worker_liquid_concentration_requested.emit(fluid_type, molarity)
        self.worker_grain_radius_requested.emit(self._grain_radius_mm)
        # 加热/容器/燃烧设置在界面构建时就有默认值，这里一并补发。
        self.worker_heater_requested.emit(
            self._heater_power_w, self._heater_region_fraction,
            self._heater_enabled)
        self.worker_vessel_requested.emit(
            self._vessel_mode, self._vessel_preset)
        self.worker_combustion_requested.emit(
            self._combustion_enabled,
            math.inf if self._ignition_auto else self._ignition_threshold_c)
        self.worker_fire_requested.emit(
            self._fire_enabled, self._fire_spread_mm_s,
            self._fire_reach_mm, self._fire_spark_mm)
        # init_ui 阶段 worker 还不存在，场景里选的分布图指标没发出去；这里补发。
        if self.current_scenario is not None:
            self.worker_field_kind_requested.emit(self.current_scenario.field_kind)

    def setup_simulation_thread(self):
        """设置仿真线程 - 修复版"""
        self.simulation_thread = QThread()
        # 只注入 worker 真正需要的两样东西（物理后端 + 化学 RM 的取法），
        # 不再把整个主窗口交给它。物理后端在 init_ui() 的 create_right_panel()
        # 里建好，所以现在就有；那一页建失败时压根没有这个属性，用 getattr 兜住，
        # 让 worker 构造不炸、真正用到时由 `_require_mesh()` 报明确错误。
        # rm 要等到化学初始化才创建，所以给的是"随时再问一次"的可调用对象。
        self.simulation_worker = SimulationWorker(
            mesh_system=getattr(self, 'mesh_system', None),
            rm_provider=lambda: getattr(self, 'rm', None))
        
        # 连接信号
        self.simulation_worker.moveToThread(self.simulation_thread)
        self.simulation_worker.simulation_updated.connect(self.on_simulation_update)
        self.simulation_worker.concentration_updated.connect(self.on_concentration_update)
        self.simulation_worker.field_metadata_updated.connect(self.on_field_metadata_updated)
        self.simulation_worker.particle_field_updated.connect(self.on_particle_field_updated)
        self.simulation_worker.particle_flame_updated.connect(self.on_particle_flame_updated)
        self.simulation_worker.inventory_updated.connect(self.on_inventory_updated)
        self.simulation_worker.error_occurred.connect(self.on_simulation_error)
        self.simulation_worker.experiment_failed.connect(
            self.on_experiment_failed)
        self.simulation_worker.simulation_initialized.connect(self.on_simulation_initialized)
        self.simulation_worker.particles_updated.connect(self.on_particles_updated)
        self.simulation_worker.static_solids_updated.connect(
            self.on_static_solids_updated, Qt.QueuedConnection)
        self.simulation_worker.gas_bubbles_updated.connect(
            self.on_gas_bubbles_updated, Qt.QueuedConnection)
        self.simulation_worker.status_message.connect(self.on_worker_status)
        # 重置的 ack。GUI 侧只有在收到它之后才归零界面（见 on_reset_completed），
        # 所以这里必须用队列连接，不能 Blocking：阻塞会把主线程卡在 worker 的
        # 清空过程中，而 8 s 看门狗正是用来兜住"ack 永远没回来"的情况。
        # 显式写 QueuedConnection 是必需的，不是保险：实测这台机器上 worker 的槽
        # 是在主线程的事件循环里执行的（`worker.thread()` 是仿真线程、但
        # `QThread.currentThread()` 是主线程），默认的 AutoConnection 据此判成
        # "同线程"而走 Direct —— ack 会在 `reset_all()` 内部就地执行，比排在后面
        # 的空帧还早，界归完零紧接着就被在途帧画回去。
        self.simulation_worker.reset_completed.connect(
            self.on_reset_completed, Qt.QueuedConnection)

        # 控制类调用全部排队到 worker 线程（显式 QueuedConnection，不依赖默认推断）。
        self.worker_start_requested.connect(
            self.simulation_worker.start_simulation, Qt.QueuedConnection)
        self.worker_pause_requested.connect(
            self.simulation_worker.pause_simulation, Qt.QueuedConnection)
        self.worker_stop_requested.connect(
            self.simulation_worker.stop_simulation, Qt.QueuedConnection)
        self.worker_speed_requested.connect(
            self.simulation_worker.set_speed, Qt.QueuedConnection)
        self.worker_substeps_requested.connect(
            self.simulation_worker.set_physics_substeps, Qt.QueuedConnection)
        self.worker_kinetics_scale_requested.connect(
            self.simulation_worker.set_kinetics_time_scale,
            Qt.QueuedConnection)
        self.worker_chem_ratio_requested.connect(
            self.simulation_worker.set_chem_step_ratio, Qt.QueuedConnection)
        self.worker_chem_dt_requested.connect(
            self.simulation_worker.set_chem_dt, Qt.QueuedConnection)
        self.worker_chem_real_time_requested.connect(
            self.simulation_worker.set_chem_real_time, Qt.QueuedConnection)
        self.worker_liquid_concentration_requested.connect(
            self.simulation_worker.set_liquid_molarity, Qt.QueuedConnection)
        self.worker_grain_radius_requested.connect(
            self.simulation_worker.set_solid_grain_radius, Qt.QueuedConnection)
        self.worker_heater_requested.connect(
            self.simulation_worker.set_heater, Qt.QueuedConnection)
        self.worker_vessel_requested.connect(
            self.simulation_worker.set_vessel, Qt.QueuedConnection)
        self.worker_combustion_requested.connect(
            self.simulation_worker.set_combustion, Qt.QueuedConnection)
        self.worker_fire_requested.connect(
            self.simulation_worker.set_fire, Qt.QueuedConnection)
        self.worker_field_kind_requested.connect(
            self.simulation_worker.set_field_kind, Qt.QueuedConnection)
        self.worker_field_amount_requested.connect(
            self.simulation_worker.set_field_amount, Qt.QueuedConnection)
        self.worker_particle_field_requested.connect(
            self.simulation_worker.set_particle_field, Qt.QueuedConnection)
        self.worker_particle_scale_requested.connect(
            self.simulation_worker.set_particle_log_scale, Qt.QueuedConnection)
        self.worker_reset_requested.connect(
            self.simulation_worker.reset_all, Qt.QueuedConnection)
        # 开机时界面控件里的值就是"实际配置"，worker 是在 init_ui 之后才存在的，
        # 所以这批补发一遍；同一批也用在重置后恢复默认（见 _resend_device_settings）。
        self._resend_device_settings()
        # 补发全部排在 worker 的事件队列里，这一发排在它们后面，所以 worker 记下
        # 的重置基线 = 界面补发之后的配置，而不是 worker 自己的字面量默认值。
        self.worker_settings_baseline_requested.connect(
            self.simulation_worker.capture_default_settings, Qt.QueuedConnection)
        self.worker_settings_baseline_requested.emit()
        # cleanup 停的是 worker 线程的定时器，必须在 worker 线程里执行完再退线程。
        self.worker_cleanup_requested.connect(
            self.simulation_worker.cleanup, Qt.BlockingQueuedConnection)

        # 初始化检查定时器也必须在 worker 线程里创建（QTimer 有线程归属）。
        self.simulation_thread.started.connect(
            self.simulation_worker._start_initialization_timer)

        # 【竞态修复】鼠标只投递位置，add_particles 在 worker 线程执行。
        if hasattr(self, 'opengl_widget'):
            self.opengl_widget.particles_requested.connect(
                self.simulation_worker.add_particles_request, Qt.QueuedConnection)
            self.opengl_widget.substance_requested.connect(
                self.simulation_worker.place_substance_request,
                Qt.QueuedConnection)
            self.opengl_widget.substance_key_changed.connect(
                self._select_substance_by_key)
        
        # 创建摄像机参数更新定时器
        self.camera_update_timer = QTimer()
        self.camera_update_timer.timeout.connect(self.update_camera_labels)
        self.camera_update_timer.start(100)  # 每100ms更新一次
        
        # 启动线程
        self.simulation_thread.start()
        
        # 显示初始化状态
        self.status_bar.showMessage("正在初始化仿真系统...")
    
    @Slot(bool)
    def on_simulation_initialized(self, success: bool):
        """处理仿真初始化完成信号"""
        if success:
            status_msg = "仿真系统初始化完成"
            if self.chem_initialized:
                status_msg += " - 化学系统就绪"
            else:
                status_msg += " - 化学系统初始化失败，将使用默认模式"
            
            self.status_bar.showMessage(status_msg)
            # 初始化完成才有"可开始"的资格：NOT_READY → EMPTY，开始按钮点亮。
            # 只在 NOT_READY 时切，避免把已经在跑/已重置的状态覆盖回空场。
            if self.ui_state is UiState.NOT_READY:
                self._set_ui_state(UiState.EMPTY)
        else:
            self.status_bar.showMessage("仿真系统初始化失败")
            QMessageBox.warning(self, "初始化错误", "仿真系统初始化失败，请检查依赖项")
    
    def on_scenario_changed(self, scenario_name: str):
        """场景改变时的处理"""
        # 查找选中的场景
        selected_scenario = None
        for scenario in self.scenarios:
            if scenario.name == scenario_name:
                selected_scenario = scenario
                break
        
        if selected_scenario:
            self.current_scenario = selected_scenario
            # 更新描述
            self.scenario_description.setText(selected_scenario.description)
            
            # 更新化学组分显示（如果控件存在）
            if hasattr(self, 'component_list') and self.component_list:
                components_text = "\n".join([f"• {comp}" for comp in selected_scenario.chemical_components])
                self.component_list.setText(components_text)
            
            # 更新参数控制
            self.update_scenario_parameters(selected_scenario)

            # 场景只决定"之后点击生成什么水"：切换液体类型白名单 + 默认类型，
            # 不重建 PhreeqcRM、不清场、不冻结已有粒子（用户裁决）。
            allowed = list(selected_scenario.fluid_types)
            if hasattr(self, 'opengl_widget') and self.opengl_widget is not None:
                self.opengl_widget.set_fluid_types(
                    allowed, selected_scenario.default_fluid_type)
            if hasattr(self, 'fluid_desc_layout') and self.fluid_desc_layout is not None:
                self._rebuild_fluid_desc_labels(allowed)
            if hasattr(self, 'fluid_type_label') and self.fluid_type_label is not None:
                ft = selected_scenario.default_fluid_type
                self.fluid_type_label.setText(
                    f"{ft} ({FLUID_TYPE_NAMES.get(ft, '?')})")
            if hasattr(self, '_substance_lists'):
                default_substance = next(
                    (s for s in substances.LIQUID_SUBSTANCES
                     if s.fluid_type == selected_scenario.default_fluid_type
                     and s.is_placeable), None)
                if default_substance is not None:
                    self._select_substance_by_key(default_substance.key)
            self._apply_scenario_field(selected_scenario)

    def _apply_scenario_field(self, scenario) -> None:
        """把空间分布图切到该场景的默认指标并下发（场景切换与重置后都用）。

        重置不清场景，所以重置之后指标要回到"这个场景本来该画什么"，
        而不是开机默认的自动溶质。`scenario=None`（还没选场景）退回自动溶质。
        """
        kind = "solute" if scenario is None else scenario.field_kind
        self.field_amount = False
        if hasattr(self, "field_combo"):
            for combo, value in ((self.field_combo, kind),
                                 (self.field_mode_combo, False)):
                blocker = QSignalBlocker(combo)
                index = combo.findData(value)
                combo.setCurrentIndex(index if index >= 0 else 0)
                del blocker
        self._update_field_label(kind)
        if self.simulation_worker is not None:
            self.worker_field_amount_requested.emit(False)
            self.worker_field_kind_requested.emit(kind)

    def _update_field_label(self, kind: str, amount: bool = False):
        name = self._field_display_name(kind)
        if kind == "solute":
            name = "自动溶质"
        if kind == "temperature":
            # 显示名里已带 °C，再挂浓度后缀就成了"温度（浓度 mol/kgw）"
            unit, value_range = "", TEMPERATURE_FIELD_RANGE_C
        else:
            value_range = None
            unit = ("（pH）" if kind == "ph" else
                    "（物质量 mol）" if amount else "（浓度 mol/kgw）")
        if hasattr(self, 'concentration_viz') and self.concentration_viz is not None:
            self.concentration_viz.set_field_label(name + unit, value_range)

    def _rebuild_fluid_desc_labels(self, allowed: List[int]):
        """按场景的液体白名单重建右侧"液体类型"说明行。"""
        for label in list(getattr(self, 'fluid_desc_labels', [])):
            label.setParent(None)
        self.fluid_desc_labels = []
        default_ft = None
        if getattr(self, 'current_scenario', None) is not None:
            default_ft = self.current_scenario.default_fluid_type
        for ft in allowed:
            label = QLabel(f"{ft}号液体: {FLUID_TYPE_NAMES.get(ft, '?')}")
            if ft == default_ft:
                label.setStyleSheet(
                    "color: #4fc3f7; font-weight: bold; font-size: 10px;")
            else:
                label.setStyleSheet("color: #888888; font-size: 10px;")
            self.fluid_desc_layout.addWidget(label)
            self.fluid_desc_labels.append(label)
    
    def update_scenario_parameters(self, scenario: ChemicalScenario):
        """更新场景参数控制界面"""
        # 清除现有参数控件
        for i in reversed(range(self.param_layout.count())):
            widget = self.param_layout.itemAt(i).widget()
            if widget:
                widget.setParent(None)
        
        # 添加新的参数控件
        row = 0
        for param_name, param_value in scenario.parameters.items():
            label = QLabel(f"{param_name}:")
            self.param_layout.addWidget(label, row, 0)
            
            if isinstance(param_value, (int, float)):
                spinbox = QDoubleSpinBox()
                spinbox.setRange(0.0, 1000000.0)
                spinbox.setValue(float(param_value))
                spinbox.setDecimals(6 if param_value < 1 else 2)
                self.param_layout.addWidget(spinbox, row, 1)
            
            row += 1
    
    def _render_tick(self):
        """独立 60fps 重绘驱动（GUI 线程）。只触发 repaint，不碰仿真数据。"""
        if getattr(self, 'opengl_widget', None) is not None:
            self.opengl_widget.update()

    def start_simulation(self):
        """开始仿真 - 修复版

        流体初始化 + 定时器启动都交给 worker 线程（排队信号），
        主线程只改按钮状态。见 setup_simulation_thread 的连接说明。
        """
        if self.ui_state not in (UiState.EMPTY, UiState.STOPPED):
            return
        self._set_ui_state(UiState.RUNNING)
        self.worker_start_requested.emit()
        self.render_timer.start()

    def toggle_pause(self):
        """暂停/继续仿真"""
        if self.simulation_worker is None:
            return
        if self.ui_state not in (UiState.RUNNING, UiState.PAUSED):
            return
        self.worker_pause_requested.emit()
        self._set_ui_state(UiState.PAUSED if self.ui_state is UiState.RUNNING
                           else UiState.RUNNING)

    def stop_simulation(self):
        """停止仿真"""
        if self.simulation_worker:
            self.worker_stop_requested.emit()

        if getattr(self, 'render_timer', None) is not None:
            self.render_timer.stop()

        # NOT_READY 不动：初始化都失败了，"开始"和"重置"仍不该给点
        if self.ui_state is not UiState.NOT_READY:
            self._set_ui_state(UiState.STOPPED)

        self.status_bar.showMessage("仿真已停止")

    @Slot(str)
    def on_worker_status(self, message: str):
        """worker 线程的状态/失败信息统一走信号回主线程显示。"""
        self.status_bar.showMessage(message)
    
    def reset_simulation(self):
        """重置场景：只发请求，界面等 worker 的 ack（设计文档 §3.3）。

        UI 数字此刻一个都不动。worker 清场之前可能已经排了几个
        `particles_updated`/`simulation_updated`，同线程→同接收者的 queued 信号按
        发射顺序投递，它们必然先于 `reset_completed` 到达；现在就归零的话，
        旧帧会把标签、分布图和渲染又刷回上一个数字。
        """
        if self.simulation_worker is None:
            self.status_bar.showMessage("仿真线程尚未就绪，无法重置")
            return
        # 正在跑或暂停中才需要确认：这时重置会连"已经反应一半"的化学状态
        # 一起丢掉，属于不可撤销动作。
        if self.ui_state in (UiState.RUNNING, UiState.PAUSED):
            if not self._confirm_reset_while_running():
                return

        self._set_ui_state(UiState.RESETTING)
        self.status_bar.showMessage("正在重置：清空粒子与化学/热学状态…")
        self._reset_watchdog.start(self.RESET_ACK_TIMEOUT_MS)
        self.worker_reset_requested.emit()

    def _confirm_reset_while_running(self) -> bool:
        """运行/暂停中重置前求确认。

        offscreen（无头测试与 CI）没有可以应答的人，弹窗会把测试挂死，
        所以这种平台下直接继续。
        """
        app = QApplication.instance()
        if app is not None and app.platformName() == "offscreen":
            return True
        answer = QMessageBox.question(
            self, "重置场景",
            "重置会销毁当前全部粒子、固/气库存与化学/热学状态，"
            "并把设备设置和相机恢复到默认值。\n已反应的物质不会保留。确认重置？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    @Slot(bool, str)
    def on_reset_completed(self, ok: bool, message: str):
        """worker 清空完成的 ack —— 只有到这一刻才允许改界面。

        `ok=False` 时保留现场：物理后端或化学层清到一半失败绝不能显示成
        "0 个粒子"，那是假干净的数字（决策 D4）。失败详情已经由
        `error_occurred` 弹过框，这里只补状态栏。
        """
        self._reset_watchdog.stop()
        if not ok:
            logger.error("重置未完成: %s", message)
            # 现场还在（多半还在跑过一段），回到 STOPPED 让用户能再点一次重置
            self._set_ui_state(UiState.STOPPED)
            self.status_bar.showMessage(message)
            return

        self._clear_simulation_display()
        self._restore_device_controls()
        self.reset_camera_view()  # 裁决 4：重置连同视角一起回默认
        # 幂等兜底：worker 已经发过空帧，这里再直接清一次渲染状态，
        # 保证 colored_particle_count 也归零（下一批粒子才会重新上色）。
        if getattr(self, 'opengl_renderer', None) is not None:
            self.opengl_renderer.reset_particles()
        # 引擎与化学都确认空了才进 EMPTY：这时"重置"没有内容可清，按 §3.6 熄灭
        self._set_ui_state(UiState.EMPTY)
        self.status_bar.showMessage(message)

    def _on_reset_timeout(self):
        """8 s 没等到 ack：worker 大概率卡在一帧里，界面保持原样让用户重试。"""
        logger.warning("重置 ack 在 %d ms 内没有回来", self.RESET_ACK_TIMEOUT_MS)
        # 清空到底做没做不知道，所以不敢装 EMPTY；留在 STOPPED，
        # "开始"能点、"重置"也能再点一次。
        self._set_ui_state(UiState.STOPPED)
        self.status_bar.showMessage(
            "重置超时：worker 未在 %d s 内应答，请稍后重试"
            % (self.RESET_ACK_TIMEOUT_MS // 1000))

    def _set_ui_state(self, state: UiState) -> None:
        """改状态并立刻把按钮态铺开。全窗口只有这一个入口。"""
        self.ui_state = state
        self._apply_ui_state()

    def _apply_ui_state(self) -> None:
        """四个控制按钮的可点性与暂停按钮文案，只在这一个函数里派生（§3.6）。

        派生表（设计文档 §3.6）：

        | 状态 | 开始 | 暂停/继续 | 停止 | 重置 |
        |---|---|---|---|---|
        | NOT_READY | ✗ | ✗ | ✗ | ✗ |
        | EMPTY | ✅ | ✗ | ✗ | ✗（没有内容可重置） |
        | RUNNING / PAUSED | ✗ | ✅（"暂停"/"继续"） | ✅ | ✅（先弹确认） |
        | STOPPED | ✅（继续跑） | ✗ | ✗ | ✅ |
        | RESETTING | ✗ | ✗ | ✗ | ✗（重复点会排第二次清空） |
        """
        if not hasattr(self, "start_btn"):   # init_ui 还没建按钮组
            return
        running = self.ui_state in (UiState.RUNNING, UiState.PAUSED)
        self.start_btn.setEnabled(
            self.ui_state in (UiState.EMPTY, UiState.STOPPED))
        self.pause_btn.setEnabled(running)
        self.pause_btn.setText("继续" if self.ui_state is UiState.PAUSED else "暂停")
        self.stop_btn.setEnabled(running)
        self.reset_btn.setEnabled(
            self.ui_state in (UiState.RUNNING, UiState.PAUSED, UiState.STOPPED))

    def _clear_simulation_display(self):
        """把"现场读数"全部归零：标签、分布图、库存表与它们的缓存。"""
        self.frame_label.setText("0")
        self.particle_label.setText("0")
        self.chem_step_label.setText("否")
        self.chem_time_label.setText("0s")
        self.temperature_label.setText("25.0 °C")
        self.pressure_label.setText("1.01 bar（开口）")
        self.combustion_heat_label.setText("0 W")
        self.combustion_fuel_label.setText("无")
        self.fire_label.setText("无火")
        self.fire_label.setStyleSheet("")
        self._fire_warn = False
        self.vessel_state_label.setText("开口")
        self._pressure_warn = False
        self._vessel_burst_shown = False
        self._phase_totals = {
            "decomposition_mol": 0.0,
            "h2o2_decomposed_mol": 0.0,
            "exsolved_gas_mol": 0.0,
            "volatilized_mol": 0.0,
            "sublimed_mol": 0.0,
        }
        self.phase_transition_label.setText("无")
        self.observation_label.setText("无")
        self.pressure_label.setStyleSheet("")
        self.vessel_state_label.setStyleSheet("")

        # 清除浓度可视化
        self.concentration_viz.clear()
        # 三个缓存都必须一起清：只清界面的话，下一次"重画整帧"（着色、图例、
        # 库存）会拿上一场的旧数据当本场的。
        self.last_ph_data = None
        self.last_particle_field = None
        self._flame_rgb = np.zeros((0, 3), dtype=np.float64)
        self._flame_mask = np.zeros(0, dtype=bool)
        self.inventory_table.setRowCount(0)
        self.inventory_summary.setText("等待仿真数据...")
        self._update_particle_color_legend()

    def _capture_control_settings(self) -> Dict[str, object]:
        """抄一份设备/参数控件的当前值，作为"重置后回到这里"的锚点。

        只可能在 `init_ui()` 之后、任何用户输入之前调用一次。
        `getattr(..., None)`：物质库那批控件只在有 3D 后端时才建
        （`grain_radius_spin` 在 `create_substance_dock` 里），缺了就跳过。
        """
        snapshot = {}
        for name in self.DEFAULT_RESTORED_CONTROLS:
            widget = getattr(self, name, None)
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                snapshot[name] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                snapshot[name] = widget.currentData()
            else:                    # QSpinBox / QDoubleSpinBox / QSlider
                snapshot[name] = widget.value()
        return snapshot

    def _restore_device_controls(self) -> None:
        """设备/器具控件回到开机快照（裁决 3），下发沿控件自己的信号走。

        这里故意不设 QSignalBlocker：值真的变了就必然触发该控件的槽，槽会更新
        界面镜像并把新值排队发给 worker——"恢复默认"和"用户亲手拧回去"走的正是
        同一条路，不必在这儿重复一遍下发逻辑。没被碰过的控件值不变、不发信号，
        而 worker 在 `reset_all()` 里已经把这些镜像恢复成默认了，两边自然对齐。
        """
        for name, value in self._default_control_values.items():
            widget = getattr(self, name, None)
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                index = widget.findData(value)
                if index >= 0:
                    widget.setCurrentIndex(index)
            else:
                widget.setValue(value)

        # 液体浓度的默认是"浓度表里没有这一号"（= 用 phreeqc_config 实测过的
        # 默认成分），清空字典才是恢复默认，回填一个数字不是。worker 侧同一件
        # 事在 `_restore_default_settings()` 里做了，无需下发。
        self._liquid_molarity = {}
        if self._conc_fluid is not None:
            # _sync_conc_controls 自带 blocker 且按"表里缺席"取默认值，
            # 所以它只会把显示恢复到该液体的默认浓度，不会反过来固化一条记录。
            self._sync_conc_controls(self._conc_fluid)
        # 分布指标跟着当前场景回位（重置不清场景）
        self._apply_scenario_field(self.current_scenario)
        # 整批重发一次：成对控件逐只回位时，先回的开关会拿同伴的旧值推一发（实测
        # 让 worker 短暂停在 1234 W）。重发保证"队列里最后一发是成套的默认值"。
        self._resend_device_settings()

    def reset_camera_view(self):
        """重置摄像机视图到默认位置"""
        if hasattr(self, 'opengl_renderer'):
            # 用 CONFIG 里的默认值。原来这里硬写 distance=1.0，
            # 相当于把镜头怼进杯子里：粒子被投影成几十像素的大色块，
            # 整片水看起来是一团糊，完全看不出水面。
            self.opengl_renderer.camera_target = np.asarray(CONFIG.CAMERA_TARGET,
                                                            dtype=np.float64).copy()
            self.opengl_renderer.camera_angle_x = CONFIG.CAMERA_ANGLE_X
            self.opengl_renderer.camera_angle_y = CONFIG.CAMERA_ANGLE_Y
            self.opengl_renderer.camera_distance = CONFIG.CAMERA_DISTANCE

            # 更新显示标签
            self.update_camera_labels()

            # 触发重绘
            if hasattr(self, 'opengl_widget'):
                self.opengl_widget.update()

            self.status_bar.showMessage("摄像机视图已重置")
    
    def update_camera_labels(self):
        """更新摄像机参数显示标签"""
        if hasattr(self, 'opengl_renderer'):
            # 更新角度显示（转换为度数便于理解）
            angle_x_deg = math.degrees(self.opengl_renderer.camera_angle_x)
            angle_y_deg = math.degrees(self.opengl_renderer.camera_angle_y)
            
            self.camera_angle_x_label.setText(f"{angle_x_deg:.1f}°")
            self.camera_angle_y_label.setText(f"{angle_y_deg:.1f}°")
            self.camera_distance_label.setText(f"{self.opengl_renderer.camera_distance:.2f}")
            
            # 更新液体类型显示
            if hasattr(self, 'opengl_widget') and hasattr(self.opengl_widget, 'current_fluid_type'):
                fluid_type = self.opengl_widget.current_fluid_type
                self.fluid_type_label.setText(
                    f"{fluid_type} ({FLUID_TYPE_NAMES.get(fluid_type, '?')})")

                # 更新液体类型描述颜色（只在类型变化时改样式表：
                # setStyleSheet 每 100 ms 重解析一次 CSS 并触发 polish/重绘）
                if fluid_type != getattr(self, '_last_fluid_type', None):
                    self._last_fluid_type = fluid_type
                    self._sync_conc_controls(fluid_type)
                    allowed = getattr(self.opengl_widget, 'allowed_fluid_types',
                                      [1, 2, 3])
                    for i, label in enumerate(self.fluid_desc_labels):
                        # 说明行按 allowed 顺序排列，第 i 行对应 allowed[i]
                        if i < len(allowed) and allowed[i] == fluid_type:
                            label.setStyleSheet("color: #4fc3f7; font-weight: bold; font-size: 10px;")
                        else:
                            label.setStyleSheet("color: #888888; font-size: 10px;")
    
    def update_speed(self, value: int):
        """更新仿真速度"""
        speed = value / 10.0
        self.speed_label.setText(f"{speed:.1f}x")
        if self.simulation_worker:
            self.worker_speed_requested.emit(speed)

    def on_heater_changed(self, *args):
        """底部加热器控件变化：镜像状态并排队发给 worker。"""
        self._heater_enabled = self.heater_check.isChecked()
        self._heater_power_w = float(self.heater_power_spin.value())
        data = self.heater_region_combo.currentData()
        self._heater_region_fraction = (
            float(data) if data is not None else 1.0)
        self.worker_heater_requested.emit(
            self._heater_power_w, self._heater_region_fraction,
            self._heater_enabled)

    def on_vessel_changed(self, *args):
        """容器开口/密封与预设变化：镜像状态并排队发给 worker。"""
        self._vessel_mode = (
            "closed" if self.vessel_closed_check.isChecked() else "open")
        key = self.vessel_preset_combo.currentData()
        if key:
            self._vessel_preset = str(key)
        self.vessel_preset_combo.setEnabled(self._vessel_mode == "closed")
        self.worker_vessel_requested.emit(
            self._vessel_mode, self._vessel_preset)

    def on_combustion_changed(self, *args):
        """燃烧开关/点火口径变化：镜像状态并排队发给 worker。"""
        self._combustion_enabled = self.combustion_check.isChecked()
        self._ignition_auto = self.ignition_auto_check.isChecked()
        self._ignition_threshold_c = float(
            self.ignition_threshold_spin.value())
        self.ignition_threshold_spin.setEnabled(
            self._combustion_enabled and not self._ignition_auto)
        line = (math.inf if self._ignition_auto
                else self._ignition_threshold_c)
        self.worker_combustion_requested.emit(
            self._combustion_enabled, line)

    def on_fire_changed(self, *args):
        """火焰蔓延开关/参数变化：镜像状态并排队发给 worker。"""
        self._fire_enabled = self.fire_check.isChecked()
        self._fire_spread_mm_s = float(self.fire_spread_spin.value())
        self._fire_reach_mm = float(self.fire_reach_spin.value())
        self._fire_spark_mm = float(self.fire_spark_spin.value())
        for widget in (self.fire_spread_spin, self.fire_reach_spin,
                       self.fire_spark_spin):
            widget.setEnabled(self._fire_enabled)
        self.worker_fire_requested.emit(
            self._fire_enabled, self._fire_spread_mm_s,
            self._fire_reach_mm, self._fire_spark_mm)

    def _update_fire_status(self, stats: dict) -> None:
        """火焰前沿读数：本帧在烧的燃料粒子数与单元数（0 就是真没火）。"""
        if not stats.get("fire_enabled", False):
            text, hot = "未启用（勾选「火焰蔓延」后生效）", False
        else:
            particles = int(stats.get("burning_particles", 0) or 0)
            cells = int(stats.get("burning_cells", 0) or 0)
            if particles or cells:
                text = f"{particles} 颗燃料粒子 · {cells} 个燃料单元在烧"
                hot = True
            elif stats.get("oxygen_starved"):
                text = "缺氧熄灭"
                hot = False
            else:
                text = "无火（物质库「工具 → 点火」后点击烧杯）"
                hot = False
        self.fire_label.setText(text)
        if hot != getattr(self, "_fire_warn", False):
            self._fire_warn = hot
            self.fire_label.setStyleSheet(
                "color: #ff8a34; font-weight: bold;" if hot else "")

    @Slot(dict)
    def on_simulation_update(self, stats: dict):
        """处理仿真更新"""
        # 更新状态显示
        self.frame_label.setText(str(stats.get("frame", 0)))
        self.particle_label.setText(str(stats.get("n_particles", 0)))
        self.chem_step_label.setText("是" if stats.get("chemical_step", False) else "否")
        self.chem_time_label.setText(f"{stats.get('chem_time', 0):.1f}s")
        # 自动模式把本帧实际用的化学步长显示出来，用户能看到它跟着物理累计时间变
        dt_used = stats.get("chem_dt_used")
        if self._chem_real_time and isinstance(dt_used, (int, float)) and dt_used > 0:
            self.chem_dt_auto_label.setText(
                f"自动值: {float(dt_used) * 1000:.1f} ms/化学步"
                f"（≈{1.0 / float(dt_used):.1f} 步/s，化学时间＝物理时间）")

        # 温度 / 压力 / 燃烧读数
        t_max = stats.get("temperature_max_c")
        if isinstance(t_max, (int, float)) and np.isfinite(t_max):
            suffix = "（已达上限）" if stats.get("temperature_limited") else ""
            self.temperature_label.setText(f"{float(t_max):.1f} °C{suffix}")

        p_bar = stats.get("vessel_pressure_bar")
        limit = stats.get("vessel_limit_bar")
        if isinstance(p_bar, (int, float)) and np.isfinite(p_bar):
            if stats.get("vessel_mode") == "closed" and limit:
                self.pressure_label.setText(
                    f"{float(p_bar):.2f} / {float(limit):.2f} bar")
                warn = float(p_bar) >= 0.8 * float(limit)
            else:
                self.pressure_label.setText(f"{float(p_bar):.2f} bar（开口）")
                warn = False
            if warn != self._pressure_warn:
                self._pressure_warn = warn
                self.pressure_label.setStyleSheet(
                    "color: #ff5252; font-weight: bold;" if warn else "")

        heat_w = stats.get("combustion_heat_w")
        if isinstance(heat_w, (int, float)) and np.isfinite(heat_w):
            self.combustion_heat_label.setText(f"{float(heat_w):.1f} W")

        rates = stats.get("combustion_fuel_rates")
        if isinstance(rates, dict):
            valid_rates = [
                (str(name), float(rate))
                for name, rate in rates.items()
                if isinstance(rate, (int, float)) and np.isfinite(float(rate))
                and float(rate) > 0.0
            ]
            if valid_rates:
                valid_rates.sort(key=lambda item: item[1], reverse=True)
                self.combustion_fuel_label.setText(" · ".join(
                    f"{name} {rate:.3g} mol/s"
                    for name, rate in valid_rates[:4]))
            else:
                self.combustion_fuel_label.setText("无")
        else:
            self.combustion_fuel_label.setText("无")

        self._update_fire_status(stats)

        # 相变累计读数：分解 / H2O2 催化 / 析气 / 挥发 / 升华。
        phase_labels = (
            ("decomposition_mol", "分解"),
            ("h2o2_decomposed_mol", "H₂O₂"),
            ("exsolved_gas_mol", "析气"),
            ("volatilized_mol", "挥发"),
            ("sublimed_mol", "升华"),
        )
        changed = False
        for key, _label in phase_labels:
            value = stats.get(key)
            if (isinstance(value, (int, float))
                    and np.isfinite(float(value)) and float(value) > 0.0):
                self._phase_totals[key] += float(value)
                changed = True
        if changed or not any(self._phase_totals.values()):
            parts = [
                f"{label} {self._phase_totals[key]:.3g} mol"
                for key, label in phase_labels
                if self._phase_totals[key] > 0.0
            ]
            self.phase_transition_label.setText(
                " · ".join(parts) if parts else "无")

        # 现象行：只报本帧发生过的（升华和显色会帧帧成立，化合只在反应那一帧）。
        # 文案来自化学层，这里不改写、不补色。
        seen_texts: List[str] = []
        for _key, text in (stats.get("observations") or ()):
            text = str(text)
            if text and text not in seen_texts:
                seen_texts.append(text)
        self.observation_label.setText(" · ".join(seen_texts) if seen_texts else "无")

        if stats.get("experiment_failed"):
            vessel_text = "已碎裂"
            burst = True
        elif stats.get("vessel_mode") == "closed" and limit:
            vessel_text = f"密封 ≤{float(limit):g} bar"
            burst = False
        else:
            vessel_text = "开口"
            burst = False
        self.vessel_state_label.setText(vessel_text)
        if burst != self._vessel_burst_shown:
            self._vessel_burst_shown = burst
            self.vessel_state_label.setStyleSheet(
                "color: #ff5252; font-weight: bold;" if burst else "")

    @Slot(str)
    def on_experiment_failed(self, reason: str):
        """容器碎裂/爆燃：停表并明确提示实验失败。"""
        logger.error("实验失败: %s", reason)
        self.stop_simulation()
        self.status_bar.showMessage(f"实验失败：{reason}")
        QMessageBox.critical(self, "实验失败", f"实验失败：\n{reason}")
    
    @Slot(np.ndarray)
    def on_concentration_update(self, concentration_data: np.ndarray):
        """处理浓度数据更新"""
        self.concentration_viz.update_concentration_data(concentration_data)
    
    @Slot(np.ndarray, np.ndarray, np.ndarray, np.ndarray)
    def on_static_solids_updated(self, positions: np.ndarray, radii: np.ndarray,
                                 flame_rgb: np.ndarray,
                                 burning: np.ndarray):
        if getattr(self, 'opengl_renderer', None) is not None:
            self.opengl_renderer.update_static_solids(
                positions, radii, flame_rgb, burning)
            if getattr(self, 'opengl_widget', None) is not None:
                self.opengl_widget.update()

    @Slot(np.ndarray, np.ndarray)
    def on_gas_bubbles_updated(self, positions: np.ndarray, radii: np.ndarray):
        if getattr(self, 'opengl_renderer', None) is not None:
            self.opengl_renderer.update_gas_bubbles(positions, radii)
            if getattr(self, 'opengl_widget', None) is not None:
                self.opengl_widget.update()

    @Slot(np.ndarray)
    def on_particles_updated(self, particle_positions: np.ndarray):
        """处理粒子数据更新（位置；颜色由 on_ph_data_updated 单独刷新）"""
        try:
            if hasattr(self, 'opengl_widget') and hasattr(self, 'opengl_renderer'):
                renderer = self.opengl_renderer
                # 在GUI线程中更新OpenGL渲染器。
                # 这里不再传 ph_values：那会让 convert_ph_to_color 每帧跑第二遍
                # （on_ph_data_updated 已经跑过一遍），10M 粒子时是每帧多花数秒，
                # 而且用的是上一帧的旧 pH。位置更新只管位置。
                renderer.update_particles(particle_positions)

                # 新增粒子 / 颜色 VBO 刚被重建时，尾部还没有颜色。只补新增那段，
                # 不重算整帧（决策 D3：老粒子行号不变，颜色仍然有效）。
                n = renderer.particle_count
                colored = renderer.colored_particle_count
                if n > colored:
                    renderer.fill_new_particle_colors(colored, n)

                # 强制触发重绘（同一帧内的多次 update() 会被 Qt 合并）
                self.opengl_widget.update()
        except Exception as e:
            logger.warning(f"粒子渲染更新失败: {e}")
            logger.warning(traceback.format_exc())

    @Slot(np.ndarray)
    def on_ph_data_updated(self, ph_data: np.ndarray):
        """处理pH数据更新 - 修复版：增强线程安全和错误处理"""
        try:
            # 确保在GUI线程中执行
            if not hasattr(self, 'opengl_widget') or not self.opengl_widget.isValid():
                logger.warning("OpenGL上下文无效，跳过pH颜色更新")
                return
            
            self.last_ph_data = ph_data.copy() if ph_data is not None else None
            
            # 如果已经有粒子数据，立即更新颜色
            if (hasattr(self, 'opengl_renderer') and 
                hasattr(self.opengl_renderer, 'particle_count') and 
                self.last_ph_data is not None):
                
                # 获取当前粒子数量
                current_particle_count = self.opengl_renderer.particle_count
                
                # 安全检查：确保粒子数量有效
                if current_particle_count <= 0:
                    return
                
                # 截取对应数量的pH数据
                if len(self.last_ph_data) >= current_particle_count:
                    ph_subset = self.last_ph_data[:current_particle_count]
                    
                    # 【决策 D9】NaN 原样交给 convert_ph_to_color，逐粒子画
                    # 「无数据」色；有值的粒子不受影响，绝不整帧替换成 7.0。
                    try:
                        particle_colors = self.opengl_renderer.convert_ph_to_color(ph_subset)
                    except Exception as e:
                        logger.error(f"pH数据转换颜色失败: {e}")
                        logger.error(traceback.format_exc())
                        particle_colors = np.full((len(ph_subset), 3), [0.5, 0.5, 0.5])
                    
                    # 本槽本身就在 GUI 线程，直接更新；原来每帧再投一个
                    # QTimer.singleShot(0, lambda) 会额外堆一条事件和一份闭包。
                    try:
                        self.safe_update_particle_colors(particle_colors)
                    except Exception as e:
                        logger.error(f"粒子颜色更新失败: {e}")
                        logger.error(traceback.format_exc())
                        return
                    
                    # 触发OpenGL重绘
                    if hasattr(self, 'opengl_widget'):
                        self.opengl_widget.update()
                        
        except Exception as e:
            logger.error(f"pH数据处理失败: {e}")
            logger.error(traceback.format_exc())
    
    def safe_update_particle_colors(self, particle_colors: np.ndarray):
        """安全的粒子颜色更新方法，防止OpenGL上下文冲突"""
        try:
            # 检查OpenGL上下文是否有效
            if not hasattr(self, 'opengl_renderer') or not hasattr(self, 'opengl_widget'):
                logger.warning("OpenGL渲染器或部件不可用")
                return
            
            if not self.opengl_widget.isValid():
                logger.warning("OpenGL上下文无效，跳过颜色更新")
                return
            
            # 确保在正确的线程中执行
            if not self.opengl_widget.context().isValid():
                logger.warning("OpenGL上下文无效")
                return
            
            # 检查颜色数据有效性
            if particle_colors is None or len(particle_colors) == 0:
                logger.warning("无效的颜色数据")
                return
            
            # 确保颜色数据格式正确
            if len(particle_colors.shape) != 2 or particle_colors.shape[1] != 3:
                logger.error(f"颜色数据格式错误: {particle_colors.shape}")
                return
            
            # 检查NaN和Inf值（一趟 isfinite 扫完，原来 isnan+isinf 是两趟）
            if not np.all(np.isfinite(particle_colors)):
                logger.error("颜色数据包含无效值，使用默认颜色")
                particle_colors = np.full((len(particle_colors), 3), [0.5, 0.5, 0.5])
            
            # 执行颜色更新
            self.opengl_renderer.update_particle_colors(particle_colors)
            logger.debug(f"安全更新了 {len(particle_colors)} 个粒子的颜色")
            
        except Exception as e:
            logger.error(f"安全颜色更新失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    @Slot(str)
    def on_simulation_error(self, error_msg: str):
        """处理仿真错误"""
        logger.error(f"仿真错误: {error_msg}")
        QMessageBox.critical(self, "仿真错误", error_msg)
        self.stop_simulation()
    
    def closeEvent(self, event):
        """窗口关闭事件 - 修复版"""
        # 停止摄像机更新定时器
        if hasattr(self, 'camera_update_timer'):
            self.camera_update_timer.stop()
        if getattr(self, 'render_timer', None) is not None:
            self.render_timer.stop()
            
        # 停止仿真线程
        # cleanup 停的是 worker 线程里的定时器，必须在 worker 线程执行；
        # 用 BlockingQueuedConnection 保证它跑完再退线程。
        # 线程已退出时不能再发阻塞排队信号（会永远等不到接收方）。
        if self.simulation_worker:
            if self.simulation_thread is not None and self.simulation_thread.isRunning():
                self.worker_cleanup_requested.emit()
            self.simulation_worker.deleteLater()
        
        if self.simulation_thread:
            self.simulation_thread.quit()
            # 等待线程结束，但设置超时防止无限等待
            if not self.simulation_thread.wait(3000):  # 3秒超时
                logger.warning("仿真线程未能正常退出")
            
        event.accept()

def main():
    """主函数"""
    print("启动化学-物理耦合仿真GUI应用...")

    # 物质库回填必须排在化学系统建立之前：YAML 里的相名与气体组分决定
    # SELECTED_OUTPUT 列和 EQ 块，回填晚了这套构建就还是旧值。
    if substance_library is None:
        print("[物质库] 回填器不可用（多半是没装 PyYAML），沿用代码内置数值")
    else:
        applied, message = substance_library.apply_at_startup()
        print(f"[物质库] {'已回填' if applied else '未回填'}：{message}")
    
    # 设置OpenGL格式
    from PySide6.QtGui import QSurfaceFormat
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)
    
    # 创建应用
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # 创建主窗口
    try:
        window = CoupledSimulationMainWindow()
        window.show()
        print("应用启动成功")
        return app.exec()
    except Exception as e:
        logger.error(f"应用启动失败: {e}")
        QMessageBox.critical(None, "启动错误", f"应用启动失败: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())