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
import time
import json
import logging
import math
import traceback
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import combustion
import fire
import substances
from thermal_model import CHEM_MAX_TEMPERATURE_C, MAX_TEMPERATURE_C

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
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QSlider, QLabel, QCheckBox, QComboBox, QGroupBox,
    QTextEdit, QSplitter, QFrame, QTabWidget, QGridLayout, QLineEdit,
    QDoubleSpinBox, QSpinBox, QProgressBar, QFileDialog, QMessageBox,
    QDockWidget, QScrollArea, QListWidget, QListWidgetItem,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView
)
from PySide6.QtCore import (
    Qt, QTimer, Signal, Slot, QObject, QThread, QRect, QSignalBlocker)
from PySide6.QtGui import QFont, QColor, QPainter, QPen, QBrush, QImage
from PySide6.QtOpenGLWidgets import QOpenGLWidget

# 项目模块导入
try:
    from modular_mesh_system.core.mesh_factory import create_mesh_system
    from modular_mesh_system.renderer.opengl_renderer import OpenGLRenderer
    from modular_mesh_system.utils.config import CONFIG
    from modular_mesh_system.utils.helpers import calculate_camera_position
    MODULAR_MESH_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入模块化网格系统: {e}")
    MODULAR_MESH_AVAILABLE = False

try:
    from coupled_simulation import (
        CoupledSimulation, Particle, GAS_MOLAR_VOLUME_L,
        CHEM_STEP_RATIO, DEFAULT_CHEM_DT)
    COUPLED_SIM_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入耦合仿真模块: {e}")
    COUPLED_SIM_AVAILABLE = False

try:
    from vessel_model import VESSEL_PRESETS
except ImportError as e:
    print(f"警告: 无法导入容器预设: {e}")
    VESSEL_PRESETS = {}

try:
    from phreeqc_config import (
        FLUID_TYPE_NAMES, WATER_COMPOSITIONS, liquid_molarity_bounds,
        selected_output_species)
except ImportError as e:
    print(f"警告: 无法导入 phreeqc_config: {e}")
    FLUID_TYPE_NAMES = {1: "水", 2: "盐酸 (HCl)", 3: "氢氧化钠溶液 (NaOH)"}
    WATER_COMPOSITIONS = {1: None, 2: None, 3: None}
    liquid_molarity_bounds = None

    def selected_output_species(headings):
        return [h[2:h.index("(")] for h in headings
                if str(h).startswith("m_") and "(mol/kgw)" in str(h)]

# 配置日志：默认 INFO；诊断时用 PHREEGUI_LOG_LEVEL=DEBUG 启动
logging.basicConfig(
    level=getattr(logging, os.environ.get("PHREEGUI_LOG_LEVEL", "INFO").upper(),
                  logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# 物质库的标签页顺序（固体/液体/气体 + 工具）。索引即 QTabWidget 的页号，
# 三处用到（建页、切页、按 key 反查页），必须共用同一个元组，否则加了
# "工具"页之后切页会选错列表。
SUBSTANCE_PHASE_TABS = (
    substances.PHASE_SOLID, substances.PHASE_LIQUID,
    substances.PHASE_GAS, substances.PHASE_TOOL)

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

class ChemistryVisualizationWidget(QWidget):
    """化学浓度可视化组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.concentration_data = np.zeros((50, 50))  # 50x50网格用于显示
        self.colorbar_width = 30
        self.colorbar_height = 200
        self._image = None          # 预渲染的热力图
        self._image_rgb = None      # 保持 QImage 底层缓冲有效
        self._colorbar_img = None   # 预渲染的色条
        self._min_val = 0.0
        self._max_val = 0.0
        # 标题里的指标名：场景决定看「溶质浓度 / pH / 溶解态铁 …」，
        # 不能让三个场景都用同一句「化学场分布」，否则看不出区别。
        self._field_label = "化学场"
        # (下限, 上限)：两者都为 None 时按数据自动量程；温度场用固定量程。
        self._value_range = (None, None)

    _LUT = None  # 256 级颜色查找表（首次使用时构建）

    @classmethod
    def _colormap(cls, normalized: np.ndarray) -> np.ndarray:
        """蓝->绿->红渐变，返回 (..., 3) uint8。

        原来每个像素都要算 6 次浮点运算+3 个临时数组，50x50 时耗时约 0.23 ms，
        数据形状被 pad 到 1000x50 时涨到 1.3 ms。改为 256 级 LUT 查表后
        只做一次量化+索引，耗时与像素数近乎线性但常数小一个量级。"""
        if cls._LUT is None:
            n = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            low = n < 0.5
            r = np.where(low, 510.0 * n, 255.0 * (2.0 * n - 0.5))
            g = np.where(low, 510.0 * n, 255.0 * (2.0 - 2.0 * n))
            b = np.where(low, 255.0 * (1.0 - 2.0 * n), 0.0)
            cls._LUT = np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)

        idx = np.clip(normalized * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return cls._LUT[idx]

    def paintEvent(self, event):
        """绘制化学浓度热力图（只 drawImage，不再逐格画矩形）"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        if self._image is None:
            painter.setPen(QPen(QColor(150, 150, 150)))
            painter.setFont(QFont("Arial", 12))
            painter.drawText(self.rect(), Qt.AlignCenter, "等待仿真数据...")
            return

        margin = 20
        # 右边要留出"色条本体 + 读数文字"的位置，否则色条被切掉一条、
        # 读数（温度场尤其要看数）整段画到控件外面看不见。
        right_room = self.colorbar_width + 46
        width = self.width() - right_room - 2 * margin
        height = self.height() - 40

        painter.drawImage(QRect(margin, margin, max(1, width), max(1, height)),
                          self._image)
        self.draw_colorbar(painter, margin + width + 10, margin,
                           self._min_val, self._max_val)

        painter.setPen(QPen(QColor(255, 255, 255)))
        title_font = QFont(self.font())
        title_font.setPointSize(10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.drawText(margin, 15, f"{self._field_label}（X–Z 平面）")
        painter.setFont(QFont("Arial", 8))
        painter.setPen(QPen(QColor(180, 180, 180)))
        painter.drawText(margin, margin + height + 14, "X →")
        painter.drawText(margin + width - 24, margin + height + 14, "Z ↓")

    def draw_colorbar(self, painter, x, y, min_val, max_val):
        """绘制色条（渐变图只生成一次）"""
        bar_width = self.colorbar_width
        bar_height = self.colorbar_height

        if self._colorbar_img is None:
            # 顶部 = 最大值，底部 = 最小值
            norm = np.linspace(1.0, 0.0, 100, dtype=np.float64).reshape(100, 1)
            rgb = self._colormap(norm)  # (100, 1, 3)
            self._colorbar_img = QImage(np.ascontiguousarray(rgb).data, 1, 100, 3,
                                        QImage.Format_RGB888).copy()

        painter.drawImage(QRect(int(x), int(y), int(bar_width), int(bar_height)),
                          self._colorbar_img)

        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.setFont(QFont("Arial", 8))
        painter.drawText(int(x + bar_width + 5), int(y + 10), f"{max_val:.2f}")
        painter.drawText(int(x + bar_width + 5), int(y + bar_height - 5), f"{min_val:.2f}")

    def clear(self):
        """清空热力图（重置仿真时用）"""
        self.concentration_data = np.zeros((50, 50))
        self._image = None
        self._image_rgb = None
        self.update()

    def set_field_label(self, name: str, value_range=None):
        """设置分布图标题里的指标名与色条量程（场景/指标切换时由主窗口调用）。

        value_range=(下限, 上限) 表示按固定量程上色（温度场要用环境温度→
        硬钳上限，不能让自动量程把 25 °C 附近的噪声显示成整幅蓝→红）；
        传 None 表示回到按数据自动量程。
        """
        name = (name or "").strip()
        if value_range is None:
            range_key = (None, None)
        else:
            range_key = (float(value_range[0]), float(value_range[1]))
        if range_key == self._value_range and (not name or name == self._field_label):
            return
        if name:
            self._field_label = name
        self._value_range = range_key
        self.update()

    # 无数据单元（NaN）用中性灰，和「蓝→绿→红」色带明显区分
    _NO_DATA_RGB = np.array([58, 62, 72], dtype=np.uint8)

    def update_concentration_data(self, data: np.ndarray):
        """更新浓度数据（重采样成显示网格 + 预渲染成 QImage）。

        输入是 get_2d_field() 的 (n_dim, n_dim) 空间场（行 = z、列 = x），
        也可能是旧的一维数组（沿最后兼容）。含 NaN 的单元是「该竖直柱
        本步没有化学数据」，画成中性灰，不再因为一个 NaN 就整帧丢弃。
        """
        if data is None or data.size == 0:
            return

        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)

        rows, cols = self.concentration_data.shape

        # 抽稀/复制到显示网格。10x10 的化学场会被平滑放大，视觉上就是
        # 连续场；不要在源数据上做 stride 抽样后再 pad（会把真实分布打乱）。
        src_r, src_c = arr.shape
        row_idx = np.clip((np.arange(rows) * src_r / rows).astype(np.int64), 0, src_r - 1)
        col_idx = np.clip((np.arange(cols) * src_c / cols).astype(np.int64), 0, src_c - 1)
        sampled = arr[np.ix_(row_idx, col_idx)]

        self.concentration_data = sampled
        finite = np.isfinite(sampled)
        fixed_lo, fixed_hi = self._value_range
        if fixed_lo is not None and fixed_hi > fixed_lo:
            # 固定量程：色条读数与颜色都按它来，超出上限照样画最深色
            vmin, vmax = fixed_lo, fixed_hi
        elif np.any(finite):
            vmin = float(np.min(sampled[finite]))
            vmax = float(np.max(sampled[finite]))
        else:
            vmin = vmax = 0.0
        self._min_val, self._max_val = vmin, vmax

        if vmax > vmin + 1e-12:
            normalized = (sampled - vmin) / (vmax - vmin)
        else:
            normalized = np.where(finite, 0.5, np.nan)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)

        if (self._image is None or self._image_rgb is None
                or self._image_rgb.shape != sampled.shape + (3,)):
            # QImage 直接包住这块常驻缓冲，之后只改内容不重建对象，
            # 避免每帧 ascontiguousarray + QImage.copy() 两次额外分配。
            self._image_rgb = np.zeros(sampled.shape + (3,), dtype=np.uint8)
            h, w = sampled.shape
            self._image = QImage(self._image_rgb.data, w, h, w * 3,
                                 QImage.Format_RGB888)

        rgb = self._colormap(normalized)
        rgb[~finite] = self._NO_DATA_RGB
        self._image_rgb[...] = rgb
        self.update()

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
    
    def __init__(self):
        super().__init__()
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
        
        # 获取主窗口引用以便访问OpenGL渲染器
        self.main_window = None
        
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
                rm = getattr(self.main_window, 'rm', None)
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
        rm = getattr(self.main_window, 'rm', None)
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
                if self.coupled_sim.mesh_system is None and hasattr(self.main_window, 'mesh_system'):
                    self.coupled_sim.mesh_system = self.main_window.mesh_system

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
        if self.main_window is not None and hasattr(self.main_window, 'mesh_system'):
            try:
                particle_count = self.main_window.mesh_system.initialize_fluid_drops()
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
                if hasattr(self.main_window, 'mesh_system') and self.coupled_sim:
                    # 直接从mesh_system获取最新的粒子位置，确保数据同步
                    n_particles = self.main_window.mesh_system.current_particle_num
                    if n_particles > 0:
                        # 安全地复制粒子位置，避免数组索引错误
                        try:
                            particle_positions = self.main_window.mesh_system.particle_positions[:n_particles].copy()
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
                if hasattr(self.main_window, 'mesh_system'):
                    mesh_particles = self.main_window.mesh_system.current_particle_num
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

            mesh_system = getattr(self.main_window, "mesh_system", None)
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
            if self.main_window is None or not hasattr(self.main_window, 'mesh_system'):
                raise RuntimeError("网格系统未初始化，无法添加粒子")
            mesh_system = self.main_window.mesh_system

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

            mesh_system = self.main_window.mesh_system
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
        mesh_system = self.main_window.mesh_system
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
        mesh_system = self.main_window.mesh_system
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

        mesh_system = self.main_window.mesh_system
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
        mesh_system = self.main_window.mesh_system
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

class MolaritySpinBox(QDoubleSpinBox):
    """浓度输入框：按 8 位小数校验（能输入 1e-8 级的稀溶液），显示时去掉尾随零。

    只显示纯小数、不用科学计数法——QDoubleValidator 走 StandardNotation，
    "1e-8" 这种文本会被判为 Invalid，键盘上下步进就失效了。
    """

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt 命名)
        text = f"{float(value):.8f}".rstrip("0").rstrip(".")
        return text if text else "0"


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
        """创建按形态分组的高中常见物质库。"""
        dock = QDockWidget("物质库（点击选择，再点烧杯投放）", self)
        dock.setObjectName("substance_library_dock")
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(340)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        hint = QLabel("先在下方选择物质并设定数量，再到 3D 烧杯内左键单击投放；"
                      "右键拖拽旋转，滚轮缩放。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#bdbdbd; font-size:10px;")
        layout.addWidget(hint)

        self.substance_tabs = QTabWidget()
        self._substance_lists = {}
        for phase in SUBSTANCE_PHASE_TABS:
            list_widget = QListWidget()
            list_widget.setSelectionMode(QListWidget.SingleSelection)
            list_widget.setMinimumHeight(190)
            for substance in substances.substances_by_phase(phase):
                item = QListWidgetItem(
                    f"{substance.name}  {substance.formula}")
                item.setData(Qt.UserRole, substance.key)
                capability = substances.CAPABILITY_LABELS[substance.capability]
                detail = f"{capability}"
                if substance.note:
                    detail += f"\n{substance.note}"
                if not substance.is_placeable:
                    detail += f"\n禁用原因：{substance.unsupported_reason}"
                    item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                item.setToolTip(detail)
                list_widget.addItem(item)
            list_widget.currentItemChanged.connect(self._on_substance_selected)
            self._substance_lists[phase] = list_widget
            self.substance_tabs.addTab(
                list_widget, substances.PHASE_NAMES[phase])
        self.substance_tabs.currentChanged.connect(self._on_substance_tab_changed)
        layout.addWidget(self.substance_tabs)

        self.substance_name_label = QLabel("水  H₂O")
        self.substance_name_label.setStyleSheet(
            "color:#4fc3f7; font-size:13px; font-weight:bold;")
        self.substance_name_label.setWordWrap(True)
        layout.addWidget(self.substance_name_label)
        self.substance_capability_label = QLabel()
        self.substance_capability_label.setWordWrap(True)
        self.substance_capability_label.setStyleSheet(
            "color:#dddddd; font-size:10px;")
        layout.addWidget(self.substance_capability_label)

        quantity_group = QGroupBox("每次投放数量")
        quantity_layout = QVBoxLayout(quantity_group)
        grams_row = QHBoxLayout()
        grams_row.addWidget(QLabel("质量"))
        self.substance_grams_spin = QDoubleSpinBox()
        self.substance_grams_spin.setRange(1.0e-6, 1.0e6)
        self.substance_grams_spin.setDecimals(6)
        self.substance_grams_spin.setSuffix(" g")
        self.substance_grams_spin.setValue(1.0)
        self.substance_grams_spin.valueChanged.connect(self._on_grams_changed)
        grams_row.addWidget(self.substance_grams_spin, 1)
        quantity_layout.addLayout(grams_row)

        moles_row = QHBoxLayout()
        moles_row.addWidget(QLabel("物质的量"))
        self.substance_moles_spin = QDoubleSpinBox()
        self.substance_moles_spin.setRange(1.0e-12, 1.0e6)
        self.substance_moles_spin.setDecimals(12)
        self.substance_moles_spin.setSuffix(" mol")
        self.substance_moles_spin.valueChanged.connect(self._on_moles_changed)
        moles_row.addWidget(self.substance_moles_spin, 1)
        quantity_layout.addLayout(moles_row)

        grain_row = QHBoxLayout()
        grain_row.addWidget(QLabel("反应晶粒半径"))
        self.grain_radius_spin = QDoubleSpinBox()
        self.grain_radius_spin.setRange(0.0, self.GRAIN_RADIUS_MAX_MM)
        self.grain_radius_spin.setDecimals(3)
        self.grain_radius_spin.setSingleStep(0.05)
        self.grain_radius_spin.setSuffix(" mm")
        self.grain_radius_spin.setSpecialValueText("自动（每静止颗粒算 1 颗晶粒）")
        self.grain_radius_spin.setValue(0.0)
        self.grain_radius_spin.setToolTip(
            "把这次投放的固体质量拆成多大的一颗颗反应晶粒。\n"
            "溶解速率 ∝ 晶粒总表面积，所以半径越小溶得越快：0.1 mm 相当于细粉，\n"
            "5 mm 相当于块状。0（自动）= 每个可见的静止颗粒算一颗晶粒。\n"
            "3D 里固体颗粒的显示大小也会跟着这个半径缩放；\n"
            "物理静止边界粒子尺寸仍由 SPH 间距决定（改了会让水穿模）。\n"
            "之前投放的固体也会立即按新半径重画。")
        self.grain_radius_spin.valueChanged.connect(self.on_grain_radius_changed)
        grain_row.addWidget(self.grain_radius_spin, 1)
        quantity_layout.addLayout(grain_row)

        preset_row = QHBoxLayout()
        for grams in (0.1, 1.0, 5.0):
            button = QPushButton(f"{grams:g} g")
            button.clicked.connect(
                lambda _checked=False, value=grams:
                self.substance_grams_spin.setValue(value))
            preset_row.addWidget(button)
        quantity_layout.addLayout(preset_row)
        layout.addWidget(quantity_group)
        # 液体浓度控件跟着物质库留在右栏，3D 视口保持全高。
        layout.addWidget(self.create_concentration_group())

        model_note = QLabel(
            "模型说明：固体按平衡相反应，视觉上为静止边界粒子；"
            "溶解后显示会缩小/消失，但静态物理边界仍保留。"
            "气体库存由 PHREEQC 计算，气泡按 25℃、1 atm 理想气体估算，"
            "上升动画不拖动化学网格。标为“近似/换算/不支持”的物质已明确标注。")
        model_note.setWordWrap(True)
        model_note.setStyleSheet("color:#9e9e9e; font-size:9px;")
        layout.addWidget(model_note)
        layout.addStretch(1)

        scroll.setWidget(inner)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.substance_dock = dock
        self.selected_substance_key = "water"
        self._selected_substance = substances.substance_by_key("water")
        self._quantity_updating = False
        self._select_substance_by_key("water")
        return dock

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
        """创建左侧面板"""
        panel = QFrame()
        panel.setMinimumWidth(500)
        panel.setStyleSheet("""
            QFrame {
                background-color: #2b2b2b;
                border: 1px solid #444444;
            }
            QLabel {
                color: white;
                font-size: 11px;
            }
            QPushButton {
                background-color: #4a4a4a;
                color: white;
                border: 1px solid #666666;
                padding: 8px;
                font-size: 11px;
                min-width: 100px;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #3a3a3a;
            }
            QComboBox {
                background-color: #4a4a4a;
                color: white;
                border: 1px solid #666666;
                padding: 5px;
            }
            QGroupBox {
                color: #4fc3f7;
                font-weight: bold;
                border: 1px solid #555555;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)
        
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        # 标题
        title = QLabel("化学-物理耦合仿真控制台")
        title.setStyleSheet("color: #4fc3f7; font-size: 16px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # 标签页控件
        tab_widget = QTabWidget()
        
        # 仿真控制标签页
        control_tab = self.create_control_tab()
        tab_widget.addTab(control_tab, "仿真控制")
        
        # 场景设置标签页
        scenario_tab = self.create_scenario_tab()
        tab_widget.addTab(scenario_tab, "场景设置")
        
        # 化学参数标签页
        chemistry_tab = self.create_chemistry_tab()
        tab_widget.addTab(chemistry_tab, "化学参数")
        
        # 监控数据标签页
        monitoring_tab = self.create_monitoring_tab()
        tab_widget.addTab(monitoring_tab, "实时监控")
        
        layout.addWidget(tab_widget)
        return panel
    
    def create_control_tab(self) -> QWidget:
        """创建仿真控制标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(15)
        
        # 控制按钮组
        button_group = QGroupBox("仿真控制")
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("开始仿真")
        self.start_btn.clicked.connect(self.start_simulation)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.clicked.connect(self.toggle_pause)

        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.reset_simulation)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop_simulation)

        # 此刻 ui_state 还是 NOT_READY：化学/物理仍在初始化，四个按钮全灭。
        # 允许开始要等 on_simulation_initialized(True) 把状态切到 EMPTY。
        self._apply_ui_state()
        
        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.pause_btn)
        button_layout.addWidget(self.reset_btn)
        button_layout.addWidget(self.stop_btn)
        button_group.setLayout(button_layout)
        layout.addWidget(button_group)
        
        # 速度控制
        speed_group = QGroupBox("仿真速度")
        speed_layout = QVBoxLayout()
        
        speed_layout.addWidget(QLabel("播放速度倍数:"))
        self.speed_slider = QSlider(Qt.Horizontal)
        # 值 ÷ 10 = 播放倍数：1 → 0.1x（最左），10 → 1.0x，30 → 3.0x。
        # 单步/翻页都设成 1 格 = 0.1x，否则默认 pageStep=10 时，
        # 点滑槽或按 PageUp/PageDown 只会跳到 1.0x/2.0x，永远落不到 0.1x。
        self.speed_slider.setRange(1, 30)
        self.speed_slider.setSingleStep(1)
        self.speed_slider.setPageStep(1)
        self.speed_slider.setTickPosition(QSlider.TicksBelow)
        self.speed_slider.setTickInterval(5)
        self.speed_slider.setValue(10)  # 1.0x default
        self.speed_slider.setToolTip("0.1x（最左）～ 3.0x（最右），每格 0.1x")
        self.speed_slider.valueChanged.connect(self.update_speed)
        speed_layout.addWidget(self.speed_slider)
        
        self.speed_label = QLabel("1.0x")
        self.speed_label.setAlignment(Qt.AlignCenter)
        speed_layout.addWidget(self.speed_label)
        speed_group.setLayout(speed_layout)
        layout.addWidget(speed_group)

        # 温度与容器
        thermal_group = QGroupBox("温度与容器")
        thermal_layout = QGridLayout()

        self.heater_check = QCheckBox("底部加热器")
        self.heater_check.setChecked(self._heater_enabled)
        self.heater_check.setToolTip(
            "在烧杯底部居中区域按指定功率加热；温度上限 "
            f"{MAX_TEMPERATURE_C:.0f}°C（化学平衡仍按 PHREEQC 可信的 "
            f"{CHEM_MAX_TEMPERATURE_C:.0f}°C 计算）。\n"
            "加热会同时影响化学反应速率与沸腾/蒸发。")
        thermal_layout.addWidget(self.heater_check, 0, 0)

        self.heater_power_spin = QDoubleSpinBox()
        self.heater_power_spin.setRange(0.0, 5000.0)
        self.heater_power_spin.setDecimals(0)
        self.heater_power_spin.setSingleStep(50.0)
        self.heater_power_spin.setValue(self._heater_power_w)
        self.heater_power_spin.setSuffix(" W")
        self.heater_power_spin.setToolTip("加热功率；0 W 等同于关闭。")
        thermal_layout.addWidget(self.heater_power_spin, 0, 1)

        thermal_layout.addWidget(QLabel("加热区域:"), 1, 0)
        self.heater_region_combo = QComboBox()
        for frac, text in ((1.0, "100%（全底）"), (0.75, "75%"),
                           (0.5, "50%"), (0.25, "25%")):
            self.heater_region_combo.addItem(text, frac)
        self.heater_region_combo.setCurrentIndex(0)
        self.heater_region_combo.setToolTip("按底面积占比居中选择加热区域。")
        thermal_layout.addWidget(self.heater_region_combo, 1, 1)

        self.vessel_closed_check = QCheckBox("密封容器")
        self.vessel_closed_check.setChecked(self._vessel_mode == "closed")
        self.vessel_closed_check.setToolTip(
            "打开：气体直接逸出，压力恒为环境压力。\n"
            "密封：气体留在顶空，压力按 0D 理想气体累积；超过耐压极限会碎裂。")
        thermal_layout.addWidget(self.vessel_closed_check, 2, 0)

        self.vessel_preset_combo = QComboBox()
        for key, preset in VESSEL_PRESETS.items():
            self.vessel_preset_combo.addItem(
                f"{preset.label}（{preset.pressure_limit_bar:g} bar）", key)
        self.vessel_preset_combo.setCurrentIndex(0)
        self.vessel_preset_combo.setEnabled(self._vessel_mode == "closed")
        self.vessel_preset_combo.setToolTip("密封容器的耐压极限与顶空体积预设。")
        thermal_layout.addWidget(self.vessel_preset_combo, 2, 1)
        # 初始值设完再连信号，避免构造期触发依赖其他控件的槽。
        self.heater_check.toggled.connect(self.on_heater_changed)
        self.heater_power_spin.valueChanged.connect(self.on_heater_changed)
        self.heater_region_combo.currentIndexChanged.connect(
            self.on_heater_changed)
        self.vessel_closed_check.toggled.connect(self.on_vessel_changed)
        self.vessel_preset_combo.currentIndexChanged.connect(
            self.on_vessel_changed)

        thermal_group.setLayout(thermal_layout)
        layout.addWidget(thermal_group)

        # 燃烧 / 热解
        combustion_group = QGroupBox("燃烧 / 热解")
        combustion_layout = QGridLayout()

        self.combustion_check = QCheckBox("启用燃烧与热解")
        self.combustion_check.setChecked(self._combustion_enabled)
        self.combustion_check.setToolTip(
            "到达点火温度才燃烧；无氧时高温热解。\n"
            "密封容器中燃烧过快（气体份额速率 ≥0.25 s⁻¹ 或升压 ≥1 bar/s）\n"
            "判定为爆燃，烧杯碎裂、实验失败。")
        combustion_layout.addWidget(self.combustion_check, 0, 0, 1, 2)

        self.ignition_auto_check = QCheckBox("按燃料自燃点（推荐）")
        self.ignition_auto_check.setChecked(self._ignition_auto)
        _autoignition_list = "、".join(
            f"{spec.name} {spec.ignition_c:g}°C"
            for spec in combustion.FUELS.values())
        self.ignition_auto_check.setToolTip(
            "勾选：每种燃料到达自己的自燃点点火。\n"
            f"当前登记的燃料：{_autoignition_list}。\n"
            "取消勾选：启用外部点火线（持续存在的火花/明火），\n"
            "可以点燃自燃点以下的燃料，但不能阻止燃料在自燃点自己烧起来。")
        combustion_layout.addWidget(self.ignition_auto_check, 1, 0, 1, 2)

        combustion_layout.addWidget(QLabel("外部点火线:"), 2, 0)
        self.ignition_threshold_spin = QDoubleSpinBox()
        self.ignition_threshold_spin.setRange(25.0, 1000.0)
        self.ignition_threshold_spin.setDecimals(0)
        self.ignition_threshold_spin.setSingleStep(10.0)
        self.ignition_threshold_spin.setValue(self._ignition_threshold_c)
        self.ignition_threshold_spin.setSuffix(" °C")
        self.ignition_threshold_spin.setToolTip(
            "外部点火线：实际点火温度 = min(该值, 燃料自燃点)。\n"
            "只在取消\"按燃料自燃点\"后生效。")
        self.ignition_threshold_spin.setEnabled(
            self._combustion_enabled and not self._ignition_auto)
        combustion_layout.addWidget(self.ignition_threshold_spin, 2, 1)
        self.combustion_check.toggled.connect(self.on_combustion_changed)
        self.ignition_auto_check.toggled.connect(self.on_combustion_changed)
        self.ignition_threshold_spin.valueChanged.connect(
            self.on_combustion_changed)

        combustion_group.setLayout(combustion_layout)
        layout.addWidget(combustion_group)

        # 火焰蔓延（火头层）
        fire_group = QGroupBox("火焰蔓延")
        fire_layout = QGridLayout()

        self.fire_check = QCheckBox("启用火焰蔓延")
        self.fire_check.setChecked(self._fire_enabled)
        self.fire_check.setToolTip(
            "温度场被限制在 300 °C 以内，而燃料自燃点在 232–651 °C：\n"
            "光靠加热永远点不着下一颗，所以"
            "「火烧到哪里」是一份独立状态。\n"
            "火花点火后，火头按下面的延烧速度把邻居点亮，\n"
            "烧到的单元里的燃料无视温度直接烧（点燃 ≠ 自燃）。\n"
            "邻域升温由燃烧放热经温度场传导，不额外造热度。")
        fire_layout.addWidget(self.fire_check, 0, 0, 1, 2)

        fire_layout.addWidget(QLabel("延烧速度:"), 1, 0)
        self.fire_spread_spin = QDoubleSpinBox()
        self.fire_spread_spin.setRange(0.0, 500.0)
        self.fire_spread_spin.setDecimals(1)
        self.fire_spread_spin.setSingleStep(5.0)
        self.fire_spread_spin.setValue(self._fire_spread_mm_s)
        self.fire_spread_spin.setSuffix(" mm/s")
        self.fire_spread_spin.setToolTip(
            "火焰前沿在燃料表面推进的速度。\n"
            "第 k 颗邻居的着火时间 ≈ 距离 / 该速度（0 = 只灭不蔓延）。\n"
            "实测：2 mm 间距、20 mm/s → 0.1 s 跳一颗。")
        fire_layout.addWidget(self.fire_spread_spin, 1, 1)

        fire_layout.addWidget(QLabel("火焰半径:"), 2, 0)
        self.fire_reach_spin = QDoubleSpinBox()
        self.fire_reach_spin.setRange(1.0, 200.0)
        self.fire_reach_spin.setDecimals(1)
        self.fire_reach_spin.setSingleStep(2.0)
        self.fire_reach_spin.setValue(self._fire_reach_mm)
        self.fire_reach_spin.setSuffix(" mm")
        self.fire_reach_spin.setToolTip(
            "火头能够到多远：只有这个半径内的燃料会被预热/点燃。\n"
            "粒子间距约 2 mm，取 8–20 mm 会连成一片火焰。")
        fire_layout.addWidget(self.fire_reach_spin, 2, 1)

        fire_layout.addWidget(QLabel("火花半径:"), 3, 0)
        self.fire_spark_spin = QDoubleSpinBox()
        self.fire_spark_spin.setRange(1.0, 300.0)
        self.fire_spark_spin.setDecimals(1)
        self.fire_spark_spin.setSingleStep(5.0)
        self.fire_spark_spin.setValue(self._fire_spark_mm)
        self.fire_spark_spin.setSuffix(" mm")
        self.fire_spark_spin.setToolTip(
            "一次火花（明火）当场点着的范围。\n"
            "之后的蔓延距离由延烧速度和火焰半径决定。")
        fire_layout.addWidget(self.fire_spark_spin, 3, 1)

        fire_hint = QLabel("点火：在物质库「工具」页选中「点火（火花）」，"
                           "再左键点击 3D 烧杯内任意位置。")
        fire_hint.setWordWrap(True)
        fire_hint.setStyleSheet("color:#bdbdbd; font-size:10px;")
        fire_layout.addWidget(fire_hint, 4, 0, 1, 2)

        self.fire_check.toggled.connect(self.on_fire_changed)
        self.fire_spread_spin.valueChanged.connect(self.on_fire_changed)
        self.fire_reach_spin.valueChanged.connect(self.on_fire_changed)
        self.fire_spark_spin.valueChanged.connect(self.on_fire_changed)

        fire_group.setLayout(fire_layout)
        layout.addWidget(fire_group)

        # 仿真状态显示
        status_group = QGroupBox("仿真状态")
        status_layout = QGridLayout()
        
        status_layout.addWidget(QLabel("帧数:"), 0, 0)
        self.frame_label = QLabel("0")
        status_layout.addWidget(self.frame_label, 0, 1)
        
        status_layout.addWidget(QLabel("粒子数:"), 0, 2)
        self.particle_label = QLabel("0")
        status_layout.addWidget(self.particle_label, 0, 3)
        
        status_layout.addWidget(QLabel("化学步:"), 1, 0)
        self.chem_step_label = QLabel("否")
        status_layout.addWidget(self.chem_step_label, 1, 1)
        
        status_layout.addWidget(QLabel("化学时间:"), 1, 2)
        self.chem_time_label = QLabel("0s")
        status_layout.addWidget(self.chem_time_label, 1, 3)

        status_layout.addWidget(QLabel("最高温度:"), 2, 0)
        self.temperature_label = QLabel("25.0 °C")
        status_layout.addWidget(self.temperature_label, 2, 1)

        status_layout.addWidget(QLabel("容器压力:"), 2, 2)
        self.pressure_label = QLabel("1.01 bar")
        status_layout.addWidget(self.pressure_label, 2, 3)

        status_layout.addWidget(QLabel("燃烧放热:"), 3, 0)
        self.combustion_heat_label = QLabel("0 W")
        status_layout.addWidget(self.combustion_heat_label, 3, 1)

        status_layout.addWidget(QLabel("容器状态:"), 3, 2)
        self.vessel_state_label = QLabel("开口")
        status_layout.addWidget(self.vessel_state_label, 3, 3)

        status_layout.addWidget(QLabel("在烧燃料:"), 4, 0)
        self.combustion_fuel_label = QLabel("无")
        self.combustion_fuel_label.setToolTip(
            "本帧各燃料的消耗速率（含高温热解）。只在确实有燃料被消耗时显示。")
        status_layout.addWidget(self.combustion_fuel_label, 4, 1, 1, 3)

        status_layout.addWidget(QLabel("相变累计:"), 5, 0)
        self.phase_transition_label = QLabel("无")
        self.phase_transition_label.setToolTip(
            "热分解 / H2O2 催化分解 / 溶解气体析出 / 挥发离开液相的累计摩尔数。")
        status_layout.addWidget(self.phase_transition_label, 5, 1, 1, 3)

        status_layout.addWidget(QLabel("火焰前沿:"), 6, 0)
        self.fire_label = QLabel("无火")
        self.fire_label.setToolTip(
            "火头层统计：正在燃烧的燃料粒子数与单元数。\n"
            "粒子按焰色上色（黑体色温 + 燃料本色 + 焰色反应离子）。")
        status_layout.addWidget(self.fire_label, 6, 1, 1, 3)

        status_layout.addWidget(QLabel("现象:"), 7, 0)
        self.observation_label = QLabel("无")
        self.observation_label.setToolTip(
            "本帧化学层判定发生的可见现象（升华、显色、气-气化合）。\n"
            "谁发生由化学决定，这里只照抄文案，不参与判断。")
        status_layout.addWidget(self.observation_label, 7, 1, 1, 3)

        status_group.setLayout(status_layout)
        layout.addWidget(status_group)
        
        layout.addStretch()
        return widget
    
    def create_scenario_tab(self) -> QWidget:
        """创建场景设置标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(15)
        
        # 场景选择
        scenario_group = QGroupBox("化学反应场景")
        scenario_layout = QVBoxLayout()
        
        self.scenario_combo = QComboBox()
        for scenario in self.scenarios:
            self.scenario_combo.addItem(scenario.name)
        self.scenario_combo.currentTextChanged.connect(self.on_scenario_changed)
        scenario_layout.addWidget(self.scenario_combo)
        
        self.scenario_description = QTextEdit()
        self.scenario_description.setMaximumHeight(80)
        self.scenario_description.setReadOnly(True)
        scenario_layout.addWidget(self.scenario_description)
        
        scenario_group.setLayout(scenario_layout)
        layout.addWidget(scenario_group)
        
        # 场景参数设置
        self.param_group = QGroupBox("场景参数")
        self.param_layout = QGridLayout()
        self.param_group.setLayout(self.param_layout)
        layout.addWidget(self.param_group)
        
        # 初始化第一个场景
        self.on_scenario_changed(self.scenarios[0].name)
        
        layout.addStretch()
        return widget
    
    def create_chemistry_tab(self) -> QWidget:
        """创建化学参数标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(15)
        
        # 化学步控制
        chem_step_group = QGroupBox("化学步设置")
        chem_step_layout = QGridLayout()
        
        chem_step_layout.addWidget(QLabel("化学步频率:"), 0, 0)
        self.chem_step_ratio = QSpinBox()
        self.chem_step_ratio.setRange(1, 10)
        self.chem_step_ratio.setValue(int(self._chem_step_ratio))
        self.chem_step_ratio.setToolTip("每N帧物理步执行一次化学步")
        self.chem_step_ratio.valueChanged.connect(
            self.on_chem_step_ratio_changed)
        chem_step_layout.addWidget(self.chem_step_ratio, 0, 1)
        
        chem_step_layout.addWidget(QLabel("化学时间步长(秒, 手动):"), 1, 0)
        self.chem_dt_spinbox = QDoubleSpinBox()
        self.chem_dt_spinbox.setRange(0.001, 86400.0)
        self.chem_dt_spinbox.setDecimals(3)
        self.chem_dt_spinbox.setValue(float(self._chem_dt))
        self.chem_dt_spinbox.setSuffix(" s")
        self.chem_dt_spinbox.setToolTip(
            "关掉下面那个\"化学时间＝物理时间\"开关后才用这个固定步长。\n"
            "自动模式下它只作为第一帧化学步（还没有累计物理时间）的兜底值。")
        self.chem_dt_spinbox.valueChanged.connect(self.on_chem_dt_changed)
        chem_step_layout.addWidget(self.chem_dt_spinbox, 1, 1)

        # 化学时间口径：默认跟随物理累计时间（物理是主时钟）。
        self.chem_real_time_check = QCheckBox("化学时间＝物理时间（自动）")
        self.chem_real_time_check.setChecked(bool(self._chem_real_time))
        self.chem_real_time_check.setToolTip(
            "勾选：每个物理步把实际 dt（CFL 截断后）累加，化学步用累计值作为\n"
            "chem_dt。化学和物理共用同一个时钟，换机器、改粒子数都不会产生时差。\n"
            "注意物理本身受 CFL 限制，60FPS/3 子步约 0.285× 实时，所以化学时间\n"
            "也会按同样倍率慢于墙钟——这是物理一致性的代价。\n"
            "取消勾选：改用上面的固定步长，便于快速复现实验。")
        self.chem_real_time_check.toggled.connect(self.on_chem_real_time_toggled)
        chem_step_layout.addWidget(self.chem_real_time_check, 2, 0, 1, 2)

        self.chem_dt_auto_label = QLabel("自动值: 等待仿真运行")
        self.chem_dt_auto_label.setStyleSheet("color: #9e9e9e; font-size: 9px;")
        chem_step_layout.addWidget(self.chem_dt_auto_label, 3, 0, 1, 2)

        # 溶解/传质加速倍率：只乘在动力学速率上，不动 PHREEQC 平衡。
        chem_step_layout.addWidget(QLabel("溶解/传质倍率:"), 4, 0)
        self.kinetics_scale_spinbox = QDoubleSpinBox()
        self.kinetics_scale_spinbox.setRange(0.1, 1000.0)
        self.kinetics_scale_spinbox.setDecimals(2)
        self.kinetics_scale_spinbox.setValue(
            float(self._kinetics_time_scale))
        self.kinetics_scale_spinbox.setSuffix(" ×")
        self.kinetics_scale_spinbox.setToolTip(
            "只加速固相溶解与气泡传质（1× = 真实化学时间，1000× = 演示加速）；"
            "不改变 PHREEQC 的平衡计算。误差目标是主场景约 2× 以内。")
        self.kinetics_scale_spinbox.valueChanged.connect(
            self.on_kinetics_scale_changed)
        chem_step_layout.addWidget(self.kinetics_scale_spinbox, 4, 1)

        # 自动模式下手动步长不参与计算，禁用以免看起来像还在生效
        self.chem_dt_spinbox.setEnabled(not self._chem_real_time)
        
        chem_step_group.setLayout(chem_step_layout)
        layout.addWidget(chem_step_group)
        
        # 化学组分显示
        component_group = QGroupBox("化学组分")
        component_layout = QVBoxLayout()
        
        self.component_list = QTextEdit()
        self.component_list.setMaximumHeight(150)
        self.component_list.setReadOnly(True)
        component_layout.addWidget(self.component_list)
        
        component_group.setLayout(component_layout)
        layout.addWidget(component_group)
        
        layout.addStretch()
        return widget
    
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
        """液体浓度控件组（对数滑条 + 数字框 + 提示），挂在右侧物质库栏。"""
        group = QGroupBox("当前液体浓度")
        grid = QGridLayout(group)

        self.liquid_conc_slider = QSlider(Qt.Horizontal)
        self.liquid_conc_slider.setRange(0, self.CONC_SLIDER_STEPS)
        self.liquid_conc_slider.setToolTip(
            "对数刻度：每格乘同一个倍率，从最稀到最浓跨 6 个数量级。\n"
            "滑块够不到的更稀区间可以直接在右边的框里输入。")
        self.liquid_conc_slider.valueChanged.connect(self.on_liquid_conc_slider_moved)
        grid.addWidget(self.liquid_conc_slider, 0, 0, 1, 2)

        grid.addWidget(QLabel("浓度 (mol/L):"), 1, 0)
        self.liquid_conc_spin = MolaritySpinBox()
        self.liquid_conc_spin.setDecimals(self.CONC_DECIMALS)
        self.liquid_conc_spin.setSuffix(" mol/L")
        self.liquid_conc_spin.setToolTip(
            "当前液体的溶质摩尔浓度，可直接输入数值。\n"
            "只对该液体之后新生成的粒子生效，已经存在的水滴不会被抹掉重算。\n"
            "上限取实测 RunCells 仍收敛的范围；再高 PHREEQC 的 state-0\n"
            "模型失真（pH 会掉到 -0.85 以下），会被拒绝。")
        self.liquid_conc_spin.valueChanged.connect(self.on_liquid_molarity_changed)
        grid.addWidget(self.liquid_conc_spin, 1, 1)

        self.liquid_conc_hint = QLabel("")
        self.liquid_conc_hint.setWordWrap(True)
        self.liquid_conc_hint.setStyleSheet("color: #9e9e9e; font-size: 9px;")
        grid.addWidget(self.liquid_conc_hint, 2, 0, 1, 2)
        return group

    def on_grain_radius_changed(self, value: float) -> None:
        """投放固体的等效晶粒半径（毫米，0=自动）；只影响之后投放的固体。"""
        self._grain_radius_mm = max(0.0, float(value))
        self.worker_grain_radius_requested.emit(self._grain_radius_mm)

    def create_monitoring_tab(self) -> QWidget:
        """创建实时监控标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(15)

        inventory_group = QGroupBox("整杯物质总量")
        inventory_layout = QVBoxLayout()
        self.inventory_summary = QLabel("等待仿真数据...")
        self.inventory_summary.setWordWrap(True)
        inventory_layout.addWidget(self.inventory_summary)
        self.inventory_table = QTableWidget(0, 4)
        self.inventory_table.setHorizontalHeaderLabels(["相态", "物质 / 基团", "总量", "单位"])
        self.inventory_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.inventory_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.inventory_table.verticalHeader().setVisible(False)
        self.inventory_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch)
        self.inventory_table.setMaximumHeight(190)
        self.inventory_table.setStyleSheet(
            "QTableWidget { background-color: #353535; color: white; gridline-color: #555; }"
            "QHeaderView::section { background-color: #444; color: white; }")
        inventory_layout.addWidget(self.inventory_table)
        inventory_note = QLabel(
            "水相按 mol/kgw × 化学单元水质量计算，仅统计有粒子的单元；"
            "固相与气相按当前 PHREEQC 库存。元素总量与物种总量分开列示，不能相加为化合物摩尔数。")
        inventory_note.setWordWrap(True)
        inventory_note.setStyleSheet("color: #aaaaaa; font-size: 9px;")
        inventory_layout.addWidget(inventory_note)
        inventory_group.setLayout(inventory_layout)
        layout.addWidget(inventory_group)

        viz_group = QGroupBox("空间分布图（化学 / 温度）")
        viz_layout = QVBoxLayout()
        field_controls = QHBoxLayout()
        field_controls.addWidget(QLabel("分布指标:"))
        self.field_combo = QComboBox()
        self.field_combo.addItem("自动溶质", "solute")
        self.field_combo.addItem("pH", "ph")
        self.field_combo.addItem("温度场 (°C)", "temperature")
        self.field_combo.currentIndexChanged.connect(
            self._on_distribution_field_changed)
        field_controls.addWidget(self.field_combo, 1)
        field_controls.addWidget(QLabel("显示:"))
        self.field_mode_combo = QComboBox()
        self.field_mode_combo.addItem("浓度", False)
        self.field_mode_combo.addItem("物质量", True)
        self.field_mode_combo.currentIndexChanged.connect(
            self._on_distribution_mode_changed)
        field_controls.addWidget(self.field_mode_combo)
        viz_layout.addLayout(field_controls)
        self.concentration_viz = ChemistryVisualizationWidget()
        viz_layout.addWidget(self.concentration_viz)
        viz_group.setLayout(viz_layout)
        layout.addWidget(viz_group)

        color_group = QGroupBox("粒子浓度着色")
        color_layout = QVBoxLayout()
        color_controls = QHBoxLayout()
        color_controls.addWidget(QLabel("着色指标:"))
        self.particle_field_combo = QComboBox()
        self.particle_field_combo.addItem("pH", "ph")
        self.particle_field_combo.currentIndexChanged.connect(
            self._on_particle_field_changed)
        color_controls.addWidget(self.particle_field_combo, 1)
        color_controls.addWidget(QLabel("色阶:"))
        self.particle_scale_combo = QComboBox()
        self.particle_scale_combo.addItem("对数", True)
        self.particle_scale_combo.addItem("线性", False)
        self.particle_scale_combo.currentIndexChanged.connect(
            self._on_particle_scale_changed)
        color_controls.addWidget(self.particle_scale_combo)
        color_layout.addLayout(color_controls)
        self.particle_color_legend = QLabel(
            "当前：pH；蓝 → 绿 → 红；灰色表示该粒子无数据")
        self.particle_color_legend.setWordWrap(True)
        self.particle_color_legend.setStyleSheet("color: #aaaaaa; font-size: 9px;")
        color_layout.addWidget(self.particle_color_legend)
        color_group.setLayout(color_layout)
        layout.addWidget(color_group)
        
        # 性能监控
        perf_group = QGroupBox("性能监控")
        perf_layout = QGridLayout()
        
        perf_layout.addWidget(QLabel("FPS:"), 0, 0)
        self.fps_label = QLabel("0")
        perf_layout.addWidget(self.fps_label, 0, 1)
        
        perf_layout.addWidget(QLabel("物理计算时间:"), 0, 2)
        self.physics_time_label = QLabel("0ms")
        perf_layout.addWidget(self.physics_time_label, 0, 3)
        
        perf_layout.addWidget(QLabel("化学计算时间:"), 1, 0)
        self.chemistry_time_label = QLabel("0ms")
        perf_layout.addWidget(self.chemistry_time_label, 1, 1)
        
        perf_layout.addWidget(QLabel("内存使用:"), 1, 2)
        self.memory_label = QLabel("0MB")
        perf_layout.addWidget(self.memory_label, 1, 3)
        
        perf_group.setLayout(perf_layout)
        layout.addWidget(perf_group)
        
        # 摄像机控制
        camera_group = QGroupBox("摄像机控制")
        camera_layout = QGridLayout()
        
        camera_layout.addWidget(QLabel("水平角度:"), 0, 0)
        self.camera_angle_x_label = QLabel("0.00")
        camera_layout.addWidget(self.camera_angle_x_label, 0, 1)
        
        camera_layout.addWidget(QLabel("垂直角度:"), 0, 2)
        self.camera_angle_y_label = QLabel("0.00")
        camera_layout.addWidget(self.camera_angle_y_label, 0, 3)
        
        camera_layout.addWidget(QLabel("距离:"), 1, 0)
        self.camera_distance_label = QLabel("1.00")
        camera_layout.addWidget(self.camera_distance_label, 1, 1)
        
        # 重置摄像机按钮
        self.reset_camera_btn = QPushButton("重置摄像机")
        self.reset_camera_btn.clicked.connect(self.reset_camera_view)
        camera_layout.addWidget(self.reset_camera_btn, 1, 2, 1, 2)
        
        camera_group.setLayout(camera_layout)
        layout.addWidget(camera_group)
        
        # 粒子生成控制
        particle_group = QGroupBox("粒子生成控制")
        particle_layout = QGridLayout()
        
        particle_layout.addWidget(QLabel("当前液体类型:"), 0, 0)
        self.fluid_type_label = QLabel("1 (水)")
        self.fluid_type_label.setStyleSheet("color: #4fc3f7; font-weight: bold;")
        particle_layout.addWidget(self.fluid_type_label, 0, 1)
        
        # 液体类型说明
        type_info = QLabel("鼠标左键: 生成粒子\nCtrl+滚轮: 切换液体类型\n右键拖拽: 旋转视角")
        type_info.setStyleSheet("color: #aaaaaa; font-size: 9px;")
        particle_layout.addWidget(type_info, 1, 0, 1, 2)
        
        # 液体类型详细说明 —— 内容随场景白名单重建（见 _rebuild_fluid_desc_labels）。
        # 用独立的 QVBoxLayout 承载说明行，切换场景时整块替换。
        fluid_desc_host = QWidget()
        self.fluid_desc_layout = QVBoxLayout(fluid_desc_host)
        self.fluid_desc_layout.setContentsMargins(0, 0, 0, 0)
        self.fluid_desc_layout.setSpacing(2)
        particle_layout.addWidget(fluid_desc_host, 2, 0, 1, 2)
        self.fluid_desc_labels = []

        # 液体浓度控件已挪到右侧 3D 视口下方（见 create_concentration_group），
        # 左栏这里只留粒子数量等生成参数。

        # 每次点击放入的粒子数量（间距 2r 的近立方点阵）
        particle_layout.addWidget(QLabel("每次生成粒子数:"), 3, 0)
        self.particle_count_spin = QSpinBox()
        self.particle_count_spin.setRange(1, 20000)
        self.particle_count_spin.setValue(8)      # 默认与旧的 2x2x2 一致
        self.particle_count_spin.setSingleStep(8)
        self.particle_count_spin.setToolTip(
            "鼠标左键单击/按住时，每次放入的粒子个数。\n"
            "粒子按间距 2r 的点阵排布，例如 8=2x2x2、1000=10x10x10。\n"
            "超过约 2000 个会分块逐层灌注（每块间自动跑几帧物理），\n"
            "这样大批量不会像瞬移一块水那样炸开。\n"
            "单次上限 20000：再大的量实测会把水打飞，请分多次点击。")
        particle_layout.addWidget(self.particle_count_spin, 3, 1)

        particle_layout.addWidget(
            QLabel("按住左键会每 50ms 追加一批；大批量自动分块灌注，单次上限 20000。"),
            4, 0, 1, 2)
        
        particle_group.setLayout(particle_layout)
        layout.addWidget(particle_group)
        
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        return scroll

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
        """创建占位面板（当3D渲染不可用时）"""
        panel = QFrame()
        panel.setMinimumWidth(200)
        panel.setStyleSheet("""
            QFrame {
                background-color: #1e1e1e;
                border: 1px dashed #444444;
            }
            QLabel {
                color: #888888;
                font-size: 12px;
                font-style: italic;
            }
        """)
        
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 添加提示文本
        placeholder_label = QLabel("3D渲染模块不可用\n\n请安装必要的依赖:\n• moderngl\n• OpenGL 3.3+支持")
        placeholder_label.setAlignment(Qt.AlignCenter)
        placeholder_label.setWordWrap(True)
        layout.addWidget(placeholder_label)
        
        # 添加更多信息
        info_label = QLabel("化学浓度可视化在左侧\n实时监控标签页中显示")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("color: #666666; font-size: 10px;")
        layout.addWidget(info_label)
        
        layout.addStretch()
        return panel
    
    def create_right_panel(self) -> QWidget:
        """创建右侧面板（3D渲染）"""
        if not MODULAR_MESH_AVAILABLE:
            # 如果模块化网格系统不可用，返回空面板
            panel = QFrame()
            layout = QVBoxLayout(panel)
            layout.addWidget(QLabel("3D渲染模块不可用"))
            return panel
            
        try:
            # 创建3D渲染面板
            panel = QFrame()
            layout = QVBoxLayout(panel)
            
            # 创建网格系统和渲染器
            self.mesh_system = create_mesh_system()
            self.opengl_renderer = OpenGLRenderer(self.mesh_system)
            
            # 创建OpenGL widget包装器
            class QOpenGLWrapper(QOpenGLWidget):
                # 鼠标线程只负责把"在世界坐标哪里、生成哪种流体、多少个"
                # 投递给 worker 线程。
                particles_requested = Signal(object, int, int)
                substance_requested = Signal(object, str, float)
                substance_key_changed = Signal(str)

                def __init__(self, renderer, mesh_system):
                    super().__init__()
                    self.renderer = renderer
                    self.mesh_system = mesh_system  # 直接传入网格系统引用
                    self.ctx = None
                    
                    # 鼠标控制相关属性
                    self.last_pos = None
                    self.is_dragging = False
                    self.drag_button = None
                    
                    # 粒子生成相关属性
                    self.current_fluid_type = 1  # 当前液体类型 (1..7)
                    self.allowed_fluid_types = [1, 2, 3]  # 当前场景允许的液体
                    self.particles_per_click = 8  # 每次生成的粒子数（左侧面板可调）
                    self.selected_substance_key = ""
                    self.selected_substance_moles = 0.0
                    self.is_generating_particles = False
                    self.particle_generation_timer = QTimer()
                    self.particle_generation_timer.timeout.connect(self.continue_particle_generation)
                    self.particle_generation_timer.setInterval(50)  # 50ms间隔持续生成
                    
                    # 设置鼠标跟踪
                    self.setMouseTracking(True)
                
                def set_fluid_types(self, allowed, default=None):
                    """限定本场景可生成哪些液体（场景切换时由主窗口调用）。

                    只影响"之后点击生成什么水"：已有粒子的化学状态保持不动。
                    当前类型不在白名单里时立刻切到默认类型，避免下一次点击
                    生成本场景之外的液体。
                    """
                    allowed = [int(t) for t in allowed if t]
                    if not allowed:
                        return
                    self.allowed_fluid_types = allowed
                    if default is not None:
                        default = int(default)
                        self.current_fluid_type = (
                            default if default in allowed else allowed[0])
                    elif self.current_fluid_type not in allowed:
                        self.current_fluid_type = allowed[0]
                    self.update()

                def set_substance_selection(self, key: str, moles: float):
                    self.selected_substance_key = str(key)
                    self.selected_substance_moles = float(moles)
                    substance = substances.substance_by_key(str(key))
                    if substance.phase == substances.PHASE_LIQUID:
                        self.current_fluid_type = int(substance.fluid_type)
                    self.update()

                def initializeGL(self):
                    try:
                        import moderngl
                        self.ctx = moderngl.create_context(standalone=False)
                        if not self.renderer.initialize(self.ctx):
                            print("渲染器初始化失败")
                        else:
                            # 启用颜色粒子渲染（但不影响主SSFR流程）
                            self.renderer.use_colored_particles = True
                            print("✓ 启用pH颜色可视化渲染")
                    except Exception as e:
                        print(f"OpenGL初始化失败: {e}")
                
                def mousePressEvent(self, event):
                    """鼠标按下事件 - 开始拖拽或粒子生成"""
                    if event.button() == Qt.LeftButton:
                        if self.selected_substance_key:
                            self.generate_particles_at_mouse(event.pos())
                            event.accept()
                        else:
                            # 兼容未选择物质时的旧连续注水模式。
                            self.is_generating_particles = True
                            self.generate_particles_at_mouse(event.pos())
                            self.particle_generation_timer.start()
                            event.accept()
                    elif event.button() == Qt.RightButton:
                        # 右键：开始摄像机拖拽
                        self.is_dragging = True
                        self.drag_button = event.button()
                        self.last_pos = event.pos()
                        event.accept()
                
                def mouseReleaseEvent(self, event):
                    """鼠标释放事件 - 结束拖拽或粒子生成"""
                    if event.button() == Qt.LeftButton:
                        # 停止粒子生成
                        self.is_generating_particles = False
                        self.particle_generation_timer.stop()
                        event.accept()
                    elif event.button() == self.drag_button:
                        # 结束摄像机拖拽
                        self.is_dragging = False
                        self.drag_button = None
                        self.last_pos = None
                        event.accept()
                
                def mouseMoveEvent(self, event):
                    """鼠标移动事件 - 处理摄像机旋转和粒子生成"""
                    if self.is_dragging and self.last_pos is not None:
                        delta = event.pos() - self.last_pos
                        
                        # 根据拖拽方向调整摄像机角度
                        sensitivity = 0.01  # 敏感度调节
                        
                        if self.drag_button == Qt.RightButton:
                            # 右键拖拽：围绕注视点旋转摄像机
                            self.renderer.camera_angle_x += delta.x() * sensitivity
                            self.renderer.camera_angle_y -= delta.y() * sensitivity  # Y轴反向更符合直觉
                            
                            # 限制垂直角度范围，避免万向节锁
                            self.renderer.camera_angle_y = max(-math.pi/2 + 0.1, 
                                                              min(math.pi/2 - 0.1, 
                                                                  self.renderer.camera_angle_y))
                            
                            # 触发重绘
                            self.update()
                        
                        self.last_pos = event.pos()
                        event.accept()
                    elif self.is_generating_particles:
                        # 持续生成粒子
                        self.generate_particles_at_mouse(event.pos())
                        event.accept()
                    else:
                        super().mouseMoveEvent(event)
                
                def paintGL(self):
                    if self.ctx:
                        try:
                            # 检查OpenGL上下文状态（使用更兼容的方式）
                            try:
                                # 尝试访问上下文的基本属性来验证其有效性
                                _ = self.ctx.viewport  # 简单的验证访问
                            except:
                                print("OpenGL上下文无效，跳过渲染")
                                return
                            
                            # 检测当前framebuffer
                            screen_fbo = self.ctx.detect_framebuffer()
                            if screen_fbo is None:
                                print("无法检测到framebuffer，跳过渲染")
                                return
                            
                            screen_fbo.use()
                            
                            # 设置视口
                            size = self.size()
                            if size.width() <= 0 or size.height() <= 0:
                                print("无效的视口尺寸，跳过渲染")
                                return
                            
                            self.ctx.viewport = (0, 0, size.width(), size.height())
                            
                            # 清屏
                            self.ctx.clear(0.1, 0.1, 0.15, 1.0)
                            
                            # 调用渲染器
                            self.renderer.render(size.width(), size.height(), screen_fbo)
                            
                        except Exception as e:
                            print(f"渲染错误: {e}")
                            import traceback
                            traceback.print_exc()
                
                def wheelEvent(self, event):
                    """鼠标滚轮事件 - 缩放摄像机距离和切换液体类型"""
                    delta = event.angleDelta().y()
                    
                    if event.modifiers() & Qt.ControlModifier:
                        candidates = [
                            s.key for s in substances.LIQUID_SUBSTANCES
                            if s.is_placeable
                        ]
                        if candidates:
                            current = self.selected_substance_key
                            try:
                                i = candidates.index(current)
                            except ValueError:
                                i = 0
                            i = (i + (1 if delta > 0 else -1)) % len(candidates)
                            key = candidates[i]
                            self.selected_substance_key = key
                            substance = substances.substance_by_key(key)
                            self.current_fluid_type = int(substance.fluid_type)
                            self.substance_key_changed.emit(key)
                            logger.info("切换液体：%s", substance.name)
                    else:
                        # 普通滚轮：缩放摄像机距离
                        zoom_sensitivity = 0.1
                        
                        # 调整摄像机距离
                        if delta > 0:
                            self.renderer.camera_distance *= (1.0 - zoom_sensitivity)
                        else:
                            self.renderer.camera_distance *= (1.0 + zoom_sensitivity)
                        
                        # 限制距离范围：容器 1.6 m 宽、高 2.4 m，
                        # 能看全整个杯子大致需要 2.5~8 m。
                        self.renderer.camera_distance = max(1.2, min(9.0, self.renderer.camera_distance))
                    
                    # 触发重绘
                    self.update()
                    event.accept()
                
                def resizeGL(self, width, height):
                    if self.ctx and width > 0 and height > 0:
                        self.ctx.viewport = (0, 0, width, height)
                
                def generate_particles_at_mouse(self, mouse_pos):
                    """把鼠标命中位置投递给 worker；化学与物理修改均在 worker 线程。"""
                    try:
                        world_pos = self.world_position_at_mouse(mouse_pos)
                        if self.selected_substance_key:
                            if self.selected_substance_moles <= 0.0:
                                raise RuntimeError("请先在物质库中设置正数投放量")
                            self.substance_requested.emit(
                                world_pos, self.selected_substance_key,
                                self.selected_substance_moles)
                        else:
                            self.add_fluid_particles(world_pos,
                                                     self.current_fluid_type)
                    except Exception as e:
                        logger.exception("物质投放错误: %s", e)

                def world_position_at_mouse(self, mouse_pos):
                    size = self.size()
                    x = mouse_pos.x()
                    y = mouse_pos.y()
                    projection = self.create_projection_matrix(
                        size.width(), size.height())
                    view = self.create_view_matrix()
                    world_pos = self.screen_to_world(
                        x, y, size.width(), size.height(), projection, view)
                    bounds_min = np.asarray(self.mesh_system.boundary_min)
                    bounds_max = np.asarray(self.mesh_system.boundary_max)
                    radius = float(CONFIG.PARTICLE_RADIUS)
                    for axis in range(3):
                        world_pos[axis] = np.clip(
                            world_pos[axis],
                            bounds_min[axis] + radius,
                            bounds_max[axis] - radius)
                    return np.asarray(world_pos, dtype=np.float32)
                
                def continue_particle_generation(self):
                    """持续生成粒子（当鼠标按下时）"""
                    if self.is_generating_particles:
                        cursor_pos = self.mapFromGlobal(self.cursor().pos())
                        if self.rect().contains(cursor_pos):
                            self.generate_particles_at_mouse(cursor_pos)
                
                def create_projection_matrix(self, width, height):
                    """创建投影矩阵 - 修复版"""
                    import numpy as np
                    fov = 60.0
                    aspect = width / height if height > 0 else 1.0
                    near = 0.1
                    far = 100.0
                    
                    f = 1.0 / math.tan(math.radians(fov) / 2.0)
                    nf = 1.0 / (near - far)
                    
                    proj = np.zeros((4, 4), dtype=np.float32)
                    proj[0, 0] = f / aspect
                    proj[1, 1] = f
                    proj[2, 2] = (far + near) * nf
                    proj[3, 2] = -1.0
                    proj[2, 3] = 2.0 * far * near * nf
                    proj[3, 3] = 0.0
                    return proj
                
                def create_view_matrix(self):
                    """创建视图矩阵 - 修复版"""
                    import numpy as np
                    
                    # 计算摄像机位置
                    cam_x = self.renderer.camera_target[0] + self.renderer.camera_distance * math.sin(self.renderer.camera_angle_x) * math.cos(self.renderer.camera_angle_y)
                    cam_y = self.renderer.camera_target[1] + self.renderer.camera_distance * math.sin(self.renderer.camera_angle_y)
                    cam_z = self.renderer.camera_target[2] + self.renderer.camera_distance * math.cos(self.renderer.camera_angle_x) * math.cos(self.renderer.camera_angle_y)
                    # 计算视图矩阵 (LookAt矩阵)
                    eye = np.array([cam_x, cam_y, cam_z])
                    target = np.array(self.renderer.camera_target)
                    up = np.array([0.0, 1.0, 0.0])
                    
                    # 前向向量
                    f = target - eye
                    f = f / np.linalg.norm(f)
                    
                    # 右向量
                    s = np.cross(f, up)
                    s = s / np.linalg.norm(s)
                    
                    # 上向量
                    u = np.cross(s, f)
                    
                    # 构造视图矩阵
                    view = np.eye(4, dtype=np.float32)
                    view[0, :3] = s
                    view[1, :3] = u
                    view[2, :3] = -f
                    view[0, 3] = -np.dot(s, eye)
                    view[1, 3] = -np.dot(u, eye)
                    view[2, 3] = np.dot(f, eye)
                    return view

                def screen_to_world(self, x, y, width, height, projection, view):
                    """屏幕坐标转世界坐标 - 射线法（推荐）"""
                    import numpy as np

                    # 1. 构造射线（从相机出发，穿过屏幕像素）
                    ndc_x = (2.0 * x / width) - 1.0
                    ndc_y = 1.0 - (2.0 * y / height)

                    # 射线起点（近裁剪面）
                    near_point = np.array([ndc_x, ndc_y, -1.0, 1.0])
                    # 射线方向点（远裁剪面）
                    far_point = np.array([ndc_x, ndc_y, 1.0, 1.0])

                    vp_matrix = projection @ view
                    inv_vp = np.linalg.inv(vp_matrix)

                    # 转换到世界空间
                    near_world = (inv_vp @ near_point)
                    far_world = (inv_vp @ far_point)
                    near_world /= near_world[3]
                    far_world /= far_world[3]

                    ray_origin = near_world[:3]
                    ray_dir = far_world[:3] - ray_origin
                    ray_dir = ray_dir / np.linalg.norm(ray_dir)

                    # 2. 有水时直接按鼠标像素处的线性深度反投影到世界点。
                    #    注意 depth 是视图空间深度(-z)，不是射线参数 t：
                    #    t = depth / dot(ray_dir, cam_forward)，否则点击会落偏。
                    depth = self._get_depth_from_texture(x, y, width, height)
                    if depth is not None and 0.0 < depth < 100.0:
                        cam_pos = np.array(calculate_camera_position(
                            self.renderer.camera_distance, self.renderer.camera_angle_x,
                            self.renderer.camera_angle_y, self.renderer.camera_target),
                            dtype=np.float64)
                        cam_fwd = np.asarray(self.renderer.camera_target, dtype=np.float64) - cam_pos
                        cam_fwd /= (np.linalg.norm(cam_fwd) + 1e-12)
                        denom = float(np.dot(ray_dir, cam_fwd))
                        if denom > 1e-6:
                            return ray_origin + ray_dir * (depth / denom)

                    # 3. 空场/没点在水面上：射线与容器内部求交。
                    #    旧逻辑回退成"沿射线走 10 m"，射线早已飞出容器，
                    #    所有点击都被 clip 到同一圈边缘高度 —— 这就是
                    #    "永远是一个平面"的另一半原因。
                    hit = self._ray_box_intersection(
                        ray_origin, ray_dir,
                        np.asarray(self.mesh_system.boundary_min, dtype=np.float64),
                        np.asarray(self.mesh_system.boundary_max, dtype=np.float64))
                    if hit is not None:
                        return hit

                    # 4. 极端视角下射线不与容器相交：退到地板平面
                    if abs(ray_dir[1]) > 1e-6:
                        t = (self.mesh_system.boundary_min[1] - ray_origin[1]) / ray_dir[1]
                        if t > 0.0:
                            return ray_origin + ray_dir * t
                    return ray_origin + ray_dir * 4.0

                def _ray_box_intersection(self, origin, direction, bmin, bmax):
                    """射线 × 轴对齐盒：返回射线进入盒内那一点（无交返回 None）。"""
                    import numpy as np
                    inv = np.where(np.abs(direction) < 1e-9, 1e9, 1.0 / direction)
                    t0 = (bmin - origin) * inv
                    t1 = (bmax - origin) * inv
                    t_near = np.max(np.minimum(t0, t1))
                    t_far = np.min(np.maximum(t0, t1))
                    if t_far < max(t_near, 0.0):
                        return None
                    t = t_near if t_near > 0.0 else t_far
                    return origin + direction * t
                
                def _get_depth_from_texture(self, x, y, width, height):
                    """从深度纹理获取指定像素的深度值"""
                    try:
                        # 确保渲染器已启用深度暴露，并请求本帧回读一次深度
                        if not hasattr(self.renderer, 'expose_depth_buffer') or not self.renderer.expose_depth_buffer:
                            self.renderer.enable_depth_exposure(format='numpy')
                            print("已启用深度缓冲暴露")
                        self.renderer.request_depth_exposure()

                        # 获取最近一次暴露的深度数据
                        depth_data = self.renderer.get_exposed_depth_data()
                        if depth_data and 'data' in depth_data:
                            depth_array = depth_data['data']
                            # 转换屏幕坐标到纹理坐标
                            tex_x = int(x)
                            tex_y = int(y)
                            # 边界检查
                            if (0 <= tex_x < depth_array.shape[1] and 
                                0 <= tex_y < depth_array.shape[0]):
                                depth_value = depth_array[tex_y, tex_x]
                                # 只返回有效的深度值（排除背景）
                                if depth_value > 0:
                                    return depth_value
                        
                        return None
                    except Exception as e:
                        print(f"获取深度值失败: {e}")
                        return None
                
                def set_particle_count(self, n):
                    """左侧面板"每次生成粒子数"的值（主线程内读写）。"""
                    self.particles_per_click = max(1, int(n))

                def add_fluid_particles(self, position, fluid_type):
                    """把"在世界坐标 position 生成一批 fluid_type 粒子"投递给 worker 线程。

                    【竞态修复】以前这里直接在鼠标事件（主线程）里调
                    mesh_system.add_particles() + seed_particle_chemistry()。
                    物理步/化学步跑在 worker 线程，两边无锁读写同一个 MeshSystem：
                    _update_particle_mapping 先读 ids(n)、再读 positions 时，
                    中间落进主线程一批 8 个粒子 → ids/positions 长度不一致，
                    守卫抛错后整场仿真停摆（交接文档第 4 节，中性水约 1/3 概率）。

                    现在本方法只做参数校验 + 发请求；真正的 add/seed 在
                    SimulationWorker.add_particles_request() 里执行 —— 它由
                    worker 线程的排队事件调用，天然与物理/化学步串行。
                    决策 D3（先加后播种、按引擎稳定 id）在 worker 侧保持不变。
                    """
                    if not hasattr(self, 'mesh_system') or self.mesh_system is None:
                        raise RuntimeError("网格系统未初始化，无法添加粒子")
                    if int(fluid_type) not in WATER_COMPOSITIONS:
                        raise RuntimeError(
                            f"未知的流体类型: {fluid_type!r}（合法值 "
                            f"{sorted(WATER_COMPOSITIONS)}，"
                            "见 phreeqc_config.WATER_COMPOSITIONS）")

                    count = int(self.particles_per_click)
                    if count < 1:
                        raise RuntimeError(f"每次生成数量必须 >= 1（收到 {count}）")

                    pos = np.asarray(position, dtype=np.float32).copy()
                    if np.any(np.isnan(pos)) or np.any(np.isinf(pos)):
                        raise RuntimeError("粒子位置包含 NaN/Inf")

                    print(f"投递粒子生成请求: 位置={pos.tolist()} 类型={fluid_type} "
                          f"数量={count}")
                    self.particles_requested.emit(pos, int(fluid_type), count)
                    self.update()

                # 【修复 b1/b4/b5/c3 + 决策 D6/D7】此处原有三个方法：
                #   _initialize_neutral_water_chemistry / _initialize_acidic_chemistry
                #   _initialize_alkaline_chemistry
                # 三份互相拷贝的实现各自硬写一张表，键是"物种名"
                #   {'H+':1.006e-07, 'OH-':1.006e-07, 'H':1.433e-25, 'O':0, 'Charge':0.0}
                # 而 PhreeqcRM 的真实组分名是 H/O/Charge/Cl/Na（rm.GetComponents() 实测）：
                #   - 'H+'/'OH-'/'Cl-'/'Na+' 四个键永远查不中 -> .get(name, 1e-6) 兜底
                #   - 'H' 被写成 1.433e-25（全仓库无出处），'O' 被写成 0
                # 结果喂给 RunCells 的浓度里没有水，PHREEQC 报
                #   "Oxygen Mass of oxygen has not converged" 后进程 exit(127)。
                # 而且它们用 start_pid=end_pid 之前的"行号"当粒子号，还带
                #   if pid < len(...):  # 越界就静默跳过
                # 的假成功分支。现在唯一入口是
                #   CoupledSimulation.seed_particle_chemistry(ids, fluid_type)
                # 数值表统一在 phreeqc_config.WATER_COMPOSITIONS。
            self.opengl_widget = QOpenGLWrapper(self.opengl_renderer, self.mesh_system)
            # 左侧面板在右侧面板之前创建，spinbox 一定已存在。
            # 两边都在主线程：valueChanged 与鼠标事件串行。
            self.opengl_widget.set_particle_count(self.particle_count_spin.value())
            self.particle_count_spin.valueChanged.connect(
                self.opengl_widget.set_particle_count)
            layout.addWidget(self.opengl_widget)

            return panel
        except Exception as e:
            logger.error(f"创建3D渲染面板失败: {e}")
            # 返回错误面板
            panel = QFrame()
            layout = QVBoxLayout(panel)
            layout.addWidget(QLabel(f"3D渲染初始化失败: {str(e)}"))
            return panel
    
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
        self.simulation_worker = SimulationWorker()
        # 设置主窗口引用以便粒子同步
        self.simulation_worker.main_window = self
        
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