"""左侧"实时监控"页签：分布图控件、粒子字段控件与投放记录表头。

`build_monitoring_tab(window)` 来自主文件的 `create_monitoring_tab`（1492-1671 行），
整页签原样搬出，只改 `self` -> `window`（判等：改名后 AST 逐字节相同）。

`_FIELD_LABELS`、`_populate_visualization_choices` 和三个 `on_*_updated` 槽留在主窗口：
字段名单会随物质库和场景变，灌数据的逻辑与建控件是两件事。
"""

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from gui.widgets.concentration_viz import ChemistryVisualizationWidget


def build_monitoring_tab(window) -> QWidget:
    """创建实时监控标签页"""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(15)

    inventory_group = QGroupBox("整杯物质总量")
    inventory_layout = QVBoxLayout()
    window.inventory_summary = QLabel("等待仿真数据...")
    window.inventory_summary.setWordWrap(True)
    inventory_layout.addWidget(window.inventory_summary)
    window.inventory_table = QTableWidget(0, 4)
    window.inventory_table.setHorizontalHeaderLabels(["相态", "物质 / 基团", "总量", "单位"])
    window.inventory_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    window.inventory_table.setSelectionBehavior(QAbstractItemView.SelectRows)
    window.inventory_table.verticalHeader().setVisible(False)
    window.inventory_table.horizontalHeader().setSectionResizeMode(
        1, QHeaderView.Stretch)
    window.inventory_table.setMaximumHeight(190)
    window.inventory_table.setStyleSheet(
        "QTableWidget { background-color: #353535; color: white; gridline-color: #555; }"
        "QHeaderView::section { background-color: #444; color: white; }")
    inventory_layout.addWidget(window.inventory_table)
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
    window.field_combo = QComboBox()
    window.field_combo.addItem("自动溶质", "solute")
    window.field_combo.addItem("pH", "ph")
    window.field_combo.addItem("温度场 (°C)", "temperature")
    window.field_combo.currentIndexChanged.connect(
        window._on_distribution_field_changed)
    field_controls.addWidget(window.field_combo, 1)
    field_controls.addWidget(QLabel("显示:"))
    window.field_mode_combo = QComboBox()
    window.field_mode_combo.addItem("浓度", False)
    window.field_mode_combo.addItem("物质量", True)
    window.field_mode_combo.currentIndexChanged.connect(
        window._on_distribution_mode_changed)
    field_controls.addWidget(window.field_mode_combo)
    viz_layout.addLayout(field_controls)
    window.concentration_viz = ChemistryVisualizationWidget()
    viz_layout.addWidget(window.concentration_viz)
    viz_group.setLayout(viz_layout)
    layout.addWidget(viz_group)

    color_group = QGroupBox("粒子浓度着色")
    color_layout = QVBoxLayout()
    color_controls = QHBoxLayout()
    color_controls.addWidget(QLabel("着色指标:"))
    window.particle_field_combo = QComboBox()
    window.particle_field_combo.addItem("pH", "ph")
    window.particle_field_combo.currentIndexChanged.connect(
        window._on_particle_field_changed)
    color_controls.addWidget(window.particle_field_combo, 1)
    color_controls.addWidget(QLabel("色阶:"))
    window.particle_scale_combo = QComboBox()
    window.particle_scale_combo.addItem("对数", True)
    window.particle_scale_combo.addItem("线性", False)
    window.particle_scale_combo.currentIndexChanged.connect(
        window._on_particle_scale_changed)
    color_controls.addWidget(window.particle_scale_combo)
    color_layout.addLayout(color_controls)
    window.particle_color_legend = QLabel(
        "当前：pH；蓝 → 绿 → 红；灰色表示该粒子无数据")
    window.particle_color_legend.setWordWrap(True)
    window.particle_color_legend.setStyleSheet("color: #aaaaaa; font-size: 9px;")
    color_layout.addWidget(window.particle_color_legend)
    color_group.setLayout(color_layout)
    layout.addWidget(color_group)

    # 性能监控
    perf_group = QGroupBox("性能监控")
    perf_layout = QGridLayout()

    perf_layout.addWidget(QLabel("FPS:"), 0, 0)
    window.fps_label = QLabel("0")
    perf_layout.addWidget(window.fps_label, 0, 1)

    perf_layout.addWidget(QLabel("物理计算时间:"), 0, 2)
    window.physics_time_label = QLabel("0ms")
    perf_layout.addWidget(window.physics_time_label, 0, 3)

    perf_layout.addWidget(QLabel("化学计算时间:"), 1, 0)
    window.chemistry_time_label = QLabel("0ms")
    perf_layout.addWidget(window.chemistry_time_label, 1, 1)

    perf_layout.addWidget(QLabel("内存使用:"), 1, 2)
    window.memory_label = QLabel("0MB")
    perf_layout.addWidget(window.memory_label, 1, 3)

    perf_group.setLayout(perf_layout)
    layout.addWidget(perf_group)

    # 摄像机控制
    camera_group = QGroupBox("摄像机控制")
    camera_layout = QGridLayout()

    camera_layout.addWidget(QLabel("水平角度:"), 0, 0)
    window.camera_angle_x_label = QLabel("0.00")
    camera_layout.addWidget(window.camera_angle_x_label, 0, 1)

    camera_layout.addWidget(QLabel("垂直角度:"), 0, 2)
    window.camera_angle_y_label = QLabel("0.00")
    camera_layout.addWidget(window.camera_angle_y_label, 0, 3)

    camera_layout.addWidget(QLabel("距离:"), 1, 0)
    window.camera_distance_label = QLabel("1.00")
    camera_layout.addWidget(window.camera_distance_label, 1, 1)

    # 重置摄像机按钮
    window.reset_camera_btn = QPushButton("重置摄像机")
    window.reset_camera_btn.clicked.connect(window.reset_camera_view)
    camera_layout.addWidget(window.reset_camera_btn, 1, 2, 1, 2)

    camera_group.setLayout(camera_layout)
    layout.addWidget(camera_group)

    # 粒子生成控制
    particle_group = QGroupBox("粒子生成控制")
    particle_layout = QGridLayout()

    particle_layout.addWidget(QLabel("当前液体类型:"), 0, 0)
    window.fluid_type_label = QLabel("1 (水)")
    window.fluid_type_label.setStyleSheet("color: #4fc3f7; font-weight: bold;")
    particle_layout.addWidget(window.fluid_type_label, 0, 1)

    # 液体类型说明
    type_info = QLabel("鼠标左键: 生成粒子\nCtrl+滚轮: 切换液体类型\n右键拖拽: 旋转视角")
    type_info.setStyleSheet("color: #aaaaaa; font-size: 9px;")
    particle_layout.addWidget(type_info, 1, 0, 1, 2)

    # 液体类型详细说明 —— 内容随场景白名单重建（见 _rebuild_fluid_desc_labels）。
    # 用独立的 QVBoxLayout 承载说明行，切换场景时整块替换。
    fluid_desc_host = QWidget()
    window.fluid_desc_layout = QVBoxLayout(fluid_desc_host)
    window.fluid_desc_layout.setContentsMargins(0, 0, 0, 0)
    window.fluid_desc_layout.setSpacing(2)
    particle_layout.addWidget(fluid_desc_host, 2, 0, 1, 2)
    window.fluid_desc_labels = []

    # 液体浓度控件已挪到右侧 3D 视口下方（见 create_concentration_group），
    # 左栏这里只留粒子数量等生成参数。

    # 每次点击放入的粒子数量（间距 2r 的近立方点阵）
    particle_layout.addWidget(QLabel("每次生成粒子数:"), 3, 0)
    window.particle_count_spin = QSpinBox()
    window.particle_count_spin.setRange(1, 20000)
    window.particle_count_spin.setValue(8)      # 默认与旧的 2x2x2 一致
    window.particle_count_spin.setSingleStep(8)
    window.particle_count_spin.setToolTip(
        "鼠标左键单击/按住时，每次放入的粒子个数。\n"
        "粒子按间距 2r 的点阵排布，例如 8=2x2x2、1000=10x10x10。\n"
        "超过约 2000 个会分块逐层灌注（每块间自动跑几帧物理），\n"
        "这样大批量不会像瞬移一块水那样炸开。\n"
        "单次上限 20000：再大的量实测会把水打飞，请分多次点击。")
    particle_layout.addWidget(window.particle_count_spin, 3, 1)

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
