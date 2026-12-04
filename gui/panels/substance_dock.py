"""右侧"物质库"停靠面板：按形态分组的物质表 + 投放数量 + 液体浓度。

`build_substance_dock(window)` 与 `build_concentration_group(window)` 来自主文件的
`create_substance_dock`（625-755 行）与 `create_concentration_group`（1456-1485 行）。
整页签原样搬出，只做两处改名：`self` 换成 `window`，`self.create_concentration_group()`
换成 `build_concentration_group(window)`（判等：改名后 AST 逐字节相同）。

**控件仍然挂在主窗口身上**（`window.substance_grams_spin`、`window.grain_radius_spin`、
`window.liquid_molarity_spin` …）。这是有意的：主窗口里的槽和 `_capture_control_settings`
/ `_restore_device_controls` / `_apply_ui_state` 直接按名字读写这些控件，把控件收进面板
对象就得同时改几十处引用，那才是这次拆分最容易漏改的地方。所以本模块只造控件、不拥有
状态。`SUBSTANCE_PHASE_TABS`（页签顺序的唯一真源）跟着建页代码搬到这里，主窗口的切页和
按 key 反查从这里 import 回去——不能让面板反向 import 主文件，那是 import 环。
"""

import substances
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDockWidget,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from gui.widgets.molarity_spinbox import MolaritySpinBox


# 物质库的标签页顺序（固体/液体/气体 + 工具）。索引即 QTabWidget 的页号，
# 三处用到（建页在本模块，切页与按 key 反查在主窗口），必须共用同一个元组，
# 否则加了"工具"页之后切页会选错列表。
SUBSTANCE_PHASE_TABS = (
    substances.PHASE_SOLID, substances.PHASE_LIQUID,
    substances.PHASE_GAS, substances.PHASE_TOOL)


def build_substance_dock(window):
    """创建按形态分组的高中常见物质库。"""
    dock = QDockWidget("物质库（点击选择，再点烧杯投放）", window)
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

    window.substance_tabs = QTabWidget()
    window._substance_lists = {}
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
        list_widget.currentItemChanged.connect(window._on_substance_selected)
        window._substance_lists[phase] = list_widget
        window.substance_tabs.addTab(
            list_widget, substances.PHASE_NAMES[phase])
    window.substance_tabs.currentChanged.connect(window._on_substance_tab_changed)
    layout.addWidget(window.substance_tabs)

    window.substance_name_label = QLabel("水  H₂O")
    window.substance_name_label.setStyleSheet(
        "color:#4fc3f7; font-size:13px; font-weight:bold;")
    window.substance_name_label.setWordWrap(True)
    layout.addWidget(window.substance_name_label)
    window.substance_capability_label = QLabel()
    window.substance_capability_label.setWordWrap(True)
    window.substance_capability_label.setStyleSheet(
        "color:#dddddd; font-size:10px;")
    layout.addWidget(window.substance_capability_label)

    quantity_group = QGroupBox("每次投放数量")
    quantity_layout = QVBoxLayout(quantity_group)
    grams_row = QHBoxLayout()
    grams_row.addWidget(QLabel("质量"))
    window.substance_grams_spin = QDoubleSpinBox()
    window.substance_grams_spin.setRange(1.0e-6, 1.0e6)
    window.substance_grams_spin.setDecimals(6)
    window.substance_grams_spin.setSuffix(" g")
    window.substance_grams_spin.setValue(1.0)
    window.substance_grams_spin.valueChanged.connect(window._on_grams_changed)
    grams_row.addWidget(window.substance_grams_spin, 1)
    quantity_layout.addLayout(grams_row)

    moles_row = QHBoxLayout()
    moles_row.addWidget(QLabel("物质的量"))
    window.substance_moles_spin = QDoubleSpinBox()
    window.substance_moles_spin.setRange(1.0e-12, 1.0e6)
    window.substance_moles_spin.setDecimals(12)
    window.substance_moles_spin.setSuffix(" mol")
    window.substance_moles_spin.valueChanged.connect(window._on_moles_changed)
    moles_row.addWidget(window.substance_moles_spin, 1)
    quantity_layout.addLayout(moles_row)

    grain_row = QHBoxLayout()
    grain_row.addWidget(QLabel("反应晶粒半径"))
    window.grain_radius_spin = QDoubleSpinBox()
    window.grain_radius_spin.setRange(0.0, window.GRAIN_RADIUS_MAX_MM)
    window.grain_radius_spin.setDecimals(3)
    window.grain_radius_spin.setSingleStep(0.05)
    window.grain_radius_spin.setSuffix(" mm")
    window.grain_radius_spin.setSpecialValueText("自动（每静止颗粒算 1 颗晶粒）")
    window.grain_radius_spin.setValue(0.0)
    window.grain_radius_spin.setToolTip(
        "把这次投放的固体质量拆成多大的一颗颗反应晶粒。\n"
        "溶解速率 ∝ 晶粒总表面积，所以半径越小溶得越快：0.1 mm 相当于细粉，\n"
        "5 mm 相当于块状。0（自动）= 每个可见的静止颗粒算一颗晶粒。\n"
        "3D 里固体颗粒的显示大小也会跟着这个半径缩放；\n"
        "物理静止边界粒子尺寸仍由 SPH 间距决定（改了会让水穿模）。\n"
        "之前投放的固体也会立即按新半径重画。")
    window.grain_radius_spin.valueChanged.connect(window.on_grain_radius_changed)
    grain_row.addWidget(window.grain_radius_spin, 1)
    quantity_layout.addLayout(grain_row)

    preset_row = QHBoxLayout()
    for grams in (0.1, 1.0, 5.0):
        button = QPushButton(f"{grams:g} g")
        button.clicked.connect(
            lambda _checked=False, value=grams:
            window.substance_grams_spin.setValue(value))
        preset_row.addWidget(button)
    quantity_layout.addLayout(preset_row)
    layout.addWidget(quantity_group)
    # 液体浓度控件跟着物质库留在右栏，3D 视口保持全高。
    layout.addWidget(build_concentration_group(window))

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
    window.addDockWidget(Qt.RightDockWidgetArea, dock)
    window.substance_dock = dock
    window.selected_substance_key = "water"
    window._selected_substance = substances.substance_by_key("water")
    window._quantity_updating = False
    window._select_substance_by_key("water")
    return dock


def build_concentration_group(window) -> QGroupBox:
    """液体浓度控件组（对数滑条 + 数字框 + 提示），挂在右侧物质库栏。"""
    group = QGroupBox("当前液体浓度")
    grid = QGridLayout(group)

    window.liquid_conc_slider = QSlider(Qt.Horizontal)
    window.liquid_conc_slider.setRange(0, window.CONC_SLIDER_STEPS)
    window.liquid_conc_slider.setToolTip(
        "对数刻度：每格乘同一个倍率，从最稀到最浓跨 6 个数量级。\n"
        "滑块够不到的更稀区间可以直接在右边的框里输入。")
    window.liquid_conc_slider.valueChanged.connect(window.on_liquid_conc_slider_moved)
    grid.addWidget(window.liquid_conc_slider, 0, 0, 1, 2)

    grid.addWidget(QLabel("浓度 (mol/L):"), 1, 0)
    window.liquid_conc_spin = MolaritySpinBox()
    window.liquid_conc_spin.setDecimals(window.CONC_DECIMALS)
    window.liquid_conc_spin.setSuffix(" mol/L")
    window.liquid_conc_spin.setToolTip(
        "当前液体的溶质摩尔浓度，可直接输入数值。\n"
        "只对该液体之后新生成的粒子生效，已经存在的水滴不会被抹掉重算。\n"
        "上限取实测 RunCells 仍收敛的范围；再高 PHREEQC 的 state-0\n"
        "模型失真（pH 会掉到 -0.85 以下），会被拒绝。")
    window.liquid_conc_spin.valueChanged.connect(window.on_liquid_molarity_changed)
    grid.addWidget(window.liquid_conc_spin, 1, 1)

    window.liquid_conc_hint = QLabel("")
    window.liquid_conc_hint.setWordWrap(True)
    window.liquid_conc_hint.setStyleSheet("color: #9e9e9e; font-size: 9px;")
    grid.addWidget(window.liquid_conc_hint, 2, 0, 1, 2)
    return group
