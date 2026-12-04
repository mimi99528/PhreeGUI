"""左侧面板本体：深色样式 + 四个页签的装配顺序。

`build_left_panel(window)`（主文件 853-930 行）与 `build_scenario_tab(window)`
（1227-1261 行）原样搬出，只改 `self` -> `window`，并把四个兄弟页签的
`self.create_xxx()` 换成 `build_xxx(window)` 直连（判等：改名后 AST 逐字节相同）。

页签顺序在这里定死（仿真控制 / 场景设置 / 化学参数 / 实时监控）。它不是状态：
`_apply_ui_state` 与重置恢复都按名字找控件，跟顺序无关。
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from gui.panels.chemistry_tab import build_chemistry_tab
from gui.panels.control_tab import build_control_tab
from gui.panels.monitoring_tab import build_monitoring_tab


def build_left_panel(window) -> QWidget:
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
    control_tab = build_control_tab(window)
    tab_widget.addTab(control_tab, "仿真控制")

    # 场景设置标签页
    scenario_tab = build_scenario_tab(window)
    tab_widget.addTab(scenario_tab, "场景设置")

    # 化学参数标签页
    chemistry_tab = build_chemistry_tab(window)
    tab_widget.addTab(chemistry_tab, "化学参数")

    # 监控数据标签页
    monitoring_tab = build_monitoring_tab(window)
    tab_widget.addTab(monitoring_tab, "实时监控")

    layout.addWidget(tab_widget)
    return panel


def build_scenario_tab(window) -> QWidget:
    """创建场景设置标签页"""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(15)

    # 场景选择
    scenario_group = QGroupBox("化学反应场景")
    scenario_layout = QVBoxLayout()

    window.scenario_combo = QComboBox()
    for scenario in window.scenarios:
        window.scenario_combo.addItem(scenario.name)
    window.scenario_combo.currentTextChanged.connect(window.on_scenario_changed)
    scenario_layout.addWidget(window.scenario_combo)

    window.scenario_description = QTextEdit()
    window.scenario_description.setMaximumHeight(80)
    window.scenario_description.setReadOnly(True)
    scenario_layout.addWidget(window.scenario_description)

    scenario_group.setLayout(scenario_layout)
    layout.addWidget(scenario_group)

    # 场景参数设置
    window.param_group = QGroupBox("场景参数")
    window.param_layout = QGridLayout()
    window.param_group.setLayout(window.param_layout)
    layout.addWidget(window.param_group)

    # 初始化第一个场景
    window.on_scenario_changed(window.scenarios[0].name)

    layout.addStretch()
    return widget
