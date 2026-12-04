"""左侧"化学参数"页签：反应速率缩放、化学步长、化学实时开关与日志框。

`build_chemistry_tab(window)` 来自主文件的 `create_chemistry_tab`（1263-1344 行），
整页签原样搬出，只改 `self` -> `window`（判等：改名后 AST 逐字节相同）。
`on_kinetics_scale_changed` / `on_chem_*` 四个槽留在主窗口——它们直接发
`worker_*_requested` 信号给 worker 线程。
"""

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def build_chemistry_tab(window) -> QWidget:
    """创建化学参数标签页"""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(15)

    # 化学步控制
    chem_step_group = QGroupBox("化学步设置")
    chem_step_layout = QGridLayout()

    chem_step_layout.addWidget(QLabel("化学步频率:"), 0, 0)
    window.chem_step_ratio = QSpinBox()
    window.chem_step_ratio.setRange(1, 10)
    window.chem_step_ratio.setValue(int(window._chem_step_ratio))
    window.chem_step_ratio.setToolTip("每N帧物理步执行一次化学步")
    window.chem_step_ratio.valueChanged.connect(
        window.on_chem_step_ratio_changed)
    chem_step_layout.addWidget(window.chem_step_ratio, 0, 1)

    chem_step_layout.addWidget(QLabel("化学时间步长(秒, 手动):"), 1, 0)
    window.chem_dt_spinbox = QDoubleSpinBox()
    window.chem_dt_spinbox.setRange(0.001, 86400.0)
    window.chem_dt_spinbox.setDecimals(3)
    window.chem_dt_spinbox.setValue(float(window._chem_dt))
    window.chem_dt_spinbox.setSuffix(" s")
    window.chem_dt_spinbox.setToolTip(
        "关掉下面那个\"化学时间＝物理时间\"开关后才用这个固定步长。\n"
        "自动模式下它只作为第一帧化学步（还没有累计物理时间）的兜底值。")
    window.chem_dt_spinbox.valueChanged.connect(window.on_chem_dt_changed)
    chem_step_layout.addWidget(window.chem_dt_spinbox, 1, 1)

    # 化学时间口径：默认跟随物理累计时间（物理是主时钟）。
    window.chem_real_time_check = QCheckBox("化学时间＝物理时间（自动）")
    window.chem_real_time_check.setChecked(bool(window._chem_real_time))
    window.chem_real_time_check.setToolTip(
        "勾选：每个物理步把实际 dt（CFL 截断后）累加，化学步用累计值作为\n"
        "chem_dt。化学和物理共用同一个时钟，换机器、改粒子数都不会产生时差。\n"
        "注意物理本身受 CFL 限制，60FPS/3 子步约 0.285× 实时，所以化学时间\n"
        "也会按同样倍率慢于墙钟——这是物理一致性的代价。\n"
        "取消勾选：改用上面的固定步长，便于快速复现实验。")
    window.chem_real_time_check.toggled.connect(window.on_chem_real_time_toggled)
    chem_step_layout.addWidget(window.chem_real_time_check, 2, 0, 1, 2)

    window.chem_dt_auto_label = QLabel("自动值: 等待仿真运行")
    window.chem_dt_auto_label.setStyleSheet("color: #9e9e9e; font-size: 9px;")
    chem_step_layout.addWidget(window.chem_dt_auto_label, 3, 0, 1, 2)

    # 溶解/传质加速倍率：只乘在动力学速率上，不动 PHREEQC 平衡。
    chem_step_layout.addWidget(QLabel("溶解/传质倍率:"), 4, 0)
    window.kinetics_scale_spinbox = QDoubleSpinBox()
    window.kinetics_scale_spinbox.setRange(0.1, 1000.0)
    window.kinetics_scale_spinbox.setDecimals(2)
    window.kinetics_scale_spinbox.setValue(
        float(window._kinetics_time_scale))
    window.kinetics_scale_spinbox.setSuffix(" ×")
    window.kinetics_scale_spinbox.setToolTip(
        "只加速固相溶解与气泡传质（1× = 真实化学时间，1000× = 演示加速）；"
        "不改变 PHREEQC 的平衡计算。误差目标是主场景约 2× 以内。")
    window.kinetics_scale_spinbox.valueChanged.connect(
        window.on_kinetics_scale_changed)
    chem_step_layout.addWidget(window.kinetics_scale_spinbox, 4, 1)

    # 自动模式下手动步长不参与计算，禁用以免看起来像还在生效
    window.chem_dt_spinbox.setEnabled(not window._chem_real_time)

    chem_step_group.setLayout(chem_step_layout)
    layout.addWidget(chem_step_group)

    # 化学组分显示
    component_group = QGroupBox("化学组分")
    component_layout = QVBoxLayout()

    window.component_list = QTextEdit()
    window.component_list.setMaximumHeight(150)
    window.component_list.setReadOnly(True)
    component_layout.addWidget(window.component_list)

    component_group.setLayout(component_layout)
    layout.addWidget(component_group)

    layout.addStretch()
    return widget
