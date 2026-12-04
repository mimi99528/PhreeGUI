"""左侧"仿真控制"页签：开始/暂停/停止/重置 + 加热器、容器、燃烧、火。

`build_control_tab(window)` 来自主文件的 `create_control_tab`（932-1225 行），整页签
原样搬出，只把 `self` 改名成 `window`（判等：改名后 AST 逐字节相同）。

控件挂在主窗口上；`on_heater_changed` / `on_vessel_changed` / `on_combustion_changed`
/ `on_fire_changed` 这些槽，以及重置时"控件回默认值"的 `_restore_device_controls`
都留在主窗口：它们要发 `worker_*_requested` 信号，还要在重置后被单点恢复，放进面板
就会多出第二份状态。
"""

import combustion
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from thermal_model import CHEM_MAX_TEMPERATURE_C, MAX_TEMPERATURE_C
from gui.deps import VESSEL_PRESETS


def build_control_tab(window) -> QWidget:
    """创建仿真控制标签页"""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(15)

    # 控制按钮组
    button_group = QGroupBox("仿真控制")
    button_layout = QHBoxLayout()

    window.start_btn = QPushButton("开始仿真")
    window.start_btn.clicked.connect(window.start_simulation)

    window.pause_btn = QPushButton("暂停")
    window.pause_btn.clicked.connect(window.toggle_pause)

    window.reset_btn = QPushButton("重置")
    window.reset_btn.clicked.connect(window.reset_simulation)

    window.stop_btn = QPushButton("停止")
    window.stop_btn.clicked.connect(window.stop_simulation)

    # 此刻 ui_state 还是 NOT_READY：化学/物理仍在初始化，四个按钮全灭。
    # 允许开始要等 on_simulation_initialized(True) 把状态切到 EMPTY。
    window._apply_ui_state()

    button_layout.addWidget(window.start_btn)
    button_layout.addWidget(window.pause_btn)
    button_layout.addWidget(window.reset_btn)
    button_layout.addWidget(window.stop_btn)
    button_group.setLayout(button_layout)
    layout.addWidget(button_group)

    # 速度控制
    speed_group = QGroupBox("仿真速度")
    speed_layout = QVBoxLayout()

    speed_layout.addWidget(QLabel("播放速度倍数:"))
    window.speed_slider = QSlider(Qt.Horizontal)
    # 值 ÷ 10 = 播放倍数：1 → 0.1x（最左），10 → 1.0x，30 → 3.0x。
    # 单步/翻页都设成 1 格 = 0.1x，否则默认 pageStep=10 时，
    # 点滑槽或按 PageUp/PageDown 只会跳到 1.0x/2.0x，永远落不到 0.1x。
    window.speed_slider.setRange(1, 30)
    window.speed_slider.setSingleStep(1)
    window.speed_slider.setPageStep(1)
    window.speed_slider.setTickPosition(QSlider.TicksBelow)
    window.speed_slider.setTickInterval(5)
    window.speed_slider.setValue(10)  # 1.0x default
    window.speed_slider.setToolTip("0.1x（最左）～ 3.0x（最右），每格 0.1x")
    window.speed_slider.valueChanged.connect(window.update_speed)
    speed_layout.addWidget(window.speed_slider)

    window.speed_label = QLabel("1.0x")
    window.speed_label.setAlignment(Qt.AlignCenter)
    speed_layout.addWidget(window.speed_label)
    speed_group.setLayout(speed_layout)
    layout.addWidget(speed_group)

    # 温度与容器
    thermal_group = QGroupBox("温度与容器")
    thermal_layout = QGridLayout()

    window.heater_check = QCheckBox("底部加热器")
    window.heater_check.setChecked(window._heater_enabled)
    window.heater_check.setToolTip(
        "在烧杯底部居中区域按指定功率加热；温度上限 "
        f"{MAX_TEMPERATURE_C:.0f}°C（化学平衡仍按 PHREEQC 可信的 "
        f"{CHEM_MAX_TEMPERATURE_C:.0f}°C 计算）。\n"
        "加热会同时影响化学反应速率与沸腾/蒸发。")
    thermal_layout.addWidget(window.heater_check, 0, 0)

    window.heater_power_spin = QDoubleSpinBox()
    window.heater_power_spin.setRange(0.0, 5000.0)
    window.heater_power_spin.setDecimals(0)
    window.heater_power_spin.setSingleStep(50.0)
    window.heater_power_spin.setValue(window._heater_power_w)
    window.heater_power_spin.setSuffix(" W")
    window.heater_power_spin.setToolTip("加热功率；0 W 等同于关闭。")
    thermal_layout.addWidget(window.heater_power_spin, 0, 1)

    thermal_layout.addWidget(QLabel("加热区域:"), 1, 0)
    window.heater_region_combo = QComboBox()
    for frac, text in ((1.0, "100%（全底）"), (0.75, "75%"),
                       (0.5, "50%"), (0.25, "25%")):
        window.heater_region_combo.addItem(text, frac)
    window.heater_region_combo.setCurrentIndex(0)
    window.heater_region_combo.setToolTip("按底面积占比居中选择加热区域。")
    thermal_layout.addWidget(window.heater_region_combo, 1, 1)

    window.vessel_closed_check = QCheckBox("密封容器")
    window.vessel_closed_check.setChecked(window._vessel_mode == "closed")
    window.vessel_closed_check.setToolTip(
        "打开：气体直接逸出，压力恒为环境压力。\n"
        "密封：气体留在顶空，压力按 0D 理想气体累积；超过耐压极限会碎裂。")
    thermal_layout.addWidget(window.vessel_closed_check, 2, 0)

    window.vessel_preset_combo = QComboBox()
    for key, preset in VESSEL_PRESETS.items():
        window.vessel_preset_combo.addItem(
            f"{preset.label}（{preset.pressure_limit_bar:g} bar）", key)
    window.vessel_preset_combo.setCurrentIndex(0)
    window.vessel_preset_combo.setEnabled(window._vessel_mode == "closed")
    window.vessel_preset_combo.setToolTip("密封容器的耐压极限与顶空体积预设。")
    thermal_layout.addWidget(window.vessel_preset_combo, 2, 1)
    # 初始值设完再连信号，避免构造期触发依赖其他控件的槽。
    window.heater_check.toggled.connect(window.on_heater_changed)
    window.heater_power_spin.valueChanged.connect(window.on_heater_changed)
    window.heater_region_combo.currentIndexChanged.connect(
        window.on_heater_changed)
    window.vessel_closed_check.toggled.connect(window.on_vessel_changed)
    window.vessel_preset_combo.currentIndexChanged.connect(
        window.on_vessel_changed)

    thermal_group.setLayout(thermal_layout)
    layout.addWidget(thermal_group)

    # 燃烧 / 热解
    combustion_group = QGroupBox("燃烧 / 热解")
    combustion_layout = QGridLayout()

    window.combustion_check = QCheckBox("启用燃烧与热解")
    window.combustion_check.setChecked(window._combustion_enabled)
    window.combustion_check.setToolTip(
        "到达点火温度才燃烧；无氧时高温热解。\n"
        "密封容器中燃烧过快（气体份额速率 ≥0.25 s⁻¹ 或升压 ≥1 bar/s）\n"
        "判定为爆燃，烧杯碎裂、实验失败。")
    combustion_layout.addWidget(window.combustion_check, 0, 0, 1, 2)

    window.ignition_auto_check = QCheckBox("按燃料自燃点（推荐）")
    window.ignition_auto_check.setChecked(window._ignition_auto)
    _autoignition_list = "、".join(
        f"{spec.name} {spec.ignition_c:g}°C"
        for spec in combustion.FUELS.values())
    window.ignition_auto_check.setToolTip(
        "勾选：每种燃料到达自己的自燃点点火。\n"
        f"当前登记的燃料：{_autoignition_list}。\n"
        "取消勾选：启用外部点火线（持续存在的火花/明火），\n"
        "可以点燃自燃点以下的燃料，但不能阻止燃料在自燃点自己烧起来。")
    combustion_layout.addWidget(window.ignition_auto_check, 1, 0, 1, 2)

    combustion_layout.addWidget(QLabel("外部点火线:"), 2, 0)
    window.ignition_threshold_spin = QDoubleSpinBox()
    window.ignition_threshold_spin.setRange(25.0, 1000.0)
    window.ignition_threshold_spin.setDecimals(0)
    window.ignition_threshold_spin.setSingleStep(10.0)
    window.ignition_threshold_spin.setValue(window._ignition_threshold_c)
    window.ignition_threshold_spin.setSuffix(" °C")
    window.ignition_threshold_spin.setToolTip(
        "外部点火线：实际点火温度 = min(该值, 燃料自燃点)。\n"
        "只在取消\"按燃料自燃点\"后生效。")
    window.ignition_threshold_spin.setEnabled(
        window._combustion_enabled and not window._ignition_auto)
    combustion_layout.addWidget(window.ignition_threshold_spin, 2, 1)
    window.combustion_check.toggled.connect(window.on_combustion_changed)
    window.ignition_auto_check.toggled.connect(window.on_combustion_changed)
    window.ignition_threshold_spin.valueChanged.connect(
        window.on_combustion_changed)

    combustion_group.setLayout(combustion_layout)
    layout.addWidget(combustion_group)

    # 火焰蔓延（火头层）
    fire_group = QGroupBox("火焰蔓延")
    fire_layout = QGridLayout()

    window.fire_check = QCheckBox("启用火焰蔓延")
    window.fire_check.setChecked(window._fire_enabled)
    window.fire_check.setToolTip(
        "温度场被限制在 300 °C 以内，而燃料自燃点在 232–651 °C：\n"
        "光靠加热永远点不着下一颗，所以"
        "「火烧到哪里」是一份独立状态。\n"
        "火花点火后，火头按下面的延烧速度把邻居点亮，\n"
        "烧到的单元里的燃料无视温度直接烧（点燃 ≠ 自燃）。\n"
        "邻域升温由燃烧放热经温度场传导，不额外造热度。")
    fire_layout.addWidget(window.fire_check, 0, 0, 1, 2)

    fire_layout.addWidget(QLabel("延烧速度:"), 1, 0)
    window.fire_spread_spin = QDoubleSpinBox()
    window.fire_spread_spin.setRange(0.0, 500.0)
    window.fire_spread_spin.setDecimals(1)
    window.fire_spread_spin.setSingleStep(5.0)
    window.fire_spread_spin.setValue(window._fire_spread_mm_s)
    window.fire_spread_spin.setSuffix(" mm/s")
    window.fire_spread_spin.setToolTip(
        "火焰前沿在燃料表面推进的速度。\n"
        "第 k 颗邻居的着火时间 ≈ 距离 / 该速度（0 = 只灭不蔓延）。\n"
        "实测：2 mm 间距、20 mm/s → 0.1 s 跳一颗。")
    fire_layout.addWidget(window.fire_spread_spin, 1, 1)

    fire_layout.addWidget(QLabel("火焰半径:"), 2, 0)
    window.fire_reach_spin = QDoubleSpinBox()
    window.fire_reach_spin.setRange(1.0, 200.0)
    window.fire_reach_spin.setDecimals(1)
    window.fire_reach_spin.setSingleStep(2.0)
    window.fire_reach_spin.setValue(window._fire_reach_mm)
    window.fire_reach_spin.setSuffix(" mm")
    window.fire_reach_spin.setToolTip(
        "火头能够到多远：只有这个半径内的燃料会被预热/点燃。\n"
        "粒子间距约 2 mm，取 8–20 mm 会连成一片火焰。")
    fire_layout.addWidget(window.fire_reach_spin, 2, 1)

    fire_layout.addWidget(QLabel("火花半径:"), 3, 0)
    window.fire_spark_spin = QDoubleSpinBox()
    window.fire_spark_spin.setRange(1.0, 300.0)
    window.fire_spark_spin.setDecimals(1)
    window.fire_spark_spin.setSingleStep(5.0)
    window.fire_spark_spin.setValue(window._fire_spark_mm)
    window.fire_spark_spin.setSuffix(" mm")
    window.fire_spark_spin.setToolTip(
        "一次火花（明火）当场点着的范围。\n"
        "之后的蔓延距离由延烧速度和火焰半径决定。")
    fire_layout.addWidget(window.fire_spark_spin, 3, 1)

    fire_hint = QLabel("点火：在物质库「工具」页选中「点火（火花）」，"
                       "再左键点击 3D 烧杯内任意位置。")
    fire_hint.setWordWrap(True)
    fire_hint.setStyleSheet("color:#bdbdbd; font-size:10px;")
    fire_layout.addWidget(fire_hint, 4, 0, 1, 2)

    window.fire_check.toggled.connect(window.on_fire_changed)
    window.fire_spread_spin.valueChanged.connect(window.on_fire_changed)
    window.fire_reach_spin.valueChanged.connect(window.on_fire_changed)
    window.fire_spark_spin.valueChanged.connect(window.on_fire_changed)

    fire_group.setLayout(fire_layout)
    layout.addWidget(fire_group)

    # 仿真状态显示
    status_group = QGroupBox("仿真状态")
    status_layout = QGridLayout()

    status_layout.addWidget(QLabel("帧数:"), 0, 0)
    window.frame_label = QLabel("0")
    status_layout.addWidget(window.frame_label, 0, 1)

    status_layout.addWidget(QLabel("粒子数:"), 0, 2)
    window.particle_label = QLabel("0")
    status_layout.addWidget(window.particle_label, 0, 3)

    status_layout.addWidget(QLabel("化学步:"), 1, 0)
    window.chem_step_label = QLabel("否")
    status_layout.addWidget(window.chem_step_label, 1, 1)

    status_layout.addWidget(QLabel("化学时间:"), 1, 2)
    window.chem_time_label = QLabel("0s")
    status_layout.addWidget(window.chem_time_label, 1, 3)

    status_layout.addWidget(QLabel("最高温度:"), 2, 0)
    window.temperature_label = QLabel("25.0 °C")
    status_layout.addWidget(window.temperature_label, 2, 1)

    status_layout.addWidget(QLabel("容器压力:"), 2, 2)
    window.pressure_label = QLabel("1.01 bar")
    status_layout.addWidget(window.pressure_label, 2, 3)

    status_layout.addWidget(QLabel("燃烧放热:"), 3, 0)
    window.combustion_heat_label = QLabel("0 W")
    status_layout.addWidget(window.combustion_heat_label, 3, 1)

    status_layout.addWidget(QLabel("容器状态:"), 3, 2)
    window.vessel_state_label = QLabel("开口")
    status_layout.addWidget(window.vessel_state_label, 3, 3)

    status_layout.addWidget(QLabel("在烧燃料:"), 4, 0)
    window.combustion_fuel_label = QLabel("无")
    window.combustion_fuel_label.setToolTip(
        "本帧各燃料的消耗速率（含高温热解）。只在确实有燃料被消耗时显示。")
    status_layout.addWidget(window.combustion_fuel_label, 4, 1, 1, 3)

    status_layout.addWidget(QLabel("相变累计:"), 5, 0)
    window.phase_transition_label = QLabel("无")
    window.phase_transition_label.setToolTip(
        "热分解 / H2O2 催化分解 / 溶解气体析出 / 挥发离开液相的累计摩尔数。")
    status_layout.addWidget(window.phase_transition_label, 5, 1, 1, 3)

    status_layout.addWidget(QLabel("火焰前沿:"), 6, 0)
    window.fire_label = QLabel("无火")
    window.fire_label.setToolTip(
        "火头层统计：正在燃烧的燃料粒子数与单元数。\n"
        "粒子按焰色上色（黑体色温 + 燃料本色 + 焰色反应离子）。")
    status_layout.addWidget(window.fire_label, 6, 1, 1, 3)

    status_layout.addWidget(QLabel("现象:"), 7, 0)
    window.observation_label = QLabel("无")
    window.observation_label.setToolTip(
        "本帧化学层判定发生的可见现象（升华、显色、气-气化合）。\n"
        "谁发生由化学决定，这里只照抄文案，不参与判断。")
    status_layout.addWidget(window.observation_label, 7, 1, 1, 3)

    status_group.setLayout(status_layout)
    layout.addWidget(status_group)

    layout.addStretch()
    return widget
