"""右侧 3D 视口面板与降级占位面板。

`build_right_panel(window)`（主文件 1912-1948 行）和 `build_placeholder_panel(window)`
（1878-1910 行）原样搬出，只改 `self` -> `window`（判等：改名后 AST 逐字节相同）。
3D 控件本体在 `gui/opengl_widget.py`（P2 拆的），这里只做"建网格系统 -> 建渲染器 ->
建控件"这段装配；控件仍叫 `window.opengl_widget`，主窗口的鼠标信号表和相机标签都用它。

**一个明确记账**：3D 起不来时那段 `except` 会写日志，本模块用自己的
`logging.getLogger(__name__)`，日志行前缀从 `coupled_chemistry_physics_gui` 变成
`gui.panels.right_panel`（与 P3 搬 worker 时同一处理）。
"""

import logging
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget
from gui.deps import (
    MODULAR_MESH_AVAILABLE,
    OpenGLRenderer,
    QOpenGLWrapper,
    create_mesh_system,
)

logger = logging.getLogger(__name__)


def build_right_panel(window) -> QWidget:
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
        window.mesh_system = create_mesh_system()
        window.opengl_renderer = OpenGLRenderer(window.mesh_system)

        # 3D 控件本体在 `gui/opengl_widget.py`（本次拆分是纯移动）。这里只装配：
        # 网格系统与渲染器在上面建好，三个鼠标信号在 setup_simulation_thread
        # 连到 worker（鼠标只投递位置/类型/个数），粒子数 spinbox 在这里接。
        window.opengl_widget = QOpenGLWrapper(window.opengl_renderer, window.mesh_system)
        # 左侧面板在右侧面板之前创建，spinbox 一定已存在。
        # 两边都在主线程：valueChanged 与鼠标事件串行。
        window.opengl_widget.set_particle_count(window.particle_count_spin.value())
        window.particle_count_spin.valueChanged.connect(
            window.opengl_widget.set_particle_count)
        layout.addWidget(window.opengl_widget)

        return panel
    except Exception as e:
        logger.error(f"创建3D渲染面板失败: {e}")
        # 返回错误面板
        panel = QFrame()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel(f"3D渲染初始化失败: {str(e)}"))
        return panel


def build_placeholder_panel(window) -> QWidget:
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
