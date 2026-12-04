"""X-Z 平面热力图控件 `ChemistryVisualizationWidget`。

从主文件 123-302 行**纯移动**出来：类名、8 个方法、256 级色带 LUT、
NaN 画中性灰的语义一律没改（判等方式：整类 AST 逐字节相同）。

留在主窗口的是"看哪个量"的策略：`on_field_metadata_updated` 与
`_update_field_label` 决定标题和量程（温度场用固定量程 25 ℃→硬钳上限，
不让自动量程把散热噪声拉成整幅蓝→红）。本控件只负责把拿到的
(n_dim, n_dim) 场重采样、上色、画色条。
"""

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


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
