"""浓度输入框 `MolaritySpinBox`。

从主文件 305-314 行纯移动（判等：AST 逐字节相同）。按 8 位小数校验
（能输 1e-8 级稀溶液）、显示时去尾随零、只用普通记数法——
`QDoubleValidator` 走 StandardNotation，"1e-8" 会被判 Invalid，键盘步进就失效。
"""

from PySide6.QtWidgets import QDoubleSpinBox


class MolaritySpinBox(QDoubleSpinBox):
    """浓度输入框：按 8 位小数校验（能输入 1e-8 级的稀溶液），显示时去掉尾随零。

    只显示纯小数、不用科学计数法——QDoubleValidator 走 StandardNotation，
    "1e-8" 这种文本会被判为 Invalid，键盘上下步进就失效了。
    """

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt 命名)
        text = f"{float(value):.8f}".rstrip("0").rstrip(".")
        return text if text else "0"
