# -*- coding: utf-8 -*-
"""
矢量图标工厂
------------------------------------------------
界面上的功能图标全部用 SVG 在运行时渲染生成，而不是打包一堆位图：

- 任意尺寸都清晰（DPI 无关）
- 颜色跟随主题，改主题只需改一处
- 不占仓库体积

统一风格：24x24 视窗、2px 描边、圆角端点（round linecap / linejoin）。
"""

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QIcon, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer

# 24x24 视窗下的路径定义
_PATHS = {
    'image': (
        '<rect x="3" y="4" width="18" height="16" rx="2.5"/>'
        '<circle cx="8.5" cy="9.5" r="1.6"/>'
        '<path d="M3.5 16.5 L8.5 11.8 L12.5 15.2 L16 12.2 L20.5 16.5"/>'
    ),
    'video': (
        '<rect x="2.5" y="5" width="13" height="14" rx="2.5"/>'
        '<path d="M15.5 10.5 L21.5 7 L21.5 17 L15.5 13.5 Z"/>'
    ),
    'camera': (
        '<path d="M3 8.5 A2 2 0 0 1 5 6.5 H8 L9.5 4 H14.5 L16 6.5 H19 A2 2 0 0 1 21 8.5 V17 '
        'A2 2 0 0 1 19 19 H5 A2 2 0 0 1 3 17 Z"/>'
        '<circle cx="12" cy="12.5" r="3.4"/>'
    ),
    'folder': (
        '<path d="M3 7 A2 2 0 0 1 5 5 H9.5 L11.5 7.5 H19 A2 2 0 0 1 21 9.5 V17 '
        'A2 2 0 0 1 19 19 H5 A2 2 0 0 1 3 17 Z"/>'
    ),
    'play': '<path d="M7 4.5 L19 12 L7 19.5 Z"/>',
    'stop': '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    'save': (
        '<path d="M4 5.5 A1.5 1.5 0 0 1 5.5 4 H16 L20 8 V18.5 A1.5 1.5 0 0 1 18.5 20 '
        'H5.5 A1.5 1.5 0 0 1 4 18.5 Z"/>'
        '<path d="M8 4 V9 H15 V4"/>'
        '<rect x="7.5" y="13" width="9" height="7" rx="1"/>'
    ),
    'export': (
        '<path d="M12 15 V3.5"/>'
        '<path d="M8 7.5 L12 3.5 L16 7.5"/>'
        '<path d="M4 14 V18.5 A1.5 1.5 0 0 0 5.5 20 H18.5 A1.5 1.5 0 0 0 20 18.5 V14"/>'
    ),
    'exit': (
        '<path d="M14 4.5 H6.5 A1.5 1.5 0 0 0 5 6 V18 A1.5 1.5 0 0 0 6.5 19.5 H14"/>'
        '<path d="M17 8.5 L20.5 12 L17 15.5"/>'
        '<path d="M20 12 H10"/>'
    ),
    'chart': (
        '<path d="M4 20 V4"/>'
        '<path d="M4 20 H20"/>'
        '<rect x="7" y="12" width="3.2" height="5" rx="1"/>'
        '<rect x="12.4" y="8" width="3.2" height="9" rx="1"/>'
        '<rect x="17.8" y="10" width="3.2" height="7" rx="1"/>'
    ),
    'clock': (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M12 7 V12.3 L15.6 14.6"/>'
    ),
    'target': (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<circle cx="12" cy="12" r="4.5"/>'
        '<circle cx="12" cy="12" r="1" fill="currentColor"/>'
    ),
    'cpu': (
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="1"/>'
        '<path d="M9 3 V6 M15 3 V6 M9 18 V21 M15 18 V21"/>'
        '<path d="M3 9 H6 M3 15 H6 M18 9 H21 M18 15 H21"/>'
    ),
    'close': (
        '<path d="M6 6 L18 18 M18 6 L6 18"/>'
    ),
    'refresh': (
        '<path d="M20 12 A8 8 0 1 1 17.5 5.6"/>'
        '<path d="M20 4 V9 H15"/>'
    ),
    'layers': (
        '<path d="M12 3.5 L21 8 L12 12.5 L3 8 Z"/>'
        '<path d="M3 12 L12 16.5 L21 12"/>'
        '<path d="M3 16 L12 20.5 L21 16"/>'
    ),
    'spark': (
        '<path d="M12 3 L13.8 9.2 L20 11 L13.8 12.8 L12 19 L10.2 12.8 L4 11 L10.2 9.2 Z"/>'
    ),
}


def _svg(name, color, stroke_width=2.0):
    body = _PATHS.get(name, '')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )


def make_icon(name, color='#4F46E5', size=20, stroke_width=2.0):
    """生成指定名称的 QIcon。"""
    renderer = QSvgRenderer(_svg(name, color, stroke_width).encode('utf-8'))
    ratio = 2  # 2x 渲染，兼顾高分屏
    px = size * ratio
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return QIcon(pixmap)


def make_pixmap(name, color='#4F46E5', size=20, stroke_width=2.0):
    """生成指定名称的 QPixmap。"""
    renderer = QSvgRenderer(_svg(name, color, stroke_width).encode('utf-8'))
    ratio = 2
    px = size * ratio
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def app_icon(size=64):
    """应用主图标（使用打包的 logo.png）。"""
    import os
    import Config
    icon = QIcon()
    if os.path.exists(Config.LOGO_PATH):
        icon.addFile(Config.LOGO_PATH)
    if icon.isNull():
        icon = make_icon('layers', '#4F46E5', size, 1.8)
    return icon


ICON_NAMES = tuple(_PATHS.keys())
