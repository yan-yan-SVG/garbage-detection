# -*- coding: utf-8 -*-
"""
界面主题与设计令牌
------------------------------------------------
浅色现代风（SaaS 后台风格）视觉体系：

- 背景    #F5F6F8  页面底色
- 面板    #FFFFFF  卡片 / 分区
- 主色    #4F46E5  靛蓝，用于主按钮与强调
- 辅色    #F97316  橙色，用于高亮 / 警示
- 描边    #E5E7EB  1px 分隔线
- 文本    #111827 主文本 / #6B7280 次要文本

本模块只输出样式表字符串与常量，UI 代码不散落硬编码色值。
"""

# ---------------------------------------------------------------- 色板
BG_PAGE = '#F5F6F8'
BG_PANEL = '#FFFFFF'
BG_SUBTLE = '#FAFAFB'
BG_SIDEBAR = '#FFFFFF'

PRIMARY = '#4F46E5'
PRIMARY_HOVER = '#4338CA'
PRIMARY_LIGHT = '#EEF2FF'
ACCENT = '#F97316'
ACCENT_LIGHT = '#FFF7ED'

BORDER = '#E5E7EB'
BORDER_STRONG = '#D1D5DB'

TEXT = '#111827'
TEXT_SUB = '#6B7280'
TEXT_MUTED = '#9CA3AF'

DANGER = '#DC2626'
SUCCESS = '#16A34A'

RADIUS = '10px'
RADIUS_SM = '6px'

# ---------------------------------------------------------------- 字体
# 优先使用系统 UI 字体，Windows/macOS/Linux 均有合理回退，
# 避免出现原项目 "华文楷体" 在其他平台缺失导致的排版塌陷。
FONT_STACK = ('"Segoe UI", "Microsoft YaHei", "PingFang SC", '
              '"Hiragino Sans GB", "Source Han Sans SC", '
              '"Noto Sans CJK SC", sans-serif')


def stylesheet():
    """返回整个应用的 QSS 样式表。"""
    return f"""
* {{
    font-family: {FONT_STACK};
    outline: none;
}}

QWidget {{
    color: {TEXT};
    font-size: 13px;
}}

QMainWindow, #RootWidget {{
    background: {BG_PAGE};
}}

/* ---------------------------------------------------------- 顶栏 */
#HeaderBar {{
    background: {BG_PANEL};
    border-bottom: 1px solid {BORDER};
}}
#AppTitle {{
    font-size: 17px;
    font-weight: 700;
    color: {TEXT};
}}
#AppSubtitle {{
    font-size: 12px;
    color: {TEXT_SUB};
}}
#HeaderBadge {{
    background: {PRIMARY_LIGHT};
    color: {PRIMARY};
    border: 1px solid #DDE3FB;
    border-radius: 11px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}}

/* ---------------------------------------------------------- 侧栏 */
#SidePanel {{
    background: {BG_SIDEBAR};
    border-right: 1px solid {BORDER};
}}
#SideTitle {{
    font-size: 12px;
    font-weight: 700;
    color: {TEXT_MUTED};
    letter-spacing: 1px;
}}
#SideDivider {{
    background: {BORDER};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

/* ---------------------------------------------------------- 卡片 */
#Card {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
}}
#CardTitle {{
    font-size: 13px;
    font-weight: 700;
    color: {TEXT};
}}
#CardHint {{
    font-size: 11px;
    color: {TEXT_MUTED};
}}
#StatLabel {{
    font-size: 11px;
    color: {TEXT_SUB};
    font-weight: 500;
}}
#StatValue {{
    font-size: 22px;
    font-weight: 700;
    color: {TEXT};
}}
#StatValueAccent {{
    font-size: 22px;
    font-weight: 700;
    color: {PRIMARY};
}}
#StatUnit {{
    font-size: 11px;
    color: {TEXT_MUTED};
    font-weight: 500;
}}

/* ---------------------------------------------------------- 画布 */
#Canvas {{
    background: {BG_SUBTLE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
}}
#CanvasHint {{
    font-size: 12px;
    color: {TEXT_MUTED};
}}

/* ---------------------------------------------------------- 按钮 */
QPushButton {{
    background: {BG_PANEL};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM};
    padding: 7px 12px;
    font-size: 13px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: {BG_SUBTLE};
    border-color: {TEXT_MUTED};
}}
QPushButton:pressed {{
    background: #F3F4F6;
}}
QPushButton:disabled {{
    color: {TEXT_MUTED};
    background: #F9FAFB;
    border-color: {BORDER};
}}

/* 工具按钮：图标 + 文字，横向排列 */
QPushButton#ToolButton {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    padding: 9px 10px;
    font-size: 13px;
    text-align: left;
}}
QPushButton#ToolButton:hover {{
    background: {PRIMARY_LIGHT};
    border-color: #C7D0F8;
    color: {PRIMARY};
}}
QPushButton#ToolButton:disabled {{
    background: #FAFAFB;
    color: {TEXT_MUTED};
    border-color: {BORDER};
}}

/* 主按钮 */
QPushButton#PrimaryButton {{
    background: {PRIMARY};
    color: #FFFFFF;
    border: 1px solid {PRIMARY};
    border-radius: {RADIUS_SM};
    padding: 9px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#PrimaryButton:hover {{
    background: {PRIMARY_HOVER};
    border-color: {PRIMARY_HOVER};
}}
QPushButton#PrimaryButton:pressed {{
    background: #3730A3;
}}
QPushButton#PrimaryButton:disabled {{
    background: #C7C9F5;
    border-color: #C7C9F5;
    color: #FFFFFF;
}}

/* 强调按钮 */
QPushButton#AccentButton {{
    background: {ACCENT};
    color: #FFFFFF;
    border: 1px solid {ACCENT};
    border-radius: {RADIUS_SM};
    padding: 9px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#AccentButton:hover {{
    background: #EA580C;
    border-color: #EA580C;
}}

/* 危险按钮 */
QPushButton#DangerButton {{
    background: {BG_PANEL};
    color: {DANGER};
    border: 1px solid #F3C1C1;
    border-radius: {RADIUS_SM};
    padding: 9px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#DangerButton:hover {{
    background: #FEF2F2;
    border-color: {DANGER};
}}

/* ---------------------------------------------------------- 输入框 */
QLineEdit {{
    background: {BG_SUBTLE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    padding: 6px 10px;
    font-size: 12px;
    color: {TEXT};
}}
QLineEdit:focus {{
    border-color: {PRIMARY};
    background: #FFFFFF;
}}
QLineEdit:disabled {{
    color: {TEXT_MUTED};
}}

/* ---------------------------------------------------------- 下拉框 */
QComboBox {{
    background: {BG_PANEL};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM};
    padding: 6px 10px;
    font-size: 13px;
    color: {TEXT};
    min-height: 18px;
}}
QComboBox:hover {{
    border-color: {PRIMARY};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_SUB};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    selection-background-color: {PRIMARY_LIGHT};
    selection-color: {PRIMARY};
    outline: none;
}}

/* ---------------------------------------------------------- 滑块 */
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {PRIMARY};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #FFFFFF;
    border: 2px solid {PRIMARY};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    background: {PRIMARY_LIGHT};
}}

/* ---------------------------------------------------------- 表格 */
QTableWidget {{
    background: {BG_PANEL};
    border: none;
    gridline-color: #F0F1F3;
    font-size: 12px;
}}
QTableWidget::item {{
    padding: 4px 6px;
    border-bottom: 1px solid #F0F1F3;
}}
QTableWidget::item:selected {{
    background: {PRIMARY_LIGHT};
    color: {TEXT};
}}
QHeaderView::section {{
    background: {BG_SUBTLE};
    color: {TEXT_SUB};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px 6px;
    font-size: 11px;
    font-weight: 700;
}}
QTableCornerButton::section {{
    background: {BG_SUBTLE};
    border: none;
}}

/* ---------------------------------------------------------- 滚动条 */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #D1D5DB;
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {TEXT_MUTED};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #D1D5DB;
    border-radius: 5px;
    min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
    width: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

/* ---------------------------------------------------------- 进度条 */
QProgressBar {{
    background: {BORDER};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: {PRIMARY};
    border-radius: 3px;
}}

/* ---------------------------------------------------------- 状态栏 */
QStatusBar {{
    background: {BG_PANEL};
    border-top: 1px solid {BORDER};
    color: {TEXT_SUB};
}}
QStatusBar::item {{
    border: none;
}}

/* ---------------------------------------------------------- 其他 */
QSplitter::handle {{
    background: {BORDER};
}}
QToolTip {{
    background: #1F2937;
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 5px 8px;
    font-size: 12px;
}}
"""
