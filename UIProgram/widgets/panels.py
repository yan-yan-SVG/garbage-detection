# -*- coding: utf-8 -*-
"""
自定义界面控件
------------------------------------------------
- StatTile     指标卡片（数值 + 标签 + 可选副文本）
- ImageCanvas  检测画布（自适应缩放、点击目标联动、空状态插画）
- ResultTable  检测结果表格（分类着色、排序、置信度进度条）
- SectionTitle 分区标题
"""

import os

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (QColor, QFont, QImage, QPainter, QPen, QPixmap)
from PyQt5.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView,
                             QLabel, QSizePolicy, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

import Config


class StatTile(QFrame):
    """指标卡片。"""

    def __init__(self, title, value='0', unit='', accent=False,
                 parent=None):
        super().__init__(parent)
        self.setObjectName('Card')
        self.setMinimumHeight(70)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(2)

        self._title = QLabel(title)
        self._title.setObjectName('StatLabel')

        row = QHBoxLayout()
        row.setSpacing(4)
        row.setContentsMargins(0, 0, 0, 0)
        self._value = QLabel(str(value))
        self._value.setObjectName('StatValueAccent' if accent else 'StatValue')
        self._unit = QLabel(unit)
        self._unit.setObjectName('StatUnit')
        row.addWidget(self._value)
        row.addWidget(self._unit)
        row.addStretch(1)

        self._sub = QLabel('')
        self._sub.setObjectName('CardHint')

        lay.addWidget(self._title)
        lay.addLayout(row)
        lay.addWidget(self._sub)

    def set_value(self, value, unit=None, sub=None):
        self._value.setText(str(value))
        if unit is not None:
            self._unit.setText(unit)
        if sub is not None:
            self._sub.setText(sub)


class SectionTitle(QWidget):
    """带副标题的分区标题。"""

    def __init__(self, title, hint='', parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        t = QLabel(title)
        t.setObjectName('CardTitle')
        lay.addWidget(t)
        if hint:
            h = QLabel(hint)
            h.setObjectName('CardHint')
            lay.addWidget(h)


class ImageCanvas(QFrame):
    """
    检测结果画布。

    - 自适应等比缩放显示检测图
    - 未加载时显示空状态插画 + 引导文案
    - 点击某个检测框时发出 target_clicked 信号，与右侧列表联动
    """

    target_clicked = pyqtSignal(int)   # 目标索引

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('Canvas')
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._pixmap = None
        self._records = []
        self._highlight = -1
        self._empty_pixmap = None
        self._loading_empty()

    def _loading_empty(self):
        path = Config.EMPTY_STATE_PATH
        if os.path.exists(path):
            pm = QPixmap(path)
            if not pm.isNull():
                self._empty_pixmap = pm.scaledToWidth(240, Qt.SmoothTransformation)

    def set_image(self, pixmap, records=None, highlight=-1):
        self._pixmap = pixmap
        self._records = records or []
        self._highlight = highlight
        self.update()

    def resizeEvent(self, event):
        """尺寸变化时重绘，保证图片始终按当前画布尺寸自适应。"""
        super().resizeEvent(event)
        self.update()

    def clear(self):
        self._pixmap = None
        self._records = []
        self._highlight = -1
        self.update()

    def set_highlight(self, idx):
        if idx != self._highlight:
            self._highlight = idx
            self.update()

    def mousePressEvent(self, event):
        if self._pixmap is None or not self._records:
            return
        pos = self._target_rect()
        if pos is None:
            return
        rect, scale, offset = pos
        x = (event.pos().x() - offset.x()) / scale
        y = (event.pos().y() - offset.y()) / scale
        for i, r in enumerate(self._records):
            if r.xmin <= x <= r.xmax and r.ymin <= y <= r.ymax:
                self.target_clicked.emit(i)
                return

    def _target_rect(self):
        """返回 (显示区域矩形, 缩放比, 偏移)。"""
        if self._pixmap is None:
            return None
        img_w = self._pixmap.width()
        img_h = self._pixmap.height()
        if img_w <= 0 or img_h <= 0:
            return None
        area = self.rect().adjusted(8, 8, -8, -8)
        scale = min(area.width() / img_w, area.height() / img_h)
        dw, dh = int(img_w * scale), int(img_h * scale)
        ox = area.x() + (area.width() - dw) // 2
        oy = area.y() + (area.height() - dh) // 2
        return QRectF(ox, oy, dw, dh), scale, QPointF(ox, oy)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        if self._pixmap is None:
            self._paint_empty(p)
            return

        info = self._target_rect()
        if info is None:
            return
        rect, _scale, _off = info
        p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        # 高亮选中的目标框
        if 0 <= self._highlight < len(self._records):
            r = self._records[self._highlight]
            s = rect.width() / max(1, self._pixmap.width())
            color = QColor(Config.CLASS_COLORS[r.class_id]) \
                if 0 <= r.class_id < len(Config.CLASS_COLORS) \
                else QColor('#4F46E5')
            hi = QRectF(rect.x() + r.xmin * s, rect.y() + r.ymin * s,
                        (r.xmax - r.xmin) * s, (r.ymax - r.ymin) * s)
            p.setPen(QPen(color, 3))
            p.setBrush(Qt.NoBrush)
            p.drawRect(hi)
            # 角标
            p.setBrush(color)
            p.setPen(Qt.NoPen)
            tag = str(self._highlight + 1)
            fm = QFont()
            fm.setPointSize(9)
            fm.setBold(True)
            p.setFont(fm)
            tw = p.fontMetrics().horizontalAdvance(tag) + 8
            p.drawRoundedRect(QRectF(hi.left() - tw, hi.top() - 18, tw, 18), 4, 4)
            p.setPen(QPen(QColor('#FFFFFF')))
            p.drawText(QRectF(hi.left() - tw, hi.top() - 18, tw, 18),
                       Qt.AlignCenter, tag)

    def _paint_empty(self, p):
        area = self.rect()
        text_y = area.center().y()
        if self._empty_pixmap is not None:
            pm = self._empty_pixmap
            # 给下方两行提示文字预留空间，避免插画压住文字
            reserve = 52
            img_h = min(pm.height(), max(60, area.height() - reserve))
            img_w = int(img_h * pm.width() / max(1, pm.height()))
            x = area.center().x() - img_w // 2
            y = area.center().y() - img_h // 2 - reserve // 3
            p.drawPixmap(QRectF(x, y, img_w, img_h), pm,
                         QRectF(pm.rect()))
            text_y = y + img_h + 8
        f = QFont()
        f.setPointSize(11)
        p.setFont(f)
        p.setPen(QPen(QColor('#9CA3AF')))
        p.drawText(QRectF(0, text_y, area.width(), 20),
                   Qt.AlignCenter, '导入图片 / 视频 / 摄像头以开始检测')
        f.setPointSize(9)
        p.setFont(f)
        p.setPen(QPen(QColor('#C4C8CE')))
        p.drawText(QRectF(0, text_y + 21, area.width(), 18),
                   Qt.AlignCenter, '支持 JPG / PNG / MP4 / AVI，可实时调用本地摄像头')


class ResultTable(QTableWidget):
    """检测结果明细表。"""

    def __init__(self, parent=None):
        super().__init__(0, 5, parent)
        self.setHorizontalHeaderLabels(['#', '类别', '置信度', '坐标 (x1,y1,x2,y2)', '耗时'])
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(32)
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.Fixed)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.Fixed)
        self.setColumnWidth(0, 40)
        self.setColumnWidth(1, 100)
        self.setColumnWidth(2, 90)
        self.setColumnWidth(4, 76)
        self.setMinimumHeight(180)

    def fill(self, records):
        """用检测记录填充表格。"""
        self.setRowCount(0)
        for r in records:
            row = self.rowCount()
            self.insertRow(row)

            idx = QTableWidgetItem(str(r.index))
            idx.setTextAlignment(Qt.AlignCenter)
            self.setItem(row, 0, idx)

            # 类别：前置色块 + 中文名
            name_item = QTableWidgetItem(r.class_name_zh)
            name_item.setTextAlignment(Qt.AlignCenter)
            color = QColor(Config.CLASS_COLORS[r.class_id]) \
                if 0 <= r.class_id < len(Config.CLASS_COLORS) \
                else QColor('#4F46E5')
            name_item.setForeground(QColor('#111827'))
            name_item.setData(Qt.UserRole, r.index - 1)
            self.setItem(row, 1, name_item)

            conf_item = QTableWidgetItem('{:.1f}%'.format(r.confidence * 100))
            conf_item.setTextAlignment(Qt.AlignCenter)
            if r.confidence >= 0.75:
                conf_item.setForeground(QColor('#16A34A'))
            elif r.confidence >= 0.5:
                conf_item.setForeground(QColor('#D97706'))
            else:
                conf_item.setForeground(QColor('#DC2626'))
            self.setItem(row, 2, conf_item)

            box_item = QTableWidgetItem(
                '{}, {}, {}, {}'.format(r.xmin, r.ymin, r.xmax, r.ymax))
            box_item.setTextAlignment(Qt.AlignCenter)
            self.setItem(row, 3, box_item)

            ms_item = QTableWidgetItem('{:.1f}'.format(r.inference_ms))
            ms_item.setTextAlignment(Qt.AlignCenter)
            self.setItem(row, 4, ms_item)

            # 整行悬浮色块（类别色作为左侧标记）
            for c in range(5):
                item = self.item(row, c)
                if item is not None:
                    item.setBackground(QColor(255, 255, 255, 0))
            name_item.setData(Qt.UserRole + 1, color.name())
        self.setVisible(True)

    def clear_rows(self):
        self.setRowCount(0)


def cv_to_qpixmap(cvimg):
    """OpenCV BGR 图 -> QPixmap。"""
    if cvimg is None:
        return QPixmap()
    h, w = cvimg.shape[:2]
    if cvimg.ndim == 2:
        cvimg = cv2_cvt_gray(cvimg)
        h, w, ch = cvimg.shape
    else:
        ch = cvimg.shape[2]
    rgb = cvimg[:, :, ::-1].copy() if ch == 3 else cvimg
    img = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(img)


def cv2_cvt_gray(gray):
    import cv2
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
