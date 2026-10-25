# -*- coding: utf-8 -*-
"""
标注画布
------------------------------------------------
半自动标注工具的核心控件：在图片上绘制 / 编辑检测框。

交互设计（面向「快速人工校正」这个场景）：
- 单击框内      选中该框
- 拖动框内      移动
- 拖动角点手柄  缩放
- 空白处拖拽    新建框（需先在右侧选定类别）
- 滚轮          缩放视图 / Ctrl+滚轮 平移
- Delete        删除选中框
- 1~4           把选中框改判为第 N 类

坐标系：所有编辑操作都在**原图像素坐标**下进行，
显示时再按缩放比例映射到控件坐标，避免精度损失。
"""

import os

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (QColor, QFont, QFontMetrics, QImage, QPainter, QPen,
                         QPixmap)
from PyQt5.QtWidgets import QSizePolicy, QWidget

import Config

HANDLE = 7          # 角点手柄边长（屏幕像素）
HIT_SLOP = 4        # 点击判定容差


class Box:
    """一个标注框（坐标为原图像素坐标）。"""

    __slots__ = ('cls', 'x1', 'y1', 'x2', 'y2', 'conf', 'auto')

    def __init__(self, cls, x1, y1, x2, y2, conf=1.0, auto=False):
        self.cls = int(cls)
        self.x1, self.y1 = float(x1), float(y1)
        self.x2, self.y2 = float(x2), float(y2)
        self.conf = float(conf)
        self.auto = auto        # 是否由模型预标注（未经人工确认）

    def copy(self):
        return Box(self.cls, self.x1, self.y1, self.x2, self.y2,
                   self.conf, self.auto)

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    def to_yolo(self, img_w, img_h):
        """
        转换为 YOLO 标注格式：(cls, cx, cy, w, h)，全部归一化到 0~1。

        必须传入原图尺寸 —— 归一化的分母是图像宽高，
        少了这一步写出的就是像素坐标，训练会完全失效。

        结果统一钳制到 [0, 1]：写入时的小数截断可能让边界坐标出现
        -1e-7 这类亚像素越界，YOLO 格式要求严格落在 0~1。
        """
        if img_w <= 0 or img_h <= 0:
            raise ValueError('图像尺寸无效: {}x{}'.format(img_w, img_h))

        def _clip(v):
            return min(1.0, max(0.0, v))

        cx = _clip((self.x1 + self.x2) / 2.0 / img_w)
        cy = _clip((self.y1 + self.y2) / 2.0 / img_h)
        w = _clip(self.w / img_w)
        h = _clip(self.h / img_h)
        return (self.cls, cx, cy, w, h)


class AnnotationCanvas(QWidget):
    """支持交互编辑的标注画布。"""

    box_selected = pyqtSignal(int)     # 选中框索引（-1 表示无）
    box_changed = pyqtSignal()          # 任何修改
    box_created = pyqtSignal()          # 新建了框
    box_deleted = pyqtSignal()          # 删除了框

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('Canvas')
        self.setMinimumSize(560, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

        self._pixmap = None
        self._img_size = (0, 0)
        self._boxes = []
        self._selected = -1
        self._pending_cls = 0        # 新建框时使用的类别
        self._threshold = 0.25       # 低置信度高亮阈值
        self._mode = 'select'        # select | new

        # 拖拽状态
        self._drag_mode = None       # move | resize | create
        self._drag_corner = None
        self._drag_start = QPointF()
        self._drag_origin = None
        self._offset = QPointF()
        self._scale = 1.0
        self._pan = QPointF(0, 0)

    # ------------------------------------------------------------ 数据
    def set_image(self, path, boxes=None):
        self._pixmap = None
        self._img_size = (0, 0)
        if path and os.path.exists(path):
            pm = QPixmap(path)
            if not pm.isNull():
                self._pixmap = pm
                self._img_size = (pm.width(), pm.height())
        self._boxes = boxes if boxes is not None else []
        self._selected = -1
        self._scale = 1.0
        self._pan = QPointF(0, 0)
        self.update()

    def set_boxes(self, boxes):
        self._boxes = boxes
        self._selected = -1
        self.update()

    @property
    def boxes(self):
        return self._boxes

    def set_selected(self, idx):
        if idx != self._selected:
            self._selected = idx
            self.update()
            self.box_selected.emit(idx)

    def set_pending_class(self, cls):
        """设定新建框时使用的类别（不影响已有框）。"""
        self._pending_cls = int(cls)
        self.update()

    def set_threshold(self, value):
        self._threshold = float(value)
        self.update()

    @property
    def mode(self):
        return self._mode

    @property
    def pending_class(self):
        return self._pending_cls

    def set_mode(self, mode):
        self._mode = mode
        self.update()

    def add_box(self, box):
        self._boxes.append(box)
        self.set_selected(len(self._boxes) - 1)
        self.box_created.emit()
        self.box_changed.emit()

    def delete_selected(self):
        if 0 <= self._selected < len(self._boxes):
            del self._boxes[self._selected]
            self._selected = -1
            self.box_deleted.emit()
            self.box_changed.emit()
            self.update()

    def set_selected_class(self, cls):
        if 0 <= self._selected < len(self._boxes):
            self._boxes[self._selected].cls = int(cls)
            self._boxes[self._selected].auto = False
            self.box_changed.emit()
            self.update()

    def mark_selected_reviewed(self):
        if 0 <= self._selected < len(self._boxes):
            self._boxes[self._selected].auto = False
            self.box_changed.emit()
            self.update()

    # ------------------------------------------------------------ 坐标映射
    def _fit_rect(self):
        """图片在控件中的显示区域（保持比例，居中）。"""
        if self._pixmap is None:
            return QRectF()
        area = self.rect().adjusted(6, 6, -6, -6)
        iw, ih = self._img_size
        if iw <= 0 or ih <= 0:
            return QRectF()
        s = min(area.width() / iw, area.height() / ih) * self._scale
        w, h = iw * s, ih * s
        x = area.x() + (area.width() - w) / 2 + self._pan.x()
        y = area.y() + (area.height() - h) / 2 + self._pan.y()
        return QRectF(x, y, w, h)

    def _to_widget(self, x, y):
        r = self._fit_rect()
        iw, ih = self._img_size
        if iw <= 0:
            return QPointF()
        sx = r.width() / iw
        sy = r.height() / ih
        return QPointF(r.x() + x * sx, r.y() + y * sy)

    def _to_image(self, pt):
        r = self._fit_rect()
        iw, ih = self._img_size
        if iw <= 0:
            return 0.0, 0.0
        sx = iw / r.width() if r.width() else 1.0
        sy = ih / r.height() if r.height() else 1.0
        return (pt.x() - r.x()) * sx, (pt.y() - r.y()) * sy

    def _box_rect(self, box):
        p1 = self._to_widget(box.x1, box.y1)
        p2 = self._to_widget(box.x2, box.y2)
        return QRectF(p1, p2).normalized()

    def _handle_points(self, rect):
        return {
            'tl': rect.topLeft(), 'tr': rect.topRight(),
            'bl': rect.bottomLeft(), 'br': rect.bottomRight(),
        }

    def _hit_corner(self, pos, rect):
        for name, p in self._handle_points(rect).items():
            if (pos.x() - p.x()) ** 2 + (pos.y() - p.y()) ** 2 <= (HIT_SLOP * 2) ** 2:
                return name
        return None

    def _hit_box(self, pos):
        """返回命中的框索引（从上到下，即后画的优先）。"""
        for i in range(len(self._boxes) - 1, -1, -1):
            r = self._box_rect(self._boxes[i])
            if r.contains(pos):
                return i
        return -1

    # ------------------------------------------------------------ 事件
    def mousePressEvent(self, event):
        if self._pixmap is None:
            return
        self.setFocus()
        pos = event.pos()
        self._drag_start = QPointF(pos)

        # 已选框的角点优先
        if 0 <= self._selected < len(self._boxes):
            rect = self._box_rect(self._boxes[self._selected])
            corner = self._hit_corner(pos, rect)
            if corner:
                self._drag_mode = 'resize'
                self._drag_corner = corner
                self._drag_origin = self._boxes[self._selected].copy()
                return

        hit = self._hit_box(pos)
        if hit >= 0:
            self.set_selected(hit)
            # 点到已有框说明用户想编辑它，退回选择模式
            self._mode = 'select'
            self._drag_mode = 'move'
            self._drag_origin = self._boxes[hit].copy()
            ix, iy = self._to_image(QPointF(pos))
            self._offset = QPointF(ix - self._drag_origin.x1,
                                   iy - self._drag_origin.y1)
            return

        # 空白处：新建框
        if self._mode == 'new':
            self._drag_mode = 'create'
            self._drag_origin = None
            self._boxes.append(Box(self._pending_cls, 0, 0, 0, 0, 1.0, False))
            self.set_selected(len(self._boxes) - 1)
        else:
            self.set_selected(-1)

    def mouseMoveEvent(self, event):
        if self._drag_mode is None:
            return
        pos = event.pos()
        ix, iy = self._to_image(QPointF(pos))

        if self._drag_mode == 'move' and self._drag_origin:
            box = self._boxes[self._selected]
            dx = (ix - self._drag_origin.x1) - self._offset.x()
            dy = (iy - self._drag_origin.y1) - self._offset.y()
            box.x1 = self._drag_origin.x1 + dx
            box.y1 = self._drag_origin.y1 + dy
            box.x2 = self._drag_origin.x2 + dx
            box.y2 = self._drag_origin.y2 + dy
            self._clamp(box)
            self.update()

        elif self._drag_mode == 'resize' and self._drag_origin:
            box = self._boxes[self._selected]
            o = self._drag_origin
            if self._drag_corner in ('tl', 'bl'):
                box.x1 = ix
            else:
                box.x2 = ix
            if self._drag_corner in ('tl', 'tr'):
                box.y1 = iy
            else:
                box.y2 = iy
            self._normalize(box)
            self.update()

        elif self._drag_mode == 'create':
            box = self._boxes[self._selected]
            sx, sy = self._to_image(self._drag_start)
            box.x1, box.y1 = min(sx, ix), min(sy, iy)
            box.x2, box.y2 = max(sx, ix), max(sy, iy)
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_mode == 'create' and self._selected >= 0:
            box = self._boxes[self._selected]
            if box.w < 4 or box.h < 4:
                # 误点击，撤销
                del self._boxes[self._selected]
                self._selected = -1
            else:
                self._clamp(box)
                self.box_created.emit()
                self.box_changed.emit()
        elif self._drag_mode in ('move', 'resize'):
            self.box_changed.emit()
        self._drag_mode = None
        self._drag_corner = None
        self._drag_origin = None

    def wheelEvent(self, event):
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.ControlModifier:
            # Ctrl+滚轮平移
            self._pan += QPointF(-delta * 0.5, 0)
        else:
            factor = 1.12 if delta > 0 else 1 / 1.12
            self._scale = max(0.1, min(10.0, self._scale * factor))
        self.update()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif key >= Qt.Key_1 and key <= Qt.Key_4:
            self.set_selected_class(key - Qt.Key_1)
        elif key == Qt.Key_Space:
            self.mark_selected_reviewed()
        elif key == Qt.Key_Escape:
            self._mode = 'select'
            self.update()
        else:
            super().keyPressEvent(event)

    def _clamp(self, box):
        iw, ih = self._img_size
        box.x1 = max(0.0, min(iw, box.x1))
        box.x2 = max(0.0, min(iw, box.x2))
        box.y1 = max(0.0, min(ih, box.y1))
        box.y2 = max(0.0, min(ih, box.y2))

    @staticmethod
    def _normalize(box):
        if box.x2 < box.x1:
            box.x1, box.x2 = box.x2, box.x1
        if box.y2 < box.y1:
            box.y1, box.y2 = box.y2, box.y1

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        area = self.rect().adjusted(6, 6, -6, -6)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#FAFAFB'))
        p.drawRoundedRect(area, 10, 10)

        if self._pixmap is None:
            f = QFont()
            f.setPointSize(11)
            p.setFont(f)
            p.setPen(QPen(QColor('#9CA3AF')))
            p.drawText(area, Qt.AlignCenter, '选择一张图片开始标注')
            return

        rect = self._fit_rect()
        p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        f = QFont()
        f.setPointSize(9)
        p.setFont(f)

        for i, box in enumerate(self._boxes):
            r = self._box_rect(box)
            color = QColor(Config.CLASS_COLORS[box.cls]
                           if 0 <= box.cls < len(Config.CLASS_COLORS)
                           else '#4F46E5')
            selected = (i == self._selected)

            # 低置信度 / 未确认的框用虚线提示需要复核
            if box.auto and box.conf < self._threshold:
                pen = QPen(color, 2, Qt.DashLine)
            else:
                pen = QPen(color, 3 if selected else 2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)

            # 类别标签
            name = Config.CLASS_NAMES_ZH[box.cls] \
                if 0 <= box.cls < len(Config.CLASS_NAMES_ZH) else str(box.cls)
            label = name
            if box.auto:
                label += '  {:.0%}'.format(box.conf)
            fm = QFontMetrics(f)
            tw = fm.horizontalAdvance(label) + 10
            th = fm.height() + 4
            top = max(r.top() - th, area.top())
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(r.left(), top, tw, th), 3, 3)
            p.setPen(QPen(QColor('#FFFFFF')))
            p.drawText(QRectF(r.left(), top, tw, th),
                       Qt.AlignCenter, label)

            # 选中框的角点手柄
            if selected:
                p.setPen(QPen(QColor('#111827'), 1))
                p.setBrush(QColor('#FFFFFF'))
                for pt in self._handle_points(r).values():
                    p.drawRect(QRectF(pt.x() - HANDLE / 2, pt.y() - HANDLE / 2,
                                      HANDLE, HANDLE))
