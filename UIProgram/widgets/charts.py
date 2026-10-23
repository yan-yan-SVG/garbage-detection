# -*- coding: utf-8 -*-
"""
图表组件
------------------------------------------------
全部使用 QPainter 自绘，不引入 matplotlib 作为 GUI 依赖：

- ClassDonutChart  各类别目标数量占比环形图
- TrainingCurveChart  训练 mAP / Precision / Recall 曲线
- BarMeter        置信度分布条形图

好处：启动快、体积小、样式与主题完全统一。
"""

import csv
import os

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QSizePolicy, QWidget


def _hex(c):
    return QColor(c)


class ClassDonutChart(QWidget):
    """各类别检测数量占比环形图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = []          # [(label, count, color)]
        self._total = 0
        self.setMinimumHeight(112)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_data(self, counts, class_names_zh, class_colors):
        """counts: {class_id: 数量}"""
        self._data = []
        total = 0
        for cid in sorted(counts.keys()):
            n = counts[cid]
            if n <= 0:
                continue
            total += n
            self._data.append((class_names_zh[cid], n, class_colors[cid]))
        self._total = total
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        if not self._data:
            self._paint_empty(p, w, h)
            return

        # 环形尺寸：控制在 96px 以内，给右侧图例留出足够空间
        size = max(64, min(h - 10, 96))
        thickness = max(11, int(size * 0.19))
        cx = size / 2 + 6
        cy = h / 2

        rect = QRectF(cx - size / 2, cy - size / 2, size, size)
        inner = rect.adjusted(thickness, thickness, -thickness, -thickness)

        start = 90 * 16
        for _label, count, color in self._data:
            span = int(-360 * 16 * count / self._total)
            p.setPen(QPen(_hex(color), thickness, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(rect, start, span)
            start += span

        # 中心文案
        p.setPen(QPen(QColor('#111827')))
        f = QFont()
        f.setPointSize(17)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(inner.left(), cy - 20, inner.width(), 24),
                   Qt.AlignCenter, str(self._total))
        f2 = QFont()
        f2.setPointSize(8)
        f2.setBold(False)
        p.setFont(f2)
        p.setPen(QPen(QColor('#9CA3AF')))
        p.drawText(QRectF(inner.left(), cy + 3, inner.width(), 16),
                   Qt.AlignCenter, '目标总数')

        # 右侧图例
        legend_x = cx + size / 2 + 16
        legend_w = max(50, w - legend_x - 4)
        lh = min(23, max(17, (h - 6) / max(1, len(self._data))))
        ly = (h - lh * len(self._data)) / 2

        f3 = QFont()
        f3.setPointSize(9)
        for label, count, color in self._data:
            p.setPen(Qt.NoPen)
            p.setBrush(_hex(color))
            p.drawRoundedRect(QRectF(legend_x, ly + lh / 2 - 4.5, 9, 9), 2.5, 2.5)

            p.setFont(f3)
            p.setPen(QPen(QColor('#374151')))
            p.drawText(QRectF(legend_x + 15, ly, legend_w - 34, lh),
                       Qt.AlignVCenter | Qt.AlignLeft, label)

            fb = QFont()
            fb.setPointSize(9)
            fb.setBold(True)
            p.setFont(fb)
            p.setPen(QPen(QColor('#111827')))
            p.drawText(QRectF(w - 26, ly, 22, lh),
                       Qt.AlignVCenter | Qt.AlignRight, str(count))
            ly += lh

    def _paint_empty(self, p, w, h):
        size = max(64, min(h - 10, 96))
        cx = size / 2 + 6
        cy = h / 2
        rect = QRectF(cx - size / 2, cy - size / 2, size, size)
        thickness = max(11, int(size * 0.19))
        p.setPen(QPen(QColor('#E5E7EB'), thickness))
        p.drawArc(rect, 0, 360 * 16)

        f = QFont()
        f.setPointSize(13)
        p.setFont(f)
        p.setPen(QPen(QColor('#9CA3AF')))
        p.drawText(QRectF(cx - size / 2, cy - 9, size, 18),
                   Qt.AlignCenter, '0')
        f.setPointSize(8)
        p.setFont(f)
        p.drawText(QRectF(cx - size / 2, cy + 9, size, 16),
                   Qt.AlignCenter, '暂无数据')


class TrainingCurveChart(QWidget):
    """训练过程 mAP / Precision / Recall 曲线。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._series = []        # [(name, color, [(x,y),...])]
        self._xlabel = 'epoch'
        self.setMinimumHeight(128)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def load_from_csv(self, csv_path):
        """从 ultralytics 生成的 results.csv 读取训练曲线。"""
        if not os.path.exists(csv_path):
            self._series = []
            self.update()
            return False

        with open(csv_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            self._series = []
            self.update()
            return False

        def col(name):
            for k in rows[0]:
                if k.strip() == name:
                    return k
            return None

        specs = [
            ('mAP@0.5', '#4F46E5', col('metrics/mAP50(B)')),
            ('mAP@0.5:0.95', '#F97316', col('metrics/mAP50-95(B)')),
            ('Precision', '#16A34A', col('metrics/precision(B)')),
            ('Recall', '#0EA5E9', col('metrics/recall(B)')),
        ]

        self._series = []
        for name, color, key in specs:
            if not key:
                continue
            pts = []
            for i, r in enumerate(rows, start=1):
                try:
                    pts.append((i, float(r[key])))
                except (TypeError, ValueError):
                    continue
            if pts:
                self._series.append((name, color, pts))

        self._xlabel = 'epoch'
        self.update()
        return bool(self._series)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        left, right, top, bottom = 52, 12, 26, 26
        plot_w = max(10, w - left - right)
        plot_h = max(10, h - top - bottom)

        if not self._series:
            p.setPen(QPen(QColor('#9CA3AF')))
            f = QFont()
            f.setPointSize(11)
            p.setFont(f)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter,
                       '暂无训练曲线数据')
            return
        max_epoch = max(len(pts) for _n, _c, pts in self._series)
        y_max = 1.0

        # 网格与 Y 轴刻度
        p.setFont(QFont())
        f = QFont()
        f.setPointSize(9)
        p.setFont(f)
        for i in range(5):
            v = y_max * i / 4
            y = top + plot_h - plot_h * (v / y_max)
            p.setPen(QPen(QColor('#F0F1F3'), 1))
            p.drawLine(QPointF(left, y), QPointF(left + plot_w, y))
            p.setPen(QPen(QColor('#9CA3AF')))
            p.drawText(QRectF(0, y - 8, left - 6, 16),
                       Qt.AlignRight | Qt.AlignVCenter, '{:.2f}'.format(v))

        # X 轴刻度。最后一个刻度靠右对齐，避免与轴标题重叠。
        p.setPen(QPen(QColor('#9CA3AF')))
        fm = QFontMetrics(f)
        label_w = max(24, fm.horizontalAdvance('000') + 6)
        for frac in (0, 0.25, 0.5, 0.75, 1.0):
            x = left + plot_w * frac
            epoch = int(round(max_epoch * frac))
            if frac == 1.0:
                # 末位刻度右对齐到绘图区右边界
                p.drawText(QRectF(x - label_w, top + plot_h + 4, label_w, 14),
                           Qt.AlignRight | Qt.AlignVCenter, str(epoch))
            else:
                p.drawText(QRectF(x - label_w / 2, top + plot_h + 4,
                                   label_w, 14),
                           Qt.AlignCenter, str(epoch))

        # 轴标题放在左侧下方，避开刻度数字
        p.setPen(QPen(QColor('#B6BAC1')))
        p.drawText(QRectF(0, top + plot_h + 4, left - 14, 14),
                   Qt.AlignLeft | Qt.AlignVCenter, self._xlabel)

        # 曲线
        for name, color, pts in self._series:
            path = QPainterPath()
            for i, (x, y) in enumerate(pts):
                px = left + plot_w * (i / max(1, max_epoch - 1))
                py = top + plot_h - plot_h * (y / y_max)
                if i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            p.setPen(QPen(_hex(color), 2))
            p.drawPath(path)

        # 图例
        lx = left + 4
        ly = 6
        for name, color, _pts in self._series:
            p.setPen(Qt.NoPen)
            p.setBrush(_hex(color))
            p.drawRoundedRect(QRectF(lx, ly + 3, 9, 9), 2, 2)
            p.setPen(QPen(QColor('#6B7280')))
            p.drawText(QRectF(lx + 14, ly - 1, 130, 16),
                       Qt.AlignVCenter | Qt.AlignLeft, name)
            lx += 14 + QFontMetrics(f).horizontalAdvance(name) + 16


class ConfidenceHistogram(QWidget):
    """置信度分布直方图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values = []
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_values(self, values):
        self._values = list(values)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        if not self._values:
            p.setPen(QPen(QColor('#9CA3AF')))
            f = QFont()
            f.setPointSize(10)
            p.setFont(f)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, '暂无置信度数据')
            return

        bins = 10
        counts = [0] * bins
        for v in self._values:
            idx = min(bins - 1, int(v * bins))
            counts[idx] += 1
        peak = max(counts) or 1

        left, bottom = 6, 20
        plot_w = w - left * 2
        plot_h = h - bottom - 8
        bw = plot_w / bins

        for i, c in enumerate(counts):
            x = left + bw * i
            bh = plot_h * (c / peak)
            # 颜色随置信度升高由浅到深
            ratio = i / (bins - 1)
            color = QColor(int(199 + ratio * 30), int(210 - ratio * 60),
                           int(254 - ratio * 120))
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(x + 2, 8 + plot_h - bh, bw - 4, bh), 3, 3)

        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        p.setPen(QPen(QColor('#9CA3AF')))
        for frac, label in ((0.0, '0.0'), (0.5, '0.5'), (1.0, '1.0')):
            x = left + plot_w * frac
            p.drawText(QRectF(x - 14, h - 16, 28, 14),
                       Qt.AlignCenter, label)
