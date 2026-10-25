# -*- coding: utf-8 -*-
"""
半自动标注工具
------------------------------------------------
用训练好的模型给新图片做**预标注**，人工只做校正，形成
「模型标注 → 人工校正 → 数据反哺模型」的闭环。

工作流：
1. 选择一个存放待标注图片的目录
2. 点「批量预标注」——模型跑一遍，框和类别自动填好
3. 人工复核：低置信度的框用虚线标出，优先看这些
   - 拖动 / 角点缩放修正框位置
   - 按 1~4 改判类别，Delete 删除误检
   - 空白处拖拽补上漏检的框
4. 「保存」导出标准 YOLO .txt 标签，可直接喂给 train.py

相比纯手工标注，人工工作量通常能降到 1/5 以下；
这个工具本身就是项目里「模型能力复用」的一个体现。
"""

import os
import sys

from PyQt5.QtCore import QThread, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                             QMainWindow, QMessageBox, QPushButton,
                             QSizePolicy, QSlider, QSplitter, QStatusBar,
                             QVBoxLayout, QWidget)

import Config
from UIProgram import icons
from UIProgram.core.detector import Detector
from UIProgram.tools.annotator_canvas import AnnotationCanvas, Box

IMAGE_EXTS = ('jpg', 'jpeg', 'png', 'bmp', 'webp')


class PreLabelWorker(QThread):
    """后台批量预标注。"""

    progress = pyqtSignal(int, int, str)     # done, total, name
    image_done = pyqtSignal(str, list)        # 图片路径, 框列表
    finished = pyqtSignal(int)                # 成功张数
    failed = pyqtSignal(str)

    def __init__(self, detector, files, conf, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.files = files
        self.conf = conf
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        import cv2
        import numpy as np

        ok = 0
        try:
            for i, path in enumerate(self.files, 1):
                if self._stop:
                    break
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is None:
                    self.progress.emit(i, len(self.files), os.path.basename(path))
                    continue
                result, _ = self.detector.detect(img, os.path.basename(path))
                boxes = [Box(r.class_id, r.xmin, r.ymin, r.xmax, r.ymax,
                             r.confidence, auto=True)
                         for r in result.records if r.confidence >= self.conf]
                self.image_done.emit(path, boxes)
                ok += 1
                self.progress.emit(i, len(self.files), os.path.basename(path))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
        self.finished.emit(ok)


class AnnotatorWindow(QMainWindow):
    """半自动标注工具主窗口。"""

    def __init__(self, detector=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('GarbageDetection · 半自动标注工具')
        self.setWindowIcon(icons.app_icon())
        self.resize(1360, 880)

        self.detector = detector
        self.files = []
        self.annots = {}          # path -> [Box]
        self.reviewed = set()     # 已人工确认的图片路径
        self.current = -1
        self.worker = None
        self._dirty = False

        self._build_ui()
        self._apply_style()
        self._connect()

    # ================================================================ UI
    def _build_ui(self):
        root = QWidget()
        root.setObjectName('RootWidget')
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        split.addWidget(self._build_left())
        split.addWidget(self._build_center())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([240, 800, 280])
        body.addWidget(split, 1)
        outer.addLayout(body, 1)

        self.status = QStatusBar()
        self.status_left = QLabel('就绪')
        self.status_right = QLabel('')
        self.status.addWidget(self.status_left)
        self.status.addPermanentWidget(self.status_right)
        outer.addWidget(self.status)

    def _build_header(self):
        header = QWidget()
        header.setObjectName('HeaderBar')
        header.setFixedHeight(62)

        lay = QHBoxLayout(header)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(10)

        logo = QLabel()
        if os.path.exists(Config.LOGO_PATH):
            logo.setPixmap(QPixmap(Config.LOGO_PATH).scaled(
                34, 34, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        lay.addWidget(logo)

        t = QLabel('半自动标注工具')
        t.setObjectName('AppTitle')
        s = QLabel('模型预标注 + 人工校正 · 导出 YOLO 标签')
        s.setObjectName('AppSubtitle')
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(t)
        col.addWidget(s)
        lay.addLayout(col)
        lay.addStretch(1)

        self.btn_open = QPushButton('选择图片目录')
        self.btn_open.setObjectName('PrimaryButton')
        lay.addWidget(self.btn_open)

        self.btn_pre = QPushButton('批量预标注')
        self.btn_pre.setObjectName('AccentButton')
        lay.addWidget(self.btn_pre)

        self.btn_save = QPushButton('保存标签')
        self.btn_save.setObjectName('PrimaryButton')
        self.btn_save.setEnabled(False)
        lay.addWidget(self.btn_save)

        return header

    def _build_left(self):
        panel = QWidget()
        panel.setObjectName('SidePanel')
        panel.setFixedWidth(240)

        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 12, 14)
        lay.setSpacing(8)

        head = QLabel('待标注图片')
        head.setObjectName('SideTitle')
        lay.addWidget(head)

        self.list = QListWidget()
        self.list.setSpacing(1)
        lay.addWidget(self.list, 1)

        info = QLabel('0 / 0 已复核')
        info.setObjectName('CardHint')
        self.info_label = info
        lay.addWidget(info)

        return panel

    def _build_center(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 12, 8, 12)
        lay.setSpacing(10)

        card = QFrame()
        card.setObjectName('Card')
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 12, 12)
        cl.setSpacing(8)

        bar = QHBoxLayout()
        self.btn_prev = QPushButton('← 上一张')
        self.btn_next = QPushButton('下一张 →')
        self.lbl_name = QLabel('未选择图片')
        self.lbl_name.setObjectName('CardTitle')
        self.lbl_mode = QLabel('选择模式')
        self.lbl_mode.setObjectName('CardHint')
        bar.addWidget(self.btn_prev)
        bar.addWidget(self.lbl_name)
        bar.addStretch(1)
        bar.addWidget(self.lbl_mode)
        bar.addWidget(self.btn_next)
        cl.addLayout(bar)

        self.canvas = AnnotationCanvas()
        cl.addWidget(self.canvas, 1)

        hint = QLabel('快捷键：1~4 改判类别 · Delete 删除 · 空格 确认当前框 · '
                      '滚轮缩放 · Ctrl+滚轮平移')
        hint.setObjectName('CardHint')
        cl.addWidget(hint)

        lay.addWidget(card, 1)
        return panel

    def _build_right(self):
        panel = QWidget()
        panel.setObjectName('SidePanel')
        panel.setFixedWidth(280)

        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 14, 14, 14)
        lay.setSpacing(12)

        # 类别选择
        cls_card = QFrame()
        cls_card.setObjectName('Card')
        cl = QVBoxLayout(cls_card)
        cl.setContentsMargins(14, 12, 14, 14)
        cl.setSpacing(8)
        title = QLabel('类别（1~4 快捷键）')
        title.setObjectName('CardTitle')
        cl.addWidget(title)

        self.class_buttons = []
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, meta in enumerate(Config.CLASSES):
            btn = QPushButton('{}  {}'.format(i + 1, meta['zh']))
            btn.setCheckable(True)
            btn.setStyleSheet(
                'QPushButton {{ text-align: left; padding: 8px 10px; '
                'border: 1px solid {0}; border-left: 4px solid {0}; '
                'border-radius: 6px; background: #FFFFFF; color: #374151; }}'
                'QPushButton:checked {{ background: #EEF2FF; color: {0}; '
                'font-weight: 600; }}'.format(meta['color']))
            btn.clicked.connect(lambda _c, k=i: self._on_pick_class(k))
            self.class_buttons.append(btn)
            grid.addWidget(btn, i, 0)
        cl.addLayout(grid)
        self.class_buttons[0].setChecked(True)
        lay.addWidget(cls_card)

        # 阈值
        th_card = QFrame()
        th_card.setObjectName('Card')
        tl = QVBoxLayout(th_card)
        tl.setContentsMargins(14, 12, 14, 14)
        tl.setSpacing(6)
        th_title = QLabel('预标注置信度阈值')
        th_title.setObjectName('CardTitle')
        tl.addWidget(th_title)
        self.th_slider = QSlider(Qt.Horizontal)
        self.th_slider.setRange(5, 95)
        self.th_slider.setValue(25)
        tl.addWidget(self.th_slider)
        self.th_label = QLabel('0.25')
        self.th_label.setObjectName('CardHint')
        tl.addWidget(self.th_label)
        lay.addWidget(th_card)

        # 框列表
        box_card = QFrame()
        box_card.setObjectName('Card')
        bl = QVBoxLayout(box_card)
        bl.setContentsMargins(14, 12, 14, 14)
        bl.setSpacing(8)
        b_title = QLabel('当前图片的框')
        b_title.setObjectName('CardTitle')
        bl.addWidget(b_title)
        self.box_list = QListWidget()
        self.box_list.setFont(QFont('Microsoft YaHei', 9))
        bl.addWidget(self.box_list, 1)
        lay.addWidget(box_card, 1)

        # 操作
        btn = QPushButton('删除选中的框')
        btn.setObjectName('DangerButton')
        btn.clicked.connect(self._on_delete_box)
        lay.addWidget(btn)

        btn2 = QPushButton('全部标为已复核')
        btn2.clicked.connect(self._on_mark_all)
        lay.addWidget(btn2)

        return panel

    def _apply_style(self):
        from UIProgram.theme import stylesheet
        self.setStyleSheet(stylesheet())

    def _connect(self):
        self.btn_open.clicked.connect(self._on_open)
        self.btn_pre.clicked.connect(self._on_prelabel)
        self.btn_save.clicked.connect(self._on_save)
        self.btn_prev.clicked.connect(lambda: self._goto(self.current - 1))
        self.btn_next.clicked.connect(lambda: self._goto(self.current + 1))
        self.list.currentRowChanged.connect(self._goto)
        self.canvas.box_selected.connect(self._on_box_selected)
        self.canvas.box_changed.connect(self._refresh_box_list)
        self.canvas.box_created.connect(self._refresh_box_list)
        self.canvas.box_deleted.connect(self._refresh_box_list)
        self.th_slider.valueChanged.connect(self._on_threshold)
        self.th_slider.valueChanged.connect(
            lambda v: self.th_label.setText('{:.2f}'.format(v / 100.0)))

    # ================================================================ 动作
    def _on_open(self):
        directory = QFileDialog.getExistingDirectory(
            self, '选择待标注图片目录',
            os.path.join(Config.BASE_DIR, 'datasets', 'GarbageSorting',
                         'images', 'test'))
        if not directory:
            return
        self.load_directory(directory)

    def load_directory(self, directory):
        self.files = sorted(
            os.path.join(directory, f) for f in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, f))
            and f.rsplit('.', 1)[-1].lower() in IMAGE_EXTS)
        if not self.files:
            QMessageBox.warning(self, '提示', '该目录下没有图片')
            return

        self.list.clear()
        for path in self.files:
            item = QListWidgetItem(os.path.basename(path))
            item.setToolTip(path)
            self.list.addItem(item)

        self.annots = {p: self.annots.get(p, []) for p in self.files}
        self.current = -1
        self._goto(0)
        self.status_left.setText(
            '载入 {} 张图片'.format(len(self.files)))
        self._update_info()

    def _on_prelabel(self):
        if not self.files:
            QMessageBox.information(self, '提示', '请先选择图片目录')
            return
        if self.detector is None:
            QMessageBox.warning(
                self, '模型未就绪',
                '检测模型尚未加载，无法预标注。\n请稍候或重新打开本工具。')
            return

        conf = self.th_slider.value() / 100.0
        self.btn_pre.setEnabled(False)
        self.btn_pre.setText('预标注中…')
        self.status_left.setText('正在预标注…')

        self.worker = PreLabelWorker(self.detector, self.files, conf)
        self.worker.progress.connect(self._on_progress)
        self.worker.image_done.connect(self._on_image_done)
        self.worker.finished.connect(self._on_prelabel_finished)
        self.worker.failed.connect(self._on_prelabel_failed)
        self.worker.start()

    def _on_progress(self, done, total, name):
        self.status_left.setText('预标注 {}/{} — {}'.format(done, total, name))
        self.status_right.setText('{:.0f}%'.format(done / max(1, total) * 100))

    def _on_image_done(self, path, boxes):
        self.annots[path] = boxes
        if path == (self.files[self.current] if 0 <= self.current < len(self.files)
                   else None):
            self.canvas.set_boxes(self.annots[path])
            self._refresh_box_list()

    def _on_prelabel_finished(self, count):
        self.btn_pre.setEnabled(True)
        self.btn_pre.setText('批量预标注')
        self.status_left.setText('预标注完成，共处理 {} 张'.format(count))
        self.status_right.setText('')
        self.btn_save.setEnabled(True)
        self._update_info()

    def _on_prelabel_failed(self, msg):
        self.btn_pre.setEnabled(True)
        self.btn_pre.setText('批量预标注')
        QMessageBox.warning(self, '预标注失败', msg)

    def _on_threshold(self, value):
        self.canvas.set_threshold(value / 100.0)

    def _on_pick_class(self, idx):
        for i, b in enumerate(self.class_buttons):
            b.setChecked(i == idx)
        self.canvas.set_pending_class(idx)
        # 选定类别后进入新建模式（与 labelImg 等标注工具一致）
        self.canvas.set_mode('new')
        self._update_mode_label()

    def _update_mode_label(self):
        """模式提示放在标题栏，不遮挡画面。"""
        if self.canvas.mode == 'new':
            name = Config.CLASS_NAMES_ZH[self.canvas.pending_class] \
                if 0 <= self.canvas.pending_class < len(Config.CLASS_NAMES_ZH) \
                else ''
            self.lbl_mode.setText('新建模式：拖拽画框（默认类别「{}」）'.format(name))
            self.lbl_mode.setStyleSheet('font-size:11px; color:#4F46E5;')
        else:
            self.lbl_mode.setText('选择模式：拖动框体移动，拖角点缩放')
            self.lbl_mode.setStyleSheet('font-size:11px; color:#9CA3AF;')

    def _on_box_selected(self, index):
        if 0 <= index < len(self.box_list):
            self.box_list.setCurrentRow(index)

    def _on_delete_box(self):
        self.canvas.delete_selected()

    def _on_mark_all(self):
        if 0 <= self.current < len(self.files):
            for b in self.annots.get(self.files[self.current], []):
                b.auto = False
            self.canvas.update()
            self.reviewed.add(self.files[self.current])
            self._update_info()

    def _goto(self, index):
        if not self.files:
            return
        index = max(0, min(index, len(self.files) - 1))
        self.current = index
        path = self.files[index]
        if self.list.currentRow() != index:
            self.list.setCurrentRow(index)

        self.canvas.set_image(path, self.annots.get(path, []))
        self._update_mode_label()
        self.lbl_name.setText('{}  ({}/{})'.format(
            os.path.basename(path), index + 1, len(self.files)))
        self._refresh_box_list()
        self._update_info()

    def _refresh_box_list(self):
        self.box_list.clear()
        for i, box in enumerate(self.canvas.boxes):
            name = Config.CLASS_NAMES_ZH[box.cls] \
                if 0 <= box.cls < len(Config.CLASS_NAMES_ZH) else '?'
            mark = '~' if box.auto else '✓'
            item = QListWidgetItem('{} {}  {:.0f}%'.format(
                mark, name, box.conf * 100))
            item.setForeground(QColor(Config.CLASS_COLORS[box.cls]
                                      if 0 <= box.cls < len(Config.CLASS_COLORS)
                                      else '#111827'))
            self.box_list.addItem(item)
        self.btn_save.setEnabled(True)

    def _update_info(self):
        total = len(self.files)
        done = len(self.reviewed)
        self.info_label.setText('{}/{} 已复核'.format(done, total))
        # 刷新左侧列表的复核标记
        for i, path in enumerate(self.files):
            item = self.list.item(i)
            if item is None:
                continue
            base = os.path.basename(path)
            n = len(self.annots.get(path, []))
            item.setText('{}  {}'.format(base, ('✓' if path in self.reviewed
                                                else '○' if not n else '·')))

    def _on_save(self):
        if not self.files:
            return
        directory = QFileDialog.getExistingDirectory(
            self, '选择标签输出目录',
            os.path.join(Config.BASE_DIR, 'datasets', 'GarbageSorting', 'labels',
                         'test'))
        if not directory:
            return

        os.makedirs(directory, exist_ok=True)
        written = 0
        for path in self.files:
            boxes = self.annots.get(path, [])
            if not boxes:
                continue

            # 归一化的分母必须是原图尺寸
            pm = QPixmap(path)
            if pm.isNull():
                continue
            img_w, img_h = pm.width(), pm.height()
            if img_w <= 0 or img_h <= 0:
                continue

            stem = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(directory, stem + '.txt')
            with open(out, 'w', encoding='utf-8') as f:
                for b in boxes:
                    cls, cx, cy, w, h = b.to_yolo(img_w, img_h)
                    f.write('{} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
                        cls, cx, cy, w, h))
            written += 1

        self.reviewed.update(self.files)
        self._update_info()
        self.status_left.setText(
            '已导出 {} 个标签文件到 {}'.format(written, directory))
        QMessageBox.information(
            self, '保存完成',
            '已导出 {} 个 YOLO 标签文件到:\n{}\n\n'
            '可直接用于 train.py 继续训练。'.format(written, directory))

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        event.accept()


def main():
    from UIProgram.runtime_preload import ensure_torch_loaded
    ok, msg = ensure_torch_loaded()
    if not ok:
        print(msg)
        return 1

    app = QApplication(sys.argv)
    app.setFont(QFont('Microsoft YaHei', 9))

    detector = Detector(Config.MODEL_PATH, conf=0.25, iou=0.45,
                        imgsz=Config.DEFAULT_IMGSZ)
    try:
        detector.load()
    except Exception as exc:  # noqa: BLE001
        print('模型加载失败: {}'.format(exc))
        detector = None

    win = AnnotatorWindow(detector)
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
