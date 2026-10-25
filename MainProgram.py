# -*- coding: utf-8 -*-
"""
主窗口
------------------------------------------------
GarbageDetection 桌面客户端的界面组装与交互逻辑。

界面结构（左右分栏 + 右侧统计区）：

    ┌──────────────── 顶栏：Logo / 标题 / 模型状态 ────────────────┐
    │ 侧栏（数据源 + 参数）  │        主区（画布 + 结果表）      │ 统计区 │
    │  - 图片 / 视频 / 摄像头 │  - 检测画布（自适应缩放）          │ - 指标 │
    │  - 批量目录            │  - 检测结果明细表                 │ - 环形图│
    │  - 置信度 / IoU 滑块    │                                 │ - 训练曲线│
    │  - 后端切换 / 导出      │                                 │         │
    └───────────────────── 状态栏 ─────────────────────────────┘

所有耗时操作（模型加载、图片/批量/视频检测）都在子线程执行，
主线程只处理信号，界面全程不卡顿。
"""

import os
import subprocess
import sys
import time

# ---------------------------------------------------------------------
# 重要：必须先于 PyQt5 加载 PyTorch。
# Windows 上 Qt 与 PyTorch 各自打包了一份 OpenMP 运行库，
# 若先加载 Qt 再加载 torch，会在 c10.dll 初始化时抛出
# "WinError 1114 动态链接库(DLL)初始化例程失败"。
# 详见 UIProgram/runtime_preload.py 的说明。
# ---------------------------------------------------------------------
try:
    from UIProgram.runtime_preload import ensure_torch_loaded
    _TORCH_OK, _TORCH_MSG = ensure_torch_loaded()
except Exception:  # pragma: no cover
    _TORCH_OK, _TORCH_MSG = True, ''

import cv2
import numpy as np
from PyQt5.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QKeySequence, QPixmap
from PyQt5.QtWidgets import (QAction, QApplication, QCheckBox, QComboBox,
                             QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QPushButton,
                             QSizePolicy, QSlider, QSplitter, QStatusBar,
                             QVBoxLayout, QWidget)

import Config
from UIProgram import icons
from UIProgram.core.detector import Detector
from UIProgram.core.exporter import (default_filename, export_csv,
                                     export_json, export_summary)
from UIProgram.core.worker import DetectionWorker, ModelLoaderWorker
from UIProgram.widgets.charts import (ClassDonutChart, ConfidenceHistogram,
                                      TrainingCurveChart)
from UIProgram.widgets.panels import (ImageCanvas, ResultTable, SectionTitle,
                                      StatTile, cv_to_qpixmap)


class MainWindow(QMainWindow):
    """应用主窗口。"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle('GarbageDetection · 智能垃圾分类检测系统')
        self.setWindowIcon(icons.app_icon())
        self.resize(1440, 1000)
        self.setMinimumSize(1180, 700)
        # ---- 运行时状态
        self.detector = None
        self.model_ready = False
        self.worker = None
        self.loader = None
        self._annotator = None
        self.current_records = []
        self.batch_results = []
        self.current_source = ''
        self.current_kind = 'image'
        self._frame_times = []
        self._fps_timer = QTimer(self)
        self._fps_timer.timeout.connect(self._update_fps)
        self._fps_timer.setInterval(500)

        self._build_ui()
        self._apply_style()
        self._connect_signals()
        self._load_model_async()
        self._center_on_screen()

        # 训练曲线与模型无关，界面起来就能显示
        self.training_chart.load_from_csv(Config.TRAIN_RESULTS_CSV)

    def _center_on_screen(self):
        """
        把窗口放到当前屏幕的可见区域内并居中。

        多显示器环境下 Qt 的默认窗口位置可能落在副屏或屏幕之外
        （例如虚拟屏 3627x1389 时，窗口会开到 x=2156 处而用户根本看不到），
        这里统一按「鼠标所在屏幕」居中，并保证不超出可用区域。
        """
        from PyQt5.QtGui import QCursor
        from PyQt5.QtWidgets import QApplication

        screen = QApplication.screenAt(QCursor.pos()) or \
            QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()

        width = min(self.width(), geo.width() - 40)
        height = min(self.height(), geo.height() - 40)
        self.resize(width, height)
        self.move(geo.center().x() - width // 2,
                  geo.center().y() - height // 2)

        Config.ensure_dirs()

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

        body.addWidget(self._build_sidebar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)

        splitter.addWidget(self._build_main_area())
        splitter.addWidget(self._build_stats_panel())

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1000, 320])
        body.addWidget(splitter, 1)

        outer.addLayout(body, 1)
        outer.addWidget(self._build_statusbar())

    # ---------------------------------------------------------- 顶栏
    def _build_header(self):
        header = QWidget()
        header.setObjectName('HeaderBar')
        header.setFixedHeight(68)

        lay = QHBoxLayout(header)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(12)

        if os.path.exists(Config.LOGO_PATH):
            logo = QLabel()
            logo.setPixmap(QPixmap(Config.LOGO_PATH).scaled(
                40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            logo.setFixedSize(40, 40)
            lay.addWidget(logo)

        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel('智能垃圾分类检测系统')
        title.setObjectName('AppTitle')
        subtitle = QLabel('GarbageDetection  ·  YOLOv8 目标检测 + PyQt5 桌面客户端')
        subtitle.setObjectName('AppSubtitle')
        titles.addWidget(title)
        titles.addWidget(subtitle)
        lay.addLayout(titles)
        lay.addStretch(1)

        self.model_badge = QLabel('模型加载中…')
        self.model_badge.setObjectName('HeaderBadge')
        lay.addWidget(self.model_badge)

        return header

    # ---------------------------------------------------------- 侧栏
    def _build_sidebar(self):
        panel = QWidget()
        panel.setObjectName('SidePanel')
        panel.setFixedWidth(232)

        lay = QVBoxLayout(panel)
        lay.setContentsMargins(16, 18, 16, 16)
        lay.setSpacing(10)

        # 数据源
        lay.addWidget(self._side_title('数据源', 'DATA SOURCE'))
        self.btn_image = self._tool_button('image', '单张图片', '选择 JPG / PNG')
        self.btn_video = self._tool_button('video', '视频文件', 'MP4 / AVI 逐帧检测')
        self.btn_camera = self._tool_button('camera', '实时摄像头', '本地摄像头实时推理')
        self.btn_batch = self._tool_button('folder', '批量目录', '整个文件夹批量检测')
        for b in (self.btn_image, self.btn_video, self.btn_camera, self.btn_batch):
            lay.addWidget(b)

        self.source_label = QLabel('未选择')
        self.source_label.setObjectName('CardHint')
        self.source_label.setWordWrap(True)
        lay.addWidget(self.source_label)

        lay.addSpacing(4)
        lay.addWidget(self._divider())
        lay.addSpacing(2)

        # 推理参数
        lay.addWidget(self._side_title('推理参数', 'PARAMETERS'))

        self.conf_slider = self._make_slider(0.05, 0.95, Config.DEFAULT_CONF,
                                            0.05, scale=100)
        self.iou_slider = self._make_slider(0.10, 0.90, Config.DEFAULT_IOU,
                                            0.05, scale=100)
        self.imgsz_slider = self._make_slider(320, 1280, Config.DEFAULT_IMGSZ,
                                              160)

        self.conf_value = QLabel('{:.2f}'.format(Config.DEFAULT_CONF))
        self.iou_value = QLabel('{:.2f}'.format(Config.DEFAULT_IOU))
        self.imgsz_value = QLabel(str(Config.DEFAULT_IMGSZ))
        for lbl in (self.conf_value, self.iou_value, self.imgsz_value):
            lbl.setObjectName('StatValue')
            lbl.setStyleSheet('font-size:12px; font-weight:700; color:#4F46E5;')

        lay.addLayout(self._slider_row('置信度阈值', self.conf_slider, self.conf_value))
        lay.addLayout(self._slider_row('NMS IoU', self.iou_slider, self.iou_value))
        lay.addLayout(self._slider_row('推理尺寸', self.imgsz_slider, self.imgsz_value))

        # 后端
        lay.addSpacing(2)
        lay.addWidget(self._side_title('推理后端', 'BACKEND'))
        self.backend_combo = QComboBox()
        self.backend_combo.addItem('PyTorch (best.pt)', 'torch')
        self.backend_combo.addItem('ONNX Runtime', 'onnx')
        self.backend_combo.setToolTip('切换推理后端，对比精度与速度')
        lay.addWidget(self.backend_combo)

        self.onnx_check = QCheckBox('视频检测时保存标注视频')
        self.onnx_check.setChecked(True)
        self.onnx_check.setStyleSheet('font-size:12px; color:#374151;')
        lay.addWidget(self.onnx_check)

        lay.addSpacing(4)
        lay.addWidget(self._divider())
        lay.addSpacing(2)

        # 操作
        lay.addWidget(self._side_title('操作', 'ACTIONS'))

        self.btn_stop = QPushButton('停止检测')
        self.btn_stop.setObjectName('DangerButton')
        self.btn_stop.setEnabled(False)
        lay.addWidget(self.btn_stop)

        self.btn_export = QPushButton('导出结果')
        self.btn_export.setObjectName('PrimaryButton')
        self.btn_export.setEnabled(False)
        lay.addWidget(self.btn_export)

        # 工具
        lay.addWidget(self._side_title('工具', 'TOOLS'))

        self.btn_annotate = QPushButton('半自动标注')
        self.btn_annotate.setObjectName('PrimaryButton')
        self.btn_annotate.setToolTip(
            '用模型预标注 + 人工校正，导出 YOLO 标签补齐数据集')
        lay.addWidget(self.btn_annotate)

        self.btn_benchmark = QPushButton('加速对比报告')
        self.btn_benchmark.setObjectName('AccentButton')
        lay.addWidget(self.btn_benchmark)

        self.btn_clear = QPushButton('清空结果')
        lay.addWidget(self.btn_clear)

        lay.addStretch(1)

        # 快捷键
        act_open = QAction(self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.open_image)
        self.addAction(act_open)

        act_export = QAction(self)
        act_export.setShortcut(QKeySequence('Ctrl+E'))
        act_export.triggered.connect(self.export_results)
        self.addAction(act_export)

        return panel

    def _side_title(self, title, hint):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(0)
        t = QLabel(title)
        t.setObjectName('SideTitle')
        lay.addWidget(t)
        h = QLabel(hint)
        h.setStyleSheet('font-size:9px; color:#C4C8CE; letter-spacing:1px;')
        lay.addWidget(h)
        return w

    def _divider(self):
        line = QFrame()
        line.setObjectName('SideDivider')
        line.setFrameShape(QFrame.HLine)
        return line

    def _tool_button(self, icon_name, text, tip):
        btn = QPushButton(text)
        btn.setObjectName('ToolButton')
        btn.setIcon(icons.make_icon(icon_name, '#4F46E5', 18))
        btn.setIconSize(QSize(18, 18))
        btn.setToolTip(tip)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return btn

    def _make_slider(self, lo, hi, value, step, scale=1):
        """
        创建整数滑块。

        QSlider 只支持整数，因此小数区间通过 scale 换算：
        scale=100 表示界面显示 0.05~0.95，实际取值为 5~95。
        """
        s = QSlider(Qt.Horizontal)
        s.setRange(int(round(lo * scale)), int(round(hi * scale)))
        s.setValue(int(round(value * scale)))
        s.setSingleStep(int(round(step * scale)))
        s.setPageStep(int(round(step * scale)))
        return s

    def _slider_row(self, label, slider, value_label):
        row = QHBoxLayout()
        row.setSpacing(8)
        l = QLabel(label)
        l.setStyleSheet('font-size:12px; color:#374151;')
        row.addWidget(l)
        row.addStretch(1)
        row.addWidget(value_label)
        # 上下叠放：标签行 + 滑块
        box = QVBoxLayout()
        box.setSpacing(3)
        box.addLayout(row)
        box.addWidget(slider)
        return box

    # ---------------------------------------------------------- 主区
    def _build_main_area(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 12, 16)
        lay.setSpacing(12)

        # 画布卡片
        canvas_card = QFrame()
        canvas_card.setObjectName('Card')
        cl = QVBoxLayout(canvas_card)
        cl.setContentsMargins(14, 12, 14, 14)
        cl.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(SectionTitle('检测画布', 'Detection Canvas'))
        head.addStretch(1)
        self.canvas_hint = QLabel('')
        self.canvas_hint.setObjectName('CardHint')
        head.addWidget(self.canvas_hint)
        cl.addLayout(head)

        self.canvas = ImageCanvas()
        cl.addWidget(self.canvas, 1)

        lay.addWidget(canvas_card, 3)

        # 结果表卡片
        table_card = QFrame()
        table_card.setObjectName('Card')
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setSpacing(8)

        self.table_head = SectionTitle('检测结果明细', 'Detection Details')
        tl.addWidget(self.table_head)

        self.result_table = ResultTable()
        tl.addWidget(self.result_table, 1)

        lay.addWidget(table_card, 2)

        return w

    # ---------------------------------------------------------- 统计区
    def _build_stats_panel(self):
        """右侧统计区。整体放进滚动容器，窗口再矮也不会裁切内容。"""
        from PyQt5.QtWidgets import QScrollArea

        content = QWidget()
        content.setObjectName('SidePanel')

        outer = QVBoxLayout(content)
        outer.setContentsMargins(12, 14, 14, 14)
        outer.setSpacing(10)

        # 指标卡片
        metrics = QFrame()
        metrics.setObjectName('Card')
        ml = QVBoxLayout(metrics)
        ml.setContentsMargins(14, 12, 14, 14)
        ml.setSpacing(10)
        ml.addWidget(SectionTitle('运行指标', 'Runtime Metrics'))

        grid = QGridLayout()
        grid.setSpacing(8)
        self.tile_targets = StatTile('检测目标', '0', '个', accent=True)
        self.tile_latency = StatTile('单帧耗时', '0', 'ms')
        self.tile_fps = StatTile('实时帧率', '0', 'FPS')
        self.tile_conf = StatTile('平均置信度', '0', '%')
        grid.addWidget(self.tile_targets, 0, 0)
        grid.addWidget(self.tile_latency, 0, 1)
        grid.addWidget(self.tile_fps, 1, 0)
        grid.addWidget(self.tile_conf, 1, 1)
        ml.addLayout(grid)
        outer.addWidget(metrics)

        # 类别分布：环形图 + 类别图标条（放在一起，语义相关也更省空间）
        dist = QFrame()
        dist.setObjectName('Card')
        dl = QVBoxLayout(dist)
        dl.setContentsMargins(14, 11, 14, 12)
        dl.setSpacing(7)
        dl.addWidget(SectionTitle('类别分布', 'Class Distribution'))
        self.donut = ClassDonutChart()
        dl.addWidget(self.donut)

        grid2 = QGridLayout()
        grid2.setSpacing(4)
        for i, meta in enumerate(Config.CLASSES):
            cell = QWidget()
            cl3 = QVBoxLayout(cell)
            cl3.setContentsMargins(0, 0, 0, 0)
            cl3.setSpacing(1)

            icon_path = os.path.join(Config.ASSET_DIR, meta['icon'])
            if os.path.exists(icon_path):
                icon = QLabel()
                icon.setPixmap(QPixmap(icon_path).scaled(
                    26, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                icon.setAlignment(Qt.AlignCenter)
                icon.setFixedHeight(26)
                cl3.addWidget(icon)

            name = QLabel(meta['zh'])
            name.setAlignment(Qt.AlignCenter)
            name.setStyleSheet('font-size:10px; color:#6B7280;')
            cl3.addWidget(name)

            grid2.addWidget(cell, 0, i)
        dl.addLayout(grid2)
        outer.addWidget(dist)

        # 置信度分布
        conf = QFrame()
        conf.setObjectName('Card')
        cl2 = QVBoxLayout(conf)
        cl2.setContentsMargins(14, 11, 14, 12)
        cl2.setSpacing(7)
        cl2.addWidget(SectionTitle('置信度分布', 'Confidence Distribution'))
        self.histogram = ConfidenceHistogram()
        cl2.addWidget(self.histogram)
        outer.addWidget(conf)

        # 训练曲线
        train = QFrame()
        train.setObjectName('Card')
        tl2 = QVBoxLayout(train)
        tl2.setContentsMargins(14, 11, 14, 12)
        tl2.setSpacing(7)
        tl2.addWidget(SectionTitle('训练指标', 'Training Metrics'))
        self.training_chart = TrainingCurveChart()
        self.training_chart.setMinimumHeight(128)
        tl2.addWidget(self.training_chart)
        outer.addWidget(train)

        outer.addStretch(1)

        # 滚动容器：窗口高度不足时可滚动，而不是把卡片裁掉
        scroll = QScrollArea()
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(320)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet('QScrollArea{background:transparent;}'
                             'QScrollArea > QWidget > QWidget{background:transparent;}')
        return scroll

    # ---------------------------------------------------------- 状态栏
    def _build_statusbar(self):
        sb = QStatusBar()
        self.status_left = QLabel('就绪')
        self.status_right = QLabel('')
        sb.addWidget(self.status_left)
        sb.addPermanentWidget(self.status_right)
        return sb

    # ================================================================ 样式
    def _apply_style(self):
        from UIProgram.theme import stylesheet
        self.setStyleSheet(stylesheet())

    # ================================================================ 信号
    def _connect_signals(self):
        self.btn_image.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.toggle_camera)
        self.btn_batch.clicked.connect(self.open_batch)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_export.clicked.connect(self.export_results)
        self.btn_benchmark.clicked.connect(self.run_benchmark)
        self.btn_annotate.clicked.connect(self.open_annotator)
        self.btn_clear.clicked.connect(self.clear_results)

        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_value.setText('{:.2f}'.format(v / 100.0)))
        self.iou_slider.valueChanged.connect(
            lambda v: self.iou_value.setText('{:.2f}'.format(v / 100.0)))
        self.imgsz_slider.valueChanged.connect(
            lambda v: self.imgsz_value.setText(str(v)))

        self.canvas.target_clicked.connect(self._on_canvas_target)
        self.result_table.cellClicked.connect(self._on_table_row)

        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)

    # ================================================================ 模型
    def _load_model_async(self):
        """异步加载模型，避免启动时界面假死。"""
        backend = self.backend_combo.currentData()
        self.model_ready = False
        self.model_badge.setText('模型加载中…')
        self.detector = Detector(
            Config.MODEL_PATH,
            conf=self.conf_slider.value() / 100.0,
            iou=self.iou_slider.value() / 100.0,
            imgsz=self.imgsz_slider.value(),
            backend=backend,
        )
        self.loader = ModelLoaderWorker(self.detector)
        self.loader.loaded.connect(self._on_model_loaded)
        self.loader.failed.connect(self._on_model_failed)
        self.loader.start()
        self.status_left.setText('正在加载模型…')

    def _on_model_loaded(self, detector):
        size_mb = 0
        if os.path.exists(Config.MODEL_PATH):
            size_mb = os.path.getsize(Config.MODEL_PATH) / 1024 / 1024
        self.model_badge.setText(
            'YOLOv8n · {:.1f} MB · {}'.format(size_mb,
                                              self.backend_combo.currentText()))
        self.status_left.setText('模型就绪，可开始检测')
        self.model_ready = True
        self._update_backend_buttons()

    def _on_model_failed(self, msg):
        self.model_badge.setText('模型未就绪')
        self.status_left.setText(msg.splitlines()[0] if msg else '模型加载失败')
        self.model_ready = False
        QMessageBox.warning(
            self, '模型加载失败',
            '{}\n\n请检查：\n'
            '1. models/best.pt 是否存在\n'
            '2. 依赖是否完整：pip install -r requirements.txt'.format(msg))

    def _on_backend_changed(self):
        """切换推理后端时重新加载模型。"""
        self._update_backend_buttons()
        if self.detector is not None:
            self._load_model_async()

    def _update_backend_buttons(self):
        onnx_ready = os.path.exists(
            os.path.splitext(Config.MODEL_PATH)[0] + '.onnx')
        idx = self.backend_combo.findData('onnx')
        if idx >= 0:
            self.backend_combo.model().item(idx).setEnabled(onnx_ready)
            self.backend_combo.setToolTip(
                'ONNX 模型未导出，请先运行 python export_onnx.py'
                if not onnx_ready else '使用 ONNX Runtime 推理')

    # ================================================================ 数据源
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择图片', os.path.join(Config.BASE_DIR, 'TestFiles'),
            '图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)')
        if not path:
            return
        self._stop_worker()
        self.current_kind = 'image'
        self.current_source = path
        self.source_label.setText(os.path.basename(path))
        self._start_worker('image', path)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择视频', os.path.join(Config.BASE_DIR, 'TestFiles'),
            '视频文件 (*.mp4 *.avi *.mov *.mkv)')
        if not path:
            return
        self._stop_worker()
        self.current_kind = 'video'
        self.current_source = path
        self.source_label.setText(os.path.basename(path))

        out = None
        if self.onnx_check.isChecked():
            base = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(Config.SAVE_DIR, base + '_detected.mp4')
        self._start_worker('video', path, save_video=bool(out),
                           video_output=out)

    def toggle_camera(self):
        if self.worker is not None and self.worker.isRunning():
            self._stop_worker()
            self.btn_camera.setText('实时摄像头')
            self.source_label.setText('未选择')
            return
        self._stop_worker()
        self.current_kind = 'camera'
        self.current_source = 'camera'
        self.source_label.setText('本地摄像头')
        self.btn_camera.setText('停止摄像头')
        self._start_worker('camera', None)

    def open_batch(self):
        directory = QFileDialog.getExistingDirectory(
            self, '选择图片目录',
            os.path.join(Config.BASE_DIR, 'datasets', 'GarbageSorting',
                         'images', 'test'))
        if not directory:
            return
        self._stop_worker()
        self.current_kind = 'batch'
        self.current_source = directory
        self.source_label.setText(directory)
        self._start_worker('batch', directory)

    # ================================================================ 线程
    def _start_worker(self, task, source, save_video=False, video_output=None):
        if self.detector is None or not self.model_ready:
            QMessageBox.information(
                self, '提示',
                '模型尚未加载完成，请稍候再试。\n'
                '（首次启动需要加载约 6 MB 的权重，通常只需几秒）')
            return

        self.detector.update_params(
            conf=self.conf_slider.value() / 100.0,
            iou=self.iou_slider.value() / 100.0,
            imgsz=self.imgsz_slider.value(),
        )

        self.batch_results = []
        self.result_table.clear_rows()
        self.worker = DetectionWorker(
            self.detector, task=task, source=source,
            save_video=save_video, video_output=video_output)
        self.worker.result_ready.connect(self._on_result)
        self.worker.batch_progress.connect(self._on_batch_progress)
        self.worker.batch_finished.connect(self._on_batch_finished)
        self.worker.video_frame_ready.connect(self._on_video_frame)
        self.worker.video_progress.connect(self._on_video_progress)
        self.worker.video_finished.connect(self._on_video_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

        self.btn_stop.setEnabled(True)
        self.btn_export.setEnabled(False)
        self._fps_timer.start()
        self.status_left.setText('检测中…')

    def _stop_worker(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        self.worker = None
        self.btn_stop.setEnabled(False)
        self._fps_timer.stop()

    def stop_detection(self):
        self._stop_worker()
        self.status_left.setText('已停止')
        if self.current_kind == 'camera':
            self.btn_camera.setText('实时摄像头')

    # ================================================================ 结果
    def _on_result(self, result, annotated):
        """单图 / 批量检测结果。"""
        self.current_records = result.records
        self.result_table.fill(result.records)

        pixmap = self._fit_pixmap(annotated)
        self.canvas.set_image(pixmap, result.records)

        self._update_metrics(result)
        self._update_distribution(result)

        self.btn_export.setEnabled(bool(result.records) or bool(self.batch_results))
        self.canvas_hint.setText(
            '{} · {} 个目标'.format(result.source, result.count))
        self.status_left.setText(
            '检测完成: {} ({} 个目标, {:.1f} ms)'.format(
                result.source, result.count, result.inference_ms))

    def _on_video_frame(self, result, annotated):
        self.current_records = result.records
        self.canvas.set_image(self._fit_pixmap(annotated), result.records)
        self._update_metrics(result)
        self._update_distribution(result)
        self.btn_export.setEnabled(True)

    def _on_batch_progress(self, done, total, name):
        self.status_left.setText(
            '批量检测中 {}/{} — {}'.format(done, total, name))
        self.canvas_hint.setText('{}/{}'.format(done, total))

    def _on_batch_finished(self, results, elapsed):
        self.batch_results = results
        total_targets = sum(r.count for r in results)
        avg_ms = (sum(r.inference_ms for r in results) / len(results)
                  if results else 0)
        self.status_left.setText(
            '批量完成: {} 张图, {} 个目标, 平均 {:.1f} ms/张, 总耗时 {:.1f}s'.format(
                len(results), total_targets, avg_ms, elapsed))
        self.btn_export.setEnabled(bool(results))
        QMessageBox.information(
            self, '批量检测完成',
            '共处理 {} 张图片\n检出目标 {} 个\n平均单张耗时 {:.1f} ms\n'
            '总耗时 {:.1f} 秒'.format(len(results), total_targets, avg_ms,
                                    elapsed))

    def _on_video_progress(self, cur, total):
        if total:
            self.status_left.setText('视频检测中 {}/{} 帧'.format(cur, total))
        else:
            self.status_left.setText('摄像头实时检测中 · 已处理 {} 帧'.format(cur))

    def _on_video_finished(self, path):
        self._fps_timer.stop()
        if path:
            self.status_left.setText('视频处理完成，已保存: {}'.format(path))
            QMessageBox.information(self, '视频保存完成',
                                    '标注视频已保存到:\n{}'.format(path))
        else:
            self.status_left.setText('摄像头检测已停止')
        self.btn_camera.setText('实时摄像头')

    def _on_failed(self, msg):
        self._fps_timer.stop()
        self.btn_stop.setEnabled(False)
        self.status_left.setText(msg)
        QMessageBox.warning(self, '检测失败', msg)

    # ================================================================ 指标
    def _update_metrics(self, result):
        self.tile_targets.set_value(str(result.count), '个')
        self.tile_latency.set_value('{:.1f}'.format(result.inference_ms), 'ms')

        if result.records:
            avg = sum(r.confidence for r in result.records) / len(result.records)
            self.tile_conf.set_value('{:.1f}'.format(avg * 100), '%')
            self.histogram.set_values([r.confidence for r in result.records])
        else:
            self.tile_conf.set_value('0', '%')
            self.histogram.set_values([])

        self._frame_times.append(result.inference_ms)
        if len(self._frame_times) > 60:
            self._frame_times.pop(0)

    def _update_fps(self):
        if not self._frame_times:
            self.tile_fps.set_value('0', 'FPS')
            return
        avg_ms = sum(self._frame_times) / len(self._frame_times)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0
        self.tile_fps.set_value('{:.1f}'.format(fps), 'FPS')

    def _update_distribution(self, result):
        counts = result.class_counts()
        self.donut.set_data(counts, Config.CLASS_NAMES_ZH, Config.CLASS_COLORS)

    # ================================================================ 交互
    def _on_canvas_target(self, index):
        self.canvas.set_highlight(index)
        self.result_table.selectRow(index)

    def _on_table_row(self, row, _col):
        self.canvas.set_highlight(row)

    def clear_results(self):
        self._stop_worker()
        self.canvas.clear()
        self.result_table.clear_rows()
        self.donut.set_data({}, Config.CLASS_NAMES_ZH, Config.CLASS_COLORS)
        self.histogram.set_values([])
        self.current_records = []
        self.batch_results = []
        self._frame_times = []
        for tile, val, unit in ((self.tile_targets, '0', '个'),
                                (self.tile_latency, '0', 'ms'),
                                (self.tile_fps, '0', 'FPS'),
                                (self.tile_conf, '0', '%')):
            tile.set_value(val, unit)
        self.canvas_hint.setText('')
        self.btn_export.setEnabled(False)
        self.status_left.setText('已清空')

    def _fit_pixmap(self, bgr):
        """
        把 BGR 图转成 QPixmap。

        不做缩放：画布控件会在 paintEvent 里按自身尺寸等比缩放绘制，
        这样窗口缩放后图片依然能填满可用区域。
        """
        if bgr is None:
            return QPixmap()
        return cv_to_qpixmap(bgr)

    # ================================================================ 导出
    def export_results(self):
        results = []
        if self.batch_results:
            results = list(self.batch_results)
        elif self.current_records:
            from UIProgram.core.detector import DetectionResult
            results = [DetectionResult(
                records=self.current_records,
                inference_ms=self.current_records[0].inference_ms
                if self.current_records else 0,
                source=self.current_source,
            )]

        if not results:
            QMessageBox.information(self, '提示', '当前没有可导出的检测结果')
            return

        path, _ = QFileDialog.getSaveFileName(
            self, '导出检测结果',
            os.path.join(Config.EXPORT_DIR, default_filename()),
            'CSV 文件 (*.csv);;JSON 文件 (*.json)')
        if not path:
            return

        try:
            if path.lower().endswith('.json'):
                export_json(results, path,
                            extra={'model': os.path.basename(Config.MODEL_PATH),
                                   'backend': self.backend_combo.currentText()})
            else:
                if not path.lower().endswith('.csv'):
                    path += '.csv'
                export_csv(results, path)
                summary_path = path.replace('.csv', '_summary.csv')
                export_summary(results, summary_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, '导出失败', str(exc))
            return

        self.status_left.setText('结果已导出: {}'.format(path))
        QMessageBox.information(self, '导出成功',
                                '检测结果已导出到:\n{}'.format(path))

    # ================================================================ 标注工具
    def open_annotator(self):
        """打开半自动标注工具，复用已加载的模型实例（不再重复加载权重）。"""
        from UIProgram.tools.annotator import AnnotatorWindow

        if not self.model_ready:
            QMessageBox.information(
                self, '提示',
                '模型尚未加载完成，请稍候再打开标注工具。')
            return

        if self._annotator is None:
            self._annotator = AnnotatorWindow(detector=self.detector)
        self._annotator.show()
        self._annotator.raise_()
        self._annotator.activateWindow()

    # ================================================================ 加速报告
    def run_benchmark(self):
        """在后台运行 ONNX 导出 + 推理对比脚本。"""
        script = os.path.join(Config.BASE_DIR, 'export_onnx.py')
        if not os.path.exists(script):
            QMessageBox.warning(self, '提示', '未找到 export_onnx.py')
            return

        self.btn_benchmark.setEnabled(False)
        self.btn_benchmark.setText('正在生成…')
        self.status_left.setText('正在执行 ONNX 导出与基准测试，请稍候…')

        def run():
            try:
                subprocess.run([sys.executable, script], cwd=Config.BASE_DIR,
                               check=False, timeout=1800)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self.btn_benchmark.setEnabled(True)
                self.btn_benchmark.setText('加速对比报告')
                self.status_left.setText('基准测试完成，报告位于 reports/ 目录')

        self._bench_timer = QTimer(self)
        self._bench_timer.setSingleShot(True)
        self._bench_timer.timeout.connect(run)
        self._bench_timer.start(100)

    # ================================================================ 关闭
    def closeEvent(self, event):
        self._stop_worker()
        if self.loader is not None and self.loader.isRunning():
            self.loader.wait(2000)
        if self._annotator is not None:
            self._annotator.close()
            self._annotator = None
        event.accept()


def run_selftest(out_path=None, show_dialog=True):
    """
    无界面自检：检查资源、加载模型、对样例图跑一次真实推理。

    打包后拿到新机器上时，先跑这个确认环境正常：

        GarbageDetection.exe --selftest

    自动化场景加 --no-dialog，避免弹窗阻塞。
    返回 0 表示全部通过。
    """
    import time

    import cv2
    import numpy as np

    from UIProgram.core.detector import Detector

    lines = []
    ok = True

    # 实时落盘：万一中途崩溃，也能看出卡在哪一步
    report_path = out_path or os.path.join(Config.OUT_DIR, 'selftest_report.txt')
    try:
        os.makedirs(os.path.dirname(report_path) or '.', exist_ok=True)
        log_file = open(report_path, 'w', encoding='utf-8')
    except OSError:
        log_file = None

    def check(name, passed, detail=''):
        nonlocal ok
        ok = ok and passed
        line = '[{}] {:<28} {}'.format('PASS' if passed else 'FAIL',
                                      name, detail)
        lines.append(line)
        print(line)
        if log_file is not None:
            log_file.write(line + '\n')
            log_file.flush()

    lines.append('GarbageDetection 自检报告')
    lines.append('生成时间: {}'.format(time.strftime('%Y-%m-%d %H:%M:%S')))
    lines.append('可执行文件: {}'.format(sys.executable))
    lines.append('资源目录  : {}'.format(Config.RES_DIR))
    lines.append('输出目录  : {}'.format(Config.OUT_DIR))
    lines.append('-' * 60)
    for _l in lines:
        print(_l)
        if log_file is not None:
            log_file.write(_l + '\n')
            log_file.flush()

    # 1. 资源完整性
    check('模型权重', os.path.exists(Config.MODEL_PATH), Config.MODEL_PATH)
    check('界面素材', os.path.exists(Config.LOGO_PATH), Config.ASSET_DIR)
    check('空状态插画', os.path.exists(Config.EMPTY_STATE_PATH), '')
    check('训练曲线', os.path.exists(Config.TRAIN_RESULTS_CSV), '')

    # 2. 依赖可用性
    try:
        import torch
        check('PyTorch', True, torch.__version__)
    except Exception as exc:  # noqa: BLE001
        check('PyTorch', False, str(exc))

    try:
        import onnxruntime
        check('ONNX Runtime', True, onnxruntime.__version__)
    except Exception as exc:  # noqa: BLE001
        check('ONNX Runtime', False, '未安装（可选加速后端）')

    # 3. 模型加载
    detector = None
    if os.path.exists(Config.MODEL_PATH):
        try:
            t0 = time.perf_counter()
            detector = Detector(Config.MODEL_PATH, conf=0.25, iou=0.45,
                                imgsz=Config.DEFAULT_IMGSZ)
            detector.load()
            check('模型加载', True,
                  '{:.1f} s'.format(time.perf_counter() - t0))
        except Exception as exc:  # noqa: BLE001
            check('模型加载', False, str(exc))

    # 4. 真实推理
    if detector is not None:
        sample = None
        for folder in (Config.RES_DIR, Config.BASE_DIR):
            cand = os.path.join(folder, 'TestFiles')
            if os.path.isdir(cand):
                files = sorted(f for f in os.listdir(cand)
                               if f.lower().endswith(('.jpg', '.png')))
                if files:
                    sample = os.path.join(cand, files[0])
                    break
        if sample is None:
            check('样例推理', False, '未找到样例图片')
        else:
            try:
                img = cv2.imdecode(np.fromfile(sample, dtype=np.uint8),
                                   cv2.IMREAD_COLOR)
                t0 = time.perf_counter()
                result, _ = detector.detect(img, os.path.basename(sample))
                elapsed = (time.perf_counter() - t0) * 1000
                check('样例推理', True,
                      '{} -> {} 个目标, {:.0f} ms'.format(
                          os.path.basename(sample), result.count, elapsed))
                for r in result.records:
                    lines.append('      - {} {:.0%} ({},{},{},{})'.format(
                        r.class_name_zh, r.confidence,
                        r.xmin, r.ymin, r.xmax, r.ymax))
            except Exception as exc:  # noqa: BLE001
                check('样例推理', False, str(exc))

    lines.append('-' * 60)
    lines.append('结果: {}'.format('全部通过' if ok else '存在失败项'))

    text = '\n'.join(lines)
    print(text)

    if log_file is not None:
        try:
            # 前面已逐条增量写入，这里只补最后的结论行，避免重复
            log_file.write('结果: {}\n'.format(
                '全部通过' if ok else '存在失败项'))
            log_file.flush()
            log_file.close()
        except OSError:
            pass
    print('\n报告已写入: {}'.format(report_path))

    if getattr(sys, 'frozen', False) and show_dialog:
        _show_selftest_dialog(text, report_path, ok)

    return 0 if ok else 1


def _show_selftest_dialog(text, report_path, ok):
    """
    打包成 windowed 程序时展示自检结果。

    这里刻意用原生 Win32 MessageBox 而不是 QMessageBox：
    自检模式是在 QApplication 创建之前调用的，此时进程里已经
    加载了 torch，再初始化 Qt 有崩溃风险（已实测段错误）。
    """
    try:
        import ctypes

        title = 'GarbageDetection 自检'
        summary = ('自检全部通过' if ok else '自检存在失败项')
        body = '{}\n\n完整报告已保存到:\n{}'.format(summary, report_path)
        MB_OK = 0x00
        MB_ICONINFORMATION = 0x40
        MB_ICONWARNING = 0x30
        icon = MB_ICONINFORMATION if ok else MB_ICONWARNING
        ctypes.windll.user32.MessageBoxW(None, body, title, MB_OK | icon)
    except Exception:  # noqa: BLE001 - 弹窗失败不影响退出码
        pass


def main():
    if '--selftest' in sys.argv:
        sys.exit(run_selftest(show_dialog='--no-dialog' not in sys.argv))

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setFont(QFont('Microsoft YaHei', 9))
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
