# -*- coding: utf-8 -*-
"""
后台推理线程
------------------------------------------------
把耗时推理放到 QThread 中执行，UI 主线程只负责收信号刷新界面，
从而避免批量检测 / 视频逐帧检测时界面卡死无响应。

线程通过信号与主线程通信：
    result_ready   单张图片检测完成
    batch_progress 批量检测进度 (已完成, 总数, 当前文件)
    batch_finished 批量检测结束
    video_progress 视频帧进度
    video_finished 视频处理结束
    failed         发生异常
"""

import os
import time

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from UIProgram.core.detector import Detector


class DetectionWorker(QThread):
    """通用检测线程。"""

    result_ready = pyqtSignal(object, object)      # DetectionResult, annotated_bgr
    batch_progress = pyqtSignal(int, int, str)     # done, total, current_name
    batch_finished = pyqtSignal(list, float)       # [DetectionResult], 总耗时秒
    video_frame_ready = pyqtSignal(object, object)  # DetectionResult, annotated_bgr
    video_progress = pyqtSignal(int, int)          # current_frame, total_frames
    video_finished = pyqtSignal(str)               # 保存路径
    failed = pyqtSignal(str)                       # 错误信息

    def __init__(self, detector: Detector, task='image', source=None,
                 save_video=False, video_output=None, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.task = task
        self.source = source
        self.save_video = save_video
        self.video_output = video_output
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    # ------------------------------------------------------------ 入口
    def run(self):
        try:
            if self.task == 'image':
                self._run_image()
            elif self.task == 'batch':
                self._run_batch()
            elif self.task == 'video':
                self._run_video()
            elif self.task == 'camera':
                self._run_camera()
        except Exception as exc:  # noqa: BLE001 - 兜底上报到 UI
            import traceback
            detail = traceback.format_exc(limit=3)
            self.failed.emit('检测过程出错: {}\n{}'.format(exc, detail))

    # ------------------------------------------------------------ 单图
    def _run_image(self):
        import Config
        path = self.source
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.failed.emit('无法读取图片: {}'.format(path))
            return
        name = os.path.basename(path)
        result, annotated = self.detector.detect(image, name)
        self.result_ready.emit(result, annotated)

    # ------------------------------------------------------------ 批量
    def _run_batch(self):
        import Config
        directory = self.source
        exts = ('jpg', 'jpeg', 'png', 'bmp', 'webp')
        files = sorted(
            f for f in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, f))
            and f.rsplit('.', 1)[-1].lower() in exts
        )
        if not files:
            self.failed.emit('所选目录中没有可检测的图片')
            return

        t0 = time.perf_counter()
        results = []
        for i, fname in enumerate(files, start=1):
            if self._stop_flag:
                break
            full = os.path.join(directory, fname)
            image = cv2.imdecode(np.fromfile(full, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None:
                continue
            result, annotated = self.detector.detect(image, fname)
            results.append(result)
            self.batch_progress.emit(i, len(files), fname)
            self.result_ready.emit(result, annotated)
        self.batch_finished.emit(results, time.perf_counter() - t0)

    # ------------------------------------------------------------ 视频
    def _run_video(self):
        import Config
        path = self.source
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.failed.emit('无法打开视频文件')
            return

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if self.save_video:
            out_path = self.video_output
            if not out_path:
                base = os.path.splitext(os.path.basename(path))[0]
                out_path = os.path.join(Config.SAVE_DIR, base + '_detected.mp4')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            # mp4v 编器在多数平台可用，失败时回退 avc1
            for codec in ('mp4v', 'avc1', 'XVID'):
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec),
                                         fps, (w, h))
                if writer.isOpened():
                    break
                writer = None
            if writer is None:
                self.failed.emit('无法创建视频写入器')
                cap.release()
                return

        frame_no = 0
        try:
            while cap.isOpened() and not self._stop_flag:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_no += 1
                result, annotated = self.detector.detect(frame,
                                                        'frame_{}'.format(frame_no))
                if writer is not None:
                    writer.write(annotated)
                self.video_frame_ready.emit(result, annotated)
                self.video_progress.emit(frame_no, total)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        self.video_finished.emit(self.video_output or '')

    # ------------------------------------------------------------ 摄像头
    def _run_camera(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.failed.emit('无法打开摄像头，请检查设备是否被占用')
            return
        frame_no = 0
        try:
            while cap.isOpened() and not self._stop_flag:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_no += 1
                result, annotated = self.detector.detect(frame,
                                                        'camera_{}'.format(frame_no))
                self.video_frame_ready.emit(result, annotated)
                self.video_progress.emit(frame_no, 0)
        finally:
            cap.release()
        self.video_finished.emit('')


class ModelLoaderWorker(QThread):
    """模型加载放到线程，避免启动时界面假死。"""

    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, detector, parent=None):
        super().__init__(parent)
        self.detector = detector

    def run(self):
        try:
            self.detector.load()
            self.loaded.emit(self.detector)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit('模型加载失败: {}'.format(exc))
