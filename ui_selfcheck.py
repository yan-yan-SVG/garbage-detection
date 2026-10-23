# -*- coding: utf-8 -*-
"""
界面自检脚本
------------------------------------------------
启动主窗口，跑一次检测，并把界面截图保存到 reports/ui_preview.png。

用途：改版后快速确认界面没有布局错乱或渲染异常。

用法：
    python ui_selfcheck.py            # 使用真实模型跑一张测试图
    python ui_selfcheck.py --mock     # 用模拟数据，不加载模型
    python ui_selfcheck.py --offscreen

注意：Windows 环境下 Qt 的 offscreen 平台插件不加载系统字体，
截图中不会出现文字，因此默认使用 windows 平台截图。
"""

import argparse
import os
import sys

if sys.platform.startswith('win'):
    os.environ.setdefault('QT_QPA_PLATFORM', 'windows')
else:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 必须先于 PyQt5 加载 torch，否则 Windows 上会因 OpenMP 运行库冲突
# 导致 c10.dll 初始化失败（WinError 1114）。
from UIProgram.runtime_preload import ensure_torch_loaded  # noqa: E402

import Config  # noqa: E402


def _pump(app, ms=400):
    """空转事件循环 ms 毫秒，让布局与重绘完成。"""
    import time
    from PyQt5.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()
    app.processEvents()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mock', action='store_true', help='不加载模型，模拟数据')
    ap.add_argument('--offscreen', action='store_true',
                    help='强制使用 offscreen 平台（Windows 下不渲染字体）')
    ap.add_argument('--out', default=os.path.join(Config.BASE_DIR, 'reports',
                                                  'ui_preview.png'))
    ap.add_argument('--image', default=os.path.join(Config.BASE_DIR,
                                                    'TestFiles',
                                                    'fimg_1377.jpg'))
    args = ap.parse_args()

    if args.offscreen:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

    from PyQt5.QtWidgets import QApplication

    from MainProgram import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(1440, 1000)
    win.show()
    _pump(app, 600)

    if args.mock:
        _mock_detect(win)
    else:
        _real_detect(win, args.image)

    _pump(app, 700)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    ok = win.grab().save(args.out)
    print('screenshot -> {} ({})'.format(args.out, 'ok' if ok else 'FAILED'))

    win.close()
    return 0 if ok else 1


def _mock_detect(win):
    """构造一组模拟检测结果，用于在无模型环境下检查界面渲染。"""
    from UIProgram.core.detector import DetectionRecord, DetectionResult

    records = [
        DetectionRecord(1, 'mock.jpg', 0, 'Recyclable', '可回收垃圾',
                        0.93, 120, 80, 260, 300, 42.5),
        DetectionRecord(2, 'mock.jpg', 2, 'Kitchen', '厨余垃圾',
                        0.81, 300, 150, 410, 340, 42.5),
        DetectionRecord(3, 'mock.jpg', 1, 'Hazardous', '有害垃圾',
                        0.64, 430, 90, 500, 260, 42.5),
        DetectionRecord(4, 'mock.jpg', 3, 'Other', '其他垃圾',
                        0.55, 90, 320, 220, 460, 42.5),
        DetectionRecord(5, 'mock.jpg', 0, 'Recyclable', '可回收垃圾',
                        0.47, 520, 300, 600, 450, 42.5),
    ]
    result = DetectionResult(records=records, inference_ms=42.5,
                             image_width=640, image_height=480,
                             source='mock.jpg')

    import cv2
    import numpy as np
    from UIProgram.core.detector import draw_annotated

    canvas = np.full((480, 640, 3), 236, dtype=np.uint8)
    cv2.putText(canvas, 'MOCK INPUT', (200, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (150, 150, 150), 2)
    annotated = draw_annotated(canvas, records)

    win._on_result(result, annotated)
    print('mock detection applied: {} targets'.format(result.count))


def _real_detect(win, image_path):
    """用真实模型跑一张图（同步等待，完成后再截图）。"""
    import time

    import cv2
    import numpy as np

    from UIProgram.core.detector import Detector

    if not os.path.exists(image_path):
        print('测试图不存在: {}，改用 mock 数据'.format(image_path))
        _mock_detect(win)
        return

    detector = Detector(Config.MODEL_PATH, conf=0.25, iou=0.45, imgsz=640)
    print('loading model...')
    detector.load()

    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    if img is None:
        print('无法读取测试图，改用 mock 数据')
        _mock_detect(win)
        return

    t0 = time.perf_counter()
    result, annotated = detector.detect(img, os.path.basename(image_path))
    print('detected {} targets in {:.1f} ms'.format(
        result.count, (time.perf_counter() - t0) * 1000))

    win._on_result(result, annotated)


if __name__ == '__main__':
    sys.exit(main())
