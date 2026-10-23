# -*- coding: utf-8 -*-
"""
命令行检测工具
------------------------------------------------
不依赖 GUI 的批量检测入口，适合接入服务器、CI 或其他业务系统。

用法：
    python detect_cli.py TestFiles/fimg_1377.jpg
    python detect_cli.py TestFiles/ --output-dir runs/cli --export-csv
    python detect_cli.py TestFiles/ --conf 0.4 --backend onnx
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 提前加载 torch，避免在不同入口之间出现加载顺序问题
from UIProgram.runtime_preload import ensure_torch_loaded  # noqa: E402

import Config  # noqa: E402
from UIProgram.core.detector import Detector  # noqa: E402
from UIProgram.core.exporter import (export_csv, export_json,  # noqa: E402
                                     export_summary)

IMAGE_EXT = ('jpg', 'jpeg', 'png', 'bmp', 'webp')


def collect_inputs(path):
    """返回待处理的文件列表。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full) and name.rsplit('.', 1)[-1].lower() in IMAGE_EXT:
                files.append(full)
        return files
    return []


def main():
    ap = argparse.ArgumentParser(description='垃圾分类检测命令行工具')
    ap.add_argument('input', help='图片文件或目录')
    ap.add_argument('--conf', type=float, default=Config.DEFAULT_CONF)
    ap.add_argument('--iou', type=float, default=Config.DEFAULT_IOU)
    ap.add_argument('--imgsz', type=int, default=Config.DEFAULT_IMGSZ)
    ap.add_argument('--backend', default='torch', choices=['torch', 'onnx'])
    ap.add_argument('--output-dir', default=Config.SAVE_DIR)
    ap.add_argument('--export-csv', action='store_true')
    ap.add_argument('--export-json', action='store_true')
    ap.add_argument('--no-save-image', action='store_true')
    args = ap.parse_args()

    files = collect_inputs(args.input)
    if not files:
        print('未找到可处理的图片: {}'.format(args.input))
        return 1

    print('加载模型 ({})...'.format(args.backend))
    detector = Detector(Config.MODEL_PATH, conf=args.conf, iou=args.iou,
                        imgsz=args.imgsz, backend=args.backend)
    detector.load()

    os.makedirs(args.output_dir, exist_ok=True)
    results = []
    t_start = time.perf_counter()

    for i, path in enumerate(files, 1):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print('[跳过] 无法读取: {}'.format(path))
            continue

        result, annotated = detector.detect(image, os.path.basename(path))
        results.append(result)

        if not args.no_save_image:
            out_name = os.path.splitext(os.path.basename(path))[0] + '_detected.jpg'
            cv2.imwrite(os.path.join(args.output_dir, out_name), annotated)

        counts = result.class_counts()
        summary = ' '.join(
            '{}×{}'.format(Config.CLASS_NAMES_ZH[cid], n)
            for cid, n in sorted(counts.items())) or '无目标'
        print('[{}/{}] {} -> {} 个目标 ({:.1f} ms) | {}'.format(
            i, len(files), os.path.basename(path), result.count,
            result.inference_ms, summary))

    elapsed = time.perf_counter() - t_start
    total_targets = sum(r.count for r in results)
    avg_ms = (sum(r.inference_ms for r in results) / len(results)
              if results else 0)

    print('\n' + '=' * 56)
    print('处理 {} 张图, 检出 {} 个目标'.format(len(results), total_targets))
    print('平均耗时 {:.1f} ms/张  |  吞吐 {:.1f} FPS'.format(
        avg_ms, 1000.0 / avg_ms if avg_ms else 0))
    print('总耗时 {:.1f} 秒'.format(elapsed))
    print('=' * 56)

    if args.export_csv and results:
        p = export_csv(results, os.path.join(args.output_dir, 'detections.csv'))
        export_summary(results, os.path.join(args.output_dir, 'summary.csv'))
        print('CSV 结果: {}'.format(p))
    if args.export_json and results:
        p = export_json(results, os.path.join(args.output_dir, 'detections.json'),
                        extra={'backend': args.backend})
        print('JSON 结果: {}'.format(p))

    return 0


if __name__ == '__main__':
    sys.exit(main())
