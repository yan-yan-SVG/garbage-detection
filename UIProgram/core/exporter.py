# -*- coding: utf-8 -*-
"""
检测结果导出
------------------------------------------------
把 DetectionResult 列表落盘为 CSV / JSON，便于后续统计、上传或集成到业务系统。

CSV : 每行一个检测目标，字段与表格一致
JSON: 结构化文档，含来源、尺寸、耗时、目标数与目标明细

导出内容中不包含任何绝对路径信息，source 字段为文件名，
保证结果文件可跨机器流转。
"""

import csv
import json
import os
from datetime import datetime

from UIProgram.core.detector import DetectionResult

CSV_FIELDS = [
    'index', 'source', 'class_name_en', 'class_name_zh',
    'confidence', 'xmin', 'ymin', 'xmax', 'ymax', 'inference_ms',
]


def export_csv(results, path):
    """
    导出为 CSV。

    results: DetectionResult 列表
    返回写入的路径
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for res in results:
            for r in res.records:
                writer.writerow({
                    'index': r.index,
                    'source': r.source,
                    'class_name_en': r.class_name,
                    'class_name_zh': r.class_name_zh,
                    'confidence': '{:.4f}'.format(r.confidence),
                    'xmin': r.xmin, 'ymin': r.ymin,
                    'xmax': r.xmax, 'ymax': r.ymax,
                    'inference_ms': '{:.2f}'.format(r.inference_ms),
                })
    return path


def export_json(results, path, extra=None):
    """导出为 JSON。extra 可附加自定义元信息（如模型路径、后端等）。"""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    payload = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'summary': {
            'total_images': len(results),
            'total_detections': sum(r.count for r in results),
            'avg_inference_ms': (
                round(sum(r.inference_ms for r in results) / len(results), 2)
                if results else 0),
        },
        'results': [r.to_dict() for r in results],
    }
    if extra:
        payload['meta'] = extra
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def export_summary(results, path):
    """导出汇总统计（按类别聚合）。"""
    import Config
    counts = {}
    total_ms = 0.0
    for res in results:
        for cid, n in res.class_counts().items():
            counts[cid] = counts.get(cid, 0) + n
        total_ms += res.inference_ms

    rows = []
    for cid in sorted(counts.keys()):
        rows.append({
            'class_name_en': Config.CLASS_NAMES_EN[cid],
            'class_name_zh': Config.CLASS_NAMES_ZH[cid],
            'count': counts[cid],
        })

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['class_name_en',
                                               'class_name_zh', 'count'])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def default_filename(prefix='detection_result', ext='csv'):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return '{}_{}.{}'.format(prefix, stamp, ext)
