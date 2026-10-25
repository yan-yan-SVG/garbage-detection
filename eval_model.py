# -*- coding: utf-8 -*-
"""
模型评测脚本
------------------------------------------------
在验证集上评测 best.pt，输出整体与各类别的 P / R / mAP。

用法：
    python eval_model.py                      # 用 models/best.pt 评测
    python eval_model.py --weights runs/train/weights/best.pt
    python eval_model.py --imgsz 640 --split val
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import Config  # noqa: E402
from train import resolve_data_yaml  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description='垃圾分类检测模型评测')
    ap.add_argument('--weights', default=Config.MODEL_PATH)
    ap.add_argument('--data', default=Config.DATA_YAML)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--split', default='val', choices=['val', 'test', 'train'])
    ap.add_argument('--conf', type=float, default=0.001,
                    help='PR 曲线积分用的置信度下限')
    ap.add_argument('--out', default=None, help='结果 JSON 输出路径')
    return ap.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.weights):
        print('权重不存在: {}'.format(args.weights))
        return 1

    from ultralytics import YOLO

    data_yaml = resolve_data_yaml(args.data)
    print('权重: {}'.format(args.weights))
    print('数据: {}'.format(data_yaml))

    model = YOLO(args.weights, task='detect')
    metrics = model.val(data=data_yaml, split=args.split, imgsz=args.imgsz,
                        batch=args.batch, conf=args.conf, plots=False,
                        verbose=False)

    names = metrics.names
    report = {
        'weights': os.path.basename(args.weights),
        'split': args.split,
        'imgsz': args.imgsz,
        'overall': {
            'mAP50': round(metrics.box.map50, 4),
            'mAP50-95': round(metrics.box.map, 4),
            'precision': round(metrics.box.mp, 4),
            'recall': round(metrics.box.mr, 4),
        },
        'per_class': {},
    }

    print('\n' + '=' * 64)
    print('整体指标 ({})'.format(args.split))
    print('=' * 64)
    print('  mAP50     : {:.4f}'.format(metrics.box.map50))
    print('  mAP50-95  : {:.4f}'.format(metrics.box.map))
    print('  precision : {:.4f}'.format(metrics.box.mp))
    print('  recall    : {:.4f}'.format(metrics.box.mr))

    print('\n' + '=' * 64)
    print('各类别指标')
    print('=' * 64)
    print('  {:<4} {:<12} {:>8} {:>8} {:>9} {:>11}'.format(
        'id', '类别', 'P', 'R', 'mAP50', 'mAP50-95'))
    for cid, name in names.items():
        p, r, ap50, ap = metrics.box.class_result(cid)
        report['per_class'][name] = {
            'precision': round(p, 4), 'recall': round(r, 4),
            'mAP50': round(ap50, 4), 'mAP50-95': round(ap, 4),
        }
        print('  {:<4} {:<12} {:>8.3f} {:>8.3f} {:>9.3f} {:>11.3f}'.format(
            cid, name, p, r, ap50, ap))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print('\n结果已写入: {}'.format(args.out))

    return 0


if __name__ == '__main__':
    sys.exit(main())
