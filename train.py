# -*- coding: utf-8 -*-
"""
模型训练脚本
------------------------------------------------
在 COCO 预训练的 YOLOv8n 基础上微调垃圾分类检测模型。

改进点（相对原始版本）：
- 所有路径基于 __file__ 推导，换机器 / 换目录不会失效
- 显式指定 device、workers、缓存策略，便于在有无 GPU 的机器上直接跑
- 训练完成后自动把 best.pt 同步到 models/ 供 GUI 直接使用
- 支持命令行参数覆盖超参

用法：
    python train.py                          # 默认配置
    python train.py --epochs 300 --batch 16  # 覆盖超参
    python train.py --device 0               # 指定 GPU
"""

import argparse
import os
import shutil
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import Config  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description='训练垃圾分类检测模型')
    ap.add_argument('--data', default=Config.DATA_YAML, help='数据集配置文件')
    ap.add_argument('--weights', default='yolov8n.pt', help='初始权重')
    ap.add_argument('--epochs', type=int, default=250)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default=None,
                    help='训练设备，如 0 / cpu；默认自动选择')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--patience', type=int, default=50,
                    help='早停耐心值，0 表示不启用')
    ap.add_argument('--project', default=os.path.join(Config.BASE_DIR, 'runs'))
    ap.add_argument('--name', default='train')
    return ap.parse_args()


def resolve_data_yaml(src):
    """
    生成一份 path 为绝对路径的数据集配置。

    ultralytics 解析 data.yaml 里的 `path` 时，是相对「当前工作目录」
    而不是相对 yaml 文件所在目录，因此仓库里不能直接写相对路径，
    否则换个目录启动训练就会找不到图片。

    这里在运行时把 path 替换为数据集目录的绝对路径，
    写到 runs/data.resolved.yaml，既保证可移植又不污染源配置。
    """
    import yaml

    with open(src, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    data['path'] = os.path.dirname(os.path.abspath(src))

    out_dir = os.path.join(Config.BASE_DIR, 'runs')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'data.resolved.yaml')
    with open(out, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return out


def main():
    args = parse_args()
    from ultralytics import YOLO

    if not os.path.exists(args.data):
        print('数据集配置不存在: {}'.format(args.data))
        print('请检查 datasets/GarbageSorting/data.yaml')
        return 1

    # 生成 path 为绝对路径的配置，避免受当前工作目录影响
    data_yaml = resolve_data_yaml(args.data)

    print('=' * 62)
    print('GarbageDetection 训练任务')
    print('=' * 62)
    print('数据配置 : {}'.format(data_yaml))
    print('初始权重 : {}'.format(args.weights))
    print('轮数/批量: {} / {}'.format(args.epochs, args.batch))
    print('输入尺寸 : {}'.format(args.imgsz))
    print('=' * 62)

    model = YOLO(args.weights)

    train_kwargs = dict(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=args.patience if args.patience > 0 else None,
        # 缓存图片到内存，显著加快每轮读取（显存/内存不足时设为 False）
        cache=True,
        # 随机种子固定，保证实验可复现
        seed=42,
        # 关闭 EMA 之外的额外开销
        plots=True,
        verbose=True,
    )
    if args.device is not None:
        train_kwargs['device'] = args.device

    model.train(**train_kwargs)

    # 把最优权重同步到 models/ 目录，供 GUI 直接加载
    best = os.path.join(args.project, args.name, 'weights', 'best.pt')
    if os.path.exists(best):
        os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)
        shutil.copy2(best, Config.MODEL_PATH)
        size_mb = os.path.getsize(Config.MODEL_PATH) / 1024 / 1024
        print('\n最优权重已同步到: {} ({:.1f} MB)'.format(
            Config.MODEL_PATH, size_mb))
    else:
        print('\n未找到 best.pt: {}'.format(best))

    print('训练完成。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
