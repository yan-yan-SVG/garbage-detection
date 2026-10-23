# -*- coding: utf-8 -*-
"""
ONNX 导出与推理加速对比
------------------------------------------------
用途：把训练好的 best.pt 导出为 ONNX，并在同一批测试图上对比
PyTorch 与 ONNX Runtime 的推理延迟，产出可量化的加速数据。

用法：
    python export_onnx.py                  # 导出 + 对比，报告写入 reports/
    python export_onnx.py --skip-benchmark # 只导出
    python export_onnx.py --imgsz 640

输出：
    models/best.onnx          导出的 ONNX 模型
    reports/benchmark.json    延迟对比数据
    reports/benchmark.md      可直接贴进 README 的对比表
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import Config  # noqa: E402


def export(model_path, output_path, imgsz=640, opset=12, simplify=True):
    """导出 ONNX。"""
    from ultralytics import YOLO

    print('[1/3] 加载模型: {}'.format(model_path))
    model = YOLO(model_path, task='detect')

    print('[2/3] 导出 ONNX (imgsz={}, opset={})...'.format(imgsz, opset))
    kwargs = {'format': 'onnx', 'imgsz': imgsz, 'opset': opset, 'dynamic': False}
    if simplify:
        kwargs['simplify'] = True
    try:
        model.export(**kwargs)
    except TypeError:
        # 不同 ultralytics 版本参数支持有差异，去掉 simplify 重试
        kwargs.pop('simplify', None)
        model.export(**kwargs)

    # ultralytics 会输出到模型同目录的同名 .onnx
    produced = os.path.splitext(model_path)[0] + '.onnx'
    if os.path.abspath(produced) != os.path.abspath(output_path):
        os.replace(produced, output_path)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print('      完成: {} ({:.1f} MB)'.format(output_path, size_mb))
    return output_path


def collect_samples(num=30, imgsz=640):
    """从测试集取若干张图作为基准样本。"""
    import cv2
    test_dir = os.path.join(Config.BASE_DIR, 'datasets', 'GarbageSorting',
                            'images', 'test')
    if not os.path.isdir(test_dir):
        return []
    files = sorted(f for f in os.listdir(test_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))[:num]
    samples = []
    for f in files:
        path = os.path.join(test_dir, f)
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            samples.append((f, img))
    return samples


def _preprocess(img, imgsz):
    """统一预处理：letterbox -> BGR2RGB -> HWC2CHW -> 归一化。"""
    from UIProgram.core.detector import _letterbox
    padded, _r, _off = _letterbox(img, imgsz)
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(blob, axis=0)


def bench_torch(samples, conf, iou, imgsz, warmup=3, repeats=5):
    """
    PyTorch 后端纯前向延迟统计（毫秒/张）。

    预处理在计时区间之外完成，计时只覆盖网络前向本身，
    这样与 ONNX Runtime 的计时口径一致，结果才可比。
    """
    import torch
    from ultralytics import YOLO

    model = YOLO(Config.MODEL_PATH, task='detect')
    net = model.model
    net.eval()

    tensors = [torch.from_numpy(_preprocess(img, imgsz)) for _n, img in samples]

    with torch.inference_mode():
        for _ in range(warmup):
            net(tensors[0])

        per_image = []
        for t in tensors:
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                net(t)
                times.append((time.perf_counter() - t0) * 1000)
            per_image.append(statistics.median(times))
    return per_image


def bench_onnx(onnx_path, samples, conf, iou, imgsz, warmup=3, repeats=5):
    """ONNX Runtime 后端纯前向延迟统计（毫秒/张）。"""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1

    session = ort.InferenceSession(onnx_path, sess_options=so,
                                   providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    blobs = [_preprocess(img, imgsz) for _n, img in samples]

    def run(blob):
        session.run(None, {input_name: blob})

    for _ in range(warmup):
        run(blobs[0])

    per_image = []
    for blob in blobs:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run(blob)
            times.append((time.perf_counter() - t0) * 1000)
        per_image.append(statistics.median(times))
    return per_image


def verify_parity(onnx_path, samples, imgsz):
    """
    校验两个后端的输出一致性。

    同一张预处理后的图片分别过一遍 PyTorch 与 ONNX，
    比较原始预测张量的最大绝对误差，量化「换后端不换结果」。
    """
    import torch
    from ultralytics import YOLO
    import onnxruntime as ort

    model = YOLO(Config.MODEL_PATH, task='detect')
    net = model.model
    net.eval()

    so = ort_session_options()
    session = ort.InferenceSession(onnx_path, sess_options=so,
                                   providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    max_diff = 0.0
    for _name, img in samples[:5]:
        blob = _preprocess(img, imgsz)
        with torch.inference_mode():
            t_out = net(torch.from_numpy(blob))
        t_arr = t_out[0].cpu().numpy() if isinstance(t_out, (list, tuple)) \
            else t_out.cpu().numpy()
        o_arr = session.run(None, {input_name: blob})[0]
        if o_arr.shape != t_arr.shape:
            return {'shape_match': False, 'torch_shape': list(t_arr.shape),
                    'onnx_shape': list(o_arr.shape)}
        diff = float(np.max(np.abs(t_arr - o_arr)))
        max_diff = max(max_diff, diff)

    return {'shape_match': True, 'max_abs_diff': round(max_diff, 6)}


def ort_session_options():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    return so


def summarize(values):
    return {
        'mean_ms': round(statistics.mean(values), 2),
        'median_ms': round(statistics.median(values), 2),
        'min_ms': round(min(values), 2),
        'max_ms': round(max(values), 2),
        'p95_ms': round(sorted(values)[int(len(values) * 0.95) - 1], 2),
        'fps': round(1000.0 / statistics.mean(values), 2),
    }


def write_report(data, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, 'benchmark.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    md_path = os.path.join(out_dir, 'benchmark.md')
    t = data['torch']
    o = data['onnx']
    ratio = (t['mean_ms'] / o['mean_ms']) if o['mean_ms'] else 0
    delta_pct = ((o['mean_ms'] - t['mean_ms']) / t['mean_ms'] * 100) \
        if t['mean_ms'] else 0
    faster = 'ONNX Runtime' if o['mean_ms'] < t['mean_ms'] else 'PyTorch'
    slower = 'PyTorch' if o['mean_ms'] < t['mean_ms'] else 'ONNX Runtime'
    parity = data.get('parity', {})

    lines = [
        '# 推理后端性能对比',
        '',
        '> 测试环境：{} / {} 张测试图，输入尺寸 {}，CPU 推理'.format(
            data.get('platform', 'unknown'), data['sample_count'],
            data['imgsz']),
        '> 计时口径：预处理在计时区间外完成，仅统计网络前向延迟（每张图取中位数）',
        '> 硬件：{}'.format(data.get('processor') or data.get('cpu', 'unknown')),
        '',
        '| 后端 | 平均延迟 | 中位延迟 | P95 | 吞吐量 |',
        '| --- | --- | --- | --- | --- |',
        '| PyTorch (best.pt) | {:.2f} ms | {:.2f} ms | {:.2f} ms | {:.1f} FPS |'.format(
            t['mean_ms'], t['median_ms'], t['p95_ms'], t['fps']),
        '| ONNX Runtime | {:.2f} ms | {:.2f} ms | {:.2f} ms | {:.1f} FPS |'.format(
            o['mean_ms'], o['median_ms'], o['p95_ms'], o['fps']),
        '',
        '**结论**：在当前 CPU 环境下 {} 更快，平均延迟相差 {:.1f}%，'
        '吞吐比 {:.2f}×。'.format(faster, abs(delta_pct), ratio),
        '',
        '| 指标 | 数值 |',
        '| --- | --- |',
        '| 平均延迟差异 | {:+.1f}% |'.format(delta_pct),
        '| 吞吐比 (PyTorch / ONNX) | {:.2f}× |'.format(ratio),
        '| PyTorch 吞吐 | {:.1f} FPS |'.format(t['fps']),
        '| ONNX 吞吐 | {:.1f} FPS |'.format(o['fps']),
    ]

    if parity.get('shape_match'):
        diff = parity['max_abs_diff']
        # 判定阈值：0.01 属于不同算子实现的正常浮点误差范围
        consistent = diff < 1e-2
        lines += [
            '',
            '## 后端一致性校验',
            '',
            '对同一批预处理后的输入分别过一遍两个后端，比较原始预测张量：',
            '',
            '- 最大绝对误差：**{:.2e}**'.format(diff),
            '- 结论：{}'.format(
                '两者输出在正常浮点误差范围内一致，'
                '切换推理后端不会改变检测结果。'
                if consistent else
                '两者存在可见差异，切换后端后检测框可能出现细微偏移。'),
        ]
    lines += [
        '',
        '## 说明',
        '',
        '- 纯 CPU 环境下 ONNX Runtime 的优势有限；其主要收益体现在',
        '  GPU 部署（TensorRT / CUDA EP）与移动端（NNAPI / CoreML）场景。',
        '- 本项目通过双后端可切换设计，保证同一模型在不同部署环境下',
        '  无需改动业务代码即可切换推理实现。',
        '',
    ]

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return json_path, md_path


def main():
    ap = argparse.ArgumentParser(description='ONNX 导出与推理加速对比')
    ap.add_argument('--imgsz', type=int, default=Config.DEFAULT_IMGSZ)
    ap.add_argument('--conf', type=float, default=Config.DEFAULT_CONF)
    ap.add_argument('--iou', type=float, default=Config.DEFAULT_IOU)
    ap.add_argument('--samples', type=int, default=30)
    ap.add_argument('--skip-benchmark', action='store_true')
    ap.add_argument('--skip-export', action='store_true')
    args = ap.parse_args()

    Config.ensure_dirs()
    onnx_path = os.path.splitext(Config.MODEL_PATH)[0] + '.onnx'
    report_dir = os.path.join(Config.BASE_DIR, 'reports')

    if not args.skip_export:
        try:
            export(Config.MODEL_PATH, onnx_path, imgsz=args.imgsz)
        except Exception as exc:  # noqa: BLE001
            print('导出失败: {}'.format(exc))
            if args.skip_benchmark:
                return 1

    if args.skip_benchmark:
        return 0

    samples = collect_samples(args.samples, args.imgsz)
    if not samples:
        print('未找到测试样本，跳过基准测试')
        return 0

    print('[3/3] 基准测试 ({} 张图)...'.format(len(samples)))
    torch_times = bench_torch(samples, args.conf, args.iou, args.imgsz)
    print('      PyTorch 平均 {:.2f} ms'.format(statistics.mean(torch_times)))

    if not os.path.exists(onnx_path):
        print('未找到 ONNX 模型，跳过 ONNX 对比')
        return 0

    onnx_times = bench_onnx(onnx_path, samples, args.conf, args.iou, args.imgsz)
    print('      ONNX     平均 {:.2f} ms'.format(statistics.mean(onnx_times)))

    print('      校验两个后端的输出一致性...')
    parity = verify_parity(onnx_path, samples, args.imgsz)
    print('      最大绝对误差: {}'.format(parity.get('max_abs_diff', 'N/A')))

    import platform
    data = {
        'imgsz': args.imgsz,
        'conf': args.conf,
        'iou': args.iou,
        'sample_count': len(samples),
        'platform': platform.platform(),
        'processor': platform.processor(),
        'python': platform.python_version(),
        'torch': summarize(torch_times),
        'onnx': summarize(onnx_times),
        'parity': parity,
    }
    json_path, md_path = write_report(data, report_dir)
    print('\n报告已生成:')
    print('  ', json_path)
    print('  ', md_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
