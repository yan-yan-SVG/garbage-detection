# -*- coding: utf-8 -*-
"""
图像与标注工具函数
------------------------------------------------
供训练 / 评测 / 标注检查等离线流程使用的工具集。

相对原始版本的改动：
- 移除对硬编码桌面路径（C:\\Users\\xxx\\Desktop\\...）的依赖
- 移除 eval() 解析 YOLO 标注（存在代码执行风险），改为安全的 float() 解析
- 移除与本项目无关的调试用视频保存示例
- 统一文件读取方式，兼容中文路径
"""

import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 默认字体：优先使用系统自带中文字体，均找不到时回退到 PIL 内置位图字体
_FONT_CANDIDATES = [
    'C:/Windows/Fonts/msyh.ttc',
    'C:/Windows/Fonts/simhei.ttf',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    '/System/Library/Fonts/PingFang.ttc',
]


def load_font(size=24):
    """加载中文字体，失败时返回 None（调用方需处理）。"""
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


def img_cvread(path):
    """读取图片，兼容中文路径。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def img_write(path, image):
    """写图片，兼容中文路径。"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(path)
    return True


def cvimg_to_qpixmap(cvimg):
    """OpenCV BGR 图 -> QPixmap（供 Qt 侧使用）。"""
    from PyQt5.QtGui import QImage, QPixmap
    if cvimg is None:
        return QPixmap()
    if cvimg.ndim == 2:
        cvimg = cv2.cvtColor(cvimg, cv2.COLOR_GRAY2BGR)
    h, w = cvimg.shape[:2]
    rgb = cvimg[:, :, ::-1].copy()
    return QPixmap.fromImage(
        QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888))


def draw_rect_box(image, rect, text, font=None, color=(0, 255, 0)):
    """绘制检测框与文字标签。"""
    x1, y1, x2, y2 = [int(v) for v in rect]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    if not text:
        return image

    font = font or load_font(24)
    if font is None:
        cv2.putText(image, text, (x1 + 2, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return image

    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    top = max(0, y1 - th - 8)
    draw.rectangle([x1, top, x1 + tw + 10, top + th + 8], fill=color)
    draw.text((x1 + 5, top + 4), text, fill=(255, 255, 255), font=font)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv2_add_chinese_text(img, text, position, color=(0, 255, 0), size=32):
    """在图上绘制中文文本。"""
    font = load_font(size)
    if font is None:
        cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32.0, color, 2)
        return img
    image_rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    pil = Image.fromarray(cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(position, text, color, font=font)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 坐标转换
def yolo_to_location(w, h, yolo_data):
    """YOLO 归一化坐标 -> 像素两点坐标 [x1, y1, x2, y2]。"""
    x_, y_, w_, h_ = yolo_data
    x1 = int(w * x_ - 0.5 * w * w_)
    x2 = int(w * x_ + 0.5 * w * w_)
    y1 = int(h * y_ - 0.5 * h * h_)
    y2 = int(h * y_ + 0.5 * h * h_)
    return [x1, y1, x2, y2]


def location_to_yolo(w, h, locations):
    """像素两点坐标 -> YOLO 归一化坐标。"""
    x1, y1, x2, y2 = locations
    x_ = float('%.5f' % ((x1 + x2) / 2 / w))
    y_ = float('%.5f' % ((y1 + y2) / 2 / h))
    w_ = float('%.5f' % ((x2 - x1) / w))
    h_ = float('%.5f' % ((y2 - y1) / h))
    return [x_, y_, w_, h_]


def parse_yolo_label(line):
    """
    解析一行 YOLO 标注，返回 (class_id, cx, cy, w, h)。

    不使用 eval()，避免执行任意代码。
    """
    parts = line.split()
    if len(parts) < 5:
        raise ValueError('标注格式不正确: {!r}'.format(line))
    return (int(float(parts[0])), float(parts[1]), float(parts[2]),
            float(parts[3]), float(parts[4]))


def draw_yolo_data(img_path, yolo_file_path, show=False):
    """把 YOLO 标注画到图上，用于人工核对标注质量。"""
    img = img_cvread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]

    with open(yolo_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cid, cx, cy, bw, bh = parse_yolo_label(line)
            x1, y1, x2, y2 = yolo_to_location(w, h, [cx, cy, bw, bh])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, str(cid), (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if show:
        cv2.imshow('yolo check', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return img


def insert_rows(path, lines, header):
    """把若干行数据追加写入 CSV。"""
    no_header = not os.path.exists(path)
    start_num = 1
    if not no_header:
        with open(path, 'r', encoding='utf-8') as f:
            start_num = sum(1 for _ in f)

    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if no_header:
            writer.writerow(header)
        for row in lines:
            writer.writerow([start_num] + list(row))
            start_num += 1


def dataset_statistics(root):
    """统计数据集各子集的样本数与类别分布。"""
    stats = {}
    for split in ('train', 'val', 'test'):
        img_dir = os.path.join(root, 'images', split)
        lbl_dir = os.path.join(root, 'labels', split)
        if not os.path.isdir(img_dir):
            continue
        imgs = [f for f in os.listdir(img_dir)
                if f.rsplit('.', 1)[-1].lower() in ('jpg', 'jpeg', 'png')]
        counts = {}
        for lbl in os.listdir(lbl_dir):
            if not lbl.endswith('.txt'):
                continue
            with open(os.path.join(lbl_dir, lbl), 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    cid = parse_yolo_label(line)[0]
                    counts[cid] = counts.get(cid, 0) + 1
        stats[split] = {'images': len(imgs), 'class_counts': counts}
    return stats


if __name__ == '__main__':
    import json
    import Config
    root = os.path.join(Config.BASE_DIR, 'datasets', 'GarbageSorting')
    print(json.dumps(dataset_statistics(root), ensure_ascii=False, indent=2))
