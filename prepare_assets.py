# -*- coding: utf-8 -*-
"""
资源后处理脚本
------------------------------------------------
把 AI 生成的装饰图整理成界面可直接使用的素材。

注意：AI 生成的 PNG 背景是「画上去的」透明格纹（不是真正的 alpha 通道），
因此不能直接依赖 alpha，需要用颜色匹配 + 轮廓填充把背景抠掉。

产出：
    logo.png               主图标（圆形徽章去背景）
    empty_state.png        空状态插画（面板裁切 + 提亮对比）
    class_*.png (x4)       四分类图标（逐个抠图）

依赖：Pillow、numpy、opencv-python
"""

import os

import cv2
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(BASE, 'UIProgram', 'assets')

# 原始生成图位于工作区根目录的 generated-images/ 下
SRC_DIR = os.path.join(os.path.dirname(BASE), 'generated-images')

SRC_LOGO = os.path.join(SRC_DIR,
                         'Modern_minimal_flat_vector_app_2026-10-23T15-36-33.png')
SRC_EMPTY = os.path.join(SRC_DIR,
                          'Minimal_flat_vector_illustrati_2026-10-23T15-36-52.png')
SRC_CLASSES = os.path.join(SRC_DIR,
                            'Minimal_flat_vector_set_of_fou_2026-10-23T15-37-04.png')

# 三张图的背景「格纹」取样色（生成模型固定配色：冷白 / 暖白）
# EMPTY / LOGO 用冷白，CLASSES 用暖白（米色）
_BG_WARM = [
    (247, 245, 241), (245, 243, 239), (233, 229, 223), (235, 231, 225),
]
_BG_COOL = [
    (255, 255, 255), (254, 255, 253), (233, 231, 227), (251, 249, 235),
]


def _load(path):
    return Image.open(path).convert('RGB')


def _bg_mask(arr, colors, tol=16):
    """标记出属于背景格纹的像素（RGB 三通道绝对差之和 < tol）。"""
    mask = np.zeros(arr.shape[:2], dtype=bool)
    a = arr.astype(int)
    for color in colors:
        dist = np.abs(a - np.array(color)).sum(axis=2)
        mask |= (dist < tol)
    return mask


def _content_mask(arr, colors):
    """
    通用前景判定。

    背景是低饱和的暖白/冷白格纹；主体要么明显偏冷（B > R），
    要么饱和度较高，要么足够暗。三者取并集可稳定覆盖
    靛蓝描边、浅蓝瓶身、棕色苹果核、米色纸团等所有元素。
    """
    a = arr.astype(int)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    sat = a.max(axis=2) - a.min(axis=2)
    lum = a.mean(axis=2)

    bg = _bg_mask(arr, colors, tol=16)
    cool = (b.astype(int) - r.astype(int)) > 1        # 偏冷的主体
    vivid = sat > 25                                  # 高饱和
    dark = lum < 215                                  # 描边与阴影

    return (~bg) & (cool | vivid | dark)


def _silhouette(content_mask):
    """
    由内容掩码求外轮廓并填充，得到「实心剪影」。

    作用是把图标内部那些与背景色接近的浅色填充重新补回来，
    避免瓶身、纸团等出现镂空。
    """
    binary = (content_mask.astype(np.uint8)) * 255
    # 闭运算连接断裂的轮廓线
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    if contours:
        # 只保留面积足够的轮廓，滤掉水印等小碎块
        contours = [c for c in contours if cv2.contourArea(c) > 400]
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled > 0


def _trim_and_square(alpha, pad_ratio=0.06):
    """按内容裁剪，返回 (bbox, 画布尺寸)。"""
    ys, xs = np.nonzero(alpha)
    if len(xs) == 0:
        return None, 0
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return (x0, y0, x1, y1), max(x1 - x0 + 1, y1 - y0 + 1)


def _write_rgba(rgb, alpha, path, size=None):
    """把 RGB 与 alpha 合成后写出（可选缩放到 size）。"""
    alpha = np.clip(np.asarray(alpha), 0, 255).astype(np.uint8)
    if alpha.max() > 1:                       # 已是 0~255
        alpha = alpha.astype(np.uint8)
    else:                                    # 布尔掩码 -> 0/255
        alpha = (alpha.astype(bool) * 255).astype(np.uint8)
    rgba = np.dstack([rgb.astype(np.uint8), alpha])
    img = Image.fromarray(rgba, 'RGBA')
    if size:
        img = img.resize(size, Image.LANCZOS)
    img.save(path)
    return path


def _remove_background(arr, colors, tol=26):
    """
    抠掉背景格纹。

    做法：按颜色匹配找出所有「背景色」像素，再做形态学闭运算把
    格纹断开的部分连成整片。相比泛洪更可控，也不会因为
    floodFill 就地修改输入图而产生状态污染。
    返回 0/255 的背景掩码。
    """
    h, w = arr.shape[:2]
    a = arr.astype(int)
    bg = np.zeros((h, w), dtype=bool)

    for color in colors:
        dist = np.abs(a - np.array(color)).sum(axis=2)
        bg |= (dist < tol)

    # 闭运算把格纹之间的细缝连起来
    bg_u8 = (bg.astype(np.uint8)) * 255
    bg_u8 = cv2.morphologyEx(bg_u8, cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8), iterations=2)
    bg_u8 = cv2.morphologyEx(bg_u8, cv2.MORPH_OPEN,
                              np.ones((5, 5), np.uint8), iterations=1)
    return bg_u8


# ---------------------------------------------------------------- LOGO
def make_logo():
    """
    主图标：生成的是「深色圆形徽章 + 靛蓝垃圾桶 + 橙色圆点」。

    处理：
    1. 用亮度阈值找出圆形徽章的精确边界，裁掉外圈米色留白
    2. 圆形之外全部设为透明（抗锯齿边缘）
    3. 提升桶身亮度，让靛蓝桶身在深色底上更清晰
    """
    img = _load(SRC_LOGO)
    arr = np.array(img).astype(int)
    h, w = arr.shape[:2]

    lum = arr.mean(axis=2)
    dark = lum < 120
    ys, xs = np.nonzero(dark)
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    radius = (xs.max() - xs.min() + ys.max() - ys.min()) / 4.0

    # 抗锯齿圆形 alpha
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = np.clip((radius + 1.0 - dist) * 255.0, 0, 255).astype(np.uint8)

    # 提亮桶身：圆形内部比底色明显更亮的像素
    circle = alpha > 0
    circle_lum = lum.copy()
    circle_lum[~circle] = 0
    base = np.percentile(circle_lum[circle], 10)
    bright = circle & (lum > base + 18)
    out = arr.copy()
    # 对桶身做亮度拉伸，保留色相
    for c in range(3):
        ch = out[:, :, c]
        ch[bright] = np.clip(ch[bright] * 1.45 + 32, 0, 255)
    out = out.astype(np.uint8)

    # 裁到徽章外接圆
    x0 = int(max(0, cx - radius - 4))
    y0 = int(max(0, cy - radius - 4))
    x1 = int(min(w, cx + radius + 4))
    y1 = int(min(h, cy + radius + 4))
    out = out[y0:y1, x0:x1]
    alpha = alpha[y0:y1, x0:x1]

    path = os.path.join(ASSETS, 'logo.png')
    _write_rgba(out, alpha, path, size=(512, 512))
    print('logo -> {} (badge r={:.0f})'.format(path, radius))


# ---------------------------------------------------------------- EMPTY
def make_empty():
    """
    空状态插画：原图是「圆角浅灰面板 + 扫描框 + 垃圾桶」。

    处理：
    1. 抠掉外围格纹，裁出面板
    2. 顺带去掉右下角水印区域
    3. 提升饱和度与对比度，让靛蓝角标与橙色光束更醒目
    """
    img = _load(SRC_EMPTY)
    arr = np.array(img).astype(int)
    h, w = arr.shape[:2]

    content = _content_mask(arr, _BG_COOL)
    # 排除右下角水印
    content[int(h * 0.90):, int(w * 0.82):] = False

    bbox, _ = _trim_and_square(content)
    if bbox is None:
        raise RuntimeError('未能定位空状态插画主体')
    x0, y0, x1, y1 = bbox
    pad = 12
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)

    crop = arr[y0:y1, x0:x1].astype(np.float32)
    crop_mask = (content[y0:y1, x0:x1]).astype(np.uint8) * 255
    crop_mask = cv2.morphologyEx(crop_mask, cv2.MORPH_CLOSE,
                                  np.ones((9, 9), np.uint8), iterations=3)

    # 面板本身是浅灰底，抠掉格纹后可能破碎 —— 用轮廓填充补成实心面板
    contours, _ = cv2.findContours(cv2.morphologyEx(
        crop_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(crop_mask)
    contours = [c for c in contours if cv2.contourArea(c) > 5000]
    if contours:
        cv2.drawContours(solid, contours, -1, 255, cv2.FILLED)
    crop_mask = solid

    # 提亮 + 增饱和。LAB 的 a/b 通道中性点是 128，
    # 必须在 128 两侧对称拉伸，否则整图会偏色（曾导致画面发粉）。
    src = crop.astype(np.uint8)
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    l, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    l = np.clip((l - 128.0) * 1.06 + 128.0 + 6, 0, 255)
    a_ch = np.clip((a_ch - 128.0) * 1.35 + 128.0, 0, 255)
    b_ch = np.clip((b_ch - 128.0) * 1.35 + 128.0, 0, 255)
    crop = cv2.cvtColor(
        np.dstack([l, a_ch, b_ch]).astype(np.uint8), cv2.COLOR_LAB2RGB)

    path = os.path.join(ASSETS, 'empty_state.png')
    _write_rgba(crop.astype(np.uint8), crop_mask, path, size=(640, 640))
    print('empty_state -> {} (bbox {})'.format(path, (x0, y0, x1, y1)))


# ---------------------------------------------------------------- CLASSES
def make_class_icons():
    """
    四分类图标条：抠掉背景格纹后，按列投影切出 4 个图标分别导出。

    步骤：
    1. 泛洪抠掉与四角连通的背景格纹
    2. 对剩余前景做列投影，切出 4 组
    3. 每组用外轮廓填充补全浅色内部，裁切并居中导出
    """
    img = _load(SRC_CLASSES)
    arr = np.array(img).astype(int)
    h, w = arr.shape[:2]

    bg = _remove_background(arr.astype(np.uint8), _BG_WARM, tol=26)
    content = (bg == 0)
    # 排除右下角水印
    content[int(h * 0.88):, int(w * 0.84):] = False

    col_has = content.sum(axis=0)
    groups = []
    in_group = False
    start = 0
    for x in range(w):
        if col_has[x] > 0 and not in_group:
            start = x
            in_group = True
        elif col_has[x] == 0 and in_group:
            groups.append((start, x))
            in_group = False
    if in_group:
        groups.append((start, w))

    # 合并相邻分组（同一图标可能断成几段）
    merged = []
    for g in groups:
        if merged and g[0] - merged[-1][1] < 40:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append((g[0], g[1]))

    # 取面积最大的 4 组，再按横坐标排序
    merged = sorted(merged, key=lambda g: g[1] - g[0], reverse=True)[:4]
    merged = sorted(merged)

    if len(merged) != 4:
        raise RuntimeError('分类图标分组异常: {}'.format(merged))

    names = ['class_recyclable.png', 'class_hazardous.png',
             'class_kitchen.png', 'class_other.png']

    for (gx0, gx1), name in zip(merged, names):
        seg = content[:, gx0:gx1]
        # 用外轮廓填充补全图标内部的浅色部分
        sil = _silhouette(seg)
        bbox, side = _trim_and_square(sil)
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        pad = int(side * 0.06)
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(seg.shape[1], x1 + pad)
        y1 = min(seg.shape[0], y1 + pad)

        rgb = arr[y0:y1, gx0 + x0:gx0 + x1].astype(np.uint8)
        alpha = sil[y0:y1, x0:x1]

        path = os.path.join(ASSETS, name)
        _write_rgba(rgb, alpha, path, size=(256, 256))
        print('{} -> {} (x {}-{})'.format(name, path, gx0, gx1))


if __name__ == '__main__':
    os.makedirs(ASSETS, exist_ok=True)
    make_logo()
    make_empty()
    make_class_icons()
    print('ALL DONE')
