# -*- coding: utf-8 -*-
"""
全局配置中心
------------------------------------------------
集中管理路径、类别元数据、配色与默认参数。

所有路径均基于本文件位置推导，与当前工作目录无关，
因此程序可以从任意目录启动（例如双击 run.py 或 IDE 中直接运行）。
"""

import os

# ---------------------------------------------------------------- 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _abs(*parts):
    return os.path.join(BASE_DIR, *parts)


# 模型权重（优先使用训练产出的 best.pt）
MODEL_PATH = _abs('models', 'best.pt')

# 检测结果输出目录
SAVE_DIR = _abs('save_data')
EXPORT_DIR = _abs('exports')

# 训练曲线数据
TRAIN_RESULTS_CSV = _abs('runs', 'train', 'results.csv')

# 数据集配置
DATA_YAML = _abs('datasets', 'GarbageSorting', 'data.yaml')

# 界面素材
ASSET_DIR = _abs('UIProgram', 'assets')
LOGO_PATH = os.path.join(ASSET_DIR, 'logo.png')
EMPTY_STATE_PATH = os.path.join(ASSET_DIR, 'empty_state.png')

# ---------------------------------------------------------------- 类别
# key  : 内部标识
# zh   : 中文显示名
# en   : 英文显示名
# color: 标注框 / 图表统一色（与训练时类别顺序严格对应）
CLASSES = [
    {'key': 'recyclable', 'zh': '可回收垃圾', 'en': 'Recyclable',
     'color': '#2563EB', 'icon': 'class_recyclable.png'},
    {'key': 'hazardous', 'zh': '有害垃圾', 'en': 'Hazardous',
     'color': '#DC2626', 'icon': 'class_hazardous.png'},
    {'key': 'kitchen', 'zh': '厨余垃圾', 'en': 'Kitchen',
     'color': '#16A34A', 'icon': 'class_kitchen.png'},
    {'key': 'other', 'zh': '其他垃圾', 'en': 'Other',
     'color': '#EA580C', 'icon': 'class_other.png'},
]

# 与模型输出顺序严格对应（下标即模型 class id），勿随意调整
CLASS_NAMES_EN = [c['en'] for c in CLASSES]
CLASS_NAMES_ZH = [c['zh'] for c in CLASSES]
CLASS_COLORS = [c['color'] for c in CLASSES]

# 兼容旧代码接口
names = dict(enumerate(CLASS_NAMES_EN))
CH_names = CLASS_NAMES_ZH

# ---------------------------------------------------------------- 默认参数
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 640


def ensure_dirs():
    """确保输出目录存在。"""
    for d in (SAVE_DIR, EXPORT_DIR):
        os.makedirs(d, exist_ok=True)
