# -*- coding: utf-8 -*-
"""
全局配置中心
------------------------------------------------
集中管理路径、类别元数据、配色与默认参数。

所有路径均基于本文件位置推导，与当前工作目录无关，
因此程序可以从任意目录启动（例如双击 run.py 或 IDE 中直接运行）。
"""

import os
import sys

# ---------------------------------------------------------------- 路径
#
# 打包成 exe 后有两套路径概念：
#   RES_DIR  资源目录（只读）—— 打包时冻结在 exe 内部或旁边的 _internal
#   BASE_DIR 程序目录（可写）—— exe 所在目录，放输出结果
#
# 非打包时两者相同，都指向项目根目录。
FROZEN = getattr(sys, 'frozen', False)


def _writable_dir(path):
    """判断目录是否可写；不可写（如装在 Program Files）时回退到用户目录。"""
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, '.write_test')
        with open(probe, 'w') as f:
            f.write('ok')
        os.remove(probe)
        return path
    except OSError:
        fallback = os.path.join(os.environ.get('LOCALAPPDATA', path),
                                'GarbageDetection')
        os.makedirs(fallback, exist_ok=True)
        return fallback


if FROZEN:
    # PyInstaller 6.x: onedir 模式资源在 sys._MEIPASS，onefile 模式在解包临时目录
    RES_DIR = getattr(sys, '_MEIPASS',
                      os.path.dirname(os.path.abspath(sys.executable)))
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RES_DIR = BASE_DIR

# 输出目录必须可写
OUT_DIR = _writable_dir(os.path.join(BASE_DIR, 'output')) \
    if FROZEN else BASE_DIR


def _abs(*parts):
    """程序目录下的路径（可写，用于输出）。"""
    return os.path.join(BASE_DIR, *parts)


def _res(*parts):
    """资源目录下的路径（只读，用于模型与素材）。"""
    return os.path.join(RES_DIR, *parts)


# 模型权重。优先用 exe 旁边的 models/best.pt（方便用户替换自己的模型），
# 找不到再回退到打包内置的那份。
MODEL_PATH = _abs('models', 'best.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = _res('models', 'best.pt')

# 检测结果输出目录（打包后写在 exe 旁边，不受保护时回退到用户目录）
SAVE_DIR = os.path.join(OUT_DIR, 'save_data')
EXPORT_DIR = os.path.join(OUT_DIR, 'exports')

# 训练曲线数据（打包时随包携带一份）
TRAIN_RESULTS_CSV = _abs('runs', 'train', 'results.csv')
if not os.path.exists(TRAIN_RESULTS_CSV):
    TRAIN_RESULTS_CSV = _res('runs', 'train', 'results.csv')

# 数据集配置
DATA_YAML = _abs('datasets', 'GarbageSorting', 'data.yaml')

# 界面素材
ASSET_DIR = _res('UIProgram', 'assets')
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
