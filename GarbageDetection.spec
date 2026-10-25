# -*- coding: utf-8 -*-
"""
PyInstaller 打包配置
------------------------------------------------
把 GarbageDetection 打成可分发的 Windows 桌面程序。

用法：
    .venv/Scripts/python.exe -m PyInstaller GarbageDetection.spec --noconfirm

产物：
    dist/GarbageDetection/GarbageDetection.exe

体积控制：
torch / ultralytics / PyQt5 三个依赖本身就很大（合计 ~1.5 GB），
因此这里用 excludes 砍掉与推理无关的模块（IPython、Jupyter、
TensorBoard、测试框架等），并关闭字节码编译与符号表。
"""

import os

# PyInstaller 的 spec 里不能用相对路径，统一转绝对
BASE = os.path.abspath(os.getcwd())

# ---------------------------------------------------------------- 资源
datas = [
    # 界面素材
    (os.path.join(BASE, 'UIProgram', 'assets'), 'UIProgram/assets'),
    # 模型权重：内置一份，保证换机器也能直接跑
    (os.path.join(BASE, 'models', 'best.pt'), 'models'),
    # 训练曲线数据，界面右侧「训练指标」面板要用
    (os.path.join(BASE, 'runs', 'train', 'results.csv'), 'runs/train'),
    # 样例图：--selftest 自检要用
    (os.path.join(BASE, 'TestFiles'), 'TestFiles'),
]

# ---------------------------------------------------------------- 排除
excludes = [
    # 交互式开发工具，运行时用不到
    'IPython', 'ipykernel', 'jupyter', 'notebook', 'nbconvert',
    'nbformat', 'jupyter_client', 'jupyter_core', 'traitlets',
    'qtconsole', 'pygments', 'parso', 'jedi',
    # 实验跟踪 / 文档 / 测试
    'tensorboard', 'torch.utils.tensorboard', 'wandb', 'sphinx',
    'docutils', 'pytest', '_pytest', 'hypothesis',
    # 图形与科学计算的死重
    'scipy', 'sklearn', 'skimage', 'IPython.display',
    # ultralytics 的可选 polars 后端（默认走 pandas），164 MB
    'polars', 'polars_runtime_32', '_polars_runtime_32',
    # onnx 的 reference 解释器（导出时才用，推理不需要）
    'onnx.reference',
    # 其它 GUI 工具链
    'tkinter', 'PyQt5.QtWebEngine', 'PyQt5.QtWebEngineWidgets',
    'PyQt5.QtMultimedia', 'PyQt5.QtBluetooth', 'PyQt5.Qt3DCore',
    'PyQt5.QtQuick', 'PyQt5.QtQml', 'PyQt5.QtDesigner',
    'PyQt5.QtTest', 'PyQt5.QtSql',
    # 其它（注意：标准库不要乱排除，torch / ultralytics 会用到
    # email、http 等模块，排除后会在运行时报 No module named；
    # distutils 更是被 setuptools 内置，排除会直接构建失败）
    'pdb', 'pydoc_data', 'lib2to3',
]

hiddenimports = [
    # ultralytics 的动态导入
    'ultralytics', 'ultralytics.models', 'ultralytics.utils',
    'ultralytics.utils.plotting', 'ultralytics.data',
    'ultralytics.engine', 'ultralytics.loss',
    'ultralytics.utils.torch_utils',
    # ONNX Runtime
    'onnxruntime', 'onnxruntime.capi.onnxruntime_pybind11_state',
    # matplotlib 由 ultralytics 的绘图模块间接引用
    'matplotlib', 'matplotlib.pyplot',
    # 项目自身的模块（PyInstaller 靠 import 图谱发现，动态引用需显式声明）
    'Config', 'UIProgram.core.detector', 'UIProgram.core.worker',
    'UIProgram.core.exporter', 'UIProgram.tools.annotator',
    'UIProgram.tools.annotator_canvas', 'UIProgram.theme', 'UIProgram.icons',
    'UIProgram.runtime_preload',
    # Qt 的 SVG 插件（界面图标依赖）
    'PyQt5.QtSvg',
]

a = Analysis(
    ['MainProgram.py'],
    pathex=[BASE],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    # 自定义 hook 目录：其中的 rthooks.dat 会替换内置的 pyi_rth_pyqt5，
    # 让它先加载 torch 再初始化 Qt，规避 OpenMP 运行库冲突
    hookspath=[os.path.join(BASE, 'packaging', 'hooks')],
    hooksconfig={},
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='GarbageDetection',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # 桌面程序不弹控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(BASE, 'build', 'app.ico'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='GarbageDetection',
)
