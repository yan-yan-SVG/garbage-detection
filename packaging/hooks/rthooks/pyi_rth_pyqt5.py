# -*- coding: utf-8 -*-
"""
替换 PyInstaller 内置的 pyi_rth_pyqt5
------------------------------------------------
**加载顺序：先 torch，再 Qt。**

为什么必须这样
--------------
Windows 上 PyQt5 与 PyTorch 各自捆绑了一份 OpenMP 运行库，
先加载者绑定该 DLL，后加载者会因 DLL 初始化冲突而失败：

- PyQt5 先 -> torch 报 ``OSError: [WinError 1114]``（可捕获，但模型加载不了）
- PyQt5 先 -> onnxruntime 直接**硬崩溃**（无堆栈）

而 PyInstaller 内置的 ``pyi_rth_pyqt5`` 会在主脚本之前 import
``PyQt5.QtCore``，抢先绑定了 Qt 那份 OpenMP。主脚本里的
``UIProgram/runtime_preload`` 这时再加载 torch 就已经晚了 ——
表现为打包出来的 exe 一启动就报模型加载失败。

本文件是内置 ``pyi_rth_pyqt5`` 的等价实现，唯一的差别是
**开头先把 torch 加载进来**，让 Qt 之后绑定的是 torch 已经
初始化好的那份 OpenMP，两者便能共存。

本文件通过 ``packaging/hooks/rthooks.dat`` 注册为 PyQt5 的
runtime hook（用户 hook 目录优先，内置的同名 hook 会被跳过）。
"""

import os
import sys


def _preload_torch():
    """把 torch / onnxruntime 抢在 Qt 之前加载。"""
    try:
        import torch  # noqa: F401
    except Exception:
        pass
    try:
        import onnxruntime.capi  # noqa: F401
    except Exception:
        pass


def _setup_qt_paths():
    """内置 pyi_rth_pyqt5 的等价逻辑：设定 Qt 的插件与 DLL 搜索路径。"""
    from _pyi_rth_utils import is_macos_app_bundle  # noqa: F401
    from _pyi_rth_utils import qt as qt_rth_utils

    # 保证程序里只有一套 Qt 绑定
    try:
        qt_rth_utils.ensure_single_qt_bindings_package("PyQt5")
    except Exception:
        pass

    meipass = getattr(sys, '_MEIPASS', '')
    pyqt_path = os.path.join(meipass, 'PyQt5', 'Qt5')
    if not os.path.isdir(pyqt_path):
        pyqt_path = os.path.join(meipass, 'PyQt5', 'Qt')

    os.environ['QT_PLUGIN_PATH'] = os.path.join(pyqt_path, 'plugins')
    os.environ['QML2_IMPORT_PATH'] = os.path.join(pyqt_path, 'qml')

    if sys.platform.startswith('win'):
        # 让 QtNetwork 能找到随包收集的 OpenSSL DLL
        try:
            from _pyi_rth_utils import prepend_path_to_environment_variable
            prepend_path_to_environment_variable(meipass, 'PATH')
        except Exception:
            pass

    # 生成内嵌的 qt.conf（conda 安装的 PyQt5 需要这一步）
    try:
        qt_rth_utils.create_embedded_qt_conf("PyQt5", pyqt_path)
    except Exception:
        pass


_preload_torch()
_setup_qt_paths()
