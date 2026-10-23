# -*- coding: utf-8 -*-
"""
运行时预加载模块
------------------------------------------------
在导入任何 Qt 模块之前，先把 PyTorch 加载进来。

原因：Windows 上 Qt 与 PyTorch 各自捆绑了一份 OpenMP 运行库
（vcomp140.dll / libiomp5md.dll）。若先初始化 Qt 再加载 torch，
会在 `c10.dll` 初始化阶段抛出：

    OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败

解决办法是保证 torch 先于 Qt 完成加载。由于这个顺序无法在
「Qt 已初始化之后」补救，所有入口脚本（MainProgram.py、
detect_cli.py、ui_selfcheck.py 等）都应在导入 Qt 之前
`import UIProgram.runtime_preload`。
"""

try:
    import torch  # noqa: F401
except Exception as _exc:  # pragma: no cover
    _TORCH_ERROR = _exc
else:
    _TORCH_ERROR = None


def ensure_torch_loaded():
    """
    检查 torch 是否可用。

    返回 (是否可用, 错误信息)
    """
    if _TORCH_ERROR is not None:
        return False, ('PyTorch 加载失败: {}\n'
                       '若提示 DLL 初始化失败，请确认是直接运行本项目脚本，'
                       '而不是先创建 QApplication 再导入本模块。'.format(_TORCH_ERROR))
    return True, ''
