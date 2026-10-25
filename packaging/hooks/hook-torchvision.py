# -*- coding: utf-8 -*-
"""
torchvision 的打包钩子
------------------------------------------------
PyInstaller 官方没有 torchvision 的 hook，导致其 C++ 扩展没有被收进包里。

原因：torchvision 不是用普通的 ``import torchvision._C_stable`` 加载扩展的，
而是运行时按路径调用 ``torch.ops.load_library()``：

    # torchvision/extension.py
    if _load_library("_C_stable"):
        ...

这种「按路径加载原生库」的方式静态分析发现不了，
于是 ``_C_stable.pyd`` 及其依赖的 DLL 全部缺失。
后果是 torchvision 的算子没有注册，调用 NMS 时报：

    operator torchvision::nms does not exist

ultralytics 的后处理依赖 torchvision.ops.nms，所以一加载模型就会失败。

这里把 torchvision 包目录下的原生扩展与 DLL 显式收集进包，
它们会被放到 _internal/torchvision/ 下，正好是
``_get_extension_path()`` 运行时查找的位置。
"""

import glob
import os

from PyInstaller.utils.hooks import collect_dynamic_libs

# torchvision 包目录下的原生扩展与 DLL。
# 注意：collect_dynamic_libs 只会收 .dll，扩展模块（.pyd）不在其中，
# 必须显式 glob，否则 _C_stable.pyd 仍然缺失。
try:
    import torchvision
    tv_dir = os.path.dirname(os.path.abspath(torchvision.__file__))
except Exception:  # pragma: no cover
    tv_dir = ''

binaries = collect_dynamic_libs('torchvision')

if tv_dir:
    for pattern in ('*.pyd', '*.dll', '*.so', '*.dylib'):
        for path in glob.glob(os.path.join(tv_dir, pattern)):
            binaries.append((path, 'torchvision'))

