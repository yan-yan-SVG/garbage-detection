# -*- coding: utf-8 -*-
"""
GarbageDetection UI 包。

这里刻意不做 eager import：
`icons` / `theme` 都依赖 PyQt5，若在此处导入，
命令行工具（detect_cli.py）也会被迫加载 Qt，
进而导致 Windows 上「先加载 Qt 再加载 torch」的 OpenMP 冲突
（c10.dll 初始化失败，WinError 1114）。

需要 GUI 相关模块时按需显式导入：
    from UIProgram import icons, theme
"""
