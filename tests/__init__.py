# -*- coding: utf-8 -*-
"""
核心逻辑单元测试

覆盖项目中「最容易悄悄算错」的几处：
- YOLO 归一化坐标 <-> 像素坐标 的往返转换
- letterbox 的缩放与坐标还原
- 按类别做 NMS（不同类别的重叠目标不应互相抑制）
- 标注文件的安全解析（不依赖 eval）
- CSV / JSON 导出格式

运行：
    .venv/Scripts/python.exe -m pytest
"""
