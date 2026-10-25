# -*- coding: utf-8 -*-
"""
校验 README 中引用的代码符号是否真实存在。

从文档里抽出 `文件路径` + `类名` / `方法名` 的组合，
再到仓库里实际查一遍，避免文档写出不存在的功能。
"""
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
md = io.open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read()

# 收集仓库里所有 python 文件的内容
sources = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames
                   if d not in ('.git', '.venv', 'dist', '__pycache__',
                                'docs', 'datasets', 'runs', 'node_modules')]
    for name in filenames:
        if name.endswith('.py'):
            p = os.path.join(dirpath, name)
            try:
                sources[os.path.relpath(p, ROOT).replace('\\', '/')] = \
                    io.open(p, encoding='utf-8').read()
            except OSError:
                pass

problems = []
checked = 0

# 1. 文档里提到的 .py 文件路径
for m in re.findall(r'`([A-Za-z0-9_/]+\.py)`', md):
    if m.startswith('docs/'):
        continue
    if m not in sources:
        problems.append('文件不存在: ' + m)
    else:
        checked += 1

# 文档里会引用到但不属于本仓库的标识符：
# PyQt5 内置类、Python 内置、ER 图里的逻辑实体名、字符串里的类别名
EXTERNAL_NAMES = {
    # PyQt5
    'QImage', 'QPainter', 'QThread', 'QTimer', 'QWidget', 'QFrame',
    'QTableWidget', 'QMainWindow', 'QApplication', 'QPixmap', 'QIcon',
    'QMessageBox', 'QFileDialog', 'QPushButton', 'QSlider', 'QListWidget',
    # Python 内置
    'None', 'True', 'False', 'int', 'float', 'str', 'bool', 'list', 'dict',
    'eval', 'exec', 'print', 'len', 'open', 'super', 'type', 'Exception',
    # 键盘 / 修饰键
    'Delete', 'Backspace', 'Esc', 'Ctrl', 'Space', 'Enter',
    # 逻辑实体名（见 ER 图）
    'CLASS_META', 'DETECTION_RECORD', 'DETECTION_RESULT', 'ANNOTATION_BOX',
    'IMAGE_ASSET', 'TRAINING_SAMPLE', 'EXPORT_FILE',
    # 模块名而非类名
    'Config',
    # 类别名字符串
    'Recyclable', 'Hazardous', 'Kitchen', 'Other',
    # 其它
    'MIT', 'ONNX', 'PyTorch', 'CPU', 'GPU', 'FPS', 'P95', 'YOLO', 'Windows',
    'PyQt5', 'Python', 'CSV', 'JSON', 'Excel', 'AVX', 'UIProgram', 'LICENSE',
}

# 2. 文档里提到的类名（形如 `类名` 且以大写开头的标识符）
class_defs = set()
for path, src in sources.items():
    for m in re.finditer(r'^class\s+(\w+)', src, re.M):
        class_defs.add(m.group(1))
for name in sorted(set(re.findall(r'`([A-Z][A-Za-z0-9_]+)`', md))):
    if name in EXTERNAL_NAMES:
        continue
    if name not in class_defs:
        problems.append('类名不存在: ' + name)
    else:
        checked += 1

# 3. 文档里提到的方法名（带括号）
method_defs = set()
for path, src in sources.items():
    for m in re.finditer(r'^\s*def\s+(\w+)\s*\(', src, re.M):
        method_defs.add(m.group(1))
for name in sorted(set(re.findall(r'`(\w+)\(\)`', md))):
    if name in EXTERNAL_NAMES:
        continue
    if name not in method_defs:
        problems.append('方法不存在: ' + name)
    else:
        checked += 1

# 4. 文档里提到的测试文件名
for m in re.findall(r'`(tests/[\w/]+\.py)`', md):
    if not os.path.exists(os.path.join(ROOT, m)):
        problems.append('测试文件不存在: ' + m)
    else:
        checked += 1

# 5. 文档里提到的 packaging 文件
for m in re.findall(r'`(packaging/[\w/]+\.(?:py|dat))`', md):
    if not os.path.exists(os.path.join(ROOT, m)):
        problems.append('打包配置文件不存在: ' + m)
    else:
        checked += 1

print('扫描到 %d 个 python 源文件' % len(sources))
print('校验符号 %d 个' % checked)
if problems:
    print('\n发现 %d 个问题:' % len(problems))
    for p in problems:
        print('   - ' + p)
    sys.exit(1)
print('\n全部引用真实存在')
