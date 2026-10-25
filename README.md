# GarbageDetection · 智能垃圾分类检测系统

> 基于 YOLOv8 的四分类垃圾目标检测桌面客户端。
> 支持图片 / 视频 / 摄像头实时检测、批量推理、结果导出与推理加速对比。

---

## 项目简介

本项目是一个自研的垃圾分类目标检测应用。前端使用 **PyQt5** 构建桌面交互界面，
后端基于 **Ultralytics YOLOv8** 目标检测模型，在自建的 2743 张垃圾图像数据集上
完成微调训练，实现可回收物 / 有害物 / 厨余物 / 其他物 四类垃圾的实时识别。

### 核心能力

| 能力 | 说明 |
| --- | --- |
| 多源输入 | 单张图片、视频文件逐帧检测、本地摄像头实时推理、目录批量检测 |
| 半自动标注 | 模型预标注 + 人工交互校正，导出 YOLO 标签补齐数据集 |
| 异步推理 | 所有耗时操作置于 `QThread` 子线程，界面全程响应不卡死 |
| 实时指标 | 单帧耗时、FPS、平均置信度、目标计数实时刷新 |
| 统计分析 | 类别占比环形图、置信度分布直方图、训练指标曲线可视化 |
| 结果导出 | 一键导出 CSV / JSON，附类别汇总统计表 |
| 推理加速 | ONNX Runtime 后端可切换，自动生成 PyTorch vs ONNX 性能对比报告 |
| 双模式运行 | 图形界面 + 命令行批处理，便于接入服务端或 CI 流程 |
| 桌面分发 | PyInstaller 打包为独立 exe，无需 Python 环境即可运行 |

---

## 界面预览

> 运行 `python MainProgram.py` 启动；截图由 `python ui_selfcheck.py` 自动生成
> 至 `reports/ui_preview.png`。

![界面预览](reports/ui_preview.png)

界面采用左（数据源 + 推理参数）/ 中（检测画布 + 结果明细）/ 右（运行指标 + 统计图表）
三栏布局：

- **左栏**：四种数据源入口、置信度 / IoU / 推理尺寸滑块、推理后端切换、导出与报告操作
- **中栏**：自适应缩放的检测画布（点击检测框与右侧表格联动高亮）、检测结果明细表
- **右栏**：目标数 / 单帧耗时 / FPS / 平均置信度四项指标、类别占比环形图、
  置信度分布直方图、训练过程 mAP 与 Precision/Recall 曲线

所有耗时操作（模型加载、图片 / 批量 / 视频检测）均在 `QThread` 子线程执行，
界面全程可响应，不出现假死。

---

## 技术栈

- **模型**: YOLOv8n (Ultralytics) · 4 类目标检测
- **界面**: PyQt5 · 自定义 QPainter 图表 · SVG 矢量图标
- **图像**: OpenCV · Pillow
- **加速**: ONNX Runtime
- **训练**: Ultralytics 训练管线 · 2743 张自标注图像 (1920/548/275)

---

## 快速开始

```bash
# 一键配置环境（创建 .venv 并装齐依赖，Windows 下可直接双击 setup.bat）
setup.bat

# 启动桌面客户端
.venv/Scripts/python.exe MainProgram.py

# 命令行批量检测
.venv/Scripts/python.exe detect_cli.py TestFiles/ --export-csv --export-json

# 导出 ONNX 并生成推理加速对比报告
.venv/Scripts/python.exe export_onnx.py

# 模型评测（复现下表的全部指标）
.venv/Scripts/python.exe eval_model.py

# 界面自检（离屏启动 + 截图，改版后快速验证布局）
.venv/Scripts/python.exe ui_selfcheck.py

# 跑单元测试
.venv/Scripts/python.exe -m pytest
```

> **为什么要用独立虚拟环境**
> 桌面视觉项目对 Python 版本、torch / opencv / PyQt5 版本组合都很敏感，
> 直接用系统 Python 容易撞版本冲突；换机器时也无法复现。
> `setup.bat` 会在项目下建 `.venv`，一劳永逸。

### 目录结构

```
GarbageDetection/
├── MainProgram.py           # 主窗口：界面组装与交互逻辑
├── Config.py                # 全局配置：路径、类别元数据、配色、默认参数
├── detect_cli.py            # 命令行检测入口（无 GUI 依赖）
├── detect_tools.py          # 图像 / 标注工具函数
├── train.py                 # 训练脚本
├── eval_model.py            # 模型评测：整体与分类别指标
├── export_onnx.py           # ONNX 导出 + 推理加速基准测试
├── ui_selfcheck.py          # 界面自检：离屏启动并截图到 reports/
├── prepare_assets.py        # 装饰素材后处理（抠图 / 裁切 / 切分）
├── setup.bat                # 一键环境配置（建 .venv 并装齐依赖）
├── pyproject.toml           # 项目元数据与依赖声明
├── tests/                   # 单元测试（pytest）
│
├── UIProgram/
│   ├── theme.py             # 设计令牌与 QSS 样式表
│   ├── icons.py             # SVG 矢量图标工厂
│   ├── runtime_preload.py   # torch 预加载（规避 Windows OpenMP 冲突）
│   ├── assets/              # 界面素材（logo / 空状态插画 / 分类图标）
│   ├── core/
│   │   ├── detector.py      # 检测器封装（PyTorch / ONNX 双后端）
│   │   ├── worker.py        # 后台推理线程
│   │   └── exporter.py      # CSV / JSON 结果导出
│   └── widgets/
│       ├── panels.py        # 画布、指标卡、结果表
│       └── charts.py        # 环形图、训练曲线、置信度直方图
│
├── models/best.pt           # 训练产出的最优权重
├── models/best.onnx         # 导出的 ONNX 模型
├── datasets/GarbageSorting/ # 数据集（images / labels / data.yaml）
├── runs/train/              # 训练日志、曲线图、results.csv
├── TestFiles/               # 测试样例
└── reports/                 # 界面截图与加速对比报告
```

---

## 模型训练

```bash
python train.py --epochs 250 --batch 16
```

训练完成后 `best.pt` 会自动同步到 `models/` 目录供 GUI 直接加载。
关键超参：`seed=42` 保证实验可复现，`cache=True` 加速数据读取，
`patience=50` 早停避免过拟合。

### 模型指标

以下数字由 `eval_model.py` 在 `best.pt` 上**实测**得出（val 548 张 / test 275 张，
imgsz=640），可一条命令复现：

```bash
.venv/Scripts/python.exe eval_model.py --split val
.venv/Scripts/python.exe eval_model.py --split test
```

| 指标 | val (548) | test (275) |
| --- | --- | --- |
| mAP@0.5 | **0.878** | **0.855** |
| mAP@0.5:0.95 | **0.595** | **0.557** |
| Precision | 0.882 | 0.816 |
| Recall | 0.778 | 0.784 |

各类别表现（val）：

| 类别 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| 可回收垃圾 Recyclable | 0.862 | 0.761 | 0.848 | 0.586 |
| 有害垃圾 Hazardous | 0.894 | 0.895 | 0.925 | 0.684 |
| 厨余垃圾 Kitchen | 0.874 | **0.658** | 0.855 | **0.495** |
| 其他垃圾 Other | 0.899 | 0.797 | 0.882 | 0.614 |

**当前瓶颈是召回率而非精确率**：Precision 普遍在 0.86~0.90，而厨余 / 可回收
两类的 Recall 明显偏低，mAP50-95 掉到 0.50 上下。混淆矩阵显示这部分漏检
主要落进了 background（完全没框出来），而非判错类别。分析见
「已知短板与优化方向」。

训练过程本身记录在 `runs/train/results.csv`，界面右侧「训练指标」面板会
实时绘制 mAP / Precision / Recall 曲线。

### 已知短板与优化方向

模型在 **170 epoch** 达到最优（配置写的 250，但提前收敛后 val 指标已回退，
继续训练只会更差）。此后的曲线显示：

- `train/box_loss` 由最低 0.837 回升到 0.844，`train/cls_loss` 同步回升
- val Recall 由峰值 0.820 跌到 0.750

即**已经出现过拟合**，因此优化方向不是「多训几轮」，而是：

1. **加强数据增强**（mosaic / mixup / copy-paste），尤其是 copy-paste
   可直接缓解小样本类别的漏检
2. **补齐弱势类别样本**：厨余类仅占 21%，且形态跨度大
3. **升级模型容量**：`yolov8n` → `yolov8s`，在同数据集上做选型对比
4. **更细的评测**：`eval_model.py` 已支持按类别输出，可直接量化每次改动收益

---

## 半自动标注工具

主界面左侧「工具 → 半自动标注」打开。它解决的是**数据集扩充**问题：
用训练好的模型给新图片做预标注，人工只负责校正，人工量通常能降到 1/5。

![标注工具](reports/annot_preview.png)

**工作流**

1. 选择待标注图片目录
2. 点「批量预标注」——模型跑一遍，框与类别自动填好
3. 人工复核：低于置信度阈值的框用**虚线**标出，优先看这些
   - 拖动框体移动、拖角点缩放
   - `1`~`4` 改判类别，`Delete` 删除误检，`Esc` 退出新建模式
   - 空白处拖拽补上漏检的框（选好类别后自动进入新建模式）
4. 「保存标签」导出标准 YOLO `.txt`，坐标归一化到 0~1，可直接喂给 `train.py`

这构成了一个闭环：**模型标注 → 人工校正 → 数据反哺模型**。
相比「纯手工标注」或「纯模型标注」，是工程上更现实的方案。

---

## 打包成桌面程序

```bash
.venv/Scripts/python.exe build_exe.py            # onedir，启动快
.venv/Scripts/python.exe build_exe.py --onefile  # 单文件，便于分发
```

产物在 `dist/`。打包时做了体积控制：排除 IPython / Jupyter / TensorBoard /
scipy / sklearn / polars 等与推理无关的模块，并内置模型权重与训练曲线数据，
**目标机器不需要装 Python**。

![打包后的程序](reports/exe_preview.png)

> 标准库不要乱排除。`email`、`http` 被排除后 torch 会报
> `No module named 'email'`；`distutils` 被排除则直接构建失败
> （setuptools 内置了它）。

打包后路径有两套概念（见 `Config.py`）：

| 目录 | 用途 | 位置 |
| --- | --- | --- |
| `RES_DIR` | 只读资源（模型、素材、曲线数据） | exe 内部 / `_internal` |
| `BASE_DIR` | 输出目录（检测结果、导出文件） | exe 旁边 |

若 exe 放在 `Program Files` 等不可写位置，输出会自动回退到
`%LOCALAPPDATA%\GarbageDetection`。

### 打包后的自检

拿到新机器上时，先跑一次自检确认环境完整：

```bash
dist\GarbageDetection\GarbageDetection.exe --selftest
```

会依次检查资源完整性、PyTorch / ONNX Runtime 是否可用、模型能否加载、
能否对样例图跑出正确结果，并打印一份可读的报告：

```
[PASS] 模型权重                         ...\models\best.pt
[PASS] PyTorch                      2.14.1+cpu
[PASS] ONNX Runtime                 1.31.0
[PASS] 模型加载                         5.4 s
[PASS] 样例推理                         fimg_1377.jpg -> 1 个目标, 115 ms
      - 厨余垃圾 56% (52,12,496,467)
结果: 全部通过
```

报告同时写入 `output/selftest_report.txt`，退出码 0 表示全部通过。
自动化场景可加 `--no-dialog` 跳过弹窗（弹窗是阻塞的）。

### 打包过程中的三个坑

打包时踩了三个互相叠加的坑，单看任何一个都不致命，叠在一起就表现为
「exe 一启动就段错误，且没有任何堆栈」。这里记录下来。

**坑一：OpenMP 运行库冲突**

Windows 上 PyQt5 与 PyTorch / ONNX Runtime 各自捆绑了一份 OpenMP 运行库，
先加载者绑定该 DLL，后加载者会因 DLL 初始化冲突而失败：

| 加载顺序 | 结果 |
| --- | --- |
| PyQt5 → torch | `OSError: [WinError 1114]`（可捕获） |
| PyQt5 → onnxruntime | **硬崩溃**，无任何堆栈 |
| torch → PyQt5 → onnxruntime | 正常 |

PyInstaller 有两处会踩雷：

- *分析阶段*：它在隔离子进程里按固定顺序导入依赖，PyQt5 恰好排在
  onnxruntime 之前 → 打包直接失败。
  解法：`build_exe.py` 在打包期间临时往 `site-packages` 塞一个 `.pth`，
  让每个子进程启动时先加载 onnxruntime，打包结束自动移除。
- *运行阶段*：内置的 `pyi_rth_pyqt5` 会在主脚本之前 `import PyQt5.QtCore`，
  抢先绑定了 Qt 那份 OpenMP，主脚本里的 torch 就再也加载不上了。
  解法：`packaging/hooks/` 提供同名替换版，先加载 torch 再初始化 Qt。

**坑二：MSVC 运行时版本太旧**

PyInstaller 收集依赖时会把某个包自带的 `msvcp140.dll`（实测是 14.14，
VS2017 时代）打进 `_internal/`，而 torch 2.14 / Qt 需要 14.3x 以上。
新旧混用会在加载原生扩展时直接访问冲突（`0xc0000005`），
而且报错的**故障模块指向 msvcp140.dll**，极易误判方向。

解法：打包完成后用系统那份（Windows 10/11 自带且随更新升级）覆盖，
`build_exe.py` 的 `_fix_msvc_runtime()` 负责这件事。

**坑三：torchvision 的 C 扩展没进包**

torchvision 不是用普通 `import` 加载扩展的，而是运行时按路径调用
`torch.ops.load_library()`，静态分析发现不了，于是 `_C_stable.pyd`
及其依赖全部缺失。后果是 torchvision 的算子没有注册，一加载模型就报：

```
operator torchvision::nms does not exist
```

ultralytics 的后处理依赖 `torchvision.ops.nms`，所以模型直接加载失败。

解法：`packaging/hooks/hook-torchvision.py` 显式把包目录下的
`.pyd` / `.dll` 收进包（注意 `collect_dynamic_libs` 只会收 `.dll`，
扩展模块必须自己 glob）。

---

## 推理加速对比

```bash
python export_onnx.py          # 导出 ONNX + 跑基准测试
```

脚本会导出 ONNX 模型，在同一批测试图上对比两种后端的**纯前向延迟**
（预处理不计入计时，两端口径一致），并额外校验两个后端的输出一致性。

本机实测（30 张测试图，CPU 推理，输入尺寸 640）：

| 后端 | 平均延迟 | P95 | 吞吐量 |
| --- | --- | --- | --- |
| PyTorch (best.pt) | 75.91 ms | 83.75 ms | 13.2 FPS |
| ONNX Runtime | **53.11 ms** | **59.40 ms** | **18.8 FPS** |

- ONNX Runtime 平均延迟降低 **30.0%**，吞吐提升至 **1.43×**
- **输出一致性校验**：两个后端原始预测张量最大绝对误差 `8.70e-03`（浮点误差量级），
  端到端检测结果完全一致 —— 类别、置信度、检测框坐标逐像素相同，
  可在界面上一键切换后端而不影响检测效果

完整报告见 [`reports/benchmark.md`](reports/benchmark.md)。

> 说明：纯 CPU 环境下 ONNX 的收益有限，其主要价值在于 GPU 部署
> （TensorRT / CUDA Execution Provider）与移动端（NNAPI / CoreML）场景；
> 本项目通过双后端可切换设计，保证换部署环境时业务代码零改动。

---

## 关键设计说明

### 1. 全部路径基于 `__file__` 推导

项目可在任意目录下启动，不依赖当前工作目录。数据集会话配置
`data.yaml` 使用相对路径 `path: .`，整体拷贝不会失效。

### 2. UI 与推理逻辑完全解耦

`UIProgram/core/detector.py` 不依赖任何 Qt 代码，可独立用于
脚本、服务器或 CI 流水线；GUI 层通过信号接收结果。

### 3. 图表自绘而非引入 matplotlib

环形图、训练曲线、置信度直方图全部用 `QPainter` 实现，
启动快、无额外依赖，且样式与界面主题完全统一。

### 4. 标注解析不使用 `eval()`

原始实现用 `eval()` 解析 YOLO 标注文件，存在任意代码执行风险，
现改为安全的 `float()` 解析。

### 5. 双后端预处理完全对齐

PyTorch 与 ONNX 两条推理链路共用同一套 letterbox 预处理与坐标还原逻辑，
因此切换后端不会改变检测结果（已通过逐像素比对验证）。

### 6. Windows 上 torch 与 PyQt5 的加载顺序

Qt 与 PyTorch 各自打包了一份 OpenMP 运行库，若先加载 Qt 再加载 torch，
`c10.dll` 初始化会失败（`WinError 1114`）。项目在入口处统一先导入 torch，
并在 `UIProgram/runtime_preload.py` 中避免 eager import，防止命令行工具被拖入 Qt 依赖。

### 7. 环境隔离

项目自带 `setup.bat` 与 `pyproject.toml`，在仓库内创建独立 `.venv`。
不依赖系统 Python 的原因：torch / opencv / PyQt5 对版本组合敏感，
且换机器时需要能一键复现。

### 8. 自动化测试

`tests/` 下 33 个用例覆盖最容易悄悄算错的几处：

- YOLO 归一化坐标 ↔ 像素坐标的往返转换（多种分辨率）
- letterbox 的缩放与补边方向
- 按类别做 NMS（不同类别的重叠目标不应互相抑制）
- 标注文件解析不执行任意代码（锁定住不再用 `eval()`）
- CSV / JSON 导出的字段、编码与路径泄漏检查

```bash
.venv/Scripts/python.exe -m pytest
```

---

## 快捷键

| 快捷键 | 功能 |
| --- | --- |
| `Ctrl+O` | 打开图片 |
| `Ctrl+E` | 导出检测结果 |

---

## 许可

数据集与预训练权重遵循各自原始许可；本项目代码部分采用 MIT License。
详见 [LICENSE](LICENSE)。
