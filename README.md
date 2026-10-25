# GarbageDetection · 智能垃圾分类检测系统

> 基于 YOLOv8 的四分类垃圾目标检测桌面客户端（PyQt5）。
> 覆盖「图片 / 视频 / 摄像头 / 批量目录」四种推理入口、ONNX Runtime 加速后端、
> 半自动标注工具与一键桌面打包的完整工程化实现。

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyQt5](https://img.shields.io/badge/PyQt5-5.15-41CD52?logo=qt&logoColor=white)](https://pypi.org/project/PyQt5/)
[![Ultralytics](https://img.shields.io/badge/YOLOv8-ultralytics-FF6D00?logo=github&logoColor=white)](https://docs.ultralytics.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

| 指标 | 验证集 (548 张) | 测试集 (275 张) |
| :--- | :--- | :--- |
| mAP@0.5 | **0.878** | **0.855** |
| mAP@0.5:0.95 | **0.595** | **0.557** |
| Precision | 0.882 | 0.816 |
| Recall | 0.778 | 0.784 |

> 全部数字由 `eval_model.py` 在 `best.pt` 上实测得出，可用一条命令复现（见 [模型评测](#5-模型评测)）。

---

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 快速开始](#2-快速开始)
  - [2.1 环境要求](#21-环境要求)
  - [2.2 一键配置环境](#22-一键配置环境)
  - [2.3 手动配置环境](#23-手动配置环境)
  - [2.4 配置文件说明](#24-配置文件说明)
  - [2.5 启动方式](#25-启动方式)
  - [2.6 本地访问地址](#26-本地访问地址)
  - [2.7 常见启动报错与解决](#27-常见启动报错与解决)
- [3. 界面总览](#3-界面总览)
- [4. 功能模块详解](#4-功能模块详解)
  - [4.1 主窗口 MainWindow](#41-主窗口-mainwindow)
  - [4.2 检测画布 ImageCanvas](#42-检测画布-imagecanvas)
  - [4.3 结果明细表 ResultTable](#43-结果明细表-resulttable)
  - [4.4 指标卡 StatTile](#44-指标卡-stattile)
  - [4.5 图表组件](#45-图表组件)
  - [4.6 检测核心 Detector](#46-检测核心-detector)
  - [4.7 后台线程 DetectionWorker](#47-后台线程-detectionworker)
  - [4.8 结果导出 exporter](#48-结果导出-exporter)
  - [4.9 半自动标注工具](#49-半自动标注工具)
  - [4.10 图标与主题](#410-图标与主题)
- [5. 模型评测](#5-模型评测)
- [6. 系统架构](#6-系统架构)
- [7. 数据模型](#7-数据模型)
- [8. 核心业务流程](#8-核心业务流程)
- [9. 界面功能截图集](#9-界面功能截图集)
- [10. 命令行与 API 文档](#10-命令行与-api-文档)
- [11. 目录结构](#11-目录结构)
- [12. 数据集与模型](#12-数据集与模型)
- [13. 测试](#13-测试)
- [14. 部署与打包](#14-部署与打包)
- [15. 常见问题 FAQ](#15-常见问题-faq)
- [16. 许可](#16-许可)

---

## 1. 项目简介

这是一个**可以独立讲清楚**的桌面视觉项目：从数据集、模型训练、推理加速到界面交付全流程自建。

**它解决什么**：把一张随手拍的垃圾照片丢进去，自动告诉你「这是厨余垃圾，置信度 89%」，
并且给出可以导出的结构化数据。

**技术特点**

| 维度 | 实现 |
| :--- | :--- |
| 模型 | Ultralytics YOLOv8n，4 分类（可回收 / 有害 / 厨余 / 其他） |
| 界面 | PyQt5，纯 Layout 架构（无 `.ui` 文件），QPainter 自绘全部图表 |
| 加速 | ONNX Runtime 双后端，预处理与 PyTorch 完全对齐，输出逐像素一致 |
| 交互 | 所有耗时操作在 `QThread` 子线程执行，界面全程不卡死 |
| 数据 | 2743 张图 / 3925 个标注框，自带半自动标注工具形成数据闭环 |
| 交付 | PyInstaller 一键打包为独立 exe，目标机器无需安装 Python |

---

## 2. 快速开始

### 2.1 环境要求

| 项目 | 要求 | 说明 |
| :--- | :--- | :--- |
| 操作系统 | Windows 10 / 11 | 打包与运行验证均在 Windows 上完成 |
| Python | 3.10 ~ 3.13 | 推荐 3.12；**不要**用 3.9 以下 |
| 内存 | ≥ 8 GB | 加载 torch + 界面约占 1.5 GB |
| 硬盘 | ≥ 3 GB | 依赖约 1.2 GB，打包产物约 750 MB |
| 显卡 | 非必需 | 默认 CPU 推理；GPU 可选，见 [GPU 训练](#23-手动配置环境) |

> ⚠️ **强烈建议使用项目自带的 `.venv` 虚拟环境。**
> 桌面视觉项目对 Python 版本、torch / opencv / PyQt5 的版本组合都很敏感，
> 直接用系统 Python 极易撞版本冲突；换机器时也需要能一键复现。

### 2.2 一键配置环境

**Windows（推荐）**

```bash
# 双击即可，或在命令行执行
setup.bat
```

脚本会依次完成：定位可用 Python → 在项目下创建 `.venv` → 安装依赖 → 环境自检。

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.3 手动配置环境

如果需要自己控制每一步：

```bash
# 1. 创建虚拟环境
python -m venv .venv

# 2. 激活（Windows CMD）
.venv\Scripts\activate
#    （Windows PowerShell）
.venv\Scripts\Activate.ps1
#    （macOS / Linux）
source .venv/bin/activate

# 3. 安装 CPU 版 torch（体积小很多，够用于推理与轻量训练）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. 安装其余依赖
pip install -r requirements.txt

# 5. 验证
python -c "import torch, ultralytics, cv2, PyQt5; print('ok', torch.__version__)"
```

<details>
<summary><b>▸ GPU 版 torch 安装（可选）</b></summary>

先按 <https://pytorch.org/get-started/locally/> 的官方指引装好对应 CUDA 版本的 torch，
然后再执行 `pip install -r requirements.txt`（此时 pip 会识别到 torch 已存在并跳过）。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
</details>

### 2.4 配置文件说明

项目有 **4 个** 关键配置文件，位置与作用如下：

#### `Config.py` — 全局配置中心

所有路径都基于 `__file__` 推导，与当前工作目录无关，因此可以从任意目录启动。

```python
# Config.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # 项目根目录

MODEL_PATH       = _abs('models', 'best.pt')              # 模型权重
SAVE_DIR         = _abs('save_data')                      # 检测结果输出
EXPORT_DIR       = _abs('exports')                        # 导出文件
TRAIN_RESULTS_CSV= _abs('runs', 'train', 'results.csv')   # 训练曲线数据
DATA_YAML        = _abs('datasets', 'GarbageSorting', 'data.yaml')
ASSET_DIR        = _abs('UIProgram', 'assets')             # 界面素材

# 类别定义：下标即模型 class id，顺序不可调整
CLASSES = [
    {'key': 'recyclable', 'zh': '可回收垃圾', 'en': 'Recyclable', 'color': '#2563EB'},
    {'key': 'hazardous',  'zh': '有害垃圾',   'en': 'Hazardous',  'color': '#DC2626'},
    {'key': 'kitchen',    'zh': '厨余垃圾',   'en': 'Kitchen',    'color': '#16A34A'},
    {'key': 'other',      'zh': '其他垃圾',   'en': 'Other',      'color': '#EA580C'},
]

DEFAULT_CONF = 0.25    # 默认置信度阈值
DEFAULT_IOU  = 0.45    # 默认 NMS IoU
DEFAULT_IMGSZ= 640     # 默认推理尺寸
```

> 🔒 **关键约定**：`Config.CLASSES` 的**下标就是模型的 class id**，
> 与训练时的 `data.yaml` 中的 `names` 顺序严格对应。调整顺序会让模型输出全部错乱。

#### `datasets/GarbageSorting/data.yaml` — 数据集配置

```yaml
path: .                    # 注意：ultralytics 按「当前工作目录」解析此项
train: images/train        # 1920 张
val: images/val            # 548 张
test: images/test          # 275 张
nc: 4
names: ['Recyclable', 'Hazardous', 'Kitchen', 'Other']
```

> ⚠️ `path` 字段不能直接写相对路径。`train.py` 会在运行时调用
> `resolve_data_yaml()` 生成 `runs/data.resolved.yaml`（`path` 为绝对路径），
> 保证在任意目录下执行训练都能找到图片。

#### `requirements.txt` — 依赖清单

```
torch>=1.13.0          torchvision>=0.14.0        ultralytics>=8.1.0
opencv-python>=4.8.0   pillow>=10.0.0             numpy>=1.24.0
PyQt5>=5.15.0          pyyaml>=6.0                pandas>=2.0.0
onnx>=1.14.0           onnxruntime>=1.16.0
```

> `torch` 默认装 CPU 版；如需 GPU 请单独安装（见 [2.3](#23-手动配置环境)）。
> 图表全部用 QPainter 自绘，**不需要** matplotlib 作为 GUI 依赖。

#### `pyproject.toml` — 项目元数据

声明项目信息、依赖、`garbage-detect` 命令行入口与 pytest 配置，支持 `pip install -e .` 以可编辑模式安装。

### 2.5 启动方式

#### 开发模式（直接跑源码）

```bash
# Windows
.venv\Scripts\python.exe MainProgram.py

# macOS / Linux
.venv/bin/python MainProgram.py
```

#### 生产构建（打包成独立 exe）

```bash
.venv/Scripts/python.exe build_exe.py            # onedir，启动快
.venv/Scripts/python.exe build_exe.py --onefile  # 单文件，便于分发
```

产物在 `dist/`，目标机器**不需要安装 Python**。详见 [部署与打包](#14-部署与打包)。

#### 部署自检（验证打包产物是否完好）

```bash
dist\GarbageDetection\GarbageDetection.exe --selftest
```

#### 命令行批处理（无 GUI 依赖，可接入 CI）

```bash
.venv/Scripts/python.exe detect_cli.py TestFiles/ --export-csv --export-json
```

### 2.6 本地访问地址

> 本项目是 **PyQt5 桌面应用**，不是 Web 服务，因此**不监听任何 HTTP 端口**，
> 也就没有 `http://localhost:xxxx` 这类访问地址。

「访问入口」就是下面这几个：

| 入口 | 地址 / 方式 |
| :--- | :--- |
| 图形界面 | 启动 `MainProgram.py` 后弹出的窗口（默认 1456×1031） |
| 命令行 | `detect_cli.py <输入路径>`，结果打印到终端 |
| 结果文件 | `save_data/`（标注图、视频）、`exports/`（CSV / JSON） |
| 自检报告 | `output/selftest_report.txt`（打包版）或项目根目录 |

> **多显示器提示**：窗口会按**鼠标所在屏幕**居中，避免在多屏环境下开到屏幕外。
> 如果鼠标停在副屏，窗口就会出现在副屏上——这是刻意设计，不是 Bug。

### 2.7 常见启动报错与解决

<details>
<summary><b>① <code>ModuleNotFoundError: No module named 'ultralytics'</code></b></summary>

**原因**：没有在项目虚拟环境里运行。

**解决**：

```bash
# 确认解释器路径，应该指向项目内的 .venv
.venv\Scripts\python.exe -c "import sys; print(sys.executable)"
```

输出不是 `.venv\...` 就说明用错了解释器。Windows 上也可以直接双击 `setup.bat` 重新配置。
</details>

<details>
<summary><b>② <code>OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败</code></b></summary>

**原因**：Windows 上 Qt 与 PyTorch 各自捆绑了一份 OpenMP 运行库，
先加载者绑定该 DLL，后加载的一方会因为 DLL 初始化冲突而失败。

**解决**：项目已在入口处统一**先导入 torch 再导入 PyQt5**（见 `UIProgram/runtime_preload.py`）。
如果你自己写了新的入口脚本，请保持这个顺序：

```python
from UIProgram.runtime_preload import ensure_torch_loaded   # 必须最先
ensure_torch_loaded()

from PyQt5.QtWidgets import QApplication                    # 其次
```

报错信息里如果出现 `c10.dll`，就是这个原因。
</details>

<details>
<summary><b>③ <code>operator torchvision::nms does not exist</code></b></summary>

**原因**：torchvision 的 C++ 扩展没有被正确加载，算子未注册。
ultralytics 的后处理依赖 `torchvision.ops.nms`，所以会直接失败。

**解决**：

```bash
pip install --force-reinstall torchvision
```

若是在**打包后的 exe** 里出现，说明打包时漏收了扩展，需要重新打包（见 [14.3](#143-打包过程中的三个坑)）。
</details>

<details>
<summary><b>④ <code>FileNotFoundError: 未找到 ONNX 模型</code></b></summary>

**原因**：界面里把推理后端切到了 ONNX，但还没有导出过 `.onnx` 文件。

**解决**：先导出 ONNX 模型

```bash
.venv/Scripts/python.exe export_onnx.py
```

或者把界面左下角的「推理后端」下拉框切回 `PyTorch (best.pt)`。
</details>

<details>
<summary><b>⑤ 窗口不显示 / 跑到屏幕外</b></summary>

**原因**：多显示器环境下 Qt 的默认行为。

**解决**：项目已处理——窗口会按鼠标所在屏幕居中。若仍有问题，把鼠标移到目标屏幕再启动即可。
</details>

<details>
<summary><b>⑥ 批量检测提示「所选目录中没有可检测的图片」</b></summary>

**原因**：批量目录只识别 `jpg / jpeg / png / bmp / webp` 五种扩展名。

**解决**：确认文件扩展名正确；`.JPG`（大写）也支持，因为代码里做了 `.lower()`。
</details>

<details>
<summary><b>⑦ 摄像头无法打开 / 画面黑屏</b></summary>

**原因**：摄像头被其他程序占用，或设备索引不对。

**解决**：

- 关闭可能占用摄像头的软件（会议软件、浏览器标签页等）
- 界面上的「实时摄像头」按钮会按 `0 → 1 → 2` 依次尝试设备索引
- 可以在系统「设备管理器 → 摄像头」里确认设备状态
</details>

<details>
<summary><b>⑧ 训练时找不到数据集 / <code>path</code> 解析错误</b></summary>

**原因**：ultralytics 解析 `data.yaml` 的 `path` 时是相对**当前工作目录**的。

**解决**：始终用 `train.py` 启动训练（它会生成 `runs/data.resolved.yaml`），不要直接 `yolo train data=...`。
</details>

---

## 3. 界面总览

主窗口采用经典的三栏布局：**左侧操作栏**（数据源与参数）、**中间画布 + 结果表**、
**右侧指标面板**（实时统计与训练曲线）。

![主界面总览](docs/images/01-home.png)

> **图 1｜主界面首页（空状态）。** 顶栏右侧显示当前模型信息 `YOLOv8n · 5.9 MB · PyTorch (best.pt)`；
> 左侧栏依次是「数据源」（单张图片 / 视频文件 / 实时摄像头 / 批量目录）、
> 「检测参数」（置信度阈值、NMS IoU、推理尺寸）、「推理后端」、「操作」与「工具」；
> 中间是检测画布（未载入时显示空状态插画）与检测结果明细表；
> 右侧四张指标卡、类别分布环形图、置信度分布直方图与训练指标曲线均为 QPainter 自绘。

界面还提供离屏自检截图能力：

```bash
.venv/Scripts/python.exe ui_selfcheck.py     # 输出到 reports/ui_preview.png
```

![离屏自检截图](docs/images/09-ui-preview.png)

> **图 2｜`ui_selfcheck.py` 生成的界面快照。** 改版后可用它快速验证布局有没有错位。
> 注意 Windows 上必须使用 `windows` 平台插件，`offscreen` 模式不渲染字体。

---

## 4. 功能模块详解

### 4.1 主窗口 MainWindow

**文件**：`MainProgram.py` · **类**：`MainWindow(QMainWindow)`

整个界面的组装与交互中枢。它不写任何推理逻辑，只负责**布局、信号连接、状态分发**。

| 方法 | 职责 | 关键点 |
| :--- | :--- | :--- |
| `__init__()` | 创建全部子控件，连接信号 | 模型加载放在 `_load_model_async()`，不阻塞窗口显示 |
| `_build_header()` | 顶栏：logo + 标题 + 模型信息徽章 | 徽章在 `_on_model_loaded()` 里回填 |
| `_build_sidebar()` | 左栏：数据源 / 参数 / 后端 / 操作 / 工具 | 滑块统一用整数 + scale 换算 |
| `_build_main_area()` | 中栏：画布 + 结果表 | |
| `_build_stats_panel()` | 右栏：指标卡 + 三张图表 | |
| `_center_on_screen()` | 按鼠标所在屏幕居中 | 修复多显示器下窗口开到屏幕外的问题 |
| `_make_slider(lo, hi, value, step, scale)` | 构造滑块 | 小数区间不能直接 `int()` 取整，会丢精度 |
| `open_image()` / `open_video()` / `toggle_camera()` / `open_batch()` | 四个数据源入口 | 统一走 `_start_worker()` |
| `_start_worker(task, source, ...)` | 启动检测线程 | 所有耗时操作的唯一入口 |
| `_on_result(result, annotated)` | 接收单次检测结果 | 更新画布、结果表、四张指标卡 |
| `_update_metrics(result)` | 刷新运行指标 | 检测目标 / 单帧耗时 / 实时帧率 / 平均置信度 |
| `_update_distribution(result)` | 刷新类别分布与置信度分布 | |
| `export_results()` | 导出 CSV / JSON | 附带类别汇总表 |
| `open_annotator()` | 打开半自动标注工具 | **复用已加载的模型实例**，不重复加载权重 |
| `run_benchmark()` | 后台跑 ONNX 导出 + 基准对比 | 用 `QTimer` 延迟到事件循环空闲时再启动 |
| `closeEvent(event)` | 关闭时停线程、关子窗口 | |

**数据流：一次图片检测的完整路径**

```python
# MainProgram.py
def open_image(self):
    path, _ = QFileDialog.getOpenImageName(self, '选择图片', Config.BASE_DIR)
    if path:
        self._start_worker('image', path)

def _start_worker(self, task, source, save_video=False, video_output=None):
    worker = DetectionWorker(self.detector, task=task, source=source,
                             save_video=save_video, video_output=video_output)
    worker.result_ready.connect(self._on_result)        # 单图 / 单帧
    worker.batch_progress.connect(self._on_batch_progress)
    worker.batch_finished.connect(self._on_batch_finished)
    worker.video_progress.connect(self._on_video_progress)
    worker.video_finished.connect(self._on_video_finished)
    worker.failed.connect(self._on_failed)
    self.worker = worker
    worker.start()                                     # 真正在子线程跑

def _on_result(self, result, annotated):
    self.canvas.set_image(annotated)                   # 画布显示标注图
    self.table.set_results(result.records)             # 结果表
    self._update_metrics(result)                       # 四张指标卡
    self._update_distribution(result)                  # 环形图 + 直方图
    self._update_fps()
```

### 4.2 检测画布 ImageCanvas

**文件**：`UIProgram/widgets/panels.py` · **类**：`ImageCanvas(QFrame)`

负责显示带检测框的图像，并支持「点选目标 → 右侧联动」的交互。

```python
# UIProgram/widgets/panels.py
class ImageCanvas(QFrame):
    """检测画布：显示标注后的图像，并对外发出目标点选事件。"""

    target_clicked = pyqtSignal(int)   # 被点中的目标序号，-1 表示点空白

    def set_image(self, qpixmap):       # 设置要显示的图像
        ...
    def set_marks(self, records):       # 在图像上绘制检测框与标签
        ...
```

内部通过 `cv_to_qpixmap()` 把 OpenCV 的 BGR ndarray 转成 QPixmap：

```python
def cv_to_qpixmap(cvimg):
    """BGR ndarray -> QPixmap（OpenCV 是 BGR，Qt 是 RGB，通道要换）"""
    rgb = cv2.cvtColor(cvimg, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img)
```

> ⚠️ 这一步**不能**用 `QImage` 直接包 BGR 数据——通道顺序错了会导致红蓝互换。

### 4.3 结果明细表 ResultTable

**文件**：`UIProgram/widgets/panels.py` · **类**：`ResultTable(QTableWidget)`

表格列为：`# / 类别 / 置信度 / 坐标 (x1,y1,x2,y2) / 耗时`。

```python
class ResultTable(QTableWidget):
    """检测结果明细表。"""

    def set_results(self, records):
        """填入 DetectionRecord 列表；点击行会通知画布高亮对应目标。"""
```

置信度用**类别色**着色，与画布上的框颜色一一对应，视觉上可以直接对上。

### 4.4 指标卡 StatTile

**文件**：`UIProgram/widgets/panels.py` · **类**：`StatTile(QFrame)`

右侧四张指标卡的基础组件：一个大数字 + 一个说明文字。

| 卡片 | 数据来源 | 说明 |
| :--- | :--- | :--- |
| 检测目标 | `DetectionResult.count` | 当前帧 / 当前批次的目标总数 |
| 单帧耗时 | `DetectionResult.inference_ms` | 毫秒 |
| 实时帧率 | 由 `QTimer` 按时间差计算 | FPS |
| 平均置信度 | 所有 `record.confidence` 的均值 | 百分比 |

### 4.5 图表组件

**文件**：`UIProgram/widgets/charts.py` · 三个类，全部用 `QPainter` 自绘（不引入 matplotlib 运行时依赖）

| 类 | 用途 | 实现要点 |
| :--- | :--- | :--- |
| `ClassDonutChart(QWidget)` | 类别占比环形图 | `drawArc` 画扇区，中心显示总数；下方并排 4 个类别图标 |
| `TrainingCurveChart(QWidget)` | 训练指标曲线 | 从 `runs/train/results.csv` 读取，画 mAP@0.5 与 mAP@0.5:0.95 两条曲线，epoch 为横轴 |
| `ConfidenceHistogram(QWidget)` | 置信度分布直方图 | 按 0.1 分桶统计 `record.confidence` |

> 为什么要自绘？matplotlib 体积大、初始化慢、还会在打包时引入一整套
> font cache 与 backend 依赖。三个图表的核心需求（扇区、折线、柱状）
> 用 `QPainter` 几十行就能实现，打包体积与启动速度都更友好。

### 4.6 检测核心 Detector

**文件**：`UIProgram/core/detector.py` · **类**：`Detector`

推理的**唯一入口**，屏蔽 PyTorch / ONNX 两种后端的差异。

```python
class Detector:
    def __init__(self, model_path, conf=0.25, iou=0.45, imgsz=640,
                 backend='torch', device=None):
        """
        model_path : 模型路径（.pt 或 .onnx）
        conf       : 置信度阈值
        iou        : NMS 的 IoU 阈值
        imgsz      : 推理尺寸（正方形 letterbox 的边长）
        backend    : 'torch' | 'onnx'
        """
```

| 方法 | 返回值 | 说明 |
| :--- | :--- | :--- |
| `load()` | `self` | 加载并**预热一次**模型，消除首次推理的额外开销 |
| `update_params(conf, iou, imgsz)` | `None` | 界面滑块实时改参数，不重建模型 |
| `detect(source, source_name)` | `(DetectionResult, annotated_bgr)` | 对单张图片执行检测 |
| `_detect_torch(source, source_name)` | 同上 | PyTorch 后端 |
| `_detect_onnx(source, source_name)` | 同上 | ONNX Runtime 后端 |
| `class_counts()`（在 `DetectionResult` 上） | `{class_id: 数量}` | 类别分布统计 |

**预处理统一，是双后端能对齐的关键：**

```python
# UIProgram/core/detector.py
def _detect_torch(self, source, source_name):
    """
    预处理统一由本模块完成（正方形 letterbox），再交给 ultralytics，
    这样切换到 ONNX 后端时输入完全一致，两种后端的检测结果可直接对比。
    """
    h, w = image.shape[:2]
    padded, ratio, (dw, dh) = _letterbox(image, self.imgsz)

    results = self._model(padded, conf=self.conf, iou=self.iou,
                          imgsz=self.imgsz, verbose=False)[0]

    for i, (box, cls, cf) in enumerate(zip(xyxy, clss, confs)):
        # ultralytics 返回的是 letterbox 后图像上的坐标，这里还原到原图
        x1 = (box[0] - dw) / ratio
        y1 = (box[1] - dh) / ratio
        x2 = (box[2] - dw) / ratio
        y2 = (box[3] - dh) / ratio
```

**NMS 是按类别做的**——不同类别的重叠目标不应该互相抑制：

```python
def _nms(detections, iou_threshold):
    """
    detections: [(x1, y1, x2, y2, conf, class_id), ...]
    同一类别内做 NMS，不同类别之间互不影响。
    """
```

### 4.7 后台线程 DetectionWorker

**文件**：`UIProgram/core/worker.py` · **类**：`DetectionWorker(QThread)`

把四类任务统一到一个线程里，避免重复代码。

| 信号 | 签名 | 何时发出 |
| :--- | :--- | :--- |
| `result_ready` | `(DetectionResult, annotated_bgr)` | 单图检测完成 / 视频单帧 |
| `batch_progress` | `(done, total, current_name)` | 批量检测每张图 |
| `batch_finished` | `([DetectionResult], elapsed_seconds)` | 批量检测结束 |
| `video_progress` | `(current_frame, total_frames)` | 视频逐帧推进 |
| `video_finished` | `(saved_path)` | 视频处理并保存完毕 |
| `failed` | `(error_message)` | 出错（带 3 层调用栈） |

```python
class DetectionWorker(QThread):
    def __init__(self, detector, task='image', source=None,
                 save_video=False, video_output=None, parent=None):
        """
        task : 'image' | 'batch' | 'video' | 'camera'
        """
    def stop(self):
        """置停止标志，批量/视频任务会在下一张图或下一帧检查到并退出。"""
```

**任务分派**：

```python
def run(self):
    try:
        if self.task == 'image':
            self._run_image()
        elif self.task == 'batch':
            self._run_batch()
        elif self.task == 'video':
            self._run_video()
        elif self.task == 'camera':
            self._run_camera()
    except Exception as exc:
        self.failed.emit('检测过程出错: {}\n{}'.format(exc, traceback.format_exc(limit=3)))
```

### 4.8 结果导出 exporter

**文件**：`UIProgram/core/exporter.py` · 三个纯函数

| 函数 | 输入 | 输出 | 说明 |
| :--- | :--- | :--- | :--- |
| `export_csv(results, path)` | `[DetectionResult]` | CSV 文件 | 每行一个检测目标，字段与界面表格一致 |
| `export_json(results, path, extra=None)` | 同上 | JSON 文件 | 结构化文档，含来源、尺寸、耗时、目标明细 |
| `export_summary(results, path)` | 同上 | 汇总 CSV | 按类别聚合数量与平均置信度 |

CSV 字段定义：

```python
CSV_FIELDS = [
    'index', 'source', 'class_name_en', 'class_name_zh',
    'confidence', 'xmin', 'ymin', 'xmax', 'ymax', 'inference_ms',
]
```

两个刻意为之的设计：

```python
# 1. 用 UTF-8 BOM 编码，Excel 直接双击打开不乱码
with open(path, 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()

# 2. source 只存文件名，不含任何绝对路径
#    保证结果文件可以跨机器流转
```

> `source` 字段只写文件名是有意为之：导出结果经常要发给第三方，
> 里面带上 `D:\Users\xxx\...` 既无信息量又泄露本机路径。

### 4.9 半自动标注工具

**文件**：`UIProgram/tools/annotator.py`（主窗口）、`UIProgram/tools/annotator_canvas.py`（画布）

它解决的是**数据集扩充**问题：用训练好的模型给新图片做预标注，人工只负责校正。
相比纯手工标注，人工工作量通常能降到 1/5。

**工作流**

1. 选择待标注图片目录
2. 点「批量预标注」——模型跑一遍，框与类别自动填好
3. 人工复核：低于置信度阈值的框用**虚线**标出，优先看这些
4. 「保存标签」导出标准 YOLO `.txt`，坐标归一化到 0~1，可直接喂给 `train.py`

这构成了一个闭环：**模型标注 → 人工校正 → 数据反哺模型**。

![半自动标注工具](docs/images/10-annotator-preview.png)

> **图 3｜半自动标注工具界面。** 左侧是待标注图片列表（含复核状态标记），
> 中间是可编辑的标注画布，右侧依次是类别快捷选择、预标注置信度阈值滑块与当前图片的框列表。

#### 标注画布 `AnnotationCanvas`

**文件**：`UIProgram/tools/annotator_canvas.py`

所有编辑操作都在**原图像素坐标**下进行，显示时再按缩放比例映射到控件坐标，避免精度损失。

| 操作 | 鼠标 / 键盘 |
| :--- | :--- |
| 选中框 | 单击框内 |
| 移动框 | 拖动框体 |
| 缩放框 | 拖动角点手柄 |
| 新建框 | 空白处拖拽（需先在右侧选定类别） |
| 改判类别 | `1` ~ `4` |
| 删除框 | `Delete` / `Backspace` |
| 确认当前框 | `空格` |
| 退出新建模式 | `Esc` |
| 缩放 / 平移视图 | 滚轮 / `Ctrl` + 滚轮 |

标注框的数据结构与 YOLO 格式转换：

```python
# UIProgram/tools/annotator_canvas.py
class Box:
    """一个标注框（坐标为原图像素坐标）。"""
    __slots__ = ('cls', 'x1', 'y1', 'x2', 'y2', 'conf', 'auto')

    def to_yolo(self, img_w, img_h):
        """
        转换为 YOLO 标注格式：(cls, cx, cy, w, h)，全部归一化到 0~1。

        必须传入原图尺寸 —— 归一化的分母是图像宽高，
        少了这一步写出的就是像素坐标，训练会完全失效。
        """
        if img_w <= 0 or img_h <= 0:
            raise ValueError('图像尺寸无效: {}x{}'.format(img_w, img_h))

        def _clip(v):
            return min(1.0, max(0.0, v))

        cx = _clip((self.x1 + self.x2) / 2.0 / img_w)
        cy = _clip((self.y1 + self.y2) / 2.0 / img_h)
        w = _clip(self.w / img_w)
        h = _clip(self.h / img_h)
        return (self.cls, cx, cy, w, h)
```

> 💡 上面这段 `to_yolo()` 的实现是被**单元测试逼出来的**。
> 最初的版本漏了除以图像尺寸，写出的标签是像素值而不是 0~1 的归一化值——
> 这种标签训练时不会报错，但模型会完全学不出来。

#### 主窗口 `AnnotatorWindow`

**文件**：`UIProgram/tools/annotator.py`

| 方法 | 职责 |
| :--- | :--- |
| `load_directory(directory)` | 载入待标注图片列表 |
| `_on_prelabel()` | 启动 `PreLabelWorker` 做批量预标注 |
| `_on_save()` | 导出 YOLO 标签到指定目录 |
| `_on_pick_class(idx)` | 选定类别（同时进入新建模式） |
| `_on_mark_all()` | 把当前图片所有框标记为已复核 |
| `_update_info()` | 刷新「已复核 / 总数」进度 |

预标注在 `QThread` 子线程执行，275 张图的批处理不会卡住界面：

```python
class PreLabelWorker(QThread):
    progress   = pyqtSignal(int, int, str)   # done, total, name
    image_done = pyqtSignal(str, list)        # 图片路径, 框列表
    finished  = pyqtSignal(int)               # 成功张数
    failed     = pyqtSignal(str)
```

### 4.10 图标与主题

**文件**：`UIProgram/theme.py`、`UIProgram/icons.py`

- `theme.stylesheet()` 返回全局 QSS 样式表，配色集中定义在模块顶部常量
- `icons.make_icon(name, color, size)` 在**运行时**用 SVG 字符串生成图标，
  换色只需要传不同的 `color`，不需要为每个状态各存一张图

```python
# UIProgram/icons.py
def make_icon(name, color='#4F46E5', size=20, stroke_width=2.0):
    """按名称生成 SVG 图标并渲染成 QIcon。"""
```

配色：

| 用途 | 色值 |
| :--- | :--- |
| 页面底色 | `#F5F6F8` |
| 面板 / 卡片 | `#FFFFFF` |
| 主色（主按钮、强调） | `#4F46E5` |
| 辅色（高亮、警示） | `#F97316` |
| 描边 | `#E5E7EB` |
| 主文本 / 次文本 | `#111827` / `#6B7280` |

---

## 5. 模型评测

指标必须可复现，README 上写的每个数字都应该能一条命令验证。

```bash
.venv/Scripts/python.exe eval_model.py --split val
.venv/Scripts/python.exe eval_model.py --split test
.venv/Scripts/python.exe eval_model.py --split val --out reports/eval_val.json
```

**输出**

```
================================================================
整体指标 (val)
================================================================
  mAP50     : 0.8776
  mAP50-95  : 0.5945
  precision : 0.8822
  recall    : 0.7777

================================================================
各类别指标
================================================================
  id   类别                  P        R     mAP50    mAP50-95
  0    recyclable waste    0.862    0.761     0.848       0.586
  1    hazardous waste     0.894    0.895     0.925       0.684
  2    kitchen waste       0.874    0.658     0.855       0.495
  3    other waste         0.899    0.797     0.882       0.614
```

**当前瓶颈是召回率而不是精确率**：Precision 普遍在 0.86~0.90，
而厨余 / 可回收两类的 Recall 明显偏低。混淆矩阵显示这部分漏检主要落进
background（完全没框出来），而非判错类别。

**已知短板**：模型在 **170 epoch** 就达到最优，配置里写的 250 epoch 继续训练只会更差——
`train/box_loss` 由最低 0.837 回升到 0.844，val Recall 由峰值 0.820 跌到 0.750，
即已经出现过拟合。正确的优化方向是加强数据增强（尤其是 copy-paste）、
补齐弱势类别样本、升级模型容量，而不是多训几轮。

---

## 6. 系统架构

### 6.1 分层架构

```mermaid
flowchart TB
    subgraph UI["表现层 · PyQt5"]
        MW["MainWindow<br/>MainProgram.py"]
        ANN["AnnotatorWindow<br/>tools/annotator.py"]
        W["自绘组件<br/>widgets/panels.py<br/>widgets/charts.py"]
        TH["主题与图标<br/>theme.py / icons.py"]
    end

    subgraph CORE["核心层 · 纯逻辑，无 Qt 依赖"]
        DET["Detector<br/>core/detector.py"]
        WRK["DetectionWorker<br/>core/worker.py"]
        EXP["exporter<br/>core/exporter.py"]
    end

    subgraph ENGI["推理后端"]
        ULT["ultralytics YOLO<br/>PyTorch"]
        ORT["onnxruntime<br/>ONNX"]
    end

    subgraph CLI["无 GUI 入口"]
        DCLI["detect_cli.py"]
        EVAL["eval_model.py"]
        EXP2["export_onnx.py"]
    end

    MW --> WRK
    MW --> DET
    ANN --> DET
    DCLI --> DET
    EVAL --> ULT
    EXP2 --> ULT
    EXP2 --> ORT
    WRK --> DET
    DET --> ULT
    DET --> ORT
    DET --> EXP
    MW --> W
    MW --> TH
    ANN --> TH

    style UI fill:#EEF2FF,stroke:#4F46E5
    style CORE fill:#FFF7ED,stroke:#F97316
    style ENGI fill:#F5F6F8,stroke:#6B7280
    style CLI fill:#ECFDF5,stroke:#16A34A
```

### 6.2 分层原则

| 层 | 允许依赖 | 禁止依赖 |
| :--- | :--- | :--- |
| 表现层 | 核心层、主题层 | 推理后端 |
| 核心层 | 推理后端、`Config` | **任何 Qt 组件** |
| 命令行层 | 核心层 | 界面层 |

这条约束带来两个直接好处：

1. `detect_cli.py` / `eval_model.py` / `export_onnx.py` 可以脱离 GUI 独立运行，
   方便接入 CI 或服务端
2. `UIProgram/__init__.py` 保持**惰性**，不 eager import icons/theme，
   否则命令行工具会被拖入 Qt 依赖（`import PyQt5` 约 0.4 秒，且在无显示环境下会报错）

### 6.3 推理数据流

```mermaid
sequenceDiagram
    actor U as 用户
    participant M as MainWindow
    participant W as DetectionWorker
    participant D as Detector
    participant M1 as ultralytics / onnxruntime

    U->>M: 点击「单张图片」并选择文件
    M->>W: _start_worker('image', path)
    W->>D: detect(image, name)
    D->>D: _letterbox(image, imgsz)
    D->>M1: 前向推理
    M1-->>D: boxes / cls / conf
    D->>D: 坐标还原：(box - pad) / ratio
    D-->>W: (DetectionResult, annotated_bgr)
    W-->>M: result_ready 信号
    M->>M: 更新画布 / 结果表 / 指标卡 / 图表
    M-->>U: 界面刷新
```

---

## 7. 数据模型

### 7.1 E-R 图

```mermaid
erDiagram
    CLASS_META ||--o{ DETECTION_RECORD : "class_id"
    CLASS_META ||--o{ ANNOTATION_BOX : "cls"
    DETECTION_RESULT ||--o{ DETECTION_RECORD : "records"
    IMAGE_ASSET ||--o{ DETECTION_RESULT : "被检测"
    IMAGE_ASSET ||--o{ ANNOTATION_BOX : "被标注"
    TRAINING_SAMPLE }o--|| CLASS_META : "标注类别"
    EXPORT_FILE }o--o{ DETECTION_RESULT : "汇总导出"

    CLASS_META {
        int class_id PK "模型 class id，0~3"
        string key "内部标识"
        string zh "中文显示名"
        string en "英文显示名"
        string color "标注框与图表统一色"
        string icon "图标文件名"
    }

    DETECTION_RECORD {
        int index "序号"
        string source "来源文件名，不含路径"
        int class_id FK "外键 -> CLASS_META"
        string class_name "英文类别名"
        string class_name_zh "中文类别名"
        float confidence "置信度 0~1"
        int xmin "左上角 x（像素）"
        int ymin "左上角 y（像素）"
        int xmax "右下角 x（像素）"
        int ymax "右下角 y（像素）"
        float inference_ms "单帧推理耗时（毫秒）"
    }

    DETECTION_RESULT {
        int image_width "原图宽"
        int image_height "原图高"
        float inference_ms "本次推理总耗时"
        string source "来源标识"
    }

    ANNOTATION_BOX {
        int cls FK "外键 -> CLASS_META"
        float x1 "左上角 x（原图像素）"
        float y1 "左上角 y（原图像素）"
        float x2 "右下角 x（原图像素）"
        float y2 "右下角 y（原图像素）"
        float conf "模型给出的置信度"
        boolean auto "是否模型预标注、尚未人工确认"
    }

    IMAGE_ASSET {
        string path "图片或视频帧路径"
        int width "宽度"
        int height "高度"
        string kind "image / video_frame / camera_frame"
    }

    TRAINING_SAMPLE {
        string image_path "训练图片路径"
        string label_path "YOLO 标注文件路径"
        int class_id FK "外键 -> CLASS_META"
        float cx "标注中心 x（归一化）"
        float cy "标注中心 y（归一化）"
        float w "标注宽（归一化）"
        float h "标注高（归一化）"
    }

    EXPORT_FILE {
        string path "导出文件路径"
        string format "csv / json"
        int total_images "包含的图片数"
        int total_detections "包含的目标数"
        datetime created_at "导出时间"
    }
```

### 7.2 实体字段说明

#### `DetectionRecord` — 单个检测目标

**定义位置**：`UIProgram/core/detector.py`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `index` | `int` | 序号，从 1 开始 |
| `source` | `str` | 来源**文件名**（不含目录），保证导出文件可跨机器流转 |
| `class_id` | `int` | 模型类别 id，0~3 |
| `class_name` | `str` | 英文类别名（`Recyclable` 等） |
| `class_name_zh` | `str` | 中文类别名（`可回收垃圾` 等） |
| `confidence` | `float` | 置信度 0~1 |
| `xmin` / `ymin` / `xmax` / `ymax` | `int` | 检测框在**原图**上的像素坐标 |
| `inference_ms` | `float` | 该次推理耗时（毫秒） |

辅助属性：`box` → `(xmin, ymin, xmax, ymax)`；方法 `to_dict()` → `dict`。

#### `DetectionResult` — 一次检测的完整结果

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `records` | `List[DetectionRecord]` | 检出的目标列表 |
| `inference_ms` | `float` | 推理耗时（毫秒） |
| `image_width` / `image_height` | `int` | 原图尺寸 |
| `source` | `str` | 来源标识 |

辅助属性：`count` → 目标数；方法 `class_counts()` → `{class_id: 数量}`；方法 `to_dict()` → 结构化字典。

#### `Box` — 标注工具里的一个框

**定义位置**：`UIProgram/tools/annotator_canvas.py`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `cls` | `int` | 类别 id |
| `x1` / `y1` / `x2` / `y2` | `float` | **原图像素**坐标 |
| `conf` | `float` | 模型给出的置信度 |
| `auto` | `bool` | `True` 表示这是模型预标注、尚未人工确认（界面用虚线 + `~` 标记） |

方法 `to_yolo(img_w, img_h)` → `(cls, cx, cy, w, h)`，全部归一化到 0~1。

#### `CLASS_META` — 类别元数据

**定义位置**：`Config.CLASSES`

| id | key | 中文 | 英文 | 颜色 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | `recyclable` | 可回收垃圾 | Recyclable | `#2563EB` 蓝 |
| 1 | `hazardous` | 有害垃圾 | Hazardous | `#DC2626` 红 |
| 2 | `kitchen` | 厨余垃圾 | Kitchen | `#16A34A` 绿 |
| 3 | `other` | 其他垃圾 | Other | `#EA580C` 橙 |

> 🔒 **id 顺序即模型 class id**，与 `data.yaml` 的 `names` 顺序严格对应，不可调整。

---

## 8. 核心业务流程

### 8.1 四种推理入口

```mermaid
flowchart TD
    START([用户打开应用]) --> LOAD{模型加载}
    LOAD -->|成功| READY["状态栏：模型就绪，可开始检测"]
    LOAD -->|失败| ERR["弹出错误提示<br/>显示具体异常与建议"]

    READY --> PICK{选择数据源}

    PICK --> S1[单张图片]
    PICK --> S2[视频文件]
    PICK --> S3[实时摄像头]
    PICK --> S4[批量目录]

    S1 --> W1["DetectionWorker task='image'"]
    S2 --> W2["DetectionWorker task='video'"]
    S3 --> W3["DetectionWorker task='camera'"]
    S4 --> W4["DetectionWorker task='batch'"]

    W1 --> R1[单次推理]
    W2 --> LOOP1[逐帧推理]
    W3 --> LOOP2[持续取帧推理]
    W4 --> LOOP3[逐张推理]

    R1 --> SHOW
    LOOP1 --> SHOW
    LOOP2 --> SHOW
    LOOP3 --> SHOW

    SHOW["刷新：画布 / 结果表 / 指标卡 / 图表"] --> EXPORT{用户操作}
    EXPORT -->|导出结果| CSV["CSV + JSON + 汇总表"]
    EXPORT -->|停止检测| STOP[置停止标志，线程退出]
    EXPORT -->|打开标注工具| ANN["AnnotatorWindow"]
    EXPORT -->|生成加速报告| BENCH["后台跑 export_onnx.py"]

    style START fill:#4F46E5,color:#fff
    style SHOW fill:#EEF2FF
    style ERR fill:#FEF2F2
```

### 8.2 半自动标注闭环

```mermaid
flowchart LR
    A["新采集的未标注图片"] --> B["批量预标注<br/>模型推理填充框与类别"]
    B --> C["人工复核<br/>低置信度框优先"]
    C --> D{框是否正确}
    D -->|位置偏差| E["拖动 / 角点缩放"]
    D -->|类别错误| F["按 1~4 改判"]
    D -->|误检| G["Delete 删除"]
    D -->|漏检| H["空白处拖拽补框"]
    E --> I["保存为 YOLO .txt"]
    F --> I
    G --> I
    H --> I
    I --> J["合并进数据集"]
    J --> K["train.py 继续训练"]
    K --> L["新模型"]
    L -.-> B
    K -.-> A

    style A fill:#F5F6F8
    style L fill:#16A34A,color:#fff
    style I fill:#F97316,color:#fff
```

> 虚线是反馈回路：新模型让下一轮预标注更准，人工校正量进一步下降。

### 8.3 推理后端一致性校验

```mermaid
flowchart TD
    S["30 张测试图"] --> PRE["统一预处理<br/>_letterbox(image, 640)"]
    PRE --> PT["PyTorch 前向<br/>_model(padded)"]
    PRE --> OT["ONNX 前向<br/>session.run"]
    PT --> CMP{"逐像素比对<br/>最大绝对误差"}
    OT --> CMP
    CMP -->|误差 小于 1e-2| PASS["输出一致，可安全切换后端"]
    CMP -->|误差超阈值| FAIL["报告不一致，排查预处理"]

    style PASS fill:#16A34A,color:#fff
    style FAIL fill:#DC2626,color:#fff
```

实测最大绝对误差 `8.70e-03`（浮点误差量级），端到端检测结果完全一致。

---

## 9. 界面功能截图集

### 9.1 单张图片检测

![单张图片检测](docs/images/02-detect-image.png)

> **图 4｜单张图片检测结果。** 载入 `fimg_217.jpg`（700mL 小四格）后，
> 模型识别出 1 个「其他垃圾」，置信度 82.9%。画布上以橙色框标出目标并标注类别与置信度；
> 右侧指标卡同步显示单帧耗时 97.7 ms、实时帧率 10.2 FPS、平均置信度 82.9%；
> 置信度分布直方图出现对应柱状，类别分布环形图显示 1 个「其他垃圾」。

### 9.2 视频文件检测

![视频文件检测](docs/images/03-detect-video.png)

> **图 5｜视频文件逐帧检测。** 播放 `1.mp4`，左栏显示当前为「视频文件」模式，
> 状态栏显示「视频检测中: 105/900 帧」。画面中的香蕉皮被识别为「厨余垃圾 26%」，
> 另一个目标为「可回收垃圾 95%」；右侧「实时帧率 20.3 FPS」，
> 类别分布环形图显示厨余垃圾与可回收垃圾各 1 个。

### 9.3 实时摄像头检测

![实时摄像头检测](docs/images/04-detect-camera.png)

> **图 6｜本地摄像头实时检测。** 左栏切换到「实时摄像头」模式，
> 状态栏显示「摄像头实时检测中 · 已处理 1212 帧」。
> 画面中的易拉罐被识别为「可回收垃圾 28%」，
> 右侧实时帧率 16.5 FPS、平均置信度 26.0%。
> 摄像头模式与视频模式共用同一套线程与绘制逻辑，区别仅在取帧来源。

### 9.4 批量目录检测

![批量目录检测](docs/images/05-detect-batch.png)

> **图 7｜批量目录检测。** 选择 `datasets/GarbageSorting/images/test` 后，
> 左栏「批量目录」项下方显示当前目录路径。界面展示了第 2 张图 `fimg_1442.jpg` 的结果：
> 检出 2 个「可回收垃圾」（76.7% 与 33.1%）。
> 批量任务逐张推进并实时刷新进度，结果全部累积在结果表中，最后可一次性导出。

### 9.5 半自动标注工具

#### 打开标注工具

![半自动标注工具 - 初始状态](docs/images/06-annotate-empty.png)

> **图 8｜从主界面打开半自动标注工具。** 标注工具以独立窗口叠加在主窗口之上，
> 复用主窗口已加载的模型实例（因此不需要等待二次加载）。
> 左侧是待标注图片列表，右侧是四个类别快捷按钮（带类别色左边框）、
> 预标注置信度阈值滑块与「当前图片的框」列表，底部是快捷键说明。

#### 载入待标注图片

![半自动标注工具 - 载入图片](docs/images/07-annotate-loaded.png)

> **图 9｜载入 1920 张待标注图片。** 左侧列表滚动显示
> `Intensive training 100.jpg` ~ `144.jpg` 等文件名，每行末尾的圆圈标记复核状态。
> 标题栏显示「Intensive training 100.jpg (1/1920)」与当前模式
> 「选择模式：拖动框体移动，拖角点缩放」。此时画布已渲染图片，但尚未预标注，
> 因此「当前图片的框」列表为空。

#### 预标注结果

![半自动标注工具 - 预标注结果](docs/images/08-annotate-prelabel.png)

> **图 10｜模型预标注完成。** 画布上的厨余垃圾被自动框出并标注
> 「厨余垃圾 89%」；右侧框列表显示「~ 厨余垃圾 89%」，
> 其中的 `~` 表示这是**模型预标注、尚未人工确认**（人工确认后变为 `✓`）。
> 左下角状态栏显示「预标注 25/1920 → Intensive training 134.jpg」，
> 顶栏按钮变为「预标注中…」表明任务仍在进行。

### 9.6 演示视频

完整操作演示见 [docs/media/demo.mp4](docs/media/demo.mp4)（108 秒，1280×694 / 24fps / 23.6 MB）。

> 视频依次演示：打开应用 → 单张图片检测 → 视频文件逐帧检测 → 实时摄像头检测 →
> 批量目录检测 → 打开半自动标注工具 → 批量预标注 → 界面各项指标联动更新。

---

## 10. 命令行与 API 文档

### 10.1 `detect_cli.py` — 命令行检测

无 GUI 依赖，可接入 CI 或服务端。

```bash
.venv/Scripts/python.exe detect_cli.py <输入路径> [选项]
```

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `input` | 位置参数 | 必填 | 图片文件**或**目录 |
| `--conf` | `float` | `0.25` | 置信度阈值 |
| `--iou` | `float` | `0.45` | NMS IoU 阈值 |
| `--imgsz` | `int` | `640` | 推理尺寸 |
| `--backend` | `str` | `torch` | `torch` 或 `onnx` |
| `--output-dir` | `str` | `Config.SAVE_DIR` | 标注图 / 视频输出目录 |
| `--export-csv` | 开关 | 关 | 导出 CSV 结果 |
| `--export-json` | 开关 | 关 | 导出 JSON 结果 |
| `--no-save-image` | 开关 | 关 | 不保存标注后的图片 |

**示例**

```bash
# 检测单张图片
python detect_cli.py TestFiles/fimg_1435.jpg

# 批量检测整个目录并导出两种格式
python detect_cli.py TestFiles/ --export-csv --export-json

# 换用 ONNX 后端（需先跑 export_onnx.py）
python detect_cli.py TestFiles/ --backend onnx --conf 0.3
```

**输出示例**

```
[1/10] fimg_1377.jpg -> 1 个目标 (118.9 ms) | 厨余垃圾×1
...
========================================================
处理 10 张图, 检出 13 个目标
平均耗时 91.3 ms/张  |  吞吐 10.9 FPS
总耗时 1.1 秒
========================================================
CSV 结果: save_data\detections.csv
```

### 10.2 `eval_model.py` — 模型评测

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--weights` | `str` | `Config.MODEL_PATH` | 待评测权重 |
| `--data` | `str` | `Config.DATA_YAML` | 数据集配置 |
| `--imgsz` | `int` | `640` | 推理尺寸 |
| `--batch` | `int` | `16` | 批大小 |
| `--split` | `str` | `val` | `val` / `test` / `train` |
| `--conf` | `float` | `0.001` | PR 曲线积分用的置信度下限 |
| `--out` | `str` | 无 | 结果 JSON 输出路径 |

### 10.3 `export_onnx.py` — ONNX 导出与基准测试

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--imgsz` | `int` | `640` | 导出尺寸 |
| `--conf` | `float` | `0.25` | 基准测试用的置信度 |
| `--iou` | `float` | `0.45` | 基准测试用的 IoU |
| `--samples` | `int` | `30` | 基准测试样本数 |
| `--skip-benchmark` | 开关 | 关 | 只导出不跑基准 |
| `--skip-export` | 开关 | 关 | 只跑基准不导出 |

核心函数：

| 函数 | 说明 |
| :--- | :--- |
| `export(model_path, output_path, imgsz=640, opset=12, simplify=True)` | 导出并精简 ONNX 模型 |
| `bench_torch(samples, conf, iou, imgsz, warmup=3, repeats=5)` | PyTorch 前向延迟基准 |
| `bench_onnx(onnx_path, samples, conf, iou, imgsz, warmup=3, repeats=5)` | ONNX 前向延迟基准 |
| `verify_parity(onnx_path, samples, imgsz)` | 两个后端的输出一致性校验 |
| `write_report(data, out_dir)` | 生成 `benchmark.md` / `benchmark.json` |

**本机实测**（30 张测试图，CPU 推理，输入尺寸 640）：

| 后端 | 平均延迟 | P95 | 吞吐量 |
| :--- | :--- | :--- | :--- |
| PyTorch (best.pt) | 75.91 ms | 83.75 ms | 13.2 FPS |
| ONNX Runtime | **53.11 ms** | **59.40 ms** | **18.8 FPS** |

### 10.4 `train.py` — 训练

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--data` | `str` | `Config.DATA_YAML` | 数据集配置 |
| `--weights` | `str` | `yolov8n.pt` | 初始权重 |
| `--epochs` | `int` | `250` | 训练轮数（**实际 170 轮已最优**） |
| `--batch` | `int` | `16` | 批大小 |
| `--imgsz` | `int` | `640` | 训练尺寸 |
| `--device` | `str` | `None` | `cpu` / `0` / `0,1` |
| `--workers` | `int` | `4` | 数据加载线程数 |
| `--patience` | `int` | `50` | 早停耐心值 |
| `--project` | `str` | `runs` | 输出目录 |
| `--name` | `str` | `train` | 实验名 |

### 10.5 `build_exe.py` — 打包

| 参数 | 说明 |
| :--- | :--- |
| `--onefile` | 打成单文件 exe（启动较慢，但便于分发） |
| `--clean` | 打包前清理旧产物 |
| `--fix-runtime` | 只对已打包产物修正 MSVC 运行时，不重新打包 |

### 10.6 `MainProgram.py --selftest` — 部署自检

| 参数 | 说明 |
| :--- | :--- |
| `--selftest` | 运行自检：资源完整性、依赖可用性、模型加载、样例图真实推理 |
| `--no-dialog` | 跳过弹窗（自动化场景，弹窗是阻塞的） |

退出码 `0` 表示全部通过。报告写入 `output/selftest_report.txt`。

### 10.7 核心 Python API

```python
from UIProgram.core.detector import Detector

# 初始化 + 加载
detector = Detector('models/best.pt', conf=0.25, iou=0.45, imgsz=640,
                     backend='torch')
detector.load()

# 单次检测
result, annotated_bgr = detector.detect('path/to/image.jpg', 'image.jpg')
print(result.count, result.class_counts())
for r in result.records:
    print(r.class_name_zh, r.confidence, r.box)

# 改参数（不需要重建模型）
detector.update_params(conf=0.3)

# 导出
from UIProgram.core.exporter import export_csv, export_json, export_summary
export_csv([result], 'out.csv')
export_json([result], 'out.json')
export_summary([result], 'out_summary.csv')
```

---

## 11. 目录结构

```
GarbageDetection/
├── MainProgram.py             # 主窗口：界面组装与交互逻辑
├── Config.py                  # 全局配置：路径、类别元数据、配色、默认参数
├── detect_cli.py              # 命令行检测入口（无 GUI 依赖）
├── detect_tools.py            # 图像 / 标注工具函数（坐标转换、安全解析）
├── train.py                   # 训练脚本
├── eval_model.py              # 模型评测：整体与分类别指标
├── export_onnx.py             # ONNX 导出 + 推理加速基准测试
├── ui_selfcheck.py            # 界面自检：离屏启动并截图到 reports/
├── prepare_assets.py          # 装饰素材后处理（抠图 / 裁切 / 切分）
├── verify_exe.py              # 打包产物自动验证（GUI + 自检）
├── verify_anchors.py          # 文档自检：目录锚点链接
├── verify_refs.py             # 文档自检：引用的类名 / 方法名 / 文件路径
├── verify_mermaid.mjs         # 文档自检：Mermaid 语法（需 Node）
├── build_exe.py               # 打包脚本（PyInstaller 驱动）
├── setup.bat                  # Windows 一键环境配置
├── pyproject.toml             # 项目元数据与依赖声明
├── requirements.txt           # 依赖清单
├── GarbageDetection.spec      # PyInstaller 打包配置
│
├── UIProgram/                 # 界面层
│   ├── __init__.py            # 惰性导入，不 eager 拉 Qt 依赖
│   ├── runtime_preload.py     # torch 预加载（解决 OpenMP 冲突）
│   ├── theme.py               # QSS 样式表与配色常量
│   ├── icons.py               # 运行时 SVG 图标生成
│   ├── core/                  # 核心层（不依赖 Qt）
│   │   ├── detector.py        # 检测器封装（PyTorch / ONNX 双后端）
│   │   ├── worker.py          # 后台推理线程
│   │   └── exporter.py        # CSV / JSON 结果导出
│   ├── widgets/               # 自绘组件
│   │   ├── panels.py          # 画布、指标卡、结果表
│   │   └── charts.py          # 环形图、训练曲线、置信度直方图
│   └── tools/                 # 工具
│       ├── annotator.py       # 半自动标注工具主窗口
│       └── annotator_canvas.py# 标注画布（绘制 + 交互编辑）
│
├── packaging/hooks/           # PyInstaller 自定义 hook
│   ├── rthooks.dat            # 替换内置 pyi_rth_pyqt5
│   ├── rthooks/               # 先加载 torch 再初始化 Qt
│   └── hook-torchvision.py    # 补收 torchvision 的 C 扩展
│
├── tests/                     # 单元测试（pytest，40 个用例）
│   ├── test_detect_tools.py   # 坐标往返转换、标注解析安全性
│   ├── test_detector.py       # letterbox、按类别 NMS
│   ├── test_exporter.py       # 导出格式、编码、路径泄漏
│   └── test_annotator.py      # YOLO 标签格式与归一化
│
├── docs/                      # 文档
│   ├── images/                # 文档配图
│   └── media/                 # 演示视频
│
├── models/                    # 模型权重
│   ├── best.pt                # PyTorch 权重（5.9 MB）
│   └── best.onnx              # ONNX 权重（11.7 MB，导出生成）
│
├── datasets/GarbageSorting/   # 数据集
│   ├── data.yaml
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
│
├── runs/train/                # 训练日志、曲线图、results.csv
├── reports/                   # 界面截图与加速对比报告
├── TestFiles/                 # 测试样例（10 张图 + 1 段视频）
├── save_data/                 # 检测结果输出
└── exports/                   # CSV / JSON 导出
```

---

## 12. 数据集与模型

### 12.1 数据集概览

| 项 | 数量 |
| :--- | :--- |
| 总图片 | 2743（train 1920 / val 548 / test 275） |
| 标注框 | 3925 |
| 平均框 / 图 | 1.43 |
| 多数类 : 少数类 | 2.36 : 1 |

**类别分布**

| 类别 | 占比 | 说明 |
| :--- | :--- | :--- |
| Recyclable 可回收 | 41.0% | 多数类 |
| Kitchen 厨余 | 21.2% | **最弱类别**，Recall 仅 0.658 |
| Hazardous 有害 | 20.4% | 表现最好，Recall 0.895 |
| Other 其他 | 17.4% | |

> 🔒 **关于数据来源**：本项目使用**公开数据集**（四分类垃圾目标检测）进行微调，
> 并**自建了数据增强与半自动标注流水线**来扩充训练数据。
> 界面素材（logo、类别图标、空状态插画）由 AI 生成后经 `prepare_assets.py` 后处理。

### 12.2 训练配置

```python
# train.py 关键超参
seed = 42            # 保证实验可复现
cache = True         # 加速数据读取
patience = 50        # 早停避免过拟合
epochs = 250         # 实际 170 轮已达最优
batch = 16
imgsz = 640
```

训练完成后 `best.pt` 会自动同步到 `models/` 目录供 GUI 直接加载。

---

## 13. 测试

### 13.1 单元测试

```bash
.venv/Scripts/python.exe -m pytest
```

```
40 passed in 9.48s
```

40 个用例覆盖「最容易悄悄算错」的几处：

| 测试文件 | 覆盖内容 |
| :--- | :--- |
| `tests/test_detect_tools.py` | YOLO 归一化坐标 ↔ 像素坐标往返转换（多种分辨率）；标注解析不执行任意代码（锁定住不再用 `eval()`） |
| `tests/test_detector.py` | letterbox 的缩放与补边方向；按类别做 NMS（不同类别的重叠目标不应互相抑制） |
| `tests/test_exporter.py` | CSV / JSON 导出的字段、UTF-8 BOM 编码、绝对路径不泄漏 |
| `tests/test_annotator.py` | 标注框转 YOLO 格式的归一化与钳制；导出标签能被训练侧原样读回 |

### 13.2 界面自检

```bash
.venv/Scripts/python.exe ui_selfcheck.py
# screenshot -> reports/ui_preview.png (ok)
```

离屏启动整个界面并截图，改版后快速验证布局有没有错位。
Windows 上必须使用 `windows` 平台插件——`offscreen` 模式不渲染字体。

### 13.3 打包产物验证

```bash
.venv/Scripts/python.exe verify_exe.py
```

自动启动打包后的 exe、等待窗口出现、截图存到 `reports/exe_preview.png`。

### 13.4 文档自检

README 里的每个代码块、每张图、每个类名方法名都应该真实存在，
所以配了三个校验脚本，避免文档随代码演进而失真。

```bash
# 1. 校验 README 内部锚点链接（目录条目是否都能跳到实际标题）
.venv/Scripts/python.exe verify_anchors.py README.md

# 2. 校验文档引用的文件路径、类名、方法名是否真实存在
.venv/Scripts/python.exe verify_refs.py

# 3. 校验 Mermaid 图能否被官方解析器解析（需要 Node）
npm install
node verify_mermaid.mjs README.md
```

前两个只用标准库，第三个需要 Node 环境（`npm install` 会装 mermaid 与 jsdom；
jsdom 是必需的，因为 mermaid 的 flowchart 解析器要用 DOMPurify 清洗标签文本，
Node 下没有 DOM 会直接报 `DOMPurify.sanitize is not a function`）。

---

## 14. 部署与打包

### 14.1 打包

```bash
.venv/Scripts/python.exe build_exe.py            # onedir，启动快
.venv/Scripts/python.exe build_exe.py --onefile  # 单文件，便于分发
```

产物在 `dist/`，**目标机器不需要安装 Python**。体积控制上排除了
IPython / Jupyter / TensorBoard / scipy / sklearn / polars / onnx.reference
等与推理无关的模块（polars 单独就占 164 MB）。

![打包后的程序](docs/images/11-packaged-exe.png)

> **图 11｜打包后的独立 exe。** 这是真正以发布形态运行的应用：
> 顶栏徽章显示 `YOLOv8n · 5.9 MB · PyTorch (best.pt)`（模型已在包内加载成功），
> 左侧栏「工具」区新增了「半自动标注」入口，
> 右侧训练指标曲线完整绘制。目标机器只需双击这个 exe 即可运行。

### 14.2 部署自检

拿到新机器上时，先跑一次自检确认环境完整：

```bash
dist\GarbageDetection\GarbageDetection.exe --selftest
```

```
[PASS] 模型权重                         ...\_internal\models\best.pt
[PASS] 界面素材                         ...\_internal\UIProgram\assets
[PASS] 空状态插画
[PASS] 训练曲线
[PASS] PyTorch                      2.14.1+cpu
[PASS] ONNX Runtime                 1.31.0
[PASS] 模型加载                         5.4 s
[PASS] 样例推理                         fimg_1377.jpg -> 1 个目标, 115 ms
      - 厨余垃圾 56% (52,12,496,467)
结果: 全部通过
```

报告同时写入 `output/selftest_report.txt`，退出码 `0` 表示全部通过。
自动化场景可加 `--no-dialog` 跳过弹窗（弹窗是阻塞的）。

### 14.3 打包过程中的三个坑

打包时踩了三个互相叠加的坑，单看任何一个都不致命，叠在一起就表现为
「exe 一启动就段错误，且没有任何堆栈」。

**坑一：OpenMP 运行库冲突**

Windows 上 PyQt5 与 PyTorch / ONNX Runtime 各自捆绑了一份 OpenMP 运行库，
先加载者绑定该 DLL，后加载者会因 DLL 初始化冲突而失败：

| 加载顺序 | 结果 |
| :--- | :--- |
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

> 💡 另外两个容易踩的点：**标准库不要乱排除**——`email` / `http` 被排除后
> torch 会报 `No module named`，`distutils` 被排除则直接构建失败（setuptools 内置了它）。

---

## 15. 常见问题 FAQ

<details>
<summary><b>Q1：怎么把类别改成我自己的？</b></summary>

改两处，**顺序必须一致**：

1. `Config.CLASSES` 数组（顺序即 class id）
2. `datasets/GarbageSorting/data.yaml` 的 `names`

然后重新训练模型。已训练好的权重无法直接换类别。
</details>

<details>
<summary><b>Q2：能不能直接换成 YOLOv8s 或更大的模型？</b></summary>

可以。`train.py --weights yolov8s.pt` 即可。模型容量更大通常指标更好，
但推理延迟会上升、exe 体积也会变大。建议用 `eval_model.py` 做一次选型对比。
</details>

<details>
<summary><b>Q3：为什么训练日志里 250 epoch 的指标反而不如 170？</b></summary>

因为已经**过拟合**了：训练损失回升，验证集召回率从峰值 0.820 跌到 0.750。
正确做法是用 `patience` 早停，然后加强数据增强、补齐弱势类别样本、升级模型容量，
而不是继续加轮数。详见 [模型评测](#5-模型评测)。
</details>

<details>
<summary><b>Q4：导出的 CSV 用 Excel 打开是乱码？</b></summary>

不会。导出时用了 UTF-8 BOM 编码（`utf-8-sig`），Excel 双击直接打开正常显示中文。
</details>

<details>
<summary><b>Q5：怎么把结果接到自己的后端？</b></summary>

用命令行模式，它不依赖 GUI：

```bash
python detect_cli.py <目录> --export-json --output-dir out/
```

输出的 JSON 结构见 [10.7](#107-核心-python-api) 的 `DetectionResult.to_dict()`。
</details>

<details>
<summary><b>Q6：摄像头能同时开几个？</b></summary>

`toggle_camera()` 会依次尝试设备索引 0 → 1 → 2，成功即停止。
多路摄像头需要自己改 `_run_camera()` 增加线程。
</details>

<details>
<summary><b>Q7：怎么减少误检 / 漏检？</b></summary>

- **误检多**（框出不存在的东西）：调高「置信度阈值」滑块，默认 0.25 可调到 0.4~0.5
- **漏检多**（该框没框出来）：调低阈值到 0.15~0.2，或用半自动标注工具补数据后重训
- **同一物体多个框**：调低「NMS IoU」
</details>

<details>
<summary><b>Q8：视频检测的输出文件在哪？</b></summary>

`save_data/` 目录，命名为 `<原文件名>_detected.mp4`。
界面模式下也可以勾选「检测时保存视频」。
</details>

<details>
<summary><b>Q9：exe 在别的电脑上打不开？</b></summary>

先跑 `--selftest` 看报告。常见原因：

1. 目标机器缺少 MSVC 运行时 → 安装
   [VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
2. 被杀毒软件误报 → 加白名单（PyInstaller 打包的程序偶有误报）
3. 目标机器 CPU 太老 → 检查是否支持 AVX 指令集（torch 2.x 需要）
</details>

<details>
<summary><b>Q10：仓库多大？能传 GitHub 吗？</b></summary>

数据集本身约 88 MB（2743 张图 + 标签）。GitHub 单文件限制 100 MB、
仓库建议控制在 1 GB 内，因此可以传。
但更好的做法是**不把数据集提交进仓库**——在 README 里说明数据集来源与
下载方式，仓库只保留代码。这样 clone 更快，也不会因为数据集的授权问题带来麻烦。
</details>

<details>
<summary><b>Q11：演示视频为什么这么小？</b></summary>

原始录屏是 1914×1040 / 30fps / 110 MB。仓库里放的是压缩版
（1280×694 / 24fps / 23.6 MB），用时间累加器精确抽帧，
**时长与原片完全一致（108.1 秒）**，没有慢放或快放。
</details>

---

## 16. 许可

本项目采用 [MIT License](LICENSE)。

数据集与预训练权重遵循各自原始来源的许可协议，商用前请自行确认。
