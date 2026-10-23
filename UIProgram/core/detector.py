# -*- coding: utf-8 -*-
"""
检测核心
------------------------------------------------
把「模型加载 + 推理 + 结果解析」从 UI 层剥离出来，形成独立可复用的模块。

设计要点：
1. Detector 封装 YOLO 模型，负责推理与结果结构化，不依赖任何 GUI；
2. DetectionRecord 为单个检测目标的数据载体，可直接序列化成 CSV / JSON；
3. 推理可切换后端（PyTorch / ONNX Runtime），用于加速对比实验。

GUI 层只负责展示，本模块可在无 Qt 环境下独立用于脚本或服务端。
"""

import os
import time
from dataclasses import dataclass, asdict, field
from typing import List, Optional

# ---------------------------------------------------------------------
# torch 必须先于 PyQt5 加载。
# Windows 上 Qt 与 PyTorch 各带一份 OpenMP 运行库，
# 若 Qt 先加载、torch 后加载，c10.dll 初始化会失败（WinError 1114）。
# 统一走 runtime_preload，确保各入口脚本的加载顺序一致。
# ---------------------------------------------------------------------
try:
    from UIProgram.runtime_preload import ensure_torch_loaded
except Exception:  # pragma: no cover
    def ensure_torch_loaded():
        return True, ''

import cv2
import numpy as np


@dataclass
class DetectionRecord:
    """单个检测目标。"""
    index: int                  # 序号
    source: str                 # 来源文件
    class_id: int               # 模型类别 id
    class_name: str             # 英文类别名
    class_name_zh: str          # 中文类别名
    confidence: float           # 置信度 0~1
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    inference_ms: float = 0.0   # 单帧推理耗时（毫秒）

    def to_dict(self):
        return asdict(self)

    @property
    def box(self):
        return (self.xmin, self.ymin, self.xmax, self.ymax)


@dataclass
class DetectionResult:
    """一次检测（单张图片 / 单帧）的完整结果。"""
    records: List[DetectionRecord] = field(default_factory=list)
    inference_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0
    source: str = ''

    @property
    def count(self):
        return len(self.records)

    def class_counts(self):
        """返回 {class_id: 数量}。"""
        counts = {}
        for r in self.records:
            counts[r.class_id] = counts.get(r.class_id, 0) + 1
        return counts

    def to_dict(self):
        return {
            'source': self.source,
            'image_width': self.image_width,
            'image_height': self.image_height,
            'inference_ms': round(self.inference_ms, 2),
            'target_count': self.count,
            'detections': [r.to_dict() for r in self.records],
        }


class Detector:
    """
    垃圾检测器。

    backend:
        'torch' —— 使用 ultralytics YOLO（默认）
        'onnx' —— 使用 onnxruntime（需先 export_onnx.py 导出）
    """

    def __init__(self, model_path, conf=0.25, iou=0.45, imgsz=640,
                 backend='torch', device=None):
        import Config

        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.backend = backend
        self.device = device
        self.class_names = Config.CLASS_NAMES_EN
        self.class_names_zh = Config.CLASS_NAMES_ZH
        self._session = None
        self._model = None

    # ------------------------------------------------------------ 加载
    def load(self):
        """加载模型（惰性加载，失败时抛异常由调用方处理）。"""
        if self.backend == 'onnx':
            self._load_onnx()
        else:
            self._load_torch()
        return self

    def _load_torch(self):
        ok, msg = ensure_torch_loaded()
        if not ok:
            raise RuntimeError(msg)
        from ultralytics import YOLO
        self._model = YOLO(self.model_path, task='detect')
        # 预热一次，消除首次推理的额外开销
        self._model(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)

    def _load_onnx(self):
        import onnxruntime as ort

        # 后端为 onnx 时，允许传入 .pt 路径，自动定位同名的 .onnx
        model_path = self.model_path
        if model_path.lower().endswith('.pt'):
            candidate = os.path.splitext(model_path)[0] + '.onnx'
            if os.path.exists(candidate):
                model_path = candidate

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                '未找到 ONNX 模型: {}（请先运行 python export_onnx.py）'.format(
                    model_path))

        providers = ['CPUExecutionProvider']
        self._session = ort.InferenceSession(
            model_path, providers=providers,
            sess_options=_ort_session_options())
        self.onnx_path = model_path
        # 预热
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self._session.run(None, {self._session.get_inputs()[0].name: dummy})

    # ------------------------------------------------------------ 参数
    def update_params(self, conf=None, iou=None, imgsz=None):
        if conf is not None:
            self.conf = conf
        if iou is not None:
            self.iou = iou
        if imgsz is not None:
            self.imgsz = imgsz

    # ------------------------------------------------------------ 推理
    def detect(self, source, source_name=''):
        """
        对单张图片（BGR ndarray 或路径）执行检测。

        返回 (DetectionResult, annotated_bgr_image)
        """
        if self.backend == 'onnx':
            return self._detect_onnx(source, source_name)
        return self._detect_torch(source, source_name)

    def _detect_torch(self, source, source_name):
        """
        PyTorch 后端。

        预处理统一由本模块完成（正方形 letterbox），再交给 ultralytics，
        这样切换到 ONNX 后端时输入完全一致，两种后端的检测结果可直接对比。
        """
        import cv2

        image = source
        if isinstance(source, str):
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('无法读取图片: {}'.format(source_name))

        h, w = image.shape[:2]
        padded, ratio, (dw, dh) = _letterbox(image, self.imgsz)

        t0 = time.perf_counter()
        results = self._model(padded, conf=self.conf, iou=self.iou,
                              imgsz=self.imgsz, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes = results.boxes
        xyxy = boxes.xyxy.tolist() if boxes is not None else []
        clss = boxes.cls.tolist() if boxes is not None else []
        confs = boxes.conf.tolist() if boxes is not None else []

        records = []
        for i, (box, cls, cf) in enumerate(zip(xyxy, clss, confs)):
            cid = int(cls)
            # ultralytics 返回的是 letterbox 后图像上的坐标，这里还原到原图
            x1 = (box[0] - dw) / ratio
            y1 = (box[1] - dh) / ratio
            x2 = (box[2] - dw) / ratio
            y2 = (box[3] - dh) / ratio
            records.append(DetectionRecord(
                index=i + 1,
                source=source_name,
                class_id=cid,
                class_name=self._safe_name(cid, self.class_names),
                class_name_zh=self._safe_name(cid, self.class_names_zh),
                confidence=float(cf),
                xmin=int(max(0, min(w - 1, x1))),
                ymin=int(max(0, min(h - 1, y1))),
                xmax=int(max(0, min(w - 1, x2))),
                ymax=int(max(0, min(h - 1, y2))),
                inference_ms=elapsed_ms,
            ))

        # 统一用自绘的标注渲染：中文类别名 + 与界面一致的配色
        annotated = draw_annotated(image, records)
        return DetectionResult(records=records, inference_ms=elapsed_ms,
                               image_width=w, image_height=h,
                               source=source_name), annotated

    def _detect_onnx(self, source, source_name):
        import cv2
        import onnxruntime as ort

        image = source
        if isinstance(source, str):
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('无法读取图片: {}'.format(source_name))

        h, w = image.shape[:2]
        # letterbox 到模型输入尺寸（ONNX 为固定 shape，必须补边到正方形）
        padded, ratio, (dw, dh) = _letterbox(image, self.imgsz)
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        input_name = self._session.get_inputs()[0].name
        t0 = time.perf_counter()
        outputs = self._session.run(None, {input_name: blob})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred = outputs[0]
        # ultralytics 导出的 ONNX 输出为 (1, 4+nc, anchors)：
        # 前 4 通道是 cx,cy,w,h（letterbox 后的像素坐标），
        # 后 nc 个通道是各类别得分。
        if pred.ndim == 3:
            pred = pred[0]
        num_boxes = 4
        num_classes = pred.shape[0] - num_boxes
        boxes = pred[:num_boxes]          # (4, anchors)
        cls_scores = pred[num_boxes:]     # (nc, anchors)

        class_ids = np.argmax(cls_scores, axis=0)
        scores = cls_scores[class_ids, np.arange(cls_scores.shape[1])]

        detections = []
        for i in range(boxes.shape[1]):
            score = float(scores[i])
            if score < self.conf:
                continue
            cx, cy, bw, bh = [float(v) for v in boxes[:, i]]
            # letterbox 坐标还原到原图
            x1 = (cx - bw / 2 - dw) / ratio
            y1 = (cy - bh / 2 - dh) / ratio
            x2 = (cx + bw / 2 - dw) / ratio
            y2 = (cy + bh / 2 - dh) / ratio
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append((x1, y1, x2, y2, score, int(class_ids[i])))

        detections = _nms(detections, self.iou)

        records = []
        for i, (x1, y1, x2, y2, cf, cid) in enumerate(detections):
            records.append(DetectionRecord(
                index=i + 1,
                source=source_name,
                class_id=cid,
                class_name=self._safe_name(cid, self.class_names),
                class_name_zh=self._safe_name(cid, self.class_names_zh),
                confidence=cf,
                xmin=int(x1), ymin=int(y1), xmax=int(x2), ymax=int(y2),
                inference_ms=elapsed_ms,
            ))

        annotated = draw_annotated(image, records)
        return DetectionResult(records=records, inference_ms=elapsed_ms,
                               image_width=w, image_height=h,
                               source=source_name), annotated

    @staticmethod
    def _safe_name(cid, names):
        return names[cid] if 0 <= cid < len(names) else 'unknown'


def _ort_session_options():
    """ONNX Runtime 会话配置：单线程图优化，贴近 PyTorch 延迟表现。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    return so


def _letterbox(image, new_shape=640, color=(114, 114, 114)):
    """等比缩放 + 灰边填充，与 YOLOv5/v8 的 letterbox 保持一致。"""
    import cv2
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = image.shape[:2]
    nh, nw = new_shape
    r = min(nh / h, nw / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = nw - new_unpad[0], nh - new_unpad[1]
    dw /= 2
    dh /= 2
    if r != 1:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=color)
    return image, r, (left, top)


def _nms(detections, iou_threshold):
    """
    按类别分别做 NMS。

    YOLO 的 NMS 是 class-aware 的：不同类别的目标即使重叠也不应互相抑制，
    因此这里先按 class_id 分组，组内做 NMS，再合并结果。
    输入为 (x1,y1,x2,y2,score,cls) 列表。
    """
    if not detections:
        return []

    groups = {}
    for d in detections:
        groups.setdefault(int(d[5]), []).append(d)

    kept = []
    for _cid, group in groups.items():
        boxes = [[d[0], d[1], d[2] - d[0], d[3] - d[1]] for d in group]
        scores = [d[4] for d in group]
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_threshold)
        if isinstance(keep, np.ndarray):
            keep = keep.flatten().tolist()
        elif isinstance(keep, (int, float)):
            keep = [int(keep)]
        kept.extend(group[i] for i in sorted(keep))

    # 按置信度从高到低输出
    kept.sort(key=lambda d: -d[4])
    return kept


def draw_annotated(image, records):
    """
    在 BGR 图上绘制检测框与中文标签。

    ultralytics 的 results.plot() 使用英文标签且依赖默认字体，
    这里自行绘制以支持中文类别名与统一配色。
    """
    import cv2
    import Config

    out = image.copy()
    thickness = max(2, int(round(min(out.shape[:2]) / 320)))

    for r in records:
        color = _hex_to_bgr(Config.CLASS_COLORS[r.class_id]
                            if 0 <= r.class_id < len(Config.CLASS_COLORS)
                            else '#4F46E5')
        p1 = (r.xmin, r.ymin)
        p2 = (r.xmax, r.ymax)
        cv2.rectangle(out, p1, p2, color, thickness)

        # 标签底色条
        label = '{} {:.0f}%'.format(r.class_name_zh, r.confidence * 100)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, thickness)
        bar_h = th + baseline + 8
        top_y = max(0, r.ymin - bar_h)
        cv2.rectangle(out, (r.xmin, top_y), (r.xmin + tw + 10, top_y + bar_h),
                      color, -1)
        cv2.putText(out, label, (r.xmin + 5, top_y + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return out


def _hex_to_bgr(hex_color):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def load_model_info(model_path):
    """读取模型基本信息，用于界面展示。"""
    info = {'params': 0, 'gflops': 0, 'layers': 0, 'size_mb': 0}
    try:
        if os.path.exists(model_path):
            info['size_mb'] = round(os.path.getsize(model_path) / 1024 / 1024, 1)
    except OSError:
        pass
    return info
