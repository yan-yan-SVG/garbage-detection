# -*- coding: utf-8 -*-
"""
半自动标注工具的测试。

重点验证「模型预标注 -> 人工校正 -> 导出 YOLO 标签」这条链路，
尤其是标签格式能否被训练脚本直接消费。
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from UIProgram.tools.annotator_canvas import Box  # noqa: E402


class TestBox:
    def test_to_yolo_normalizes_by_image_size(self):
        b = Box(2, 100, 200, 300, 400)
        cls, cx, cy, w, h = b.to_yolo(640, 480)
        assert cls == 2
        assert cx == pytest.approx(200 / 640)
        assert cy == pytest.approx(300 / 480)
        assert w == pytest.approx(200 / 640)
        assert h == pytest.approx(200 / 480)

    def test_to_yolo_is_relative(self):
        # 框从 0 到 50，中心在 25，宽 50
        b = Box(0, 0, 0, 50, 50)
        _cls, cx, cy, w, h = b.to_yolo(200, 200)
        assert cx == pytest.approx(0.125)
        assert cy == pytest.approx(0.125)
        assert w == pytest.approx(0.25)
        assert h == pytest.approx(0.25)

    def test_to_yolo_rejects_invalid_size(self):
        b = Box(0, 0, 0, 1, 1)
        with pytest.raises(ValueError):
            b.to_yolo(0, 0)

    def test_copy_is_independent(self):
        b = Box(1, 10, 10, 20, 20)
        c = b.copy()
        c.x1 = 999
        assert b.x1 == 10
        assert c.cls == b.cls
        assert c.auto == b.auto

    def test_width_height(self):
        b = Box(0, 10, 20, 40, 60)
        assert b.w == 30
        assert b.h == 40


class TestYoloLabelRoundTrip:
    """导出的标签必须能被训练侧原样读回。"""

    def test_written_line_parses_back(self, tmp_path):
        from detect_tools import parse_yolo_label

        boxes = [Box(0, 100, 200, 300, 400),
                 Box(3, 0, 0, 640, 480)]
        out = tmp_path / 'img.txt'
        with open(out, 'w', encoding='utf-8') as f:
            for b in boxes:
                cls, cx, cy, w, h = b.to_yolo(640, 480)
                f.write('{} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
                    cls, cx, cy, w, h))

        lines = open(out, encoding='utf-8').read().strip().split('\n')
        parsed = [parse_yolo_label(ln) for ln in lines]
        assert parsed[0][0] == 0
        assert parsed[0][1] == pytest.approx(200 / 640, abs=1e-4)
        assert parsed[0][3] == pytest.approx(200 / 640, abs=1e-4)
        assert parsed[1][0] == 3
        # 所有值都必须在 0~1 之间，否则训练读到的就是错的
        for row in parsed:
            assert all(0.0 <= v <= 1.0 for v in row[1:])

    def test_class_id_in_valid_range(self):
        """类别 id 必须落在 0~3，否则训练会直接报错。"""
        import Config
        for b in [Box(0, 0, 0, 1, 1), Box(3, 0, 0, 1, 1)]:
            cls = b.to_yolo(100, 100)[0]
            assert 0 <= cls < len(Config.CLASSES)
