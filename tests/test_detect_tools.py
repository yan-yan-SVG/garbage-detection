# -*- coding: utf-8 -*-
"""标注解析与坐标转换的测试。"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detect_tools import (location_to_yolo, parse_yolo_label,  # noqa: E402
                          yolo_to_location)


class TestParseYoloLabel:
    """标注解析必须安全，且不依赖 eval。"""

    def test_parses_standard_line(self):
        assert parse_yolo_label('2 0.5 0.5 0.2 0.3') == (2, 0.5, 0.5, 0.2, 0.3)

    def test_parses_extra_whitespace(self):
        assert parse_yolo_label('  1   0.25  0.75  0.1  0.2 ') == \
            (1, 0.25, 0.75, 0.1, 0.2)

    def test_rejects_short_line(self):
        with pytest.raises(ValueError):
            parse_yolo_label('0 0.5 0.5')

    def test_does_not_execute_code(self):
        """曾经的实现用 eval() 解析标注，这里锁定住「不执行任意代码」。"""
        payload = '__import__("os").system("echo pwned")'
        with pytest.raises(ValueError):
            parse_yolo_label(payload)


class TestCoordinateRoundTrip:
    """坐标换算必须能无损往返，否则检测框会整体偏移。"""

    @pytest.mark.parametrize('w,h', [(500, 500), (1920, 1080), (640, 480)])
    @pytest.mark.parametrize('box', [[0, 0, 100, 100],
                                      [50, 60, 200, 300],
                                      [10, 20, 30, 40]])
    def test_round_trip(self, w, h, box):
        yolo = location_to_yolo(w, h, box)
        back = yolo_to_location(w, h, yolo)
        for a, b in zip(box, back):
            assert abs(a - b) <= 2, '{} -> {} -> {}'.format(box, yolo, back)

    def test_yolo_center_maps_to_pixel_center(self):
        x1, y1, x2, y2 = yolo_to_location(100, 100, [0.5, 0.5, 0.2, 0.4])
        assert (x1 + x2) / 2 == pytest.approx(50, abs=1)
        assert (y1 + y2) / 2 == pytest.approx(50, abs=1)

    def test_full_width_box_spans_pixels(self):
        x1, _y1, x2, _y2 = yolo_to_location(200, 200, [0.5, 0.5, 1.0, 1.0])
        assert x1 <= 0
        assert x2 >= 200
