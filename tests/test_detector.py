# -*- coding: utf-8 -*-
"""检测核心的测试：letterbox、NMS、双后端一致性。"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from UIProgram.core.detector import _letterbox, _nms  # noqa: E402


class TestLetterbox:
    def test_output_size_is_square(self):
        """正方形图缩放到目标尺寸，无补边。"""
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        padded, ratio, (dw, dh) = _letterbox(img, 640)
        assert padded.shape[:2] == (640, 640)
        assert ratio == pytest.approx(1.0)
        assert (dw, dh) == (0, 0)

    def test_upscale_small_image(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        padded, ratio, _off = _letterbox(img, 640)
        assert padded.shape[:2] == (640, 640)
        assert ratio == pytest.approx(6.4)

    def test_padding_is_added_for_wide_image(self):
        """
        宽图（640x480）缩放到 640x640 时按短边对齐，
        补边落在上下两侧（height 方向），左右不补。
        """
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        padded, ratio, (dw, dh) = _letterbox(img, 640)
        assert padded.shape[:2] == (640, 640)
        assert ratio == pytest.approx(1.0)
        assert dw == 0
        assert dh == pytest.approx(80)

    def test_padding_is_added_for_tall_image(self):
        """高图（480x640）同理，左右补边。"""
        img = np.zeros((640, 480, 3), dtype=np.uint8)
        padded, ratio, (dw, dh) = _letterbox(img, 640)
        assert padded.shape[:2] == (640, 640)
        assert ratio == pytest.approx(1.0)
        assert dh == 0
        assert dw == pytest.approx(80)

    def test_accepts_int_and_tuple(self):
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        a, _r, _o = _letterbox(img, 320)
        b, _r, _o = _letterbox(img, (320, 320))
        assert a.shape == b.shape


class TestNMS:
    """YOLO 的 NMS 是 class-aware 的：不同类别不应互相抑制。"""

    def test_same_class_overlap_is_suppressed(self):
        dets = [
            (0, 0, 100, 100, 0.9, 0),
            (5, 5, 105, 105, 0.8, 0),
        ]
        assert len(_nms(dets, 0.5)) == 1

    def test_different_class_overlap_is_kept(self):
        dets = [
            (0, 0, 100, 100, 0.9, 0),
            (5, 5, 105, 105, 0.8, 1),
        ]
        assert len(_nms(dets, 0.5)) == 2

    def test_non_overlapping_same_class_kept(self):
        dets = [
            (0, 0, 50, 50, 0.9, 0),
            (200, 200, 250, 250, 0.8, 0),
        ]
        assert len(_nms(dets, 0.5)) == 2

    def test_result_sorted_by_confidence(self):
        dets = [
            (0, 0, 50, 50, 0.6, 0),
            (200, 200, 250, 250, 0.9, 0),
        ]
        out = _nms(dets, 0.5)
        assert [d[4] for d in out] == [0.9, 0.6]

    def test_empty_input(self):
        assert _nms([], 0.5) == []
