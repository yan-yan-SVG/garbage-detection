# -*- coding: utf-8 -*-
"""结果导出的测试。"""

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from UIProgram.core.detector import DetectionRecord, DetectionResult  # noqa: E402
from UIProgram.core.exporter import (CSV_FIELDS, export_csv,  # noqa: E402
                                     export_json, export_summary)


def _make_results():
    records = [
        DetectionRecord(1, 'a.jpg', 0, 'Recyclable', '可回收垃圾', 0.91,
                        10, 20, 30, 40, 55.0),
        DetectionRecord(2, 'a.jpg', 2, 'Kitchen', '厨余垃圾', 0.62,
                        50, 60, 70, 80, 55.0),
    ]
    return [DetectionResult(records=records, inference_ms=55.0,
                             image_width=100, image_height=100,
                             source='a.jpg')]


class TestExportCsv:
    def test_writes_header_and_rows(self, tmp_path):
        out = tmp_path / 'out.csv'
        export_csv(_make_results(), str(out))
        with open(out, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.reader(f))
        assert rows[0] == CSV_FIELDS
        assert len(rows) == 3
        assert rows[1][3] == '可回收垃圾'
        assert rows[1][0] == '1'

    def test_uses_utf8_bom_for_excel(self, tmp_path):
        """Excel 直接打开中文 CSV 需要 BOM，否则乱码。"""
        out = tmp_path / 'out.csv'
        export_csv(_make_results(), str(out))
        assert open(out, 'rb').read(3) == b'\xef\xbb\xbf'

    def test_creates_missing_directory(self, tmp_path):
        out = tmp_path / 'nested' / 'dir' / 'out.csv'
        export_csv(_make_results(), str(out))
        assert out.exists()

    def test_no_absolute_path_leaks(self, tmp_path):
        out = tmp_path / 'out.csv'
        export_csv(_make_results(), str(out))
        content = open(out, encoding='utf-8-sig').read()
        assert 'C:\\' not in content
        assert 'D:\\' not in content


class TestExportJson:
    def test_structure(self, tmp_path):
        out = tmp_path / 'out.json'
        export_json(_make_results(), str(out))
        data = json.load(open(out, encoding='utf-8'))
        assert data['summary']['total_images'] == 1
        assert data['summary']['total_detections'] == 2
        assert data['results'][0]['detections'][0]['class_name_zh'] == '可回收垃圾'

    def test_extra_metadata(self, tmp_path):
        out = tmp_path / 'out.json'
        export_json(_make_results(), str(out), extra={'backend': 'onnx'})
        data = json.load(open(out, encoding='utf-8'))
        assert data['meta']['backend'] == 'onnx'

    def test_chinese_not_escaped(self, tmp_path):
        out = tmp_path / 'out.json'
        export_json(_make_results(), str(out))
        assert '可回收垃圾' in open(out, encoding='utf-8').read()


class TestExportSummary:
    def test_aggregates_by_class(self, tmp_path):
        out = tmp_path / 'summary.csv'
        export_summary(_make_results(), str(out))
        with open(out, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert {r['class_name_zh'] for r in rows} == {'可回收垃圾', '厨余垃圾'}
