"""
Unit tests for the counter service.
"""
import pytest
from services.counter import count_fruits, total_count


class TestCountFruits:
    def test_empty_detections(self):
        assert count_fruits([]) == {}

    def test_single_class(self):
        detections = [
            {"class": "apple", "confidence": 0.97, "bbox": [0, 0, 100, 100]},
            {"class": "apple", "confidence": 0.92, "bbox": [110, 0, 200, 100]},
        ]
        result = count_fruits(detections)
        assert result == {"apple": 2}

    def test_multiple_classes(self):
        detections = [
            {"class": "apple",  "confidence": 0.97, "bbox": [0, 0, 100, 100]},
            {"class": "banana", "confidence": 0.88, "bbox": [110, 0, 200, 100]},
            {"class": "apple",  "confidence": 0.90, "bbox": [210, 0, 300, 100]},
            {"class": "orange", "confidence": 0.75, "bbox": [310, 0, 400, 100]},
            {"class": "banana", "confidence": 0.82, "bbox": [410, 0, 500, 100]},
            {"class": "banana", "confidence": 0.79, "bbox": [510, 0, 600, 100]},
        ]
        result = count_fruits(detections)
        assert result["apple"] == 2
        assert result["banana"] == 3
        assert result["orange"] == 1

    def test_sorted_by_count_descending(self):
        detections = [
            {"class": "apple", "confidence": 0.9, "bbox": []},
            {"class": "banana", "confidence": 0.8, "bbox": []},
            {"class": "banana", "confidence": 0.8, "bbox": []},
            {"class": "banana", "confidence": 0.8, "bbox": []},
        ]
        result = count_fruits(detections)
        keys = list(result.keys())
        assert keys[0] == "banana"
        assert keys[1] == "apple"

    def test_missing_class_key_defaults_to_unknown(self):
        detections = [{"confidence": 0.7, "bbox": [0, 0, 100, 100]}]
        result = count_fruits(detections)
        assert "unknown" in result

    def test_count_values_are_integers(self):
        detections = [{"class": "apple", "confidence": 0.9, "bbox": []}]
        result = count_fruits(detections)
        for v in result.values():
            assert isinstance(v, int)


class TestTotalCount:
    def test_total_empty(self):
        assert total_count({}) == 0

    def test_total_multiple(self):
        assert total_count({"apple": 3, "banana": 2, "orange": 1}) == 6

    def test_total_single(self):
        assert total_count({"mango": 5}) == 5
