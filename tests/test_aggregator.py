"""
Unit tests for the aggregator service.
"""
import pytest
from services.aggregator import aggregate_results


SAMPLE_DETECTIONS = [
    {"class": "apple",  "confidence": 0.97, "bbox": [0, 0, 100, 100]},
    {"class": "banana", "confidence": 0.88, "bbox": [110, 0, 200, 100]},
]
SAMPLE_COUNTS = {"apple": 1, "banana": 1}
SAMPLE_DESC = "The image shows a fresh apple and a ripe banana on a white plate."


class TestAggregateResults:
    def test_returns_dict(self):
        result = aggregate_results(
            detections=SAMPLE_DETECTIONS,
            fruit_counts=SAMPLE_COUNTS,
            description=SAMPLE_DESC,
        )
        assert isinstance(result, dict)

    def test_required_keys_present(self):
        result = aggregate_results(
            detections=SAMPLE_DETECTIONS,
            fruit_counts=SAMPLE_COUNTS,
            description=SAMPLE_DESC,
        )
        assert "fruit_counts" in result
        assert "total_fruits" in result
        assert "detections" in result
        assert "description" in result
        assert "original_image_url" in result
        assert "annotated_image_url" in result

    def test_total_fruits_calculated(self):
        result = aggregate_results(
            detections=SAMPLE_DETECTIONS,
            fruit_counts={"apple": 3, "banana": 2},
            description=SAMPLE_DESC,
        )
        assert result["total_fruits"] == 5

    def test_optional_urls_none_by_default(self):
        result = aggregate_results(
            detections=[],
            fruit_counts={},
            description="empty",
        )
        assert result["original_image_url"] is None
        assert result["annotated_image_url"] is None

    def test_urls_passed_through(self):
        result = aggregate_results(
            detections=SAMPLE_DETECTIONS,
            fruit_counts=SAMPLE_COUNTS,
            description=SAMPLE_DESC,
            original_image_url="/uploads/img.jpg",
            annotated_image_url="/uploads/img_annotated.jpg",
        )
        assert result["original_image_url"] == "/uploads/img.jpg"
        assert result["annotated_image_url"] == "/uploads/img_annotated.jpg"

    def test_description_preserved(self):
        result = aggregate_results(
            detections=[],
            fruit_counts={},
            description=SAMPLE_DESC,
        )
        assert result["description"] == SAMPLE_DESC

    def test_detections_passed_through(self):
        result = aggregate_results(
            detections=SAMPLE_DETECTIONS,
            fruit_counts=SAMPLE_COUNTS,
            description=SAMPLE_DESC,
        )
        assert result["detections"] == SAMPLE_DETECTIONS
