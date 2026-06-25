"""
Integration tests for the FastAPI routes using TestClient.

These tests mock both AI models so they can run without GPU.
"""
import io
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image


# ─── Patch model singletons before importing the app ────────────────────────
@pytest.fixture(scope="module")
def client():
    """Create a test client with mocked models."""
    mock_yolo = MagicMock()
    mock_yolo.is_loaded = True
    mock_yolo.load.return_value = None
    mock_yolo.predict.return_value = [
        {"class": "apple",  "confidence": 0.97, "bbox": [10.0, 10.0, 110.0, 110.0]},
        {"class": "banana", "confidence": 0.88, "bbox": [120.0, 10.0, 220.0, 110.0]},
    ]

    mock_qwen = MagicMock()
    mock_qwen.is_loaded = True
    mock_qwen.load.return_value = None
    mock_qwen.generate.return_value = (
        "The image shows a fresh red apple and a ripe yellow banana arranged on a plate."
    )

    with (
        patch("models.yolo_detector.yolo_model", mock_yolo),
        patch("models.qwen_model.qwen_model", mock_qwen),
    ):
        from backend.app import app
        yield TestClient(app, raise_server_exceptions=False)


def _make_image_bytes(fmt="JPEG") -> bytes:
    """Create a tiny in-memory image for upload."""
    buf = io.BytesIO()
    img = Image.new("RGB", (200, 200), color=(100, 150, 200))
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestHealthEndpoint:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


class TestUploadEndpoint:
    def test_upload_valid_jpeg(self, client):
        img_bytes = _make_image_bytes("JPEG")
        resp = client.post(
            "/upload",
            files={"image": ("test.jpg", img_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "fruit_counts" in data
        assert "description" in data
        assert "total_fruits" in data
        assert "detections" in data

    def test_upload_valid_png(self, client):
        img_bytes = _make_image_bytes("PNG")
        resp = client.post(
            "/upload",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert resp.status_code == 200

    def test_upload_unsupported_format(self, client):
        resp = client.post(
            "/upload",
            files={"image": ("test.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 415

    def test_upload_no_file(self, client):
        resp = client.post("/upload")
        assert resp.status_code == 422  # FastAPI validation error

    def test_response_schema(self, client):
        img_bytes = _make_image_bytes("JPEG")
        resp = client.post(
            "/upload",
            files={"image": ("fruit.jpg", img_bytes, "image/jpeg")},
        )
        data = resp.json()
        assert isinstance(data["fruit_counts"], dict)
        assert isinstance(data["total_fruits"], int)
        assert isinstance(data["detections"], list)
        assert isinstance(data["description"], str)
