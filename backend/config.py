"""
Application configuration using environment variables with sensible defaults.
"""

import os
from typing import List


class Settings:
    """Central configuration for the Fruit AI application."""

    # App metadata
    APP_TITLE: str = "Fruit AI – Detection & Description"
    APP_DESCRIPTION: str = (
        "Upload a fruit image and get AI-powered detection counts (YOLO11) "
        "plus a natural-language description (Qwen2.5-VL)."
    )
    APP_VERSION: str = "1.0.0"

    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # CORS
    CORS_ORIGINS: List[str] = os.getenv("CORS_ORIGINS", "*").split(",")

    # Directories
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "uploads")
    STATIC_DIR: str = os.getenv("STATIC_DIR", "static")

    # YOLO model
    YOLO_MODEL_PATH: str = os.getenv("YOLO_MODEL_PATH", "yolo11n.pt")
    YOLO_CONFIDENCE_THRESHOLD: float = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
    YOLO_IOU_THRESHOLD: float = float(os.getenv("YOLO_IOU", "0.45"))

    # Qwen model
    QWEN_MODEL_ID: str = os.getenv(
        "QWEN_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"
    )
    QWEN_MAX_NEW_TOKENS: int = int(os.getenv("QWEN_MAX_NEW_TOKENS", "512"))
    QWEN_DEVICE: str = os.getenv("QWEN_DEVICE", "auto")  # "auto" | "cpu" | "cuda"

    # Upload constraints
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    ALLOWED_EXTENSIONS: List[str] = ["jpg", "jpeg", "png", "webp", "bmp", "tiff"]


settings = Settings()
