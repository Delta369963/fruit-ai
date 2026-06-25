"""
Fruit detection service.

Wraps the YOLO model to detect fruits in an image and optionally draw
annotated bounding boxes on the output image.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from models.yolo_detector import yolo_model
from backend.config import settings

logger = logging.getLogger(__name__)

# Colour palette for bounding boxes (one per class index, cycles if needed)
_COLOURS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
    "#DDA0DD", "#98D8C8", "#F7DC6F", "#82E0AA", "#F1948A",
    "#85C1E9", "#F8C471", "#AED6F1", "#A9DFBF", "#F9E79F",
]


def _get_colour(class_name: str, colour_map: dict) -> str:
    """Return a consistent colour for a class name."""
    if class_name not in colour_map:
        colour_map[class_name] = _COLOURS[len(colour_map) % len(_COLOURS)]
    return colour_map[class_name]


def _draw_annotations(image_path: str, detections: List[dict]) -> Optional[str]:
    """
    Draw bounding boxes and labels on a copy of the image.

    Args:
        image_path:  Path to the original image.
        detections:  List of detection dicts from YOLO.

    Returns:
        Path to the annotated image, or None on failure.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img, "RGBA")

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
            small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except OSError:
            # Fallback: built-in PIL font (no TTF available)
            font = ImageFont.load_default()
            small_font = font

        colour_map: dict = {}
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = det["class"]
            conf = det["confidence"]
            colour_hex = _get_colour(label, colour_map)

            # Semi-transparent fill
            draw.rectangle(
                [x1, y1, x2, y2],
                outline=colour_hex,
                width=3,
            )

            # Label background
            text = f"{label} {conf:.0%}"
            bbox_text = draw.textbbox((x1, y1 - 22), text, font=font)
            draw.rectangle(bbox_text, fill=colour_hex + "CC")
            draw.text((x1, y1 - 22), text, fill="white", font=font)

        # Save annotated image alongside the original
        stem = Path(image_path).stem
        annotated_name = f"{stem}_annotated.jpg"
        annotated_path = Path(settings.UPLOAD_DIR) / annotated_name
        img.save(str(annotated_path), quality=90)
        return str(annotated_path)

    except Exception:
        logger.exception("Failed to draw annotations on '%s'", image_path)
        return None


def detect_fruits(image_path: str) -> Tuple[List[dict], Optional[str]]:
    """
    Run YOLO inference and produce annotated output.

    Args:
        image_path: Path to the uploaded image.

    Returns:
        Tuple of:
            - List of detection dicts (class, confidence, bbox)
            - Path to the annotated image (or None if annotation failed)

    Raises:
        RuntimeError: propagated from the YOLO model if inference fails.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    detections = yolo_model.predict(image_path)
    annotated_path = _draw_annotations(image_path, detections)

    return detections, annotated_path
