"""
Result aggregator service.

Merges YOLO detection results with the Qwen description into a single
structured response dict.
"""

import logging
from typing import Dict, List, Optional

from services.counter import total_count

logger = logging.getLogger(__name__)


def aggregate_results(
    *,
    detections: List[dict],
    fruit_counts: Dict[str, int],
    description: str,
    original_image_url: Optional[str] = None,
    annotated_image_url: Optional[str] = None,
) -> dict:
    """
    Merge YOLO and Qwen outputs into a single structured response.

    Args:
        detections:          Raw YOLO detection list (class, confidence, bbox).
        fruit_counts:        Per-class count dict from the counter service.
        description:         Natural-language description from Qwen.
        original_image_url:  Public URL of the original uploaded image.
        annotated_image_url: Public URL of the annotated image (with bboxes).

    Returns:
        A dict suitable for JSON serialisation with the following keys:

        - ``fruit_counts``         – {class: count}
        - ``total_fruits``         – int
        - ``detections``           – list of detection objects
        - ``description``          – str
        - ``original_image_url``   – str | None
        - ``annotated_image_url``  – str | None
    """
    total = total_count(fruit_counts)

    result = {
        "fruit_counts": fruit_counts,
        "total_fruits": total,
        "detections": detections,
        "description": description,
        "original_image_url": original_image_url,
        "annotated_image_url": annotated_image_url,
    }

    logger.debug(
        "Aggregated result: %d fruit class(es), %d total, description_len=%d",
        len(fruit_counts),
        total,
        len(description),
    )
    return result
