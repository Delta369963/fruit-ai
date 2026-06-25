"""
Fruit counting service.

Aggregates individual YOLO detections into per-class counts.
"""

import logging
from collections import defaultdict
from typing import Dict, List

logger = logging.getLogger(__name__)


def count_fruits(detections: List[dict]) -> Dict[str, int]:
    """
    Count the number of detected instances per fruit class.

    Args:
        detections: List of detection dicts, each containing at minimum a
                    ``class`` key (str).

    Returns:
        A dict mapping class name → count, sorted by count descending.

    Example::

        >>> detections = [
        ...     {"class": "apple", "confidence": 0.97, "bbox": [...]},
        ...     {"class": "apple", "confidence": 0.91, "bbox": [...]},
        ...     {"class": "banana", "confidence": 0.88, "bbox": [...]},
        ... ]
        >>> count_fruits(detections)
        {"apple": 2, "banana": 1}
    """
    counts: Dict[str, int] = defaultdict(int)
    for det in detections:
        class_name = det.get("class", "unknown")
        counts[class_name] += 1

    # Sort by count descending, then alphabetically for stable output
    sorted_counts = dict(
        sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )

    logger.debug("Fruit counts: %s", sorted_counts)
    return sorted_counts


def total_count(fruit_counts: Dict[str, int]) -> int:
    """Return the total number of fruits detected across all classes."""
    return sum(fruit_counts.values())
