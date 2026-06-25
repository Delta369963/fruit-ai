"""
YOLO11 object-detection model wrapper.

Loads the model once, exposes a single ``predict`` method for reuse.
"""

import logging
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)


class YOLOModel:
    """
    Singleton-style wrapper around an Ultralytics YOLO model.

    Usage::

        from models.yolo_detector import yolo_model

        yolo_model.load()
        results = yolo_model.predict("path/to/image.jpg")
    """

    def __init__(self, model_path: str, confidence: float, iou: float):
        self._model_path = model_path
        self._confidence = confidence
        self._iou = iou
        self._model = None
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the YOLO model into memory (idempotent)."""
        if self._model is not None:
            logger.debug("YOLO model already loaded – skipping.")
            return

        try:
            from ultralytics import YOLO  # import here to keep startup fast

            logger.info(
                "Loading YOLO model from '%s' on device '%s' …",
                self._model_path,
                self._device,
            )
            self._model = YOLO(self._model_path)
            logger.info("YOLO model loaded successfully.")
        except Exception as exc:
            logger.exception("Failed to load YOLO model.")
            raise RuntimeError(f"YOLO model loading failed: {exc}") from exc

    def unload(self) -> None:
        """Release model resources."""
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("YOLO model unloaded.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, image_path: str) -> List[dict]:
        """
        Run YOLO inference on a single image.

        Args:
            image_path: Absolute or relative path to the image file.

        Returns:
            List of detection dicts, each containing:
                - ``class``      (str)   – class label
                - ``confidence`` (float) – detection confidence in [0, 1]
                - ``bbox``       (list)  – [x1, y1, x2, y2] in pixel coordinates

        Raises:
            RuntimeError: if the model has not been loaded yet.
            ValueError:   if inference produces an unexpected result format.
        """
        if self._model is None:
            raise RuntimeError("YOLO model is not loaded. Call load() first.")

        logger.debug("Running YOLO inference on '%s'", image_path)

        results = self._model.predict(
            source=image_path,
            conf=self._confidence,
            iou=self._iou,
            device=self._device,
            verbose=False,
        )

        detections: List[dict] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names  # {class_id: class_name}
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    {
                        "class": names.get(class_id, f"class_{class_id}"),
                        "confidence": round(confidence, 4),
                        "bbox": [
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2),
                        ],
                    }
                )

        logger.debug("YOLO detected %d objects.", len(detections))
        return detections

    @property
    def is_loaded(self) -> bool:
        """Return True if the model is currently loaded."""
        return self._model is not None


# ---------------------------------------------------------------------------
# Module-level singleton (imported by services and routes)
# ---------------------------------------------------------------------------
from backend.config import settings  # noqa: E402

yolo_model = YOLOModel(
    model_path=settings.YOLO_MODEL_PATH,
    confidence=settings.YOLO_CONFIDENCE_THRESHOLD,
    iou=settings.YOLO_IOU_THRESHOLD,
)
