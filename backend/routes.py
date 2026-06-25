"""
API route definitions.

All request/response logic lives here; heavy lifting is delegated to services.
"""

import logging
import os
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from backend.config import settings
from services.aggregator import aggregate_results
from services.counter import count_fruits
from services.describer import describe_image
from services.detector import detect_fruits

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Serve the single-page frontend application."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@router.get("/frontend/{filename:path}", include_in_schema=False)
async def serve_frontend_assets(filename: str):
    """Serve CSS / JS assets for the frontend."""
    asset_path = FRONTEND_DIR / filename
    if not asset_path.exists():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(str(asset_path))


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@router.get("/health", tags=["System"])
async def health_check():
    """Simple liveness probe."""
    return {"status": "ok", "version": settings.APP_VERSION}


# ---------------------------------------------------------------------------
# Main inference endpoint
# ---------------------------------------------------------------------------


def _validate_upload(file: UploadFile) -> None:
    """
    Validate file extension and size.

    Raises:
        HTTPException: if the file is invalid.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided.",
        )

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '.{ext}'. "
                f"Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            ),
        )


@router.post(
    "/upload",
    tags=["Inference"],
    summary="Detect and describe fruits in an uploaded image",
    response_description="Fruit counts from YOLO + natural-language description from Qwen",
)
async def upload_image(
    image: Annotated[UploadFile, File(description="Fruit image to analyse")],
):
    """
    Accept an image, run YOLO11 + Qwen2.5-VL inference, and return merged results.

    Returns:
        JSON with keys:
            - ``fruit_counts``  – dict of fruit name → integer count
            - ``detections``    – list of individual YOLO detections with bbox & confidence
            - ``description``   – natural-language description from Qwen
            - ``annotated_image_url`` – URL of the annotated image (bounding boxes drawn)
    """
    _validate_upload(image)

    # Persist upload with a unique name to avoid race conditions
    ext = image.filename.rsplit(".", 1)[-1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = Path(settings.UPLOAD_DIR) / unique_name

    try:
        content = await image.read()
        if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
            )
        save_path.write_bytes(content)
        logger.info("Saved upload to %s (%d bytes)", save_path, len(content))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to save uploaded file.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save uploaded image.",
        ) from exc

    try:
        # Run both models
        detections, annotated_path = detect_fruits(str(save_path))
        fruit_counts = count_fruits(detections)
        description = describe_image(str(save_path))

        # Merge results
        result = aggregate_results(
            detections=detections,
            fruit_counts=fruit_counts,
            description=description,
            original_image_url=f"/uploads/{unique_name}",
            annotated_image_url=(
                f"/uploads/{Path(annotated_path).name}" if annotated_path else None
            ),
        )

        logger.info(
            "Inference complete | counts=%s | description_len=%d",
            fruit_counts,
            len(description),
        )
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference pipeline failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Batch processing endpoint
# ---------------------------------------------------------------------------


@router.post(
    "/upload/batch",
    tags=["Inference"],
    summary="Analyse multiple images in one request",
)
async def upload_batch(
    images: Annotated[
        list[UploadFile], File(description="List of fruit images to analyse")
    ],
):
    """Process multiple images and return a list of results."""
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No images provided."
        )
    if len(images) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch size limited to 10 images.",
        )

    results = []
    for file in images:
        try:
            _validate_upload(file)
            ext = file.filename.rsplit(".", 1)[-1].lower()
            unique_name = f"{uuid.uuid4().hex}.{ext}"
            save_path = Path(settings.UPLOAD_DIR) / unique_name
            content = await file.read()
            save_path.write_bytes(content)

            detections, annotated_path = detect_fruits(str(save_path))
            fruit_counts = count_fruits(detections)
            description = describe_image(str(save_path))
            result = aggregate_results(
                detections=detections,
                fruit_counts=fruit_counts,
                description=description,
                original_image_url=f"/uploads/{unique_name}",
                annotated_image_url=(
                    f"/uploads/{Path(annotated_path).name}"
                    if annotated_path
                    else None
                ),
            )
            result["filename"] = file.filename
            results.append(result)
        except Exception as exc:
            results.append({"filename": file.filename, "error": str(exc)})

    return JSONResponse(content={"results": results})
