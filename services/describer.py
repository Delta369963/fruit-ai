"""
Image description service.

Sends the uploaded image to Qwen2.5-VL with a carefully crafted prompt and
returns a natural-language fruit description.
"""

import logging
import os

from models.qwen_model import qwen_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
_DESCRIPTION_PROMPT = (
    "You are an expert fruit analysis assistant.\n\n"
    "Analyse the uploaded image carefully.\n\n"
    "Identify all visible fruit types.\n\n"
    "Describe:\n"
    "- Colours of each fruit\n"
    "- Overall arrangement and presentation\n"
    "- Freshness (fresh, overripe, bruised, etc.) if visually inferable\n"
    "- Ripeness if visually obvious\n\n"
    "Do NOT count the fruits — only describe them.\n\n"
    "Return your answer in plain, fluent English as a single paragraph. "
    "Keep it concise (2–4 sentences)."
)


def describe_image(image_path: str) -> str:
    """
    Generate a natural-language description of fruits in the image.

    Args:
        image_path: Path to the image file to describe.

    Returns:
        A plain-English description string from Qwen.

    Raises:
        FileNotFoundError: if the image file does not exist.
        RuntimeError:      if Qwen model inference fails.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        description = qwen_model.generate(
            image_path=image_path,
            prompt=_DESCRIPTION_PROMPT,
        )
        if not description:
            description = "No description could be generated for the uploaded image."
        return description
    except Exception as exc:
        logger.exception("Qwen description failed for '%s'.", image_path)
        raise RuntimeError(f"Image description failed: {exc}") from exc
