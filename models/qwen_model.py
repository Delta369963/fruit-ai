"""
Qwen2.5-VL vision-language model wrapper.

Loads the model once at startup and exposes a ``generate`` method for reuse.
"""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class QwenModel:
    """
    Singleton-style wrapper around the Qwen2.5-VL-3B-Instruct model.

    The model and processor are loaded from HuggingFace (or local cache)
    on first call to :meth:`load`. Subsequent calls are no-ops.

    Usage::

        from models.qwen_model import qwen_model

        qwen_model.load()
        text = qwen_model.generate(image_path="path/to/image.jpg", prompt="…")
    """

    def __init__(self, model_id: str, max_new_tokens: int, device_mode: str):
        self._model_id = model_id
        self._max_new_tokens = max_new_tokens
        self._device_mode = device_mode  # "auto" | "cpu" | "cuda"
        self._model = None
        self._processor = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load model + processor into memory (idempotent)."""
        if self._model is not None:
            logger.debug("Qwen model already loaded – skipping.")
            return

        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            logger.info("Loading Qwen model '%s' …", self._model_id)

            torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            if self._device_mode == "auto":
                device_map = "auto" if torch.cuda.is_available() else None
            elif self._device_mode == "cpu":
                device_map = None
            else:
                device_map = self._device_mode

            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self._model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
            self._processor = AutoProcessor.from_pretrained(self._model_id)

            if device_map is None:
                self._model = self._model.to("cpu")

            logger.info("Qwen model loaded successfully.")
        except Exception as exc:
            logger.exception("Failed to load Qwen model.")
            raise RuntimeError(f"Qwen model loading failed: {exc}") from exc

    def unload(self) -> None:
        """Release model and processor resources."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Qwen model unloaded.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def generate(self, image_path: str, prompt: str) -> str:
        """
        Generate a text response for the given image and prompt.

        Args:
            image_path: Path to the image file to analyse.
            prompt:     System/user instruction text.

        Returns:
            The generated text as a plain string.

        Raises:
            RuntimeError: if the model has not been loaded.
        """
        if self._model is None or self._processor is None:
            raise RuntimeError("Qwen model is not loaded. Call load() first.")

        from PIL import Image
        from qwen_vl_utils import process_vision_info  # part of transformers extras

        logger.debug("Running Qwen inference on '%s'", image_path)

        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Prepare inputs using the chat template
        text_input = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self._processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        # Move tensors to the same device as the model
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
            )

        # Strip input tokens to get only the generated part
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        result = output_text[0].strip() if output_text else ""
        logger.debug("Qwen output: %s", result[:120])
        return result

    @property
    def is_loaded(self) -> bool:
        """Return True if the model is currently loaded."""
        return self._model is not None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
from backend.config import settings  # noqa: E402

qwen_model = QwenModel(
    model_id=settings.QWEN_MODEL_ID,
    max_new_tokens=settings.QWEN_MAX_NEW_TOKENS,
    device_mode=settings.QWEN_DEVICE,
)
