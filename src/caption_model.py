"""
Hugging Face BLIP image captioning wrapper.
Loads model once; caches captions per path.
"""
from __future__ import annotations

import logging
import torch
from PIL import Image
from transformers import BlipConfig, BlipForConditionalGeneration, BlipProcessor

from config import (
    BLIP_MAX_NEW_TOKENS,
    BLIP_MODEL_ID,
    BLIP_NO_REPEAT_NGRAM_SIZE,
    BLIP_REPETITION_PENALTY,
    IMAGE_MAX_LONG_EDGE,
)

model = None
processor = None
cache: dict[str, str] = {}


def get_model():
    global model, processor
    if model is None:
        processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
        config = BlipConfig.from_pretrained(BLIP_MODEL_ID)
        config.text_config.tie_word_embeddings = False
        # The BLIP checkpoint saves both tied weight tensors explicitly, so
        # Transformers warns that it won't tie them even when the config says to.
        # Setting tie_word_embeddings=False above is correct; we suppress the
        # redundant log message that fires before the config is fully applied.
        _hf_logger = logging.getLogger("transformers.modeling_utils")
        _prev_level = _hf_logger.level
        _hf_logger.setLevel(logging.ERROR)
        try:
            model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID, config=config)
        finally:
            _hf_logger.setLevel(_prev_level)
        model.eval()
    return processor, model


def resize_image(img: Image.Image, max_long_edge: int = IMAGE_MAX_LONG_EDGE) -> Image.Image:
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge:
        return img
    scale = max_long_edge / long_edge
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def caption_image(image_path: str) -> str:
    """
    Generate a raw caption for the given image path.
    Results are cached in-process.
    """
    if image_path in cache:
        return cache[image_path]

    img = Image.open(image_path).convert("RGB")
    img = resize_image(img)

    blip_processor, blip_model = get_model()
    inputs = blip_processor(images=img, return_tensors="pt")
    with torch.no_grad():
        out = blip_model.generate(
            **inputs,
            max_new_tokens=BLIP_MAX_NEW_TOKENS,
            no_repeat_ngram_size=BLIP_NO_REPEAT_NGRAM_SIZE,
            repetition_penalty=BLIP_REPETITION_PENALTY,
        )
    raw = blip_processor.decode(out[0], skip_special_tokens=True).strip()

    cache[image_path] = raw
    return raw
