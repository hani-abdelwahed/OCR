"""Local vision-language OCR models via transformers (Nuqta-OCR, Baseer, dots.ocr ...).

Confidence = geometric mean of the generated tokens' probabilities, which is the
signal we will use later to decide when to fall back to the cloud LLM."""
from __future__ import annotations

import math

from PIL import Image

from .base import Engine, PageResult

PROMPTS = {
    # Prompt from the Nuqta model card ("as-written" mode).
    "nuqta": "Transcribe the Arabic text in this image exactly as written.",
    "generic": (
        "Transcribe all text in this image exactly as written, in natural reading order. "
        "The page may contain Arabic and English. Output plain text only."
    ),
}

MODELS = {
    "nuqta": "SalahALHaismawi/Nuqta-Arabic-OCR-4B",
    "nuqta-small": "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B",
}

MAX_PIXELS = 2_400_000  # Nuqta card: cap at ~2.4 MP


def _prepare(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w * h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (w * h))
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


class VLMEngine(Engine):
    def __init__(self, key: str = "nuqta", model_id: str | None = None, prompt: str | None = None,
                 max_new_tokens: int = 8192, load_in_8bit: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.name = key
        model_id = model_id or MODELS[key]
        self.prompt = prompt or PROMPTS.get(key.split("-")[0], PROMPTS["generic"])
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        quant = {}
        if load_in_8bit:  # needs bitsandbytes; keeps the 4B model inside 8 GB VRAM
            from transformers import BitsAndBytesConfig
            quant = {"quantization_config": BitsAndBytesConfig(load_in_8bit=True), "device_map": {"": 0}}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, **({"device_map": "auto"} | quant)
        ).eval()

    def recognize(self, page):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": _prepare(page)},
            {"type": "text", "text": self.prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )
        new_tokens = out.sequences[:, inputs["input_ids"].shape[1]:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        logp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        conf = float(self.torch.exp(logp.float().mean())) if logp.numel() else None
        return PageResult(text=text.strip(), confidence=conf)
