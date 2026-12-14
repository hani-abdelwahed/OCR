from __future__ import annotations

from .base import Engine, PageResult


def make_engine(spec: str) -> Engine:
    """spec examples: paddle, paddle-en, tesseract, nuqta, nuqta-small, gemini,
    gemini:gemini-2.5-flash, vlm:<hf-model-id>"""
    name, _, arg = spec.partition(":")
    if name == "paddle":
        from .paddle import PaddleEngine
        return PaddleEngine("ar")  # PaddleOCR 3.x language code (was "arabic")
    if name == "paddle-en":
        from .paddle import PaddleEngine
        return PaddleEngine("en")
    if name == "tesseract":
        from .tesseract import TesseractEngine
        return TesseractEngine()
    if name in ("nuqta", "nuqta-small"):
        from .vlm import VLMEngine
        return VLMEngine(name)
    if name == "nuqta-8bit":  # 4B in 8-bit (bitsandbytes) so it fits an 8 GB GPU
        from .vlm import MODELS, VLMEngine
        return VLMEngine(name, model_id=MODELS["nuqta"], load_in_8bit=True)
    if name == "vlm":
        from .vlm import VLMEngine
        return VLMEngine(key=arg.split("/")[-1], model_id=arg)
    if name == "gemini":
        from .gemini import GeminiEngine
        return GeminiEngine(arg or "gemini-3.8-flash")
    raise ValueError(f"Unknown engine: {spec}")


__all__ = ["Engine", "PageResult", "make_engine"]
