from __future__ import annotations

from .base import Engine, PageResult


def make_engine(spec: str) -> Engine:
    """spec examples: paddle, paddle-en, tesseract, nuqta, nuqta-small, gemini,
    gemini:gemini-2.5-flash, vlm:<hf-model-id>"""
    name, _, arg = spec.partition(":")
    if name == "paddle":
        from .paddle import PaddleEngine
        return PaddleEngine("arabic")
    if name == "paddle-en":
        from .paddle import PaddleEngine
        return PaddleEngine("en")
    if name == "tesseract":
        from .tesseract import TesseractEngine
        return TesseractEngine()
    if name in ("nuqta", "nuqta-small"):
        from .vlm import VLMEngine
        return VLMEngine(name)
    if name == "vlm":
        from .vlm import VLMEngine
        return VLMEngine(key=arg.split("/")[-1], model_id=arg)
    if name == "gemini":
        from .gemini import GeminiEngine
        return GeminiEngine(arg or "gemini-2.5-pro")
    raise ValueError(f"Unknown engine: {spec}")


__all__ = ["Engine", "PageResult", "make_engine"]
