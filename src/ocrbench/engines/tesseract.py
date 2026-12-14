"""Tesseract baseline (ara+eng)."""
from __future__ import annotations

from .base import Engine, PageResult


class TesseractEngine(Engine):
    name = "tesseract"

    def __init__(self, lang: str = "ara+eng"):
        import pytesseract

        self.pt = pytesseract
        self.lang = lang

    def recognize(self, page):
        data = self.pt.image_to_data(page, lang=self.lang, output_type=self.pt.Output.DICT)
        confs = [float(c) for c in data["conf"] if float(c) >= 0]
        text = self.pt.image_to_string(page, lang=self.lang)
        return PageResult(text=text, confidence=(sum(confs) / len(confs) / 100) if confs else None)
