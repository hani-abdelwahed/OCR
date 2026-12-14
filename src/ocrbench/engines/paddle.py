"""PaddleOCR 3.x (classic detector + recognizer). Gives per-line confidences."""
from __future__ import annotations

import numpy as np

from .base import Engine, PageResult


class PaddleEngine(Engine):
    def __init__(self, lang: str = "ar"):
        from paddleocr import PaddleOCR

        self.name = f"paddle-{lang}"
        self.ocr = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,  # it flips upright Arabic pages by 180 degrees
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )

    def recognize(self, page):
        res = self.ocr.predict(np.array(page))[0]
        texts, scores, boxes = res["rec_texts"], res["rec_scores"], res["rec_boxes"]
        # Reading order: top-to-bottom by line, then right-to-left for Arabic pages.
        rtl = self.name.endswith(("-ar", "arabic"))
        items = sorted(
            zip(texts, scores, boxes),
            key=lambda t: (round(t[2][1] / 20), -t[2][0] if rtl else t[2][0]),
        )
        text = "\n".join(t for t, _, _ in items)
        conf = float(np.mean(scores)) if len(scores) else None
        return PageResult(text=text, confidence=conf)
