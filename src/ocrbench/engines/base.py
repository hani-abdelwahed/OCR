from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class PageResult:
    text: str
    confidence: float | None  # 0..1, engine-specific; None if the engine gives none


class Engine:
    name = "base"

    def recognize(self, page: Image.Image) -> PageResult:  # pragma: no cover
        raise NotImplementedError
