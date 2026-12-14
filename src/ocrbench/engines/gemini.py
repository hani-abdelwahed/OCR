"""Cloud LLM fallback: Google Gemini. Needs GEMINI_API_KEY in the environment."""
from __future__ import annotations

import io

from .base import Engine, PageResult

PROMPT = (
    "You are an OCR engine. Transcribe all text on this scanned page exactly as written, "
    "in natural reading order (Arabic right-to-left, English left-to-right). "
    "Keep diacritics only where they are visible. Do not translate, summarize, or add anything. "
    "Output plain text only, no Markdown."
)


class GeminiEngine(Engine):
    def __init__(self, model: str = "gemini-2.5-pro"):
        from google import genai

        self.client = genai.Client()
        self.model = model
        self.name = model

    def recognize(self, page):
        from google.genai import types

        buf = io.BytesIO()
        page.save(buf, format="PNG")
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"), PROMPT],
            config=types.GenerateContentConfig(temperature=0),
        )
        return PageResult(text=(resp.text or "").strip(), confidence=None)
