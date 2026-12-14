"""Character and word error rates, with Arabic-aware normalization."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import Levenshtein

# Arabic diacritics (harakat, tanween, shadda, sukun, superscript alef) and Quranic marks
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF_VARIANTS = re.compile(r"[آأإٱ]")  # آ أ إ ٱ -> ا
_WS = re.compile(r"\s+")
# Bidi control characters some engines emit
_BIDI = re.compile(r"[‎‏‪-‮⁦-⁩]")
# Dot leaders on forms ("........") and ellipses: their length is layout, not content
_DOT_LEADER = re.compile(r"(?:\.\s*){3,}|…+")
# RAG view: Markdown/HTML some LLMs emit despite "plain text" (rules, bold, <u>, <br>, table pipes);
# a post-processing step strips these, so they should not count as OCR errors there
_MARKUP = re.compile(r"[-=_*]{4,}|\*\*|</?u>|<br\s*/?>|\|(?:\s*:?-{3,}:?\s*\|)+|\|")
# RAG view: punctuation is its own token, so spacing around it does not change WER
_PUNCT = re.compile(r"([,.;:!?()\[\]\"/%-])")
# RAG view: Arabic-Indic / Persian digits -> ASCII, Persian letter forms -> Arabic,
# Arabic punctuation and dash variants -> ASCII
_RAG_MAP = str.maketrans({
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    "ی": "ي", "ک": "ك", "ھ": "ه", "ہ": "ه",
    "٪": "%", "،": ",", "؛": ";", "؟": "?", "٫": ",", "٬": ",",
    "–": "-", "—": "-", "‐": "-", "−": "-",
    "“": '"', "”": '"', "«": '"', "»": '"',
})


def normalize(text: str, *, strict: bool = True) -> str:
    """strict=True keeps diacritics and letter variants (exact transcription).
    strict=False is the "RAG" view: drops diacritics/tatweel, unifies alef,
    ya/alef-maqsura and ta-marbuta/ha, digits and punctuation variants, and
    lowercases Latin text. Both views collapse dot leaders to "..."."""
    text = unicodedata.normalize("NFKC", text)
    text = _BIDI.sub("", text).replace(_TATWEEL, "")
    text = _DOT_LEADER.sub("... ", text)
    if not strict:
        text = _MARKUP.sub(" ", text)
        text = text.translate(_RAG_MAP)
        text = _DIACRITICS.sub("", text)
        text = _ALEF_VARIANTS.sub("ا", text)
        text = text.replace("ى", "ي").replace("ة", "ه")
        text = text.lower()
        text = _PUNCT.sub(r" \1 ", text)  # "word," and "word ," are the same words for search
    return _WS.sub(" ", text).strip()


def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return Levenshtein.distance(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def score(reference: str, hypothesis: str) -> dict[str, float]:
    s_ref, s_hyp = normalize(reference), normalize(hypothesis)
    l_ref, l_hyp = normalize(reference, strict=False), normalize(hypothesis, strict=False)
    return {
        "cer": cer(s_ref, s_hyp),
        "wer": wer(s_ref, s_hyp),
        "cer_rag": cer(l_ref, l_hyp),
        "wer_rag": wer(l_ref, l_hyp),
    }
