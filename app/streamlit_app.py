"""Simple OCR web app: upload a PDF or image, run OCR, copy or save the text.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import streamlit as st

from ocrbench.engines import make_engine
from ocrbench.loaders import SUPPORTED, load_pages

ENGINES = {
    "Nuqta 0.8B (local GPU, recommended)": "nuqta-small",
    "Nuqta 4B (local GPU, needs ~12 GB VRAM)": "nuqta",
    "Gemini (cloud API)": "gemini",
    "PDF text layer only (digital PDFs, no OCR)": "textlayer",
}

st.set_page_config(page_title="OCR", page_icon="📄", layout="centered")
# Let each line pick its own direction, so Arabic and English both read correctly.
st.markdown(
    "<style>pre, code, textarea {unicode-bidi: plaintext; text-align: start;}"
    " pre code {white-space: pre-wrap !important;}</style>",
    unsafe_allow_html=True,
)
st.title("OCR")
st.caption("Upload a PDF or image, extract its text, then copy or save it.")


@st.cache_resource(show_spinner="Loading the OCR model (first time only)...")
def get_engine(spec: str):
    return make_engine(spec)


def text_layer(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    return [page.get_textpage().get_text_range() for page in pdf]


with st.sidebar:
    engine_label = st.radio("Engine", list(ENGINES), index=0)
    spec = ENGINES[engine_label]
    dpi = st.select_slider("Scan resolution (DPI)", options=[150, 200, 300], value=300)
    if spec == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        key = st.text_input("Gemini API key", type="password")
        if key:
            os.environ["GEMINI_API_KEY"] = key

uploaded = st.file_uploader("File", type=sorted(e.lstrip(".") for e in SUPPORTED))

if uploaded and st.button("Start OCR", type="primary"):
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"input{suffix}"
        path.write_bytes(uploaded.getvalue())
        t0 = time.time()
        try:
            if spec == "textlayer":
                if suffix != ".pdf":
                    st.error("The text layer option only works with PDF files.")
                    st.stop()
                texts = text_layer(path)
                if not any(t.strip() for t in texts):
                    st.warning("This PDF has no text layer (it is a scan). Choose an OCR engine instead.")
            else:
                pages = load_pages(path, dpi=dpi)
                engine = get_engine(spec)
                bar = st.progress(0.0, text=f"Page 1 of {len(pages)}")
                texts = []
                for i, page in enumerate(pages, 1):
                    bar.progress((i - 1) / len(pages), text=f"Reading page {i} of {len(pages)}...")
                    texts.append(engine.recognize(page).text)
                bar.progress(1.0, text=f"Done: {len(pages)} page(s)")
        except Exception as e:  # show the error in the page instead of a stack trace
            st.error(f"OCR failed: {e}")
            st.stop()
    st.session_state["result"] = {
        "name": Path(uploaded.name).stem,
        "text": "\n\n".join(t.strip() for t in texts),
        "pages": len(texts),
        "seconds": time.time() - t0,
        "engine": engine_label,
    }

res = st.session_state.get("result")
if res:
    st.success(f"{res['pages']} page(s) in {res['seconds']:.0f} s with {res['engine']}")
    st.download_button(
        "Save as .txt", res["text"].encode("utf-8"), file_name=f"{res['name']}.txt",
        mime="text/plain; charset=utf-8",
    )
    st.caption("Use the copy icon at the top right of the text box to copy everything.")
    st.code(res["text"] or "(no text found)", language=None, wrap_lines=True)
