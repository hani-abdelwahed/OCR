# Arabic/English OCR — step 1: pick the engine

This harness runs several OCR engines on your own test pages and compares their accuracy,
so we choose the local engine and the LLM-fallback threshold from real numbers.

## 1. Set up (on the machine with the RTX 4060 Ti)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -e ".[nuqta,gemini,dev]"
# PaddleOCR (optional baseline): install paddlepaddle-gpu for your CUDA first, see paddlepaddle.org.cn
pip install -e ".[paddle]"
export GEMINI_API_KEY=...        # Windows PowerShell: $env:GEMINI_API_KEY="..."
```

## 2. Add the test pages

Put 30–50 files in `samples/`, each with a `.txt` holding the correct text (same name).
See `samples/README.md`. Cover Arabic forms, Arabic books, English and mixed pages.

## 3. Run

```bash
ocrbench run --data samples --engines nuqta,paddle,gemini --out results
# more candidates:  nuqta-small, paddle-en, tesseract, vlm:<huggingface-model-id>, gemini:<model>
ocrbench report --out results          # rebuild the report from saved results
```

Runs resume: files already done are skipped (use `--force` to redo). Output:

- `results/report.md` — accuracy table, per-language/doc-type breakdown, fallback simulation
  (what accuracy and how many pages go to the LLM at each confidence threshold), worst files
- `results/results.csv` — one row per file and engine
- `results/<engine>/<file>.txt` — the raw OCR text, to eyeball errors

## Metrics

- **CER / WER**: character / word error rate after whitespace and Unicode normalization.
- **CER (RAG)**: also ignores diacritics, tatweel and alef/ya/ta-marbuta variants — closest to
  what matters for search in the knowledge base.
- **Confidence**: for local VLMs (Nuqta), the geometric mean of token probabilities; for PaddleOCR,
  the mean line score. The lowest page of a file is used.
