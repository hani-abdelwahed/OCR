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

## Running on the desktop (RTX 4060 Ti 16 GB)

The test set is not in git. To rerun on another PC (PowerShell):

```powershell
git clone -b step1-fixes https://github.com/hani-abdelwahed/OCR.git D:\Projects\OCR
# copy docs\samples (PNG + .txt ground truth + manifest.csv) from the first PC into D:\Projects\OCR\docs\samples
cd D:\Projects\OCR
py -3.11 -m venv .venv; .\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[nuqta,gemini,dev]"
$env:GEMINI_API_KEY = "..."     # this shell only; never commit it
ocrbench run --data docs\samples --engines nuqta --out results   # full bf16 4B, fits in 16 GB
ocrbench report --out results --fallback gemini-3.8-flash
```

Copy the first PC's `results\` folder over too, and the new engine is added to the same report.
On an 8 GB GPU use `nuqta-8bit` (4B quantized with bitsandbytes, `pip install bitsandbytes`) or `nuqta-small`.
PaddleOCR is best kept in its own venv (`.venv-paddle`), because its CUDA libraries can clash with torch's.
For a 50-series GPU use the cu129 Paddle wheels:
`pip install paddlepaddle-gpu==3.4.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/`.

## Metrics

- **CER / WER**: character / word error rate after whitespace and Unicode normalization.
- **CER (RAG)**: also ignores diacritics, tatweel and alef/ya/ta-marbuta variants — closest to
  what matters for search in the knowledge base.
- **Confidence**: for local VLMs (Nuqta), the geometric mean of token probabilities; for PaddleOCR,
  the mean line score. The lowest page of a file is used.

## Web app (Streamlit)

```bash
pip install -e ".[app,nuqta,gemini]"
streamlit run app/streamlit_app.py      # opens http://localhost:8501
```

Upload a PDF or image, pick an engine in the sidebar (Nuqta 0.8B by default), press **Start OCR**,
then copy the text with the copy icon or press **Save as .txt**. For Gemini, set `GEMINI_API_KEY`
or paste the key in the sidebar.

Only this PC can open the app (`.streamlit/config.toml`). Once the model is downloaded, loading it takes
about 15 s instead of 3 minutes if Hugging Face is kept offline (no downloads, and no online publisher
check of the cached kernels, so do the first run online):

```powershell
$env:HF_HUB_OFFLINE = "1"; .\.venv\Scripts\streamlit run app\streamlit_app.py
```
