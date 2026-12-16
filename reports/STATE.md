# OCR step 1 — saved state (2026-12-14, laptop RTX 5060 8 GB)

Code: branch `step1-fixes`, pushed to GitHub (last commit 372db44). Nothing uncommitted in src/.
Local only (not in git): `Docs/samples` (30 PNG + ground truth .txt + manifest.csv), `Docs/input` (12 PDFs),
`results/` (gemini-3.8-flash 19/30, nuqta-small 30/30, paddle-ar 30/30, report.md), `.venv`, `.venv-paddle`.
`work/scratch/`: logs, text-layer draft transcripts, crops, helper scripts, the 11 unused page PNGs.

## Still to do
1. Gemini last 11 pages (free tier: 20 requests/day/model; resets ~08:00 local). Results resume, only missing pages run:
   ```powershell
   cd D:\Projects\OCR
   $env:GEMINI_API_KEY = "<key>"      # this shell only
   $env:PYTHONIOENCODING = "utf-8"
   .\.venv\Scripts\ocrbench run --data Docs\samples --engines gemini:gemini-3.8-flash --fallback gemini-3.8-flash --out results
   .\.venv\Scripts\ocrbench report --out results --data Docs\samples --fallback gemini-3.8-flash
   ```
2. Nuqta-4B (bf16) on the 4060 Ti desktop — see README "Running on the desktop". Partial download (2.4/9.8 GB) is in
   `%USERPROFILE%\.cache\huggingface\hub` on this laptop.

## Findings so far
- Nuqta-0.8B: 0% RAG CER on 21 digital law pages, 1–2% on scans, 19–27% on the 2 tables (merges columns).
- Gemini 3.8 Flash: 1.6% RAG CER on 19 pages, but rewrote a date/year on law 150 p2 and "corrected" spelling.
- Paddle: 16% on digital, 45–76% on scans/forms; doc orientation classifier must stay off (flips Arabic pages).
- Confidence does not flag Nuqta's table failures; route tables/forms to the LLM instead.
- Digital PDFs have usable text layers (~12% of words need mechanical fixes) — cheapest route for those.
