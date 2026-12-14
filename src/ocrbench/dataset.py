"""Test set layout:

samples/
  form_001.png          any supported file (image, multi-page TIFF, PDF)
  form_001.txt          the correct text (UTF-8). For a multi-page file, all pages in order.
  book_ar_004.pdf
  book_ar_004.txt
  manifest.csv          optional: file,lang,doc_type  (e.g. form_001.png,ar,form)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .loaders import SUPPORTED


@dataclass
class Sample:
    path: Path
    truth: str
    lang: str = "?"
    doc_type: str = "?"
    gt_source: str = "?"  # how the ground truth was made, e.g. visual or text_layer+visual

    @property
    def id(self) -> str:
        return self.path.stem


def load_samples(folder: Path) -> list[Sample]:
    meta: dict[str, dict[str, str]] = {}
    manifest = folder / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8") as f:
            meta = {row["file"]: row for row in csv.DictReader(f)}
    samples, missing = [], []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in SUPPORTED:
            continue
        gt = p.with_suffix(".txt")
        if not gt.exists():
            missing.append(p.name)
            continue
        m = meta.get(p.name, {})
        samples.append(Sample(p, gt.read_text(encoding="utf-8"), m.get("lang", "?"), m.get("doc_type", "?"),
                              m.get("gt_source") or "?"))
    if missing:
        print(f"Skipping {len(missing)} file(s) with no .txt ground truth: {', '.join(missing[:5])}...")
    return samples
