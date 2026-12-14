"""Turn any supported input file into a list of page images."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXTS = {".pdf"}
SUPPORTED = IMAGE_EXTS | PDF_EXTS


def load_pages(path: Path, dpi: int = 300) -> list[Image.Image]:
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        return [page.render(scale=dpi / 72).to_pil().convert("RGB") for page in pdf]
    if ext in IMAGE_EXTS:
        img = Image.open(path)
        pages = []
        for i in range(getattr(img, "n_frames", 1)):  # multi-page TIFF
            img.seek(i)
            pages.append(ImageOps.exif_transpose(img.copy()).convert("RGB"))
        return pages
    raise ValueError(f"Unsupported file type: {path}")
