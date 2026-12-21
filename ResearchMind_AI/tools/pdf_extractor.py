"""PDF extraction tool (PyMuPDF).

Tool (not an agent): extracts text from local PDF files or downloaded PDFs.
Handles missing files and partial extraction gracefully.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import httpx
import pymupdf  # PyMuPDF

from config.settings import settings

logger = logging.getLogger(__name__)


def extract_text_from_pdf(source: str | Path, max_pages: Optional[int] = None) -> str:
    """Extract plain text from a PDF file path.

    Args:
        source: Local path to PDF.
        max_pages: Optional limit to avoid huge prompts.

    Returns:
        Extracted text (may be empty if scanned/image-only PDF).
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {path}")

    text_parts: list[str] = []
    with pymupdf.open(path) as doc:
        page_count = len(doc)
        limit = page_count if max_pages is None else min(max_pages, page_count)
        for i in range(limit):
            page = doc.load_page(i)
            text_parts.append(page.get_text("text"))
    text = "\n".join(text_parts).strip()
    if not text:
        logger.warning("No extractable text found in %s (may be scanned PDF).", path)
    return text


def download_pdf(url: str, dest_dir: str | Path, filename: Optional[str] = None) -> Path:
    """Download a PDF from URL to dest_dir. Returns saved path."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    name = filename or (url.rstrip("/").split("/")[-1] or "paper.pdf")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    # sanitize filename
    name = "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " ")).strip() or "paper.pdf"
    out_path = dest / name
    headers = {"User-Agent": "ResearchMindAI/0.1"}
    with httpx.stream("GET", url, headers=headers, timeout=settings.request_timeout, follow_redirects=True) as r:
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            logger.warning("URL may not be a PDF (content-type=%s): %s", content_type, url)
        with open(out_path, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    logger.info("Downloaded PDF to %s", out_path)
    return out_path


def extract_text_from_pdf_url(url: str, dest_dir: str | Path, max_pages: Optional[int] = None) -> tuple[str, Path]:
    """Download PDF from URL and extract text. Returns (text, saved_path)."""
    path = download_pdf(url, dest_dir)
    text = extract_text_from_pdf(path, max_pages=max_pages)
    return text, path


def safe_extract_text(source: str | Path, max_pages: Optional[int] = 40) -> str:
    """Best-effort extraction. Returns empty string on failure."""
    try:
        return extract_text_from_pdf(source, max_pages=max_pages)
    except Exception as exc:
        logger.error("PDF extraction failed for %s: %s", source, exc)
        return ""
