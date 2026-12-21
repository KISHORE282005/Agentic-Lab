"""Tests for PDF extraction tool using a generated temporary PDF."""

import pymupdf

from tools.pdf_extractor import extract_text_from_pdf


def test_extract_text_from_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Test abstract about machine learning.")
    doc.save(pdf_path)
    doc.close()
    text = extract_text_from_pdf(pdf_path)
    assert "machine learning" in text
