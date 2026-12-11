"""Exercise digital PDF, scanned PDF, and image input through the OCR stages."""

import os
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from numpy.typing import NDArray
from PIL import Image

from app.pipeline.context import DocContext, PageText, TextToken
from app.pipeline.ocr import OCRStage
from app.pipeline.preprocess import DocumentInputError, PreprocessStage

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


class FixedOCR:
    """Record the image passed to OCR and return evidence for dispatch tests."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def recognize(self, image: NDArray[np.uint8]) -> PageText:
        """Return one token for an image-based page."""
        self.shapes.append(image.shape)
        token = TextToken("OCR output", 0.9, (0.1, 0.1, 0.8, 0.2))
        return PageText(token.text, (token,), "test_ocr")


def test_mixed_pdf_skips_ocr_for_native_page(tmp_path: Path) -> None:
    """Native pages retain text and neighboring scan pages invoke image OCR."""
    source = tmp_path / "mixed.pdf"
    with (
        pymupdf.open() as combined,
        pymupdf.open(SAMPLES / "invoice-0001.pdf") as digital,
        pymupdf.open(SAMPLES / "invoice-0003.scanned.pdf") as scan,
    ):
        combined.insert_pdf(digital)
        combined.insert_pdf(scan)
        combined[0].set_rotation(90)
        combined.save(source)

    engine = FixedOCR()
    ctx = OCRStage(engine).run(
        PreprocessStage().run(DocContext(source, tmp_path / "pages"))
    )

    first, second = ctx.pages
    assert (first.number, second.number) == (1, 2)
    assert first.recognized and first.recognized.source == "pdf_text"
    assert "INV-0001" in first.recognized.text
    assert "₹" in first.recognized.text
    assert first.width_px > first.height_px
    for token in first.recognized.tokens:
        x1, y1, x2, y2 = token.bbox
        assert 0 <= x1 < x2 <= 1
        assert 0 <= y1 < y2 <= 1
    assert second.recognized and second.recognized.source == "test_ocr"
    assert engine.shapes == [(second.height_px, second.width_px, 3)]


@pytest.mark.parametrize("filename", ["invoice-0005.jpg", "receipt-0008.png"])
def test_images_are_rendered_and_sent_to_ocr(tmp_path: Path, filename: str) -> None:
    """Prepared JPG and PNG can be opened as display-ready PNG pages."""
    engine = FixedOCR()
    ctx = OCRStage(engine).run(
        PreprocessStage().run(DocContext(SAMPLES / filename, tmp_path / "pages"))
    )
    (page,) = ctx.pages
    assert ctx.text == "OCR output"
    with Image.open(page.image_path) as image:
        assert image.format == "PNG"
        assert image.size == (page.width_px, page.height_px)
    assert engine.shapes == [(page.height_px, page.width_px, 3)]


def test_rejects_disguised_unsupported_image(tmp_path: Path) -> None:
    """Input format is validated by its content."""
    source = tmp_path / "disguised.png"
    Image.new("RGB", (20, 20)).save(source, format="GIF")
    with pytest.raises(DocumentInputError, match="Only PDF"):
        PreprocessStage().run(DocContext(source, tmp_path / "pages"))


def test_rejects_oversize_image(tmp_path: Path) -> None:
    """Pixel limits apply before full image decode."""
    source = tmp_path / "large.jpg"
    Image.new("RGB", (50, 50)).save(source)
    with pytest.raises(DocumentInputError, match="pixel limit"):
        PreprocessStage(max_image_pixels=100).run(
            DocContext(source, tmp_path / "pages")
        )


@pytest.mark.skipif(
    os.environ.get("DOCINTEL_TEST_PADDLE") != "1",
    reason="CPU PaddleOCR requires cached models or a first-run download",
)
def test_real_ocr_on_scanned_pdf(tmp_path: Path) -> None:
    """Run actual detection and recognition on the generated scanned invoice."""
    ctx = OCRStage().run(
        PreprocessStage().run(
            DocContext(SAMPLES / "invoice-0003.scanned.pdf", tmp_path)
        )
    )
    page = ctx.pages[0]
    assert page.recognized and page.recognized.source == "paddleocr"
    assert "INV-0003" in page.recognized.text
    assert "GSTIN" in page.recognized.text
    assert page.recognized.tokens
