"""Test OCR profile geometry, crop preparation, and transcription metrics."""

from pathlib import Path

import numpy as np
from ml.benchmark_ocr import OCRCounts
from ml.trocr_receipts import Crop
from PIL import Image
from numpy.typing import NDArray
from pytest import MonkeyPatch, approx, mark

from app.core.config import Settings
from app.pipeline.context import DocContext, PageText, PreparedPage, TextToken
from app.pipeline.ocr import PaddleOCREngine
from app.pipeline.ocr_profiles import TiledReceiptOCR, build_ocr_stages
from app.pipeline.preprocess import read_ocr_image
from app.pipeline.runner import build_pipeline


def test_ocr_metrics_keep_decimal_digits_and_word_errors() -> None:
    """A wrong decimal digit counts as an OCR error after text normalization."""
    counts = OCRCounts()
    counts.add(" ITEM  12.50 ", "item 12.60")
    result = counts.report()
    assert result["cer"] == approx(1 / 10)
    assert result["wer"] == 0.5
    assert result["numeric_recall"] == 0
    assert result["exact_matches"] == 0


def test_tiles_map_page_boxes_without_duplicate_regions() -> None:
    """A text region in the overlap is kept once with full-page coordinates."""
    height, width = 2000, 500
    coordinates = np.zeros((height, width, 3), dtype=np.uint8)
    coordinates[720:740, :] = 255

    class MarkerOCR:
        def recognize(self, tile):
            rows = np.flatnonzero(tile[:, 0, 0])
            if len(rows) == 0:
                return PageText("", (), "test")
            box = (0.1, rows[0] / len(tile), 0.9, (rows[-1] + 1) / len(tile))
            return PageText("marker", (TextToken("marker", 0.9, box),), "test")

    result = TiledReceiptOCR(MarkerOCR()).recognize(coordinates)
    (token,) = result.tokens
    assert token.bbox == approx((0.1, 720 / height, 0.9, 740 / height))


def test_color_profile_keeps_source_colors(tmp_path: Path) -> None:
    """Color OCR preserves channel information and the original page geometry."""
    image = tmp_path / "receipt.png"
    Image.new("RGB", (10, 12), (255, 0, 0)).save(image)
    color = read_ocr_image(image, enhance_contrast=False)
    contrast = read_ocr_image(image)
    assert color.shape == contrast.shape == (12, 10, 3)
    assert color[0, 0].tolist() == [0, 0, 255]
    assert len(set(contrast[0, 0])) == 1
    preprocess, stage = build_ocr_stages("tiles")
    assert preprocess.max_side == 4800
    assert not stage.enhance_contrast


def test_crop_uses_source_coordinate_scale(tmp_path: Path) -> None:
    """Apply source-coordinate annotations even when an image was resized."""
    image = tmp_path / "receipt.png"
    Image.new("RGB", (200, 100)).save(image)
    crop = Crop(image, (20, 10, 55, 30), (100, 50), "TEST")
    assert crop.image().size == (70, 40)


@mark.parametrize(
    ("label", "color_has_text", "baseline_has_text", "expected_calls"),
    [
        ("invoice", True, True, 2),
        ("invoice", False, True, 2),
        ("invoice", True, False, 2),
        ("receipt", True, True, 1),
    ],
)
def test_auto_profile_routes_only_invoice_scans_to_color(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    label: str,
    color_has_text: bool,
    baseline_has_text: bool,
    expected_calls: int,
) -> None:
    """Use the worker's routing while preserving native text and empty-pass fallback."""
    image = tmp_path / "scan.png"
    Image.new("RGB", (10, 12), (255, 0, 0)).save(image)
    text = (
        "TAX INVOICE Invoice No Invoice Date Bill To Customer GSTIN CGST SGST Grand Total"
        if label == "invoice"
        else "Payment receipt Receipt ID Receipt date Amount received Payment method"
    )
    box = (0.1, 0.1, 0.9, 0.2)
    baseline = PageText(text, (TextToken(text, 0.9, box),), "paddleocr")
    enhanced = PageText(
        "Color scan", (TextToken("Color scan", 0.95, box),), "paddleocr"
    )
    native = PageText(text, (TextToken(text, 1.0, box),), "pdf_text")
    partial = PageText("PG 2", (TextToken("PG 2", 1.0, box),), "pdf_text")
    blank = PageText("", (), "paddleocr")
    calls = []

    def recognize(_engine: PaddleOCREngine, pixels: NDArray[np.uint8]) -> PageText:
        is_color = len(set(pixels[0, 0])) > 1
        calls.append(is_color)
        if not is_color:
            return baseline if baseline_has_text else blank
        return enhanced if color_has_text else blank

    monkeypatch.setattr(PaddleOCREngine, "recognize", recognize)
    stages = build_pipeline(Settings(ocr_profile="auto", classifier_model_path=None))
    ctx = DocContext(
        image,
        tmp_path,
        [
            PreparedPage(1, image, 10, 12, native_text=native),
            PreparedPage(2, image, 10, 12, native_text=partial),
        ],
    )
    ocr, classify = stages[1:3]
    ctx = classify.run(ocr.run(ctx))

    assert ctx.document_type == label
    assert ctx.pages[0].recognized is native
    assert calls == [False, True][:expected_calls]
    assert ctx.pages[1].recognized is (
        enhanced if label == "invoice" and color_has_text else baseline
    )
