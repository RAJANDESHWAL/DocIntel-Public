"""Check span alignment, evidence preservation, and optional hybrid extraction."""

from decimal import Decimal
from pathlib import Path

from ml.train_receipt_transformer import locate

from app.pipeline.context import FieldValue, PageText, PreparedPage, TextToken
from app.pipeline.extract.layout import LayoutLine, page_lines
from app.pipeline.extract.receipt import ReceiptExtractor
from app.pipeline.extract.receipt_transformer import ReceiptTransformer


def test_aligns_total_on_payable_row() -> None:
    """A repeated amount on a subtotal row does not become the training target."""
    source = "Subtotal 20.50\nTOTAL RM 20.50"
    left, right = locate(source, "20.50", "total")
    assert left > source.index("\n")
    assert source[left:right] == "20.50"


def test_tagged_amount_uses_decimal_and_ocr_box(tmp_path: Path) -> None:
    """Decoded totals use the matching OCR span and original page coordinates."""
    box = (0.2, 0.3, 0.4, 0.35)
    text = PageText("12.50", (TextToken("12.50", 1.0, box),), "test")
    page = PreparedPage(1, tmp_path / "receipt.png", 100, 100, recognized=text)
    (line,) = page_lines(page)
    output = {}
    ReceiptTransformer(tmp_path)._extract_line(
        line, [(0, 5, [0.02, 0.01, 0.01, 0.96])], output
    )
    assert output["total"] == FieldValue(Decimal("12.50"), Decimal("0.9600"), box, 1)


def test_optional_receipt_model_can_fill_missing_fields() -> None:
    """Model predictions supplement the receipt rules and preserve stronger rule values."""

    class Stub:
        def extract(self, _lines):
            return {
                "vendor": FieldValue("Shop", Decimal("0.70")),
                "total": FieldValue(Decimal(9), Decimal("0.70")),
            }

    result = ReceiptExtractor(Stub()).extract([LayoutLine(1, "TOTAL 12.50")])
    assert result["vendor"].value == "Shop"
    # Text without box evidence gets the low-confidence heuristic cap.
    assert result["total"].value == Decimal(9)
    page = PreparedPage(
        1,
        Path("receipt.png"),
        100,
        100,
        recognized=PageText(
            "TOTAL 12.50",
            (TextToken("TOTAL 12.50", 1.0, (0.1, 0.2, 0.5, 0.4)),),
            "test",
        ),
    )
    result = ReceiptExtractor(Stub()).extract(page_lines(page))
    assert result["total"].value == Decimal("12.50")
