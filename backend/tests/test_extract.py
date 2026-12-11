"""Tests for layout evidence and document-specific label rules."""

from decimal import Decimal
from pathlib import Path

from app.pipeline.context import DocContext, PageText, PreparedPage, TextToken
from app.pipeline.extract.base import ExtractStage
from app.pipeline.extract.invoice import InvoiceExtractor
from app.pipeline.extract.layout import LayoutLine
from app.pipeline.extract.receipt import ReceiptExtractor
from app.pipeline.extract.table import extract_items


def _lines(*text: str) -> list[LayoutLine]:
    return [LayoutLine(1, row) for row in text]


def test_invoice_amounts_dates_and_parties() -> None:
    """Invoice rules handle dates, Indian number grouping, and GST parties."""
    fields = InvoiceExtractor().extract(
        _lines(
            "Tax Invoice",
            "Seller: Prakash Components",
            "GSTIN: 27EXDCV0433X1Z7",
            "Invoice #A25/0004 Invoice Date: 30 Apr 2025",
            "Billing To:",
            "Rai Office Studio",
            "GSTIN: 29IZBCX1559O1Z0",
            "Taxable Value: INR 1,23,456.00",
            "IGST @ 18%: ₹22,222.08",
            "Amount Payable: Rs.1,45,678.08",
        )
    )
    assert {name: entry.value for name, entry in fields.items()} == {
        "invoice_number": "A25/0004",
        "invoice_date": "2025-04-30",
        "vendor": "Prakash Components",
        "vendor_gstin": "27EXDCV0433X1Z7",
        "customer": "Rai Office Studio",
        "customer_gstin": "29IZBCX1559O1Z0",
        "subtotal": Decimal("123456.00"),
        "igst": Decimal("22222.08"),
        "igst_rate": Decimal(18),
        "tax": Decimal("22222.08"),
        "total": Decimal("145678.08"),
    }


def test_receipt_keeps_negative_amount_and_invalid_date_for_review() -> None:
    """Review sees the read values even when an amount is negative or a date is invalid."""
    fields = ReceiptExtractor().extract(
        _lines(
            "Payment Receipt",
            "Merchant: Patel Stores",
            "Receipt No: R-101",
            "Date: 31/02/25",
            "Total Paid: -25.50",
        )
    )
    assert fields["receipt_date"].value == "31/02/25"
    assert fields["total"].value == Decimal("-25.50")
    assert fields["vendor"].value == "Patel Stores"


def test_competing_totals_are_low_confidence() -> None:
    """Conflicting equal-priority values remain visible and go to review."""
    fields = ReceiptExtractor().extract(
        _lines("Total paid: 10.00", "Total paid: 20.00")
    )
    assert fields["total"].value in {Decimal(10), Decimal(20)}
    assert fields["total"].confidence <= Decimal("0.65")


def test_layout_associates_only_matching_tokens_with_field(tmp_path: Path) -> None:
    """Shuffled OCR tokens form a row while evidence stays on the matching text."""
    label = TextToken("Total Paid:", 0.95, (0.1, 0.2, 0.3, 0.23))
    amount = TextToken("₹123.45", 0.80, (0.75, 0.201, 0.85, 0.23))
    page = PreparedPage(
        3,
        tmp_path / "page.png",
        100,
        100,
        recognized=PageText("Total Paid: ₹123.45", (amount, label), "test"),
    )
    ctx = DocContext(
        tmp_path / "receipt.jpg", tmp_path, [page], document_type="receipt"
    )
    ExtractStage().run(ctx)

    total = ctx.fields["total"]
    assert total.value == Decimal("123.45")
    assert total.bbox == amount.bbox
    assert total.page == 3
    assert total.confidence == Decimal("0.784")
    assert ctx.fields["receipt_date"].value is None
    assert ctx.fields["receipt_date"].bbox is None


def test_table_reads_observed_columns_and_stops_at_summary() -> None:
    """Table cells support GST rate, quantity, amounts and the subtotal boundary."""
    items = extract_items(
        _lines(
            "Description HSN Qty Unit Rate GST% Tax Amount Amount",
            "USB cable 0854442 2 100.00 18 36.00 200.00",
            "Sub-total: 200.00",
            "Misleading footer 854442 2 100.00 18 36.00 200.00",
        )
    )
    (item,) = items
    assert item.fields["hsn_sac"].value == "0854442"
    assert item.fields["description"].value == "USB cable"
    assert item.amount("tax_rate") == Decimal(18)
    assert item.amount("tax_amount") == Decimal("36.00")
    assert item.amount("amount") == Decimal("200.00")


def test_gst_summary_creates_editable_missing_gstin(tmp_path: Path) -> None:
    """A GST document with no merchant GSTIN keeps a field open for correction."""
    recognized = PageText("Payment Receipt\nCGST (9%): 2.00", (), "test")
    page = PreparedPage(1, tmp_path / "page.png", 100, 100, recognized=recognized)
    ctx = DocContext(
        tmp_path / "receipt.png", tmp_path, [page], document_type="receipt"
    )
    ExtractStage().run(ctx)
    assert "vendor_gstin" in ctx.required_fields
    assert ctx.fields["vendor_gstin"].value is None
