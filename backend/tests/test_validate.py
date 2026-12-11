"""Tests for GSTIN, Decimal arithmetic, and review decisions."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from app.pipeline.context import DocContext, ExtractedLineItem, FieldValue, Scalar
from app.pipeline.validate import (
    ValidateStage,
    valid_gstin_checksum,
    valid_gstin_format,
)


def _field(value: Scalar, confidence: str = "0.95") -> FieldValue:
    return FieldValue(value=value, confidence=Decimal(confidence), page=1)


def _row(amount: str, **other: Scalar) -> ExtractedLineItem:
    fields = {
        "amount": _field(Decimal(amount)),
        **{name: _field(value) for name, value in other.items()},
    }
    return ExtractedLineItem(fields, Decimal("0.95"), None, 1)


@pytest.fixture
def invoice(tmp_path: Path) -> DocContext:
    """A GST invoice with exactly reconciled line and component amounts."""
    values: dict[str, Scalar] = {
        "vendor": "Patel Supply",
        "vendor_gstin": "27EXDCV0433X1Z7",
        "invoice_number": "INV-001",
        "invoice_date": "2025-06-11",
        "subtotal": Decimal("0.60"),
        "cgst": Decimal("0.05"),
        "sgst": Decimal("0.05"),
        "cgst_rate": Decimal(9),
        "sgst_rate": Decimal(9),
        "tax": Decimal("0.10"),
        "total": Decimal("0.70"),
    }
    return DocContext(
        tmp_path / "invoice.pdf",
        tmp_path,
        document_type="invoice",
        classification_confidence=Decimal("0.95"),
        fields={name: _field(value) for name, value in values.items()},
        line_items=[_row("0.10"), _row("0.20"), _row("0.30")],
        required_fields=(
            "vendor",
            "invoice_number",
            "invoice_date",
            "subtotal",
            "total",
        ),
    )


@pytest.mark.parametrize(
    ("gstin", "shape", "checksum"),
    [
        ("27EXDCV0433X1Z7", True, True),
        ("27AAATI1446A1Z7", True, True),
        ("27EXDCV0433X1Z0", True, False),
        ("00EXDCV0433X1Z7", False, False),
        ("27EXDCV0433X1Z", False, False),
    ],
)
def test_gstin_format_and_checksum(gstin: str, shape: bool, checksum: bool) -> None:
    """Format and checksum catch different kinds of reading mistakes."""
    assert valid_gstin_format(gstin) is shape
    assert valid_gstin_checksum(gstin) is checksum


def test_exact_line_totals_and_independent_gst_rounding(invoice: DocContext) -> None:
    """Line amounts add exactly and split tax rounds each component separately."""
    ValidateStage(as_of=date(2025, 11, 1)).run(invoice)
    assert all(result.passed for result in invoice.validation_results)
    assert not invoice.needs_review
    assert not invoice.review_fields


def test_reports_invalid_tax_total_date_gstin_and_required_fields(
    invoice: DocContext,
) -> None:
    """Independent check failures and low confidence reach one review decision."""
    invoice.fields.update(
        vendor_gstin=_field("27EXDCV0433X1Z0"),
        invoice_date=_field("2025-12-31"),
        tax=_field(Decimal("0.15")),
        total=_field(Decimal("0.70"), "0.50"),
    )
    del invoice.fields["invoice_number"]
    invoice.line_items.pop()
    ValidateStage(as_of=date(2025, 11, 1)).run(invoice)
    failures = {
        result.code for result in invoice.validation_results if not result.passed
    }
    assert failures == {
        "invoice_date",
        "gst_breakdown",
        "line_items_subtotal",
        "vendor_gstin_checksum",
        "required_fields",
        "total_arithmetic",
    }
    assert invoice.needs_review
    assert {
        "invoice_number",
        "invoice_date",
        "vendor_gstin",
        "subtotal",
        "tax",
        "total",
    } <= invoice.review_fields


def test_tax_check_fails_at_wrong_displayed_rate(invoice: DocContext) -> None:
    """A reconciled GST split can still disagree with the displayed rate."""
    invoice.fields["cgst_rate"] = _field(Decimal(50))
    ValidateStage().run(invoice)
    assert {
        result.code for result in invoice.validation_results if not result.passed
    } == {"tax_rate"}


def test_receipt_without_tax_or_subtotal(tmp_path: Path) -> None:
    """A simple point-of-sale receipt can validate when optional amounts are absent."""
    ctx = DocContext(
        tmp_path / "receipt.png",
        tmp_path,
        document_type="receipt",
        classification_confidence=Decimal("0.95"),
        fields={
            "vendor": _field("Example Store"),
            "receipt_date": _field("2025-05-01"),
            "total": _field(Decimal("1.10")),
        },
        required_fields=("vendor", "receipt_date", "total"),
    )
    stage = ValidateStage(as_of=date(2025, 5, 1))
    stage.run(ctx)
    assert not ctx.needs_review
    ctx.fields["total"] = _field(Decimal("1.10"), "0.60")
    stage.run(ctx)
    assert ctx.needs_review
    assert ctx.review_fields == {"total"}
    ctx.fields["total"] = _field(Decimal("1.10"))
    stage.run(ctx)
    assert not ctx.needs_review


def test_mixed_line_tax_rates_can_verify_total(invoice: DocContext) -> None:
    """Mixed-rate amounts are rounded per row and then reconciled."""
    for name in ("cgst", "sgst", "cgst_rate", "sgst_rate"):
        del invoice.fields[name]
    invoice.fields.update(
        subtotal=_field(Decimal(300)),
        tax=_field(Decimal(41)),
        total=_field(Decimal(341)),
    )
    invoice.line_items = [
        _row("100", tax_rate=Decimal(5), tax_amount=Decimal(5)),
        _row("200", tax_rate=Decimal(18), tax_amount=Decimal(36)),
    ]
    stage = ValidateStage()
    stage.run(invoice)
    assert all(result.passed for result in invoice.validation_results)
    invoice.line_items[0] = _row("100", tax_rate=Decimal(5), tax_amount=Decimal(4))
    stage.run(invoice)
    assert {
        result.code for result in invoice.validation_results if not result.passed
    } == {"tax_rate"}
