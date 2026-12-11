"""Rules for Indian GST and general invoices."""

from collections.abc import Sequence

from app.pipeline.context import FieldValue
from app.pipeline.extract.base import (
    ID_LABEL,
    amount_fields,
    identity_fields,
    party_fields,
)
from app.pipeline.extract.layout import LayoutLine


class InvoiceExtractor:
    """Extract invoice identifiers, parties, totals, and GST breakdowns."""

    required_fields = ("vendor", "invoice_number", "invoice_date", "subtotal", "total")

    def extract(self, lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
        """Apply invoice labels and shared rules to positioned text."""
        return {
            **identity_fields(
                lines,
                "invoice",
                (
                    rf"(?:tax\s+)?invoice\s*{ID_LABEL}",
                    rf"(?:bill|document)\s*{ID_LABEL}",
                ),
                (r"(?:tax\s+)?invoice\s+date", r"(?:issue\s+date|bill\s+date|^date)"),
            ),
            **party_fields(lines, include_customer=True),
            **amount_fields(lines),
        }
