"""Rules for payment receipts and point-of-sale slips."""

from collections.abc import Sequence
from decimal import Decimal
from typing import Protocol

from app.pipeline.context import FieldValue
from app.pipeline.extract.base import (
    ID_LABEL,
    amount_fields,
    identity_fields,
    party_fields,
)
from app.pipeline.extract.layout import LayoutLine


class ReceiptFieldModel(Protocol):
    """Predict receipt fields from positioned text."""

    def extract(self, lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
        """Return normalized predictions with OCR evidence."""
        ...


class ReceiptExtractor:
    """Extract receipt references, merchant names, totals, and GST breakdowns."""

    required_fields = ("vendor", "receipt_date", "total")

    def __init__(
        self,
        model: ReceiptFieldModel | None = None,
        review_threshold: Decimal = Decimal("0.80"),
    ) -> None:
        self.model = model
        self.review_threshold = review_threshold

    def extract(self, lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
        """Apply receipt labels and shared rules to positioned text."""
        fields = {
            **identity_fields(
                lines,
                "receipt",
                (
                    rf"receipt\s*{ID_LABEL}",
                    rf"(?:transaction|bill|order|sale)\s*{ID_LABEL}",
                ),
                (r"receipt\s+date", r"(?:payment\s+date|transaction\s+date|^date)"),
            ),
            **party_fields(lines, include_customer=False),
            **amount_fields(lines),
        }

        if self.model is not None:
            for name, prediction in self.model.extract(lines).items():
                previous = fields.get(name)
                if previous is None or (
                    previous.confidence < self.review_threshold
                    and prediction.confidence > previous.confidence
                ):
                    fields[name] = prediction
        return fields
