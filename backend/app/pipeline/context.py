"""Shared types for independent document processing stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.pipeline.dedupe import Fingerprint

BBox = tuple[float, float, float, float]
Scalar = str | Decimal


def normalize_bbox(box: BBox, width: float, height: float) -> BBox:
    """Convert x1, y1, x2, y2 to fractions of the visible page."""
    x1, y1, x2, y2 = box
    return (
        _clamp(x1 / width),
        _clamp(y1 / height),
        _clamp(x2 / width),
        _clamp(y2 / height),
    )


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


@dataclass(frozen=True, slots=True)
class TextToken:
    """Recognized text with confidence and a normalized bounding box."""

    text: str
    confidence: float
    bbox: BBox


@dataclass(frozen=True, slots=True)
class PageText:
    """Reading-order text and positioned tokens from one page."""

    text: str
    tokens: tuple[TextToken, ...]
    source: str


@dataclass(slots=True)
class PreparedPage:
    """One rendered page and optional results from native PDF text or OCR."""

    number: int
    image_path: Path
    width_px: int
    height_px: int
    native_text: PageText | None = None
    recognized: PageText | None = None


@dataclass(frozen=True, slots=True)
class FieldValue:
    """A normalized scalar with confidence and one-based page evidence."""

    value: Scalar | None = None
    confidence: Decimal = Decimal(0)
    bbox: BBox | None = None
    page: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractedLineItem:
    """A table row containing field-level evidence and a row bounding box."""

    fields: dict[str, FieldValue]
    confidence: Decimal
    bbox: BBox | None
    page: int

    def amount(self, name: str) -> Decimal | None:
        """Read a monetary amount, quantity, or rate from the row."""
        field_value = self.fields.get(name)
        if field_value is not None and isinstance(field_value.value, Decimal):
            return field_value.value
        return None


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """One evaluated rule and the fields involved in it."""

    code: str
    passed: bool
    message: str
    fields: tuple[str, ...] = ()


@dataclass(slots=True)
class DocContext:
    """Per-document state, with a working directory unique to its processing run."""

    source_path: Path
    work_dir: Path
    pages: list[PreparedPage] = field(default_factory=list)
    document_type: str | None = None
    classification_confidence: Decimal = Decimal(0)
    fields: dict[str, FieldValue] = field(default_factory=dict)
    line_items: list[ExtractedLineItem] = field(default_factory=list)
    required_fields: tuple[str, ...] = ()
    validation_results: list[ValidationCheck] = field(default_factory=list)
    review_fields: set[str] = field(default_factory=set)
    needs_review: bool = False
    fingerprint: Fingerprint | None = None

    @property
    def text(self) -> str:
        """Return recognized page text separated by form feeds."""
        return "\n\f\n".join(
            page.recognized.text if page.recognized else "" for page in self.pages
        )


class Stage(Protocol):
    """Public contract implemented by each pipeline stage."""

    def run(self, ctx: DocContext) -> DocContext:
        """Process a document and return its updated context."""
        ...
