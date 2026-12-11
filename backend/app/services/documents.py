"""Ownership, processing results, duplicate matches and review persistence."""

import re
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import (
    Correction,
    Document,
    DocumentStatus,
    Field,
    FieldStatus,
    LineItem,
    Page,
    User,
    ValidationResult,
)
from app.pipeline.context import DocContext, ExtractedLineItem, FieldValue, Scalar
from app.pipeline.dedupe import (
    DuplicateCandidate,
    Fingerprint,
    document_signature,
    find_match,
)
from app.pipeline.extract.base import normalize_date
from app.pipeline.extract.table import MONEY, NUMBER, decimal_amount
from app.pipeline.validate import MAX_AMOUNT, ValidateStage

AMOUNTS = frozenset(
    {
        "subtotal",
        "tax",
        "total",
        "cgst",
        "sgst",
        "igst",
        "utgst",
        "tax_rate",
        "cgst_rate",
        "sgst_rate",
        "igst_rate",
        "utgst_rate",
    }
)
REQUIRED = {
    "invoice": ("vendor", "invoice_number", "invoice_date", "subtotal", "total"),
    "receipt": ("vendor", "receipt_date", "total"),
}
SIGNATURE_FIELDS = ("vendor", "invoice_number", "receipt_number", "total")
REVIEWABLE = {DocumentStatus.NEEDS_REVIEW, DocumentStatus.APPROVED}


def owned_document(
    session: Session,
    owner_id: UUID,
    document_id: UUID,
    *,
    lock: bool = False,
) -> Document | None:
    """Find a document visible to its owner, optionally locking it for review."""
    query = select(Document).where(
        Document.id == document_id, Document.owner_id == owner_id
    )
    return session.scalar(query.with_for_update() if lock else query)


def lock_owner(session: Session, owner_id: UUID) -> None:
    """Serialize duplicate decisions within one collection until commit."""
    session.execute(
        select(User.id).where(User.id == owner_id).with_for_update()
    ).scalar_one()


def document_fields(session: Session, document_id: UUID) -> list[Field]:
    """Return extracted fields in a stable order."""
    return list(
        session.scalars(
            select(Field).where(Field.document_id == document_id).order_by(Field.name)
        )
    )


def document_rows(session: Session, document_id: UUID) -> list[LineItem]:
    """Return line items in their original order."""
    return list(
        session.scalars(
            select(LineItem)
            .where(LineItem.document_id == document_id)
            .order_by(LineItem.position)
        )
    )


def document_checks(session: Session, document_id: UUID) -> list[ValidationResult]:
    """Return the latest validation report."""
    return list(
        session.scalars(
            select(ValidationResult)
            .where(ValidationResult.document_id == document_id)
            .order_by(ValidationResult.code)
        )
    )


def _scalar_text(value: Scalar | None) -> str | None:
    return format(value, "f") if isinstance(value, Decimal) else value


def _field_value(row: Field) -> FieldValue:
    value: Scalar | None = row.value
    if value is not None and row.name in AMOUNTS:
        value = Decimal(value)
    confidence = Decimal(1) if row.status == FieldStatus.CORRECTED else row.confidence
    box = tuple(row.bbox) if row.bbox is not None else None
    return FieldValue(value, confidence, box, row.page_number)


def _row_evidence(item: LineItem) -> ExtractedLineItem:
    names = (
        "description",
        "hsn_sac",
        "quantity",
        "unit_price",
        "amount",
        "tax_rate",
        "tax_amount",
    )
    box = tuple(item.bbox) if item.bbox is not None else None
    fields = {}
    for name in names:
        value = getattr(item, name)
        if value is not None:
            evidence = (item.cell_evidence or {}).get(name, {})
            raw_value = evidence.get("value")
            if isinstance(value, Decimal) and isinstance(raw_value, str):
                value = Decimal(raw_value)
            coordinates = evidence.get("bbox", box)
            confidence = Decimal(str(evidence.get("confidence", item.confidence)))
            fields[name] = FieldValue(
                value,
                confidence,
                tuple(coordinates) if coordinates else None,
                item.page_number,
            )
    return ExtractedLineItem(fields, item.confidence, box, item.page_number or 1)


def _save_report(session: Session, document_id: UUID, ctx: DocContext) -> None:
    session.execute(
        delete(ValidationResult).where(ValidationResult.document_id == document_id)
    )
    session.add_all(
        ValidationResult(
            document_id=document_id,
            code=check.code,
            passed=check.passed,
            message=check.message,
            field_names=list(check.fields),
        )
        for check in ctx.validation_results
    )


def _saved_row(document_id: UUID, position: int, row: ExtractedLineItem) -> LineItem:
    return LineItem(
        document_id=document_id,
        position=position,
        description=str(row.fields["description"].value),
        hsn_sac=_scalar_text(row.fields["hsn_sac"].value)
        if "hsn_sac" in row.fields
        else None,
        quantity=row.amount("quantity"),
        unit_price=row.amount("unit_price"),
        amount=row.amount("amount"),
        tax_rate=row.amount("tax_rate"),
        tax_amount=row.amount("tax_amount"),
        confidence=row.confidence,
        bbox=list(row.bbox) if row.bbox is not None else None,
        page_number=row.page,
        cell_evidence={
            name: {
                "value": _scalar_text(entry.value),
                "confidence": str(entry.confidence),
                "bbox": entry.bbox,
                "page": entry.page,
            }
            for name, entry in row.fields.items()
        },
    )


def _duplicate_descendants(session: Session, doc: Document) -> set[UUID]:
    excluded = {doc.id}
    frontier = excluded.copy()
    while frontier:
        frontier = (
            set(
                session.scalars(
                    select(Document.id).where(
                        Document.owner_id == doc.owner_id,
                        Document.duplicate_of_id.in_(frontier),
                    )
                )
            )
            - excluded
        )
        excluded.update(frontier)
    return excluded


def record_duplicate(
    session: Session,
    doc: Document,
    fingerprint: Fingerprint,
    threshold: Decimal,
) -> None:
    """Compare the fingerprint and store the best owner-scoped match."""
    excluded = (
        _duplicate_descendants(session, doc) if doc.status in REVIEWABLE else {doc.id}
    )
    doc.dedupe_key = fingerprint.signature.key
    query = (
        select(Document)
        .where(
            Document.owner_id == doc.owner_id,
            Document.id.not_in(excluded),
            Document.status.in_(REVIEWABLE),
        )
        .order_by(Document.created_at, Document.id)
    )
    if doc.dedupe_key:
        exact = session.scalar(
            query.where(Document.dedupe_key == doc.dedupe_key).limit(1)
        )
        if exact:
            doc.duplicate_of_id, doc.duplicate_score, doc.duplicate_method = (
                exact.id,
                Decimal(1),
                "exact",
            )
            return

    candidates = list(session.scalars(query))
    pages: dict[UUID, list[str]] = defaultdict(list)
    fields: dict[UUID, dict[str, FieldValue]] = defaultdict(dict)
    if candidates:
        ids = select(Document.id).where(
            Document.owner_id == doc.owner_id,
            Document.id.not_in(excluded),
            Document.status.in_(REVIEWABLE),
        )
        for page_id, page_hash in session.execute(
            select(Page.document_id, Page.perceptual_hash)
            .where(Page.document_id.in_(ids))
            .order_by(Page.document_id, Page.number)
        ):
            pages[page_id].append(page_hash or "")
        for field in session.scalars(
            select(Field).where(
                Field.document_id.in_(ids), Field.name.in_(SIGNATURE_FIELDS)
            )
        ):
            fields[field.document_id][field.name] = _field_value(field)
    matches = (
        DuplicateCandidate(
            other.id,
            Fingerprint(
                replace(
                    document_signature(fields[other.id], threshold),
                    key=other.dedupe_key,
                ),
                tuple(pages[other.id]),
                other.text_embedding,
            ),
        )
        for other in candidates
    )
    match = find_match(fingerprint, matches)
    doc.duplicate_of_id = match.document_id if match else None
    doc.duplicate_score = match.score if match else None
    doc.duplicate_method = match.method if match else None


def save_pipeline_results(
    session: Session,
    doc: Document,
    ctx: DocContext,
    page_keys: list[str],
    threshold: Decimal,
) -> None:
    """Publish processing results as one transaction owned by the worker."""
    fingerprint = ctx.fingerprint
    if fingerprint is None:
        raise ValueError("Complete fingerprinting before saving results")
    lock_owner(session, doc.owner_id)
    record_duplicate(session, doc, fingerprint, threshold)
    doc.document_type = ctx.document_type
    doc.classification_confidence = ctx.classification_confidence
    doc.text_embedding = fingerprint.embedding
    doc.status = DocumentStatus.NEEDS_REVIEW
    for page, key, page_hash in zip(
        ctx.pages, page_keys, fingerprint.page_hashes, strict=True
    ):
        recognized = page.recognized
        session.add(
            Page(
                document_id=doc.id,
                number=page.number,
                image_key=key,
                width_px=page.width_px,
                height_px=page.height_px,
                perceptual_hash=page_hash,
                ocr_text=recognized.text if recognized else None,
                ocr_tokens=[
                    {
                        "text": token.text,
                        "confidence": token.confidence,
                        "bbox": token.bbox,
                    }
                    for token in recognized.tokens
                ]
                if recognized
                else None,
            )
        )
    session.flush()
    session.add_all(
        Field(
            document_id=doc.id,
            name=name,
            value=_scalar_text(evidence.value),
            confidence=evidence.confidence,
            bbox=list(evidence.bbox) if evidence.bbox is not None else None,
            page_number=evidence.page,
            status=FieldStatus.NEEDS_REVIEW
            if name in ctx.review_fields
            else FieldStatus.EXTRACTED,
        )
        for name, evidence in ctx.fields.items()
    )
    session.add_all(
        _saved_row(doc.id, index, row)
        for index, row in enumerate(ctx.line_items, start=1)
    )
    _save_report(session, doc.id, ctx)


def correct_field(
    session: Session,
    doc: Document,
    field: Field,
    value: str | None,
    threshold: Decimal,
) -> None:
    """Audit a user edit, rerun validation, and refresh affected duplicate evidence."""
    value = (value.strip() or None) if value is not None else None
    if value is not None:
        if field.name in AMOUNTS:
            pattern = rf"{NUMBER}\s*%?" if field.name.endswith("_rate") else MONEY
            if re.fullmatch(pattern, value, re.IGNORECASE) is None:
                raise ValueError("Enter a valid decimal amount or percentage number")
            numeric = decimal_amount(value)
            if abs(numeric) >= MAX_AMOUNT:
                raise ValueError("Amount is outside the supported range")
            value = _scalar_text(numeric)
        elif field.name.endswith("_date"):
            value = normalize_date(value)
        elif field.name.endswith("_gstin"):
            value = value.upper()
    if field.value != value:
        session.add(
            Correction(
                field_id=field.id,
                user_id=doc.owner_id,
                original_value=field.value,
                corrected_value=value,
            )
        )
    field.value = value
    field.status = FieldStatus.CORRECTED
    doc.status = DocumentStatus.NEEDS_REVIEW

    fields = document_fields(session, doc.id)
    ctx = DocContext(
        source_path=Path(doc.storage_key),
        work_dir=Path("."),
        document_type=doc.document_type,
        classification_confidence=doc.classification_confidence or Decimal(0),
        fields={row.name: _field_value(row) for row in fields},
        line_items=[_row_evidence(row) for row in document_rows(session, doc.id)],
        required_fields=REQUIRED.get(doc.document_type, ()),
    )
    if any(name in ctx.fields for name in ("cgst", "sgst", "igst", "utgst")):
        ctx.required_fields += ("vendor_gstin",)
    ValidateStage(threshold).run(ctx)
    _save_report(session, doc.id, ctx)
    for row in fields:
        if row.status != FieldStatus.CORRECTED:
            row.status = (
                FieldStatus.NEEDS_REVIEW
                if row.name in ctx.review_fields
                else FieldStatus.EXTRACTED
            )

    if field.name in SIGNATURE_FIELDS:
        hashes = tuple(
            value or ""
            for value in session.scalars(
                select(Page.perceptual_hash)
                .where(Page.document_id == doc.id)
                .order_by(Page.number)
            )
        )
        # A correction can change the meaning of the raw text signal.
        fingerprint = Fingerprint(
            document_signature(ctx.fields, threshold), hashes, doc.text_embedding
        )
        record_duplicate(session, doc, fingerprint, threshold)
