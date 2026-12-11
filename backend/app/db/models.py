"""Persistence models for uploads, processing, review, and user accounts."""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DocumentType(StrEnum):
    """Supported classification labels."""

    INVOICE = "invoice"
    RECEIPT = "receipt"


class DocumentStatus(StrEnum):
    """States visible in the documents list."""

    QUEUED = "queued"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    FAILED = "failed"


class FieldStatus(StrEnum):
    """Review state for an extracted field."""

    EXTRACTED = "extracted"
    NEEDS_REVIEW = "needs_review"
    CORRECTED = "corrected"
    APPROVED = "approved"


class JobStatus(StrEnum):
    """Execution states shared by batch jobs and document jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _enum_values(enum_type: type[StrEnum]) -> list[str]:
    return [member.value for member in enum_type]


def _stored_enum(enum_type: type[StrEnum], name: str) -> Enum:
    return Enum(
        enum_type,
        name=name,
        values_callable=_enum_values,
        native_enum=False,
        create_constraint=True,
        validate_strings=True,
    )


class User(Base):
    """A login identity and owner of uploaded documents."""

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Document(Base):
    """An immutable source upload and its processing and review state."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("size_bytes > 0", name="positive_size"),
        CheckConstraint(
            "duplicate_of_id IS NULL OR duplicate_of_id <> id", name="not_own_duplicate"
        ),
        CheckConstraint(
            "duplicate_score BETWEEN 0 AND 1", name="duplicate_score_range"
        ),
        Index("ix_documents_owner_status", "owner_id", "status"),
        Index("ix_documents_owner_dedupe_key", "owner_id", "dedupe_key"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    original_filename: Mapped[str] = mapped_column(Text)
    storage_key: Mapped[str] = mapped_column(Text, unique=True)
    media_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int]
    document_type: Mapped[DocumentType | None] = mapped_column(
        _stored_enum(DocumentType, "document_type")
    )
    status: Mapped[DocumentStatus] = mapped_column(
        _stored_enum(DocumentStatus, "status"), server_default=DocumentStatus.QUEUED
    )
    classification_confidence: Mapped[Decimal | None] = mapped_column(Numeric(7, 6))
    duplicate_method: Mapped[str | None] = mapped_column(String(20))
    dedupe_key: Mapped[str | None] = mapped_column(String(64))
    text_embedding: Mapped[list[float] | None] = mapped_column(JSONB(none_as_null=True))
    duplicate_of_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    duplicate_score: Mapped[Decimal | None] = mapped_column(Numeric(7, 6))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Page(Base):
    """A one-based rendered page with pixel dimensions and OCR output."""

    __tablename__ = "pages"
    __table_args__ = (
        UniqueConstraint("document_id", "number"),
        CheckConstraint("number > 0", name="positive_number"),
        CheckConstraint("width_px > 0 AND height_px > 0", name="positive_dimensions"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    number: Mapped[int]
    image_key: Mapped[str] = mapped_column(Text)
    width_px: Mapped[int]
    height_px: Mapped[int]
    ocr_text: Mapped[str | None] = mapped_column(Text)
    ocr_tokens: Mapped[list[dict[str, object]] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    perceptual_hash: Mapped[str | None] = mapped_column(String(16))


class Field(Base):
    """A named scalar and its evidence in normalized x1, y1, x2, y2 coordinates."""

    __tablename__ = "fields"
    __table_args__ = (
        UniqueConstraint("document_id", "name"),
        ForeignKeyConstraint(
            ["document_id", "page_number"], ["pages.document_id", "pages.number"]
        ),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        CheckConstraint(
            "bbox IS NULL OR page_number IS NOT NULL", name="bbox_has_page"
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(String(100))
    value: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[Decimal] = mapped_column(Numeric(7, 6))
    bbox: Mapped[list[float] | None] = mapped_column(JSONB(none_as_null=True))
    page_number: Mapped[int | None]
    status: Mapped[FieldStatus] = mapped_column(
        _stored_enum(FieldStatus, "status"), server_default=FieldStatus.EXTRACTED
    )


class LineItem(Base):
    """An ordered invoice or receipt row with exact monetary values."""

    __tablename__ = "line_items"
    __table_args__ = (
        UniqueConstraint("document_id", "position"),
        ForeignKeyConstraint(
            ["document_id", "page_number"], ["pages.document_id", "pages.number"]
        ),
        CheckConstraint("position > 0", name="positive_position"),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        CheckConstraint(
            "bbox IS NULL OR page_number IS NOT NULL", name="bbox_has_page"
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    position: Mapped[int]
    description: Mapped[str] = mapped_column(Text)
    hsn_sac: Mapped[str | None] = mapped_column(String(16))
    quantity: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    unit_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2))
    tax_rate: Mapped[Decimal | None] = mapped_column(Numeric(7, 4))
    tax_amount: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    cell_evidence: Mapped[dict[str, dict[str, object]] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    confidence: Mapped[Decimal] = mapped_column(Numeric(7, 6))
    bbox: Mapped[list[float] | None] = mapped_column(JSONB(none_as_null=True))
    page_number: Mapped[int | None]


class ValidationResult(Base):
    """The current outcome of one named check on a document."""

    __tablename__ = "validation_results"
    __table_args__ = (UniqueConstraint("document_id", "code"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    code: Mapped[str] = mapped_column(String(100))
    passed: Mapped[bool]
    field_names: Mapped[list[str] | None] = mapped_column(JSONB(none_as_null=True))
    message: Mapped[str] = mapped_column(Text)


class Correction(Base):
    """A reviewer-attributed edit retaining both field values."""

    __tablename__ = "corrections"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    field_id: Mapped[UUID] = mapped_column(
        ForeignKey("fields.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True
    )
    original_value: Mapped[str | None] = mapped_column(Text)
    corrected_value: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Job(Base):
    """A pollable batch job or a job associated with an individual upload."""

    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint("parent_id IS NULL OR parent_id <> id", name="not_own_parent"),
        CheckConstraint(
            "parent_id IS NULL OR document_id IS NOT NULL", name="child_has_document"
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    owner_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True
    )
    document_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    parent_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[JobStatus] = mapped_column(
        _stored_enum(JobStatus, "status"), server_default=JobStatus.QUEUED
    )
    stage: Mapped[str | None] = mapped_column(String(100))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
