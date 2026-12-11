"""Typed document, job, and review API payloads."""

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import DocumentStatus, DocumentType, FieldStatus, JobStatus
from app.pipeline.context import BBox


class ReadModel(BaseModel):
    """Read response data from persistence objects."""

    model_config = ConfigDict(from_attributes=True)


class UploadAccepted(BaseModel):
    """A saved upload batch ready for background processing."""

    job_id: UUID
    document_ids: list[UUID]


class DocumentSummary(ReadModel):
    """List entry and duplicate decision for a document."""

    id: UUID
    original_filename: str
    media_type: str
    size_bytes: int
    status: DocumentStatus
    document_type: DocumentType | None
    classification_confidence: Decimal | None
    duplicate_of_id: UUID | None
    duplicate_score: Decimal | None
    duplicate_method: Literal["exact", "image_text", "image", "text"] | None
    created_at: datetime


class DocumentList(BaseModel):
    """One paginated set of document summaries."""

    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class PageRead(ReadModel):
    """Rendered page geometry for the review viewer."""

    number: int
    width_px: int
    height_px: int
    image_url: str


class EvidenceRead(ReadModel):
    """Normalized scalar and page coordinates."""

    value: str | None
    confidence: Decimal
    bbox: BBox | None
    page: int | None


class FieldRead(EvidenceRead):
    """Editable document field, including the status of review."""

    id: UUID
    name: str
    page: int | None = Field(validation_alias="page_number")
    status: FieldStatus


class LineItemRead(ReadModel):
    """Line-item data and extraction evidence."""

    position: int
    description: str
    hsn_sac: str | None
    quantity: Decimal | None
    unit_price: Decimal | None
    amount: Decimal
    tax_rate: Decimal | None
    tax_amount: Decimal | None
    confidence: Decimal
    bbox: BBox | None
    page: int | None = Field(validation_alias="page_number")
    cell_evidence: dict[str, EvidenceRead] | None


class ValidationRead(ReadModel):
    """One pass/fail decision with a message and affected fields."""

    code: str
    passed: bool
    message: str
    field_names: list[str] | None


class DocumentDetail(DocumentSummary):
    """Document result with review evidence and checks."""

    pages: list[PageRead]
    fields: list[FieldRead]
    line_items: list[LineItemRead]
    validation_results: list[ValidationRead]


class FieldEdit(BaseModel):
    """User-supplied replacement value, stored as an audited correction."""

    value: str | None = Field(max_length=4000)


class DocumentJobRead(ReadModel):
    """Progress of an individual upload inside a batch."""

    id: UUID
    document_id: UUID
    status: JobStatus
    stage: str | None
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None


class JobRead(ReadModel):
    """Progress and results of a pollable upload batch."""

    id: UUID
    status: JobStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    total: int
    completed: int
    failed: int
    documents: list[DocumentJobRead]


class ExportRequest(BaseModel):
    """The reviewed documents to export in a single download."""

    document_ids: list[UUID] = Field(min_length=1, max_length=100)
    format: Literal["json", "csv", "xlsx"]
