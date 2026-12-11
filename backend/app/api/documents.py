"""Owner-scoped document uploads, list, review and page rendering routes."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import AppSettings, CurrentUser, DbSession
from app.api.schemas import (
    DocumentDetail,
    DocumentList,
    DocumentSummary,
    FieldEdit,
    FieldRead,
    JobRead,
    PageRead,
    UploadAccepted,
)
from app.db.models import (
    Document,
    DocumentStatus,
    DocumentType,
    Field,
    FieldStatus,
    Page,
)
from app.services.documents import (
    REVIEWABLE,
    correct_field,
    document_checks,
    document_fields,
    document_rows,
    lock_owner,
    owned_document,
)
from app.services.jobs import get_job_progress, submit_uploads
from app.services.storage import UploadError, storage_path

router = APIRouter(tags=["documents"])


def document_detail(session: Session, doc: Document) -> DocumentDetail:
    """Build the editable result and its page image endpoint URLs."""
    pages = session.scalars(
        select(Page).where(Page.document_id == doc.id).order_by(Page.number)
    )
    return DocumentDetail(
        **DocumentSummary.model_validate(doc).model_dump(),
        pages=[
            PageRead(
                number=page.number,
                width_px=page.width_px,
                height_px=page.height_px,
                image_url=f"/documents/{doc.id}/pages/{page.number}/image",
            )
            for page in pages
        ],
        fields=document_fields(session, doc.id),
        line_items=document_rows(session, doc.id),
        validation_results=document_checks(session, doc.id),
    )


@router.post("/documents", status_code=202)
def upload_documents(
    files: Annotated[
        list[UploadFile], File(description="One or more PDF, JPG, or PNG files")
    ],
    user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
) -> UploadAccepted:
    """Save a batch and immediately return the ID to poll."""
    try:
        batch_id, document_ids = submit_uploads(session, user.id, files, settings)
    except UploadError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    return UploadAccepted(job_id=batch_id, document_ids=document_ids)


@router.get("/documents")
def list_documents(
    user: CurrentUser,
    session: DbSession,
    status: DocumentStatus | None = None,
    document_type: DocumentType | None = None,
    q: Annotated[str | None, Query(max_length=255)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    """Filter and paginate the signed-in user's documents."""
    conditions = [Document.owner_id == user.id]
    if status is not None:
        conditions.append(Document.status == status)
    if document_type is not None:
        conditions.append(Document.document_type == document_type)
    if q:
        conditions.append(Document.original_filename.icontains(q, autoescape=True))
    total = (
        session.scalar(select(func.count()).select_from(Document).where(*conditions))
        or 0
    )
    query = (
        select(Document)
        .where(*conditions)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return DocumentList(
        items=[DocumentSummary.model_validate(doc) for doc in session.scalars(query)],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}")
def get_document(
    document_id: UUID, user: CurrentUser, session: DbSession
) -> DocumentDetail:
    """Read one upload and its latest processing and review results."""
    doc = owned_document(session, user.id, document_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return document_detail(session, doc)


@router.get("/documents/{document_id}/pages/{page_number}/image")
def page_image(
    document_id: UUID,
    page_number: int,
    user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
) -> FileResponse:
    """Read a rendered page after checking the document owner's identity."""
    key = session.scalar(
        select(Page.image_key)
        .join(Document, Page.document_id == Document.id)
        .where(
            Page.document_id == document_id,
            Page.number == page_number,
            Document.owner_id == user.id,
        )
    )
    path = storage_path(settings.storage_dir, key) if key else None
    if path is None or not path.is_file():
        raise HTTPException(404, "Page not found")
    return FileResponse(
        path, media_type="image/png", headers={"Cache-Control": "private, no-store"}
    )


@router.patch("/fields/{field_id}")
def patch_field(
    field_id: UUID,
    edit: FieldEdit,
    user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
) -> FieldRead:
    """Correct an extracted field and update the document validation report."""
    lock_owner(session, user.id)
    document_id = session.scalar(
        select(Field.document_id)
        .join(Document, Field.document_id == Document.id)
        .where(Field.id == field_id, Document.owner_id == user.id)
    )
    doc = (
        owned_document(session, user.id, document_id, lock=True)
        if document_id
        else None
    )
    field = session.get(Field, field_id) if doc else None
    if doc is None or field is None:
        raise HTTPException(404, "Field not found")
    if doc.status not in REVIEWABLE:
        raise HTTPException(409, "Wait for processing before correcting this document")
    try:
        correct_field(
            session, doc, field, edit.value, settings.review_confidence_threshold
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    session.commit()
    return FieldRead.model_validate(field)


@router.post("/documents/{document_id}/approve")
def approve_document(
    document_id: UUID, user: CurrentUser, session: DbSession
) -> DocumentSummary:
    """Confirm human review and mark the document ready to export."""
    doc = owned_document(session, user.id, document_id, lock=True)
    if doc is None:
        raise HTTPException(404, "Document not found")
    if doc.status not in REVIEWABLE:
        raise HTTPException(
            409, "Wait for successful processing before approving this document"
        )
    doc.status = DocumentStatus.APPROVED
    for field in document_fields(session, doc.id):
        if field.status != FieldStatus.CORRECTED:
            field.status = FieldStatus.APPROVED
    session.commit()
    return DocumentSummary.model_validate(doc)


@router.get("/jobs/{job_id}")
def get_job(job_id: UUID, user: CurrentUser, session: DbSession) -> JobRead:
    """Return progress, per-document stages, and any processing errors."""
    progress = get_job_progress(session, user.id, job_id)
    if progress is None:
        raise HTTPException(404, "Job not found")
    return JobRead.model_validate(progress)
