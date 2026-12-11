"""Download reviewed documents in JSON, CSV or XLSX."""

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import select

from app.api.dependencies import CurrentUser, DbSession
from app.api.documents import document_detail
from app.api.schemas import ExportRequest
from app.db.models import Document, DocumentStatus
from app.services.exports import create_export

router = APIRouter(tags=["exports"])


@router.post("/export", response_class=Response)
def export_documents(
    payload: ExportRequest, user: CurrentUser, session: DbSession
) -> Response:
    """Export one or more approved documents visible to the signed-in user."""
    ids = list(dict.fromkeys(payload.document_ids))
    query = (
        select(Document)
        .where(Document.owner_id == user.id, Document.id.in_(ids))
        .order_by(Document.id)
        .with_for_update(read=True)
    )
    documents = {doc.id: doc for doc in session.scalars(query)}
    if len(documents) != len(ids):
        raise HTTPException(404, "One or more documents were not found")
    if any(doc.status != DocumentStatus.APPROVED for doc in documents.values()):
        raise HTTPException(409, "Approve the selected documents before exporting")
    details = [document_detail(session, documents[document_id]) for document_id in ids]
    session.commit()

    body, content_type = create_export(details, payload.format)
    return Response(
        body,
        media_type=content_type,
        headers={
            "Content-Disposition": f'attachment; filename="docintel.{payload.format}"',
            "Cache-Control": "private, no-store",
        },
    )
