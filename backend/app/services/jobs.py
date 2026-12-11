"""Persist upload batches and report progress from their document jobs."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from app.core.config import Settings
from app.db.models import Document, Job, JobStatus
from app.services.storage import UploadError, save_upload, storage_path

TERMINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED}
ACTIVE = (JobStatus.QUEUED, JobStatus.RUNNING)


@dataclass(frozen=True, slots=True)
class JobProgress:
    """Current progress of one batch and its document jobs."""

    id: UUID
    status: JobStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    total: int
    completed: int
    failed: int
    documents: list[Job]


def submit_uploads(
    session: Session,
    owner_id: UUID,
    uploads: list[UploadFile],
    settings: Settings,
) -> tuple[UUID, list[UUID]]:
    """Save the whole batch and register durable, asynchronously processed jobs."""
    if not 1 <= len(uploads) <= settings.max_batch_files:
        raise UploadError(f"Upload 1 to {settings.max_batch_files} files")
    files = []
    documents = []
    bytes_remaining = settings.max_batch_bytes
    batch_id = uuid4()
    committing = False
    try:
        session.add(Job(id=batch_id, owner_id=owner_id))
        session.flush()
        for upload in uploads:
            document_id = uuid4()
            key, filename, mime, size = save_upload(
                settings.storage_dir,
                document_id,
                upload.file,
                upload.filename or "",
                upload.content_type,
                min(settings.max_upload_bytes, bytes_remaining),
            )
            files.append(key)
            bytes_remaining -= size
            documents.append(document_id)
            session.add(
                Document(
                    id=document_id,
                    owner_id=owner_id,
                    original_filename=filename,
                    storage_key=key,
                    media_type=mime,
                    size_bytes=size,
                )
            )
            session.flush()
            session.add(
                Job(owner_id=owner_id, parent_id=batch_id, document_id=document_id)
            )
        session.flush()
        committing = True
        session.commit()
    except BaseException as exc:
        session.rollback()
        if not (
            committing and isinstance(exc, DBAPIError) and exc.connection_invalidated
        ):
            for key in files:
                storage_path(settings.storage_dir, key).unlink(missing_ok=True)
        raise
    return batch_id, documents


def get_job_progress(
    session: Session, owner_id: UUID, job_id: UUID
) -> JobProgress | None:
    """Read a batch or individual job without exposing another user's files."""
    job = session.scalar(select(Job).where(Job.id == job_id, Job.owner_id == owner_id))
    if job is None:
        return None

    children = (
        [job]
        if job.document_id is not None
        else list(
            session.scalars(
                select(Job)
                .where(Job.parent_id == job.id, Job.owner_id == owner_id)
                .order_by(Job.created_at, Job.id)
            )
        )
    )
    done = sum(child.status in TERMINAL for child in children)
    failed = sum(child.status == JobStatus.FAILED for child in children)
    starts = [child.started_at for child in children if child.started_at is not None]
    finishes = [
        child.finished_at for child in children if child.finished_at is not None
    ]
    if children and done == len(children):
        status = JobStatus.FAILED if failed else JobStatus.SUCCEEDED
    else:
        status = JobStatus.RUNNING if starts else JobStatus.QUEUED
    return JobProgress(
        job.id,
        status,
        job.created_at,
        min(starts, default=None),
        max(finishes, default=None) if status in TERMINAL else None,
        len(children),
        done,
        failed,
        children,
    )
