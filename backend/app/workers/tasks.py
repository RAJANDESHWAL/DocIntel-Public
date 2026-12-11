"""Run durable document jobs and publish their results atomically."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from shutil import rmtree
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError

from app.core.config import get_settings
from app.db.models import Document, DocumentStatus, Job, JobStatus
from app.db.session import get_engine, get_session_factory
from app.pipeline.context import DocContext, Stage
from app.pipeline.dedupe import DedupeStage, SentenceEncoder
from app.pipeline.preprocess import DocumentInputError
from app.pipeline.runner import build_pipeline
from app.services.documents import save_pipeline_results
from app.services.jobs import ACTIVE
from app.services.storage import storage_path
from app.workers.celery_app import celery

logger = logging.getLogger(__name__)
STAGE_NAMES = ("preprocess", "ocr", "classify", "extract", "validate", "dedupe")


@lru_cache
def worker_pipeline() -> tuple[Stage, ...]:
    """Reuse model instances inside each worker process."""
    settings = get_settings()
    encoder = SentenceEncoder(settings.embedding_model, settings.embedding_local_only)
    return (
        *build_pipeline(settings),
        DedupeStage(encoder, settings.review_confidence_threshold),
    )


@contextmanager
def _job_lock(job_id: UUID) -> Iterator[bool]:
    key = int.from_bytes(job_id.bytes[-8:], byteorder="big", signed=True)
    with (
        get_engine()
        .connect()
        .execution_options(isolation_level="AUTOCOMMIT") as connection
    ):
        acquired = bool(connection.scalar(select(func.pg_try_advisory_lock(key))))
        try:
            yield acquired
        finally:
            if acquired and not connection.invalidated:
                connection.execute(select(func.pg_advisory_unlock(key)))


def _claim(job_id: UUID) -> tuple[UUID, str] | None:
    with get_session_factory().begin() as session:
        job = session.get(Job, job_id)
        if job is None or job.status not in ACTIVE or job.document_id is None:
            return None
        doc = session.get(Document, job.document_id)
        if doc is None:
            return None
        doc.status = DocumentStatus.PROCESSING
        job.status = JobStatus.RUNNING
        job.started_at = job.started_at or datetime.now(UTC)
        job.stage = STAGE_NAMES[0]
        return doc.id, doc.storage_key


def _set_stage(job_id: UUID, stage: str) -> None:
    with get_session_factory().begin() as session:
        job = session.get(Job, job_id)
        if job is not None:
            job.stage = stage


def _fail(job_id: UUID, document_id: UUID, message: str) -> None:
    with get_session_factory().begin() as session:
        job, doc = session.get(Job, job_id), session.get(Document, document_id)
        if job is not None and doc is not None and job.status in ACTIVE:
            job.status = JobStatus.FAILED
            job.error_message = message
            job.finished_at = datetime.now(UTC)
            doc.status = DocumentStatus.FAILED


def _process(job_id: UUID, document_id: UUID, source_key: str) -> None:
    config = get_settings()
    key_prefix = f"pages/{document_id.hex}/{uuid4().hex}"
    work_dir = storage_path(config.storage_dir, key_prefix)
    try:
        ctx = DocContext(storage_path(config.storage_dir, source_key), work_dir)
        for name, stage in zip(STAGE_NAMES, worker_pipeline(), strict=True):
            _set_stage(job_id, name)
            ctx = stage.run(ctx)
        keys = [f"{key_prefix}/{page.image_path.name}" for page in ctx.pages]
        with get_session_factory().begin() as session:
            doc, job = session.get(Document, document_id), session.get(Job, job_id)
            if doc is None or job is None:
                raise ValueError("Claimed job or document no longer exists")
            save_pipeline_results(
                session, doc, ctx, keys, config.review_confidence_threshold
            )
            job.status = JobStatus.SUCCEEDED
            job.stage = "complete"
            job.finished_at = datetime.now(UTC)
            job.error_message = None
    except OperationalError:
        # The commit may already have reached the database; retain page artifacts.
        raise
    except Exception as exc:
        logger.exception("Document processing failed for job %s", job_id)
        if work_dir.is_dir():
            rmtree(work_dir, ignore_errors=True)
        message = (
            str(exc)
            if isinstance(exc, DocumentInputError)
            else "Processing failed. Check the worker logs."
        )
        _fail(job_id, document_id, message)


@celery.task(name="docintel.process_pending")
def process_pending() -> str | None:
    """Claim one pending document, including jobs abandoned by a stopped worker."""
    with get_session_factory()() as session:
        job_ids = list(
            session.scalars(
                select(Job.id)
                .where(Job.document_id.is_not(None), Job.status.in_(ACTIVE))
                .order_by(Job.created_at, Job.id)
            )
        )
    for job_id in job_ids:
        with _job_lock(job_id) as acquired:
            if acquired and (claimed := _claim(job_id)) is not None:
                _process(job_id, *claimed)
                return str(job_id)
    return None
