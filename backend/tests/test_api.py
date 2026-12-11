"""PostgreSQL integration tests for upload, processing, review and export."""

import csv
import json
import os
from collections.abc import Iterator
from io import BytesIO, StringIO
from pathlib import Path
from secrets import token_urlsafe
from threading import Event, Thread
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.api import dependencies
from app.core.config import get_settings
from app.db.base import Base
from app.db.models import Correction, Document, DocumentStatus, Job, JobStatus
from app.main import create_app
from app.pipeline.context import DocContext
from app.pipeline.dedupe import DedupeStage
from app.pipeline.preprocess import DocumentInputError
from app.pipeline.runner import build_pipeline
from app.workers import tasks

DSN = os.environ.get("DOCINTEL_TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(
    not DSN, reason="Set DOCINTEL_TEST_POSTGRES_DSN to test PostgreSQL"
)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "invoice-0001.pdf"


class TestEncoder:
    """Deterministic embeddings for testing HTTP and database boundaries."""

    __test__ = False

    def encode(self, text: str) -> list[float]:
        """Provide a stable vector for matching identical fixture uploads."""
        return [1.0, 0.0]


@pytest.fixture
def api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    """Start the app with a disposable database schema and private storage."""
    assert DSN is not None
    schema = f"docintel_test_{uuid4().hex}"
    admin = create_engine(DSN)
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    try:
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setenv("DOCINTEL_JWT_SECRET", token_urlsafe(48))
        monkeypatch.setenv("DOCINTEL_STORAGE_DIR", str(tmp_path / "storage"))
        monkeypatch.setenv("DOCINTEL_MAX_UPLOAD_BYTES", "300000")
        monkeypatch.setenv("DOCINTEL_MAX_BATCH_BYTES", "800000")
        monkeypatch.setenv("DOCINTEL_MAX_BATCH_FILES", "3")
        monkeypatch.setenv("DOCINTEL_LOG_LEVEL", "ERROR")
        get_settings.cache_clear()
        config = get_settings()
        stages = (
            *build_pipeline(config),
            DedupeStage(TestEncoder(), config.review_confidence_threshold),
        )
        monkeypatch.setattr(dependencies, "get_session_factory", lambda: factory)
        monkeypatch.setattr(tasks, "get_session_factory", lambda: factory)
        monkeypatch.setattr(tasks, "get_engine", lambda: engine)
        monkeypatch.setattr(tasks, "worker_pipeline", lambda: stages)
        with TestClient(create_app()) as client:
            yield client, factory
    finally:
        get_settings.cache_clear()
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()


def _register(client: TestClient, name: str) -> dict[str, str]:
    email = f"{name}@example.org"
    payload = {"email": email, "password": token_urlsafe(16)}
    response = client.post("/auth/register", json=payload)
    assert response.status_code == 201, response.text
    token = response.json()["access_token"]
    assert client.post("/auth/token", json=payload).status_code == 200
    assert (
        client.post(
            "/auth/token", json={**payload, "password": "wrong-password"}
        ).status_code
        == 401
    )
    return {"Authorization": f"Bearer {token}"}


def _upload(client: TestClient, headers: dict[str, str], *names: str) -> dict:
    data = SAMPLE.read_bytes()
    response = client.post(
        "/documents",
        headers=headers,
        files=[("files", (name, data, "application/pdf")) for name in names],
    )
    assert response.status_code == 202, response.text
    return response.json()


def test_batch_worker_review_exports_and_owner_isolation(
    api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    """A batch advances asynchronously and only its owner can review or export it."""
    client, factory = api
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/documents").status_code == 401
    owner, stranger = _register(client, "owner"), _register(client, "stranger")
    uploaded = _upload(client, owner, "invoice-a.pdf", "invoice-b.pdf")
    other = _upload(client, stranger, "invoice-a.pdf")
    job_path = f"/jobs/{uploaded['job_id']}"
    assert client.get(job_path, headers=owner).json()["status"] == "queued"
    assert client.get(job_path, headers=stranger).status_code == 404
    for _ in range(3):
        assert tasks.process_pending.run()
    assert tasks.process_pending.run() is None
    batch = client.get(job_path, headers=owner).json()
    assert (batch["status"], batch["total"], batch["completed"], batch["failed"]) == (
        "succeeded",
        2,
        2,
        0,
    )
    assert all(job["stage"] == "complete" for job in batch["documents"])

    details = [
        client.get(f"/documents/{item}", headers=owner).json()
        for item in uploaded["document_ids"]
    ]
    first = next(doc for doc in details if not doc["duplicate_of_id"])
    duplicate = next(doc for doc in details if doc["duplicate_of_id"])
    assert (
        duplicate["duplicate_of_id"] == first["id"]
        and duplicate["duplicate_method"] == "exact"
    )
    assert float(duplicate["duplicate_score"]) == 1
    stranger_id = other["document_ids"][0]
    assert (
        client.get(f"/documents/{stranger_id}", headers=stranger).json()[
            "duplicate_of_id"
        ]
        is None
    )
    assert (
        client.get(
            "/documents",
            headers=owner,
            params={"status": "needs_review", "q": "invoice"},
        ).json()["total"]
        == 2
    )
    assert client.get(f"/documents/{first['id']}", headers=stranger).status_code == 404
    assert first["status"] == "needs_review"
    assert first["line_items"][0]["cell_evidence"]["amount"]["bbox"]
    page_url = first["pages"][0]["image_url"]
    assert client.get(page_url, headers=stranger).status_code == 404
    image = client.get(page_url, headers=owner)
    assert image.status_code == 200 and image.content.startswith(b"\x89PNG\r\n\x1a\n")

    total = next(field for field in first["fields"] if field["name"] == "total")
    vendor = next(field for field in first["fields"] if field["name"] == "vendor")
    assert (
        client.patch(
            f"/fields/{total['id']}", headers=stranger, json={"value": "1.00"}
        ).status_code
        == 404
    )
    assert (
        client.patch(
            f"/fields/{total['id']}", headers=owner, json={"value": "abc"}
        ).status_code
        == 422
    )
    fixed = client.patch(
        f"/fields/{total['id']}", headers=owner, json={"value": "₹ 1.00"}
    )
    assert fixed.json()["status"] == "corrected"
    details = client.get(f"/documents/{first['id']}", headers=owner).json()
    assert not next(
        check
        for check in details["validation_results"]
        if check["code"] == "total_arithmetic"
    )["passed"]
    with factory() as db:
        revision = db.scalar(
            select(Correction).where(Correction.field_id == UUID(total["id"]))
        )
        assert revision and (revision.original_value, revision.corrected_value) == (
            "8177.88",
            "1.00",
        )

    assert (
        client.patch(
            f"/fields/{total['id']}", headers=owner, json={"value": "8177.88"}
        ).status_code
        == 200
    )
    # Verify spreadsheet formula strings are exported as inert cells.
    assert (
        client.patch(
            f"/fields/{vendor['id']}", headers=owner, json={"value": "=1+1"}
        ).status_code
        == 200
    )
    payload = {"document_ids": [first["id"], duplicate["id"]], "format": "json"}
    assert client.post("/export", headers=stranger, json=payload).status_code == 404
    assert client.post("/export", headers=owner, json=payload).status_code == 409
    for doc_id in payload["document_ids"]:
        approved = client.post(f"/documents/{doc_id}/approve", headers=owner)
        assert approved.json()["status"] == "approved"

    exported = client.post("/export", headers=owner, json=payload)
    assert [row["id"] for row in exported.json()] == payload["document_ids"]
    csv_response = client.post(
        "/export", headers=owner, json={**payload, "format": "csv"}
    )
    rows = list(csv.DictReader(StringIO(csv_response.content.decode("utf-8-sig"))))
    assert (rows[0]["total"], rows[0]["vendor"]) == ("8177.88", "'=1+1")
    assert len(json.loads(rows[0]["line_items"])) == 3
    xlsx = client.post("/export", headers=owner, json={**payload, "format": "xlsx"})
    book = load_workbook(BytesIO(xlsx.content))
    sheet = book["Documents"]
    column = [cell.value for cell in sheet[1]].index("vendor") + 1
    assert (
        sheet.cell(2, column).value == "=1+1" and sheet.cell(2, column).data_type == "s"
    )
    assert len(book["Line items"]["A"]) == 7


def test_invalid_upload_is_atomic_and_failed_job_is_visible(
    api: tuple[TestClient, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Type and size failures leave no partial uploads; worker failures terminate jobs."""
    client, _ = api
    headers = _register(client, "local")
    invalid = client.post(
        "/documents",
        headers=headers,
        files=[
            ("files", ("valid.pdf", SAMPLE.read_bytes(), "application/pdf")),
            ("files", ("invalid.png", b"fake image", "image/png")),
        ],
    )
    assert invalid.status_code == 422
    assert not list((get_settings().storage_dir / "uploads").glob("*"))
    oversized = client.post(
        "/documents",
        headers=headers,
        files={"files": ("big.pdf", b"x" * 300001, "application/pdf")},
    )
    assert oversized.status_code == 413
    oversized_body = client.post(
        "/documents",
        headers=headers,
        files={"files": ("big.pdf", b"x" * (800_000 + 1024 * 1024), "application/pdf")},
    )
    assert oversized_body.status_code == 413
    assert client.get("/documents", headers=headers).json()["total"] == 0
    accepted = _upload(client, headers, "invoice.pdf")

    class InvalidStage:
        def run(self, ctx: DocContext) -> DocContext:
            raise DocumentInputError("Sample decode failed")

    stages = tasks.worker_pipeline()
    monkeypatch.setattr(tasks, "worker_pipeline", lambda: (InvalidStage(), *stages[1:]))
    assert tasks.process_pending.run()
    result = client.get(f"/jobs/{accepted['job_id']}", headers=headers).json()
    assert result["status"] == "failed" and result["failed"] == 1
    assert result["documents"][0]["error_message"] == "Sample decode failed"


def test_concurrent_workers_do_not_publish_the_same_job_twice(
    api: tuple[TestClient, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An abandoned job can be recovered by only one worker at a time."""
    client, factory = api
    headers = _register(client, "concurrent")
    _upload(client, headers, "invoice.pdf")
    with factory.begin() as db:
        abandoned = db.scalar(select(Job).where(Job.document_id.is_not(None)))
        assert abandoned is not None
        abandoned.status = JobStatus.RUNNING
        abandoned.stage = "ocr"
        document = db.get(Document, abandoned.document_id)
        assert document is not None
        document.status = DocumentStatus.PROCESSING
    started, proceed = Event(), Event()
    stages = tasks.worker_pipeline()

    class BlockingStage:
        def run(self, ctx: DocContext) -> DocContext:
            started.set()
            if not proceed.wait(20):
                raise RuntimeError("Timed out waiting for the concurrent claim")
            return stages[0].run(ctx)

    monkeypatch.setattr(
        tasks, "worker_pipeline", lambda: (BlockingStage(), *stages[1:])
    )
    thread = Thread(target=tasks.process_pending.run)
    thread.start()
    try:
        assert started.wait(20)
        assert tasks.process_pending.run() is None
    finally:
        proceed.set()
        thread.join(20)
    assert not thread.is_alive()
    with factory() as db:
        assert (
            db.scalar(select(Job.status).where(Job.document_id.is_not(None)))
            == JobStatus.SUCCEEDED
        )
