"""End-to-end integration with sample files through the Phase 3 pipeline."""

import json
import os
from decimal import Decimal
from pathlib import Path

import pytest

from app.core.config import Settings
from app.pipeline.context import DocContext
from app.pipeline.runner import build_pipeline, run_pipeline

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


@pytest.mark.parametrize(
    ("filename", "source"),
    [
        ("invoice-0001.pdf", "pdf_text"),
        ("receipt-0002.pdf", "pdf_text"),
        pytest.param(
            "invoice-0003.scanned.pdf",
            "paddleocr",
            marks=pytest.mark.skipif(
                os.environ.get("DOCINTEL_TEST_PADDLE") != "1",
                reason="CPU PaddleOCR requires cached models or a first-run download",
            ),
        ),
    ],
)
def test_sample_file_through_validation(
    tmp_path: Path, filename: str, source: str
) -> None:
    """A sample passes every stage and reproduces its ground truth."""
    records = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    expected = next(record for record in records if record["file"] == filename)
    config = Settings(
        classifier_model_path=None, review_confidence_threshold=Decimal("0.80")
    )
    ctx = run_pipeline(DocContext(SAMPLES / filename, tmp_path), build_pipeline(config))

    assert ctx.document_type == expected["document_type"]
    assert ctx.pages[0].recognized and ctx.pages[0].recognized.source == source
    for name, value in expected["fields"].items():
        field = ctx.fields[name]
        normalized = Decimal(value) if isinstance(field.value, Decimal) else value
        assert field.value == normalized
        assert field.page == 1 and field.bbox
    assert [item.amount("amount") for item in ctx.line_items] == [
        Decimal(row["amount"]) for row in expected["line_items"]
    ]
    assert ctx.validation_results and all(
        result.passed for result in ctx.validation_results
    )
    assert not ctx.needs_review
