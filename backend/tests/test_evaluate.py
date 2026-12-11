"""Test benchmark normalization, scoring, input handling, and dataset adapters."""

import json
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pytest
from ml import datasets
from ml.evaluate import canonical, evaluate, load_cases
from PIL import Image

from app.pipeline.context import DocContext, ExtractedLineItem, FieldValue, PreparedPage
from app.pipeline.preprocess import DocumentInputError


def test_normalizes_dates_and_exact_decimal_amounts() -> None:
    """Equivalent values are matched without approximate number conversion."""
    assert canonical("total", "₹ 1,23,456.00") == Decimal(123456)
    assert canonical("tax_rate", "18%") == Decimal(18)
    assert canonical("receipt_date", "11 Dec 2025") == "2025-12-11"
    assert canonical("vendor", "  Ａcme  Supply ") == "acme supply"


def test_scores_wrong_missing_and_unannotated_fields(tmp_path: Path) -> None:
    """Wrong values count as FP and FN; unlabeled fields are outside the score."""
    (tmp_path / "sample.pdf").touch()
    (tmp_path / "damaged.pdf").touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "file": "sample.pdf",
                    "document_type": "invoice",
                    "fields": {"vendor": "Acme", "total": "10.01", "customer": None},
                    "line_items": [{"description": "USB Cable", "amount": "10.01"}],
                },
                {
                    "file": "damaged.pdf",
                    "document_type": "receipt",
                    "fields": {"total": "2"},
                },
            ]
        ),
        encoding="utf-8",
    )

    class Predictions:
        """Provide deterministic predictions for matching and failure tests."""

        def run(self, ctx: DocContext) -> DocContext:
            """Return deliberate successes and mistakes."""
            if ctx.source_path.name == "damaged.pdf":
                raise DocumentInputError("unreadable document")
            ctx.pages.append(PreparedPage(1, tmp_path / "page.png", 100, 100))
            ctx.document_type = "invoice"
            ctx.fields = {
                "vendor": FieldValue("acme"),
                "total": FieldValue(Decimal("10.10")),
                "customer": FieldValue("Unwanted prediction"),
                "unannotated": FieldValue("Do not score"),
            }
            ctx.line_items = [
                ExtractedLineItem(
                    {
                        "description": FieldValue("usb cable"),
                        "amount": FieldValue(Decimal("10.01")),
                    },
                    Decimal(1),
                    None,
                    1,
                )
            ]
            return ctx

    report = evaluate(load_cases(manifest), (Predictions(),))
    assert report["documents"] == 2 and report["pages"] == 1
    assert report["classification"]["accuracy"] == 0.5
    assert report["fields"]["true_positive"] == 1
    assert report["fields"]["false_positive"] == 2
    assert report["fields"]["false_negative"] == 2
    assert report["fields"]["f1"] == pytest.approx(1 / 3)
    assert "unannotated" not in report["per_field"]
    assert report["line_item_cells"]["f1"] == 1
    assert report["timing"]["seconds_per_page"] >= 0
    assert len(report["errors"]) == 1


def test_rejects_paths_outside_manifest_directory(tmp_path: Path) -> None:
    """Dataset manifests may only refer to files in their own directory."""
    (tmp_path / "outside.pdf").touch()
    inside = tmp_path / "test"
    inside.mkdir()
    manifest = inside / "manifest.json"
    manifest.write_text(
        json.dumps(
            [{"file": "../outside.pdf", "document_type": "invoice", "fields": {}}]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out-of-directory"):
        load_cases(manifest)


def test_cord_maps_rupiah_and_sroie_maps_merchant() -> None:
    """The two public datasets use different annotation schemas."""
    cord = {
        "ground_truth": json.dumps(
            {
                "gt_parse": {
                    "total": {"total_price": "Rp. 23.500"},
                    "sub_total": {"subtotal_price": "20.000"},
                }
            }
        )
    }
    sroie = {
        "entities": {
            "company": "Sample Shop",
            "date": "11/12/25",
            "total": "5.20",
            "address": "Unused",
        }
    }
    assert datasets.extract_labels("cord", cord) == {
        "total": "23500",
        "subtotal": "20000",
    }
    assert datasets.extract_labels("sroie", sroie) == {
        "vendor": "Sample Shop",
        "receipt_date": "11/12/25",
        "total": "5.20",
    }


def test_adapter_writes_pipeline_compatible_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An image and projected labels produce a usable local evaluation case."""
    image = BytesIO()
    Image.new("RGB", (20, 15), "white").save(image, format="JPEG")
    rows = {
        "rows": [
            {
                "row_idx": 1,
                "row": {
                    "image": {"src": "https://example.org/test-image"},
                    "entities": {"total": "2.15"},
                },
            }
        ],
        "num_rows_total": 2,
    }

    def fake_read(url: str, _limit: int) -> bytes:
        return (
            image.getvalue()
            if url.endswith("test-image")
            else json.dumps(rows).encode()
        )

    monkeypatch.setattr(datasets, "_read", fake_read)
    result = datasets.prepare_dataset("sroie", "test", tmp_path, offset=1, limit=1)
    (case,) = load_cases(result)
    assert case.document_type == "receipt" and case.fields == {"total": "2.15"}
    with Image.open(case.path) as saved:
        assert saved.format == "PNG" and saved.size == (20, 15)


def test_sroie_ocr_comparison_separates_the_recoveries(tmp_path: Path) -> None:
    """Known type and reference OCR can rescue different misses."""
    from ml.evaluate import EvaluationCase
    from ml.sroie_diagnostic import CompareOCR, reference_page

    from app.pipeline.context import PageText

    path = tmp_path / "receipt.png"
    case = EvaluationCase(
        path,
        "receipt",
        {"total": "25.00", "vendor": "Acme Shop", "receipt_date": "2025-01-01"},
        None,
    )
    reference = reference_page(
        {
            "words": ["Merchant: Acme Shop", "Total: 25.00"],
            "bboxes": [[10, 20, 80, 30], [10, 60, 80, 70]],
            "image_size": {"width": 100, "height": 100},
        }
    )
    assert reference.tokens[0].bbox == (0.1, 0.2, 0.8, 0.3)
    paddle = PageText("Merchant: Different shop\nTotal: 25.00", (), "paddleocr")
    page = PreparedPage(1, path, 100, 100, recognized=paddle)
    ctx = DocContext(path, tmp_path, [page], document_type="invoice")
    comparison = CompareOCR([case], {path.name: reference})
    assert comparison.run(ctx) is ctx
    assert ctx.document_type == "invoice" and not ctx.fields
    assert comparison.fields["total"].recovered_with_known_type == 1
    assert comparison.fields["vendor"].recovered_with_reference_ocr == 1
    assert comparison.fields["receipt_date"].unresolved_with_reference_ocr == 1
