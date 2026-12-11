"""Tests for the runnable baseline and local model artifacts."""

from pathlib import Path

import joblib
import pytest

from app.pipeline.classify import ClassifyStage, load_classifier, train_classifier
from app.pipeline.context import DocContext, PageText, PreparedPage


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Commercial Invoice Invoice #453 Bill To Shiv Traders Amount Due", "invoice"),
        ("Card payment receipt Merchant terminal amount paid", "receipt"),
    ],
)
def test_classifies_recognized_text(tmp_path: Path, text: str, expected: str) -> None:
    """The built-in TF-IDF model recognizes representative labels."""
    ctx = DocContext(tmp_path / "input.pdf", tmp_path)
    ctx.pages = [
        PreparedPage(
            1, tmp_path / "page.png", 1, 1, recognized=PageText(text, (), "test")
        )
    ]
    ClassifyStage().run(ctx)
    assert ctx.document_type == expected
    assert ctx.classification_confidence > 0


def test_abstains_when_vocabulary_is_missing(tmp_path: Path) -> None:
    """Unreadable or unrecognized text receives no guessed label."""
    ctx = DocContext(tmp_path / "input.pdf", tmp_path)
    ctx.pages = [
        PreparedPage(
            1, tmp_path / "page.png", 1, 1, recognized=PageText("zzzzzz", (), "test")
        )
    ]
    ClassifyStage().run(ctx)
    assert ctx.document_type is None
    assert ctx.classification_confidence == 0


def test_trained_model_can_be_loaded(tmp_path: Path) -> None:
    """An explicitly configured local artifact can replace the baseline."""
    model = train_classifier(
        [("order bill invoice", "invoice"), ("register paid", "receipt")]
    )
    path = tmp_path / "local.joblib"
    joblib.dump(model, path)
    assert list(load_classifier(path).predict(["order bill"])) == ["invoice"]
