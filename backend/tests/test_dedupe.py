"""Test exact keys, image hashing, and near-match safeguards."""

from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw

from app.pipeline.context import FieldValue
from app.pipeline.dedupe import (
    DocumentSignature,
    DuplicateCandidate,
    Fingerprint,
    document_signature,
    find_match,
    perceptual_hash,
)

THRESHOLD = Decimal("0.80")


def _field(value: str | Decimal, confidence: str = "0.95") -> FieldValue:
    return FieldValue(value, Decimal(confidence))


def test_signature_normalizes_vendor_number_and_money() -> None:
    """Equivalent spellings and amount representations hash identically."""
    fields = {
        "vendor": _field("  Ａcme   Supply "),
        "invoice_number": _field(" INV-01 "),
        "total": _field(Decimal("123.4500")),
    }
    first = document_signature(fields, THRESHOLD)
    fields.update(
        vendor=_field("acme supply"),
        invoice_number=_field("inv-01"),
        total=_field(Decimal("123.45")),
    )
    second = document_signature(fields, THRESHOLD)
    assert first == second and first.key and first.total == "123.45"
    fields["total"] = _field(Decimal("123.45"), "0.5")
    assert document_signature(fields, THRESHOLD).key is None


def test_image_hash_survives_resizing_and_jpeg(tmp_path: Path) -> None:
    """Low-frequency page structure survives ordinary re-encoding."""
    page = Image.new("L", (320, 440), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((25, 25, 250, 55), fill=30)
    for position in range(100, 360, 35):
        draw.rectangle((35, position, position % 160 + 130, position + 4), fill=10)
    original, reencoded = tmp_path / "a.png", tmp_path / "b.jpg"
    page.save(original)
    page.resize((600, 840)).save(reencoded, quality=70)
    assert (
        int(perceptual_hash(original), 16) ^ int(perceptual_hash(reencoded), 16)
    ).bit_count() <= 5


def test_exact_wins_over_near_and_conflicting_references_are_rejected() -> None:
    """Similar templates with different strong numbers are not marked duplicates."""
    reference = Fingerprint(
        DocumentSignature("same", "inv-01", "123.45"), ("123456789abcdeff",), [1, 0]
    )
    conflict = DuplicateCandidate(
        uuid4(),
        Fingerprint(
            DocumentSignature("different", "inv-02", "123.45"),
            reference.page_hashes,
            [1, 0],
        ),
    )
    near = DuplicateCandidate(
        uuid4(),
        Fingerprint(
            DocumentSignature(None, "inv-01", None),
            reference.page_hashes,
            [0.99, 0.05],
        ),
    )
    exact = DuplicateCandidate(uuid4(), Fingerprint(reference.signature, (), None))
    assert find_match(reference, [conflict]) is None
    match = find_match(reference, [conflict, near])
    assert match and match.document_id == near.id and match.method == "image_text"
    assert Decimal("0.98") < match.score <= Decimal(1)
    match = find_match(reference, [near, exact])
    assert match and match.document_id == exact.id and match.method == "exact"


def test_identical_embeddings_can_match_with_changed_layout() -> None:
    """Very high text similarity can survive a different rendered layout."""
    unknown = DocumentSignature(None, None, None)
    left = Fingerprint(unknown, ("123456789abcdeff",), [1, 0, 0])
    right = DuplicateCandidate(
        uuid4(), Fingerprint(unknown, ("0000000000000000",), [1, 0.01, 0])
    )
    match = find_match(left, [right])
    assert match and match.method == "text"
