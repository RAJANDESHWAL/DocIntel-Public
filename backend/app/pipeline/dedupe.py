"""Exact matching and visual/text similarity for likely duplicate documents."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from typing import Protocol
from unicodedata import normalize
from uuid import UUID

import cv2
import numpy as np

from app.pipeline.context import DocContext, FieldValue

MIN_VISUAL = 0.92
MIN_VERIFIED_TEXT = 0.94
MIN_TEXT = 0.985


@dataclass(frozen=True, slots=True)
class DocumentSignature:
    """Normalized vendor/reference/total evidence for duplicate decisions."""

    key: str | None
    number: str | None
    total: str | None


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Signals retained for comparing a document against prior uploads."""

    signature: DocumentSignature
    page_hashes: tuple[str, ...]
    embedding: list[float] | None


@dataclass(frozen=True, slots=True)
class DuplicateCandidate:
    """A comparable prior upload from the current user's collection."""

    id: UUID
    fingerprint: Fingerprint


@dataclass(frozen=True, slots=True)
class DuplicateMatch:
    """The matched document, normalized score, and matching method."""

    document_id: UUID
    score: Decimal
    method: str


class Encoder(Protocol):
    """Local text encoder contract for the deduplication stage."""

    def encode(self, text: str) -> list[float] | None:
        """Return one document-level vector or no signal for empty text."""
        ...


class SentenceEncoder:
    """Encode OCR text with a lazily loaded CPU Sentence Transformer."""

    def __init__(self, model_name: str, local_only: bool = False) -> None:
        self.model_name = model_name
        self.local_only = local_only

    @cached_property
    def model(self):
        """Load approved model weights from disk or the model registry."""
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            self.model_name,
            device="cpu",
            trust_remote_code=False,
            local_files_only=self.local_only,
            model_kwargs={"use_safetensors": True},
        )

    def encode(self, text: str) -> list[float] | None:
        """Pool up to 24 chunks to retain evidence beyond the model's token window."""
        words = text.split()
        if len(words) < 3:
            return None
        indices = list(range(0, len(words), 100))
        if len(indices) > 24:
            indices = indices[:12] + indices[-12:]
        chunks = [" ".join(words[index : index + 100]) for index in indices]
        vectors = self.model.encode(
            chunks, normalize_embeddings=True, show_progress_bar=False
        )
        pooled = np.mean(vectors, axis=0)
        length = np.linalg.norm(pooled)
        if not np.isfinite(length) or length == 0:
            raise ValueError("The local text encoder returned an invalid embedding")
        return (pooled / length).tolist()


def _normalized(value: str) -> str:
    return " ".join(normalize("NFKC", value).casefold().split())


def document_signature(
    fields: Mapping[str, FieldValue],
    threshold: Decimal,
) -> DocumentSignature:
    """Hash reliable vendor, document number, and exact total as a tuple."""

    def read(name: str) -> FieldValue | None:
        value = fields.get(name)
        return value if value and value.confidence >= threshold else None

    vendor_field = read("vendor")
    number_field = read("invoice_number") or read("receipt_number")
    total_field = read("total")
    vendor = (
        _normalized(vendor_field.value)
        if vendor_field and isinstance(vendor_field.value, str)
        else ""
    )
    number = (
        _normalized(number_field.value)
        if number_field and isinstance(number_field.value, str)
        else ""
    )
    total = None
    if (
        total_field
        and isinstance(total_field.value, Decimal)
        and total_field.value.is_finite()
    ):
        fixed = format(total_field.value if total_field.value else Decimal(0), "f")
        total = fixed.rstrip("0").rstrip(".") if "." in fixed else fixed
    key = None
    if vendor and number and total is not None:
        canonical = json.dumps(
            [vendor, number, total], ensure_ascii=False, separators=(",", ":")
        )
        key = sha256(canonical.encode()).hexdigest()
    return DocumentSignature(key, number or None, total)


def perceptual_hash(path: Path) -> str:
    """Hash low-frequency DCT coefficients of one rendered grayscale page."""
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if image is None:
        raise ValueError("Could not read page image for perceptual hashing")
    scaled = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    coefficients = cv2.dct(scaled)[:8, :8].ravel()[1:]
    bits = coefficients > np.median(coefficients)
    hash_value = sum(int(bit) << index for index, bit in enumerate(bits))
    return f"{hash_value:016x}"


def _visual_similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    if not left or len(left) != len(right) or not all(left) or not all(right):
        return 0.0
    distance = sum(
        (int(a, 16) ^ int(b, 16)).bit_count() for a, b in zip(left, right, strict=True)
    )
    return 1 - distance / (63 * len(left))


def _text_similarity(left: list[float] | None, right: list[float] | None) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if not length or not np.isfinite(length):
        return 0.0
    return max(0.0, min(1.0, float(np.dot(a, b) / length)))


def _conflict(left: DocumentSignature, right: DocumentSignature) -> bool:
    return bool(
        (left.number and right.number and left.number != right.number)
        or (
            left.total is not None
            and right.total is not None
            and left.total != right.total
        )
    )


def find_match(
    fingerprint: Fingerprint,
    candidates: Iterable[DuplicateCandidate],
) -> DuplicateMatch | None:
    """Prefer an exact key, then verify visual similarity with text where available."""
    best = None
    for candidate in candidates:
        other = candidate.fingerprint
        if (
            fingerprint.signature.key
            and fingerprint.signature.key == other.signature.key
        ):
            return DuplicateMatch(candidate.id, Decimal(1), "exact")
        if _conflict(fingerprint.signature, other.signature):
            continue

        visual = _visual_similarity(fingerprint.page_hashes, other.page_hashes)
        text = _text_similarity(fingerprint.embedding, other.embedding)
        if visual >= MIN_VISUAL and text >= MIN_VERIFIED_TEXT:
            score, method = (visual + text) / 2, "image_text"
        elif text >= MIN_TEXT:
            score, method = text, "text"
        elif (
            visual == 1
            and not fingerprint.embedding
            and not other.embedding
            and any(int(value, 16) for value in fingerprint.page_hashes)
        ):
            score, method = visual, "image"
        else:
            continue
        similarity = Decimal(str(score)).quantize(Decimal("0.000001"))
        if best is None or similarity > best.score:
            best = DuplicateMatch(candidate.id, similarity, method)
    return best


class DedupeStage:
    """Prepare fingerprints before matching against the user's committed documents."""

    def __init__(self, encoder: Encoder, threshold: Decimal) -> None:
        self.encoder = encoder
        self.threshold = threshold

    def run(self, ctx: DocContext) -> DocContext:
        """Attach page hashes, text similarity evidence and a normalized key."""
        ctx.fingerprint = Fingerprint(
            document_signature(ctx.fields, self.threshold),
            tuple(perceptual_hash(page.image_path) for page in ctx.pages),
            self.encoder.encode(ctx.text),
        )
        return ctx
