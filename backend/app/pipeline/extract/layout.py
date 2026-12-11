"""Reconstruct visual rows and retain evidence for matched text spans."""

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from re import Match
from unicodedata import normalize

from app.pipeline.context import FieldValue, PreparedPage, Scalar, TextToken


@dataclass(frozen=True, slots=True)
class _Span:
    token: TextToken
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class LayoutLine:
    """Text and source spans for one visual row on a page."""

    page: int
    text: str
    spans: tuple[_Span, ...] = ()

    def evidence(
        self, value: Scalar, confidence: str, start: int = 0, end: int | None = None
    ) -> FieldValue:
        """Return evidence covering the selected portion of the row."""
        threshold = len(self.text) if end is None else end
        tokens = [
            span.token
            for span in self.spans
            if span.start < threshold and span.end > start
        ]
        if not tokens:
            return FieldValue(
                value, min(Decimal(confidence), Decimal("0.60")), page=self.page
            )
        score = min(
            max(Decimal(0), min(Decimal(1), Decimal(str(token.confidence))))
            if isfinite(token.confidence)
            else Decimal(0)
            for token in tokens
        )
        box = (
            min(t.bbox[0] for t in tokens),
            min(t.bbox[1] for t in tokens),
            max(t.bbox[2] for t in tokens),
            max(t.bbox[3] for t in tokens),
        )
        return FieldValue(
            value,
            (Decimal(confidence) * score).quantize(Decimal("0.0001")),
            box,
            self.page,
        )

    def match_evidence(
        self, match: Match[str], value: Scalar, confidence: str
    ) -> FieldValue:
        """Return evidence for a regular expression's named value group."""
        return self.evidence(value, confidence, *match.span("value"))


def _vertical_center(token: TextToken) -> float:
    return (token.bbox[1] + token.bbox[3]) / 2


def _on_same_row(anchor: TextToken, token: TextToken) -> bool:
    ay1, ay2 = anchor.bbox[1], anchor.bbox[3]
    by1, by2 = token.bbox[1], token.bbox[3]
    height = min(ay2 - ay1, by2 - by1)
    overlap = min(ay2, by2) - max(ay1, by1)
    return (
        height > 0
        and overlap >= height * 0.5
        and (
            abs(_vertical_center(anchor) - _vertical_center(token))
            <= max(ay2 - ay1, by2 - by1) * 0.45
        )
    )


def _normalize_text(text: str) -> str:
    return " ".join(normalize("NFKC", text).split())


def page_lines(page: PreparedPage) -> list[LayoutLine]:
    """Group detected words and text boxes into left-to-right visual rows."""
    recognized = page.recognized
    if recognized is None:
        return []
    if not recognized.tokens:
        return [
            LayoutLine(page.number, _normalize_text(text))
            for text in recognized.text.splitlines()
            if text.strip()
        ]

    rows: list[list[TextToken]] = []
    tokens = sorted(
        recognized.tokens, key=lambda token: (_vertical_center(token), token.bbox[0])
    )
    for token in tokens:
        if rows and _on_same_row(rows[-1][0], token):
            rows[-1].append(token)
        else:
            rows.append([token])

    lines = []
    for row in rows:
        spans = []
        words = []
        offset = 0
        for token in sorted(row, key=lambda token: token.bbox[0]):
            text = _normalize_text(token.text)
            if text:
                spans.append(_Span(token, offset, offset + len(text)))
                words.append(text)
                offset += len(text) + 1
        if words:
            lines.append(LayoutLine(page.number, " ".join(words), tuple(spans)))
    return lines
