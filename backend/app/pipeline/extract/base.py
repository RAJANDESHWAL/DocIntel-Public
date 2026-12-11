"""Shared rules and registration for document-specific extraction plugins."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from app.pipeline.context import DocContext, FieldValue, Scalar
from app.pipeline.extract.layout import LayoutLine, page_lines
from app.pipeline.extract.table import MONEY, NUMBER, decimal_amount, extract_items

DELIMITER = r"\s*[:#=]?\s*"
DATE = (
    r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}[\s/-]+[A-Za-z]{3,9}[\s,/-]+\d{2,4})"
)
ID_LABEL = r"(?:number\b|no\b\.?|id\b|ref(?:erence)?\b|#)"
IDENTIFIER = r"[A-Z0-9][A-Z0-9./_-]{0,39}(?=\s|$)"
GSTIN_LABEL = re.compile(
    r"\b(?:(?P<party>vendor|supplier|seller|customer|buyer|recipient|billing)\s+)?"
    r"GST(?:IN(?:/UIN)?|N|\s+(?:no\.?|number))\b" + DELIMITER,
    re.IGNORECASE,
)
GSTIN_VALUE = re.compile(r"(?P<value>[A-Z0-9]{8,20})(?![A-Z0-9])", re.IGNORECASE)
BUYER = r"(?:bill(?:ed|ing)?\s+to|buyer|customer|recipient|billing\s+name)"
SELLER = r"(?:vendor|seller|supplier|merchant|store\s+name|sold\s+by)"
METADATA = re.compile(
    r"\b(?:invoice|receipt|gstin|gstn|date|phone|tel|mobile|email|address|subtotal"
    r"|bill\s+to|customer|www\.|amount|hsn|thank\s+you)\b",
    re.IGNORECASE,
)
BUYER_SECTION = re.compile(r"^(?:" + BUYER + r"|ship\s+to)\b", re.IGNORECASE)
SELLER_SECTION = re.compile(r"^(?:" + SELLER + r")\b", re.IGNORECASE)
TOTAL_LABELS = (
    "grand\\s+total",
    "invoice\\s+total",
    "net\\s+(?:amount|payable)",
    "(?:total\\s+(?:amount\\s+)?|amount\\s+)(?:due|paid|payable)",
    "total(?:\\s+amount)?",
)
AMOUNTS = {
    "subtotal": (
        r"sub[\s-]*total(?:\s+amount)?",
        r"taxable\s+(?:value|amount)",
        r"total\s+before\s+tax",
    ),
    "cgst": (r"cgst",),
    "sgst": (r"sgst",),
    "igst": (r"igst",),
    "utgst": (r"utgst",),
    "tax": (r"total\s+(?:tax|gst|vat)", r"tax\s+total", r"gst", r"tax", r"vat"),
    "total": TOTAL_LABELS,
}
RATE = rf"(?P<rate>{NUMBER})\s*%"
RATE_PREFIX = rf"(?:\s*(?:at\s+|@\s*)?\(?\s*{RATE}\s*\)?)?"


class Extractor(Protocol):
    """Document type plugin returning normalized field candidates."""

    required_fields: tuple[str, ...]

    def extract(self, lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
        """Extract document fields from rendered page layout."""
        ...


class ExtractStage:
    """Dispatch by document type and extract positioned line items."""

    def __init__(self, extractors: Mapping[str, Extractor] | None = None) -> None:
        if extractors is None:
            from app.pipeline.extract.invoice import InvoiceExtractor
            from app.pipeline.extract.receipt import ReceiptExtractor

            extractors = {"invoice": InvoiceExtractor(), "receipt": ReceiptExtractor()}
        self.extractors = dict(extractors)

    def run(self, ctx: DocContext) -> DocContext:
        """Replace extraction results for the currently classified document."""
        lines = [line for page in ctx.pages for line in page_lines(page)]
        plugin = self.extractors.get(ctx.document_type or "")
        ctx.required_fields = plugin.required_fields if plugin else ()
        ctx.fields = plugin.extract(lines) if plugin else {}
        if any(name in ctx.fields for name in ("cgst", "sgst", "igst", "utgst")):
            ctx.required_fields = tuple(
                dict.fromkeys((*ctx.required_fields, "vendor_gstin"))
            )
        for name in ctx.required_fields:
            ctx.fields.setdefault(name, FieldValue())
        ctx.line_items = extract_items(lines) if plugin else []
        return ctx


def _lookup(
    lines: Sequence[LayoutLine],
    label: str,
    value_pattern: str,
    parse: Callable[[str], Scalar],
    score: str = "0.98",
) -> FieldValue | None:
    pattern = re.compile(
        rf"(?:^|\s)(?:{label})(?:(?<=\W)|(?!\w)){DELIMITER}(?P<value>{value_pattern})",
        re.IGNORECASE,
    )
    standalone = re.compile(rf"\s*(?:{label}){DELIMITER}$", re.IGNORECASE)
    value_only = re.compile(rf"(?P<value>{value_pattern})", re.IGNORECASE)
    found = []
    for index, line in enumerate(lines):
        match = pattern.search(line.text)
        if match:
            found.append(line.match_evidence(match, parse(match["value"]), score))
        elif index + 1 < len(lines) and standalone.fullmatch(line.text):
            following = lines[index + 1]
            match = (
                value_only.match(following.text)
                if following.page == line.page
                else None
            )
            if match:
                found.append(
                    following.match_evidence(match, parse(match["value"]), "0.88")
                )
    if not found:
        return None
    best = max(found, key=lambda field: field.confidence)
    if len({field.value for field in found}) > 1:
        return replace(best, confidence=min(best.confidence, Decimal("0.65")))
    return best


def normalize_date(text: str) -> str:
    """Normalize supported date forms while preserving unreadable values for review."""
    clean = re.sub(r"[\s,./-]+", "-", text)
    for pattern in (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d-%m-%y",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d-%b-%y",
        "%d-%B-%y",
    ):
        try:
            return datetime.strptime(clean, pattern).date().isoformat()
        except ValueError:
            continue
    return text


def identity_fields(
    lines: Sequence[LayoutLine],
    kind: str,
    number_labels: Sequence[str],
    date_labels: Sequence[str],
) -> dict[str, FieldValue]:
    """Find document number and date using type-specific ordered label patterns."""
    fields = {}
    for suffix, labels, pattern, parse in (
        ("number", number_labels, IDENTIFIER, str),
        ("date", date_labels, DATE + r"(?!\d)", normalize_date),
    ):
        for rank, label in enumerate(labels):
            value = _lookup(
                lines, label, pattern, parse, "0.98" if rank == 0 else "0.85"
            )
            if value and str(value.value).lower() not in {"no", "date", "number", "id"}:
                fields[f"{kind}_{suffix}"] = value
                break
    return fields


def _party_name(
    lines: Sequence[LayoutLine], label: str, score: str
) -> FieldValue | None:
    pattern = r"(?!(?:GSTIN|GSTN|TIN|PAN|Address|Phone|Email)\b)[^\d:\s][^:]*$"
    return _lookup(lines, label, pattern, str.strip, score)


def _looks_like_name(text: str) -> bool:
    return (
        sum(char.isalpha() for char in text) >= 3
        and not METADATA.search(text)
        and text.casefold() not in {"tax", "original", "duplicate", "copy"}
    )


def _put_best(fields: dict[str, FieldValue], name: str, value: FieldValue) -> None:
    current = fields.get(name)
    if current is None:
        fields[name] = value
    elif current.value != value.value:
        best = max((current, value), key=lambda field: field.confidence)
        fields[name] = replace(best, confidence=min(best.confidence, Decimal("0.65")))
    elif value.confidence > current.confidence:
        fields[name] = value


def party_fields(
    lines: Sequence[LayoutLine], include_customer: bool
) -> dict[str, FieldValue]:
    """Find party labels, GSTIN values, and the vendor heading above its GSTIN."""
    fields = {}
    vendor = _party_name(lines, SELLER, "0.96")
    if vendor:
        fields["vendor"] = vendor
    if include_customer:
        customer = _party_name(lines, BUYER, "0.95")
        if customer:
            fields["customer"] = customer

    in_buyer_section = False
    for index, line in enumerate(lines):
        if BUYER_SECTION.match(line.text):
            in_buyer_section = True
        elif SELLER_SECTION.match(line.text):
            in_buyer_section = False
        for label in GSTIN_LABEL.finditer(line.text):
            party = (label["party"] or "").lower()
            is_buyer = party in {"customer", "buyer", "recipient", "billing"} or (
                not party and in_buyer_section
            )
            evidence_line = line
            match = GSTIN_VALUE.match(line.text, label.end())
            score = "0.99"
            if not match and label.end() == len(line.text) and index + 1 < len(lines):
                following = lines[index + 1]
                if following.page == line.page:
                    match = GSTIN_VALUE.fullmatch(following.text)
                    evidence_line, score = following, "0.88"
            if not match:
                continue
            value = evidence_line.match_evidence(match, match["value"].upper(), score)
            if is_buyer:
                if include_customer:
                    _put_best(fields, "customer_gstin", value)
            else:
                _put_best(fields, "vendor_gstin", value)
                if "vendor" not in fields and index:
                    previous = lines[index - 1]
                    if previous.page == line.page and _looks_like_name(previous.text):
                        fields["vendor"] = previous.evidence(previous.text, "0.91")

    if "vendor" not in fields and lines:
        first_page = lines[0].page
        for line in lines[:5]:
            if line.page == first_page and _looks_like_name(line.text):
                fields["vendor"] = line.evidence(line.text, "0.72")
                break
    return fields


def _amounts_for_label(
    lines: Sequence[LayoutLine], label: str
) -> tuple[FieldValue, FieldValue | None] | None:
    pattern = re.compile(
        rf"^(?:{label})\b{RATE_PREFIX}{DELIMITER}(?P<value>{MONEY})"
        r"(?:\s*(?:CR|DR))?$",
        re.IGNORECASE,
    )
    amount = _lookup(lines, label, MONEY + r"$", decimal_amount)
    candidates = []
    if amount:
        candidates.append((amount, None))
    for line in lines:
        match = pattern.match(line.text)
        if match:
            amount = line.match_evidence(match, decimal_amount(match["value"]), "0.98")
            rate = (
                line.evidence(
                    decimal_amount(match["rate"]), "0.98", *match.span("rate")
                )
                if match["rate"] is not None
                else None
            )
            candidates.append((amount, rate))
    if not candidates:
        return None
    best, rate = max(
        candidates, key=lambda pair: (pair[0].confidence, pair[1] is not None)
    )
    if len({candidate.value for candidate, _ in candidates}) > 1:
        best = replace(best, confidence=min(best.confidence, Decimal("0.65")))
    return best, rate


def amount_fields(lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
    """Extract subtotal, tax components and rates, and the payable total."""
    fields = {}
    for key, labels in AMOUNTS.items():
        for label in labels:
            found = _amounts_for_label(lines, label)
            if found:
                amount, rate = found
                fields[key] = amount
                if rate and key in {"tax", "cgst", "sgst", "igst", "utgst"}:
                    fields[f"{key}_rate"] = rate
                break

    components = [
        fields[name] for name in ("cgst", "sgst", "igst", "utgst") if name in fields
    ]
    if "tax" not in fields and components:
        values = [
            field.value for field in components if isinstance(field.value, Decimal)
        ]
        pages = {field.page for field in components}
        boxes = [field.bbox for field in components if field.bbox is not None]
        box = (
            (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            )
            if len(pages) == 1 and len(boxes) == len(components)
            else None
        )
        fields["tax"] = FieldValue(
            sum(values, Decimal(0)),
            min(field.confidence for field in components) * Decimal("0.95"),
            box,
            next(iter(pages)) if len(pages) == 1 else None,
        )
    return fields
