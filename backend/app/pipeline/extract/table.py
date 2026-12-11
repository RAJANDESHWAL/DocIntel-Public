"""Find and parse line-item tables using their observed column headers."""

import re
from collections.abc import Sequence
from decimal import Decimal

from app.pipeline.context import ExtractedLineItem
from app.pipeline.extract.layout import LayoutLine

NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
MONEY = rf"(?:(?:₹|INR\b|RS\.?(?![A-Za-z])|[$€£])\s*)?{NUMBER}"
STOP = re.compile(
    r"^(?:sub[\s-]*total|taxable\s+(?:value|amount)|(?:c|s|i|u)gst\b|(?:total\s+)?(?:gst|tax|vat)\b"
    r"|(?:grand\s+)?total\b|(?:amount|balance)\s+(?:due|paid|payable)\b|round[\s-]*off\b)",
    re.IGNORECASE,
)

HEADERS = re.compile(
    r"\b(?:(?P<description>item\s+description|description|particulars?|products?|items?|service)"
    r"|(?P<hsn_sac>hsn(?:\s*/\s*sac)?|sac)"
    r"|(?P<quantity>qty|quantity|units)"
    r"|(?P<tax_rate>(?:gst|tax)\s*(?:rate|%))"
    r"|(?P<tax_amount>(?:gst|tax)\s+amount)"
    r"|(?P<unit_price>unit\s+(?:price|rate)|price|rate)"
    r"|(?P<amount>net\s+amount|line\s+total|amount|total))(?=\s|:|$)",
    re.IGNORECASE,
)
CELLS = {
    "description": r".+?",
    "hsn_sac": r"(?:\d{4,8}|-)",
    "quantity": NUMBER,
    "tax_rate": rf"{NUMBER}\s*%?",
    "tax_amount": MONEY,
    "unit_price": MONEY,
    "amount": MONEY,
}


def decimal_amount(text: str) -> Decimal:
    """Parse a previously matched number or currency amount exactly."""
    value = re.search(NUMBER, text)
    if value is None:
        raise ValueError("No decimal amount in label value")
    return Decimal(value.group().replace(",", ""))


def _row_pattern(text: str) -> re.Pattern[str] | None:
    columns = tuple(dict.fromkeys(match.lastgroup for match in HEADERS.finditer(text)))
    if not columns or columns[0] != "description" or "amount" not in columns:
        return None
    return re.compile(
        r"\s+".join(f"(?P<{name}>{CELLS[name]})" for name in columns if name),
        re.IGNORECASE,
    )


def _item(line: LayoutLine, match: re.Match[str]) -> ExtractedLineItem:
    fields = {}
    for name, text in match.groupdict().items():
        if name == "hsn_sac" and text == "-":
            continue
        value = text if name in {"description", "hsn_sac"} else decimal_amount(text)
        fields[name] = line.evidence(value, "0.92", *match.span(name))
    evidence = line.evidence(line.text, "0.92")
    return ExtractedLineItem(fields, evidence.confidence, evidence.bbox, line.page)


def extract_items(lines: Sequence[LayoutLine]) -> list[ExtractedLineItem]:
    """Extract positioned rows following a recognized line-item table header."""
    items = []
    pattern = None
    for line in lines:
        if STOP.match(line.text):
            pattern = None
            continue
        # Test an active table row before looking for headers: descriptions can
        # contain words such as "product", "rate", or "total".
        match = pattern.fullmatch(line.text) if pattern else None
        if match:
            items.append(_item(line, match))
            continue
        header = _row_pattern(line.text)
        if header:
            pattern = header
    return items
