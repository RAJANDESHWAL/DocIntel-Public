"""Generate exact JSON and spreadsheet export files."""

import csv
import json
import re
from collections.abc import Sequence
from io import BytesIO, StringIO
from typing import Literal
from unicodedata import normalize

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.worksheet.worksheet import Worksheet

from app.api.schemas import DocumentDetail

SUMMARY = ("document_id", "filename", "document_type", "created_at", "duplicate_of_id")
ITEMS = (
    "document_id",
    "position",
    "description",
    "hsn_sac",
    "quantity",
    "unit_price",
    "amount",
    "tax_rate",
    "tax_amount",
)
CHECKS = ("document_id", "code", "passed", "message")


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _csv_value(data: object) -> object:
    if isinstance(data, str) and re.fullmatch(r"-[0-9]+(?:\.[0-9]+)?", data):
        return data
    if isinstance(data, str) and normalize("NFKC", data).lstrip(
        "\ufeff \t\r\n"
    ).startswith(("=", "+", "-", "@")):
        return "'" + data
    return data


def _summary(doc: DocumentDetail) -> list[str | None]:
    return [
        str(doc.id),
        doc.original_filename,
        doc.document_type,
        doc.created_at.isoformat(),
        str(doc.duplicate_of_id) if doc.duplicate_of_id else None,
    ]


def _write_cells(sheet: Worksheet, values: Sequence[object]) -> None:
    sheet.append(
        [
            ILLEGAL_CHARACTERS_RE.sub("\ufffd", item) if isinstance(item, str) else item
            for item in values
        ]
    )
    for cell in sheet[sheet.max_row]:
        if isinstance(cell.value, str):
            cell.data_type = "s"


def create_export(
    documents: Sequence[DocumentDetail],
    fmt: Literal["json", "csv", "xlsx"],
) -> tuple[bytes, str]:
    """Return the payload and media type for the selected approved documents."""
    if fmt == "json":
        return _json(
            [doc.model_dump(mode="json") for doc in documents]
        ).encode(), "application/json"

    field_names = sorted({field.name for doc in documents for field in doc.fields})
    if fmt == "csv":
        buffer = StringIO(newline="")
        output = csv.writer(buffer)
        output.writerow([*SUMMARY, *field_names, "line_items", "validation_results"])
        for doc in documents:
            fields = {field.name: field.value for field in doc.fields}
            output.writerow(
                [
                    *map(_csv_value, _summary(doc)),
                    *(_csv_value(fields.get(name)) for name in field_names),
                    _json([row.model_dump(mode="json") for row in doc.line_items]),
                    _json(
                        [
                            check.model_dump(mode="json")
                            for check in doc.validation_results
                        ]
                    ),
                ]
            )
        return buffer.getvalue().encode("utf-8-sig"), "text/csv"

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Documents"
    items = workbook.create_sheet("Line items")
    checks = workbook.create_sheet("Validation")
    _write_cells(summary, (*SUMMARY, *field_names))
    _write_cells(items, ITEMS)
    _write_cells(checks, CHECKS)
    for doc in documents:
        fields = {field.name: field.value for field in doc.fields}
        _write_cells(
            summary, [*_summary(doc), *(fields.get(name) for name in field_names)]
        )
        for row in doc.line_items:
            values = row.model_dump(mode="json")
            _write_cells(items, [str(doc.id), *(values[name] for name in ITEMS[1:])])
        for check in doc.validation_results:
            _write_cells(checks, [str(doc.id), check.code, check.passed, check.message])
    for sheet in workbook:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    buffer = BytesIO()
    workbook.save(buffer)
    return (
        buffer.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
