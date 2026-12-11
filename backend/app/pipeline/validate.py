"""Exact arithmetic and review decisions for invoices and receipts."""

import re
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from app.core.config import get_settings
from app.pipeline.context import DocContext, ValidationCheck

PAISA = Decimal("0.01")
HUNDRED = Decimal(100)
MAX_AMOUNT = Decimal(10000000000000000)
GST_COMPONENTS = ("cgst", "sgst", "igst", "utgst")
GST_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_PATTERN = re.compile(r"(?!00)[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[A-Z0-9]")


def valid_gstin_format(value: str) -> bool:
    """Check the shape of a standard PAN-based taxpayer GSTIN."""
    return GSTIN_PATTERN.fullmatch(value.strip().upper()) is not None


def valid_gstin_checksum(value: str) -> bool:
    """Check a PAN-based GSTIN using its base-36 checksum digit."""
    value = value.strip().upper()
    if not valid_gstin_format(value):
        return False
    total = 0
    for index, character in enumerate(reversed(value[:-1])):
        product = GST_ALPHABET.index(character) * (2 if index % 2 == 0 else 1)
        quotient, remainder = divmod(product, 36)
        total += quotient + remainder
    return value[-1] == GST_ALPHABET[(-total) % 36]


def _check(
    code: str, passed: bool, success: str, failure: str, *fields: str
) -> ValidationCheck:
    return ValidationCheck(code, passed, success if passed else failure, fields)


def _amount(ctx: DocContext, field: str) -> Decimal | None:
    entry = ctx.fields.get(field)
    if entry is not None and isinstance(entry.value, Decimal):
        value = entry.value
        if value.is_finite() and abs(value) < MAX_AMOUNT:
            return value
    return None


def _rupees(value: Decimal) -> Decimal:
    return value.quantize(PAISA, rounding=ROUND_HALF_UP)


def _matches_tax(base: Decimal, actual: Decimal, rate: Decimal) -> bool:
    return (
        Decimal(0) <= rate <= HUNDRED
        and abs(_rupees(base * rate / HUNDRED) - actual) <= PAISA
    )


def _date_check(ctx: DocContext, field: str, as_of: date) -> ValidationCheck:
    value = ctx.fields.get(field)
    parsed = None
    if value is not None and isinstance(value.value, str):
        try:
            parsed = date.fromisoformat(value.value)
        except ValueError:
            pass
    return _check(
        field,
        parsed is not None and date(1990, 1, 1) <= parsed <= as_of + timedelta(days=1),
        "Document date is plausible.",
        "Read a valid document date from 1990 through tomorrow.",
        field,
    )


def _gstin_checks(ctx: DocContext, gst_present: bool) -> list[ValidationCheck]:
    checks = []
    for field in ("vendor_gstin", "customer_gstin"):
        entry = ctx.fields.get(field)
        value = entry.value if entry else None
        if value is None and (field != "vendor_gstin" or not gst_present):
            continue
        formatted = isinstance(value, str) and valid_gstin_format(value)
        checks.append(
            _check(
                f"{field}_format",
                formatted,
                "GSTIN format is valid.",
                "Check the 15-character GSTIN against the document.",
                field,
            )
        )
        if formatted and isinstance(value, str):
            checks.append(
                _check(
                    f"{field}_checksum",
                    valid_gstin_checksum(value),
                    "GSTIN checksum matches.",
                    "GSTIN checksum mismatch. Check the identifier against the document.",
                    field,
                )
            )
    return checks


def _line_items_check(
    ctx: DocContext, subtotal: Decimal | None
) -> ValidationCheck | None:
    if not ctx.line_items and subtotal is None and ctx.document_type != "invoice":
        return None
    values = [item.amount("amount") for item in ctx.line_items]
    amounts = [
        value
        for value in values
        if value is not None and value.is_finite() and abs(value) < MAX_AMOUNT
    ]
    passed = (
        subtotal is not None
        and bool(amounts)
        and len(amounts) == len(values)
        and sum(amounts, Decimal(0)) == subtotal
    )
    return _check(
        "line_items_subtotal",
        passed,
        "Line amounts add up to the subtotal.",
        "Line amounts or subtotal are missing or do not add up.",
        "subtotal",
    )


def _row_taxes(ctx: DocContext, actual: Decimal) -> bool:
    if not ctx.line_items:
        return False
    expected = Decimal(0)
    for item in ctx.line_items:
        amount = item.amount("amount")
        rate = item.amount("tax_rate")
        if (
            amount is None
            or rate is None
            or not amount.is_finite()
            or not rate.is_finite()
            or abs(amount) >= MAX_AMOUNT
            or not Decimal(0) <= rate <= HUNDRED
        ):
            return False
        computed = _rupees(amount * rate / HUNDRED)
        printed = item.amount("tax_amount")
        if printed is not None and (
            not printed.is_finite() or abs(printed - computed) > PAISA
        ):
            return False
        expected += computed
    return abs(expected - actual) <= PAISA


def _tax_checks(
    ctx: DocContext, subtotal: Decimal | None, tax: Decimal | None
) -> list[ValidationCheck]:
    components = {
        name: _amount(ctx, name) for name in GST_COMPONENTS if name in ctx.fields
    }
    checks = []
    if components:
        values = [value for value in components.values() if value is not None]
        split = set(components) - {"igst"}
        valid_split = (
            not ("igst" in components and split) and not {"sgst", "utgst"} <= split
        )
        if split:
            valid_split &= "cgst" in split and bool({"sgst", "utgst"} & split)
        checks.append(
            _check(
                "gst_breakdown",
                valid_split
                and len(values) == len(components)
                and tax is not None
                and sum(values) == tax,
                "GST components reconcile with total tax.",
                "Check the GST split and confirm that its components add up to total tax.",
                *components,
                "tax",
            )
        )

    rate_fields = [
        f"{name}_rate" for name in components if f"{name}_rate" in ctx.fields
    ]
    total_rate = _amount(ctx, "tax_rate")
    if not components and tax in (None, Decimal(0)) and total_rate is None:
        return checks

    component_rates_valid = subtotal is not None
    if subtotal is not None:
        for name, amount in components.items():
            rate = _amount(ctx, f"{name}_rate")
            if amount == Decimal(0) and rate is None:
                continue
            component_rates_valid &= (
                amount is not None
                and rate is not None
                and _matches_tax(subtotal, amount, rate)
            )

    if tax is None or subtotal is None:
        passed = False
    elif rate_fields:
        passed = component_rates_valid and (
            total_rate is None or _matches_tax(subtotal, tax, total_rate)
        )
    elif total_rate is not None:
        passed = _matches_tax(subtotal, tax, total_rate)
    elif components and all(value == Decimal(0) for value in components.values()):
        passed = tax == Decimal(0)
    else:
        passed = _row_taxes(ctx, tax)

    checks.append(
        _check(
            "tax_rate",
            passed,
            "Tax matches the displayed rate within one paisa.",
            "Tax differs from the displayed rate or the rate or taxable value is missing.",
            "subtotal",
            "tax",
            *components,
            *rate_fields,
            *("tax_rate",) if total_rate is not None else (),
        )
    )
    return checks


class ValidateStage:
    """Run validation and flag low-confidence or inconsistent fields for review."""

    def __init__(
        self, threshold: Decimal | None = None, as_of: date | None = None
    ) -> None:
        self.threshold = (
            get_settings().review_confidence_threshold
            if threshold is None
            else threshold
        )
        if not Decimal(0) <= self.threshold <= Decimal(1):
            raise ValueError("Review confidence threshold must be between 0 and 1")
        self.as_of = as_of

    def run(self, ctx: DocContext) -> DocContext:
        """Replace validation and review decisions using the current field values."""
        identified = (
            ctx.document_type is not None
            and ctx.classification_confidence >= self.threshold
        )
        checks = [
            _check(
                "document_type",
                identified,
                "Document type identified.",
                "Confirm whether this is an invoice or a receipt.",
            )
        ]
        ctx.review_fields = {
            name
            for name, entry in ctx.fields.items()
            if entry.value is None or entry.confidence < self.threshold
        }
        missing = [
            name
            for name in ctx.required_fields
            if name not in ctx.fields
            or ctx.fields[name].value is None
            or ctx.fields[name].value == ""
        ]
        checks.append(
            _check(
                "required_fields",
                not missing,
                "Required fields are present.",
                "Missing required fields: " + ", ".join(missing),
                *missing,
            )
        )
        if ctx.document_type in {"invoice", "receipt"}:
            checks.append(
                _date_check(
                    ctx, f"{ctx.document_type}_date", self.as_of or date.today()
                )
            )

        invalid_numbers = [
            name
            for name, value in ctx.fields.items()
            if isinstance(value.value, Decimal) and _amount(ctx, name) is None
        ]
        if invalid_numbers:
            checks.append(
                ValidationCheck(
                    "amount_range",
                    False,
                    "Check amounts outside the supported range.",
                    tuple(invalid_numbers),
                )
            )
        subtotal, tax, total = (
            _amount(ctx, name) for name in ("subtotal", "tax", "total")
        )
        line_check = _line_items_check(ctx, subtotal)
        if line_check is not None:
            checks.append(line_check)
        checks.extend(
            _gstin_checks(ctx, any(name in ctx.fields for name in GST_COMPONENTS))
        )
        checks.extend(_tax_checks(ctx, subtotal, tax))

        tax_known = "tax" not in ctx.fields or tax is not None
        if (
            ctx.document_type == "invoice"
            or "subtotal" in ctx.fields
            or "tax" in ctx.fields
        ):
            checks.append(
                _check(
                    "total_arithmetic",
                    subtotal is not None
                    and total is not None
                    and tax_known
                    and subtotal + (tax if tax is not None else Decimal(0)) == total,
                    "Subtotal plus tax equals the total.",
                    "Check whether subtotal plus tax equals the total.",
                    "subtotal",
                    "tax",
                    "total",
                )
            )

        ctx.validation_results = checks
        for result in checks:
            if not result.passed:
                ctx.review_fields.update(result.fields)
        ctx.needs_review = (
            bool(ctx.review_fields)
            or any(not check.passed for check in checks)
            or any(
                item.confidence < self.threshold
                or any(
                    entry.confidence < self.threshold for entry in item.fields.values()
                )
                for item in ctx.line_items
            )
        )
        return ctx
