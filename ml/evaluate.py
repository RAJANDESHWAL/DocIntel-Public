"""Evaluate classification, field extraction, and page timing against a manifest."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING
from unicodedata import normalize

if TYPE_CHECKING:
    from app.pipeline.context import DocContext, Stage

ROOT = Path(__file__).resolve().parents[1]
Value = str | Decimal | int | None
MONETARY = {
    "subtotal",
    "total",
    "tax",
    "cgst",
    "sgst",
    "igst",
    "utgst",
    "quantity",
    "unit_price",
    "amount",
    "tax_amount",
}
LINE_CELLS = ("description", "hsn_sac", "quantity", "unit_price", "amount")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """Source path, expected type, and labeled field values."""

    path: Path
    document_type: str
    fields: dict[str, Value]
    line_items: tuple[dict[str, Value], ...] | None


@dataclass(slots=True)
class Counts:
    """Exact-match counts for labeled field slots."""

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def compare(self, expected: Value, actual: Value) -> None:
        """Count wrong nonempty predictions as a false positive and false negative."""
        if expected == actual:
            self.true_positive += int(expected is not None)
        else:
            self.false_positive += int(actual is not None)
            self.false_negative += int(expected is not None)

    def merge(self, other: Counts) -> None:
        """Add counts for a collection of field slots."""
        self.true_positive += other.true_positive
        self.false_positive += other.false_positive
        self.false_negative += other.false_negative

    def report(self) -> dict[str, int | float]:
        """Compute precision, recall, and F1 from the accumulated counts."""
        tp = self.true_positive
        fp = self.false_positive
        fn = self.false_negative
        return {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "support": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        }


def _valid_values(fields: object) -> bool:
    return isinstance(fields, dict) and all(
        value is None or type(value) in (str, int, Decimal) for value in fields.values()
    )


def load_cases(manifest: Path) -> list[EvaluationCase]:
    """Load labeled files relative to the manifest and reject paths outside it."""
    records = json.loads(manifest.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain a nonempty list of examples")
    directory = manifest.resolve().parent
    cases = []
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise TypeError(f"Record {index} must be an object")
        filename, label, fields = (
            row.get("file"),
            row.get("document_type"),
            row.get("fields"),
        )
        items = row.get("line_items")
        if (
            not isinstance(filename, str)
            or label not in ("invoice", "receipt")
            or not _valid_values(fields)
        ):
            raise ValueError(
                f"Record {index} needs a file, document_type, and scalar fields"
            )
        if items is not None and (
            not isinstance(items, list) or not all(map(_valid_values, items))
        ):
            raise ValueError(f"Record {index} has invalid line item annotations")
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(
                f"Record {index} points to a missing or out-of-directory file"
            )
        cases.append(
            EvaluationCase(
                path, label, fields, tuple(items) if items is not None else None
            )
        )
    return cases


def canonical(name: str, value: Value) -> Value:
    """Normalize spelling, date presentation, and exact decimal representations."""
    from app.pipeline.extract.base import normalize_date
    from app.pipeline.extract.table import MONEY, decimal_amount

    if value is None:
        return None
    text = " ".join(normalize("NFKC", str(value)).split())
    if not text:
        return None
    if name in MONETARY or name.endswith("_rate"):
        number = text.removesuffix("%").strip() if name.endswith("_rate") else text
        if re.fullmatch(MONEY, number, re.IGNORECASE):
            return decimal_amount(number)
    if name.endswith("_date"):
        return normalize_date(text).casefold()
    return text.casefold()


def _score_fields(
    case: EvaluationCase, ctx: DocContext, counts: dict[str, Counts]
) -> None:
    for name, expected in case.fields.items():
        actual = ctx.fields.get(name)
        counts[name].compare(
            canonical(name, expected), canonical(name, actual.value if actual else None)
        )


def _score_rows(
    case: EvaluationCase, ctx: DocContext, counts: dict[str, Counts]
) -> None:
    if case.line_items is None:
        return
    for index in range(max(len(case.line_items), len(ctx.line_items))):
        expected = case.line_items[index] if index < len(case.line_items) else {}
        actual = ctx.line_items[index].fields if index < len(ctx.line_items) else {}
        for name in LINE_CELLS:
            entry = actual.get(name)
            counts[name].compare(
                canonical(name, expected.get(name)),
                canonical(name, entry.value if entry else None),
            )


def _sum(counts: Iterable[Counts]) -> Counts:
    result = Counts()
    for count in counts:
        result.merge(count)
    return result


def evaluate(
    cases: Sequence[EvaluationCase],
    stages: Sequence[Stage],
    *,
    observer: Stage | None = None,
) -> dict[str, object]:
    """Run the app's deterministic pipeline and score all labeled documents."""
    from app.pipeline.context import DocContext
    from app.pipeline.preprocess import DocumentInputError
    from app.pipeline.runner import run_pipeline

    if not cases:
        raise ValueError("At least one document is required for evaluation")
    fields: dict[str, Counts] = defaultdict(Counts)
    items: dict[str, Counts] = defaultdict(Counts)
    by_type: dict[str, dict[str, int]] = {}
    by_type_pages: dict[str, int] = defaultdict(int)
    errors = []
    correct = pages = 0
    elapsed = 0.0
    with TemporaryDirectory(prefix="docintel-eval-") as temporary:
        for index, case in enumerate(cases):
            ctx = DocContext(case.path, Path(temporary) / str(index))
            started = perf_counter()
            try:
                ctx = run_pipeline(ctx, stages)
            except (DocumentInputError, OSError) as exc:
                errors.append({"file": case.path.name, "error": str(exc)})
                ctx.document_type = None
                ctx.fields.clear()
                ctx.line_items.clear()
            else:
                elapsed += perf_counter() - started
                pages += len(ctx.pages)
                by_type_pages[case.document_type] += len(ctx.pages)
                if observer is not None:
                    observer.run(ctx)

            matched = ctx.document_type == case.document_type
            correct += int(matched)
            classification = by_type.setdefault(
                case.document_type, {"correct": 0, "documents": 0}
            )
            classification["correct"] += int(matched)
            classification["documents"] += 1
            _score_fields(case, ctx, fields)
            _score_rows(case, ctx, items)

    return {
        "documents": len(cases),
        "pages": pages,
        "classification": {
            "correct": correct,
            "accuracy": correct / len(cases),
            "by_type": by_type,
        },
        "fields": _sum(fields.values()).report(),
        "per_field": {name: value.report() for name, value in sorted(fields.items())},
        "line_item_cells": _sum(items.values()).report() if items else None,
        "timing": {
            "seconds": elapsed,
            "seconds_per_page": elapsed / pages if pages else None,
            "pages_by_type": dict(by_type_pages),
        },
        "errors": errors,
    }


def main() -> None:
    """Evaluate a labeled manifest and emit a machine-readable report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--ocr-profile", help="Override the configured OCR profile")
    parser.add_argument(
        "--classifier", type=Path, help="Trusted local joblib classifier"
    )
    parser.add_argument(
        "--output", type=Path, help="Save JSON here as well as printing it"
    )
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be nonnegative and limit must be positive")

    sys.path.insert(0, str(ROOT / "backend"))
    from app.core.config import Settings
    from app.pipeline.runner import build_pipeline

    try:
        cases = load_cases(args.manifest)
        stop = args.offset + args.limit if args.limit is not None else None
        config = Settings(classifier_model_path=args.classifier)
        if args.ocr_profile is not None:
            config = Settings(
                classifier_model_path=args.classifier, ocr_profile=args.ocr_profile
            )
        report = evaluate(
            cases[args.offset : stop],
            build_pipeline(config),
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Could not evaluate manifest: {exc}\n")
    report["classifier"] = (
        args.classifier.name if args.classifier else "built-in TF-IDF baseline"
    )
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
