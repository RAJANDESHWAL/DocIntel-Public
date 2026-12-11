"""Compare SROIE extraction on PaddleOCR and dataset reference transcripts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ml.evaluate import EvaluationCase, canonical, evaluate, load_cases

if TYPE_CHECKING:
    from app.pipeline.context import DocContext, PageText

ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class FieldComparison:
    """Exact matches with classification, OCR, and layout kept separate."""

    labeled: int = 0
    pipeline_matches: int = 0
    paddle_known_type_matches: int = 0
    reference_known_type_matches: int = 0
    recovered_with_known_type: int = 0
    recovered_with_reference_ocr: int = 0
    unresolved_with_reference_ocr: int = 0

    def compare(self, pipeline: bool, paddle: bool, reference: bool) -> None:
        """Assign each pipeline miss to the first substitution that recovers it."""
        self.labeled += 1
        self.pipeline_matches += int(pipeline)
        self.paddle_known_type_matches += int(paddle)
        self.reference_known_type_matches += int(reference)
        if not pipeline:
            if paddle:
                self.recovered_with_known_type += 1
            elif reference:
                self.recovered_with_reference_ocr += 1
            else:
                self.unresolved_with_reference_ocr += 1


def reference_page(record: dict) -> PageText:
    """Convert SROIE text boxes in source pixels to normalized page evidence."""
    from app.pipeline.context import PageText, TextToken, normalize_bbox

    words, boxes = record["words"], record["bboxes"]
    width, height = record["image_size"]["width"], record["image_size"]["height"]
    if width <= 0 or height <= 0 or not words or len(words) != len(boxes):
        raise ValueError("SROIE reference OCR requires aligned words and pixel boxes")
    tokens = tuple(
        TextToken(word, 1.0, normalize_bbox(tuple(box), width, height))
        for word, box in zip(words, boxes, strict=True)
        if word.strip()
    )
    return PageText(
        "\n".join(token.text for token in tokens), tokens, "sroie_reference"
    )


class CompareOCR:
    """Collect paired extraction results without altering the production output."""

    def __init__(
        self,
        cases: list[EvaluationCase],
        references: dict[str, PageText],
    ) -> None:
        from app.pipeline.extract.base import ExtractStage

        self.cases = {case.path: case for case in cases}
        self.references = references
        self.extractor = ExtractStage()
        self.fields: dict[str, FieldComparison] = defaultdict(FieldComparison)
        self.completed = 0

    def run(self, ctx: DocContext) -> DocContext:
        """Measure extraction with the known type, then with reference text and boxes."""
        case = self.cases[ctx.source_path]
        (page,) = ctx.pages
        paddle = self.extractor.run(replace(ctx, document_type=case.document_type))
        reference = self.extractor.run(
            replace(
                ctx,
                document_type=case.document_type,
                pages=[replace(page, recognized=self.references[case.path.name])],
            )
        )
        for name, label in case.fields.items():
            target = canonical(name, label)
            if target is None:
                continue
            matches = [
                name in result.fields
                and canonical(name, result.fields[name].value) == target
                for result in (ctx, paddle, reference)
            ]
            self.fields[name].compare(*matches)
        self.completed += 1
        if self.completed % 4 == 0:
            print(
                f"Compared OCR on {self.completed}/{len(self.cases)} receipts",
                file=sys.stderr,
                flush=True,
            )
        return ctx


def main() -> None:
    """Benchmark the unchanged pipeline and report paired OCR diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "backend"))
    from app.core.config import Settings
    from app.pipeline.runner import build_pipeline

    try:
        cases = load_cases(args.manifest)
        records = json.loads(args.manifest.read_text(encoding="utf-8"))
        references = {
            Path(record["file"]).name: reference_page(record["reference_ocr"])
            for record in records
        }
        if any(case.document_type != "receipt" for case in cases):
            raise ValueError("Use a SROIE receipt manifest")
        comparison = CompareOCR(cases, references)
        report = evaluate(
            cases,
            build_pipeline(
                Settings(ocr_profile="baseline", classifier_model_path=None)
            ),
            observer=comparison,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Unable to compare OCR: {exc}\n")

    report["diagnostic_documents"] = comparison.completed
    by_field = {
        name: asdict(counts) for name, counts in sorted(comparison.fields.items())
    }
    report["ocr_comparison"] = by_field
    report["ocr_comparison_total"] = {
        key: sum(counts[key] for counts in by_field.values())
        for key in asdict(FieldComparison())
    }
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
