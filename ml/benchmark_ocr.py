"""Measure page OCR quality and exact numeric tokens on annotated receipt images."""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unicodedata import normalize

from rapidfuzz.distance import LCSseq, Levenshtein

from ml.evaluate import load_cases
from ml.sroie_diagnostic import reference_page

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")


def normalized_text(value: str) -> str:
    """Normalize width, case, and whitespace while keeping digits and punctuation."""
    return " ".join(normalize("NFKC", value).casefold().split())


@dataclass
class OCRCounts:
    """Aggregate edit errors and ordered exact numeric-token matches."""

    characters: int = 0
    character_errors: int = 0
    words: int = 0
    word_errors: int = 0
    numeric_reference: int = 0
    numeric_predicted: int = 0
    numeric_matches: int = 0
    exact_matches: int = 0
    samples: int = 0

    def add(self, expected: str, actual: str) -> None:
        """Compare an OCR result with its reference transcription."""
        expected, actual = normalized_text(expected), normalized_text(actual)
        expected_words, actual_words = expected.split(), actual.split()
        expected_numbers, actual_numbers = (
            NUMBERS.findall(expected),
            NUMBERS.findall(actual),
        )
        self.characters += len(expected)
        self.character_errors += Levenshtein.distance(expected, actual)
        self.words += len(expected_words)
        self.word_errors += Levenshtein.distance(expected_words, actual_words)
        self.numeric_reference += len(expected_numbers)
        self.numeric_predicted += len(actual_numbers)
        self.numeric_matches += LCSseq.similarity(expected_numbers, actual_numbers)
        self.exact_matches += int(expected == actual)
        self.samples += 1

    def report(self) -> dict[str, float | int | None]:
        """Return error rates and numeric precision and recall."""
        return {
            **asdict(self),
            "cer": self.character_errors / self.characters if self.characters else None,
            "wer": self.word_errors / self.words if self.words else None,
            "numeric_recall": self.numeric_matches / self.numeric_reference
            if self.numeric_reference
            else None,
            "numeric_precision": self.numeric_matches / self.numeric_predicted
            if self.numeric_predicted
            else None,
        }


def pick_records(manifest: Path, offset: int, limit: int | None) -> list:
    """Read aligned dataset cases and annotation records."""
    cases = load_cases(manifest)
    records = json.loads(manifest.read_text(encoding="utf-8"))
    pairs = list(zip(cases, records, strict=True))[
        offset : offset + limit if limit else None
    ]
    if not pairs or any("reference_ocr" not in record for _, record in pairs):
        raise ValueError("Select a nonempty SROIE manifest with reference OCR")
    return pairs


def main() -> None:
    """Benchmark one OCR profile, optionally reusing its cached OCR output."""
    sys.path.insert(0, str(ROOT / "backend"))
    from app.pipeline.ocr_profiles import PROFILES, build_ocr_stages

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="baseline")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ocr-cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be nonnegative and limit must be positive")

    from app.pipeline.context import DocContext, PageText, PreparedPage, TextToken
    from app.pipeline.extract.layout import page_lines

    preprocess, ocr = build_ocr_stages(args.profile)
    pairs = pick_records(args.manifest, args.offset, args.limit)
    totals = OCRCounts()
    elapsed = 0.0
    fresh_pages = 0
    with TemporaryDirectory(prefix="docintel-page-ocr-") as tmp:
        for index, (case, record) in enumerate(pairs, start=1):
            cached = (
                args.ocr_cache / f"{case.path.stem}.json" if args.ocr_cache else None
            )
            if cached is not None and cached.exists():
                raw = json.loads(cached.read_text(encoding="utf-8"))
                recognized = PageText(
                    raw["text"],
                    tuple(
                        TextToken(
                            token["text"], token["confidence"], tuple(token["bbox"])
                        )
                        for token in raw["tokens"]
                    ),
                    raw["source"],
                )
                page = PreparedPage(1, case.path, 1, 1, recognized=recognized)
            else:
                start = perf_counter()
                ctx = ocr.run(
                    preprocess.run(DocContext(case.path, Path(tmp) / str(index)))
                )
                (page,) = ctx.pages
                elapsed += perf_counter() - start
                fresh_pages += 1
                if cached:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    temp = cached.with_suffix(".tmp")
                    temp.write_text(
                        json.dumps(asdict(page.recognized), ensure_ascii=False),
                        encoding="utf-8",
                    )
                    temp.replace(cached)
            reference = PreparedPage(
                1, case.path, 1, 1, recognized=reference_page(record["reference_ocr"])
            )
            totals.add(
                " ".join(line.text for line in page_lines(reference)),
                " ".join(line.text for line in page_lines(page)),
            )
            print(
                f"{args.profile} OCR {index}/{len(pairs)}", file=sys.stderr, flush=True
            )

    report = {
        "profile": args.profile,
        "pages": len(pairs),
        "offset": args.offset,
        "fresh_pages": fresh_pages,
        "seconds_per_fresh_page": elapsed / fresh_pages if fresh_pages else None,
        **totals.report(),
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
