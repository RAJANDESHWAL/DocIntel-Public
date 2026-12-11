"""Train the local invoice/receipt classifier from labeled text or a sample manifest."""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

ROOT = Path(__file__).resolve().parents[1]


def read_text_examples(path: Path) -> Iterator[tuple[str, str]]:
    """Read JSONL records with text and document_type keys."""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                text, label = entry["text"], entry["document_type"]
                if not isinstance(text, str) or label not in ("invoice", "receipt"):
                    raise ValueError("expected text and an invoice/receipt label")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid labeled text record"
                ) from exc
            yield text, label


def read_manifest_examples(path: Path) -> Iterator[tuple[str, str]]:
    """Run the normal preprocessing and OCR stages for a labeled sample manifest."""
    from app.pipeline.context import DocContext
    from app.pipeline.ocr import OCRStage
    from app.pipeline.preprocess import PreprocessStage

    entries = json.loads(path.read_text(encoding="utf-8"))
    preprocess, ocr = PreprocessStage(), OCRStage()
    base = path.resolve().parent
    with TemporaryDirectory(prefix="docintel-training-") as tmp:
        for index, entry in enumerate(entries):
            label = entry["document_type"]
            source = (base / entry["file"]).resolve()
            if not source.is_relative_to(base) or label not in ("invoice", "receipt"):
                raise ValueError(f"Invalid sample record at index {index}")
            ctx = DocContext(source, Path(tmp) / str(index))
            yield ocr.run(preprocess.run(ctx)).text, label


def main() -> None:
    """Train a model and write its local joblib artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--texts", type=Path, action="append", default=[], help="Labeled JSONL"
    )
    parser.add_argument(
        "--manifest", type=Path, action="append", default=[], help="Sample manifest"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "ml" / "artifacts" / "classifier.joblib"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "backend"))
    from app.pipeline.classify import SEED_EXAMPLES, train_classifier

    examples = [
        (text, label) for label, texts in SEED_EXAMPLES.items() for text in texts
    ]
    for path in args.texts:
        examples.extend(read_text_examples(path))
    for path in args.manifest:
        examples.extend(read_manifest_examples(path))
    model = train_classifier(examples)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output, compress=3)
    print(
        f"Trained on {sum(bool(text.strip()) for text, _ in examples)} records: {args.output}"
    )


if __name__ == "__main__":
    main()
