"""Compare regex and transformer receipt extraction on the same OCR outputs."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ml.evaluate import Counts, canonical, load_cases

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run a paired comparison and save aggregate exact-match metrics."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--model", type=Path, default=ROOT / "ml/artifacts/receipt-transformer"
    )
    parser.add_argument("--ocr-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)

    sys.path.insert(0, str(ROOT / "backend"))
    from app.pipeline.classify import ClassifyStage
    from app.pipeline.context import DocContext, PageText, PreparedPage, TextToken
    from app.pipeline.extract.base import ExtractStage
    from app.pipeline.extract.layout import page_lines
    from app.pipeline.extract.receipt import ReceiptExtractor
    from app.pipeline.extract.receipt_transformer import ReceiptTransformer
    from app.pipeline.ocr import OCRStage
    from app.pipeline.preprocess import PreprocessStage

    model = ReceiptTransformer(args.model)
    hybrid = ExtractStage()
    hybrid.extractors["receipt"] = ReceiptExtractor(model)
    baseline = ExtractStage()
    classifier, preprocess, ocr = ClassifyStage(), PreprocessStage(), OCRStage()
    cases = load_cases(args.manifest)
    scores: dict[str, dict[str, Counts]] = {
        key: defaultdict(Counts)
        for key in ("regex", "hybrid", "transformer_known_receipt")
    }
    args.ocr_cache.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="docintel-transformer-benchmark-") as tmp:
        for index, case in enumerate(cases):
            cached = args.ocr_cache / f"{case.path.stem}.json"
            ctx = DocContext(case.path, Path(tmp) / str(index))
            if cached.is_file():
                raw = json.loads(cached.read_text(encoding="utf-8"))
                tokens = tuple(
                    TextToken(token["text"], token["confidence"], tuple(token["bbox"]))
                    for token in raw["tokens"]
                )
                ctx.pages = [
                    PreparedPage(
                        1,
                        case.path,
                        1,
                        1,
                        recognized=PageText(
                            raw["text"],
                            tokens,
                            raw["source"],
                        ),
                    )
                ]
            else:
                from dataclasses import asdict

                ocr.run(preprocess.run(ctx))
                if len(ctx.pages) != 1:
                    raise ValueError("Use a single-page receipt benchmark")
                cached.write_text(
                    json.dumps(asdict(ctx.pages[0].recognized)), encoding="utf-8"
                )
            classifier.run(ctx)
            baseline.run(ctx)
            regex_fields = ctx.fields
            hybrid.run(ctx)
            result_sets = {
                "regex": regex_fields,
                "hybrid": ctx.fields,
                "transformer_known_receipt": model.extract(page_lines(ctx.pages[0])),
            }
            for version, predictions in result_sets.items():
                for name, expected in case.fields.items():
                    predicted = predictions.get(name)
                    scores[version][name].compare(
                        canonical(name, expected),
                        canonical(name, predicted.value if predicted else None),
                    )

    report = {"documents": len(cases), "versions": {}}
    for version, fields in scores.items():
        totals = Counts()
        for counts in fields.values():
            totals.merge(counts)
        report["versions"][version] = {
            "overall": totals.report(),
            "per_field": {key: value.report() for key, value in sorted(fields.items())},
        }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
