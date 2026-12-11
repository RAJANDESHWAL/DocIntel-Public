"""Compare OCR choices on invoice fields using the same DocIntel extractor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from ml.benchmark_detected_trocr import reread_tokens
from ml.evaluate import evaluate, load_cases
from ml.trocr_receipts import BASE_MODEL, _load_model

if TYPE_CHECKING:
    from app.pipeline.context import DocContext

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("auto", "baseline", "color", "trocr")


class TrOCRStage:
    """Re-read PaddleOCR regions from the rendered page with pretrained TrOCR."""

    def __init__(self) -> None:
        import torch

        torch.set_num_threads(3)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor, self.model = _load_model(BASE_MODEL, self.device)

    def run(self, ctx: DocContext) -> DocContext:
        """Replace recognized text on scan pages and preserve native PDF text."""
        from app.pipeline.context import PageText

        for page in ctx.pages:
            recognized = page.recognized
            if recognized is None or recognized.source != "paddleocr":
                continue
            with Image.open(page.image_path) as image:
                tokens = reread_tokens(
                    image, recognized.tokens, self.processor, self.model, self.device
                )
            page.recognized = PageText(
                "\n".join(token.text for token in tokens), tuple(tokens), "trocr"
            )
        return ctx


def main() -> None:
    """Score a profile on the invoice subset of one or more manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "backend"))
    from app.core.config import Settings
    from app.pipeline.runner import build_pipeline

    paddle_profile = "color" if args.profile == "trocr" else args.profile
    stages = build_pipeline(
        Settings(
            ocr_profile=paddle_profile,
            classifier_model_path=None,
            receipt_model_path=None,
        )
    )
    if args.profile == "trocr":
        stages = (*stages[:2], TrOCRStage(), *stages[2:])

    reports = {}
    for manifest in args.manifests:
        cases = [
            case for case in load_cases(manifest) if case.document_type == "invoice"
        ]
        if not cases:
            parser.error(f"{manifest} contains no invoices")
        print(
            f"{args.profile} evaluating {len(cases)} invoices from {manifest}",
            file=sys.stderr,
            flush=True,
        )
        reports[str(manifest)] = evaluate(cases, stages)
    output = json.dumps({"profile": args.profile, "datasets": reports}, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
