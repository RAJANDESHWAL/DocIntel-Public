"""Evaluate pretrained TrOCR on the page regions detected by PaddleOCR."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from ml.benchmark_ocr import OCRCounts, pick_records
from ml.sroie_diagnostic import reference_page
from ml.trocr_receipts import BASE_MODEL, _load_model, recognize_batch

if TYPE_CHECKING:
    from app.pipeline.context import TextToken

ROOT = Path(__file__).resolve().parents[1]


def _pixel_box(
    normalized: tuple[float, float, float, float], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    width, height = size
    x1, y1, x2, y2 = normalized
    left = min(width - 1, round(x1 * width))
    top = min(height - 1, round(y1 * height))
    right = max(left + 1, round(x2 * width))
    bottom = max(top + 1, round(y2 * height))
    return left, top, right, bottom


def reread_tokens(
    image: Image.Image, tokens: Sequence[TextToken], processor, model, device
) -> list[TextToken]:
    """Transcribe the supplied axis-aligned boxes while preserving their positions."""
    import torch

    replacements = []
    image = image.convert("RGB")
    with torch.inference_mode():
        for start in range(0, len(tokens), 8):
            batch = tokens[start : start + 8]
            crops = [image.crop(_pixel_box(token.bbox, image.size)) for token in batch]
            pixels = processor(images=crops, return_tensors="pt").pixel_values
            features = model.encoder(pixel_values=pixels.to(device)).last_hidden_state
            texts = recognize_batch(features, processor, model, device)
            replacements.extend(
                replace(token, text=text.strip())
                for token, text in zip(batch, texts, strict=True)
                if text.strip()
            )
    return replacements


def main() -> None:
    """Re-read cached Paddle boxes and compare both outputs to reference pages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--ocr-cache", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=16)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 1:
        parser.error("offset must be nonnegative and limit must be positive")

    sys.path.insert(0, str(ROOT / "backend"))
    import torch

    from app.pipeline.context import PageText, PreparedPage, TextToken
    from app.pipeline.extract.layout import page_lines

    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = _load_model(BASE_MODEL, device)
    scores = {mode: OCRCounts() for mode in ("paddle", "trocr_on_paddle_boxes")}
    pairs = pick_records(args.manifest, args.offset, args.limit)
    with torch.inference_mode():
        for index, (case, record) in enumerate(pairs, start=1):
            cache_file = args.ocr_cache / f"{case.path.stem}.json"
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            tokens = [
                TextToken(row["text"], row["confidence"], tuple(row["bbox"]))
                for row in raw["tokens"]
            ]
            with Image.open(case.path) as image:
                replacements = reread_tokens(image, tokens, processor, model, device)

            page = PreparedPage(1, case.path, 1, 1)
            page.recognized = reference_page(record["reference_ocr"])
            reference = " ".join(line.text for line in page_lines(page))
            for mode, version in zip(scores, (tokens, replacements), strict=True):
                page.recognized = PageText("", tuple(version), mode)
                scores[mode].add(
                    reference, " ".join(line.text for line in page_lines(page))
                )
            print(
                f"Detected-region OCR {index}/{len(pairs)}", file=sys.stderr, flush=True
            )

    output = (
        json.dumps({mode: totals.report() for mode, totals in scores.items()}, indent=2)
        + "\n"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
