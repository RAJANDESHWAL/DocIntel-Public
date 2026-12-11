"""Fine-tune TrOCR on receipt crops and compare recognition on held-out crops."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ml.benchmark_ocr import OCRCounts, pick_records

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "microsoft/trocr-small-stage1"
DEFAULT_CHECKPOINT = ROOT / "ml/artifacts/receipt-trocr"
MAX_TOKENS = 48


@dataclass(frozen=True, slots=True)
class Crop:
    """One labeled image region, kept separate from full-page detection."""

    path: Path
    box: tuple[int, int, int, int]
    original_size: tuple[int, int]
    text: str

    def image(self) -> Image.Image:
        """Read the reference crop in the original receipt image coordinates."""
        with Image.open(self.path) as source:
            width, height = source.size
            sx, sy = width / self.original_size[0], height / self.original_size[1]
            left, top, right, bottom = self.box
            bounds = (
                max(0, math.floor(left * sx)),
                max(0, math.floor(top * sy)),
                min(width, math.ceil(right * sx)),
                min(height, math.ceil(bottom * sy)),
            )
            return source.crop(bounds).convert("RGB")


def load_crops(
    manifests: list[Path],
    count: int,
    *,
    offset: int = 0,
    limit: int | None = None,
) -> list[Crop]:
    """Sample reproducibly across receipt pages before selecting more regions."""
    groups = []
    rng = random.Random(42)
    for path in manifests:
        for case, record in pick_records(path, offset, limit):
            ref = record["reference_ocr"]
            size = (ref["image_size"]["width"], ref["image_size"]["height"])
            crops = [
                Crop(case.path, tuple(box), size, text.strip())
                for box, text in zip(ref["bboxes"], ref["words"], strict=True)
                if 1 <= len(text.strip()) <= 80 and box[2] > box[0] and box[3] > box[1]
            ]
            rng.shuffle(crops)
            if crops:
                groups.append(crops)
    if not groups:
        raise ValueError("No valid receipt text crops")
    selected = []
    for index in range(max(map(len, groups))):
        for group in groups:
            if index < len(group):
                selected.append(group[index])
                if len(selected) == count:
                    return selected
    return selected


def _load_model(source, device):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(source, backend="pil")
    # The Microsoft stage-one checkpoint is published as a PyTorch state dict.
    # The trusted model loader restricts that format to weights only.
    model = VisionEncoderDecoderModel.from_pretrained(source, weights_only=True)
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    vocab_size = len(processor.tokenizer)
    if (
        not len(processor.tokenizer.all_special_ids)
        < vocab_size
        <= model.config.decoder.vocab_size
    ):
        raise ValueError(
            "TrOCR tokenizer vocabulary does not match the decoder checkpoint"
        )
    model.to(device).eval()
    return processor, model


def _chunks(rows, batch_size):
    for index in range(0, len(rows), batch_size):
        yield rows[index : index + batch_size]


def _features(crops, processor, model, device, batch_size, torch):
    features = []
    with torch.no_grad():
        for batch in _chunks(crops, batch_size):
            pixels = processor(
                images=[crop.image() for crop in batch], return_tensors="pt"
            ).pixel_values
            hidden = model.encoder(pixel_values=pixels.to(device)).last_hidden_state
            features.append(hidden.cpu())
    return torch.cat(features)


def recognize_batch(hidden, processor, model, device) -> list[str]:
    """Decode a batch of visual features using the checkpoint's vocabulary."""
    from transformers.modeling_outputs import BaseModelOutput

    ids = model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=hidden.to(device)),
        max_new_tokens=MAX_TOKENS,
        num_beams=1,
        use_cache=True,
        suppress_tokens=list(
            range(len(processor.tokenizer), model.config.decoder.vocab_size)
        ),
    )
    return processor.batch_decode(ids, skip_special_tokens=True)


def _trocr_eval(crops, hidden, processor, model, device, batch_size, torch) -> dict:
    totals = OCRCounts()
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(crops), batch_size):
            batch = crops[start : start + batch_size]
            texts = recognize_batch(
                hidden[start : start + len(batch)], processor, model, device
            )
            for crop, predicted in zip(batch, texts, strict=True):
                totals.add(crop.text, predicted)
    return totals.report()


def train(args, device, torch) -> None:
    """Train the final decoder layers and retain the best validation checkpoint."""
    from transformers.modeling_outputs import BaseModelOutput

    if args.dev.resolve() in {path.resolve() for path in args.train}:
        raise ValueError("Training and validation manifests must be separate")
    training = load_crops(args.train, args.train_crops)
    validation = load_crops([args.dev], args.dev_crops)
    if {crop.path for crop in training} & {crop.path for crop in validation}:
        raise ValueError("Training and validation receipts must be separate")
    processor, model = _load_model(args.base, device)
    model.requires_grad_(False)
    for layer in model.decoder.model.decoder.layers[-2:]:
        layer.requires_grad_(True)
    if hasattr(model, "enc_to_dec_proj"):
        model.enc_to_dec_proj.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
    )

    print(
        f"Encoding {len(training)} training crops and {len(validation)} validation crops on {device}",
        flush=True,
    )
    train_features = _features(
        training, processor, model, device, args.batch_size, torch
    )
    dev_features = _features(
        validation, processor, model, device, args.batch_size, torch
    )
    padded = processor.tokenizer(
        [crop.text for crop in training],
        padding=True,
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
    )
    labels = padded.input_ids.masked_fill(padded.attention_mask == 0, -100)
    initial = _trocr_eval(
        validation, dev_features, processor, model, device, args.batch_size, torch
    )
    print(f"Pretrained validation CER: {initial['cer']:.4f}", flush=True)
    best = float("inf")
    order = list(range(len(training)))
    rng = random.Random(42)
    for epoch in range(args.epochs):
        rng.shuffle(order)
        model.train()
        model.encoder.eval()
        for indices in _chunks(order, args.batch_size):
            optimizer.zero_grad()
            output = model(
                encoder_outputs=BaseModelOutput(
                    last_hidden_state=train_features[indices].to(device)
                ),
                labels=labels[indices].to(device),
            )
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        result = _trocr_eval(
            validation, dev_features, processor, model, device, args.batch_size, torch
        )
        print(f"Epoch {epoch + 1} validation CER: {result['cer']:.4f}", flush=True)
        if result["cer"] < best:
            best = result["cer"]
            model.save_pretrained(args.output)
            processor.save_pretrained(args.output)
    print(f"Saved checkpoint to {args.output}", flush=True)


def benchmark(args, device, torch) -> None:
    """Score pretrained and trained TrOCR on identical annotated test crops."""
    crops = load_crops(
        [args.manifest], args.crops, offset=args.offset, limit=args.limit
    )
    reports = {}
    for label, source in (("trocr_stage1", args.base), ("trocr_finetuned", args.model)):
        processor, model = _load_model(source, device)
        hidden = _features(crops, processor, model, device, args.batch_size, torch)
        reports[label] = _trocr_eval(
            crops, hidden, processor, model, device, args.batch_size, torch
        )
        print(f"{label} evaluated {len(crops)} crops", file=sys.stderr, flush=True)
    _write_report(args.output, reports)


def benchmark_paddle(args) -> None:
    """Score mobile and server recognizers on the same annotated test crops."""
    import numpy as np
    from paddleocr import TextRecognition

    crops = load_crops(
        [args.manifest], args.crops, offset=args.offset, limit=args.limit
    )
    reports = {}
    for name in ("PP-OCRv5_mobile_rec", "PP-OCRv5_server_rec"):
        recognizer = TextRecognition(
            model_name=name, device="cpu", enable_mkldnn=False, cpu_threads=2
        )
        totals = OCRCounts()
        for batch in _chunks(crops, args.batch_size):
            images = [np.asarray(crop.image())[:, :, ::-1].copy() for crop in batch]
            results = recognizer.predict(images, batch_size=args.batch_size)
            for crop, result in zip(batch, results, strict=True):
                totals.add(crop.text, result["rec_text"])
        reports[name] = totals.report()
        print(f"{name} evaluated {len(crops)} crops", file=sys.stderr, flush=True)
    _write_report(args.output, reports)


def _write_report(path: Path | None, reports: dict) -> None:
    output = json.dumps(reports, indent=2) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8")
    print(output, end="")


def main() -> None:
    """Run crop training or recognition benchmarks locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--train", type=Path, nargs="+", required=True)
    fit.add_argument("--dev", type=Path, required=True)
    fit.add_argument("--train-crops", type=int, default=320)
    fit.add_argument("--dev-crops", type=int, default=64)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--learning-rate", type=float, default=0.00001)
    fit.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    for name in ("benchmark", "paddle"):
        compare = commands.add_parser(name)
        compare.add_argument("manifest", type=Path)
        compare.add_argument("--offset", type=int, default=16)
        compare.add_argument("--limit", type=int, default=8)
        compare.add_argument("--crops", type=int, default=128)
        compare.add_argument("--output", type=Path)
        if name == "benchmark":
            compare.add_argument("--model", type=Path, default=DEFAULT_CHECKPOINT)
    for setup in commands.choices.values():
        setup.add_argument("--base", default=BASE_MODEL)
        setup.add_argument("--batch-size", type=int, default=8)
        setup.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    for name in (
        "batch_size",
        "threads",
        "train_crops",
        "dev_crops",
        "epochs",
        "limit",
        "crops",
    ):
        if getattr(args, name, 1) < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    if args.command == "train" and not 0 < args.learning_rate < 1:
        parser.error("learning-rate must be between zero and one")
    if getattr(args, "offset", 0) < 0:
        parser.error("offset must be nonnegative")

    sys.path.insert(0, str(ROOT / "backend"))
    if args.command == "paddle":
        benchmark_paddle(args)
        return

    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "train":
        train(args, device, torch)
    else:
        benchmark(args, device, torch)


if __name__ == "__main__":
    main()
