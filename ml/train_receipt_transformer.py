"""Fine-tune a local receipt token classifier on SROIE training transcripts."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "distilbert/distilbert-base-uncased"


def compact(text: str) -> tuple[str, list[int]]:
    """Strip formatting while retaining the source index of every character."""
    chars, offsets = [], []
    for index, char in enumerate(text):
        for normalized in char.casefold():
            if normalized.isalnum():
                chars.append(normalized)
                offsets.append(index)
    return "".join(chars), offsets


def locate(text: str, value: str, field: str) -> tuple[int, int] | None:
    """Align an annotated value to its OCR span, preferring the total row."""
    target, _ = compact(value)
    if not target:
        return None
    matches = []
    offset = 0
    for line in text.split("\n"):
        joined, indexes = compact(line)
        index = joined.find(target)
        while index >= 0:
            left, right = indexes[index], indexes[index + len(target) - 1] + 1
            # Avoid matching a subtotal or date inside a longer number.
            if field == "vendor" or (
                (left == 0 or not line[left - 1].isdigit())
                and (right == len(line) or not line[right].isdigit())
            ):
                priority = int(field == "total" and "total" in line.casefold())
                if field == "total" and "subtotal" in line.casefold().replace(" ", ""):
                    priority -= 1
                matches.append((priority, offset + left, offset + right))
            index = joined.find(target, index + 1)
        offset += len(line) + 1
    if not matches:
        return None
    _, left, right = max(matches, key=lambda span: span[0])
    return left, right


def main() -> None:
    """Train the final encoder layer and tag head; save the best validation checkpoint."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "training", type=Path, help="JSON list of SROIE training transcripts and fields"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "ml" / "artifacts" / "receipt-transformer"
    )
    parser.add_argument(
        "--base-model",
        default=BASE_MODEL,
        help="Pretrained model ID or local directory",
    )
    parser.add_argument(
        "--download",
        type=int,
        help="Fetch this many SROIE train transcripts before fitting",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.cpu_threads < 1:
        parser.error("epochs and CPU threads must be positive")

    sys.path.insert(0, str(ROOT / "backend"))
    from app.pipeline.context import PreparedPage
    from app.pipeline.extract.layout import page_lines
    from app.pipeline.extract.receipt_transformer import (
        LABELS,
        OVERLAP,
        WINDOW,
        join_lines,
    )

    from ml.sroie_diagnostic import reference_page

    if args.download is not None:
        from ml.datasets import _dataset_rows, extract_labels

        if args.download < 20:
            parser.error("Download at least 20 labeled training receipts")
        rows = [
            {
                "words": row["words"],
                "bboxes": row["bboxes"],
                "image_size": row["image_size"],
                "fields": extract_labels("sroie", row),
            }
            for _, row in _dataset_rows("sroie", "train", 0, args.download)
        ]
        args.training.parent.mkdir(parents=True, exist_ok=True)
        args.training.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(args.training.read_text(encoding="utf-8"))
    if len(rows) < 20:
        parser.error("Use at least 20 labeled training receipts")
    rng = random.Random(42)
    rng.shuffle(rows)
    torch.manual_seed(42)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    label_ids = {label: index for index, label in enumerate(LABELS)}
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABELS),
        label2id=label_ids,
        id2label=dict(enumerate(LABELS)),
        use_safetensors=True,
    ).to(device)
    encoder = model.base_model
    if model.config.model_type == "distilbert":
        layers = encoder.transformer.layer
    elif model.config.model_type == "bert":
        layers = encoder.encoder.layer
    else:
        parser.error("Choose a DistilBERT or BERT-family encoder")
    encoder.requires_grad_(False)
    layers[-1].requires_grad_(True)

    def encode(records):
        coverage = Counter()
        windows = []
        for row in records:
            recognized = reference_page(row)
            page = PreparedPage(1, args.training, 1, 1, recognized=recognized)
            text, _ = join_lines(page_lines(page))
            spans = []
            for field in LABELS[1:]:
                value = row["fields"].get(field)
                if value and (span := locate(text, value, field)):
                    coverage[field] += 1
                    spans.append((*span, label_ids[field]))
            tokens = tokenizer(
                text,
                max_length=WINDOW,
                stride=OVERLAP,
                truncation=True,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
            )
            for ids, offsets in zip(
                tokens["input_ids"], tokens["offset_mapping"], strict=True
            ):
                labels = [
                    -100
                    if end <= start
                    else next(
                        (label for a, b, label in spans if start < b and end > a), 0
                    )
                    for start, end in offsets
                ]
                windows.append((ids, labels))
        return windows, coverage

    holdout = max(4, len(rows) // 6)
    train, aligned = encode(rows[holdout:])
    validation, _ = encode(rows[:holdout])
    if any(not aligned[field] for field in LABELS[1:]):
        parser.error("Each field needs an aligned training span")
    print(
        f"{device}: {len(rows) - holdout} train receipts, {holdout} validation receipts; aligned {dict(aligned)}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.0002
    )
    weights = torch.tensor([0.25, 1.0, 1.8, 2.0], device=device)
    best = -1.0

    def batches(dataset):
        for index in range(0, len(dataset), 6):
            batch = dataset[index : index + 6]
            width = max(len(ids) for ids, _ in batch)
            inputs = [
                ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids, _ in batch
            ]
            mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch]
            labels = [tags + [-100] * (width - len(tags)) for _, tags in batch]
            yield [torch.tensor(data, device=device) for data in (inputs, mask, labels)]

    for epoch in range(args.epochs):
        rng.shuffle(train)
        model.train()
        for ids, mask, labels in batches(train):
            optimizer.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), weight=weights
            )
            loss.backward()
            optimizer.step()

        tp = predicted = positives = 0
        model.eval()
        with torch.inference_mode():
            for ids, mask, labels in batches(validation):
                guesses = model(input_ids=ids, attention_mask=mask).logits.argmax(-1)
                valid = labels != -100
                tp += int(((guesses == labels) & (labels > 0)).sum())
                predicted += int(((guesses > 0) & valid).sum())
                positives += int((labels > 0).sum())
        score = 2 * tp / max(predicted + positives, 1)
        print(f"Epoch {epoch + 1}: validation token F1 {score:.3f}", flush=True)
        if score > best:
            best = score
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
