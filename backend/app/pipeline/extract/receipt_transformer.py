"""Optional token classifier for receipt fields grounded in positioned OCR text."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from app.pipeline.context import FieldValue
from app.pipeline.extract.base import DATE, normalize_date
from app.pipeline.extract.layout import LayoutLine
from app.pipeline.extract.table import MONEY, decimal_amount

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerFast

LABELS = ("O", "vendor", "receipt_date", "total")
WINDOW = 320
OVERLAP = 48


def join_lines(lines: Sequence[LayoutLine]) -> tuple[str, list[int]]:
    """Join layout lines and retain their character offsets."""
    offsets = []
    offset = 0
    for line in lines:
        offsets.append(offset)
        offset += len(line.text) + 1
    return "\n".join(line.text for line in lines), offsets


class ReceiptTransformer:
    """Decode trained receipt tags into values backed by OCR spans."""

    def __init__(self, model_path: Path, minimum_score: float = 0.65) -> None:
        self.model_path = model_path
        self.minimum_score = minimum_score

    @cached_property
    def components(self) -> tuple[PreTrainedTokenizerFast, PreTrainedModel]:
        """Load only a local checkpoint with the expected label mapping."""
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True, local_files_only=True
        )
        model = AutoModelForTokenClassification.from_pretrained(
            self.model_path, local_files_only=True, use_safetensors=True
        )
        if not tokenizer.is_fast or tuple(model.config.id2label.values()) != LABELS:
            raise ValueError("Expected a DocIntel receipt token-classifier checkpoint")
        model.eval()
        return tokenizer, model

    def extract(self, lines: Sequence[LayoutLine]) -> dict[str, FieldValue]:
        """Extract vendor, receipt date, and total from existing OCR evidence."""
        import torch

        text, offsets = join_lines(lines)
        if not text.strip():
            return {}
        tokenizer, model = self.components
        encoded = tokenizer(
            text,
            max_length=WINDOW,
            stride=OVERLAP,
            truncation=True,
            padding=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        boxes = encoded.pop("offset_mapping").tolist()
        encoded.pop("overflow_to_sample_mapping")
        predictions = {}
        with torch.inference_mode():
            for start in range(0, len(boxes), 8):
                logits = model(
                    **{key: value[start : start + 8] for key, value in encoded.items()}
                ).logits
                for row, probabilities in zip(
                    boxes[start : start + 8], logits.softmax(-1).tolist(), strict=True
                ):
                    for (left, right), scores in zip(row, probabilities, strict=True):
                        if right > left:
                            key = (left, right)
                            if key not in predictions or max(scores[1:]) > max(
                                predictions[key][1:]
                            ):
                                predictions[key] = scores

        result: dict[str, FieldValue] = {}
        tokens = sorted(predictions.items())
        token_index = 0
        for line, offset in zip(lines, offsets, strict=True):
            local = []
            while token_index < len(tokens) and tokens[token_index][0][
                0
            ] < offset + len(line.text):
                (left, right), scores = tokens[token_index]
                if left >= offset:
                    local.append((left - offset, right - offset, scores))
                token_index += 1
            self._extract_line(line, local, result)
        return result

    def _extract_line(
        self,
        line: LayoutLine,
        tokens: list[tuple[int, int, list[float]]],
        result: dict[str, FieldValue],
    ) -> None:
        for tag_index, tag in enumerate(LABELS[1:], start=1):
            if tag == "receipt_date":
                spans = (match.span() for match in re.finditer(DATE, line.text))
            elif tag == "total":
                spans = (
                    match.span()
                    for match in re.finditer(
                        rf"(?<![\w.,/]){MONEY}(?![\w.,/%])", line.text, re.IGNORECASE
                    )
                )
            else:
                spans = self._vendor_spans(tokens, tag_index)

            for left, right in spans:
                votes = [
                    scores[tag_index]
                    for a, b, scores in tokens
                    if a < right and b > left
                ]
                if not votes or (score := sum(votes) / len(votes)) < self.minimum_score:
                    continue
                value = line.text[left:right]
                if tag == "total":
                    value = decimal_amount(value)
                elif tag == "receipt_date":
                    value = normalize_date(value)
                field = line.evidence(value, format(score, ".4f"), left, right)
                if tag not in result or field.confidence > result[tag].confidence:
                    result[tag] = field

    def _vendor_spans(
        self, tokens: list[tuple[int, int, list[float]]], tag_index: int
    ) -> list[tuple[int, int]]:
        spans = []
        start = end = None
        for left, right, scores in tokens:
            if scores[tag_index] >= self.minimum_score:
                start = left if start is None else start
                end = right
            elif start is not None:
                spans.append((start, end))
                start = end = None
        if start is not None:
            spans.append((start, end))
        return spans
