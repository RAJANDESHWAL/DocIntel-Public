"""Prepare public SROIE or CORD images and mapped labels for local evaluation."""

import argparse
import json
import re
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from time import sleep
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "sroie": "jsdnrs/ICDAR2019-SROIE",
    "cord": "naver-clova-ix/cord-v2",
}
PAGE_SIZE = 10
MAX_IMAGE_BYTES = 25 * 1024 * 1024


def _read(url: str, limit: int) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(limit + 1)
            break
        except (TimeoutError, URLError):
            if attempt == 2:
                raise
            sleep(2**attempt)
    if len(data) > limit:
        raise ValueError("Dataset resource exceeded its size limit")
    return data


def _dataset_rows(
    dataset: str, split: str, offset: int, limit: int | None
) -> Iterator[tuple[int, dict[str, Any]]]:
    remaining = limit
    while remaining is None or remaining > 0:
        size = PAGE_SIZE if remaining is None else min(PAGE_SIZE, remaining)
        url = "https://datasets-server.huggingface.co/rows?" + urlencode(
            {
                "dataset": DATASETS[dataset],
                "config": "default",
                "split": split,
                "offset": offset,
                "length": size,
            }
        )
        payload = json.loads(_read(url, 40 * 1024 * 1024))
        rows = payload["rows"]
        for entry in rows:
            yield entry["row_idx"], entry["row"]
        offset += len(rows)
        if len(rows) < size or offset >= payload.get("num_rows_total", offset + 1):
            break
        if remaining is not None:
            remaining -= len(rows)


def _cord_price(value: str) -> str:
    # CORD amounts are in Indonesian rupiah. A dot between groups of three
    # digits is a thousands separator in its annotations.
    cleaned = re.sub(r"^(?:rp\.?|idr)\s*", "", value.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", "", cleaned)
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?", cleaned):
        return cleaned.replace(".", "").replace(",", ".")
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", cleaned):
        return cleaned.replace(",", ".")
    return cleaned


def extract_labels(dataset: str, row: dict[str, Any]) -> dict[str, str]:
    """Map benchmark annotations that overlap the app's field vocabulary."""
    if dataset == "sroie":
        truth = row["entities"]
        raw = {
            "vendor": truth.get("company"),
            "receipt_date": truth.get("date"),
            "total": truth.get("total"),
        }
        return {
            key: value.strip()
            for key, value in raw.items()
            if isinstance(value, str) and value.strip()
        }

    if dataset != "cord":
        raise ValueError(f"Unknown dataset: {dataset}")
    truth = json.loads(row["ground_truth"])["gt_parse"]
    total = truth.get("total", {})
    subtotal = truth.get("sub_total", {})
    raw = {
        "total": total.get("total_price") if isinstance(total, dict) else None,
        "subtotal": subtotal.get("subtotal_price")
        if isinstance(subtotal, dict)
        else None,
    }
    return {
        key: _cord_price(value)
        for key, value in raw.items()
        if isinstance(value, str) and value.strip()
    }


def prepare_dataset(
    dataset: str,
    split: str,
    output_dir: Path,
    offset: int = 0,
    limit: int | None = None,
    *,
    resume: bool = False,
) -> Path:
    """Download a selected split to an image directory and write its manifest."""
    if dataset not in DATASETS or split not in {"train", "validation", "test"}:
        raise ValueError("Unsupported dataset or split")
    if dataset == "sroie" and split == "validation":
        raise ValueError("SROIE provides train and test splits")
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Offset must be nonnegative and limit must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, row in _dataset_rows(dataset, split, offset, limit):
        filename = f"{dataset}-{split}-{index:04d}.png"
        path = output_dir / filename
        complete = False
        if resume and path.is_file():
            try:
                with Image.open(path) as saved:
                    saved.verify()
                complete = True
            except (OSError, SyntaxError):
                pass
        if not complete:
            with Image.open(
                BytesIO(_read(row["image"]["src"], MAX_IMAGE_BYTES))
            ) as image:
                ImageOps.exif_transpose(image).convert("RGB").save(path)
        record: dict[str, Any] = {
            "file": filename,
            "document_type": "receipt",
            "fields": extract_labels(dataset, row),
        }
        if dataset == "sroie" and {"words", "bboxes", "image_size"} <= row.keys():
            record["reference_ocr"] = {
                key: row[key] for key in ("words", "bboxes", "image_size")
            }
        records.append(record)

    if not records:
        raise ValueError("No dataset rows matched this selection")
    manifest = output_dir / "manifest.json"
    temporary_manifest = output_dir / "manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest)
    return manifest


def main() -> None:
    """Download a public dataset split from its Hugging Face dataset card."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse valid images in the output folder"
    )
    args = parser.parse_args()
    destination = (
        args.output_dir or ROOT / "data" / "datasets" / args.dataset / args.split
    )
    try:
        print(
            prepare_dataset(
                args.dataset,
                args.split,
                destination,
                args.offset,
                args.limit,
                resume=args.resume,
            )
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not prepare {args.dataset}: {exc}\n")


if __name__ == "__main__":
    main()
