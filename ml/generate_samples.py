"""Generate reproducible fictional GST documents and their ground truth."""

import argparse
import json
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO
from pathlib import Path
from random import Random
from typing import TypedDict

import pymupdf
from faker import Faker
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

ROOT = Path(__file__).resolve().parent
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FORMATS = ("pdf", "scanned.pdf", "jpg", "png")
PRODUCTS = (
    ("Desk organizer", "392610"),
    ("USB cable", "854442"),
    ("Notebook stand", "761699"),
    ("Document tray", "392610"),
)
CSS = """
body { font-family: sans-serif; font-size: 12pt; color: #202636; }
h1 { font-size: 23pt; color: #24375b; }
table { width: 100%; border-spacing: 0; }
th, td { padding: 6px; border-bottom: 1px solid #b2bac8; text-align: left; }
th { background-color: #e8edf5; }
small { color: #495467; }
"""


class SampleRecord(TypedDict):
    """Ground truth for a generated document."""

    file: str
    document_type: str
    fields: dict[str, str]
    line_items: list[dict[str, str | int]]


def gstin(fake: Faker, state: str) -> str:
    """Generate a fictional business GSTIN with a valid base-36 checksum."""
    payload = state + fake.bothify("???C?####?", letters=ALPHABET[10:]) + "1Z"
    checksum_sum = 0
    for index, char in enumerate(reversed(payload)):
        product = ALPHABET.index(char) * (2 if index % 2 == 0 else 1)
        quotient, remainder = divmod(product, 36)
        checksum_sum += quotient + remainder
    return payload + ALPHABET[(-checksum_sum) % 36]


def money(value: Decimal) -> str:
    """Round to paise and serialize the amount without using floats."""
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _record(index: int, fake: Faker, rng: Random) -> SampleRecord:
    kind = "invoice" if index % 2 == 0 else "receipt"
    sample_format = FORMATS[(index // 2) % len(FORMATS)]
    interstate = kind == "invoice" and (index // 2) % 2 == 1
    items: list[dict[str, str | int]] = []
    subtotal = Decimal(0)
    for description, hsn in rng.sample(PRODUCTS, k=rng.randint(1, 3)):
        quantity = rng.randint(1, 5)
        unit_price = Decimal(rng.randint(2500, 200000)) / 100
        amount = quantity * unit_price
        subtotal += amount
        items.append(
            {
                "description": description,
                "hsn_sac": hsn,
                "quantity": quantity,
                "unit_price": money(unit_price),
                "amount": money(amount),
                "tax_rate": "18.00",
                "tax_amount": money(amount * Decimal("0.18")),
            }
        )
    split_tax = Decimal(money(subtotal * Decimal("0.09")))
    tax = Decimal(money(subtotal * Decimal("0.18"))) if interstate else split_tax * 2
    fields = {
        "vendor": f"{fake.last_name()} Desk Supply",
        "vendor_gstin": gstin(fake, "27"),
        f"{kind}_number": f"{'INV' if kind == 'invoice' else 'RCT'}-{index + 1:04d}",
        f"{kind}_date": fake.date_between_dates(
            date(2024, 1, 1), date(2025, 12, 31)
        ).isoformat(),
        "subtotal": money(subtotal),
        "tax": money(tax),
        "total": money(subtotal + tax),
    }
    if kind == "invoice":
        fields.update(
            customer=f"{fake.last_name()} Office Studio",
            customer_gstin=gstin(fake, "29" if interstate else "27"),
        )
    if interstate:
        fields["igst"] = money(tax)
    else:
        fields.update(cgst=money(split_tax), sgst=money(split_tax))
    return {
        "file": f"{kind}-{index + 1:04d}.{sample_format}",
        "document_type": kind,
        "fields": fields,
        "line_items": items,
    }


def _render(html: str, output: Path) -> None:
    paper = pymupdf.paper_rect("a4")
    buffer = BytesIO()
    story = pymupdf.Story(html=html, user_css=CSS)
    with pymupdf.DocumentWriter(buffer) as writer:
        device = writer.begin_page(paper)
        more, _ = story.place(paper + (44, 44, -44, -44))
        if more:
            raise ValueError("Sample template overflowed its page")
        story.draw(device)
        writer.end_page()
    with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as doc:
        if output.name.endswith(".scanned.pdf"):
            pix = doc[0].get_pixmap(dpi=170)
            with pymupdf.open() as scan:
                page = scan.new_page(width=paper.width, height=paper.height)
                page.insert_image(page.rect, pixmap=pix)
                scan.save(output, deflate=True, no_new_id=True)
        elif output.suffix == ".pdf":
            doc.save(output, deflate=True, no_new_id=True)
        else:
            doc[0].get_pixmap(dpi=170).save(output)


def generate(output_dir: Path, count: int = 8, seed: int = 42) -> Path:
    """Write documents and their JSON annotations to the given directory."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    templates = Environment(
        loader=FileSystemLoader(ROOT / "templates"),
        autoescape=select_autoescape(["html"]),
        undefined=StrictUndefined,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(count):
        record = _record(index, fake, rng)
        template = templates.get_template(f"{record['document_type']}.html")
        html = template.render(fields=record["fields"], items=record["line_items"])
        _render(html, output_dir / record["file"])
        records.append(record)
    manifest = output_dir / "manifest.json"
    manifest.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    """Run the sample generator from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT.parent / "data" / "samples"
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    print(generate(args.output_dir, args.count, args.seed))


if __name__ == "__main__":
    main()
