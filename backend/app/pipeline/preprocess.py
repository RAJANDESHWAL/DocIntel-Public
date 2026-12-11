"""Render PDFs and prepare JPG and PNG images for page-level processing."""

from math import ceil, sqrt
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from app.pipeline.context import (
    DocContext,
    PageText,
    PreparedPage,
    TextToken,
    normalize_bbox,
)


class DocumentInputError(ValueError):
    """The input cannot be processed as a supported document."""


class PreprocessStage:
    """Render one PNG per page and retain any usable native PDF evidence."""

    def __init__(
        self,
        dpi: int = 200,
        max_pages: int = 50,
        max_image_pixels: int = 40_000_000,
        max_side: int = 2400,
    ):
        if min(dpi, max_pages, max_image_pixels, max_side) < 1:
            raise ValueError("Preprocessing limits must be positive")
        self.dpi = dpi
        self.max_pages = max_pages
        self.max_image_pixels = max_image_pixels
        self.max_side = max_side

    def run(self, ctx: DocContext) -> DocContext:
        """Decode and render the source into the document working directory."""
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        with ctx.source_path.open("rb") as source:
            header = source.read(1024)
        if (
            not header.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"))
            and b"%PDF-" in header
        ):
            pages = self._render_pdf(ctx.source_path, ctx.work_dir)
        else:
            pages = [self._render_image(ctx.source_path, ctx.work_dir)]
        ctx.pages = pages
        return ctx

    def _render_pdf(self, source: Path, work_dir: Path) -> list[PreparedPage]:
        try:
            with pymupdf.open(source, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise DocumentInputError("Password-protected PDFs are unsupported")
                if not 1 <= doc.page_count <= self.max_pages:
                    raise DocumentInputError(
                        f"PDF must contain 1 to {self.max_pages} pages"
                    )
                return [self._render_page(page, work_dir) for page in doc]
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise DocumentInputError("Could not decode the PDF") from exc

    def _render_page(self, page: pymupdf.Page, work_dir: Path) -> PreparedPage:
        width, height = page.rect.width, page.rect.height
        if min(width, height) <= 0:
            raise DocumentInputError("PDF contains a page with invalid dimensions")
        scale = min(
            self.dpi / 72,
            sqrt(self.max_image_pixels / (width * height)),
            self.max_side / max(width, height),
        )
        if ceil(width * scale) * ceil(height * scale) > self.max_image_pixels:
            raise DocumentInputError("Rendered PDF page exceeds the pixel limit")
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        number = page.number + 1
        image_path = work_dir / f"page-{number:04}.png"
        pix.save(image_path)
        return PreparedPage(
            number, image_path, pix.width, pix.height, _native_text(page, pix, scale)
        )

    def _render_image(self, source: Path, work_dir: Path) -> PreparedPage:
        try:
            with Image.open(source) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise DocumentInputError("Only PDF, JPEG, and PNG are supported")
                if getattr(image, "n_frames", 1) != 1:
                    raise DocumentInputError("Animated images are unsupported")
                if image.width * image.height > self.max_image_pixels:
                    raise DocumentInputError("Image exceeds the pixel limit")
                rgba = ImageOps.exif_transpose(image).convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                rgb = Image.alpha_composite(background, rgba).convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise DocumentInputError("Could not decode the image") from exc
        width, height = rgb.size
        image_path = work_dir / "page-0001.png"
        if max(width, height) > self.max_side:
            scale = self.max_side / max(width, height)
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
            pixels = cv2.resize(
                np.asarray(rgb), (width, height), interpolation=cv2.INTER_AREA
            )
            rgb = Image.fromarray(pixels)
        rgb.save(image_path)
        return PreparedPage(1, image_path, width, height)


def _native_text(page: pymupdf.Page, pix: pymupdf.Pixmap, scale: float) -> PageText:
    tokens = []
    for x1, y1, x2, y2, word, *_ in page.get_text("words", sort=True):
        rect = pymupdf.Rect(x1, y1, x2, y2) * page.rotation_matrix
        box = (
            rect.x0 * scale - pix.x,
            rect.y0 * scale - pix.y,
            rect.x1 * scale - pix.x,
            rect.y1 * scale - pix.y,
        )
        tokens.append(TextToken(word, 1.0, normalize_bbox(box, pix.width, pix.height)))
    return PageText(page.get_text("text", sort=True), tuple(tokens), "pdf_text")


def read_ocr_image(path: Path, *, enhance_contrast: bool = True) -> NDArray[np.uint8]:
    """Improve local contrast while retaining the rendered page coordinate system."""
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE if enhance_contrast else cv2.IMREAD_COLOR,
    )
    if image is None:
        raise DocumentInputError("Could not read the rendered page")
    if not enhance_contrast:
        return image
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
