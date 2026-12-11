"""Private local file storage and upload type validation."""

from pathlib import Path
from typing import BinaryIO
from uuid import UUID

import pymupdf
from PIL import Image, UnidentifiedImageError

FORMATS = {
    ".pdf": ("application/pdf", "PDF"),
    ".jpg": ("image/jpeg", "JPEG"),
    ".jpeg": ("image/jpeg", "JPEG"),
    ".png": ("image/png", "PNG"),
}
CHUNK = 1024 * 1024


class UploadError(ValueError):
    """A file failed an upload constraint."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def storage_path(root: Path, key: str) -> Path:
    """Resolve a private object key inside the configured storage directory."""
    base = root.resolve()
    path = (base / key).resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError("Invalid storage key")
    return path


def _inspect(path: Path, format_name: str) -> None:
    try:
        if format_name == "PDF":
            with pymupdf.open(path) as document:
                if (
                    not document.is_pdf
                    or document.needs_pass
                    or not 1 <= document.page_count <= 50
                ):
                    raise UploadError("PDF must be unlocked and contain 1 to 50 pages")
        else:
            with Image.open(path) as image:
                if image.format != format_name:
                    raise UploadError("Image contents do not match the filename", 415)
                if (
                    image.width * image.height > 40_000_000
                    or getattr(image, "n_frames", 1) != 1
                ):
                    raise UploadError("Upload a static image of at most 40 megapixels")
                image.verify()
    except (
        pymupdf.FileDataError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
    ) as exc:
        raise UploadError("Could not read the uploaded file") from exc


def save_upload(
    root: Path,
    document_id: UUID,
    source: BinaryIO,
    filename: str,
    media_type: str | None,
    max_bytes: int,
) -> tuple[str, str, str, int]:
    """Validate and save a bounded, type-checked private upload."""
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if (
        not filename
        or len(filename) > 255
        or any(ord(character) < 32 for character in filename)
    ):
        raise UploadError("Invalid upload filename")
    suffix = Path(filename).suffix.lower()
    if suffix not in FORMATS:
        raise UploadError("Only PDF, JPG, and PNG files are supported", 415)
    expected_type, format_name = FORMATS[suffix]
    supplied = media_type.partition(";")[0].strip().lower() if media_type else ""
    if supplied not in {"", "application/octet-stream", expected_type}:
        raise UploadError("Content type does not match the filename", 415)

    key = f"uploads/{document_id.hex}{suffix}"
    path = storage_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    output = path.open("xb")
    try:
        with output:
            while chunk := source.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise UploadError("Uploaded file exceeds the size limit", 413)
                output.write(chunk)
        if size == 0:
            raise UploadError("Uploaded file is empty")
        _inspect(path, format_name)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return key, filename, expected_type, size
