"""Configurable OCR profiles and overlap-aware inference for tall receipts."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from app.pipeline.context import PageText
from app.pipeline.ocr import OCREngine, OCRStage, PaddleOCREngine
from app.pipeline.preprocess import PreprocessStage

PROFILES = ("baseline", "color", "tiles", "server-rec", "server-det", "server")


class TiledReceiptOCR:
    """Read tall receipts in overlapping strips and map boxes back to the page."""

    def __init__(self, engine: OCREngine) -> None:
        self.engine = engine

    def recognize(self, image: NDArray[np.uint8]) -> PageText:
        """OCR each strip and keep each detection from its owning strip."""
        height, width = image.shape[:2]
        if height < width * 2.3 or height <= 1400:
            return self.engine.recognize(image)

        size = min(1400, max(640, round(width * 1.65)))
        stride = round(size * 0.8)
        starts = list(range(0, height - size, stride)) + [height - size]
        seams = [(left + size + right) / 2 for left, right in pairwise(starts)]
        lower, upper = [0.0, *seams], [*seams, float(height)]
        tokens = []
        for start, low, high in zip(starts, lower, upper, strict=True):
            result = self.engine.recognize(image[start : start + size])
            for token in result.tokens:
                x1, y1, x2, y2 = token.bbox
                top, bottom = start + y1 * size, start + y2 * size
                if low <= (top + bottom) / 2 < high:
                    tokens.append(
                        replace(token, bbox=(x1, top / height, x2, bottom / height))
                    )
        tokens.sort(key=lambda token: (token.bbox[1], token.bbox[0]))
        return PageText(
            "\n".join(token.text for token in tokens), tuple(tokens), "paddleocr_tiles"
        )


def build_ocr_stages(profile: str) -> tuple[PreprocessStage, OCRStage]:
    """Build the rendering and OCR stages for a named, reproducible profile."""
    if profile in ("baseline", "color"):
        return PreprocessStage(), OCRStage(enhance_contrast=profile == "baseline")
    if profile == "tiles":
        engine = TiledReceiptOCR(PaddleOCREngine(side_limit=1400, limit_type="max"))
        return PreprocessStage(max_side=4800), OCRStage(engine, enhance_contrast=False)
    if profile in ("server-rec", "server-det", "server"):
        return PreprocessStage(), OCRStage(
            PaddleOCREngine(
                detector="PP-OCRv5_server_det"
                if profile != "server-rec"
                else "PP-OCRv5_mobile_det",
                recognizer="PP-OCRv5_server_rec"
                if profile != "server-det"
                else "PP-OCRv5_mobile_rec",
            )
        )
    raise ValueError(f"Unknown OCR profile: {profile}")
