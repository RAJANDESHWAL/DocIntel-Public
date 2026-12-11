"""Native PDF text selection and pluggable image OCR."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from app.pipeline.context import (
    DocContext,
    PageText,
    PreparedPage,
    TextToken,
    normalize_bbox,
)
from app.pipeline.preprocess import read_ocr_image


class OCREngine(Protocol):
    """Recognizer taking a BGR page image."""

    def recognize(self, image: NDArray[np.uint8]) -> PageText:
        """Return page text and normalized evidence."""
        ...


class PaddleOCREngine:
    """CPU PP-OCRv5 detector and recognizer, loaded on first use."""

    def __init__(
        self,
        *,
        detector: str = "PP-OCRv5_mobile_det",
        recognizer: str = "PP-OCRv5_mobile_rec",
        side_limit: int = 1600,
        limit_type: str | None = None,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.side_limit = side_limit
        self.limit_type = limit_type
        self._model = None

    def recognize(self, image: NDArray[np.uint8]) -> PageText:
        """Run PaddleOCR on one page, preserving the model's reading order."""
        if self._model is None:
            from paddleocr import PaddleOCR

            self._model = PaddleOCR(
                text_detection_model_name=self.detector,
                text_recognition_model_name=self.recognizer,
                device="cpu",
                enable_mkldnn=False,
                cpu_threads=2,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )

        height, width = image.shape[:2]
        tokens = []
        options = {"text_det_limit_side_len": self.side_limit}
        if self.limit_type is not None:
            options["text_det_limit_type"] = self.limit_type
        for result in self._model.predict(image, **options):
            for text, score, box in zip(
                result["rec_texts"],
                result["rec_scores"],
                result["rec_boxes"],
                strict=True,
            ):
                if text.strip():
                    x1, y1, x2, y2 = map(float, box)
                    tokens.append(
                        TextToken(
                            text.strip(),
                            float(score),
                            normalize_bbox((x1, y1, x2, y2), width, height),
                        )
                    )
        return PageText(
            "\n".join(token.text for token in tokens), tuple(tokens), "paddleocr"
        )


class OCRStage:
    """Use native text on digital pages and infer OCR on scans and images."""

    def __init__(
        self,
        engine: OCREngine | None = None,
        min_native_chars: int = 20,
        *,
        enhance_contrast: bool = True,
    ) -> None:
        if min_native_chars < 1:
            raise ValueError("min_native_chars must be positive")
        self.engine = engine if engine is not None else PaddleOCREngine()
        self.min_native_chars = min_native_chars
        self.enhance_contrast = enhance_contrast

    def run(self, ctx: DocContext) -> DocContext:
        """Populate recognized text on all pages after preprocessing."""
        if not ctx.pages:
            raise ValueError("Preprocess the document before running OCR")
        for page in ctx.pages:
            page.recognized = self.recognize_page(page)
        return ctx

    def native_text_is_usable(self, page: PreparedPage) -> bool:
        """Return whether the page's native text is sufficient to bypass OCR."""
        native = page.native_text
        return (
            native is not None
            and sum(char.isalnum() for char in native.text) >= self.min_native_chars
        )

    def recognize_page(self, page: PreparedPage) -> PageText:
        """Select native text or recognize a single rendered page."""
        native = page.native_text
        if native is not None and self.native_text_is_usable(page):
            return native
        result = self.engine.recognize(
            read_ocr_image(page.image_path, enhance_contrast=self.enhance_contrast)
        )
        if not result.tokens and native and native.tokens:
            return native
        return result
