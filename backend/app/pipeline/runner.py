"""Build and execute the document processing stages."""

from collections.abc import Iterable

from app.core.config import Settings, get_settings
from app.pipeline.classify import ClassifyStage, load_classifier
from app.pipeline.context import DocContext, Stage
from app.pipeline.extract.base import ExtractStage
from app.pipeline.ocr import OCRStage
from app.pipeline.ocr_profiles import build_ocr_stages
from app.pipeline.validate import ValidateStage


class ClassifyWithInvoiceOCR:
    """Classify baseline text and re-read scanned pages of predicted invoices."""

    def __init__(self, classifier: ClassifyStage, baseline: OCRStage) -> None:
        self.classifier = classifier
        self.color = OCRStage(
            baseline.engine, baseline.min_native_chars, enhance_contrast=False
        )

    def run(self, ctx: DocContext) -> DocContext:
        """Keep the detected type and prefer nonempty color OCR for invoice scans."""
        ctx = self.classifier.run(ctx)
        if ctx.document_type == "invoice":
            for page in ctx.pages:
                if self.color.native_text_is_usable(page):
                    continue
                color = self.color.recognize_page(page)
                if color.tokens and color is not page.native_text:
                    page.recognized = color
        return ctx


def build_pipeline(settings: Settings | None = None) -> tuple[Stage, ...]:
    """Create the default pipeline, with an OCR engine reusable across documents."""
    config = settings if settings is not None else get_settings()
    extractor = ExtractStage()
    if config.receipt_model_path is not None:
        from app.pipeline.extract.receipt import ReceiptExtractor
        from app.pipeline.extract.receipt_transformer import ReceiptTransformer

        extractor.extractors["receipt"] = ReceiptExtractor(
            ReceiptTransformer(config.receipt_model_path),
            config.review_confidence_threshold,
        )
    auto_ocr = config.ocr_profile == "auto"
    preprocess, ocr = build_ocr_stages("baseline" if auto_ocr else config.ocr_profile)
    classifier = ClassifyStage(load_classifier(config.classifier_model_path))
    classify: Stage = (
        ClassifyWithInvoiceOCR(classifier, ocr) if auto_ocr else classifier
    )
    return (
        preprocess,
        ocr,
        classify,
        extractor,
        ValidateStage(config.review_confidence_threshold),
    )


def run_pipeline(ctx: DocContext, stages: Iterable[Stage] | None = None) -> DocContext:
    """Run supplied stages or the default pipeline in order."""
    for stage in stages if stages is not None else build_pipeline():
        ctx = stage.run(ctx)
    return ctx
