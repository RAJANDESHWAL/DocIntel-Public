"""TF-IDF and logistic-regression classification for invoices and receipts."""

from collections.abc import Iterable
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.pipeline.context import DocContext

# Short, hand-written examples keep the local baseline runnable on a fresh checkout.
SEED_EXAMPLES = {
    "invoice": (
        "TAX INVOICE Invoice No Invoice Date Bill To Customer GSTIN CGST SGST Grand Total",
        "TAX INVOICE Invoice Number Invoice Date Bill To Customer GSTIN IGST Grand Total",
        "GST Invoice Invoice No Seller GSTIN Buyer GSTIN Subtotal taxable value",
        "Tax invoice Sales Invoice No Invoice Date Supplier GSTIN Shipping address",
        "Commercial invoice Invoice # Invoice date Bill to Ship to Amount due",
        "Proforma invoice Invoice number Issue date Due date Billing address",
        "Invoice no Invoice date Place of supply GSTIN Taxable value Invoice total",
        "Invoice ID Account number Customer PO Payment terms Net 30 Remit to",
        "VAT invoice Invoice reference Supplier Customer Tax rate Net amount",
        "Tax invoice Original for recipient PAN HSN SAC reverse charge invoice value",
        "Sales invoice Invoice number Item description Quantity Unit price Total",
        "Invoice Invoice date Due date Balance due Purchase order Customer GSTIN",
    ),
    "receipt": (
        "PAYMENT RECEIPT Receipt No Receipt Date GSTIN CGST SGST Total Paid",
        "Retail receipt Receipt number Cashier Store Sale Total Amount Tendered",
        "Payment receipt Receipt ID Receipt date Amount received Payment method",
        "Cash receipt Transaction ID Cash received Change due Thank you",
        "Card payment receipt Merchant Terminal authorization approval amount paid",
        "Sales receipt Store Till Transaction number Date Subtotal Tax Total",
        "Purchase receipt Order paid Payment received Card payment Total charged",
        "Point of sale POS receipt Cashier Receipt no Date Time Items Qty Total",
        "Restaurant receipt Table Server Payment tip Receipt number Total paid",
        "Store receipt Receipt date Register Sale debit card account change",
        "Receipt GSTIN Subtotal Total Tax Total Paid mode of payment UPI",
        "Receipt Receipt No Receipt Date Cash Card paid Thank you for shopping",
    ),
}


def train_classifier(examples: Iterable[tuple[str, str]]) -> Pipeline:
    """Fit a balanced two-class baseline from text and document-type pairs."""
    records = [(text.strip(), label) for text, label in examples if text.strip()]
    if {label for _, label in records} != set(SEED_EXAMPLES):
        raise ValueError("Training requires non-empty invoice and receipt examples")
    texts, labels = zip(*records, strict=True)
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")),
            (
                "logistic",
                LogisticRegression(C=24, max_iter=500, class_weight="balanced"),
            ),
        ]
    )
    return model.fit(texts, labels)


@lru_cache(maxsize=4)
def load_classifier(model_path: Path | None = None) -> Pipeline:
    """Load a trusted local training artifact, or fit the built-in examples."""
    if model_path is None:
        return train_classifier(
            (text, label) for label, texts in SEED_EXAMPLES.items() for text in texts
        )
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or set(model.classes_) != set(SEED_EXAMPLES):
        raise ValueError(
            "Classifier artifact must be a fitted invoice/receipt pipeline"
        )
    return model


class ClassifyStage:
    """Set the predicted document type and model confidence."""

    def __init__(self, model: Pipeline | None = None) -> None:
        self.model = model if model is not None else load_classifier()

    def run(self, ctx: DocContext) -> DocContext:
        """Classify a recognized document, abstaining when it has no model features."""
        features = self.model.named_steps["tfidf"].transform([ctx.text])
        if features.nnz == 0:
            ctx.document_type = None
            ctx.classification_confidence = Decimal(0)
            return ctx

        probabilities = self.model.named_steps["logistic"].predict_proba(features)[0]
        index = int(probabilities.argmax())
        ctx.document_type = str(self.model.classes_[index])
        ctx.classification_confidence = Decimal(str(probabilities[index]))
        return ctx
