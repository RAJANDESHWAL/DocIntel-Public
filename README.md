# DocIntel

DocIntel is a self-hosted workspace for turning invoices and receipts into structured data. Upload a PDF, scanned PDF, JPG, or PNG, review the extracted values against the rendered pages, and approve the document for Excel, CSV, or JSON export.

DocIntel reads native PDF text with PyMuPDF and uses PaddleOCR for scans and images. It classifies invoices and receipts with TF-IDF and logistic regression, extracts fields and line items, and checks dates, GSTIN checksums, CGST/SGST/IGST, and total arithmetic using `Decimal`. Duplicate matching combines exact keys, page hashes, and local sentence embeddings. Field corrections update validation and keep an audit history.

## Architecture

```mermaid
flowchart LR
    UI["React review workspace"] <-->|"Uploads, job status, previews, corrections"| API["FastAPI and JWT"]
    API --> DB[("PostgreSQL")]
    API --> Files[("Private local storage")]
    Beat["Celery Beat"] --> Redis[("Redis broker")] --> Worker["Celery worker"]
    DB -->|"Pending documents"| Worker
    Files -->|"Original file"| Worker

    subgraph Pipeline
        direction LR
        Prep["Preprocess"] --> OCR["Native text or OCR"] --> Classify["Classify"] --> Extract["Extract"] --> Validate["Validate"] --> Dedupe["Duplicate check"]
    end

    Worker --> Prep
    Dedupe -->|"Results and review evidence"| DB
    Prep -->|"Rendered pages"| Files
    API --> Export["Approved CSV, XLSX, and JSON"]
```

Each pipeline stage implements `run(ctx: DocContext) -> DocContext`. The extraction stage selects an invoice or receipt plugin. The worker commits all results for a document in one transaction. PostgreSQL stores the durable job queue, extraction results, and correction history.

Field evidence contains `value`, `confidence`, `bbox`, and `page`. Bounding boxes use normalized `[x1, y1, x2, y2]` coordinates and pages are one-based. The API serializes monetary values as strings to preserve exact decimals.

## Run with Docker Compose

1. Copy `.env.example` to `.env`. Set a unique `POSTGRES_PASSWORD` and a random `DOCINTEL_JWT_SECRET` of at least 32 bytes.
2. Run `docker compose up --build` from the project root.
3. Open [DocIntel](http://localhost:5173) and create a local account. Try a file from [data/samples](data/samples). API documentation is at [localhost:8000/docs](http://localhost:8000/docs).

Compose applies the migrations and starts PostgreSQL, Redis, the API, the scheduler, the worker, and the frontend. A fresh worker cache may download weights on the first scan or duplicate check. Inference runs locally and Compose persists the model caches.

## Run locally without Docker

Use Python 3.11, Node.js 22.12 or later in the 22.x series, PostgreSQL 16, and Redis 7. Create a PostgreSQL database and user and set their connection details and the JWT secret in `.env`. The native defaults use `localhost:5432` for PostgreSQL and `localhost:6379` for Redis.

On Ubuntu 24.04, install the native OpenCV dependencies `libgl1`, `libglib2.0-0t64`, and `libgomp1`.

Create a virtual environment with `python -m venv .venv` and activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
python -m pip install -r backend/requirements-worker.txt -r backend/requirements-dev.txt -r ml/requirements.txt
python -m alembic -c backend/alembic.ini upgrade head
```

From the project root, run each of the following commands in a separate terminal with the virtual environment active and `PYTHONPATH` set to the absolute `backend` directory. Set it with `$env:PYTHONPATH = (Resolve-Path backend).Path` in PowerShell or `export PYTHONPATH="$PWD/backend"` on Linux.

```bash
python -m uvicorn app.main:app --port 8000
python -m celery -A app.workers.celery_app:celery worker --pool=solo
python -m celery -A app.workers.celery_app:celery beat
```

Start Vite in another terminal.

```bash
cd frontend
npm ci
npm run dev
```

Vite proxies `/api/*` to `http://127.0.0.1:8000`. Set `DOCINTEL_API_TARGET` in the frontend terminal if you use a different API address.

## API

Protected routes take `Authorization: Bearer <token>`. `POST /documents` accepts one or more multipart parts named `files`.

| Route | Purpose |
| --- | --- |
| `POST /auth/register` and `POST /auth/token` | Create an account or sign in |
| `POST /documents` and `GET /jobs/{id}` | Upload a batch and poll per-file progress |
| `GET /documents` and `GET /documents/{id}` | List, filter, and open documents with page evidence |
| `PATCH /fields/{id}` | Record a correction and revalidate |
| `POST /documents/{id}/approve` | Approve the document for export |
| `POST /export` | Download approved documents by ID in XLSX, CSV, or JSON |

## Test

```bash
python -m pytest -q backend/tests
cd frontend
npm test
npm run build
```

- Set `DOCINTEL_TEST_POSTGRES_DSN` to a development PostgreSQL SQLAlchemy URL to enable database tests. The tests use a disposable schema.
- Set `DOCINTEL_TEST_PADDLE=1` to enable real OCR tests.
- From `frontend/`, run `npx playwright install chromium` and `npm run test:e2e` with the full development app running. The test creates an account and uploads the bundled sample files.
- [GitHub Actions](.github/workflows/ci.yml) checks migrations with PostgreSQL, runs backend tests and an evaluator smoke test, validates Compose configuration, and builds and tests the frontend. The manual workflow can enable real OCR.

## Evaluation

The [evaluator](ml/evaluate.py) runs preprocessing, OCR, classification, extraction, and validation. It reports micro-averaged precision, recall, and F1 on annotated fields, plus per-field counts, classification accuracy, and seconds per page. A wrong nonempty value counts as both a false positive and a false negative. Synthetic line-item cells are scored separately.

The public [SROIE mirror](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) is scored on vendor, receipt date, and total. [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) is scored on total and subtotal when annotated. Both public subsets contain receipts only.

### Results

| Dataset | Documents / pages | Annotated fields | Precision | Recall | Field F1 | Classification accuracy | Seconds/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out synthetic GST (seed 4837) | 8 / 8 | 78 | 100.0% | 96.2% | 98.0% | 100% (8/8) | 34.86 |
| SROIE test subset (rows 10 to 13) | 4 / 4 | 12 | 40.0% | 16.7% | 23.5% | 75% (3/4) | 81.10 |
| SROIE expanded test subset (rows 40 to 63) | 24 / 24 | 72 | 41.9% | 18.1% | 25.2% | 87.5% (21/24) | 44.86 |
| CORD v2 test subset (rows 10 to 13) | 4 / 4 | 5 | 66.7% | 40.0% | 50.0% | 100% (4/4) | 29.55 |

The built-in classifier was used for all three runs. Synthetic line-item cells reached 95.7% F1 (55 of 60 labeled cells matched). The synthetic set used a held-out seed from the same template family. The public subsets show how the baseline handles different receipt layouts and annotation coverage.

Timing measures the pipeline through validation, including first-use OCR initialization with cached weights. The original three runs overlapped on a Windows 11 CPU host. The expanded SROIE run ran separately on the same host.

### Reproduce the benchmark

```bash
python ml/generate_samples.py --seed 4837 --count 8 --output-dir data/datasets/eval/synthetic
python ml/datasets.py sroie --split test --offset 10 --limit 4 --output-dir data/datasets/eval/sroie
python ml/datasets.py cord --split test --offset 10 --limit 4 --output-dir data/datasets/eval/cord
python ml/evaluate.py data/datasets/eval/synthetic/manifest.json --ocr-profile baseline --output data/datasets/eval/synthetic-report.json
python ml/evaluate.py data/datasets/eval/sroie/manifest.json --ocr-profile baseline --output data/datasets/eval/sroie-report.json
python ml/evaluate.py data/datasets/eval/cord/manifest.json --ocr-profile baseline --output data/datasets/eval/cord-report.json
```

Use `python ml/train_classifier.py --manifest <training-manifest>` to fit a separate local model. The trainer also accepts JSONL with `text` and `document_type` via `--texts`. Select a trusted artifact with `DOCINTEL_CLASSIFIER_MODEL_PATH` for native runs or `--classifier` for evaluation. Downloaded data, reports, and model artifacts are ignored by Git.

### Diagnose SROIE extraction

| Field | Normal pipeline | Known receipt type, PaddleOCR | Known receipt type, SROIE reference OCR |
| --- | ---: | ---: | ---: |
| Vendor | 8/24 | 8/24 | 14/24 |
| Receipt date | 1/24 | 1/24 | 7/24 |
| Total | 4/24 | 4/24 | 8/24 |
| **All fields** | **13/72** | **13/72** | **29/72** |

Of the 59 misses from the normal pipeline, fixing the document type recovered zero. Reference text and boxes recovered 17 misses but lost one previously correct vendor match. The remaining 42 misses point to extraction rules or differences in how the annotations define the field.

This comparison runs the unchanged pipeline, then extracts the same fields using the known receipt type with PaddleOCR and with SROIE reference text and boxes. A recovery with the known type points to classification. A recovery only with the reference points to OCR text or box geometry. A miss in all three passes remains an extraction or annotation mismatch.

```bash
python ml/datasets.py sroie --split test --offset 40 --limit 24 --output-dir data/datasets/eval/sroie-expanded
python -m ml.sroie_diagnostic data/datasets/eval/sroie-expanded/manifest.json --output data/datasets/eval/sroie-expanded-report.json
```

### Optional receipt transformer

The receipt model learns token tags for vendor, date, and total from SROIE training transcripts. It maps predictions to the original OCR boxes and supplements missing or lower-confidence rules. It uses the existing validation and review flow. The path setting is optional, and applies to the native worker.

Install the worker requirements first, then train and benchmark the model.

```bash
python -m ml.train_receipt_transformer data/datasets/eval/sroie-transformer-train.json --download 120 --base-model sentence-transformers/all-MiniLM-L6-v2
python -m ml.benchmark_receipt_transformer data/datasets/eval/sroie-expanded/manifest.json --ocr-cache data/datasets/eval/sroie-transformer-ocr --output data/datasets/eval/sroie-transformer-report.json
```

Set `DOCINTEL_RECEIPT_MODEL_PATH` to the absolute path of `ml/artifacts/receipt-transformer` and restart the native worker to opt in. Keep the checkpoint and OCR caches local.

The run used the cached pretrained MiniLM encoder, 100 SROIE training receipts, and 20 separate validation receipts. The best checkpoint reached 56.3% validation token F1. Exact field results on the 24 test receipts used the same PaddleOCR outputs for every method.

| Extractor | Correct fields | Field F1 | Vendor | Receipt date | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regex | 13/72 | 25.2% | 8/24 | 1/24 | 4/24 |
| Regex + MiniLM | 17/72 | 30.6% | 5/24 | 8/24 | 4/24 |
| MiniLM with known receipt type | 12/72 | 23.5% | 2/24 | 10/24 | 0/24 |

The hybrid gained seven date matches and lost three vendor matches. The default remains the rules-based extractor.

### OCR text accuracy

`DOCINTEL_OCR_PROFILE` selects `auto`, `baseline` (mobile models, grayscale with contrast enhancement), `color` (mobile models, color image), `tiles` (higher-resolution overlapping strips for tall receipts with boxes mapped back to the page), `server-rec` (server recognition), `server-det` (server detection), or `server` (both server models). The default `auto` uses native PDF text when available. For scanned pages it starts with contrast-enhanced PaddleOCR to classify the document, then re-reads invoice pages in color before extraction. Receipts use the first pass. If the color pass returns no text, the invoice keeps its first-pass text. Scanned invoice pages can therefore take two OCR passes. The worker downloads model weights on first use if needed.

Use the existing SROIE manifest to compare full pages. Character and word error rates use width, case, and whitespace normalization. Exact numeric matches preserve digits and separators and use an ordered alignment, so the report captures both missed and extra numbers. Use a separate OCR cache directory for each profile.

```bash
python -m ml.benchmark_ocr data/datasets/eval/sroie-expanded/manifest.json --profile baseline --offset 16 --limit 8 --ocr-cache data/datasets/eval/sroie-transformer-ocr
python -m ml.benchmark_ocr data/datasets/eval/sroie-expanded/manifest.json --profile color --offset 16 --limit 8 --ocr-cache data/datasets/eval/ocr-cache/color
```

On the six development receipts, preserving color and tiling tied on character errors. The color profile recovered four more exact numeric tokens, so it was selected for the eight-receipt holdout. SROIE covers Malaysian receipts. The results do not estimate OCR accuracy on Indian GST invoices.

| Development profile | Character error | Word error | Exact numeric recall |
| --- | ---: | ---: | ---: |
| Baseline | 15.78% | 52.06% | 164/203 |
| Color | 14.81% | 48.23% | 163/203 |
| Tiled color | 14.81% | 48.65% | 159/203 |

| Holdout profile | Character error | Word error | Exact numeric recall | Exact numeric precision |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 16.02% | 54.46% | 207/256 | 207/265 |
| Color | 14.54% | 50.74% | 210/256 | 210/271 |

Color cut 65 character edits and recovered three more exact numeric tokens. Exact vendor, date, and total matches from the existing extraction rules went from 5/24 to 3/24 on these receipts. The default uses the baseline for receipts.

The crop benchmark uses the same annotated boxes for every model. It measures recognition given a known text region. The full-page benchmark also measures detection and reading order. TrOCR starts from [Microsoft's stage-one checkpoint](https://huggingface.co/microsoft/trocr-small-stage1) and fine-tunes the final two decoder layers with the vision encoder frozen.

```bash
python -m ml.datasets sroie --split train --offset 0 --limit 32 --output-dir data/datasets/eval/ocr-train/fit
python -m ml.datasets sroie --split train --offset 48 --limit 8 --output-dir data/datasets/eval/ocr-train/dev
python -m ml.trocr_receipts train --train data/datasets/eval/ocr-train/fit/manifest.json --dev data/datasets/eval/ocr-train/dev/manifest.json --train-crops 96 --dev-crops 32
python -m ml.trocr_receipts paddle data/datasets/eval/sroie-expanded/manifest.json
python -m ml.trocr_receipts benchmark data/datasets/eval/sroie-expanded/manifest.json
```

| Recognizer on 128 annotated crops | Character error | Exact crop matches | Exact numeric recall |
| --- | ---: | ---: | ---: |
| PaddleOCR mobile | 11.88% | 74/128 | 64/81 |
| PaddleOCR server | 12.97% | 72/128 | 65/81 |
| Pretrained TrOCR | 6.78% | 104/128 | 80/81 |
| TrOCR fine-tuned at a learning rate of 0.00001 | 7.20% | 99/128 | 80/81 |

The low learning rate kept the fine-tuned checkpoint close to the pretrained model. The pretrained model still had the lowest character error and the most exact crop matches.

The full-page hybrid benchmark reruns pretrained TrOCR on PaddleOCR's detected color boxes. It uses the same eight holdout receipts and retains each box's position when rebuilding the page text.

```bash
python -m ml.benchmark_detected_trocr data/datasets/eval/sroie-expanded/manifest.json --ocr-cache data/datasets/eval/ocr-cache/color
```

| Full-page recognition on the same detected boxes | Character error | Word error | Exact numeric recall | Exact numeric precision |
| --- | ---: | ---: | ---: | ---: |
| PaddleOCR mobile | 14.54% | 50.74% | 210/256 | 210/271 |
| Pretrained TrOCR | 13.15% | 30.57% | 243/256 | 243/299 |

The hybrid benchmark is available offline. The production worker still uses PaddleOCR for scan detection and recognition.

### GST invoice field accuracy by OCR profile

The same classifier and extraction rules processed 12 synthetic Indian GST invoices. The original four came from seed 4837 and the eight additional invoices came from seed 86129. Together they cover three digital PDFs, three scanned PDFs, three JPGs, and three PNGs. Digital PDFs used their native text. All 12 invoices were correctly classified under each profile.

| OCR profile | Header fields, original 4 | Header fields, additional 8 | Header fields, all 12 | Line-item cells, all 12 |
| --- | ---: | ---: | ---: | ---: |
| Baseline PaddleOCR | 39/42 (92.9%) | 80/84 (95.2%) | 119/126 (94.4%) | 115/120 (95.8%) |
| Color PaddleOCR | 42/42 (100%) | 84/84 (100%) | 126/126 (100%) | 115/120 (95.8%) |
| PaddleOCR regions + pretrained TrOCR | 11/42 (26.2%) | 24/84 (28.6%) | 35/126 (27.8%) | 46/120 (38.3%) |
| Default automatic routing | 42/42 (100%) | 84/84 (100%) | 126/126 (100%) | 115/120 (95.8%) |

Color PaddleOCR recovered seven missing header fields, including customer names, customer GSTINs, and invoice dates. It tied the baseline on the number of exact line-item cells. Color PaddleOCR is the recommended setting for the tested invoice layouts. TrOCR remains an offline experiment. These invoices come from the same synthetic template family, so the measured accuracy applies to this benchmark. The default `auto` profile applies color OCR to scanned invoices. An explicit `DOCINTEL_OCR_PROFILE=color` applies it to all scans.

```bash
python -m ml.generate_samples --seed 4837 --count 8 --output-dir data/datasets/eval/synthetic
python -m ml.generate_samples --seed 86129 --count 16 --output-dir data/datasets/eval/synthetic-invoice-comparison
python -m ml.benchmark_invoice_accuracy data/datasets/eval/synthetic-invoice-comparison/manifest.json data/datasets/eval/synthetic/manifest.json --profile color
```

Use `--profile auto` to test the production routing. Use `--profile baseline` or `--profile trocr` to reproduce the other comparisons.

## Repository layout

| Path | Contents |
| --- | --- |
| `backend/app` | API, persistence, pipeline, and workers |
| `backend/migrations` | Alembic schema history |
| `backend/tests` | Unit and integration tests |
| `frontend` | React workspace and browser tests |
| `ml` | Synthetic generation, dataset adapters, training, and evaluation |
| `data/samples` | Bundled synthetic files and ground truth |
