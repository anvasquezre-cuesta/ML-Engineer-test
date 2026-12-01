# Code map

The service code, grouped by what each file is for. Every file has one job
and a module docstring that says what it is. The layering (routers →
services → ports ← adapters, wired in `container.py`) is in
[`DESIGN.md` §2](../DESIGN.md#2-components).

Suggested reading order: **start-up**, then one flow end to end
(**extraction** is the core), then **RAG**.

## Start-up and wiring

| File | What it does |
|---|---|
| `main.py` | Builds the FastAPI app: logging, middleware, routers, error handlers |
| `config.py` | `Settings`: every tunable value, read from `DOCINT_*` variables |
| `container.py` | Composition root: builds adapters and services once and injects them |
| `logging_config.py` | Structured logs and the per-request id |
| `timing.py` | `elapsed_ms` helper for log lines |

## HTTP layer — `api/`

| File | What it does |
|---|---|
| `extract.py` | `POST /api/extract` |
| `rag.py` | `POST /api/ingest` and `POST /api/ask` |
| `health.py`, `viewer.py` | `GET /health`; `GET /viewer` (serves `static/viewer.html`) |
| `uploads.py`, `request_size_limit.py` | Upload size limits (per file, and per request before the body is read) |
| `dependencies.py` | Hands routers the objects built at start-up |
| `error_handlers.py` | Maps domain exceptions to HTTP status codes |
| `../models/schemas.py` | The fixed API contract (unchanged from the task) |

## Extraction flow — `services/`

`POST /api/extract` → `extraction.py`, which runs three steps:

| Step | File | What it does |
|---|---|---|
| 1. OCR | `document_ocr.py` | PDF bytes → OCR pages with word boxes in PDF points |
| | `pdf_pages.py` | Validates the PDF and renders each page to an image |
| | `image_cleanup.py` | Median filter on the page image before OCR |
| | `coordinates.py` | Image pixels → PDF points |
| 2. Names | `name_extraction.py` | Finds every person name with its page and box |
| | `page_text.py` | Page text built from OCR words, remembering where each word is |
| | `name_locator.py` | Maps each recognised name back to its OCR words and boxes |
| | `person_titles.py` | Titles (Dr., Prof.…) that are not part of a name; shared with matching |
| 3. Matching | `name_matching.py` | Fuzzy match of found names against the requested names |

`work_limiter.py` caps how many documents are processed at once (503 when
busy); both flows use it.

## RAG flow — `services/`

| Endpoint | File | What it does |
|---|---|---|
| `/api/ingest` | `ingestion.py` | OCR (same `document_ocr.py`) → chunks → embeddings → vector store |
| | `chunking.py` | Overlapping chunks that never cut a word |
| `/api/ask` | `question_answering.py` | Retrieve → prompt → LLM → answer with sources |
| | `prompting.py` | Prompt text, reply schema and sources from cited excerpts |

## Domain — `domain/`

| File | What it does |
|---|---|
| `ports.py` | The interfaces (Protocols) services depend on |
| `models.py` | Internal data types shared by services and adapters |
| `errors.py` | Domain exceptions |

## Adapters — `adapters/` (one per external library)

| Port | Adapter |
|---|---|
| OCR | `tesseract_ocr.py` |
| Person names | `spacy_ner.py` |
| Embeddings | `st_embedder.py` (sentence-transformers) |
| Vector store | `chroma_store.py` |
| LLM | `openai_compatible_llm.py`, `anthropic_llm.py`, `unconfigured_llm.py` (when none is set) |

## Where the skeleton's files went

The task's `app/services/*_service.py` stubs suggested module-level functions
that take a file path. Implemented as written they need global models
(singletons) and a temporary file per upload, and `bbox_service` would search
for each name's text again, which picks the wrong occurrence of a repeated
name. Each stub's job is kept, as services with injected dependencies
([`decisions-detail.md` §1](../docs/decisions-detail.md#1-architecture)):

| Skeleton file | Replaced by |
|---|---|
| `services/ocr_service.py` | `services/document_ocr.py`, `services/pdf_pages.py`, `services/coordinates.py`, `adapters/tesseract_ocr.py` |
| `services/ner_service.py` | `services/name_extraction.py`, `adapters/spacy_ner.py` |
| `services/bbox_service.py` | `services/page_text.py`, `services/name_locator.py` |
| `services/fuzzy_service.py` | `services/name_matching.py` |
| `services/embedding_service.py` | `adapters/st_embedder.py` |
| `services/vector_service.py` | `adapters/chroma_store.py` |
| `services/rag_service.py` | `services/chunking.py`, `services/ingestion.py`, `services/prompting.py`, `services/question_answering.py`, `adapters/*_llm.py` |

## Outside `app/`

| Folder | What | In the Docker image |
|---|---|---|
| `tests/` | Fast tests with fakes (`fakes.py`) and `e2e` tests with the real models | No |
| `eval/` | Benchmark: sample PDFs and synthetic scans ([README](../eval/README.md)) | No |
| `tools/playground/` | Checks a running service over HTTP ([RUNNING.md](../RUNNING.md#test-playground)) | No |
