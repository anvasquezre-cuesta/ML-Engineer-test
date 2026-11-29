# Design

> Draft written before implementation; it is revised as each part lands.
> The reasoning and measurements behind every choice are in `DECISIONS.md`.

## 1. Purpose

Scanned documents mention people. For compliance, a reviewer must be able to
find each name on the page and check it against other records, so the core
output is **each person's name with its page and bounding box**. Fuzzy
matching against a requested list and question answering (RAG) reuse the same
OCR output.

### Assumptions and requirements

The task fixes the API, not the operating context, so these are assumptions
to confirm with the business owner. Each one drives a default.

| Topic | Assumption | Consequence |
|---|---|---|
| Volume | ~1,000 PDFs/hour, ~2 pages each, peaks several times higher | Average load fits one core; peaks and memory size the workers (§5) |
| Latency | Extraction is interactive: a few seconds for short documents. Answers may take longer | Synchronous API now; asynchronous jobs for long documents at scale (§5) |
| Compute | CPU only, no GPU | Models chosen and measured on CPU |
| Privacy | Documents hold personal data (KYC, contracts) and must not leave the infrastructure | Open-source models running locally by default; external APIs are opt-in |
| Accuracy | A missed name costs more than a slow one | Most accurate NER by default; a reviewer checks every box |
| Cost | No per-page or per-token fees by default | Tesseract, spaCy, MiniLM, Chroma and a local LLM |

**Questions for the business owner:** real document mix (scan quality,
languages, handwriting, photos); peak volume and latency targets per
endpoint; whether any data may go to an external API, and under which
agreement; what a reviewer does with a missed or a wrong name; how long
documents and vectors are kept, and who may query them.

**Configurations by business constraint.** The OCR, NER and LLM choices are
`Settings` values, with no code change. The deployment column (§5) and the
low-confidence OCR fallback (§8) are architecture, not settings.

| Priority | OCR | NER | LLM | Deployment |
|---|---|---|---|---|
| Low latency | 150 DPI | `en_core_web_lg` | Small local model | More workers per machine (less memory each) |
| Maximum accuracy (default) | 200 DPI; stronger OCR for low-confidence pages (§8) | `en_core_web_trf` | Larger model, local or API | ~3 GB per worker |
| Private / on-premises | Tesseract | Local spaCy | Ollama or vLLM through the OpenAI-compatible adapter | Nothing leaves the network |
| High volume | 200 DPI | `trf`, or `lg` if memory-bound | Shared inference server | Queue + worker pool + shared vector database (§5) |

## 2. Components

```mermaid
flowchart TB
  subgraph API["app/api — thin routers"]
    R1["POST /api/extract"]
    R2["POST /api/ingest"]
    R3["POST /api/ask"]
  end
  subgraph SVC["app/services"]
    S1["ExtractionService<br/>uses OCR + NER"]
    S2["IngestionService<br/>uses OCR + Embedder + Store"]
    S3["QuestionAnsweringService<br/>uses Embedder + Store + LLM"]
  end
  subgraph PORTS["app/domain/ports.py — Protocols"]
    P1["OcrEngine · PersonNameRecognizer · Embedder · VectorStore · LlmClient"]
  end
  subgraph AD["app/adapters"]
    A1["Tesseract · spaCy trf · MiniLM · Chroma · Anthropic / OpenAI-compatible"]
  end
  C["container.py<br/>builds adapters and services once at startup"]
  API -- calls --> SVC
  SVC -- depends on --> PORTS
  AD -. implements .-> PORTS
  C -- creates --> AD
  C -- injects into --> SVC
```

Services also use pure functions with no I/O: `page_text`, `name_locator`,
`name_matching`, `chunking`.

Routers validate input, call one service method and map the result. Services
depend only on Protocols, so they are tested with fakes and any tool can be
replaced by writing an adapter. Cross-cutting modules: `config.py` (all
settings, `DOCINT_*` environment variables), `domain/errors.py` (domain
exceptions) with `api/error_handlers.py` (their HTTP status codes),
`logging_config.py` (JSON logs with a request id).

## 3. Request flows

**Shared front (extract and ingest).** Validate the upload (size, `%PDF-`,
opens as PDF, page and pixel limits) → render **every** page at 200 DPI in grayscale →
Tesseract returns words with pixel boxes and line ids → convert boxes to PDF
points → build each page's text with a character → word map.

```mermaid
sequenceDiagram
  participant C as Client
  participant X as ExtractionService
  participant O as OcrEngine
  participant N as PersonNameRecognizer
  C->>X: PDF bytes + names
  loop every page (0-based)
    X->>O: page image
    O-->>X: words, boxes (pt), line ids
    X->>X: page text + char→word map
    X->>N: page text
    N-->>X: PERSON spans (start, end)
    X->>X: span → words → one box per line
  end
  X->>X: normalise + max(ratio, token_sort_ratio) ≥ 0.90
  X-->>C: extracted_names + fuzzy_matches
```

**Ingest.** OCR as above → chunks of ~500 characters per page, cut at
whitespace, 15 % overlap → batch embeddings → `upsert` into Chroma with id
`<sha256(file)>:<page>:<index>` and metadata (file, page) → `chunks_stored`.

```mermaid
sequenceDiagram
  participant C as Client
  participant Q as QuestionAnsweringService
  participant E as Embedder
  participant V as VectorStore
  participant L as LlmClient
  C->>Q: question
  Q->>E: embed question
  Q->>V: top-5 chunks
  alt nothing retrieved
    Q-->>C: "not in the documents", sources = []
  else chunks found
    Q->>L: rules + numbered context (timeout, retries)
    L-->>Q: JSON {found, answer, excerpts}
    alt found
      Q-->>C: answer + sources of the cited excerpts (metadata)
    else not found
      Q-->>C: "not in the documents", sources = []
    end
  end
```

## 4. Locating names

The NER runs on text the service built from the OCR words, so each character
range is known to belong to one word. A `PERSON` span therefore identifies
exactly the words of that occurrence, and their boxes are merged (one box per
line). Repeated names get separate boxes, titles stay out, and words from
elsewhere on the page can never be merged in. Searching for the name string
again, the alternative, picks wrong occurrences and breaks on OCR spelling
differences.

## 5. Scaling to 1,000+ PDFs per hour

1,000 PDFs/hour ≈ 0.28 PDF/s ≈ 0.6 pages/s at two pages per PDF. Measured per
page on one CPU core: OCR ≈ 0.43 s, NER ≈ 0.08 s, so the average load is under
one core. Peaks, long documents and memory decide the sizing.

- **Asynchronous ingestion.** The API stores the file in object storage,
  enqueues a job and returns a job id; clients poll or receive a callback.
  The API stays stateless and responsive.
- **Worker pool.** Workers pull jobs and process pages in parallel, one model
  copy per worker process. With `trf` a worker needs ~3 GB of RAM, so memory,
  not CPU, limits workers per machine; the `lg` model (~1.2 GB) or a shared
  GPU inference server are the levers.
- **Separate vector database** (Qdrant) shared by all workers; batched
  embeddings.
- **Idempotency** from content-hash ids: retried jobs do not duplicate data.
- **Back-pressure and observability:** queue depth, per-stage latency and
  error rates drive autoscaling and alerts. Today a single process already
  refuses work beyond two documents at once (503 with `Retry-After`).

## 6. Technology choices and alternatives

| Stage | Choice | Main alternative and why not by default |
|---|---|---|
| OCR | Tesseract 5 | docTR/PaddleOCR: better on poor scans, heavier; cloud OCR: per-page cost, data leaves the infrastructure |
| NER | spaCy `en_core_web_trf` | `lg`: lighter, missed 1 of 55; LLM: no character spans, may invent names |
| Fuzzy | `max(ratio, token_sort_ratio)` | `partial`/`token_set`: reward substrings |
| Embeddings | all-MiniLM-L6-v2 | bge-small: same hit rate here, slower to load |
| Vector store | Chroma, embedded | Qdrant: needed once several workers share it |
| LLM | Pluggable; Ollama locally | API models: better answers, cost and data egress |

**Why not one vision-language model for everything?** A VLM can read the page
and list people, and some return coordinates, but those coordinates are
generated text: approximate, not traceable to measured pixels, and not
reproducible. OCR boxes are measured, cheap and keep data local. VLMs are
stronger on photos, handwriting and poor scans, which motivates the hybrid in
§8.

## 7. Failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Upload is not a PDF, empty, corrupt or encrypted | Validated by content before processing → 400 |
| Oversized file or "PDF bomb" page | Size cap from `Content-Length` before the body is read (chunked → 411), exact file cap while reading, page count and pixel budget → 413 |
| Burst of uploads | At most two documents processed at once; the rest get 503 with `Retry-After`; `/health` runs outside the busy thread pool |
| OCR hangs or returns garbage | Per-page timeout → 500 naming the page; total reading time per document capped → 413; mean confidence logged per document (per page at debug level) for monitoring |
| NER misses or invents a name | Most accurate model by default; reviewer sees every box in the audit viewer; measured in `eval/` |
| Similar names cross the threshold | Score returned; all candidate pairs listed for the reviewer |
| Same document ingested twice | Content-hash ids + `upsert` |
| Embedding model changed with documents already stored | The collection records its model; a mismatch stops the service at startup |
| Vector store unavailable | Bounded retries, then `VectorStoreError` → 503; re-ingest writes before deleting, so a failure never loses a document |
| LLM slow or down | Timeout + retries on transient errors → 503 with a clear message |
| LLM answers beyond the context | Rules in the prompt; `sources` built from retrieval metadata; the model only picks excerpt numbers, checked against those it was given |
| LLM says "not found" in its own words | The reply is JSON with a `found` flag, so refusals do not depend on wording; an unreadable reply → 503 |
| Prompt injection inside a document | Document text marked as data in the prompt |

## 8. Routing between models

The same pattern applies on both sides: a cheap path by default and
escalation when a signal says it is not enough.

- **Questions.** A light classifier (rules first: length, number of entities,
  comparison or multi-document cues) sends simple look-ups to a small local
  model and multi-part or cross-document questions to a larger model.
  Escalate when the small model refuses although retrieval returned
  high-scoring chunks.
- **Documents.** Pages whose mean OCR confidence falls below a threshold are
  re-processed with a stronger OCR or a vision-language model, and the names
  it finds are re-anchored to OCR word boxes so boxes stay measurable.
- The routing decision and its cost are logged so thresholds can be tuned
  with the `eval/` benchmark.
