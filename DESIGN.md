# Design

How the service fits together. The reasoning and measurements behind each
choice are in `DECISIONS.md`.

## 1. Purpose and assumptions

For compliance, a reviewer must find each person named in a scanned document
on its page, so the core output is **each name with its page and bounding
box**; fuzzy matching and question answering (RAG) reuse the same OCR output.
The task fixes the API, not the operating context, so these assumptions
drive the defaults (open questions for the business owner:
`docs/decisions-detail.md` §2):

| Topic | Assumption | Consequence |
|---|---|---|
| Volume, latency | ~1,000 PDFs/hour, ~2 pages each, peaks higher; extraction is interactive | Synchronous API on one core now; jobs and workers at scale (§4) |
| Privacy, cost | Personal data stays in-house; no per-page fees | Local open-source models on CPU; external APIs opt-in |
| Accuracy | A missed name costs more than a slow one | Most accurate NER; a reviewer checks every box in the viewer |

## 2. Components

```mermaid
flowchart LR
  R["app/api<br/>thin routers · audit viewer"] -- calls --> S["app/services<br/>Extraction · Ingestion<br/>QuestionAnswering"]
  S -- depends on --> P["app/domain/ports<br/>Protocols"]
  A["app/adapters<br/>Tesseract · spaCy trf · MiniLM<br/>Chroma · LLM clients"] -. implements .-> P
  C["container.py<br/>built once at startup"] -- builds and injects --> S
  C -- builds --> A
```

Routers validate input, call one service method and map the result to the
contract. Services depend only on Protocols, so tests use fakes and any tool
is replaced by writing an adapter.

## 3. Request flows

**Shared front (extract and ingest).** Validate the upload (size, `%PDF-`,
page count, pixel budget) → render every page at 200 DPI in grayscale →
Tesseract words with pixel boxes and line ids → boxes converted to PDF
points → page text built from the words, with a character → word map. NER
runs on that text, so a `PERSON` span maps to exactly the words of that
occurrence: repeated names keep separate boxes, and no word from elsewhere
on the page is merged in. At most two documents are processed at once.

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
    X->>N: page text (built from the words)
    N-->>X: PERSON spans → words → one box per line
  end
  X-->>C: extracted_names + fuzzy_matches (normalised, score ≥ 0.90)
```

**Ingest and ask.** Chunks of ~500 characters per page → batch embeddings →
Chroma, with content-hash ids and (file, page) metadata. The LLM reply
follows a JSON schema enforced by the provider and validated again;
`sources` come from metadata, so the model only picks excerpt numbers.

```mermaid
flowchart LR
  Q["question"] --> E["embed"] --> V["top-5 chunks"]
  V -- none --> N["not in the documents"]
  V --> L["LLM: rules + numbered excerpts<br/>JSON {found, answer, excerpts}"]
  L -- found --> A["answer + sources of<br/>the cited excerpts"]
  L -- not found --> N
```

## 4. Scaling to 1,000+ PDFs per hour

1,000 PDFs/hour ≈ 0.6 pages/s. Measured per page on one CPU core: OCR
≈ 0.43 s, NER ≈ 0.08 s, so the average load is under one core; peaks, long
documents and memory decide the sizing.

- **Asynchronous jobs:** the API stores the file, enqueues a job and returns
  its id; clients poll or get a callback.
- **Worker pool:** one model copy per worker; with `trf` (~3 GB) memory
  limits workers per machine, so `lg` (~1.2 GB) or a shared GPU inference
  server are the levers.
- **Shared vector database** (Qdrant); idempotent retries from content-hash
  ids; queue depth and per-stage latency drive autoscaling.

## 5. Technology choices and alternatives

Defaults were compared with their alternatives in the `eval/` benchmark.

| Stage | Choice | Main alternative and why not by default |
|---|---|---|
| OCR | Tesseract 5 | docTR/PaddleOCR: heavier; cloud OCR: cost, data leaves |
| NER | spaCy `trf` | `lg`: missed 1 of 55 names; LLM: no character spans |
| Fuzzy | max of `ratio`, `token_sort` | `partial`/`token_set`: reward substrings |
| Embeddings | all-MiniLM-L6-v2 | bge-small: same hit rate here, slower to load |
| Vector store | Chroma, embedded | Qdrant: needed once several workers share it |
| LLM | Pluggable; Ollama locally | API models: better answers, cost, data leaves |
| Whole page | OCR + NER | One vision-language model: its boxes are generated, not measured; kept as fallback (§7) |

## 6. Failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Bad or hostile upload | Content, size, page, pixel checks first → 400 / 413 |
| Burst of uploads | Two documents at once, others 503 + `Retry-After` |
| OCR hangs or is slow | Per-page timeout → 500; per-document budget → 413 |
| NER misses a name | Most accurate model; boxes in the viewer; `eval/` |
| Vector store fails | Bounded retries → 503; writes before deleting |
| LLM slow, down or unreadable | Timeout and retries → 503 |
| LLM answers beyond the context | Prompt rules, text as data, `found` flag |

## 7. Routing between models

A cheap path by default, escalation when a signal says it is not enough;
each decision and its cost are logged, so thresholds are tuned with `eval/`.

- **Questions:** rules (length, entities, comparison or multi-document cues)
  send look-ups to a small local model and multi-part questions to a larger
  one; escalate when the small model refuses although retrieval scored high.
- **Documents:** pages with low OCR confidence are re-read by a stronger OCR
  or a VLM, and its names re-anchored to OCR word boxes.
