# Engineering decisions

The notable decisions and trade-offs, one bullet each. Every bullet links to
its section in [`docs/decisions-detail.md`](docs/decisions-detail.md), which
holds the reasoning, the alternatives and the measurements (from prototypes
and from the `eval/` benchmark). `DESIGN.md` shows how the pieces fit
together.

## Decisions

- **Three layers behind Protocols, one composition root.** Thin routers,
  services that depend only on ports, one adapter per external tool, all
  built once at startup in `container.py`. Any tool is replaced by writing an
  adapter; fast tests inject fakes and never load a model.
  [§1](docs/decisions-detail.md#1-architecture)
- **Blocking work in the thread pool, with back-pressure.** Routes are plain
  `def`; at most two documents are processed at once and the rest get 503
  with `Retry-After`, so a burst cannot slow every request until all time
  out. `/health` runs on the event loop and answers under load.
  [§1](docs/decisions-detail.md#1-architecture)
- **One validated `Settings` class.** Every tunable value, `DOCINT_*`
  variables, checked at startup, including combinations that could never
  work (a DPI at which every page exceeds the pixel budget).
  [§2](docs/decisions-detail.md#2-configuration)
- **Uploads checked by content and cost before any work.** `%PDF-` content,
  not the extension; size from `Content-Length` before the body is read;
  page count, pixel budget per page and a reading-time budget per document
  (413). [§3](docs/decisions-detail.md#3-input-validation)
- **Tesseract at 200 DPI, grayscale, every page, English + Spanish, German
  and French.** Measured: the same text as 300 DPI, a third of the memory of
  RGB. The extra languages keep accents in names (synthetic scans: accented
  names found 0.81 of the time, 0.54 with English only) for 30–40 % more OCR
  time; a 3-pixel median filter before OCR removes scanner speckle (noisiest
  synthetic scans: recall 0.62 → 0.82, clean ones 1–3 points lower). The
  samples keep 55/55. No confidence filter: correct words can score low.
  [§4](docs/decisions-detail.md#4-ocr)
- **Boxes in PDF points, top-left origin of the page as displayed**, scaled
  from real image and page sizes: what pdf.js draws, so the viewer needs no
  conversion. [§5](docs/decisions-detail.md#5-coordinates)
- **Names are located through NER character spans, not by searching the
  name again.** The page text is built from the OCR words, so each span maps
  to exactly the words of that occurrence; repeated names keep their own
  boxes, one box per line. [§6](docs/decisions-detail.md#6-locating-each-name)
- **spaCy `en_core_web_trf`.** The only model that found all 55 labelled
  names (`lg` 54, `sm` F1 0.88); a missed name is the costly error. Its cost
  is ~3 GB of memory, which sizes the workers; `lg` is one setting away.
  Documents are assumed to be English; another language is a NER and
  embedding model setting (both `PERSON` and `PER` labels are accepted).
  [§7](docs/decisions-detail.md#7-named-entity-recognition)
- **Fuzzy score `max(ratio, token_sort_ratio)` ≥ 0.90 after normalisation**
  (case, accents, titles, punctuation). Full-string measures only, since
  substring scorers match `Ann` to `Ann Smith`; best F1 of 8 scorers; every
  pair above the threshold is returned for the reviewer.
  [§8](docs/decisions-detail.md#8-fuzzy-matching)
- **Retrieval: 500-character chunks per page, MiniLM, embedded Chroma.**
  Content-hash ids make re-ingestion idempotent and it writes before
  deleting; bounded retries; the collection records its embedding model. No
  similarity threshold decides "not found": answerable and unanswerable
  scores overlap. [§9](docs/decisions-detail.md#9-retrieval-augmented-generation)
- **Grounded answers as JSON `{found, answer, excerpts}`.** The schema is
  enforced by the provider and validated again; `sources` come from the
  metadata of the excerpts the model cites, so it can omit a source but not
  invent one. Two thin adapters (Anthropic, OpenAI-compatible), both checked
  against the real APIs, instead of an LLM framework; a local model through
  Ollama by default, so documents stay in-house. [§9](docs/decisions-detail.md#9-retrieval-augmented-generation)
- **Errors and logs.** Domain exceptions mapped to HTTP codes in one module;
  JSON logs with a request id, per-stage timings and never document text or
  names. [§10](docs/decisions-detail.md#10-errors-and-observability)
- **Tests and measurement.** Fakes keep the fast suite under two seconds;
  end-to-end tests run the real models on the sample PDFs (55 labelled
  names) locally and in CI; the `eval/` benchmark backs each default with
  numbers, and 60 synthetic scans with exact boxes (1,217 names) give 95 %
  intervals, box IoU (mean 0.93) and the weak spots by hard case. [§11](docs/decisions-detail.md#11-testing),
  [§12](docs/decisions-detail.md#12-evaluation-eval)
- **Packaging and extras.** Locked dependencies, CPU-only PyTorch on Linux,
  an offline Docker image and a compose file with Ollama; an audit viewer
  that draws the boxes on the PDF; a test playground that checks a running
  service against the validated expectations over HTTP.
  [§13](docs/decisions-detail.md#13-dependencies-and-packaging),
  [§14](docs/decisions-detail.md#14-scope-beyond-the-core)
- **Reviewed before delivery.** Each finding was reproduced, fixed and
  given a test. [§15](docs/decisions-detail.md#15-hardening-after-review)

## Considered and not built

| Option | Why not now | How it would be done |
|---|---|---|
| Client-server vector store (Qdrant, Chroma server) | One process needs no network hop | A new `VectorStore` adapter and a compose service; brings a real network timeout and lets several workers share it |
| Global concurrency limit | The two-document cap is per process | A shared limiter (Redis) or, at scale, the job queue (`DESIGN.md` §4) |
| Orientation detection | Every sample page is upright; pages with `/Rotate` are already handled | Tesseract's `osd` data (installed) detects 90/180/270°; rotate the image before OCR and map boxes back; one more Tesseract call per page |
| One-word names (`Dr. Chen`) | Allowing them adds false positives | `DOCINT_NER_MIN_NAME_WORDS=1`, or link a surname to a full name found earlier |
| Middle names and initials in matching | `Robert James Chen` vs `Robert Chen` scores 0.79 and does not match | Compare first and last names separately, tolerate middle names and initials, OCR-aware edit costs, a nickname table; each measured in `eval/`. Phonetic codes (Soundex, Metaphone) only as a measured extra: they give different surnames the same code (`Chen`, `Chan`) |
| A wrapped name as one entry | The contract gives `ExtractedName` one box | One entry per line today, so a client counts it twice; a list of boxes would need a contract change |
| The PDF's own text layer | The task's input is scanned PDFs, and a scan can carry a hidden text layer from an earlier, poorer OCR | Read the page's words from PyMuPDF (already in points, no OCR) and fall back to OCR when the layer is empty or fails a quality check, such as too few dictionary words; a second word source behind the same port, measured in `eval/` |
| Clean-up only where needed | The median filter costs 1–3 points of recall on clean scans | Read each page without it and retry with it only when the page returns few or low-confidence words; measure with `eval/run_synthetic.py`. A deep-learning OCR (docTR, PaddleOCR) is the heavier alternative for poor scans |
| Hybrid retrieval (BM25), a reranker, chunks that follow the layout | Retrieval is saturated on the samples (answer in the top 3 for 18/18); the miss found by manual testing (a person asked about by first name only) was the model, not retrieval ([§9](docs/decisions-detail.md#9-retrieval-augmented-generation)) | At scale: a chunk listing many people scores only ~0.2 against a question about one of them, so add keyword search fused with the vectors, one chunk per list entry, and a reranker; first add such questions to `eval/` to measure it |
| LLM fallback | One configured provider | A `FallbackLlmClient` wrapping two `LlmClient`s, built in `container.py` |
| pdf.js served by the service | Pinned CDN version is simpler | Serve its two files from `app/static` for air-gapped use |
| Authentication, rate limits per client, tenant isolation of `/ask`, deletion and retention of stored text, metrics and tracing | Outside the task's scope | At the gateway and in the job layer of `DESIGN.md` §4; retention needs a delete endpoint, since chunks hold personal data |

## Use of AI tools

An AI coding assistant was used during development for:

- Reviewing the task statement and the sample documents.
- Prototyping and measuring alternative models and parameters.
- Drafting boilerplate, tests, documentation, the synthetic-scan generator
  and the test playground page.
- Discussing design alternatives and their trade-offs.
- Reviewing the finished code, design and commit history before delivery
  (the findings and fixes are in
  [§15](docs/decisions-detail.md#15-hardening-after-review)).

All design decisions were made by me. Every line of code was reviewed by me,
and I can explain and modify any part of it.
