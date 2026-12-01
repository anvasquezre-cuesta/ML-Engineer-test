# Running the service

How to run, configure, test and evaluate the implementation. The design is in
[`DESIGN.md`](DESIGN.md), the reasoning behind each choice in
[`DECISIONS.md`](DECISIONS.md).

Two ways to run it: [with Docker](#with-docker) (nothing to install besides
Docker) or [locally](#locally) (faster, uses the host's GPU for the LLM on a
Mac).

## With Docker

```bash
docker compose up -d --build
```

This starts three containers: the service on port 8000, Ollama (a local LLM
server), and a one-off container that downloads the LLM model (`qwen2.5:3b`,
about 2 GB) and exits. The first build downloads the Python dependencies and
models and takes several minutes; the image is about 4.3 GB.

- `GET http://localhost:8000/health` answers once the models are loaded
  (about 15 seconds after the container starts).
- `/api/ask` answers 503 until the model download has finished
  (`docker compose logs -f ollama-model`).
- Ingested documents and the LLM model are kept in Docker volumes across
  restarts. `docker compose down` stops everything; `docker compose down -v`
  also deletes the volumes.

**Memory.** The service needs about 4 GB (the spaCy transformer model is most
of it) and `qwen2.5:3b` about 2.5 GB, which fits Docker Desktop's default
8 GB. With more memory, a larger model answers better:

```bash
OLLAMA_MODEL=qwen2.5:7b docker compose up -d
```

On macOS the LLM runs on the CPU inside Docker, so answers take a few
seconds.

## Locally

### Prerequisites

| Tool | Why | Install (macOS) |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python 3.12 and the dependencies | `brew install uv` |
| Tesseract 5 with English, Spanish, German and French data | OCR | `brew install tesseract tesseract-lang` (Debian/Ubuntu: `apt install tesseract-ocr tesseract-ocr-spa tesseract-ocr-deu tesseract-ocr-fra`); with English only, set `DOCINT_OCR_LANGUAGE=eng` |
| Ollama (optional) | Local LLM for `/api/ask` | `brew install ollama` |

### Start

```bash
uv sync --extra dev        # creates .venv with Python 3.12; includes the spaCy model
uv run uvicorn app.main:app --reload
```

`uv sync` installs everything from `uv.lock`, including the spaCy model
`en_core_web_trf` (no separate `spacy download` step). The first start
downloads the embedding model from Hugging Face (about 90 MB) and takes about
10 seconds to load the models.

For `/api/ask`, run a local LLM in another terminal:

```bash
ollama serve
ollama pull qwen2.5:7b     # about 4.7 GB; the service's default model
```

Without an LLM the service still starts: extraction and ingestion work, and
questions answer 503 with a message saying the model is unavailable.

## Configuration

Every setting is an environment variable starting with `DOCINT_`, also read
from a `.env` file. [`.env.example`](.env.example) lists all of them with
their defaults and a comment each; invalid values stop the service at startup
with a message naming the setting.

The LLM provider is a setting:

| Provider | Settings |
|---|---|
| Local Ollama (default) | Nothing; or `DOCINT_LLM_MODEL=qwen2.5:3b` for a smaller model |
| OpenAI | `DOCINT_LLM_BASE_URL=https://api.openai.com/v1`, `DOCINT_LLM_API_KEY`, `DOCINT_LLM_MODEL` (e.g. `gpt-5.4-mini`), `DOCINT_LLM_OUTPUT_LIMIT_FIELD=max_completion_tokens` |
| Any other OpenAI-compatible server (vLLM, LM Studio...) | `DOCINT_LLM_BASE_URL`, `DOCINT_LLM_MODEL`, and `DOCINT_LLM_API_KEY` if it needs one |
| Anthropic | `DOCINT_LLM_PROVIDER=anthropic`, `DOCINT_LLM_API_KEY`, `DOCINT_LLM_MODEL`, and `DOCINT_LLM_MAX_OUTPUT_TOKENS=4096` |

The reply's JSON structure is enforced by the provider (structured output).
For an OpenAI-compatible server that does not support JSON-schema output,
set `DOCINT_LLM_STRUCTURED_OUTPUT=false`; replies are validated either way.

## Using the API

Interactive documentation: `http://localhost:8000/docs`. Audit viewer (upload
a PDF, see every name boxed on its page): `http://localhost:8000/viewer`.

```bash
# Names with page and bounding box (PDF points, top-left origin), and fuzzy matches
curl -F pdf_file=@sample_pdfs/meeting_minutes.pdf \
     -F 'names=[{"first_name": "Thomas", "last_name": "Müller"}, {"first_name": "Kevin", "last_name": "OBrien"}]' \
     http://localhost:8000/api/extract

# Index documents for questions
for pdf in sample_pdfs/*.pdf; do
  curl -F pdf_file=@"$pdf" http://localhost:8000/api/ingest
done

# Ask; sources are "<file> (page N)", pages numbered from 0
curl -H 'Content-Type: application/json' \
     -d '{"question": "Who was promoted to Vice President of Engineering?"}' \
     http://localhost:8000/api/ask
```

`names` is optional. `/api/ingest` answers `"status": "no_text"` with
`chunks_stored: 0` when OCR finds no text (a blank scan). Errors come back as JSON with a `detail` message: 400 for
a file that is not a usable PDF, 413 for one over the size, page or pixel
limits or the reading-time budget, 422 for an invalid request, 500 if OCR
fails on a page, 503 when the LLM or the vector store is unavailable, and 503
with a `Retry-After` header when two documents are already being processed
(`DOCINT_MAX_CONCURRENT_DOCUMENTS`). Every response carries an
`X-Request-ID` header that also appears in the service's JSON logs.

## Tests

```bash
uv run pytest -m "not e2e"                  # fast suite with fake models, ~2 s
uv run pytest -m "e2e and not llm"          # real OCR, NER, embeddings and Chroma on the sample PDFs, ~30 s
uv run pytest -m llm                        # also calls the local LLM; skipped if Ollama is not running
uv run ruff check . && uv run ruff format --check .
```

CI (`.github/workflows/ci.yml`) runs lint, the fast suite, and the end-to-end
tests that do not need an LLM.

## Test playground

A local page that exercises every endpoint of a running service (local or
Docker) and checks the answers against validated expectations:

```bash
uv run python -m tools.playground                                  # service at http://localhost:8000
uv run python -m tools.playground --target http://localhost:8001   # another one
# open http://localhost:8765 and press "Run all checks" (~1.5–4 min, mostly the LLM)
```

| Tab | Checks |
|---|---|
| Extract | A sample or any PDF: names with their boxes drawn on the pages; for the samples, every name against the 55 hand-labelled occurrences and every box inside its page |
| Fuzzy | 14 requested names (accents, order, case, titles, typos) with the match and score measured on the service, including three known limits |
| Ingest & Ask | Ingestion of the samples (2 / 5 / 5 chunks) and of a blank scan (`no_text`); the 24 benchmark questions, judged by the rules of `eval/run_answers.py` |
| Synthetic | The saved synthetic benchmark (`eval/run_synthetic.py`: intervals, box IoU, breakdowns, missed names); any generated document run live with its labelled boxes drawn next to the service's |
| Robustness | 17 checks of the error contract (400, 404, 413, 422), request ids, blank scans, idempotent re-ingestion, and back-pressure (a burst gets 503 with `Retry-After` while `/health` stays fast) |
| Log | Every call with its status, time and request id, to find it in the service's logs |

Question answering is reported as WARN, not FAIL, when it is below 100 % but
at or above the weakest benchmarked model (`qwen2.5:3b`, 22 of 24). The
playground is a developer tool: the service does not import it and the
Docker image does not contain it.

The page holds no expected values; its server reads each one from where it
is defined, so changing a check means changing its source:

| To change | Edit | Also used by |
|---|---|---|
| Labelled names on the sample pages | `tests/sample_name_labels.py` | end-to-end tests, `eval/run_extraction.py` |
| Benchmark questions and their key facts | `eval/data/questions.json` | `eval/run_retrieval.py`, `eval/run_answers.py` |
| WARN baseline for answers | re-run `eval/run_answers.py` (the weakest model in `eval/results/answers.json`) | `eval/RESULTS.md` |
| Fuzzy cases | `tools/playground/fuzzy_cases.json` | — |
| Expected chunks per sample, preset names, time and box tolerances | `tools/playground/expectations.json` | — |
| Upload, names and question limits | the service's `Settings` defaults and `app/models/schemas.py` | the service |

The error checks themselves (`ROBUSTNESS_CHECKS` in
`tools/playground/static/index.html`) are code, like a test. The rule that
judges an answer (`judgeAnswer`) is the same as `is_correct` in
`eval/run_answers.py`; a change to one must be made in the other.

## Evaluation

```bash
uv sync --extra dev --group eval            # adds the alternative spaCy models
uv run python -m eval.run_extraction        # one script per stage; see eval/README.md
uv run python -m eval.report                # rewrites eval/RESULTS.md
```

What is measured and how to read it: [`eval/README.md`](eval/README.md).
Latest results: [`eval/RESULTS.md`](eval/RESULTS.md).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `uv sync` picks another Python | An active conda or system environment. Create the environment with `uv venv --managed-python`, then `uv sync --extra dev` |
| `TesseractNotFoundError` at startup | Tesseract is not installed or not on `PATH` |
| Requests reach a different service on port 8000 | A local `uvicorn` and the Docker service both bound port 8000; stop one of them |
| `/api/ask` answers 503 | The LLM is not running, or the model is not pulled yet (`ollama list`) |
| Startup fails: "holds vectors from ..." | `DOCINT_EMBEDDING_MODEL` differs from the model that built the stored collection. Use that model, or set a new `DOCINT_VECTOR_COLLECTION_NAME` and re-ingest |
| The Docker service restarts or is killed | Not enough memory for the service plus the model; use `qwen2.5:3b` or raise Docker's memory limit |
