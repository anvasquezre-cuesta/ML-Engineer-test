# Evaluation

A small, reproducible benchmark of the service's own components (the same
adapters and services the API uses, wired from `Settings`), run over
alternative models and parameters. It backs the choices in `DECISIONS.md`
(detail: `docs/decisions-detail.md` §12) with numbers. Results: [`RESULTS.md`](RESULTS.md).

## What is measured

| Script | Question it answers | Data | Configurations |
|---|---|---|---|
| `run_extraction.py` | Which OCR resolution and NER model find the names? | The 3 sample PDFs, 55 hand-labelled name occurrences (`tests/sample_name_labels.py`, shared with the end-to-end tests) | 150 / 200 / 300 DPI × spaCy `sm` / `md` / `lg` / `trf`; presets light (150 + `sm`), balanced (200 + `lg`), accurate (200 + `trf`, the service default) |
| `run_fuzzy.py` | Which scorer and threshold tell the same person from a different one? | 65 labelled name pairs (`data/name_pairs.csv`) | 8 scorers × thresholds 0.80–0.95 |
| `run_retrieval.py` | Which embedding model and chunk size retrieve the right excerpt? | 18 answerable + 6 unanswerable questions (`data/questions.json`) | MiniLM and bge-small × 300 / 500 / 800-character chunks |
| `run_answers.py` | Which local LLM answers correctly and refuses when it should? | Same questions | `qwen2.5:3b`, `qwen2.5:7b` through Ollama and `gpt-5.4-mini` through OpenAI (only when `DOCINT_LLM_API_KEY` is set), each with the reply's JSON schema enforced by the server and with the prompt alone |

Metrics:

- **Extraction:** precision, recall and F1 over name occurrences per page (a
  name wrapped over two lines counts once); the names missed or invented.
  Box positions are not scored here: they were reviewed in the audit viewer
  and are covered by the end-to-end tests.
- **Fuzzy:** precision, recall and F1 of "same person" over the pairs.
- **Retrieval:** hit@k (the relevant excerpt is in the top k), MRR (mean of
  1 / rank of the first relevant excerpt) and the top similarity of
  answerable vs unanswerable questions.
- **Answers:** an answerable question is correct when the answer mentions
  every key fact and cites the right file; an unanswerable one when the
  answer has no sources (the service recognised that the documents do not
  contain the answer). **Source precision:** the share of cited sources
  that are the page holding the answer.
- **Cost:** time per page or query (p50 / p95, nearest-rank), model load
  time, and peak process memory. Each configuration runs in its own process
  so memory and load time are its own.

## How to run

```bash
uv sync --extra dev --group eval     # adds spaCy sm / md / lg (eval only)
uv run python -m eval.run_extraction # ~1.5 min
uv run python -m eval.run_fuzzy      # instant
uv run python -m eval.run_retrieval  # ~1 min; downloads bge-small the first time
ollama serve &                       # then: ollama pull qwen2.5:3b qwen2.5:7b
uv run python -m eval.run_answers    # ~1.5 min
uv run python -m eval.report         # rewrites RESULTS.md from results/*.json
```

Each script writes `results/<name>.json` (raw numbers, committed) and
`report.py` turns them into `RESULTS.md`. A single configuration can be run
with `--config <name>` (extraction and retrieval).

## Cost of an API model

The answering benchmark records the prompt and answer size of every
question in tokens, as the server reports them. For a model priced per
million tokens (counts differ slightly between tokenizers):

```
cost per 1,000 questions = (prompt_tokens × input_price + answer_tokens × output_price) / 1,000
```

With about 790 prompt tokens and 22 answer tokens per question, input
dominates.

## Limits

- **Small data.** 5 pages, 65 pairs, 24 questions. The numbers compare
  options on these documents; they do not promise accuracy on other
  documents. One question is about 6 % of hit@k.
- **No held-out set.** Thresholds and chunk sizes were chosen on the same
  data they are scored on.
- **Pairs written knowing the scorers.** `name_pairs.csv` includes on purpose
  the cases each scorer is expected to fail (nicknames, names one letter
  apart). Read it as a check of known behaviour, not an unbiased estimate.
- **Load times are with a warm disk cache** (models already downloaded and
  recently read); a cold container start is slower.
- **Not run** (argued in `DESIGN.md` §5 and in the options not built in
  `DECISIONS.md`): cloud OCR, deep-learning OCR, vision-language models,
  LLM-based NER, hybrid BM25 retrieval and rerankers (cost, data leaving the
  infrastructure, or setup time for little expected gain on clean typed
  scans; retrieval is already saturated on 12 chunks). API LLMs are run:
  `gpt-5.4-mini` is in the answering benchmark when a key is set.
