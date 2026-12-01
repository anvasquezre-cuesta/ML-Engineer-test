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
| `run_synthetic.py` | How well are names found and boxed on many varied scans, and where does it fail? | 60 generated scanned documents, 95 pages, 1,217 name occurrences with exact boxes (`synthetic/generate.py`, seed 20261130) | Service defaults; breakdown by degradation level (clean / mild / strong), template (memo, minutes, form, report) and hard case (accents, wrapped, titles, possessives, tables, two columns…) |
| `run_answers.py` | Which local LLM answers correctly and refuses when it should? | Same questions | `qwen2.5:3b`, `qwen2.5:7b` through Ollama, `gpt-5.4-mini` through OpenAI (only when `DOCINT_LLM_API_KEY` is set) and `claude-haiku-5-5` through Anthropic (only when `ANTHROPIC_API_KEY` is set), each with the reply's JSON schema enforced by the server and with the prompt alone |

Metrics:

- **Extraction:** precision, recall and F1 over name occurrences per page (a
  name wrapped over two lines counts once); the names missed or invented.
  Box positions are not scored on the samples (reviewed in the audit
  viewer, bounded by the end-to-end tests); they are scored on the
  synthetic set.
- **Synthetic scans:** the same occurrence counts, compared **strict** (the
  exact text the API returns) and **normalised** (the fuzzy matcher's
  normalisation: case, accents, punctuation; the gap is what OCR does to
  accents). 95 % intervals: Wilson for precision and recall, a bootstrap
  over documents for F1 (names of one document are not independent).
  **Box IoU:** labelled and returned boxes of the same name on the same page
  are paired one to one by overlap; mean IoU and share at IoU >= 0.5 / 0.75
  over the labelled boxes that got a box.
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
uv run python -m eval.synthetic.generate  # ~15 s; writes synthetic/out/ (git-ignored)
uv run python -m eval.run_synthetic  # ~1.5 min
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

## How the synthetic scans are made

`synthetic/generate.py` fills four templates (memo, meeting minutes, a
due-diligence form, a report with a table and two columns) with `Faker`
names from nine European locales, plus injected hard cases: apostrophes
(`O'Brien`), surnames that are English words (`Park`, `Rose`), double
surnames with a hyphen, titles, possessives, names in lists, form fields
and table cells, and names wrapped over two lines. It places every word
itself, so it knows where each one is; the label box of a name is the ink
of the whole words it touches, one box per line (the service's rule),
measured on a 300 DPI render. Each page is then rasterised at 150 DPI and
degraded (clean; mild: lower contrast, blur, noise; strong: more of each
and JPEG quality 30) into an image-only PDF. The same seed always gives the
same files; they are regenerated, not committed. The **Synthetic** tab of
the test playground shows the saved run and draws labels and service boxes
for any generated document.

## Limits

- **Small data.** 5 pages, 65 pairs, 24 questions. The numbers compare
  options on these documents; they do not promise accuracy on other
  documents. One question is about 6 % of hit@k.
- **No held-out set.** Thresholds and chunk sizes were chosen on the same
  data they are scored on.
- **Pairs written knowing the scorers.** `name_pairs.csv` includes on purpose
  the cases each scorer is expected to fail (nicknames, names one letter
  apart). Read it as a check of known behaviour, not an unbiased estimate.
- **Synthetic data is made by us.** Four templates, names limited to
  Latin-1 letters (the standard PDF fonts), a quarter of the documents in a
  monospaced font, no rotation, skew or warping (they would make the boxes
  inexact), and hard cases far more frequent than in real documents. The
  numbers locate weaknesses and compare options; they are not an estimate
  of accuracy on real scans.
- **Load times are with a warm disk cache** (models already downloaded and
  recently read); a cold container start is slower.
- **Not run** (argued in `DESIGN.md` §5 and in the options not built in
  `DECISIONS.md`): clean-up only on pages that read badly, cloud OCR, deep-learning OCR, vision-language models,
  LLM-based NER, hybrid BM25 retrieval and rerankers (cost, data leaving the
  infrastructure, or setup time for little expected gain on clean typed
  scans; retrieval is already saturated on 12 chunks). API LLMs are run:
  `gpt-5.4-mini` and `claude-haiku-5-5` are in the answering benchmark when
  their keys are set.
