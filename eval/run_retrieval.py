"""Benchmark retrieval: embedding model x chunk size, on the sample PDFs.

For each configuration, ingests the three sample PDFs with the service's
ingestion service into a throwaway Chroma store, then searches every
question in ``eval/data/questions.json``. A retrieved chunk is relevant when
it comes from the right file and contains the question's evidence quote.
Reports hit@1/3/5, MRR, query time, embedding model load time, peak memory,
and the top similarity of answerable vs unanswerable questions (to check
whether a similarity threshold could tell them apart).

Each configuration runs in its own subprocess, so peak memory and load time
are not affected by the previous one.

Usage::

    uv run python -m eval.run_retrieval            # every configuration
    uv run python -m eval.run_retrieval --config minilm-500
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import Settings
from eval.measurement import peak_memory_mb, write_results
from eval.metrics import hit_at_k, percentile, reciprocal_rank
from eval.rag_fixtures import build_indexed_store, first_relevant_rank, load_questions

# Overlap as a share of the chunk size, the same 15 % as the service default (75 / 500).
CHUNK_OVERLAP_SHARE = 0.15
# Ranks reported as hit@k; the largest one is how many chunks are retrieved.
HIT_AT_K = (1, 3, 5)

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE_SMALL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class RetrievalConfig:
    """One combination of embedding model and chunk size."""

    embedding_model: str
    chunk_size_chars: int


CONFIGURATIONS: dict[str, RetrievalConfig] = {
    "minilm-300": RetrievalConfig(MINILM, 300),
    "minilm-500": RetrievalConfig(MINILM, 500),
    "minilm-800": RetrievalConfig(MINILM, 800),
    "bge-small-300": RetrievalConfig(BGE_SMALL, 300),
    "bge-small-500": RetrievalConfig(BGE_SMALL, 500),
    "bge-small-800": RetrievalConfig(BGE_SMALL, 800),
}


def elapsed_ms_since(started_at: float) -> float:
    """Milliseconds since ``started_at`` (a ``time.perf_counter()`` value)."""
    return (time.perf_counter() - started_at) * 1000


def run_configuration(config_name: str) -> dict[str, Any]:
    """Measure one configuration in this process and return its results."""
    config = CONFIGURATIONS[config_name]
    settings = Settings(
        _env_file=None,
        embedding_model=config.embedding_model,
        chunk_size_chars=config.chunk_size_chars,
        chunk_overlap_chars=round(config.chunk_size_chars * CHUNK_OVERLAP_SHARE),
    )
    questions = load_questions()
    top_k = max(HIT_AT_K)

    with tempfile.TemporaryDirectory() as store_directory:
        started_at = time.perf_counter()
        embedder, vector_store, chunk_count = build_indexed_store(settings, Path(store_directory))
        load_and_ingest_ms = elapsed_ms_since(started_at)

        query_ms: list[float] = []
        ranks: list[int | None] = []
        answerable_top_similarity: list[float] = []
        unanswerable_top_similarity: list[float] = []
        missed_questions: list[str] = []
        for question in questions:
            query_started_at = time.perf_counter()
            retrieved = vector_store.search(embedder.embed_query(question.question), top_k)
            query_ms.append(elapsed_ms_since(query_started_at))

            top_similarity = round(retrieved[0].similarity, 3)
            if not question.answerable:
                unanswerable_top_similarity.append(top_similarity)
                continue
            answerable_top_similarity.append(top_similarity)
            rank = first_relevant_rank(retrieved, question)
            ranks.append(rank)
            if rank is None:
                missed_questions.append(question.question)

    hits = {
        f"hit_at_{k}": round(sum(hit_at_k(rank, k) for rank in ranks) / len(ranks), 3)
        for k in HIT_AT_K
    }
    return {
        "config": config_name,
        "embedding_model": config.embedding_model,
        "chunk_size_chars": config.chunk_size_chars,
        "chunk_count": chunk_count,
        "answerable_question_count": len(ranks),
        **hits,
        "mrr": round(sum(reciprocal_rank(rank) for rank in ranks) / len(ranks), 3),
        "missed_questions": missed_questions,
        "answerable_top_similarity_min": min(answerable_top_similarity),
        "answerable_top_similarity_max": max(answerable_top_similarity),
        "unanswerable_top_similarities": unanswerable_top_similarity,
        "query_ms_p50": round(percentile(query_ms, 50), 1),
        "query_ms_p95": round(percentile(query_ms, 95), 1),
        "load_and_ingest_ms": round(load_and_ingest_ms),
        "peak_memory_mb": peak_memory_mb(),
    }


def run_in_subprocess(config_name: str) -> dict[str, Any]:
    """Run one configuration in a fresh Python process and return its results.

    Raises:
        subprocess.CalledProcessError: if the configuration fails.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "eval.run_retrieval", "--config", config_name],
        check=True,
        capture_output=True,
        text=True,
    )
    # The result is the last line; libraries may print warnings before it.
    return json.loads(completed.stdout.strip().splitlines()[-1])


def main() -> None:
    """Run one configuration (``--config``) or all of them and save the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=sorted(CONFIGURATIONS))
    arguments = parser.parse_args()

    if arguments.config:
        print(json.dumps(run_configuration(arguments.config)))
        return

    results = []
    for config_name in CONFIGURATIONS:
        print(f"running {config_name} ...", file=sys.stderr)
        results.append(run_in_subprocess(config_name))
    path = write_results("retrieval", results)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
