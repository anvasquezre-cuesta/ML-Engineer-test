"""Benchmark name extraction: OCR resolution x spaCy model, on the sample PDFs.

For each configuration, runs the service's own OCR and name extractor on the
three sample PDFs and compares the names found on each page with the 55
hand-labelled occurrences in ``tests/sample_name_labels.py`` (shared with the
end-to-end tests). Reports precision / recall / F1, the names missed or
invented, OCR and NER time per page (p50 / p95), model load time and peak
memory.

Each configuration runs in its own subprocess, so peak memory and load time
are not affected by the models of the previous one.

Usage::

    uv run python -m eval.run_extraction            # every configuration
    uv run python -m eval.run_extraction --config dpi200-trf
"""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.container import build_document_ocr, build_name_extractor
from app.domain.models import LocatedName, OcrPage
from app.services.name_extraction import PersonNameExtractor
from eval.measurement import peak_memory_mb, read_sample_pdfs, write_results
from eval.metrics import DetectionCounts, compare_occurrences, percentile
from tests.sample_name_labels import SAMPLE_NAME_LABELS

# Each page is timed this many times, so the percentiles have more than 5 samples.
TIMING_REPEATS = 3


@dataclass(frozen=True)
class ExtractionConfig:
    """One combination of render resolution and NER model."""

    render_dpi: int
    ner_model: str
    preset: str | None = None  # "light", "balanced" or "accurate" when it is one


CONFIGURATIONS: dict[str, ExtractionConfig] = {
    "dpi150-sm": ExtractionConfig(150, "en_core_web_sm", preset="light"),
    "dpi200-sm": ExtractionConfig(200, "en_core_web_sm"),
    "dpi200-md": ExtractionConfig(200, "en_core_web_md"),
    "dpi200-lg": ExtractionConfig(200, "en_core_web_lg", preset="balanced"),
    "dpi150-trf": ExtractionConfig(150, "en_core_web_trf"),
    "dpi200-trf": ExtractionConfig(200, "en_core_web_trf", preset="accurate"),
    "dpi300-trf": ExtractionConfig(300, "en_core_web_trf"),
}


def count_occurrences(located_names: list[LocatedName]) -> Counter[str]:
    """Count name occurrences on one page; the two lines of a wrapped name count once.

    Both segments of a wrapped name share the same text span, so unique
    (name, span) pairs are occurrences. Same rule as the end-to-end tests.
    """
    occurrences = {(located.name, located.span) for located in located_names}
    return Counter(name for name, _ in occurrences)


def elapsed_ms_since(started_at: float) -> float:
    """Milliseconds since ``started_at`` (a ``time.perf_counter()`` value)."""
    return (time.perf_counter() - started_at) * 1000


def score_pages(
    name_extractor: PersonNameExtractor, pages_by_file: dict[str, list[OcrPage]]
) -> tuple[DetectionCounts, list[dict[str, Any]]]:
    """Compare the names found on every labelled page with the labels.

    Returns:
        The summed counts, and one entry per page with its missed and extra names.
    """
    total = DetectionCounts(0, 0, 0)
    errors: list[dict[str, Any]] = []
    for (file_name, page_number), labelled in sorted(SAMPLE_NAME_LABELS.items()):
        page = pages_by_file[file_name][page_number]
        expected = Counter(labelled)
        found = count_occurrences(name_extractor.extract([page]))
        total += compare_occurrences(expected, found)
        missed = expected - found
        extra = found - expected
        if missed or extra:
            errors.append(
                {
                    "file": file_name,
                    "page": page_number,
                    "missed": dict(missed),
                    "extra": dict(extra),
                }
            )
    return total, errors


def run_configuration(config_name: str) -> dict[str, Any]:
    """Measure one configuration in this process and return its results."""
    config = CONFIGURATIONS[config_name]
    settings = Settings(
        _env_file=None, ocr_render_dpi=config.render_dpi, ner_model=config.ner_model
    )
    sample_pdfs = read_sample_pdfs()

    load_started_at = time.perf_counter()
    document_ocr = build_document_ocr(settings)
    name_extractor = build_name_extractor(settings)
    load_ms = elapsed_ms_since(load_started_at)

    ocr_ms_per_page: list[float] = []
    ner_ms_per_page: list[float] = []
    pages_by_file: dict[str, list[OcrPage]] = {}
    for _ in range(TIMING_REPEATS):
        for file_name, pdf_bytes in sample_pdfs.items():
            ocr_started_at = time.perf_counter()
            pages = document_ocr.read(pdf_bytes)
            ocr_ms_per_page.extend([elapsed_ms_since(ocr_started_at) / len(pages)] * len(pages))
            pages_by_file[file_name] = pages
            for page in pages:
                ner_started_at = time.perf_counter()
                name_extractor.extract([page])
                ner_ms_per_page.append(elapsed_ms_since(ner_started_at))

    counts, errors = score_pages(name_extractor, pages_by_file)
    word_count = sum(len(page.words) for pages in pages_by_file.values() for page in pages)
    return {
        "config": config_name,
        "render_dpi": config.render_dpi,
        "ner_model": config.ner_model,
        "preset": config.preset,
        "precision": round(counts.precision, 3),
        "recall": round(counts.recall, 3),
        "f1": round(counts.f1, 3),
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "errors": errors,
        "ocr_word_count": word_count,
        "ocr_ms_per_page_p50": round(percentile(ocr_ms_per_page, 50)),
        "ocr_ms_per_page_p95": round(percentile(ocr_ms_per_page, 95)),
        "ner_ms_per_page_p50": round(percentile(ner_ms_per_page, 50)),
        "ner_ms_per_page_p95": round(percentile(ner_ms_per_page, 95)),
        "load_ms": round(load_ms),
        "peak_memory_mb": peak_memory_mb(),
    }


def run_in_subprocess(config_name: str) -> dict[str, Any]:
    """Run one configuration in a fresh Python process and return its results.

    Raises:
        subprocess.CalledProcessError: if the configuration fails.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "eval.run_extraction", "--config", config_name],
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
    path = write_results("extraction", results)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
