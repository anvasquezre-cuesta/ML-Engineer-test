"""Generate the synthetic scanned PDFs and their labels.

Writes ``eval/synthetic/out/``: one image-only PDF per document and
``labels.json`` with, for every name occurrence, the expected name, page,
boxes (points, top-left origin, one per line) and hard-case tags. The folder
is git-ignored: the same seed always regenerates the same files.

Documents cycle through the 4 templates and the 3 degradation levels, so
every (template, level) pair gets the same number of documents.

Usage::

    uv run python -m eval.synthetic.generate              # 60 documents, default seed
    uv run python -m eval.synthetic.generate --documents 12 --seed 7
"""

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.measurement import EVAL_DIR
from eval.synthetic.content import TEMPLATES, ContentBuilder
from eval.synthetic.layout import DocumentWriter, OccurrenceLabel, label_occurrences
from eval.synthetic.names import NamePool, NameSource, make_faker_sources
from eval.synthetic.scan import DEGRADATIONS, scan_document

DEFAULT_SEED = 20261130
DEFAULT_DOCUMENT_COUNT = 60
OUTPUT_DIR = EVAL_DIR / "synthetic" / "out"
LABELS_FILE_NAME = "labels.json"
# Same resolution as the provided sample scans.
SCAN_DPI = 150
# Labels are measured on a sharper render than the scan, so they are more
# precise than what the service can see (1 px = 0.24 pt).
INK_DPI = 300
BOX_DECIMALS = 2


def document_plan(index: int) -> tuple[str, str]:
    """Return the (template, degradation level) of the document at ``index``."""
    template_names = list(TEMPLATES)
    level_names = list(DEGRADATIONS)
    template = template_names[index % len(template_names)]
    level = level_names[(index // len(template_names)) % len(level_names)]
    return template, level


def label_to_json(label: OccurrenceLabel) -> dict[str, Any]:
    """Serialise one occurrence label, rounding boxes to ``BOX_DECIMALS``."""
    return {
        "name": label.name,
        "page": label.page_number,
        "boxes_pt": [
            {field: round(value, BOX_DECIMALS) for field, value in asdict(box).items()}
            for box in label.boxes_pt
        ],
        "tags": list(label.tags),
    }


def generate_document(index: int, seed: int, names: NamePool) -> tuple[bytes, dict[str, Any]]:
    """Build, draw, label and scan one document.

    Args:
        index: position of the document in the dataset; picks the template
            and level, and is part of the random seed.
        seed: the dataset seed.
        names: the shared name pool.

    Returns:
        The scanned PDF bytes, and the document's entry for ``labels.json``.
    """
    template, level = document_plan(index)
    document_seed = seed * 1000 + index
    content = ContentBuilder(names, random.Random(document_seed))
    spec = TEMPLATES[template](content)

    vector_pdf, placed_words = DocumentWriter(spec).write()
    with vector_pdf:
        labels = label_occurrences(spec, vector_pdf, placed_words, INK_DPI)
        scanned_pdf = scan_document(
            vector_pdf, SCAN_DPI, DEGRADATIONS[level], np.random.default_rng(document_seed)
        )
        page_count = len(vector_pdf)

    file_name = f"synthetic_{index:03d}_{template}_{level}.pdf"
    entry = {
        "file": file_name,
        "template": template,
        "degradation": level,
        "page_count": page_count,
        "occurrences": [label_to_json(label) for label in labels],
    }
    return scanned_pdf, entry


def generate_dataset(
    seed: int, document_count: int, output_dir: Path, name_sources: Sequence[NameSource]
) -> Path:
    """Write ``document_count`` scanned PDFs and ``labels.json`` to ``output_dir``.

    Old generated PDFs in the folder are removed first, so the folder always
    matches ``labels.json``.

    Returns:
        The path of ``labels.json``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_pdf in output_dir.glob("synthetic_*.pdf"):
        old_pdf.unlink()

    names = NamePool(name_sources, random.Random(seed))
    documents = []
    for index in range(document_count):
        pdf_bytes, entry = generate_document(index, seed, names)
        (output_dir / entry["file"]).write_bytes(pdf_bytes)
        documents.append(entry)

    labels = {"seed": seed, "scan_dpi": SCAN_DPI, "ink_dpi": INK_DPI, "documents": documents}
    labels_path = output_dir / LABELS_FILE_NAME
    labels_path.write_text(
        json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return labels_path


def main() -> None:
    """Parse the arguments, generate the dataset and print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--documents", type=int, default=DEFAULT_DOCUMENT_COUNT)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    arguments = parser.parse_args()

    labels_path = generate_dataset(
        arguments.seed, arguments.documents, arguments.out, make_faker_sources(arguments.seed)
    )
    documents = json.loads(labels_path.read_text(encoding="utf-8"))["documents"]
    page_count = sum(document["page_count"] for document in documents)
    occurrence_count = sum(len(document["occurrences"]) for document in documents)
    print(
        f"wrote {len(documents)} documents, {page_count} pages, "
        f"{occurrence_count} name occurrences to {labels_path.parent}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
