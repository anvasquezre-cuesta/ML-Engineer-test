"""Benchmark name extraction and boxes on the synthetic scanned PDFs.

Runs the service's own OCR and name extractor (default settings) over the
documents written by ``eval.synthetic.generate`` and compares them with
``labels.json``:

- occurrence precision / recall / F1, with 95 % Wilson intervals for P and R
  and a document-level bootstrap interval for F1;
- two ways of comparing names: ``strict`` (the exact text the API returns)
  and ``normalised`` (the fuzzy matcher's normalisation: case, accents,
  punctuation), so OCR accent loss is visible on its own;
- box agreement: labelled and returned boxes of the same name on the same
  page are paired by IoU; mean IoU and share at IoU >= 0.5 and >= 0.75;
- breakdowns by degradation level, template and hard-case tag, and the
  missed and invented names, to see where the errors are.

Usage::

    uv run python -m eval.synthetic.generate   # once (needs the eval group)
    uv run python -m eval.run_synthetic
"""

import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from app.config import Settings
from app.container import build_document_ocr, build_name_extractor
from app.domain.models import Box, LocatedName
from app.services.name_matching import normalize_name
from app.timing import elapsed_ms
from eval.measurement import write_results
from eval.metrics import (
    DetectionCounts,
    bootstrap_f1_interval,
    box_iou,
    compare_occurrences,
    match_boxes,
    percentile,
    share_at_least,
    wilson_interval,
)
from eval.run_extraction import count_occurrences
from eval.synthetic.generate import LABELS_FILE_NAME, OUTPUT_DIR

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261130
IOU_THRESHOLDS = (0.5, 0.75)
DECIMALS = 3

NAME_FORMS: dict[str, Callable[[str], str]] = {
    "strict": lambda name: name,
    "normalised": normalize_name,
}


def read_labels() -> dict[str, Any]:
    """Read ``labels.json``.

    Raises:
        FileNotFoundError: if the dataset has not been generated yet.
    """
    labels_path = OUTPUT_DIR / LABELS_FILE_NAME
    if not labels_path.exists():
        raise FileNotFoundError(
            f"{labels_path} not found: run `uv run python -m eval.synthetic.generate` first"
        )
    return json.loads(labels_path.read_text(encoding="utf-8"))


def box_from_json(box: dict[str, float]) -> Box:
    """Turn a ``{"x", "y", "width", "height"}`` dict back into a ``Box``."""
    return Box(x=box["x"], y=box["y"], width=box["width"], height=box["height"])


def counts_summary(counts: DetectionCounts) -> dict[str, Any]:
    """P / R / F1 with their Wilson intervals and the raw counts."""
    precision_interval = wilson_interval(
        counts.true_positives, counts.true_positives + counts.false_positives
    )
    recall_interval = wilson_interval(
        counts.true_positives, counts.true_positives + counts.false_negatives
    )
    return {
        "precision": round(counts.precision, DECIMALS),
        "precision_95": [
            round(precision_interval.low, DECIMALS),
            round(precision_interval.high, DECIMALS),
        ],
        "recall": round(counts.recall, DECIMALS),
        "recall_95": [round(recall_interval.low, DECIMALS), round(recall_interval.high, DECIMALS)],
        "f1": round(counts.f1, DECIMALS),
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
    }


def box_summary(ious: list[float | None]) -> dict[str, Any]:
    """Mean IoU and shares over the labelled boxes that got a matching box."""
    matched = [iou for iou in ious if iou is not None]
    summary: dict[str, Any] = {"labelled_boxes": len(ious), "matched_boxes": len(matched)}
    if matched:
        summary["mean_iou"] = round(sum(matched) / len(matched), DECIMALS)
        for threshold in IOU_THRESHOLDS:
            summary[f"share_iou_{threshold}"] = round(share_at_least(matched, threshold), DECIMALS)
    return summary


def score_page(
    occurrences: list[dict[str, Any]], located: list[LocatedName], name_form: Callable[[str], str]
) -> tuple[DetectionCounts, list[bool], list[str], list[float | None]]:
    """Compare one page's labels with what the service found on it.

    Args:
        occurrences: the labelled occurrences on this page.
        located: the service's located names on this page.
        name_form: how names are compared (exact or normalised).

    Returns:
        The counts; for each occurrence whether it was found; the invented
        names; and the IoU of every labelled box (``None`` if unmatched).
    """
    expected = Counter(name_form(occurrence["name"]) for occurrence in occurrences)
    found = Counter({name_form(name): count for name, count in count_occurrences(located).items()})
    counts = compare_occurrences(expected, found)

    # The first k occurrences of a name count as found when it was found k times.
    remaining_found = Counter(found)
    occurrence_found: list[bool] = []
    for occurrence in occurrences:
        name = name_form(occurrence["name"])
        occurrence_found.append(remaining_found[name] > 0)
        remaining_found[name] -= 1
    invented = list((found - expected).elements())

    labelled_boxes_by_name: dict[str, list[Box]] = defaultdict(list)
    for occurrence in occurrences:
        for box in occurrence["boxes_pt"]:
            labelled_boxes_by_name[name_form(occurrence["name"])].append(box_from_json(box))
    returned_boxes_by_name: dict[str, list[Box]] = defaultdict(list)
    for located_name in located:
        returned_boxes_by_name[name_form(located_name.name)].append(located_name.box_pt)
    ious: list[float | None] = []
    for name, labelled_boxes in labelled_boxes_by_name.items():
        ious.extend(match_boxes(labelled_boxes, returned_boxes_by_name.get(name, [])))

    return counts, occurrence_found, invented, ious


def summarise_groups(
    records: Iterable[dict[str, Any]], group_key: str, name_form: str
) -> dict[str, Any]:
    """Sum page records by ``group_key`` (``degradation`` or ``template``)."""
    counts_by_group: dict[str, DetectionCounts] = defaultdict(lambda: DetectionCounts(0, 0, 0))
    ious_by_group: dict[str, list[float | None]] = defaultdict(list)
    for record in records:
        counts_by_group[record[group_key]] += record["counts"][name_form]
        ious_by_group[record[group_key]].extend(record["ious"][name_form])
    return {
        group: {**counts_summary(counts), "boxes": box_summary(ious_by_group[group])}
        for group, counts in counts_by_group.items()
    }


def tag_recall(occurrence_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Recall per hard-case tag, strict and normalised; ``plain`` = no tag."""
    found_by_tag: dict[str, Counter[str]] = defaultdict(Counter)
    for record in occurrence_records:
        for tag in record["tags"] or ["plain"]:
            found_by_tag[tag]["occurrences"] += 1
            for name_form in NAME_FORMS:
                found_by_tag[tag][name_form] += int(record["found"][name_form])
    return {
        tag: {
            "occurrences": tally["occurrences"],
            **{
                f"recall_{name_form}": round(tally[name_form] / tally["occurrences"], DECIMALS)
                for name_form in NAME_FORMS
            },
        }
        for tag, tally in sorted(found_by_tag.items(), key=lambda item: -item[1]["occurrences"])
    }


def main() -> None:
    """Run the benchmark and write ``eval/results/synthetic.json``."""
    labels = read_labels()
    settings = Settings(_env_file=None)
    document_ocr = build_document_ocr(settings)
    name_extractor = build_name_extractor(settings)

    page_records: list[dict[str, Any]] = []
    occurrence_records: list[dict[str, Any]] = []
    invented_names: list[dict[str, Any]] = []
    counts_per_document: dict[str, list[DetectionCounts]] = {form: [] for form in NAME_FORMS}
    ms_per_page: list[float] = []

    for document in labels["documents"]:
        print(f"{document['file']} ...", file=sys.stderr)
        pdf_bytes = (OUTPUT_DIR / document["file"]).read_bytes()
        started_at = time.perf_counter()
        pages = document_ocr.read(pdf_bytes)
        located = name_extractor.extract(pages)
        ms_per_page.extend([elapsed_ms(started_at) / len(pages)] * len(pages))

        document_counts = {form: DetectionCounts(0, 0, 0) for form in NAME_FORMS}
        for page_number in range(document["page_count"]):
            page_occurrences = [
                occurrence
                for occurrence in document["occurrences"]
                if occurrence["page"] == page_number
            ]
            page_located = [name for name in located if name.page_number == page_number]
            record: dict[str, Any] = {
                "degradation": document["degradation"],
                "template": document["template"],
                "counts": {},
                "ious": {},
            }
            found_by_form: dict[str, list[bool]] = {}
            for form_name, name_form in NAME_FORMS.items():
                counts, found, invented, ious = score_page(
                    page_occurrences, page_located, name_form
                )
                record["counts"][form_name] = counts
                record["ious"][form_name] = ious
                document_counts[form_name] += counts
                found_by_form[form_name] = found
                if form_name == "strict":
                    invented_names.extend(
                        {"name": name, "file": document["file"], "page": page_number}
                        for name in invented
                    )
            page_records.append(record)

            for index, occurrence in enumerate(page_occurrences):
                # What the service returned over this name, to see how it went wrong.
                overlapping = sorted(
                    {
                        name.name
                        for name in page_located
                        if any(
                            box_iou(box_from_json(box), name.box_pt) > 0
                            for box in occurrence["boxes_pt"]
                        )
                    }
                )
                occurrence_records.append(
                    {
                        "name": occurrence["name"],
                        "tags": occurrence["tags"],
                        "file": document["file"],
                        "page": page_number,
                        "degradation": document["degradation"],
                        "found": {form: found_by_form[form][index] for form in NAME_FORMS},
                        "returned_here": overlapping,
                    }
                )
        for form_name in NAME_FORMS:
            counts_per_document[form_name].append(document_counts[form_name])

    overall: dict[str, Any] = {}
    for form_name in NAME_FORMS:
        total = sum(counts_per_document[form_name], DetectionCounts(0, 0, 0))
        f1_interval = bootstrap_f1_interval(
            counts_per_document[form_name], BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
        )
        all_ious = [iou for record in page_records for iou in record["ious"][form_name]]
        overall[form_name] = {
            **counts_summary(total),
            "f1_95": [round(f1_interval.low, DECIMALS), round(f1_interval.high, DECIMALS)],
            "boxes": box_summary(all_ious),
            "by_degradation": summarise_groups(page_records, "degradation", form_name),
            "by_template": summarise_groups(page_records, "template", form_name),
        }

    missed = [record for record in occurrence_records if not record["found"]["strict"]]
    results = {
        "dataset": {
            "seed": labels["seed"],
            "documents": len(labels["documents"]),
            "pages": sum(document["page_count"] for document in labels["documents"]),
            "occurrences": len(occurrence_records),
            "scan_dpi": labels["scan_dpi"],
        },
        "settings": {"ocr_render_dpi": settings.ocr_render_dpi, "ner_model": settings.ner_model},
        "ms_per_page_p50": round(percentile(ms_per_page, 50)),
        "ms_per_page_p95": round(percentile(ms_per_page, 95)),
        "overall": overall,
        "by_tag": tag_recall(occurrence_records),
        "missed_count": len(missed),
        "missed": missed,
        "invented_count": len(invented_names),
        "invented": invented_names,
    }
    path = write_results("synthetic", results)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
