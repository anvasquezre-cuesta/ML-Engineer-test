"""Write ``eval/RESULTS.md`` from the JSON files in ``eval/results/``.

Only formats what the ``run_*`` scripts measured; it computes nothing new,
so the report can be regenerated at any time without re-running models.

Usage::

    uv run python -m eval.report
"""

from typing import Any

from eval.measurement import EVAL_DIR, read_results


def markdown_table(header: list[str], rows: list[list[Any]]) -> str:
    """Format a Markdown table; every cell is converted with ``str``."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def run_note(document: dict[str, Any]) -> str:
    """One line saying when and where a result file was produced."""
    return f"_Run {document['run_at']} on {document['machine']}._"


def extraction_section() -> str:
    """Name extraction: OCR resolution x NER model."""
    document = read_results("extraction")
    rows = [
        [
            config["config"] + (f" ({config['preset']})" if config["preset"] else ""),
            config["precision"],
            config["recall"],
            config["f1"],
            f"{config['true_positives']} / {config['false_positives']} / "
            f"{config['false_negatives']}",
            f"{config['ocr_ms_per_page_p50']} / {config['ocr_ms_per_page_p95']}",
            f"{config['ner_ms_per_page_p50']} / {config['ner_ms_per_page_p95']}",
            config["load_ms"],
            config["peak_memory_mb"],
        ]
        for config in document["results"]
    ]
    table = markdown_table(
        [
            "Configuration",
            "Precision",
            "Recall",
            "F1",
            "TP / FP / FN",
            "OCR ms/page p50 / p95",
            "NER ms/page p50 / p95",
            "Load ms",
            "Peak MB",
        ],
        rows,
    )
    error_lines = []
    for config in document["results"]:
        for error in config["errors"]:
            error_lines.append(
                f"- `{config['config']}`, {error['file']} page {error['page']}: "
                f"missed {error['missed'] or '-'}; extra {error['extra'] or '-'}"
            )
    return "\n\n".join(
        [
            "## 1. Name extraction (OCR resolution x NER model)",
            "55 hand-labelled name occurrences on the 5 sample pages "
            "(`tests/sample_name_labels.py`). Command: `python -m eval.run_extraction`.",
            run_note(document),
            table,
            "Errors per configuration (names as extracted):",
            "\n".join(error_lines) or "None.",
        ]
    )


def fuzzy_section() -> str:
    """Fuzzy matching: scorers x thresholds."""
    document = read_results("fuzzy")
    results = document["results"]
    threshold = results["configured_threshold"]
    rows = []
    for scorer in results["scorers"]:
        configured = scorer["at_configured_threshold"]
        best = scorer["best"]
        rows.append(
            [
                scorer["scorer"],
                configured["precision"],
                configured["recall"],
                configured["f1"],
                best["threshold"],
                best["f1"],
            ]
        )
    table = markdown_table(
        [
            "Scorer",
            f"Precision @ {threshold}",
            f"Recall @ {threshold}",
            f"F1 @ {threshold}",
            "Best threshold",
            "Best F1",
        ],
        rows,
    )
    service = results["scorers"][0]
    error_lines = [
        f"- {error['error']}: `{error['extracted_name']}` / `{error['requested_name']}` "
        f"({error['case']}, score {error['score']})"
        for error in service["errors_at_configured_threshold"]
    ]
    return "\n\n".join(
        [
            "## 2. Fuzzy matching (scorer x threshold)",
            f"{results['pair_count']} labelled name pairs "
            f"({results['same_person_count']} same person), `eval/data/name_pairs.csv`. "
            "Thresholds swept from 0.80 to 0.95. Command: `python -m eval.run_fuzzy`.",
            run_note(document),
            table,
            f"Errors of the service's scorer at {threshold}:",
            "\n".join(error_lines) or "None.",
        ]
    )


def retrieval_section() -> str:
    """Retrieval: embedding model x chunk size."""
    document = read_results("retrieval")
    rows = [
        [
            config["config"],
            config["chunk_count"],
            config["hit_at_1"],
            config["hit_at_3"],
            config["hit_at_5"],
            config["mrr"],
            f"{config['query_ms_p50']} / {config['query_ms_p95']}",
            config["peak_memory_mb"],
            f"{config['answerable_top_similarity_min']} - "
            f"{config['answerable_top_similarity_max']}",
            max(config["unanswerable_top_similarities"]),
        ]
        for config in document["results"]
    ]
    table = markdown_table(
        [
            "Configuration",
            "Chunks",
            "hit@1",
            "hit@3",
            "hit@5",
            "MRR",
            "Query ms p50 / p95",
            "Peak MB",
            "Top similarity, answerable (min - max)",
            "Top similarity, unanswerable (max)",
        ],
        rows,
    )
    return "\n\n".join(
        [
            "## 3. Retrieval (embedding model x chunk size)",
            "Answerable questions of `eval/data/questions.json`; a chunk is relevant when it "
            "comes from the right file and contains the evidence quote. Overlap is 15 % of "
            "the chunk size. Command: `python -m eval.run_retrieval`.",
            run_note(document),
            table,
            "When the highest similarity of an unanswerable question is above the lowest of "
            "an answerable one, no similarity threshold can separate them.",
        ]
    )


def answers_section() -> str:
    """Answering: local LLMs, with and without provider-enforced JSON."""
    document = read_results("answers")
    results = document["results"]
    rows = [
        [
            model["model"],
            "provider-enforced schema" if model["structured_output"] else "prompt only",
            f"{model['answerable_correct']} / {model['answerable_count']}",
            f"{model['unanswerable_correct']} / {model['unanswerable_count']}",
            model["unreadable_count"],
            model["cold_start_ms"],
            f"{model['answer_ms_p50']} / {model['answer_ms_p95']}",
            model["prompt_tokens_mean"],
            model["answer_tokens_mean"],
            model["sources_per_answer_mean"],
            model["source_precision_mean"],
        ]
        for model in results["models"]
    ]
    table = markdown_table(
        [
            "Model",
            "JSON reply",
            "Answerable correct",
            "Unanswerable correct",
            "Unreadable replies",
            "Cold start ms",
            "Answer ms p50 / p95",
            "Prompt tokens (mean)",
            "Answer tokens (mean)",
            "Sources per answer (mean)",
            "Source precision (mean)",
        ],
        rows,
    )
    error_lines = [
        f"- `{model['model']}`, "
        f"{'enforced' if model['structured_output'] else 'prompt only'}: "
        f'"{answer["question"]}" -> "{answer["answer"]}"'
        for model in results["models"]
        for answer in model["answers"]
        if not answer["correct"]
    ]
    return "\n\n".join(
        [
            "## 4. Answering (local LLMs through Ollama, and an OpenAI model)",
            f"Retrieval as in the service: `{results['embedding_model']}`, "
            f"{results['chunk_size_chars']}-character chunks, top {results['retrieval_top_k']}. "
            "Token counts as reported by the server. Source precision: share of cited "
            "sources that are the page holding the answer. "
            "Command: `python -m eval.run_answers`.",
            run_note(document),
            table,
            "Wrong answers:",
            "\n".join(error_lines) or "None.",
        ]
    )


def interval_text(pair: list[float]) -> str:
    """Format a ``[low, high]`` interval."""
    return f"[{pair[0]}, {pair[1]}]"


def synthetic_group_table(strict_groups: dict[str, Any], normalised_groups: dict[str, Any]) -> str:
    """One row per degradation level or template: P / R / F1 and box agreement."""
    rows = [
        [
            group,
            f"{strict['precision']} {interval_text(strict['precision_95'])}",
            f"{strict['recall']} {interval_text(strict['recall_95'])}",
            strict["f1"],
            normalised_groups[group]["f1"],
            strict["boxes"].get("mean_iou", "-"),
            f"{strict['boxes']['matched_boxes']} / {strict['boxes']['labelled_boxes']}",
        ]
        for group, strict in strict_groups.items()
    ]
    return markdown_table(
        [
            "",
            "Precision strict [95 %]",
            "Recall strict [95 %]",
            "F1 strict",
            "F1 normalised",
            "Mean IoU",
            "Boxes matched",
        ],
        rows,
    )


def synthetic_section() -> str:
    """Name extraction and boxes on the synthetic scanned PDFs."""
    document = read_results("synthetic")
    results = document["results"]
    dataset = results["dataset"]
    strict = results["overall"]["strict"]
    normalised = results["overall"]["normalised"]
    overall_rows = [
        [
            name_form,
            f"{totals['precision']} {interval_text(totals['precision_95'])}",
            f"{totals['recall']} {interval_text(totals['recall_95'])}",
            f"{totals['f1']} {interval_text(totals['f1_95'])}",
            f"{totals['true_positives']} / {totals['false_positives']} / "
            f"{totals['false_negatives']}",
        ]
        for name_form, totals in (("strict", strict), ("normalised", normalised))
    ]
    boxes = strict["boxes"]
    tag_rows = [
        [tag, row["occurrences"], row["recall_strict"], row["recall_normalised"]]
        for tag, row in results["by_tag"].items()
    ]
    return "\n\n".join(
        [
            "## 5. Name extraction on synthetic scans (labels with exact boxes)",
            f"{dataset['documents']} generated documents, {dataset['pages']} pages, "
            f"{dataset['occurrences']} name occurrences (seed {dataset['seed']}), scanned at "
            f"{dataset['scan_dpi']} DPI with three degradation levels; service defaults "
            f"(`{results['settings']['ner_model']}`, {results['settings']['ocr_render_dpi']} DPI). "
            "**strict** compares the exact text the API returns; **normalised** uses the fuzzy "
            "matcher's normalisation (case, accents, punctuation). Intervals are 95 %: Wilson for "
            "precision and recall, document bootstrap for F1. Commands: "
            "`python -m eval.synthetic.generate`, then `python -m eval.run_synthetic`.",
            run_note(document),
            markdown_table(
                ["Names compared", "Precision", "Recall", "F1", "TP / FP / FN"], overall_rows
            ),
            f"Boxes: {boxes['matched_boxes']} of {boxes['labelled_boxes']} labelled line boxes "
            f"got a box of the same name; their mean IoU is {boxes['mean_iou']}, "
            f"{boxes['share_iou_0.5']} have IoU >= 0.5 and {boxes['share_iou_0.75']} >= 0.75. "
            f"Time per page p50 / p95: {results['ms_per_page_p50']} / "
            f"{results['ms_per_page_p95']} ms.",
            "By degradation level:",
            synthetic_group_table(strict["by_degradation"], normalised["by_degradation"]),
            "By template:",
            synthetic_group_table(strict["by_template"], normalised["by_template"]),
            "Recall by hard case (an occurrence can have several tags; `plain` has none):",
            markdown_table(["Tag", "Occurrences", "Recall strict", "Recall normalised"], tag_rows),
            f"{results['missed_count']} occurrences missed and {results['invented_count']} names "
            "invented (strict); the full lists are in `eval/results/synthetic.json`.",
        ]
    )


def main() -> None:
    """Write ``eval/RESULTS.md``."""
    sections = [
        "# Evaluation results",
        "Generated by `python -m eval.report` from `eval/results/*.json`; "
        "see `eval/README.md` for what each number means. Do not edit by hand.",
        extraction_section(),
        fuzzy_section(),
        retrieval_section(),
        answers_section(),
        synthetic_section(),
    ]
    (EVAL_DIR / "RESULTS.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
