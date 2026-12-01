"""Fast tests for the spaCy adapter, with small rule-based pipelines instead of a model.

An entity ruler registered under the name ``ner`` stands in for a trained
recogniser: it labels exactly the phrases it is given, so each test controls
which entities the adapter receives.
"""

from pathlib import Path

import spacy

from app.adapters.spacy_ner import SpacyPersonRecognizer


def rule_based_pipeline(
    tmp_path: Path, language: str, patterns: list[dict[str, str]]
) -> SpacyPersonRecognizer:
    """A recogniser over a saved pipeline whose ``ner`` component labels ``patterns``."""
    pipeline = spacy.blank(language)
    ruler = pipeline.add_pipe("entity_ruler", name="ner")
    ruler.add_patterns(patterns)
    pipeline_path = tmp_path / f"rules_{language}"
    pipeline.to_disk(pipeline_path)
    return SpacyPersonRecognizer(model_name=str(pipeline_path))


def texts_of_spans(recognizer: SpacyPersonRecognizer, text: str) -> list[str]:
    return [text[span.start : span.end] for span in recognizer.find_person_spans(text)]


def test_english_person_label_is_a_person(tmp_path: Path) -> None:
    recognizer = rule_based_pipeline(
        tmp_path,
        "en",
        [
            {"label": "PERSON", "pattern": "Robert Chen"},
            {"label": "ORG", "pattern": "Stanford University"},
        ],
    )

    text = "Robert Chen joined Stanford University."
    assert texts_of_spans(recognizer, text) == ["Robert Chen"]


def test_per_label_of_non_english_models_is_a_person(tmp_path: Path) -> None:
    # Spanish, German, French and multilingual spaCy pipelines label people PER.
    recognizer = rule_based_pipeline(
        tmp_path,
        "es",
        [
            {"label": "PER", "pattern": "María González"},
            {"label": "LOC", "pattern": "Madrid"},
        ],
    )

    text = "María González firmó el contrato en Madrid."
    assert texts_of_spans(recognizer, text) == ["María González"]
