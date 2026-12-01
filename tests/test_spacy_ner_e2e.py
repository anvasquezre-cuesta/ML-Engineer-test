"""Tests for the spaCy adapter with the real model (slow: loads ``en_core_web_trf``)."""

from pathlib import Path

import pytest
import spacy

from app.adapters.spacy_ner import SpacyPersonRecognizer
from app.config import Settings

pytestmark = pytest.mark.e2e


def test_recognizer_returns_person_spans_without_titles_in_the_model_output() -> None:
    recognizer = SpacyPersonRecognizer(model_name=Settings(_env_file=None).ner_model)
    text = "From: Margaret Thompson, CEO\nDr. Sarah Williams met Stanford University."

    spans = recognizer.find_person_spans(text)

    assert [text[span.start : span.end] for span in spans] == [
        "Margaret Thompson",
        "Sarah Williams",
    ]


def test_model_without_entity_recognizer_is_rejected(tmp_path: Path) -> None:
    blank_pipeline_path = tmp_path / "blank_en"
    spacy.blank("en").to_disk(blank_pipeline_path)

    with pytest.raises(ValueError, match="has no 'ner' component"):
        SpacyPersonRecognizer(model_name=str(blank_pipeline_path))
