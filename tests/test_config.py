"""Tests for ``Settings``: defaults, environment overrides and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_defaults_match_the_documented_decisions() -> None:
    settings = Settings(_env_file=None)

    assert settings.ocr_render_dpi == 200
    assert settings.ner_model == "en_core_web_trf"
    assert settings.fuzzy_match_threshold == 0.90
    assert settings.chunk_size_chars == 500
    assert settings.retrieval_top_k == 5


def test_environment_variable_with_prefix_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCINT_OCR_RENDER_DPI", "300")
    monkeypatch.setenv("DOCINT_LLM_PROVIDER", "anthropic")

    settings = Settings(_env_file=None)

    assert settings.ocr_render_dpi == 300
    assert settings.llm_provider == "anthropic"


def test_environment_variable_without_prefix_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OCR_RENDER_DPI", "300")

    assert Settings(_env_file=None).ocr_render_dpi == 200


def test_api_key_is_hidden_when_settings_are_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCINT_LLM_API_KEY", "secret-value")

    settings = Settings(_env_file=None)

    assert "secret-value" not in repr(settings)
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "secret-value"


def test_upload_limit_is_converted_to_bytes() -> None:
    settings = Settings(_env_file=None, max_upload_size_mb=2)

    assert settings.max_upload_size_bytes == 2 * 1024 * 1024


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("ocr_render_dpi", 10),
        ("fuzzy_match_threshold", 1.5),
        ("retrieval_top_k", 0),
        ("vector_collection_name", "ab"),
        ("llm_provider", "unknown-provider"),
        ("log_level", "VERBOSE"),
        ("max_concurrent_documents", 0),
        ("busy_retry_after_seconds", 0),
        ("ocr_document_time_budget_seconds", 0),
    ],
)
def test_out_of_range_value_is_rejected(field_name: str, invalid_value: object) -> None:
    with pytest.raises(ValidationError, match=field_name):
        Settings(_env_file=None, **{field_name: invalid_value})


def test_invalid_environment_variable_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCINT_MAX_PAGES_PER_DOCUMENT", "not-a-number")

    with pytest.raises(ValidationError, match="max_pages_per_document"):
        Settings(_env_file=None)


@pytest.mark.parametrize("mode", [0, 2])
def test_page_segmentation_modes_without_text_are_rejected(mode: int) -> None:
    with pytest.raises(ValidationError, match="returns no text"):
        Settings(_env_file=None, ocr_page_segmentation_mode=mode)


def test_render_dpi_must_fit_ordinary_pages_in_the_pixel_budget() -> None:
    # 600 DPI: a Legal page is 5100 x 8400 = 42.8 million pixels.
    with pytest.raises(ValidationError, match="over max_pixels_per_page"):
        Settings(_env_file=None, ocr_render_dpi=600)

    allowed = Settings(_env_file=None, ocr_render_dpi=600, max_pixels_per_page=50_000_000)
    assert allowed.ocr_render_dpi == 600


@pytest.mark.parametrize("overlap_chars", [500, 600])
def test_chunk_overlap_must_be_smaller_than_chunk_size(overlap_chars: int) -> None:
    with pytest.raises(ValidationError, match="must be smaller than"):
        Settings(_env_file=None, chunk_size_chars=500, chunk_overlap_chars=overlap_chars)


def test_empty_environment_variable_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCINT_LLM_API_KEY", "")

    assert Settings(_env_file=None).llm_api_key is None


def test_env_example_documents_every_setting_with_its_default() -> None:
    env_example_path = Path(__file__).parent.parent / ".env.example"
    documented_names = {
        line.split("=", 1)[0]
        for line in env_example_path.read_text().splitlines()
        if line.startswith("DOCINT_")
    }
    expected_names = {f"DOCINT_{field_name.upper()}" for field_name in Settings.model_fields}

    assert documented_names == expected_names
    assert Settings(_env_file=env_example_path) == Settings(_env_file=None)


@pytest.mark.parametrize("size_px", [1, 2, 4])
def test_median_filter_must_be_off_or_an_odd_size_from_three(size_px: int) -> None:
    with pytest.raises(ValidationError, match="median filter size"):
        Settings(_env_file=None, ocr_median_filter_px=size_px)

    assert Settings(_env_file=None, ocr_median_filter_px=0).ocr_median_filter_px == 0
