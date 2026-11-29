"""``POST /api/extract``: person names with page and box, plus fuzzy matches.

The router stays thin: it reads and validates the request, calls the
extraction service, and converts the result into the fixed response
contract. Domain errors raised by the service become HTTP responses in
``app/api/error_handlers.py``.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from pydantic import TypeAdapter, ValidationError

from app.api.dependencies import get_extraction_service, get_settings
from app.api.uploads import read_upload
from app.config import Settings
from app.domain.models import ExtractionResult
from app.models.schemas import (
    BoundingBox,
    ExtractedName,
    ExtractionResponse,
    FuzzyMatch,
    NamePair,
)
from app.services.extraction import ExtractionService

router = APIRouter()

NAME_PAIR_LIST = TypeAdapter(list[NamePair])

# Where the ``names`` form field appears in validation errors, as FastAPI reports it.
NAMES_FIELD_LOCATION = ("body", "names")


@router.post("/extract", response_model=ExtractionResponse)
def extract(
    pdf_file: Annotated[UploadFile, File(description="A scanned PDF.")],
    service: Annotated[ExtractionService, Depends(get_extraction_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    names: Annotated[
        str | None,
        Form(description='JSON list of {"first_name": ..., "last_name": ...}; optional.'),
    ] = None,
) -> ExtractionResponse:
    """Extract every person name with its page and box, and fuzzy-match them.

    A plain ``def``: OCR and NER are CPU-bound, so FastAPI runs this in its
    thread pool and the event loop keeps serving other requests.
    """
    requested_names = [full_name(pair) for pair in parse_requested_names(names)]
    pdf_bytes = read_upload(pdf_file, settings.max_upload_size_bytes)

    result = service.extract(pdf_bytes, requested_names)
    return to_extraction_response(result)


def parse_requested_names(names_json: str | None) -> list[NamePair]:
    """Parse the ``names`` form field.

    Args:
        names_json: a JSON list of name pairs, or ``None``/blank when omitted.

    Returns:
        The name pairs; empty when the field was omitted.

    Raises:
        RequestValidationError: (answered as 422) if the field is not valid
            JSON, not a list of name pairs, or a name is blank.
    """
    if names_json is None or not names_json.strip():
        return []

    try:
        name_pairs = NAME_PAIR_LIST.validate_json(names_json)
    except ValidationError as error:
        raise RequestValidationError(
            [
                {**detail, "loc": NAMES_FIELD_LOCATION + tuple(detail["loc"])}
                for detail in error.errors(include_url=False)
            ]
        ) from error

    # The contract only requires one character, so "  " would pass; a name
    # made of spaces cannot be matched against anything.
    for index, pair in enumerate(name_pairs):
        if not pair.first_name.strip() or not pair.last_name.strip():
            raise RequestValidationError(
                [
                    {
                        "type": "value_error",
                        "loc": (*NAMES_FIELD_LOCATION, index),
                        "msg": "first_name and last_name must not be blank",
                        "input": pair.model_dump(),
                    }
                ]
            )
    return name_pairs


def full_name(pair: NamePair) -> str:
    """The requested name as matched and reported: ``"<first_name> <last_name>"``."""
    return f"{pair.first_name.strip()} {pair.last_name.strip()}"


def to_extraction_response(result: ExtractionResult) -> ExtractionResponse:
    """Convert the internal result into the fixed API contract."""
    extracted_names = [
        ExtractedName(
            name=located_name.name,
            bounding_box=BoundingBox(
                page_number=located_name.page_number,
                x=located_name.box_pt.x,
                y=located_name.box_pt.y,
                width=located_name.box_pt.width,
                height=located_name.box_pt.height,
            ),
        )
        for located_name in result.located_names
    ]
    fuzzy_matches = [
        FuzzyMatch(
            extracted_name=match.extracted_name,
            matched_name=match.requested_name,
            score=match.score,
        )
        for match in result.matches
    ]
    return ExtractionResponse(extracted_names=extracted_names, fuzzy_matches=fuzzy_matches)
