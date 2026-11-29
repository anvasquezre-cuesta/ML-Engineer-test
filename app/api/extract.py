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

from app.api.dependencies import (
    get_document_work_limiter,
    get_extraction_service,
    get_settings,
)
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
from app.services.work_limiter import DocumentWorkLimiter

router = APIRouter()

NAME_PAIR_LIST = TypeAdapter(list[NamePair])

# Where the ``names`` form field appears in validation errors, as FastAPI reports it.
NAMES_FIELD_LOCATION = ("body", "names")


@router.post("/extract", response_model=ExtractionResponse)
def extract(
    pdf_file: Annotated[UploadFile, File(description="A scanned PDF.")],
    service: Annotated[ExtractionService, Depends(get_extraction_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    limiter: Annotated[DocumentWorkLimiter, Depends(get_document_work_limiter)],
    names: Annotated[
        str | None,
        Form(description='JSON list of {"first_name": ..., "last_name": ...}; optional.'),
    ] = None,
) -> ExtractionResponse:
    """Extract every person name with its page and box, and fuzzy-match them.

    A plain ``def``: OCR and NER are CPU-bound, so FastAPI runs this in its
    thread pool and the event loop keeps serving other requests. The request
    is checked first; only the OCR and NER work takes a processing slot, so a
    busy service answers 503 (``ServiceBusyError``).
    """
    name_pairs = parse_requested_names(
        names, settings.max_requested_names, settings.max_requested_name_chars
    )
    requested_names = [full_name(pair) for pair in name_pairs]
    pdf_bytes = read_upload(pdf_file, settings.max_upload_size_bytes)

    with limiter.slot():
        result = service.extract(pdf_bytes, requested_names)
    return to_extraction_response(result)


def parse_requested_names(
    names_json: str | None, max_names: int, max_name_chars: int
) -> list[NamePair]:
    """Parse the ``names`` form field.

    Args:
        names_json: a JSON list of name pairs, or ``None``/blank when omitted.
        max_names: most name pairs accepted.
        max_name_chars: longest first or last name accepted.

    Returns:
        The name pairs; empty when the field was omitted.

    Raises:
        RequestValidationError: (answered as 422) if the field is not valid
            JSON, not a list of name pairs, has too many pairs, or a name is
            blank or too long.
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

    if len(name_pairs) > max_names:
        raise names_error(NAMES_FIELD_LOCATION, f"at most {max_names} names are accepted")
    for index, pair in enumerate(name_pairs):
        location = (*NAMES_FIELD_LOCATION, index)
        # The contract only requires one character, so "  " would pass; a name
        # made of spaces cannot be matched against anything.
        if not pair.first_name.strip() or not pair.last_name.strip():
            raise names_error(location, "first_name and last_name must not be blank")
        if max(len(pair.first_name), len(pair.last_name)) > max_name_chars:
            raise names_error(location, f"names longer than {max_name_chars} characters")
    return name_pairs


def names_error(location: tuple[str | int, ...], message: str) -> RequestValidationError:
    """A 422 error pointing at the ``names`` field (or one of its entries)."""
    return RequestValidationError([{"type": "value_error", "loc": location, "msg": message}])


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
