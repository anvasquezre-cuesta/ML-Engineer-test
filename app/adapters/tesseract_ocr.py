"""OCR adapter for Tesseract, through ``pytesseract``.

Implements the ``OcrEngine`` port. ``pytesseract.image_to_data`` returns every
word with its pixel box, confidence and block/paragraph/line numbers, which
is what locating names on the page requires.

Tesseract runs as a separate process for each call, so every call has a
timeout: a page that makes Tesseract hang cannot block a worker forever.
"""

import pytesseract
from PIL import Image

from app.domain.errors import OcrFailedError
from app.domain.models import Box, LineId, OcrWord

# Tesseract adds rows for blocks, paragraphs and lines, with no text and this
# confidence. Only rows with a real confidence are words.
NOT_A_WORD_CONFIDENCE = -1.0


class TesseractOcrEngine:
    """Reads the words of an image with Tesseract.

    The constructor checks that the Tesseract binary and the requested
    languages are installed, so a broken installation stops the service at
    startup instead of failing on the first request.
    """

    def __init__(
        self,
        language: str,
        page_segmentation_mode: int,
        timeout_seconds: float,
        min_word_confidence: float,
    ) -> None:
        """Configure the engine and check the installation.

        Args:
            language: Tesseract language code, or several joined with ``+``
                (for example ``"eng+spa"``).
            page_segmentation_mode: Tesseract ``--psm`` value.
            timeout_seconds: longest time one image may take.
            min_word_confidence: words with a lower confidence (0-100) are
                dropped; 0 keeps every word.

        Raises:
            pytesseract.TesseractNotFoundError: if the Tesseract binary is not
                installed or not on the PATH.
            ValueError: if a requested language is not installed.
        """
        installed_languages = set(pytesseract.get_languages(config=""))
        missing_languages = set(language.split("+")) - installed_languages
        if missing_languages:
            raise ValueError(
                f"Tesseract language data not installed: {sorted(missing_languages)}; "
                f"installed: {sorted(installed_languages)}"
            )

        self._language = language
        self._tesseract_config = f"--psm {page_segmentation_mode}"
        self._timeout_seconds = timeout_seconds
        self._min_word_confidence = min_word_confidence

    def read_words(self, image: Image.Image) -> list[OcrWord]:
        """Return every word found in ``image``, in reading order.

        Raises:
            OcrFailedError: if Tesseract fails or exceeds the timeout.
        """
        try:
            tesseract_data = pytesseract.image_to_data(
                image,
                lang=self._language,
                config=self._tesseract_config,
                timeout=self._timeout_seconds,
                output_type=pytesseract.Output.DICT,
            )
        except RuntimeError as error:
            # pytesseract raises RuntimeError on timeout and TesseractError
            # (a RuntimeError subclass) when the process fails.
            raise OcrFailedError(
                f"Tesseract failed or exceeded the {self._timeout_seconds} second timeout"
            ) from error

        return words_from_tesseract_data(tesseract_data, self._min_word_confidence)


def words_from_tesseract_data(
    tesseract_data: dict[str, list], min_word_confidence: float
) -> list[OcrWord]:
    """Turn the column-oriented output of ``image_to_data`` into words.

    ``image_to_data`` returns one list per column (``text``, ``conf``,
    ``left``...), where index ``i`` of every list describes the same row.

    Args:
        tesseract_data: the dictionary returned with ``Output.DICT``.
        min_word_confidence: rows below this confidence are dropped.

    Returns:
        The words, skipping structural rows and empty text.
    """
    words: list[OcrWord] = []
    for row_index, raw_text in enumerate(tesseract_data["text"]):
        text = raw_text.strip()
        confidence = float(tesseract_data["conf"][row_index])

        is_structural_row = confidence == NOT_A_WORD_CONFIDENCE
        if not text or is_structural_row or confidence < min_word_confidence:
            continue

        box_px = Box(
            x=float(tesseract_data["left"][row_index]),
            y=float(tesseract_data["top"][row_index]),
            width=float(tesseract_data["width"][row_index]),
            height=float(tesseract_data["height"][row_index]),
        )
        line_id = LineId(
            block=int(tesseract_data["block_num"][row_index]),
            paragraph=int(tesseract_data["par_num"][row_index]),
            line=int(tesseract_data["line_num"][row_index]),
        )
        words.append(OcrWord(text=text, confidence=confidence, box_px=box_px, line_id=line_id))
    return words
