"""Ports: the interfaces services depend on instead of concrete libraries.

Each port is a ``typing.Protocol``. An adapter implements a port simply by
having the same methods (structural typing), without inheriting from it.
Services receive adapters through their constructor, so tests pass fakes and
a library can be replaced by writing a new adapter.
"""

from typing import Protocol

from PIL import Image

from app.domain.models import CharSpan, OcrWord


class OcrEngine(Protocol):
    """Recognises the words in an image."""

    def read_words(self, image: Image.Image) -> list[OcrWord]:
        """Return every word found in ``image``, in reading order.

        Args:
            image: a page image.

        Returns:
            The words with their boxes in image pixels.

        Raises:
            OcrFailedError: if the OCR engine fails or times out.
        """
        ...


class PersonNameRecognizer(Protocol):
    """Finds the person names mentioned in a text."""

    def find_person_spans(self, text: str) -> list[CharSpan]:
        """Return the character range of every person name in ``text``.

        The ranges are returned as the model produced them; cleaning (titles,
        possessives) is done by the caller.

        Args:
            text: the text of one page.

        Returns:
            One span per name occurrence, in text order.
        """
        ...
