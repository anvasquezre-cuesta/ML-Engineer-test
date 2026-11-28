"""Ports: the interfaces services depend on instead of concrete libraries.

Each port is a ``typing.Protocol``. An adapter implements a port simply by
having the same methods (structural typing), without inheriting from it.
Services receive adapters through their constructor, so tests pass fakes and
a library can be replaced by writing a new adapter.
"""

from typing import Protocol

from PIL import Image

from app.domain.models import OcrWord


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
