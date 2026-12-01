"""Person-name recogniser adapter for spaCy.

Implements the ``PersonNameRecognizer`` port. spaCy returns each entity with
its exact character offsets, which is what lets the service map a name to the
OCR words, and so to the boxes, of that occurrence.

Only the components the entity recogniser needs are loaded. *Measured* with
``en_core_web_trf``: same entities, load time 1.9 s → 1.2 s.
"""

import logging
import threading
import time

import spacy

from app.domain.models import CharSpan
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)

# The label a person gets depends on the pipeline's training data: English
# pipelines use "PERSON"; the Spanish, German, French and multilingual ones
# use "PER". Accepting both lets DOCINT_NER_MODEL select any of them.
PERSON_LABELS = frozenset({"PERSON", "PER"})
NER_COMPONENT = "ner"

# Pipeline components that do not contribute to entity recognition. Names a
# model does not have are ignored. The embedding layer the recogniser depends
# on ("transformer" or "tok2vec") is kept.
COMPONENTS_NOT_NEEDED_FOR_NER = [
    "tagger",
    "parser",
    "attribute_ruler",
    "lemmatizer",
    "morphologizer",
    "senter",
]


class SpacyPersonRecognizer:
    """Finds person names with a spaCy pipeline, loaded once.

    The same pipeline object serves every request. FastAPI runs routes in a
    thread pool and spaCy does not guarantee that one pipeline can be called
    from several threads at once, so calls are serialised with a lock. A call
    takes tens of milliseconds per page and already uses several CPU cores,
    so the wait is short.
    """

    def __init__(self, model_name: str) -> None:
        """Load the spaCy model.

        Args:
            model_name: an installed spaCy pipeline, for example
                ``"en_core_web_trf"``.

        Raises:
            OSError: if the model is not installed.
            ValueError: if the model has no entity recogniser.
        """
        started_at = time.perf_counter()
        self._nlp = spacy.load(model_name, exclude=COMPONENTS_NOT_NEEDED_FOR_NER)
        if NER_COMPONENT not in self._nlp.pipe_names:
            raise ValueError(f"spaCy model {model_name!r} has no {NER_COMPONENT!r} component")

        self._lock = threading.Lock()
        logger.info(
            "ner model loaded",
            extra={
                "model": model_name,
                "components": self._nlp.pipe_names,
                "duration_ms": elapsed_ms(started_at),
            },
        )

    def find_person_spans(self, text: str) -> list[CharSpan]:
        """Return the character range of every person entity in ``text``."""
        with self._lock:
            document = self._nlp(text)

        return [
            CharSpan(start=entity.start_char, end=entity.end_char)
            for entity in document.ents
            if entity.label_ in PERSON_LABELS
        ]
