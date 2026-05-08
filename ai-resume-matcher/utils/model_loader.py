from functools import lru_cache
from typing import Any

@lru_cache(maxsize=1)
def get_spacy_nlp() -> Any:

    import spacy

    try:
        # Full English model
        return spacy.load("en_core_web_sm")

    except Exception:

        # Fallback model
        nlp = spacy.blank("en")

        # Add sentence splitter
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")

        return nlp
