from functools import lru_cache
from typing import Any

# -----------------------------
# spaCy NLP Loader
# -----------------------------
@lru_cache(maxsize=1)
def get_spacy_nlp() -> Any:
    """
    Returns cached spaCy NLP pipeline.

    Priority:
    1. en_core_web_sm
    2. fallback to blank('en')
    """

    import spacy

    try:
        # Full spaCy model with parser + NER + POS tagging
        nlp = spacy.load("en_core_web_sm")

    except OSError:
        # Safe fallback
        nlp = spacy.blank("en")

        # Add sentencizer if missing
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")

    return nlp


# -----------------------------
# Sentence Transformer Loader
# -----------------------------
@lru_cache(maxsize=2)
def get_sentence_model(model_name: str):
    """
    Returns cached SentenceTransformer model.
    """

    try:
        from sentence_transformers import SentenceTransformer

    except Exception as e:
        raise RuntimeError(
            "sentence-transformers is not installed. "
            "Add it to requirements.txt."
        ) from e

    try:
        model = SentenceTransformer(model_name)

    except Exception as e:
        raise RuntimeError(
            f"Failed to load sentence transformer model: {model_name}"
        ) from e

    return model

