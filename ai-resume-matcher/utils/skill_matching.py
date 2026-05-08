from typing import List, Tuple, Dict, Set
import numpy as np
import regex as re
from collections import Counter

# -----------------------------
# Optional synonym normalization
# -----------------------------
SKILL_SYNONYMS = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "postgresql": "sql",
    "mysql": "sql",
    "mongodb": "nosql",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "node": "nodejs",
    "react.js": "react",
    "next.js": "nextjs",
    "docker container": "docker",
}

# -----------------------------
# Embedding Helper
# -----------------------------
def _embed(texts: List[str], model) -> np.ndarray:
    emb = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    if isinstance(emb, list):
        emb = np.array(emb)

    return emb


# -----------------------------
# Semantic Similarity
# -----------------------------
def compute_semantic_similarity(
    resume_text: str,
    jd_text: str,
    model
) -> float:
    """
    Computes cosine similarity between resume and JD.
    Returns score between 0 and 1.
    """

    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    emb = _embed([resume_text, jd_text], model)

    v1, v2 = emb[0], emb[1]

    similarity = float(np.dot(v1, v2))

    return round(float(np.clip(similarity, 0.0, 1.0)), 4)


# -----------------------------
# Text Cleaning
# -----------------------------
def normalize_term(term: str) -> str:

    term = term.lower().strip()

    # remove unwanted symbols
    term = re.sub(r"[^a-z0-9+#\.\-\s]", "", term)

    # remove extra spaces
    term = re.sub(r"\s+", " ", term).strip()

    # synonym replacement
    term = SKILL_SYNONYMS.get(term, term)

    return term


# -----------------------------
# Keyword Extraction
# -----------------------------
def extract_keywords_from_text(
    text: str,
    nlp=None,
    top_k: int = 50,
    min_len: int = 2
) -> List[str]:
    """
    Advanced keyword extraction using spaCy.

    Keeps:
    - NOUN
    - PROPN
    - ADJ

    Also extracts noun chunks.
    """

    if nlp is None:
        from utils.model_loader import get_spacy_nlp
        nlp = get_spacy_nlp()

    if not text.strip():
        return []

    doc = nlp(text)

    keywords = []

    # -----------------------------
    # Token-based extraction
    # -----------------------------
    for tok in doc:

        if (
            tok.is_stop
            or tok.is_punct
            or tok.like_num
            or len(tok.text) < min_len
        ):
            continue

        if tok.pos_ in {"NOUN", "PROPN", "ADJ"}:

            lemma = normalize_term(tok.lemma_)

            if len(lemma) >= min_len:
                keywords.append(lemma)

    # -----------------------------
    # Noun Chunk Extraction
    # -----------------------------
    for chunk in doc.noun_chunks:

        chunk_text = normalize_term(chunk.text)

        if len(chunk_text) >= min_len:
            keywords.append(chunk_text)

    # -----------------------------
    # Frequency Ranking
    # -----------------------------
    freq = Counter(keywords)

    ranked_keywords = [
        word for word, count in freq.most_common(top_k)
    ]

    return ranked_keywords


# -----------------------------
# Skill Matching
# -----------------------------
def compute_overlap_score(
    resume_skills: List[str],
    jd_keywords: List[str]
) -> Tuple[float, Dict]:
    """
    Computes keyword overlap score.

    Returns:
    - score (0..1)
    - matching breakdown
    """

    resume_set: Set[str] = {
        normalize_term(skill)
        for skill in resume_skills
        if skill.strip()
    }

    jd_set: Set[str] = {
        normalize_term(skill)
        for skill in jd_keywords
        if skill.strip()
    }

    if not jd_set:
        return 0.0, {}

    matched = sorted(resume_set.intersection(jd_set))
    missing = sorted(jd_set - resume_set)

    score = len(matched) / len(jd_set)

    breakdown = {
        "matched_keywords": matched,
        "missing_keywords": missing,
        "matched_count": len(matched),
        "total_jd_keywords": len(jd_set),
    }

    return round(score, 4), breakdown


# -----------------------------
# Final Score Builder
# -----------------------------
def build_match_breakdown(
    sim_score: float,
    overlap_score: float,
    w_sem: float = 0.7,
    w_kw: float = 0.3
) -> Tuple[float, Dict]:

    final_score = (
        (w_sem * sim_score) +
        (w_kw * overlap_score)
    ) * 100

    breakdown = {
        "semantic_similarity_pct": round(sim_score * 100, 2),
        "keyword_overlap_pct": round(overlap_score * 100, 2),
        "weights": {
            "semantic": w_sem,
            "keywords": w_kw,
        },
        "formula":
            "final = ((semantic * w_sem) + "
            "(overlap * w_kw)) * 100",
        "final_score": round(final_score, 2),
    }

    return round(final_score, 2), breakdown
