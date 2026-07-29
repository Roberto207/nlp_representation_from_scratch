"""Orchestrates the four representation generations: fits each backend once
on the corpus, then ranks it by cosine similarity to a query. `fit_all` +
`rank_query` are the efficient primitives (fit once, rank many queries —
used by eval/retrieval_eval.py over the whole golden set); `rank_all` and
`compare_query` wrap them for the single-query case used by Streamlit and
the ad-hoc CLI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .base import TextRepresentationBackend
from .bow import BoWBackend
from .contextual_embedding import ContextualEmbeddingBackend
from .static_embedding import get_static_backend
from .tfidf import TfidfBackend


@dataclass
class RankedDoc:
    doc_id: str
    score: float
    snippet: str


@dataclass
class FittedBackend:
    backend: TextRepresentationBackend
    doc_vecs: np.ndarray


def build_backends(static_choice: str) -> dict[str, TextRepresentationBackend]:
    """One instance of each of the 4 generations, keyed by name.
    `static_choice` ("nilc" | "word2vec") picks which static embedding
    implementation backs generation 3 — the single point of runtime
    branching, delegated to get_static_backend()."""
    return {
        "bow": BoWBackend(),
        "tfidf": TfidfBackend(),
        f"static_{static_choice}": get_static_backend(static_choice),
        "contextual": ContextualEmbeddingBackend(),
    }


def _cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and many doc vectors,
    written explicitly (not sklearn's cosine_similarity) since showing the
    mechanics by hand is the point of this project — same formula already
    validated in bloco0.ipynb."""
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    denom = query_norm * doc_norms
    denom[denom == 0] = 1e-12  # all-zero vector (fully OOV query/doc) -> similarity 0, not NaN
    return (doc_vecs @ query_vec) / denom


_QUERY_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _query_match_pattern(query: str) -> re.Pattern[str] | None:
    """Whole-word, case-insensitive pattern for the query's own words
    (dropping very short ones like "de"/"a"/"o"). Used only to show, in the
    displayed snippet, whether the query's literal words show up anywhere in
    a given document — independent of which generation actually retrieved
    it, since BoW/TF-IDF reward literal overlap while the embedding
    generations can retrieve a document with zero literal overlap at all."""
    words = {w for w in _QUERY_WORD_RE.findall(query.lower()) if len(w) > 2}
    if not words:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def _snippet(text: str, query: str = "", max_chars: int = 280) -> str:
    """Excerpt of a document for display. When the query shares a literal
    word with the text, centers the excerpt on the first such match and
    bolds it (**word**) — so it's visible at a glance whether a hit contains
    the query's own words or was retrieved by semantic similarity alone.
    Falls back to the start of the text when there's no literal overlap."""
    normalized = " ".join(text.split())
    pattern = _query_match_pattern(query)
    match = pattern.search(normalized) if pattern else None

    if match is None:
        excerpt = normalized[:max_chars]
        return excerpt + ("..." if len(normalized) > max_chars else "")

    half = max_chars // 2
    start = max(0, match.start() - half)
    end = min(len(normalized), start + max_chars)
    start = max(0, end - max_chars)
    excerpt = pattern.sub(lambda m: f"**{m.group(0)}**", normalized[start:end])
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(normalized) else ""
    return prefix + excerpt + suffix


def fit_all(corpus: dict[str, str], static_choice: str) -> dict[str, FittedBackend]:
    """Fits every backend once and encodes the whole corpus once — the
    expensive part (TF-IDF vocabulary, loading the sentence-transformer
    model) done a single time regardless of how many queries follow."""
    doc_texts = list(corpus.values())
    fitted: dict[str, FittedBackend] = {}
    for name, backend in build_backends(static_choice).items():
        backend.fit(doc_texts)
        fitted[name] = FittedBackend(backend=backend, doc_vecs=backend.encode(doc_texts))
    return fitted


def rank_query(
    query: str, doc_ids: list[str], doc_texts: list[str], fitted: dict[str, FittedBackend]
) -> dict[str, list[RankedDoc]]:
    """Ranks the already-fitted corpus against one query, per generation.
    Full ranking (not truncated) — eval/retrieval_eval.py needs the exact
    rank position of the relevant doc(s), not just the top-k."""
    rankings: dict[str, list[RankedDoc]] = {}
    for name, fitted_backend in fitted.items():
        query_vec = fitted_backend.backend.encode([query])[0]
        scores = _cosine_similarity(query_vec, fitted_backend.doc_vecs)
        order = np.argsort(-scores)
        rankings[name] = [
            RankedDoc(doc_id=doc_ids[i], score=float(scores[i]), snippet=_snippet(doc_texts[i], query))
            for i in order
        ]
    return rankings


def rank_all(query: str, corpus: dict[str, str], static_choice: str) -> dict[str, list[RankedDoc]]:
    """Single-query convenience: fits the backends and ranks the corpus in
    one call. For many queries against the same corpus, use fit_all() once
    and call rank_query() per query instead (see eval/retrieval_eval.py)."""
    doc_ids = list(corpus.keys())
    doc_texts = list(corpus.values())
    fitted = fit_all(corpus, static_choice)
    return rank_query(query, doc_ids, doc_texts, fitted)


def compare_query(
    query: str, corpus: dict[str, str], static_choice: str, top_k: int = 5
) -> dict[str, list[RankedDoc]]:
    """Same as rank_all, truncated to the top_k docs per generation — what
    the Streamlit app and the ad-hoc CLI actually display."""
    full_rankings = rank_all(query, corpus, static_choice)
    return {name: docs[:top_k] for name, docs in full_rankings.items()}
