"""Loading and light preprocessing of the legal text corpus shared by every
representation method in this project (BPE, attention, BoW/TF-IDF/embeddings).
"""

from __future__ import annotations

import random
import re
from pathlib import Path

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_texts"

# Splits on '.', '!' or '?' followed by whitespace and an uppercase letter.
# Legal texts are full of abbreviations ("Art.", "Nº", "art. 1o") that a naive
# splitter breaks on; requiring an uppercase letter after the whitespace cuts
# most of those false positives without needing a full sentence tokenizer.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ú])")


def load_corpus(corpus_dir: Path | str = DEFAULT_CORPUS_DIR) -> dict[str, str]:
    """Reads every .txt file in corpus_dir into {doc_id: full_text}, doc_id
    being the filename (e.g. "Lei11788.txt")."""
    corpus_dir = Path(corpus_dir)
    docs: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.txt")):
        docs[path.name] = path.read_text(encoding="utf-8", errors="ignore")
    if not docs:
        raise FileNotFoundError(f"Nenhum .txt encontrado em {corpus_dir}")
    return docs


def split_sentences(text: str, min_chars: int = 20, max_chars: int = 400) -> list[str]:
    """Splits raw legal text into candidate sentences, discarding fragments
    that are too short (headers, page noise) or too long (whole articles
    glued together by a splitter miss) to be useful as a single example."""
    normalized = re.sub(r"\s+", " ", text).strip()
    raw_sentences = _SENTENCE_SPLIT_RE.split(normalized)
    return [
        s.strip()
        for s in raw_sentences
        if min_chars <= len(s.strip()) <= max_chars
    ]


def pick_example_sentence(
    corpus: dict[str, str], min_words: int = 6, max_words: int = 25, seed: int = 42
) -> tuple[str, str]:
    """Deterministically picks one real sentence from the corpus, sized for a
    readable self-attention demo. Returns (doc_id, sentence)."""
    candidates: list[tuple[str, str]] = []
    for doc_id, text in corpus.items():
        for sentence in split_sentences(text):
            n_words = len(sentence.split())
            if min_words <= n_words <= max_words:
                candidates.append((doc_id, sentence))
    if not candidates:
        raise ValueError("Nenhuma frase do corpus se encaixa no tamanho pedido")
    rng = random.Random(seed)
    return rng.choice(candidates)
