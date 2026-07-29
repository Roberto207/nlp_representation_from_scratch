"""Byte Pair Encoding tokenizer implemented from scratch (no HuggingFace
`tokenizers`, no `tiktoken`) — just the merge-counting algorithm in pure
Python, trained directly on the legal corpus.

The whole point of BPE for open vocabulary: every merge rule is learned over
individual characters, and every character seen during training stays in the
vocabulary. So any word built out of those characters — including one the
tokenizer never saw as a whole word — can always be decomposed into a
sequence of known subwords. There is never a single catch-all <UNK> token for
an unseen word, only a (possibly long) sequence of smaller known pieces.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_PRETOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_END_OF_WORD = "</w>"

Symbols = tuple[str, ...]
Pair = tuple[str, str]


def pretokenize(text: str) -> list[str]:
    """Word/punctuation-level split used both to build BPE's starting
    symbols and, standalone, as the "closed vocabulary" baseline in the
    OOV demo (scripts/run_bpe_demo.py)."""
    return _PRETOKEN_RE.findall(text.lower())


def _word_frequencies(corpus: list[str]) -> Counter[Symbols]:
    freqs: Counter[Symbols] = Counter()
    for text in corpus:
        for word in pretokenize(text):
            freqs[tuple(word) + (_END_OF_WORD,)] += 1
    return freqs


def _pair_counts(word_freqs: Counter[Symbols]) -> Counter[Pair]:
    counts: Counter[Pair] = Counter()
    for symbols, freq in word_freqs.items():
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += freq
    return counts


def _apply_merge(symbols: Symbols, pair: Pair) -> Symbols:
    merged = pair[0] + pair[1]
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(merged)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """train() learns merge rules from a corpus; encode()/decode() apply
    them. State is just `vocab` (set of known subword strings) and `merges`
    (ordered list of learned pairs) — both plain, JSON-serializable data."""

    def __init__(self, vocab_size: int = 800, min_pair_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_pair_frequency = min_pair_frequency
        self.vocab: set[str] = set()
        self.merges: list[Pair] = []

    def train(self, corpus: list[str]) -> None:
        word_freqs = _word_frequencies(corpus)
        self.vocab = {symbol for symbols in word_freqs for symbol in symbols}
        self.merges = []

        while len(self.vocab) < self.vocab_size:
            counts = _pair_counts(word_freqs)
            if not counts:
                break
            best_pair, best_count = counts.most_common(1)[0]
            if best_count < self.min_pair_frequency:
                break

            word_freqs = Counter(
                {_apply_merge(symbols, best_pair): freq for symbols, freq in word_freqs.items()}
            )
            self.vocab.add(best_pair[0] + best_pair[1])
            self.merges.append(best_pair)

    def encode(self, text: str) -> list[str]:
        tokens: list[str] = []
        for word in pretokenize(text):
            symbols: Symbols = tuple(word) + (_END_OF_WORD,)
            for pair in self.merges:
                symbols = _apply_merge(symbols, pair)
            tokens.extend(symbols)
        return tokens

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens).replace(_END_OF_WORD, " ").strip()

    def save(self, dir_path: Path | str) -> None:
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        (dir_path / "vocab.json").write_text(
            json.dumps(sorted(self.vocab), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (dir_path / "merges.json").write_text(
            json.dumps(self.merges, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, dir_path: Path | str) -> "BPETokenizer":
        dir_path = Path(dir_path)
        vocab = json.loads((dir_path / "vocab.json").read_text(encoding="utf-8"))
        merges_raw = json.loads((dir_path / "merges.json").read_text(encoding="utf-8"))
        tokenizer = cls(vocab_size=len(vocab))
        tokenizer.vocab = set(vocab)
        tokenizer.merges = [tuple(pair) for pair in merges_raw]
        return tokenizer
