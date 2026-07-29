#!/usr/bin/env python3
"""Wrapper fino: roda a avaliação medida de retrieval (eval/retrieval_eval.py).

`eval/` fica na raiz do repo (não em src/), fora do pacote instalado — por
isso a raiz precisa entrar em sys.path antes do import.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.retrieval_eval import main  # noqa: E402

if __name__ == "__main__":
    main()
