"""Helpers compartilhados entre os scripts de avaliação: medir latência e
serializar tipos numpy em JSON. Mesmo padrão usado em
ner_triplas_pipeline/eval/common.py.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass
class Timed:
    result: Any
    latency_s: float
    error: str | None = None


def timed(fn: Callable[[], T]) -> Timed:
    start = time.perf_counter()
    try:
        result = fn()
        return Timed(result=result, latency_s=time.perf_counter() - start)
    except Exception as exc:  # noqa: BLE001 — isolar falha de um item, não propagar
        return Timed(result=None, latency_s=time.perf_counter() - start, error=str(exc))


def json_default(obj: Any) -> Any:
    """Pra json.dumps(..., default=json_default): numpy.float32/float64 (scores
    de similaridade) não são serializáveis pelo encoder padrão do json."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Objeto não serializável: {obj!r}")
