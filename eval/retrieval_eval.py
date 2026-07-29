"""Avaliação medida (não estimada) de retrieval: para cada query do golden
set, rankeia os 50 documentos do corpus por cosseno em cada uma das 4
gerações de representação e calcula Recall@1/3/5 e MRR — o que importa é a
posição exata do primeiro documento relevante em cada ranking, não só se ele
aparece dentro do top-k escolhido para exibição.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from nlp_representation_from_scratch.corpus_io import load_corpus
from nlp_representation_from_scratch.representations.compare import RankedDoc, fit_all, rank_query

from eval.common import json_default, timed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLDEN_PATH = ROOT / "data" / "golden_retrieval.json"
DEFAULT_REPORT_DIR = ROOT / "eval" / "reports"
RECALL_KS = (1, 3, 5)


@dataclass
class GoldenEntry:
    query: str
    relevant_doc_ids: list[str]


def load_golden_set(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenEntry(**entry) for entry in raw]


def _rank_of_first_relevant(ranked_docs: list[RankedDoc], relevant_ids: set[str]) -> int | None:
    """Posição (1-indexada) do primeiro documento relevante no ranking
    completo, ou None se nenhum aparecer (não deveria acontecer com 50 docs,
    mas fica protegido mesmo assim)."""
    for position, doc in enumerate(ranked_docs, start=1):
        if doc.doc_id in relevant_ids:
            return position
    return None


def compute_metrics(
    golden_set: list[GoldenEntry], corpus: dict[str, str], static_choice: str
) -> dict:
    """Ajusta cada backend uma única vez (fit_all) e reusa esse ajuste para
    todas as queries do golden set — evita recarregar o sentence-transformer
    ou reajustar o TF-IDF a cada query."""
    doc_ids = list(corpus.keys())
    doc_texts = list(corpus.values())

    fit_result = timed(lambda: fit_all(corpus, static_choice))
    if fit_result.result is None:
        raise RuntimeError(f"Falha ao ajustar os backends: {fit_result.error}")
    fitted = fit_result.result

    positions_by_generation: dict[str, list[int | None]] = {name: [] for name in fitted}
    per_query_detail: list[dict] = []

    for entry in golden_set:
        relevant_ids = set(entry.relevant_doc_ids)
        query_result = timed(lambda entry=entry: rank_query(entry.query, doc_ids, doc_texts, fitted))
        if query_result.result is None:
            raise RuntimeError(f"Falha ao rankear a query {entry.query!r}: {query_result.error}")
        rankings = query_result.result

        query_detail = {
            "query": entry.query,
            "relevant_doc_ids": entry.relevant_doc_ids,
            "rankings": {},
        }
        for name, ranked_docs in rankings.items():
            position = _rank_of_first_relevant(ranked_docs, relevant_ids)
            positions_by_generation[name].append(position)
            query_detail["rankings"][name] = [
                {"doc_id": d.doc_id, "score": d.score} for d in ranked_docs[:10]
            ]
        per_query_detail.append(query_detail)

    metrics: dict[str, dict] = {}
    for name, positions in positions_by_generation.items():
        n = len(positions)
        recall_at = {
            f"recall@{k}": sum(1 for p in positions if p is not None and p <= k) / n
            for k in RECALL_KS
        }
        mrr = sum((1.0 / p) if p is not None else 0.0 for p in positions) / n
        metrics[name] = {**recall_at, "mrr": mrr}

    return {
        "static_choice": static_choice,
        "corpus_size": len(corpus),
        "n_queries": len(golden_set),
        "fit_latency_s": fit_result.latency_s,
        "metrics": metrics,
        "per_query": per_query_detail,
    }


def build_report(results: dict) -> str:
    lines = [
        "# Comparação de retrieval — 4 gerações de representação",
        "",
        f"Backend estático: `{results['static_choice']}` · "
        f"Corpus: {results['corpus_size']} documentos · "
        f"Golden set: {results['n_queries']} queries · "
        f"Ajuste dos backends: {results['fit_latency_s']:.2f}s",
        "",
        "| Geração | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "|---|---|---|---|---|",
    ]
    for name, m in results["metrics"].items():
        lines.append(
            f"| {name} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | {m['mrr']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--static-backend", choices=["nilc", "word2vec"], default="word2vec")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    corpus = load_corpus()
    golden_set = load_golden_set(args.golden_set)
    results = compute_metrics(golden_set, corpus, args.static_backend)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_md = build_report(results)
    (args.report_dir / "retrieval_comparison.md").write_text(report_md, encoding="utf-8")
    (args.report_dir / "retrieval_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8"
    )

    print(report_md)
    print(f"Relatório salvo em {args.report_dir}")


if __name__ == "__main__":
    main()
