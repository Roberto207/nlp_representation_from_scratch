"""Helpers de formatação de dados para a UI Streamlit — nenhuma lógica de
NLP aqui, só conversão de estruturas do pacote em algo exibível."""

from __future__ import annotations

import pandas as pd

from nlp_representation_from_scratch.representations.compare import RankedDoc


def rankings_to_dataframes(rankings: dict[str, list[RankedDoc]]) -> dict[str, pd.DataFrame]:
    """Converte {geração: [RankedDoc, ...]} em {geração: DataFrame} pronto
    para st.dataframe, uma tabela por geração."""
    return {
        name: pd.DataFrame(
            [{"rank": i, "score": d.score, "documento": d.doc_id, "trecho": d.snippet} for i, d in enumerate(docs, start=1)]
        )
        for name, docs in rankings.items()
    }
