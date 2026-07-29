"""Demo interativa: BPE do zero + OOV, self-attention com heatmap, e
comparação medida das 4 gerações de representação sobre o corpus jurídico.

Uso: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.utils import rankings_to_dataframes  # noqa: E402
from nlp_representation_from_scratch.attention.plotting import build_attention_heatmap_figure  # noqa: E402
from nlp_representation_from_scratch.attention.self_attention import (  # noqa: E402
    init_projections,
    init_random_embeddings,
    self_attention,
)
from nlp_representation_from_scratch.bpe.tokenizer import BPETokenizer, pretokenize  # noqa: E402
from nlp_representation_from_scratch.corpus_io import load_corpus, pick_example_sentence  # noqa: E402
from nlp_representation_from_scratch.representations.compare import fit_all, rank_query  # noqa: E402

st.set_page_config(page_title="NLP Representation from Scratch", layout="wide")

D_MODEL = 16
D_K = 8


@st.cache_data(show_spinner=False)
def _load_corpus() -> dict[str, str]:
    return load_corpus()


@st.cache_resource(show_spinner=False)
def _load_bpe() -> BPETokenizer:
    return BPETokenizer.load(ROOT / "models" / "bpe")


@st.cache_resource(show_spinner=False)
def _word_level_vocab() -> set[str]:
    corpus = _load_corpus()
    vocab: set[str] = set()
    for text in corpus.values():
        vocab.update(pretokenize(text))
    return vocab


@st.cache_resource(show_spinner="Ajustando os backends de representação (pode baixar o sentence-transformer na 1ª vez)...")
def _fitted_backends(static_choice: str):
    corpus = _load_corpus()
    return fit_all(corpus, static_choice)


GENERATION_INFO = {
    "bow": {
        "title": "Geração 1 — Bag of Words (BoW)",
        "faz": "Conta quantas vezes cada palavra aparece no texto, sem noção de ordem, peso ou importância.",
        "mede": "Similaridade de cosseno entre os vetores de contagem da consulta e de cada documento — "
        "quanto mais palavras exatas em comum, maior o score.",
        "compara": "Documentos que repetem literalmente as mesmas palavras da consulta; sinônimos ou "
        "reformulações não são reconhecidos.",
    },
    "tfidf": {
        "title": "Geração 2 — TF-IDF",
        "faz": "Reaproveita as contagens da geração 1, mas penaliza termos comuns no corpus (ex.: "
        "'processo', 'artigo') e valoriza termos raros e discriminativos.",
        "mede": "A mesma similaridade de cosseno do BoW, porém sobre vetores ponderados por importância "
        "do termo em vez de contagens brutas.",
        "compara": "Ainda depende de sobreposição literal de palavras, mas prioriza documentos com termos "
        "jurídicos específicos da consulta em vez de boilerplate genérico.",
    },
    "static": {
        "title": "Geração 3 — Embedding estático (Word2Vec / NILC)",
        "faz": "Representa cada palavra por um vetor denso fixo aprendido por co-ocorrência (treinado no "
        "corpus jurídico ou pré-treinado pelo NILC/USP); o vetor do documento é a média dos vetores das "
        "palavras conhecidas.",
        "mede": "Similaridade de cosseno entre vetores semânticos médios — palavras com significado "
        "próximo (mesmo que diferentes) ficam com vetores próximos.",
        "compara": "Consegue aproximar documentos que usam vocabulário diferente mas relacionado (ex.: "
        "'rescisão' e 'extinção do contrato'), algo impossível para BoW/TF-IDF.",
    },
    "contextual": {
        "title": "Geração 4 — Embedding contextual (sentence-transformer)",
        "faz": "Usa um transformer pré-treinado multilíngue para gerar um único vetor por frase/documento, "
        "sensível ao contexto — a mesma palavra pode gerar vetores diferentes dependendo da frase.",
        "mede": "Similaridade de cosseno entre vetores contextuais — captura semântica e estrutura da "
        "frase, não apenas palavras isoladas.",
        "compara": "Deve encontrar os documentos mais relevantes mesmo quando a consulta é uma paráfrase "
        "ou usa vocabulário totalmente diferente do texto original.",
    },
}


def _generation_info(name: str) -> dict[str, str]:
    """Maps a backend name (e.g. 'static_word2vec', 'static_nilc') to its
    GENERATION_INFO entry — static backends vary the suffix by choice, but
    share the same didactic description."""
    key = "static" if name.startswith("static") else name
    return GENERATION_INFO[key]


st.title("Representações de texto do zero — corpus jurídico")
st.caption(
    "Tokenização BPE e self-attention implementadas em numpy puro, e comparação medida "
    "de 4 gerações de representação de texto (BoW → TF-IDF → embedding estático → embedding contextual)."
)

tab_bpe, tab_attention, tab_compare = st.tabs(["BPE e OOV", "Self-attention", "Comparação de 4 gerações"])

with tab_bpe:
    st.subheader("Resolução de vocabulário aberto (OOV) com BPE treinado do zero")
    st.info(
        "**O que esta aba faz:** tokeniza a mesma palavra com um vocabulário fechado (palavra inteira) "
        "e com um tokenizador BPE treinado do zero no corpus jurídico.\n\n"
        "**O que é medido:** se a palavra existe no vocabulário fechado (sim / `<UNK>`) contra em "
        "quantos subwords o BPE consegue decompô-la, mesmo que ela nunca tenha aparecido no treino.\n\n"
        "**O que é comparado:** a capacidade de lidar com vocabulário aberto (OOV) — o tokenizador de "
        "palavra inteira falha em palavras novas, o BPE sempre encontra alguma decomposição."
    )
    word = st.text_input("Palavra para tokenizar", value="desjudicializacao")
    if word:
        tokenizer = _load_bpe()
        word_vocab = _word_level_vocab()
        word_lower = word.lower()

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Tokenizador de palavra inteira (vocabulário fechado)**")
            if word_lower in word_vocab:
                st.success(f"'{word_lower}'")
            else:
                st.error("<UNK> — palavra nunca vista, sem representação")
        with col2:
            st.markdown("**BPE treinado do zero (vocabulário aberto)**")
            tokens = tokenizer.encode(word_lower)
            st.info(" · ".join(tokens))
            st.caption(f"{len(tokens)} subword(s), decodificado de volta: {tokenizer.decode(tokens)!r}")

with tab_attention:
    st.subheader("Self-attention (Q/K/V) sobre uma frase jurídica real")
    st.info(
        "**O que esta aba faz:** roda self-attention (Q/K/V) implementado em numpy puro sobre uma frase "
        "real do corpus, com embeddings de token e matrizes Q/K/V inicializadas **aleatoriamente** — não "
        "é um modelo treinado, é a mecânica pura da atenção (o cálculo é idêntico ao de um BERT ou GPT "
        "reais, só os números iniciais é que aqui são aleatórios em vez de aprendidos por treino).\n\n"
        "**O que é medido:** os pesos de atenção entre cada par de tokens da frase (matriz `seq_len × "
        "seq_len`, cada linha soma 1) — o quanto cada palavra 'olha' para as outras ao formar sua "
        "representação. É isso que o heatmap abaixo mostra.\n\n"
        "**O que é comparado:** o padrão bidirecional (estilo BERT) contra o padrão causal (estilo GPT) — "
        "veja o detalhe abaixo do que muda entre os dois e o que o controle de seed faz."
    )
    with st.expander("BERT vs. GPT — o que muda de verdade, e o que a seed controla"):
        st.markdown(
            "**BERT (bidirecional) vs. GPT (causal):** a única diferença mecânica entre os dois é a "
            "máscara aplicada aos scores de atenção *antes* do softmax, em `self_attention()` "
            "(`self_attention.py`):\n\n"
            "- **Desligado (BERT):** cada token pode atender a **todos** os tokens da frase, antes e "
            "depois dele. Faz sentido para BERT porque ele é pré-treinado prevendo uma palavra "
            "**mascarada** no meio da frase, usando o contexto dos dois lados.\n"
            "- **Ligado — máscara causal (GPT):** os scores para qualquer token à *direita* da posição "
            "atual são zerados (viram `-inf` antes do softmax, ou seja, peso 0 depois). Cada token só "
            "vê a si mesmo e os tokens **anteriores**. Faz sentido para GPT porque ele é pré-treinado "
            "prevendo o **próximo** token só a partir do que já veio — se ele pudesse espiar o futuro, "
            "a tarefa de treino seria trivial e o modelo não aprenderia nada útil para gerar texto.\n\n"
            "No heatmap, repare no triângulo: com a máscara causal ligada, a metade acima da diagonal "
            "fica sempre em 0 (roxo escuro) — nenhum token pode olhar para a frente.\n\n"
            "**O que a seed controla:** a seed alimenta **duas** coisas ao mesmo tempo (em "
            "`corpus_io.pick_example_sentence` e em `init_random_embeddings`/`init_projections`, ambas "
            "chamadas logo abaixo neste código):\n\n"
            "1. **Qual frase real do corpus é sorteada** para a demonstração;\n"
            "2. **Os valores aleatórios** dos embeddings de token e das matrizes Wq/Wk/Wv — já que nada "
            "aqui foi treinado, são só números aleatórios reproduzíveis por essa seed.\n\n"
            "Ou seja: mudar a seed troca a frase de exemplo **e** sorteia um novo conjunto de "
            "'pesos' aleatórios do zero. Por isso o padrão exato de cores do heatmap muda bastante entre "
            "seeds diferentes — os *números* de atenção não carregam significado linguístico real (não "
            "houve aprendizado), só demonstram a mecânica. O que **não** muda com a seed é a estrutura "
            "imposta pela máscara: o triângulo zerado do modo causal aparece sempre, para qualquer seed."
        )
    causal = st.toggle("Máscara causal (estilo GPT)", value=False, help="Desligado = bidirecional, estilo BERT")
    seed = st.number_input("Seed da frase de exemplo", value=42, step=1)

    corpus = _load_corpus()
    doc_id, sentence = pick_example_sentence(corpus, seed=int(seed))
    tokens = re.findall(r"\w+", sentence.lower())

    st.caption(f"Frase (de `{doc_id}`): {sentence}")

    X = init_random_embeddings(len(tokens), D_MODEL, seed=int(seed))
    Wq, Wk, Wv = init_projections(D_MODEL, D_K, seed=int(seed) + 1)
    _, weights = self_attention(X, Wq, Wk, Wv, causal=causal)

    title = f"Self-attention {'causal (GPT)' if causal else 'bidirecional (BERT)'} — {doc_id}"
    fig = build_attention_heatmap_figure(tokens, weights, title=title)
    st.pyplot(fig)

with tab_compare:
    st.subheader("A mesma consulta, através de 4 gerações de representação")
    st.info(
        "**O que esta aba faz:** a mesma consulta é convertida em vetor por 4 métodos diferentes "
        "(BoW → TF-IDF → embedding estático → embedding contextual) e comparada por similaridade de "
        "cosseno contra todos os documentos do corpus jurídico.\n\n"
        "**O que é medido:** o score de cada documento é a similaridade de cosseno entre o vetor da "
        "consulta e o vetor do documento nesse método — quanto mais perto de 1, mais 'parecido' o "
        "método considera o documento em relação à consulta.\n\n"
        "**O que é comparado:** como o ranking (quais documentos sobem ao topo, e com qual score) muda "
        "conforme o método evolui de correspondência literal de palavras (gerações 1 e 2) para "
        "similaridade semântica (gerações 3 e 4) — veja o detalhamento de cada geração abaixo."
    )
    with st.expander("A palavra exata da consulta é buscada, ou algo parecido semanticamente (RAG)?"):
        st.markdown(
            "**Depende da geração — é literalmente metade e metade:**\n\n"
            "- **BoW e TF-IDF (gerações 1 e 2) fazem correspondência literal de palavras.** O texto é "
            "convertido em um vetor de contagens por palavra (`CountVectorizer`/`TfidfVectorizer` do "
            "scikit-learn); se uma palavra da consulta não aparece **exatamente** (mesma grafia, sem "
            "sinônimos) em um documento, ela conta 0 para aquele documento. É bem parecido com um "
            "Ctrl+F ponderado, não uma busca por significado.\n"
            "- **Embedding estático e contextual (gerações 3 e 4) fazem correspondência semântica**, o "
            "princípio por trás de busca vetorial / RAG: a consulta e cada documento viram um vetor "
            "numérico que tenta capturar *significado*, não palavras. Um documento pode ser retornado "
            "no topo **mesmo sem conter nenhuma palavra da consulta**, se o texto for sobre algo "
            "relacionado (ex.: 'rescisão' aproximando de 'extinção do contrato').\n\n"
            "**Por isso a palavra pode 'sumir':** o trecho exibido abaixo é sempre um recorte do "
            "documento original — quando a palavra da consulta aparece literalmente em algum lugar do "
            "texto, o trecho é centralizado nela e ela some **em negrito**. Se você não vê nenhuma "
            "palavra em negrito num trecho, é porque aquele documento específico não contém as palavras "
            "da consulta em lugar nenhum — para BoW/TF-IDF isso é incomum (o próprio score já reflete a "
            "ausência da palavra, então o documento tende a ficar mal ranqueado), mas é **esperado e "
            "normal** para embedding estático/contextual, já que eles não dependem de overlap literal "
            "para ranquear um documento como similar.\n\n"
            "Uma diferença importante em relação a um RAG 'de verdade': aqui cada documento inteiro é "
            "**um único vetor** (sem dividir em pedaços menores, ou *chunking*) — ver "
            "[Limitações](../README.md#limitações-conhecidas) no README."
        )
    query = st.text_input("Consulta", value="cláusula de rescisão")
    static_choice = st.radio(
        "Backend do embedding estático (geração 3)",
        options=["word2vec", "nilc"],
        format_func=lambda c: "gensim Word2Vec (treinado no corpus jurídico)" if c == "word2vec" else "NILC PT-BR (pré-treinado)",
        horizontal=True,
    )
    top_k = st.slider("Top-k por geração", min_value=1, max_value=10, value=5)

    if query:
        try:
            fitted = _fitted_backends(static_choice)
        except FileNotFoundError as exc:
            st.error(f"{exc}\n\nRode `python scripts/download_nilc_embeddings.py` primeiro, ou use o backend word2vec.")
        else:
            corpus = _load_corpus()
            doc_ids = list(corpus.keys())
            doc_texts = list(corpus.values())
            rankings = rank_query(query, doc_ids, doc_texts, fitted)
            tables = rankings_to_dataframes({name: docs[:top_k] for name, docs in rankings.items()})

            st.markdown("#### Ranking resumido por geração")
            st.caption("Score = similaridade de cosseno com a consulta (0 a 1). Trechos completos abaixo.")
            cols = st.columns(len(tables))
            for col, (generation, df) in zip(cols, tables.items()):
                info = _generation_info(generation)
                with col:
                    st.markdown(f"**{info['title']}**")
                    st.caption(info["faz"])
                    st.dataframe(df[["rank", "score", "documento"]], hide_index=True, use_container_width=True)

            st.markdown("#### Trechos completos recuperados por geração")
            st.caption(
                "Palavras da consulta que aparecem literalmente no documento ficam em **negrito** no "
                "trecho — se nenhuma aparecer, o documento foi retornado só por proximidade semântica "
                "(ou não é relevante, dependendo do score)."
            )
            for generation, df in tables.items():
                info = _generation_info(generation)
                with st.expander(f"{info['title']} — ver os {len(df)} trechos completos"):
                    st.markdown(f"**O que mede:** {info['mede']}")
                    st.markdown(f"**O que compara:** {info['compara']}")
                    st.divider()
                    for _, row in df.iterrows():
                        st.markdown(f"**{int(row['rank'])}. `{row['documento']}`** — score {row['score']:.3f}")
                        st.write(row["trecho"])
                        st.divider()
