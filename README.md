# nlp_representation_from_scratch

Tokenização BPE e self-attention (Q/K/V) implementadas do zero em numpy puro — sem HuggingFace `tokenizers`, sem `tiktoken`, sem `torch` nessas duas partes — e uma comparação **medida** de 4 gerações de representação de texto (Bag of Words → TF-IDF → embedding estático → embedding contextual) sobre um corpus jurídico real de 50 documentos.

Projeto de estudos/portfólio: o objetivo é demonstrar, com código executável e números reais, os três saltos conceituais centrais da representação de texto em NLP — de contagem de palavras a atenção — não apenas descrevê-los.

## Resultados (medidos, não estimados)

Retrieval sobre o corpus jurídico completo (50 documentos), avaliado contra um golden set de 22 consultas curadas manualmente (queries parafraseadas, não copiam o vocabulário literal do documento-alvo — ver [Dataset](#dataset)):

| Geração | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BoW | 0.45 | 0.73 | 0.82 | 0.609 |
| TF-IDF | 0.77 | 0.95 | 1.00 | 0.858 |
| Embedding estático (word2vec, corpus próprio) | 0.55 | 0.73 | 0.77 | 0.661 |
| Embedding contextual (sentence-transformers) | 0.18 | 0.32 | 0.41 | 0.297 |

*(gerado por `python scripts/eval_retrieval.py --static-backend word2vec`; números crus e ranking por query em `eval/reports/retrieval_metrics.json`)*

Achado central: neste corpus e com este golden set, **TF-IDF vence as outras três gerações**, inclusive o embedding contextual. Duas causas prováveis, não mutuamente exclusivas: (1) as consultas do golden set, embora parafraseadas, ainda usam vocabulário jurídico próximo ao dos documentos — o cenário onde correspondência lexical tem vantagem estrutural; (2) o `sentence-transformer` usado (`paraphrase-multilingual-MiniLM-L12-v2`) foi pré-treinado para pares de sentenças curtas, e aqui está codificando documentos jurídicos inteiros (centenas de palavras) — uma consulta curta contra um vetor médio de documento longo é um regime onde esses modelos tendem a se sair mal sem chunking (ver [Limitações](#limitações-conhecidas)).

Self-attention causal (estilo GPT) sobre uma frase jurídica real do corpus, pesos plotados como heatmap:

![Heatmap de self-attention causal](attention_heatmap.png)

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

O backend de embedding estático padrão é o `word2vec` treinado no próprio corpus (sem download). O backend `nilc` (embeddings PT-BR pré-treinados, mais robustos) é opcional — requer rodar `scripts/download_nilc_embeddings.py` uma vez (baixa algumas centenas de MB).

## Como rodar

```bash
# 1. BPE do zero: treina e demonstra resolução de OOV
python scripts/train_bpe.py --vocab-size 800
python scripts/run_bpe_demo.py --word "desjudicializacao"

# 2-3. Self-attention Q/K/V + heatmap
python scripts/run_attention_demo.py --causal        # estilo GPT
python scripts/run_attention_demo.py                 # estilo BERT

# 4. Comparação de 4 gerações — mesma consulta, mesma vez
python scripts/train_word2vec.py                     # backend estático padrão, uma vez
python scripts/run_retrieval_comparison.py --query "cláusula de rescisão" --static-backend word2vec
python scripts/eval_retrieval.py --static-backend word2vec   # avaliação medida sobre o golden set

# opcional: embedding estático NILC em vez do word2vec próprio
python scripts/download_nilc_embeddings.py --variant skip_s100

# demo integrada (as 3 partes acima, interativo)
streamlit run app/streamlit_app.py
```

## Estrutura do projeto

```
app/                  # demo Streamlit (BPE/OOV, self-attention+heatmap, comparação 4 gerações)
data/
  raw_texts/           # 50 documentos jurídicos reais
  golden_retrieval.json  # golden set de retrieval (query -> doc(s) relevante(s))
eval/
  retrieval_eval.py     # Recall@1/3/5 + MRR por geração
  reports/               # saídas geradas (.md + .json)
models/
  bpe/                   # vocab.json + merges.json (versionado)
  word2vec/, nilc/        # embeddings treinados/baixados (gitignored)
scripts/                # CLIs finas — um comando por item do escopo
src/nlp_representation_from_scratch/
  corpus_io.py           # carregamento e split de sentenças do corpus
  bpe/tokenizer.py        # BPE do zero (algoritmo de merge em Python puro)
  attention/               # self-attention numpy + heatmap
  representations/          # BoW, TF-IDF, embedding estático (NILC/word2vec), contextual, orquestração
attention_heatmap.png    # evidência gerada por scripts/run_attention_demo.py
```

## Dataset

Os mesmos 50 documentos jurídicos reais (acórdãos, leis, decisões — STF, STJ, TST, TSE, TCU e tribunais estaduais) usados no projeto irmão de NER+extração de triplas. O golden set de retrieval (`data/golden_retrieval.json`) foi curado manualmente: 22 consultas escritas parafraseando o tema de cada documento (ex. "cláusula de rescisão de contrato de estágio" para a Lei do Estágio) em vez de copiar termos literais da ementa, para dar às gerações baseadas em embedding uma chance real de mostrar vantagem semântica sobre correspondência lexical pura. Alguns documentos compartilham tema e aparecem como relevantes na mesma query (ex. o cluster de violência doméstica/medidas protetivas); os demais ~28 documentos sem query dedicada funcionam como distratores no ranking.

## Perguntas conceituais

**Por que BPE resolve OOV (vocabulário aberto)?** Um tokenizador de palavra inteira tem vocabulário fechado: uma palavra nunca vista no treino vira um único token `<UNK>`, perdendo toda informação. BPE aprende regras de merge sobre caracteres individuais — e todo caractere visto no treino permanece no vocabulário para sempre. Por isso qualquer palavra nova, por mais rara que seja, pode sempre ser decomposta em uma sequência de subpalavras conhecidas (na pior hipótese, caractere por caractere), nunca vira um único símbolo desconhecido. `scripts/run_bpe_demo.py --word "desjudicializacao"` mostra isso na prática: a palavra não existe no corpus de treino, mas o BPE a decompõe em `['des', 'judi', 'ci', 'aliz', 'a', 'ca', 'o</w>']` — 7 subpalavras, todas no vocabulário aprendido, zero `<UNK>`.

**GPT (autoregressivo) vs BERT (masked) no pré-treino?** Mecanicamente, a única diferença é a máscara em `self_attention()` (`src/nlp_representation_from_scratch/attention/self_attention.py`). Com `causal=True`, cada posição só atende a si mesma e às anteriores (triângulo superior da matriz de atenção fica zerado) — é o regime autoregressivo do GPT, treinado para prever o próximo token dado apenas o passado. Com `causal=False`, cada posição atende à frase inteira nos dois sentidos — é o regime bidirecional do BERT, treinado para prever tokens mascarados usando contexto de ambos os lados. `scripts/run_attention_demo.py --causal` vs sem a flag roda exatamente a mesma função sobre a mesma frase, mudando só esse parâmetro.

**Por que scaling laws tornam few-shot prompting viável?** Scaling laws (Kaplan et al., depois Chinchilla) mostram que a perda de um modelo de linguagem cai de forma previsível e suave com mais parâmetros, mais dados e mais compute — não há platô abrupto. Isso significa que, a partir de uma certa escala, o modelo já generalizou padrões linguísticos e de raciocínio ricos o bastante durante o pré-treino para reconhecer e seguir uma instrução ou um punhado de exemplos dados no próprio prompt (few-shot), sem precisar de gradiente/fine-tuning adicional — a capacidade de "aprender no contexto" emerge como subproduto da escala do pré-treino, não de um objetivo de treino separado para isso.

## Limitações conhecidas

- O embedding estático `word2vec` é treinado do zero em apenas 50 documentos — vocabulário e qualidade vetorial são limitados; o backend `nilc` (pré-treinado em corpus muito maior) tende a generalizar melhor, ao custo de um download externo.
- O embedding contextual (`sentence-transformers`) codifica cada documento jurídico inteiro como um único vetor (sem chunking); modelos desse tipo são tipicamente ajustados para pares de sentenças curtas, o que provavelmente explica seu desempenho abaixo do TF-IDF nesta avaliação.
- `corpus_io.split_sentences()` usa um regex simples (pontuação + maiúscula seguinte), não um sentence-splitter treinado — abreviações jurídicas atípicas podem ocasionalmente quebrar frases de forma incorreta.
- O golden set de 22 queries foi curado manualmente por um único revisor, não é um benchmark acadêmico validado por múltiplos anotadores.
