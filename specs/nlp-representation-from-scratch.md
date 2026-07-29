# Spec: NLP Representation From Scratch

## 1. Contexto e motivação

Projeto de portfólio/estudo em NLP. A pessoa desenvolvedora quer demonstrar, com código executável e métricas reais (não apenas explicação teórica), os principais saltos conceituais na representação de texto ao longo da história do NLP:

1. Contar palavras (Bag of Words) → ponderar por importância (TF-IDF) → vetores de significado por palavra (embedding estático) → vetores de significado sensíveis a contexto (embedding contextual/transformer).
2. O mecanismo de atenção (self-attention) que sustenta os transformers modernos, incluindo a diferença mecânica entre o pré-treino autoregressivo (GPT) e o mascarado bidirecional (BERT).
3. Como tokenização de vocabulário aberto (BPE) resolve o problema de palavras nunca vistas (OOV), em contraste com tokenização de vocabulário fechado.

Cada conceito deve ser implementado **do zero** (numpy/Python puro) onde for o próprio conceito sendo ensinado, para que o código sirva como material didático — não apenas usar bibliotecas prontas que escondem o mecanismo.

## 2. Objetivo

Entregar um repositório que:
- implemente os três blocos conceituais acima com código próprio, sobre um corpus real (não um dataset de brinquedo tipo toy corpus em inglês);
- meça objetivamente (não apenas afirme) o desempenho relativo das 4 gerações de representação de texto em uma tarefa de retrieval real;
- disponibilize uma demo interativa para explorar os três blocos sem precisar rodar comandos manualmente;
- documente resultados, limitações e decisões de forma honesta — inclusive quando o resultado medido contraria a intuição (ex.: se o método "mais moderno" perder para um método "mais simples", isso deve aparecer, com hipótese de causa, não ser escondido).

## 3. Escopo

### 3.1 Dentro do escopo

**Dataset**
- Corpus real de documentos jurídicos em português (mínimo ~50 documentos), reaproveitado de um projeto irmão já existente (NER + extração de triplas) para evitar re-coleta de dados.
- Um golden set de consultas de retrieval curado manualmente: cada consulta associada ao(s) documento(s) que deveriam ser recuperados. As consultas devem ser **parafraseadas**, não copiar o vocabulário literal do documento-alvo, para não favorecer artificialmente os métodos puramente lexicais.

**Bloco 1 — Tokenização BPE do zero**
- Algoritmo de treino de BPE (contagem de pares de símbolos + merges) implementado em Python puro, sem `tokenizers` (HuggingFace) nem `tiktoken`.
- Persistência do vocabulário e das regras de merge treinadas, para não precisar re-treinar a cada uso.
- Demonstração comparando lado a lado um tokenizador de vocabulário fechado (falha em palavra nunca vista, retorna `<UNK>`) contra o BPE treinado (sempre decompõe a palavra em subpalavras conhecidas).

**Bloco 2 — Self-attention do zero**
- Implementação de self-attention de uma cabeça (Q/K/V, score escalado, softmax, saída ponderada) em numpy puro, sem `torch`/`tensorflow`.
- Suporte a máscara causal opcional (estilo GPT) e ausência de máscara (estilo BERT/bidirecional), como um único parâmetro booleano na mesma função — o objetivo é deixar explícito que essa máscara é a única diferença mecânica entre os dois regimes de pré-treino.
- Visualização dos pesos de atenção como heatmap, com tokens reais de uma frase do corpus jurídico nos dois eixos.
- Execução determinística via seed (tanto para escolher a frase de exemplo quanto para inicializar embeddings/projeções aleatórios).

**Bloco 3 — Comparação medida de 4 gerações de representação de texto**
- Quatro estratégias de representação, atrás de uma interface comum (`fit` sobre o corpus + `encode` de qualquer texto em vetor):
  1. Bag of Words (contagem de tokens).
  2. TF-IDF (contagem ponderada por raridade no corpus).
  3. Embedding estático — vetor único e fixo por palavra, documento representado pela média dos vetores de palavra conhecidos. Deve suportar pelo menos duas fontes intercambiáveis: (a) treinado do zero no próprio corpus, sem dependência de rede; (b) pré-treinado em um corpus geral do idioma, maior e de melhor qualidade, mesmo que isso exija um download único.
  4. Embedding contextual — um único vetor por documento produzido por um transformer pré-treinado, sensível ao contexto (a mesma palavra pode influenciar o vetor de formas diferentes dependendo da frase).
- Ranking dos documentos do corpus para uma consulta, pelas 4 gerações em paralelo, usando a mesma métrica de similaridade (cosseno) implementada manualmente — não usar a função pronta de uma biblioteca, já que expor a fórmula é parte do objetivo didático.
- Avaliação quantitativa contra o golden set: Recall@1, Recall@3, Recall@5 e MRR (Mean Reciprocal Rank), por geração, calculados sobre o ranking completo (não só o top-k exibido ao usuário).
- Relatório de resultados gerado automaticamente (Markdown legível + JSON com os números crus e o detalhe por consulta), reprodutível a qualquer momento rodando um único comando.

**Bloco 4 — Demo interativa**
- Interface única (Streamlit ou equivalente) com uma aba por bloco conceitual (tokenização, atenção, comparação de gerações), reaproveitando exatamente as mesmas funções usadas pelos scripts de linha de comando — sem duplicar lógica de NLP na camada de interface.
- Cada aba deve deixar claro, em linguagem acessível: o que a aba demonstra, o que está sendo medido/calculado, e o que está sendo comparado — não assumir que quem está usando a demo já conhece os conceitos por trás.
- Cache de resultados custosos (ajuste dos backends, carregamento de modelos) para não recalcular a cada interação do usuário.

**Scripts de linha de comando**
- Um comando por etapa do escopo (treinar BPE, demonstrar OOV, rodar self-attention e salvar heatmap, treinar embedding estático próprio, baixar embedding estático pré-treinado, comparar uma consulta pelas 4 gerações, rodar a avaliação medida) — cada script fino, delegando toda a lógica para o pacote principal.

**Documentação**
- README com: o que o projeto demonstra, tabela de resultados medidos (não estimados), instruções de instalação e execução, estrutura do repositório, explicação conceitual das perguntas centrais (por que BPE resolve OOV, diferença mecânica GPT/BERT), e uma seção de limitações conhecidas assumidas explicitamente.

### 3.2 Fora do escopo

- Fine-tuning ou treino de um transformer completo (multi-head, multi-layer, feed-forward, treino ponta a ponta) — o bloco de atenção demonstra o mecanismo de uma única cabeça de self-attention, não um modelo de linguagem treinável.
- Geração de texto / componente de "generation" de um RAG completo — o bloco de retrieval cobre apenas a etapa de busca por similaridade, não a geração de resposta a partir dos trechos recuperados.
- Chunking de documentos longos em pedaços menores antes de gerar embeddings — cada documento é representado por um único vetor. Essa simplificação deve ser documentada como limitação conhecida, não escondida.
- Suporte a múltiplos idiomas — o projeto é focado em português (o idioma do corpus jurídico disponível).
- Interface de autenticação, multiusuário, ou deploy em produção — a demo interativa roda localmente, para exploração pessoal.
- Anotação do golden set por múltiplos revisores / validação inter-anotadores — uma curadoria manual única é suficiente para o objetivo de estudo.

## 4. Requisitos não funcionais

- **Sem dependência de rede no caminho crítico:** deve ser possível rodar tokenização BPE, self-attention e a geração de embedding estático "próprio" (word2vec treinado no corpus) inteiramente offline. Dependência de rede (download de modelo pré-treinado) deve ser isolada em backends opcionais, claramente sinalizados.
- **Reprodutibilidade:** qualquer etapa que envolva aleatoriedade (amostragem de frase de exemplo, inicialização de pesos na demo de atenção) deve aceitar uma seed explícita e ser determinística para a mesma seed.
- **Resiliência a fontes externas instáveis:** ao depender de um host externo para baixar um artefato (ex.: embeddings pré-treinados), o script deve detectar falha de forma específica (não capturar exceções genéricas demais) e cair para uma fonte alternativa (mirror) automaticamente, sem exigir intervenção manual, avisando no log qual caminho foi usado.
- **Transparência de limitações:** quando um resultado medido for contra-intuitivo (ex.: o método mais sofisticado tendo o pior desempenho), o motivo mais provável deve ser investigado e registrado na documentação, não omitido.
- **Legibilidade didática antes de performance:** entre uma implementação mais "esperta"/otimizada e uma mais literal/legível do mesmo algoritmo, preferir a segunda, desde que a diferença de custo computacional seja aceitável para o tamanho do corpus (50 documentos).

## 5. Critérios de aceite

- [ ] Rodar `scripts/train_bpe.py` seguido de `scripts/run_bpe_demo.py --word <palavra fora do corpus>` produz uma decomposição em subpalavras sem nenhum `<UNK>`.
- [ ] Rodar `scripts/run_attention_demo.py` com e sem `--causal` sobre a mesma frase e seed produz matrizes de atenção diferentes, e a versão causal tem a metade superior da matriz (acima da diagonal) igual a zero.
- [ ] Rodar `scripts/eval_retrieval.py` produz uma tabela de Recall@1/3/5 e MRR para as 4 gerações, e os números batem com os reportados no README (isto é, o relatório é regenerável, não hardcoded).
- [ ] A demo Streamlit sobe sem erro e permite, na mesma sessão: tokenizar uma palavra arbitrária, gerar um heatmap de atenção para uma frase e seed escolhidas, e comparar uma consulta livre pelas 4 gerações, mostrando score e trecho de cada resultado.
- [ ] O README contém uma tabela de resultados com números medidos (gerados por script), não estimativas ou números de exemplo.
- [ ] Existe pelo menos uma seção de limitações conhecidas explicando por que os resultados não são "perfeitos" (ex.: corpus pequeno para o embedding próprio, ausência de chunking no embedding contextual).

## 6. Dados

- **Corpus:** arquivos `.txt` em `data/raw_texts/`, um por documento, nome do arquivo como identificador do documento.
- **Golden set:** `data/golden_retrieval.json`, lista de objetos `{query: str, relevant_doc_ids: [str, ...]}`. Consultas devem parafrasear o tema do documento, não citar seu vocabulário literal.

## 7. Riscos conhecidos (identificados durante a implementação)

- Hosts de download de artefatos de terceiros (embeddings pré-treinados) podem sair do ar permanentemente, não só temporariamente — mitigado com fallback para um mirror alternativo.
- Um corpus pequeno (50 documentos) penaliza estruturalmente o embedding estático treinado do zero (vocabulário e qualidade vetorial limitados) e não representa o regime de uso ideal do embedding contextual (documentos inteiros, sem chunking) — resultados devem ser interpretados nesse contexto, não generalizados como "TF-IDF é sempre melhor que embeddings".
- Um sentence-splitter baseado em regex simples pode errar em abreviações jurídicas atípicas — aceitável para o propósito do projeto, mas não deve ser confundido com um sentence-splitter de produção.
