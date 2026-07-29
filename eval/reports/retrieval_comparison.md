# Comparação de retrieval — 4 gerações de representação

Backend estático: `word2vec` · Corpus: 50 documentos · Golden set: 22 queries · Ajuste dos backends: 10.88s

| Geração | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| bow | 0.45 | 0.73 | 0.82 | 0.609 |
| tfidf | 0.77 | 0.95 | 1.00 | 0.858 |
| static_word2vec | 0.55 | 0.73 | 0.77 | 0.661 |
| contextual | 0.18 | 0.32 | 0.41 | 0.297 |
