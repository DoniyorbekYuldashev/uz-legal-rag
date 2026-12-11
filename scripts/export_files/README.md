# Uzbek law vectors (bge-m3)

Ready-made embeddings of Uzbekistan's legislation, for a RAG or search project.

| | |
|---|---|
| Source | lex.uz snapshot, June 2026, via [sukhrobnurali/uzbek-legal-corpus](https://huggingface.co/datasets/sukhrobnurali/uzbek-legal-corpus) (revision `c69bbd5`). Uzbek Latin only, about half of all acts |
| Content | 24,202 acts in force (replaced acts removed), 124,477 chunks |
| Chunks | Short articles whole; long acts cut at numbered points, up to 600 words |
| Model | `BAAI/bge-m3`, 1024 dimensions, unit length (cosine), max 2,048 tokens, no query prefix |

## Files

- `embeddings.npy`: float16 array, shape (124477, 1024). Row *i* is the vector of line *i* of `chunks.jsonl`.
- `chunks.jsonl`: one chunk per line: `id`, `doc_id` (lex.uz document number), `law` (act title), `doc_type`,
  `doc_number`, `doc_date`, `article`, `article_title`, `chunk_index`, `text`, `url` (lex.uz link).
- `import_to_chroma.py`: loads everything into a Chroma collection `uz_legal_bge_m3` (cosine).
- `normalize_uz.py`: the spelling normalizer used for the texts. Use it on questions too.

## Load into Chroma

```bash
pip install chromadb numpy
python import_to_chroma.py --db ./chroma_db --limit 2000     # quick try
python import_to_chroma.py --db ./chroma_db                  # everything, a few minutes
```

## Asking questions: two rules

1. **Embed questions with the same model**, `BAAI/bge-m3`, with `normalize_embeddings=True` and no prefix.
   Another model's vectors are not comparable with these. Pass the vector yourself (`query_embeddings=`),
   because Chroma's default embedder is a different model.
2. **Normalize Uzbek spelling first** with `normalize_uz()`: Cyrillic, the new 2026 alphabet (ö ğ ş ç) and
   any apostrophe become the old official Latin (oʻ gʻ sh ch), which the texts use.

```bash
pip install sentence-transformers
python import_to_chroma.py --db ./chroma_db --skip-load --ask "Yillik mehnat taʼtili necha kun?"
```

On the title-retrieval test (5,000 articles), bge-m3 found the right article in the top 10 for 96.7% of
queries (MRR 0.872), better than Qwen3-Embedding-0.6B and granite-311m. Real questions are harder.

Legal texts are not protected by copyright (Law OʻRQ-42, Article 8); lex.uz is the official source.
