# RAG Pipeline

`ricc/rag/rag_pipeline.py` (`LocalRAGPipeline`) is a CPU-only retrieval engine
over the 345,836-chunk RAG knowledge base. It replaces the old per-query
`str.contains` scan + per-query TF-IDF fit (median 7.71 s per query) with a
global BM25 index, a lexical re-rank and forward thread expansion — a median
of ~17 ms per query on the full knowledge base.

## Design

```
query ──> Stage 1: BM25 over title+content (global sparse index, top-500 candidates)
      ──> Stage 2: lexical keyword re-rank (1.5 per keyword found in title+content)
      ──> Stage 3: forward thread expansion (each hit interleaved with chunk i+1)
```

- **Global BM25 index.** Raw lowercase tokens (>=2 chars, short Russian/English
  stop list), `min_df=2`, 80k features, `k1=1.2`, `b=0.75`. One sparse
  matrix-vector product per query + `argpartition(500)`: ~12–17 ms.
  Built lazily on first hybrid search (`~27 s` for 345k chunks) and cached
  under `dataset_output/intermediate/rag_index/` (gitignored) together with
  a JSON metadata file. The cache is validated against parquet size, mtime,
  row count and config; a stale/corrupt cache is rebuilt. A loaded cache is
  ~0.7 s.
- **Lexical re-rank** keeps the exact-match signal the old implementation
  used: the same keyword extraction (`_extract_keywords`, 3+ chars, max 10)
  and the same 1.5-per-keyword coverage score over `title + content`.
  Candidates with zero coverage are dropped. Tie-break is BM25 score.
- **Forward thread expansion** (default on, `expand=False` disables): after
  each ranked chunk, its next chunk in the same thread is interleaved. The
  knowledge base stores threads as contiguous, suffix-ordered chunks, so the
  reply to a question chunk is usually chunk `i+1`. The neighbour inherits
  the parent's score, so scores stay non-increasing, and the neighbour is
  skipped if a domain filter would exclude it.
- **Graceful degradation**: without scipy/sklearn the pipeline falls back to
  lexical ranking; `search()` never raises on retrieval errors, it returns
  `[]`. Empty/whitespace queries and queries with no keywords also return `[]`.
- `mode="hybrid"` (default) | `"lexical"` | `"tfidf"`; `use_tfidf=False`
  forces the lexical path. Unknown modes behave like `hybrid`.
- Standard `search()` remains `search(query, top_k=3, domain_filter=None,
  mode="hybrid", *, expand=True)`; a `domain_filter` that matches no chunk
  falls back to unfiltered search (legacy behavior).

## Usage

```python
from pathlib import Path
from ricc.rag.rag_pipeline import LocalRAGPipeline

kb = LocalRAGPipeline(Path("dataset_output/parquet/rag_knowledge_base.parquet"))
hits = kb.search("как настроить nginx reverse proxy", top_k=3, domain_filter="devops_infra")
# hits: [{"chunk_id", "title", "domain", "tags", "content", "date_range", "score"}, ...]

prompt = kb.format_rag_prompt("вопрос", hits)  # context-augmented LLM prompt
```

CLI:

```
python cli.py rag "kafka idempotent producer" --top-k 5 --mode hybrid
```

## Measured quality and speed

Benchmarks are built by `scripts/build_rag_benchmark.py` from the corpus
itself (a question and the chunks containing its direct replies, in separate
chunks) and evaluated with `scripts/eval_rag_retrieval.py`; the full numbers
and caveats are in `reports/RAG_RETRIEVAL_UPGRADE.md`.

| Set | Baseline answer@10 | New hybrid @10 | New + expansion @10 | Baseline median | New median |
|---|---|---|---|---|---|
| Root (424, prefix-visible) | 11.1% | 82.3% | 95.5% | 7.71 s | 16–22 ms |
| Follow-up sample (60, non-leaky) | 5.0% | 3.3% | 66.7% | 7.48 s | 16–22 ms |
| Follow-up (1,000, non-leaky) | — | 5.0% | 71.7% | — | 16–22 ms |
| Follow-up (5,041, non-leaky) | — | 5.8% | 71.5% | — | 16–22 ms |

The benchmark is rebuilt with a **strict** construction (schema version 2): the
question and reply are located by their **full normalized text** (not an
80-char prefix), gold contains **every** chunk holding the full reply, and
leaky items are dropped (query text inside a gold chunk; for follow-up, a
40-char query prefix in a gold title). This removed 1 root item (a content
leak) and 10 follow-up items and added 11 follow-up items, so the root set is
424 and the follow-up set 5,041. The saved baseline was re-measured on the
strict root set and the same 60 follow-up queries
(`reports/rag_baseline_strict_{root,followup}_rerun.json`): the fresh re-run
reproduces **the same hit lists** and metrics (root 11.1% / MRR 0.0536 on 424
items; follow-up 5.0% / 0.0135 on 60), confirming the query-text pairing.

- The root set is **prefix-visible**, not fully title-visible: the shipped KB
  copies the thread root into every chunk's title, but titles keep at most **90
  content characters** and append `...` (93 stored chars total; 232,650 of
  345,836 chunks are exactly 93 chars, 233,632 end with `...`). The gold title is
  a prefix of 424/424 root queries, but the full question fits in the title for
  only **27/424** (397 queries are longer than 90 raw chars; 394 are longer than
  93); the rest are matched on their first ~90 chars. It measures the KB as
  shipped, not clean retrieval. On the non-leaky follow-up set without
  expansion the gain over baseline is small and not statistically significant
  (3.3% vs 5.0% on the 60-item sample, McNemar p=1.0); the large improvement
  comes from the forward thread expansion, which uses the thread structure of
  the KB and the fact that the answer is in the next chunk.
- **Adjacency control** (`adjacency_control` in `rag_final_eval.json`): the
  expansion gain is concentrated in items whose gold chunk IS the question
  chunk's `i+1` neighbour — 414/424 root (97.6%, 82.4% → 95.9%) and
  4,415/5,041 follow-up (87.6%, 5.9% → 81.1%). On the remaining items it does
  not help: root 80.0% → 80.0% (n=10), follow-up 5.1% → 4.2% (n=626, −1.0 pp).
  The expansion gain is therefore a property of the KB layout, not better
  semantic search.
- Fair comparison "expansion vs expansion": the old baseline with the same
  forward expansion reaches 92.9% (root) and 65.0% (follow-up 60); the new
  retriever is better on the prefix-visible root set (95.5%, McNemar p=0.0074)
  and statistically indistinguishable on the non-leaky follow-up sample
  (66.7% vs 65.0%, p=1.0).
- Dense retrieval (`intfloat/multilingual-e5-small`) was evaluated and
  **rejected**: 2.1% recall@10 on the root set, 0/60 on the follow-up sample,
  892 s one-time embedding build, 531 MB embedding matrix and 930 s for 425
  queries; re-scoring BM25 candidates with dense embeddings (alpha 0.3–0.85)
  reached only 7.3–9.4% on root. It is not shipped.
- The benchmark is audited against the raw corpus by
  `scripts/audit_rag_benchmark.py` (committed result:
  `reports/rag_benchmark_audit.json`): every question chunk contains the full
  question in the right thread, every gold chunk holds a full qualifying reply
  and belongs to the same thread, gold is exactly the set of reply chunks, and
  there are 0 content leaks and 0 follow-up title leaks on both sets.

## Consumers

- `ricc/inference.py` — terminal chat (`cli.py chat`), injects top-k
  context into the system prompt.
- `official_academic_benchmarks.py` — RAG-augmented benchmark variants
  (HumanEval / RuMMLU with retrieved context).
- Streamlit Studio — "База знаний RAG" search page.

## Tests

`tests/test_rag_pipeline.py` covers ranking order, domain filtering, empty-KB
and missing-sklearn fallbacks, `_row_to_hit` and `format_rag_prompt`.
`tests/test_rag_bm25.py` covers BM25 ranking, lexical re-rank, forward
expansion (interleaving, no backward step, domain filter, no-thread KB),
fallbacks, held-out thread exclusion, and BM25 cache round-trip/validation.
