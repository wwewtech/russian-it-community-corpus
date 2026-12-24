"""Evaluate the production RAG retriever on the corpus-derived benchmarks.

Runs the real ``LocalRAGPipeline`` (BM25 + lexical re-rank + forward thread
expansion) over:

* the 425-question root benchmark (title-visible; the shipped KB copies the
  thread root into every chunk's title, so title matching is a shortcut);
* a 60-question sample of the non-leaky follow-up benchmark, the same sample
  the current-pipeline baseline was measured on;
* a 1,000-question follow-up sample (seed 7, used during tuning);
* the full 5,051-question follow-up benchmark.

Metrics mirror the saved baseline runs: ``answer@10`` (any gold chunk in the
top 10), ``mrr`` over the rank of the first gold chunk, ``thread_context_hit@10``
(any returned chunk from the gold thread), and latency (median/p90 ms). For the
root benchmark the question chunk is removed before computing the gold rank,
exactly like the baseline run did. ``expanded@10`` is reported separately for
the forward-expansion pass. Paired McNemar tests compare the new retriever with
the saved baseline on the root set and the 60-question follow-up sample.

Usage:
    python scripts/eval_rag_retrieval.py
    python scripts/eval_rag_retrieval.py --out reports/rag_final_eval.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ricc.evaluation.official_academic_benchmarks import _paired_significance
from ricc.rag.rag_pipeline import LocalRAGPipeline

_ROOT = Path(__file__).resolve().parent.parent
_TOP_K = 10
_FOLLOWUP_SAMPLE = 60
_FOLLOWUP_TUNE_SAMPLE = 1000
_FOLLOWUP_SEED = 7


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_followup_sixty(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    step = max(1, len(items) // _FOLLOWUP_SAMPLE)
    return items[::step][:_FOLLOWUP_SAMPLE]


def _sample_followup_thousand(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(_FOLLOWUP_SEED)
    indices = rng.choice(len(items), _FOLLOWUP_TUNE_SAMPLE, replace=False)
    return [items[int(i)] for i in indices]


def _thread_of(chunk_id: str, tid_of: dict[str, int]) -> int | None:
    return tid_of.get(chunk_id)


def _evaluate(
    rag: LocalRAGPipeline,
    items: list[dict[str, Any]],
    *,
    tid_of: dict[str, int],
    root_set: bool,
    expand: bool,
    mode: str = "hybrid",
    top_k: int = _TOP_K,
) -> tuple[dict[str, Any], list[bool], list[bool]]:
    """Return (summary, per-item answer hits, per-item expanded answer hits)."""
    hits: list[bool] = []
    expanded_hits: list[bool] = []
    expanded_ranks: list[int | None] = []
    ranks: list[int | None] = []
    thread_hits: list[bool] = []
    top1_question: int = 0
    latencies: list[float] = []
    for item in items:
        gold = set(item["gold_chunk_ids"])
        question_chunk = item.get("question_chunk_id") if root_set else None
        started = time.perf_counter()
        top = rag.search(item["query"], top_k=top_k, mode=mode, expand=expand)
        latencies.append(time.perf_counter() - started)
        ids = [hit["chunk_id"] for hit in top]
        answer = any(chunk in gold for chunk in ids)
        hits.append(answer)
        if root_set:
            if question_chunk and ids and ids[0] == question_chunk:
                top1_question += 1
            ranked_ids = [chunk for chunk in ids if chunk != question_chunk]
        else:
            ranked_ids = ids
        rank = next((index + 1 for index, chunk in enumerate(ranked_ids) if chunk in gold), None)
        ranks.append(rank)
        thread_hits.append(any(_thread_of(chunk, tid_of) == int(item["thread_id"]) for chunk in ids))
        if expand:
            expanded_ranks.append(rank)
            expanded_hits.append(answer)
    sorted_lat = sorted(latencies)
    n = len(items)
    summary: dict[str, Any] = {
        "n": n,
        "answer@10": round(sum(hits) / n * 100, 1),
        "mrr": round(sum(1.0 / rank for rank in ranks if rank) / n, 4),
        "thread_context_hit@10": round(sum(thread_hits) / n * 100, 1),
        "median_ms": round(sorted_lat[len(sorted_lat) // 2] * 1000, 1),
        "p90_ms": round(sorted_lat[int(len(sorted_lat) * 0.9)] * 1000, 1),
    }
    if root_set:
        summary["top1_question_chunk"] = top1_question
    if expand:
        summary["expanded@10"] = round(sum(expanded_hits) / n * 100, 1)
    return summary, hits, expanded_hits


def _baseline_hits(records: list[dict[str, Any]], items: list[dict[str, Any]], *, root_set: bool) -> list[bool]:
    out: list[bool] = []
    for item, record in zip(items, records, strict=True):
        gold = set(item["gold_chunk_ids"])
        ids = list(record["hits"])
        if root_set:
            ids = [chunk for chunk in ids if chunk != item.get("question_chunk_id")]
        out.append(any(chunk in gold for chunk in ids))
    return out


def _significance(base: list[bool], new: list[bool]) -> dict[str, Any]:
    outcomes: dict[str, dict[str, bool | None]] = {
        "base": {str(i): value for i, value in enumerate(base)},
        "new": {str(i): value for i, value in enumerate(new)},
    }
    result = _paired_significance(outcomes, comparisons=(("base", "new"),))["base_vs_new"]
    return {
        key: result[key] for key in ("variant_a", "variant_b", "a_only_pass", "b_only_pass", "p_value", "significant")
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    parser = argparse.ArgumentParser(description="Evaluate the production RAG retriever on corpus benchmarks.")
    parser.add_argument("--kb", type=Path, default=_ROOT / "dataset_output/parquet/rag_knowledge_base.parquet")
    parser.add_argument("--root-bench", type=Path, default=_ROOT / "reports/rag_retrieval_benchmark.json")
    parser.add_argument("--followup-bench", type=Path, default=_ROOT / "reports/rag_retrieval_benchmark_followup.json")
    parser.add_argument("--baseline-root", type=Path, default=_ROOT / "reports/rag_baseline_current_pipeline_full.json")
    parser.add_argument("--baseline-followup", type=Path, default=_ROOT / "reports/rag_baseline_followup_sample.json")
    parser.add_argument("--out", type=Path, default=_ROOT / "reports/rag_final_eval.json")
    parser.add_argument("--skip-full", action="store_true", help="Skip the 5,051-item full follow-up set.")
    parser.add_argument("--skip-tfidf", action="store_true", help="Skip the slower TF-IDF comparison run.")
    args = parser.parse_args(argv)

    root_items: list[dict[str, Any]] = _read_json(args.root_bench)["items"]
    follow_items: list[dict[str, Any]] = _read_json(args.followup_bench)["items"]
    sample60 = _sample_followup_sixty(follow_items)
    sample1000 = _sample_followup_thousand(follow_items)
    baseline_root = _read_json(args.baseline_root)
    baseline_followup = _read_json(args.baseline_followup)
    assert [it["id"] for it in sample60] == [rec["id"] for rec in baseline_followup["records"]], (
        "60-item follow-up sample no longer matches the saved baseline sample"
    )

    kb_columns = ["chunk_id", "thread_id"]
    import pandas as pd

    kb_meta = pd.read_parquet(args.kb, columns=kb_columns)
    tid_of = {str(cid): int(tid) for cid, tid in zip(kb_meta["chunk_id"], kb_meta["thread_id"], strict=True)}

    started = time.perf_counter()
    rag = LocalRAGPipeline(args.kb)
    kb_load_sec = round(time.perf_counter() - started, 2)
    print(f"loaded {len(rag):,} chunks in {kb_load_sec:.2f}s", flush=True)

    first_started = time.perf_counter()
    rag.search(root_items[0]["query"], top_k=_TOP_K)
    first_search_sec = round(time.perf_counter() - first_started, 2)
    stats = rag.get_stats()
    timing = {
        "kb_load_sec": kb_load_sec,
        "first_search_sec": first_search_sec,
        "bm25_build_sec": stats["bm25_build_sec"],
        "bm25_loaded_from_cache": stats["bm25_loaded_from_cache"],
        "cache_dir": str(args.kb.resolve().parent.parent / "intermediate" / "rag_index"),
    }
    print(
        f"first search {first_search_sec:.2f}s, bm25 build {stats['bm25_build_sec']}s, cache={stats['bm25_loaded_from_cache']}",
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    all_hits: dict[str, list[bool]] = {}

    def run(
        label: str, items: list[dict[str, Any]], *, root_set: bool, expand: bool, mode: str = "hybrid"
    ) -> dict[str, Any]:
        summary, hits, exp_hits = _evaluate(rag, items, tid_of=tid_of, root_set=root_set, expand=expand, mode=mode)
        results[label] = summary
        all_hits[label] = hits
        print(label, json.dumps(summary, ensure_ascii=False), flush=True)
        return summary

    for expand in (False, True):
        run(f"root|hybrid|expand={int(expand)}", root_items, root_set=True, expand=expand)
    for expand in (False, True):
        run(f"followup60|hybrid|expand={int(expand)}", sample60, root_set=False, expand=expand)
    for expand in (False, True):
        run(f"followup1000|hybrid|expand={int(expand)}", sample1000, root_set=False, expand=expand)
    if not args.skip_full:
        for expand in (False, True):
            run(f"followup5051|hybrid|expand={int(expand)}", follow_items, root_set=False, expand=expand)
    if not args.skip_tfidf:
        run("root|tfidf|expand=0", root_items, root_set=True, expand=False, mode="tfidf")
        run("root|tfidf|expand=1", root_items, root_set=True, expand=True, mode="tfidf")
        run("followup1000|tfidf|expand=0", sample1000, root_set=False, expand=False, mode="tfidf")

    base_root_hits = _baseline_hits(baseline_root["records"], root_items, root_set=True)
    base_follow_hits = _baseline_hits(baseline_followup["records"], sample60, root_set=False)
    baseline = {
        "note": "Measured with the previous per-query str.contains pre-filter + per-query TF-IDF LocalRAGPipeline.",
        "root": baseline_root["summary"],
        "followup60": baseline_followup["summary"],
    }
    significance = {
        "root_baseline_vs_new_hybrid_expand0": _significance(base_root_hits, all_hits["root|hybrid|expand=0"]),
        "root_baseline_vs_new_hybrid_expand1": _significance(base_root_hits, all_hits["root|hybrid|expand=1"]),
        "followup60_baseline_vs_new_hybrid_expand0": _significance(
            base_follow_hits, all_hits["followup60|hybrid|expand=0"]
        ),
        "followup60_baseline_vs_new_hybrid_expand1": _significance(
            base_follow_hits, all_hits["followup60|hybrid|expand=1"]
        ),
    }

    dense_path = _ROOT / "logs/rag_dense_results.json"
    dense_followup_path = _ROOT / "logs/rag_dense_followup.json"
    dense: dict[str, Any] = {
        "note": (
            "intfloat/multilingual-e5-small dense retrieval was evaluated and rejected: it was slower, "
            "needed a 531 MB embedding matrix + 892 s one-time build, and retrieved the answer chunk "
            "far less often than BM25 (2.1% recall@10 on the root set, 0/60 on the follow-up sample)."
        )
    }
    if dense_path.exists():
        dense["root"] = _read_json(dense_path)
    if dense_followup_path.exists():
        dense["followup60"] = _read_json(dense_followup_path)

    output = {
        "benchmark": {
            "root": "425 thread-root questions, title-visible by construction (the KB copies the thread root into chunk titles)",
            "followup": "5,051 non-leaky follow-up questions (7/5,051 have a title match); full set and two samples",
            "top_k": _TOP_K,
            "metric_note": (
                "answer@10 = any gold reply chunk in top 10; mrr = mean reciprocal rank of first gold chunk; "
                "root MRR excludes the question chunk like the baseline; expanded@10 = same after forward thread expansion. "
                "thread_context_hit@10 = any returned chunk belongs to the gold thread (includes the question chunk on the root set)."
            ),
        },
        "retriever": {
            "name": "BM25 (title+content, raw tokens, 80k vocab) + lexical keyword re-rank + forward thread expansion",
            "mode_hybrid": "hybrid-bm25",
            "mode_lexical": "lexical",
            "mode_tfidf": "hybrid-tfidf (BM25 candidates + per-query TF-IDF cosine re-rank)",
            "expansion": "forward neighbour only (chunk i -> i+1 within the same thread), interleaved after each ranked hit",
            "config": {
                "k1": 1.2,
                "b": 0.75,
                "min_df": 2,
                "max_features": 80000,
                "candidates": 500,
                "max_query_terms": 12,
            },
        },
        "timing": timing,
        "baseline": baseline,
        "new": results,
        "significance": significance,
        "dense_negative_result": dense,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
