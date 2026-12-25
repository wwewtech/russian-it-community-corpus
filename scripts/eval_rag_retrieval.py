"""Evaluate the production RAG retriever on the corpus-derived benchmarks.

Runs the real ``LocalRAGPipeline`` (BM25 + lexical re-rank + forward thread
expansion) over:

* the root benchmark (prefix-visible; the shipped KB copies a 90-char-truncated
  prefix of the thread root, plus "...", into every chunk's title, so prefix
  matching is a shortcut; the full query fits in the title for only 27/424
  items);
* the 60 items the saved baseline was measured on;
* a 1,000-question follow-up sample (seed 7, used during tuning);
* the full follow-up benchmark.

Metrics mirror the saved baseline runs: ``answer@10`` (any gold chunk in the
top 10), ``mrr`` over the rank of the first gold chunk, ``thread_context_hit@10``
(any returned chunk from the gold thread), and latency (median/p90 ms). For the
root benchmark the question chunk is removed before computing the gold rank,
exactly like the baseline run did.

The saved baseline runs also give a fairness comparison: the same forward
thread expansion is applied to the OLD baseline's top-10 hits, which separates
"the new retriever is better" from "thread expansion is what helps". Paired
McNemar tests cover both the plain and the expanded comparisons. The output
also carries an adjacency control split: items whose gold chunk is the question
chunk's immediate forward neighbour vs items where it is not, so the expansion
effect can be separated from general retrieval quality.

Every per-item hit vector is written to the output, so the summary rates and
the significance tests can be recomputed from the artifact alone
(``tests/test_rag_benchmark.py`` does exactly that).

Usage:
    python scripts/eval_rag_retrieval.py
    python scripts/eval_rag_retrieval.py --out reports/rag_final_eval.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ricc.evaluation.official_academic_benchmarks import _paired_significance
from ricc.rag.rag_pipeline import LocalRAGPipeline

_ROOT = Path(__file__).resolve().parent.parent
_TOP_K = 10
_FOLLOWUP_TUNE_SAMPLE = 1000
_FOLLOWUP_SEED = 7
_SUFFIX_RE = re.compile(r"(\d+)$")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_followup_thousand(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(_FOLLOWUP_SEED)
    n = min(_FOLLOWUP_TUNE_SAMPLE, len(items))
    indices = rng.choice(len(items), n, replace=False)
    return [items[int(i)] for i in indices]


def _pair_baseline(
    records: list[dict[str, Any]], items: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Pair saved baseline records with benchmark items by query text.

    The strict benchmark rebuild can drop an item and can widen a gold set (the
    full-text location finds replies the earlier 80-char-prefix location
    missed), so positional pairing is not valid. Each saved baseline query must
    still exist in the benchmark; the diagnostics list dropped queries and
    queries whose gold changed. Metrics are recomputed against the current gold.
    """
    by_query = {str(item["query"]): item for item in items}
    if len(by_query) != len(items):
        raise SystemExit("benchmark queries are not unique; grouping baseline records by query would be ambiguous")
    paired_records: list[dict[str, Any]] = []
    paired_items: list[dict[str, Any]] = []
    dropped: list[str] = []
    gold_changed: list[str] = []
    for record in records:
        item = by_query.get(str(record["query"]))
        if item is None:
            dropped.append(str(record.get("id", "")))
            continue
        if sorted(item["gold_chunk_ids"]) != sorted(record["gold"]):
            gold_changed.append(str(record.get("id", "")))
        paired_records.append(record)
        paired_items.append(item)
    if not paired_records:
        raise SystemExit("no saved baseline records match the benchmark")
    diagnostics = {
        "saved_records": len(records),
        "paired_records": len(paired_records),
        "queries_dropped_by_strict_rebuild": dropped,
        "queries_with_gold_changed": gold_changed,
    }
    return paired_items, paired_records, diagnostics


def _thread_of(chunk_id: str, tid_of: dict[str, int]) -> int | None:
    return tid_of.get(chunk_id)


def _forward_next_map(chunk_ids: list[str], thread_ids: list[int]) -> dict[str, str]:
    """chunk_id -> next chunk in the same thread (numeric suffix order)."""
    grouped: dict[int, list[str]] = {}
    for cid, tid in zip(chunk_ids, thread_ids, strict=True):
        grouped.setdefault(int(tid), []).append(cid)
    next_of: dict[str, str] = {}
    for ids in grouped.values():
        if len(ids) < 2:
            continue

        def _order(cid: str) -> tuple[int, int]:
            match = _SUFFIX_RE.search(cid)
            return (0, int(match.group(1))) if match else (1, 0)

        ids.sort(key=_order)
        for current, nxt in zip(ids, ids[1:], strict=False):
            next_of[current] = nxt
    return next_of


def _expand_ids(ids: list[str], top_k: int, next_of: dict[str, str]) -> list[str]:
    """Forward-only expansion of an already ranked chunk-id list (same rule as the pipeline)."""
    out: list[str] = []
    seen: set[str] = set()
    for cid in ids:
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
        if len(out) >= top_k:
            break
        neighbour = next_of.get(cid)
        if neighbour is None or neighbour in seen:
            continue
        seen.add(neighbour)
        out.append(neighbour)
        if len(out) >= top_k:
            break
    return out[:top_k]


def _evaluate(
    rag: LocalRAGPipeline,
    items: list[dict[str, Any]],
    *,
    tid_of: dict[str, int],
    root_set: bool,
    expand: bool,
    mode: str = "hybrid",
    top_k: int = _TOP_K,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Return (summary, per-item evidence).

    The evidence carries everything needed to recompute the summary without the
    KB: ``hits`` (answer@10), ``ranks`` (first gold rank, None = miss),
    ``thread_hits`` (thread_context_hit@10), ``top1_question`` (root set only),
    ``latency_ms`` (latency statistics) and ``top_ids`` (the actual returned
    chunk ids, so ranks and thread hits can be re-derived from raw output).
    ``item_ids`` records the exact item order of the run.
    """
    if not items:
        raise SystemExit("cannot evaluate an empty item set (all rates would divide by zero)")
    hits: list[bool] = []
    ranks: list[int | None] = []
    thread_hits: list[bool] = []
    top1_question: list[bool] = []
    latencies_ms: list[float] = []
    top_ids: list[list[str]] = []
    for item in items:
        gold = set(item["gold_chunk_ids"])
        question_chunk = item.get("question_chunk_id") if root_set else None
        started = time.perf_counter()
        top = rag.search(item["query"], top_k=top_k, mode=mode, expand=expand)
        # Round the latency once, here. Summary statistics and the per-item
        # evidence then use the *same* values, so a recomputation from the JSON
        # cannot differ at a rounding boundary (e.g. 16.6501 -> 16.7 vs 16.65 -> 16.6).
        latencies_ms.append(round((time.perf_counter() - started) * 1000, 3))
        ids = [hit["chunk_id"] for hit in top]
        top_ids.append(ids)
        hits.append(any(chunk in gold for chunk in ids))
        if root_set:
            top1_question.append(bool(question_chunk and ids and ids[0] == question_chunk))
            ranked_ids = [chunk for chunk in ids if chunk != question_chunk]
        else:
            ranked_ids = ids
        ranks.append(next((index + 1 for index, chunk in enumerate(ranked_ids) if chunk in gold), None))
        thread_hits.append(any(_thread_of(chunk, tid_of) == int(item["thread_id"]) for chunk in ids))
    sorted_lat = sorted(latencies_ms)
    n = len(items)
    summary: dict[str, Any] = {
        "n": n,
        "answer@10": round(sum(hits) / n * 100, 1),
        "mrr": round(sum(1.0 / rank for rank in ranks if rank) / n, 4),
        "thread_context_hit@10": round(sum(thread_hits) / n * 100, 1),
        "median_ms": round(sorted_lat[len(sorted_lat) // 2], 1),
        "p90_ms": round(sorted_lat[int(len(sorted_lat) * 0.9)], 1),
        "total_sec": round(sum(latencies_ms) / 1000, 2),
        "mean_ms": round(sum(latencies_ms) / n, 1),
    }
    if root_set:
        summary["top1_question_chunk"] = sum(top1_question)
    evidence: dict[str, list[Any]] = {
        "item_ids": [str(item["id"]) for item in items],
        "hits": hits,
        "ranks": ranks,
        "thread_hits": thread_hits,
        "latency_ms": latencies_ms,
        "top_ids": top_ids,
    }
    if root_set:
        evidence["top1_question"] = top1_question
    return summary, evidence


def _baseline_answer_hits(
    records: list[dict[str, Any]], items: list[dict[str, Any]], *, top_k: int = _TOP_K
) -> list[bool]:
    """Per-item answer hits from the saved baseline runs (gold chunk in recorded top-10)."""
    return [
        any(cid in set(item["gold_chunk_ids"]) for cid in record["hits"][:top_k])
        for item, record in zip(items, records, strict=True)
    ]


def _baseline_expanded_hits(
    records: list[dict[str, Any]],
    items: list[dict[str, Any]],
    next_of: dict[str, str],
    *,
    top_k: int = _TOP_K,
) -> list[bool]:
    """Same forward expansion applied to the baseline's recorded hits (fairness check).

    The question chunk is intentionally NOT removed here: the new retriever also
    expands from whatever it ranked, including the question chunk, and that is
    the mechanism under test.
    """
    out: list[bool] = []
    for item, record in zip(items, records, strict=True):
        expanded = _expand_ids(list(record["hits"]), top_k, next_of)
        out.append(any(cid in set(item["gold_chunk_ids"]) for cid in expanded))
    return out


def _thread_from_chunk_id(chunk_id: str) -> int | None:
    """Extract the thread id from a KB chunk id (``rag_kb_<thread>[_<k>]``)."""
    match = re.search(r"rag_kb_(\d+)", chunk_id)
    return int(match.group(1)) if match else None


def _recompute_baseline_summary(
    records: list[dict[str, Any]], items: list[dict[str, Any]], *, root_set: bool, top_k: int = _TOP_K
) -> dict[str, Any]:
    """Recompute the baseline metrics from the saved per-item records."""
    if not items or not records:
        raise SystemExit("cannot recompute a baseline summary from an empty record set")
    ranks: list[int | None] = []
    thread_hits: list[bool] = []
    top1_question = 0
    hits = 0
    for item, record in zip(items, records, strict=True):
        gold = set(item["gold_chunk_ids"])
        ids = list(record["hits"][:top_k])
        hits += 1 if any(cid in gold for cid in ids) else 0
        if root_set:
            question_chunk = item.get("question_chunk_id")
            if question_chunk and ids and ids[0] == question_chunk:
                top1_question += 1
            ranked_ids = [cid for cid in ids if cid != question_chunk]
        else:
            ranked_ids = ids
        ranks.append(next((index + 1 for index, cid in enumerate(ranked_ids) if cid in gold), None))
        thread_hits.append(any(_thread_from_chunk_id(cid) == int(item["thread_id"]) for cid in ids))
    n = len(items)
    elapsed = sorted(float(record["elapsed_sec"]) for record in records)
    out: dict[str, Any] = {
        "n": n,
        "answer@10": round(hits / n * 100, 1),
        "mrr": round(sum(1.0 / rank for rank in ranks if rank) / n, 4),
        "thread_context_hit@10": round(sum(thread_hits) / n * 100, 1),
        "median_sec": round(elapsed[len(elapsed) // 2], 2),
        "p90_sec": round(elapsed[int(len(elapsed) * 0.9)], 2),
        "sum_elapsed_min": round(sum(elapsed) / 60, 1),
    }
    if root_set:
        out["top1_question_chunk"] = top1_question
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


def _adjacency_control(
    items: list[dict[str, Any]],
    hits_expand0: list[bool],
    hits_expand1: list[bool],
    next_of: dict[str, str],
) -> dict[str, Any]:
    """Split answer@10 by whether gold is the question chunk's forward neighbour.

    Forward expansion can only help when the gold chunk is the question chunk's
    immediate ``i+1`` neighbour; items where it is not are the control group.
    """
    adjacent: list[tuple[bool, bool]] = []
    control: list[tuple[bool, bool]] = []
    for item, h0, h1 in zip(items, hits_expand0, hits_expand1, strict=True):
        neighbour = next_of.get(str(item.get("question_chunk_id", "")))
        is_adjacent = neighbour is not None and neighbour in set(item["gold_chunk_ids"])
        (adjacent if is_adjacent else control).append((bool(h0), bool(h1)))

    def _summary(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
        n = len(pairs)
        if not n:
            return {"n": 0, "share_pct": 0.0, "expand0_answer@10": None, "expand1_answer@10": None}
        a0 = sum(1 for h0, _ in pairs if h0) / n * 100
        a1 = sum(1 for _, h1 in pairs if h1) / n * 100
        return {
            "n": n,
            "share_pct": round(n / len(items) * 100, 1),
            "expand0_answer@10": round(a0, 1),
            "expand1_answer@10": round(a1, 1),
            "delta_pp": round(a1 - a0, 1),
        }

    return {"next_chunk_is_gold": _summary(adjacent), "not_adjacent_control": _summary(control)}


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
    parser.add_argument("--skip-full", action="store_true", help="Skip the full follow-up set.")
    parser.add_argument("--skip-tfidf", action="store_true", help="Skip the slower TF-IDF comparison run.")
    args = parser.parse_args(argv)

    # Fail early with a clear message on missing inputs instead of a raw
    # FileNotFoundError deep inside the retriever (or a raw KeyError on a
    # malformed benchmark file).
    for label, path in (
        ("--kb", args.kb),
        ("--root-bench", args.root_bench),
        ("--followup-bench", args.followup_bench),
        ("--baseline-root", args.baseline_root),
        ("--baseline-followup", args.baseline_followup),
    ):
        if not path.is_file():
            raise SystemExit(f"{label} file not found: {path}")

    root_report = _read_json(args.root_bench)
    root_items: list[dict[str, Any]] = root_report["items"]
    follow_items: list[dict[str, Any]] = _read_json(args.followup_bench)["items"]
    root_title_vis = root_report.get("title_visibility") or {}
    root_content_cap = int(root_title_vis.get("kb_title_content_cap_chars", 0))
    root_full_title = int(root_title_vis.get("items_with_full_query_in_gold_title", 0))
    baseline_root = _read_json(args.baseline_root)
    baseline_followup = _read_json(args.baseline_followup)
    follow_label = f"followup{len(follow_items)}"

    # The saved baselines were recorded on an earlier (pre-strict) benchmark
    # revision, so they are paired with the current items by query text. Every
    # saved baseline query must still exist and keep the same gold; an item
    # dropped by the strict leak filter simply drops out of the paired metrics.
    base_root_items, base_root_records, root_pairing = _pair_baseline(baseline_root["records"], root_items)
    base_follow_sample_items, base_follow_records, follow_pairing = _pair_baseline(
        baseline_followup["records"], follow_items
    )
    # The 60-item follow-up sample is the 60 queries the baseline was measured
    # on (not a positional slice of the rebuilt set): baseline and new must be
    # paired on the same items.
    sample60 = base_follow_sample_items
    sample1000 = _sample_followup_thousand(follow_items)
    print(
        f"baseline pairing: root {len(base_root_records)}/{len(baseline_root['records'])} records "
        f"(dropped {len(root_pairing['queries_dropped_by_strict_rebuild'])}, gold-changed "
        f"{len(root_pairing['queries_with_gold_changed'])}), "
        f"followup {len(base_follow_records)}/{len(baseline_followup['records'])} records "
        f"(dropped {len(follow_pairing['queries_dropped_by_strict_rebuild'])}, gold-changed "
        f"{len(follow_pairing['queries_with_gold_changed'])})",
        flush=True,
    )
    if len({it["id"] for it in root_items}) != len(root_items) or len({it["id"] for it in follow_items}) != len(
        follow_items
    ):
        raise SystemExit("benchmark item ids are not unique")

    kb_meta_path = args.kb
    import pandas as pd

    kb_meta = pd.read_parquet(kb_meta_path, columns=["chunk_id", "thread_id"])
    kb_ids = [str(cid) for cid in kb_meta["chunk_id"]]
    kb_threads = [int(tid) for tid in kb_meta["thread_id"]]
    tid_of = dict(zip(kb_ids, kb_threads, strict=True))
    next_of = _forward_next_map(kb_ids, kb_threads)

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
        summary, evidence = _evaluate(rag, items, tid_of=tid_of, root_set=root_set, expand=expand, mode=mode)
        # Per-item evidence: hits (answer@10), ranks (MRR), thread_hits,
        # top1_question (root) and latency_ms, so every summary rate can be
        # recomputed from the JSON alone (tests/test_rag_benchmark.py does it).
        results[label] = {**summary, **evidence}
        all_hits[label] = evidence["hits"]
        print(label, json.dumps(summary, ensure_ascii=False), flush=True)
        return results[label]

    for expand in (False, True):
        run(f"root|hybrid|expand={int(expand)}", root_items, root_set=True, expand=expand)
    for expand in (False, True):
        run(f"followup60|hybrid|expand={int(expand)}", sample60, root_set=False, expand=expand)
    for expand in (False, True):
        run(f"followup1000|hybrid|expand={int(expand)}", sample1000, root_set=False, expand=expand)
    if not args.skip_full:
        for expand in (False, True):
            run(f"{follow_label}|hybrid|expand={int(expand)}", follow_items, root_set=False, expand=expand)
    if not args.skip_tfidf:
        run("root|tfidf|expand=0", root_items, root_set=True, expand=False, mode="tfidf")
        run("root|tfidf|expand=1", root_items, root_set=True, expand=True, mode="tfidf")
        run("followup1000|tfidf|expand=0", sample1000, root_set=False, expand=False, mode="tfidf")

    base_root_hits = _baseline_answer_hits(base_root_records, base_root_items)
    base_follow_hits = _baseline_answer_hits(base_follow_records, base_follow_sample_items)
    base_root_exp_hits = _baseline_expanded_hits(base_root_records, base_root_items, next_of)
    base_follow_exp_hits = _baseline_expanded_hits(base_follow_records, base_follow_sample_items, next_of)
    baseline = {
        "note": (
            "Measured with the previous per-query str.contains pre-filter + per-query TF-IDF LocalRAGPipeline. "
            "The saved summaries are reproduced in 'recomputed'; saved records are paired to the current "
            "benchmark by query text (the strict rebuild can drop an item, so positional pairing is not used). "
            "'plus_forward_expansion' applies the same forward thread expansion to the baseline's recorded "
            "top-10 hits (the question chunk is not removed)."
        ),
        "root": baseline_root["summary"],
        "followup60": baseline_followup["summary"],
        "paired_counts": {
            "root": len(base_root_records),
            "root_saved": len(baseline_root["records"]),
            "followup60": len(base_follow_records),
            "followup60_saved": len(baseline_followup["records"]),
        },
        "pairing": {"root": root_pairing, "followup60": follow_pairing},
        "recomputed": {
            "root": _recompute_baseline_summary(base_root_records, base_root_items, root_set=True),
            "followup60": _recompute_baseline_summary(base_follow_records, base_follow_sample_items, root_set=False),
        },
        "plus_forward_expansion": {
            "root": {
                "answer@10": round(sum(base_root_exp_hits) / len(base_root_exp_hits) * 100, 1),
                "hits": base_root_exp_hits,
            },
            "followup60": {
                "answer@10": round(sum(base_follow_exp_hits) / len(base_follow_exp_hits) * 100, 1),
                "hits": base_follow_exp_hits,
            },
        },
        "hits": {"root": base_root_hits, "followup60": base_follow_hits},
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
        "root_baseline_expand1_vs_new_hybrid_expand1": _significance(
            base_root_exp_hits, all_hits["root|hybrid|expand=1"]
        ),
        "followup60_baseline_expand1_vs_new_hybrid_expand1": _significance(
            base_follow_exp_hits, all_hits["followup60|hybrid|expand=1"]
        ),
    }
    # Adjacency control: is the improvement from expansion confined to items
    # where the gold chunk IS the question chunk's immediate forward neighbour?
    # The full follow-up run is optional (--skip-full), so only include it when
    # it actually ran.
    adjacency: dict[str, Any] = {
        "root": _adjacency_control(
            root_items, all_hits["root|hybrid|expand=0"], all_hits["root|hybrid|expand=1"], next_of
        ),
    }
    if not args.skip_full:
        adjacency[follow_label] = _adjacency_control(
            follow_items,
            all_hits[f"{follow_label}|hybrid|expand=0"],
            all_hits[f"{follow_label}|hybrid|expand=1"],
            next_of,
        )

    dense_path = _ROOT / "logs/rag_dense_results.json"
    dense_followup_path = _ROOT / "logs/rag_dense_followup.json"
    dense_hybrid_path = _ROOT / "logs/rag_dense_honest_hybrid.json"
    dense: dict[str, Any] = {
        "note": (
            "intfloat/multilingual-e5-small dense retrieval was evaluated and rejected: it was slower, "
            "needed a 531 MB embedding matrix + ~892 s one-time build, and retrieved the answer chunk "
            "far less often than BM25 (2.1% recall@10 on the root set, 0/60 on the follow-up sample). "
            "BM25+dense hybrids (dense re-scoring of BM25 candidates) also stayed below the BM25+lexical "
            "retriever and are not shipped."
        ),
        "root": _read_json(dense_path) if dense_path.exists() else None,
        "followup60": _read_json(dense_followup_path) if dense_followup_path.exists() else None,
        "honest_hybrid": _read_json(dense_hybrid_path) if dense_hybrid_path.exists() else None,
    }

    root_bench_meta = root_report
    follow_bench_meta = _read_json(args.followup_bench)
    output = {
        "schema_version": 3,
        "benchmark": {
            "root": (
                f"{len(root_items)} thread-root questions, prefix-visible by construction "
                f"(the KB copies a {root_content_cap}-char-truncated prefix of the thread root into chunk titles; "
                f"the full query fits in the title for only {root_full_title}/{len(root_items)} items)"
            ),
            "followup": (
                f"{len(follow_items)} non-leaky follow-up questions (strict full-text construction, "
                "leak-filtered); full set plus two samples (the 60 queries the saved baseline was measured "
                "on, and 1,000 seed 7)"
            ),
            "top_k": _TOP_K,
            "construction": {
                "schema_version": root_bench_meta.get("schema_version"),
                "leak_filtered": root_bench_meta.get("leak_filtered"),
                "root_counts": root_bench_meta.get("counts"),
                "followup_counts": follow_bench_meta.get("counts"),
            },
            "item_id_scheme": (
                "ragq_<thread_id> for a thread with one benchmark question; "
                "ragq_<thread_id>_<k> (1-based, question order) when a thread contributes several"
            ),
            "counts": {
                "root_items": len(root_items),
                "root_gold_chunks": sum(len(it["gold_chunk_ids"]) for it in root_items),
                "root_query_prefix40_in_gold_title": sum(
                    1 for it in root_items if it.get("query_prefix40_in_gold_title")
                ),
                "root_full_query_in_gold_title": sum(1 for it in root_items if it.get("full_query_in_gold_title")),
                "root_content_leaks": sum(1 for it in root_items if it.get("query_in_gold_content")),
                "followup_items": len(follow_items),
                "followup_gold_chunks": sum(len(it["gold_chunk_ids"]) for it in follow_items),
                "followup_query_prefix40_in_gold_title": sum(
                    1 for it in follow_items if it.get("query_prefix40_in_gold_title")
                ),
                "followup_full_query_in_gold_title": sum(
                    1 for it in follow_items if it.get("full_query_in_gold_title")
                ),
                "followup_content_leaks": sum(1 for it in follow_items if it.get("query_in_gold_content")),
                "followup_threads": len({it["thread_id"] for it in follow_items}),
            },
            "metric_note": (
                "answer@10 = any gold reply chunk in top 10; mrr = mean reciprocal rank of the first gold chunk; "
                "root MRR excludes the question chunk like the baseline; "
                "thread_context_hit@10 = any returned chunk belongs to the gold thread "
                "(includes the question chunk on the root set)."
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
        "adjacency_control": adjacency,
        "dense_negative_result": dense,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
