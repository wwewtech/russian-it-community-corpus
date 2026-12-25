"""Guard tests for the strict baseline re-run artifacts.

``reports/rag_baseline_strict_root_rerun.json`` (424 items) and
``reports/rag_baseline_strict_followup_rerun.json`` (60 items) are the old
(pre-BM25) retriever re-measured on the current strict benchmarks. They verify
independently that pairing the saved baselines by query text gives the same
per-item outcomes as actually re-running on the strict set.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_root_rerun_covers_the_current_root_benchmark() -> None:
    benchmark = _load("rag_retrieval_benchmark.json")
    rerun = _load("rag_baseline_strict_root_rerun.json")
    assert rerun["summary"]["n"] == len(benchmark["items"]) == len(rerun["records"])
    assert [it["id"] for it in benchmark["items"]] == [rec["id"] for rec in rerun["records"]]
    assert [it["query"] for it in benchmark["items"]] == [rec["query"] for rec in rerun["records"]]


def test_root_rerun_matches_the_paired_baseline_exactly() -> None:
    report = _load("rag_final_eval.json")
    rerun = _load("rag_baseline_strict_root_rerun.json")
    recomputed = report["baseline"]["recomputed"]["root"]
    summary = rerun["summary"]
    assert summary["n"] == recomputed["n"]
    assert summary["strict_recall@10"] == recomputed["answer@10"]
    assert summary["strict_mrr"] == recomputed["mrr"]
    assert summary["thread_context_hit@10"] == recomputed["thread_context_hit@10"]
    assert summary["top1_question_chunk"] == recomputed["top1_question_chunk"]
    # Per-item answer hits must agree one-to-one: the saved baseline records
    # (measured on 425 items) and the fresh re-run on 424 must not disagree.
    rerun_hits = [any(c in set(rec["gold"]) for c in rec["hits"]) for rec in rerun["records"]]
    assert rerun_hits == report["baseline"]["hits"]["root"]


def test_root_rerun_hits_are_ten_chunk_ids_and_gold_is_valid() -> None:
    benchmark = _load("rag_retrieval_benchmark.json")
    gold_by_id = {it["id"]: set(it["gold_chunk_ids"]) for it in benchmark["items"]}
    rerun = _load("rag_baseline_strict_root_rerun.json")
    for rec in rerun["records"]:
        assert len(rec["hits"]) <= 10
        assert set(rec["gold"]) == gold_by_id[rec["id"]]
        # rank_without_question_chunk is derived from the hits (root set).
        filtered = [c for c in rec["hits"] if c != rec["question_chunk"]]
        expected_rank = next((i + 1 for i, c in enumerate(filtered) if c in gold_by_id[rec["id"]]), None)
        assert rec["rank_without_question_chunk"] == expected_rank
        assert rec["elapsed_sec"] > 0


def test_followup_rerun_covers_the_same_sixty_queries() -> None:
    benchmark = _load("rag_retrieval_benchmark_followup.json")
    saved = _load("rag_baseline_followup_sample.json")
    rerun = _load("rag_baseline_strict_followup_rerun.json")
    assert rerun["summary"]["n"] == len(saved["records"]) == len(rerun["records"]) == 60
    assert [rec["id"] for rec in rerun["records"]] == [rec["id"] for rec in saved["records"]]
    assert [rec["query"] for rec in rerun["records"]] == [rec["query"] for rec in saved["records"]]
    by_query = {str(it["query"]): it for it in benchmark["items"]}
    for rec in rerun["records"]:
        item = by_query[rec["query"]]
        assert item["id"] == rec["id"]
        assert sorted(item["gold_chunk_ids"]) == sorted(rec["gold"])


def test_followup_rerun_matches_the_paired_baseline_exactly() -> None:
    report = _load("rag_final_eval.json")
    rerun = _load("rag_baseline_strict_followup_rerun.json")
    recomputed = report["baseline"]["recomputed"]["followup60"]
    summary = rerun["summary"]
    assert summary["recall@10"] == recomputed["answer@10"]
    assert summary["mrr"] == recomputed["mrr"]
    rerun_hits = [any(c in set(rec["gold"]) for c in rec["hits"]) for rec in rerun["records"]]
    assert rerun_hits == report["baseline"]["hits"]["followup60"]


@pytest.mark.parametrize("name", ["rag_baseline_strict_root_rerun.json", "rag_baseline_strict_followup_rerun.json"])
def test_rerun_artifacts_have_no_raw_pii_patterns(name: str) -> None:
    """The artifacts reuse already-scrubbed corpus text; guard against leaks."""
    import re

    text = (REPORTS / name).read_text(encoding="utf-8")
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone = re.compile(r"(?<!\d)(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)")
    assert not email.findall(text), f"{name}: email-like string"
    assert not phone.findall(text), f"{name}: phone-like string"


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-q"]))
