"""Guard tests for the committed RAG benchmark and evaluation artifacts.

These tests read only committed JSON (no parquet, no ``logs/``), so they run
in a clean CI checkout. They recompute the reported rates from the per-item
hit vectors and check the benchmark invariants the report relies on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_benchmark_items_have_unique_ids() -> None:
    for name in ("rag_retrieval_benchmark.json", "rag_retrieval_benchmark_followup.json"):
        items = _load(name)["items"]
        ids = [item["id"] for item in items]
        assert len(ids) == len(set(ids)), f"{name}: duplicate item ids"


def test_benchmark_id_scheme_matches_thread_question_count() -> None:
    for name in ("rag_retrieval_benchmark.json", "rag_retrieval_benchmark_followup.json"):
        items = _load(name)["items"]
        per_thread: dict[int, list[str]] = {}
        for item in items:
            per_thread.setdefault(item["thread_id"], []).append(item["id"])
        for thread_id, ids in per_thread.items():
            prefix = f"ragq_{thread_id:06d}"
            if len(ids) == 1:
                assert ids[0] == prefix
            else:
                assert sorted(ids) == sorted(f"{prefix}_{k:02d}" for k in range(1, len(ids) + 1))


def test_benchmark_core_invariants() -> None:
    for name in ("rag_retrieval_benchmark.json", "rag_retrieval_benchmark_followup.json"):
        report = _load(name)
        items = report["items"]
        assert len(items) == report["counts"]["items"]
        assert sum(1 for it in items if it["technical_marker"]) == report["counts"]["technical_items"]
        assert sum(len(it["gold_chunk_ids"]) for it in items) == report["counts"]["gold_chunks_total"]
        for item in items:
            assert item["query"] and item["gold_chunk_ids"]
            assert item["question_chunk_id"] not in item["gold_chunk_ids"]
            assert len(item["gold_chunk_ids"]) == item["reply_chunks"]
            assert item["gold_chunk_ids"] == sorted(set(item["gold_chunk_ids"]))
            assert len(item["query"]) <= 400 and "?" in item["query"]
        title_leaks = sum(1 for it in items if it["query_in_gold_title"])
        if report["title_visible"]:
            assert title_leaks == len(items)
        else:
            assert title_leaks <= len(items) * 0.01, "follow-up set must stay non-leaky"


def test_reported_rates_match_per_item_hits() -> None:
    report = _load("rag_final_eval.json")
    expected_n = {"root": 425, "followup60": 60, "followup1000": 1000, "followup5051": 5051}
    for label, entry in report["new"].items():
        hits = entry["hits"]
        assert len(hits) == entry["n"] == expected_n[label.split("|")[0]]
        assert round(sum(hits) / len(hits) * 100, 1) == entry["answer@10"]
    base = report["baseline"]
    assert len(base["hits"]["root"]) == 425 and len(base["hits"]["followup60"]) == 60
    assert round(sum(base["hits"]["root"]) / 425 * 100, 1) == base["recomputed"]["root"]["answer@10"]
    assert round(sum(base["hits"]["followup60"]) / 60 * 100, 1) == base["recomputed"]["followup60"]["answer@10"]


def test_recomputed_baseline_matches_saved_summary() -> None:
    report = _load("rag_final_eval.json")
    root_saved = report["baseline"]["root"]
    root_re = report["baseline"]["recomputed"]["root"]
    assert root_re["answer@10"] == root_saved["strict_recall@10"]
    assert root_re["mrr"] == root_saved["strict_mrr"]
    assert root_re["thread_context_hit@10"] == root_saved["thread_context_hit@10"]
    assert root_re["top1_question_chunk"] == root_saved["top1_question_chunk"]
    follow_saved = report["baseline"]["followup60"]
    follow_re = report["baseline"]["recomputed"]["followup60"]
    assert follow_re["answer@10"] == follow_saved["recall@10"]
    assert follow_re["mrr"] == follow_saved["mrr"]


def test_significance_matches_hit_vectors() -> None:
    from ricc.evaluation.statistical_power import mcnemar_test

    report = _load("rag_final_eval.json")
    pairs = [
        (
            "root_baseline_vs_new_hybrid_expand0",
            report["baseline"]["hits"]["root"],
            report["new"]["root|hybrid|expand=0"]["hits"],
        ),
        (
            "root_baseline_vs_new_hybrid_expand1",
            report["baseline"]["hits"]["root"],
            report["new"]["root|hybrid|expand=1"]["hits"],
        ),
        (
            "followup60_baseline_vs_new_hybrid_expand0",
            report["baseline"]["hits"]["followup60"],
            report["new"]["followup60|hybrid|expand=0"]["hits"],
        ),
        (
            "followup60_baseline_vs_new_hybrid_expand1",
            report["baseline"]["hits"]["followup60"],
            report["new"]["followup60|hybrid|expand=1"]["hits"],
        ),
    ]
    for key, base_hits, new_hits in pairs:
        expected = mcnemar_test(list(zip(base_hits, new_hits, strict=True)))
        got = report["significance"][key]
        assert got["a_only_pass"] == expected["a_only_pass"]
        assert got["b_only_pass"] == expected["b_only_pass"]
        assert got["p_value"] == expected["p_value"]
        assert got["significant"] == expected["significant"]


def test_baseline_expansion_fairness_numbers_present() -> None:
    report = _load("rag_final_eval.json")
    exp = report["baseline"]["plus_forward_expansion"]
    assert exp["root"]["answer@10"] == 92.9
    assert exp["followup60"]["answer@10"] == 65.0
    assert len(exp["root"]["hits"]) == len(report["baseline"]["hits"]["root"])
    assert len(exp["followup60"]["hits"]) == len(report["baseline"]["hits"]["followup60"])


def test_baseline_artifacts_pair_with_benchmarks() -> None:
    from scripts.eval_rag_retrieval import _sample_followup_sixty

    root_items = _load("rag_retrieval_benchmark.json")["items"]
    base_root = _load("rag_baseline_current_pipeline_full.json")["records"]
    assert [it["id"] for it in root_items] == [rec["id"] for rec in base_root]

    follow_items = _load("rag_retrieval_benchmark_followup.json")["items"]
    sample = _sample_followup_sixty(follow_items)
    base_follow = _load("rag_baseline_followup_sample.json")["records"]
    assert len(sample) == len(base_follow) == 60
    for item, record in zip(sample, base_follow, strict=True):
        assert item["query"] == record["query"]
        assert sorted(item["gold_chunk_ids"]) == sorted(record["gold"])
        assert item["id"] == record["id"]
    assert len({rec["id"] for rec in base_follow}) == 60


def test_benchmark_counts_and_leaks() -> None:
    root = _load("rag_retrieval_benchmark.json")
    follow = _load("rag_retrieval_benchmark_followup.json")
    assert root["counts"]["items"] == 425 and root["counts"]["gold_chunks_total"] == 754
    assert follow["counts"]["items"] == 5051 and follow["counts"]["gold_chunks_total"] == 5244
    assert root["counts"]["threads"] == 425 and follow["counts"]["threads"] == 3291
    assert root["title_visible"] is True and follow["title_visible"] is False
    assert sum(1 for it in root["items"] if it["query_in_gold_title"]) == 425
    assert sum(1 for it in follow["items"] if it["query_in_gold_title"]) == 7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
