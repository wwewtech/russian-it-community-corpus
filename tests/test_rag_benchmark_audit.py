"""Guard tests for the committed corpus-audit artifact.

``scripts/audit_rag_benchmark.py`` re-derives every benchmark item from the raw
corpus; it needs the parquet files so it is not run in CI. This test checks the
committed ``reports/rag_benchmark_audit.json`` against the benchmark and eval
artifacts (all JSON), so a regeneration drift is caught without the corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_audit_artifact_covers_the_committed_benchmarks() -> None:
    audit = _load("rag_benchmark_audit.json")
    root = _load("rag_retrieval_benchmark.json")
    follow = _load("rag_retrieval_benchmark_followup.json")
    r = audit["benchmarks"]["root"]
    f = audit["benchmarks"]["followup"]
    assert r["items"] == len(root["items"]) == root["counts"]["items"]
    assert f["items"] == len(follow["items"]) == follow["counts"]["items"]
    assert r["gold_chunks"] == root["counts"]["gold_chunks_total"]
    assert f["gold_chunks"] == follow["counts"]["gold_chunks_total"]
    assert r["unique_ids"] == r["items"] and f["unique_ids"] == f["items"]
    assert r["technical_items"] == root["counts"]["technical_items"]
    assert f["technical_items"] == follow["counts"]["technical_items"]
    assert r["threads"] == root["counts"]["threads"]
    assert f["threads"] == follow["counts"]["threads"]
    assert r["items_with_multiple_gold_chunks"] == root["counts"]["items_with_multiple_gold_chunks"]
    assert f["items_with_multiple_gold_chunks"] == follow["counts"]["items_with_multiple_gold_chunks"]


def test_audit_artifact_reports_no_construction_problems() -> None:
    audit = _load("rag_benchmark_audit.json")
    for label, entry in audit["benchmarks"].items():
        assert entry["problems"] == {}, f"{label}: {entry['problems']}"
        assert entry["leaks"]["content"] == 0, f"{label}: content leak"
        if label == "followup":
            assert entry["leaks"]["title"] == 0
        else:
            assert entry["leaks"]["title"] == entry["items"]
        # The audit re-runs the builder in memory; the committed artifact must
        # match what the builder produces today (no silent drift).
        assert entry["reproduced_by_builder"] is True, f"{label}: builder does not reproduce the committed benchmark"


def test_audit_artifact_layout_and_adjacency() -> None:
    audit = _load("rag_benchmark_audit.json")
    layout = audit["layout"]
    assert layout["multi_chunk_threads"] == 9873
    assert layout["threads_with_bad_suffix_order"] == 0
    assert layout["non_contiguous_multi_chunk_threads"] == 0
    assert layout["max_chunks_per_thread"] == 36
    r = audit["benchmarks"]["root"]
    f = audit["benchmarks"]["followup"]
    assert r["adjacency"]["next_is_gold"] + r["adjacency"]["not_adjacent"] == r["items"]
    assert f["adjacency"]["next_is_gold"] + f["adjacency"]["not_adjacent"] == f["items"]
    # Forward expansion cannot help non-adjacent items; the audit must reflect
    # the same adjacency shares the eval adjacency control uses.
    control = _load("rag_final_eval.json")["adjacency_control"]
    assert control["root"]["next_chunk_is_gold"]["n"] == r["adjacency"]["next_is_gold"]
    assert control["followup5041"]["next_chunk_is_gold"]["n"] == f["adjacency"]["next_is_gold"]


def test_audit_artifact_baseline_pairing_matches_eval() -> None:
    audit = _load("rag_benchmark_audit.json")
    eval_report = _load("rag_final_eval.json")
    for label in ("root", "followup"):
        audit_pairing = audit["benchmarks"][label]["baseline_pairing"]
        eval_pairing = eval_report["baseline"]["pairing"]["root" if label == "root" else "followup60"]
        assert audit_pairing == eval_pairing
    assert audit["benchmarks"]["root"]["baseline_pairing"]["queries_dropped_by_strict_rebuild"] == ["ragq_089578"]
    assert audit["benchmarks"]["followup"]["baseline_pairing"]["queries_dropped_by_strict_rebuild"] == []


def test_audit_title_visibility_matches_benchmarks() -> None:
    """The audit measures the same prefix/full title split the benchmark records."""
    audit = _load("rag_benchmark_audit.json")
    root = _load("rag_retrieval_benchmark.json")
    follow = _load("rag_retrieval_benchmark_followup.json")
    assert audit["layout"]["max_title_chars"] == 93
    assert audit["layout"]["titles_at_max_length"] == 232650
    assert root["title_visibility"]["kb_max_title_chars"] == audit["layout"]["max_title_chars"]
    for label, bench in (("root", root), ("followup", follow)):
        vis = audit["benchmarks"][label]["title_visibility"]
        counts = bench["counts"]
        assert vis["full_query_in_gold_title"] == counts["full_query_in_gold_title"]
        assert vis["prefix40_in_gold_title"] == counts["query_prefix40_in_gold_title"]
        assert vis["prefix40_in_gold_title"] == bench["title_visibility"]["items_with_prefix40_in_gold_title"]
        assert vis["full_query_in_gold_title"] == bench["title_visibility"]["items_with_full_query_in_gold_title"]
        assert vis["queries_longer_than_max_title"] <= bench["counts"]["items"]
    assert audit["benchmarks"]["root"]["title_visibility"]["full_query_in_gold_title"] == 27
    assert audit["benchmarks"]["root"]["title_visibility"]["prefix40_in_gold_title"] == 424
    assert audit["benchmarks"]["root"]["title_visibility"]["queries_longer_than_max_title"] == 394


def test_audit_corpus_hashes_match_benchmark_metadata() -> None:
    audit = _load("rag_benchmark_audit.json")
    root = _load("rag_retrieval_benchmark.json")
    follow = _load("rag_retrieval_benchmark_followup.json")
    for report in (root, follow):
        assert report["corpus"]["messages_sha256"] == audit["corpus"]["messages_sha256"]
        assert report["corpus"]["kb_sha256"] == audit["corpus"]["kb_sha256"]
        assert report["corpus"]["kb_chunks"] == audit["corpus"]["kb_chunks"]
        assert report["corpus"]["messages_rows"] == audit["corpus"]["messages_rows"]


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-q"]))
