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


def _root() -> dict:
    return _load("rag_retrieval_benchmark.json")


def _follow() -> dict:
    return _load("rag_retrieval_benchmark_followup.json")


def test_eval_benchmark_counts_match_the_benchmark_files() -> None:
    """The eval report's benchmark.counts must be derived from the benchmark JSON."""
    report = _load("rag_final_eval.json")
    root = _root()
    follow = _follow()
    counts = report["benchmark"]["counts"]
    assert counts["root_items"] == len(root["items"]) == root["counts"]["items"]
    assert counts["root_gold_chunks"] == root["counts"]["gold_chunks_total"]
    assert counts["root_query_prefix40_in_gold_title"] == root["counts"]["query_prefix40_in_gold_title"]
    assert counts["root_full_query_in_gold_title"] == root["counts"]["full_query_in_gold_title"]
    assert counts["root_content_leaks"] == root["counts"]["query_in_gold_content"]
    assert counts["followup_items"] == len(follow["items"]) == follow["counts"]["items"]
    assert counts["followup_gold_chunks"] == follow["counts"]["gold_chunks_total"]
    assert counts["followup_query_prefix40_in_gold_title"] == follow["counts"]["query_prefix40_in_gold_title"]
    assert counts["followup_full_query_in_gold_title"] == follow["counts"]["full_query_in_gold_title"]
    assert counts["followup_content_leaks"] == follow["counts"]["query_in_gold_content"]
    assert counts["followup_threads"] == follow["counts"]["threads"]
    # The description quoted in the eval report must mention the real counts.
    assert "424" in report["benchmark"]["root"] and "5041" in report["benchmark"]["followup"].replace(",", "")
    # The root description is derived from the benchmark's title_visibility.
    vis = root["title_visibility"]
    assert f"{vis['kb_title_content_cap_chars']}-char-truncated prefix" in report["benchmark"]["root"]
    assert (
        f"only {vis['items_with_full_query_in_gold_title']}/{len(root['items'])} items" in report["benchmark"]["root"]
    )
    # ...and the benchmark's own description must match the same numbers.
    assert f"{vis['kb_title_content_cap_chars']}-char-truncated prefix" in root["description"]
    assert f"only {vis['items_with_full_query_in_gold_title']} of {len(root['items'])} items" in root["description"]


def test_eval_item_id_scheme_matches_the_ids() -> None:
    report = _load("rag_final_eval.json")
    assert "ragq_<thread_id>" in report["benchmark"]["item_id_scheme"]
    assert "ragq_<thread_id>_<k>" in report["benchmark"]["item_id_scheme"]
    for item in _follow()["items"]:
        assert item["id"].startswith("ragq_")


def test_benchmark_items_have_unique_ids() -> None:
    for report in (_root(), _follow()):
        items = report["items"]
        ids = [item["id"] for item in items]
        assert len(ids) == len(set(ids)), f"{report['benchmark']}: duplicate item ids"


def test_benchmark_id_scheme_matches_thread_question_count() -> None:
    for report in (_root(), _follow()):
        items = report["items"]
        per_thread: dict[int, list[str]] = {}
        for item in items:
            per_thread.setdefault(item["thread_id"], []).append(item["id"])
        for thread_id, ids in per_thread.items():
            prefix = f"ragq_{thread_id:06d}"
            if len(ids) == 1:
                assert ids[0] == prefix
            else:
                assert sorted(ids) == sorted(f"{prefix}_{k:02d}" for k in range(1, len(ids) + 1))


def test_benchmark_schema_and_construction_metadata() -> None:
    root, follow = _root(), _follow()
    for report in (root, follow):
        assert report["schema_version"] == 2
        assert report["leak_filtered"] is True
        assert report["criteria"]["leaks"].startswith("dropped:")
        counts = report["counts"]
        items = report["items"]
        assert counts["items"] == len(items)
        assert counts["gold_chunks_total"] == sum(len(it["gold_chunk_ids"]) for it in items)
        assert counts["technical_items"] == sum(1 for it in items if it["technical_marker"])
        assert counts["threads"] == len({it["thread_id"] for it in items})
        assert counts["items_with_multiple_gold_chunks"] == sum(1 for it in items if len(it["gold_chunk_ids"]) > 1)
        assert counts["query_prefix40_in_gold_title"] == sum(1 for it in items if it["query_prefix40_in_gold_title"])
        assert counts["full_query_in_gold_title"] == sum(1 for it in items if it["full_query_in_gold_title"])
        assert counts["query_in_gold_content"] == sum(1 for it in items if it["query_in_gold_content"])
        # Every drop reason is explicit: selected pairs collapse into items or drops.
        assert (
            counts["selected_pairs"] - counts["collapsed_duplicate_pairs"]
            == counts["items"]
            + counts["dropped_same_chunk_or_overlap"]
            + counts["dropped_content_leak"]
            + counts["dropped_title_leak"]
        )
        assert "full text" in report["criteria"]["question"]
        assert "full text" in report["criteria"]["reply"]
        # The title_visibility block must agree with counts and with the real KB cap.
        vis = report["title_visibility"]
        assert vis["items_total"] == counts["items"]
        assert vis["items_with_prefix40_in_gold_title"] == counts["query_prefix40_in_gold_title"]
        assert vis["items_with_full_query_in_gold_title"] == counts["full_query_in_gold_title"]
        assert vis["kb_max_title_chars"] == 93 and vis["kb_title_content_cap_chars"] == 90
        assert vis["kb_titles_truncated_with_ellipsis"] == 233632
        assert vis["items_with_prefix40_in_gold_title"] == sum(1 for it in items if it["query_prefix40_in_gold_title"])
    assert root["title_visible"] is True and follow["title_visible"] is False


def test_benchmark_core_invariants() -> None:
    for report in (_root(), _follow()):
        items = report["items"]
        for item in items:
            assert item["query"] and item["gold_chunk_ids"]
            assert item["question_chunk_id"] not in item["gold_chunk_ids"]
            assert len(item["gold_chunk_ids"]) == item["reply_chunks"]
            assert item["gold_chunk_ids"] == sorted(set(item["gold_chunk_ids"]))
            assert 20 <= len(item["query"]) <= 400 and "?" in item["query"]
            assert item["query_prefix40_in_gold_title"] is False or report["title_visible"]
            if not report["title_visible"]:
                assert item["full_query_in_gold_title"] is False
        # Strict construction filters all leaks: root is prefix-visible by design
        # (the KB copies a 93-char-truncated root prefix into every title),
        # follow-up has none.
        prefix_leaks = sum(1 for it in items if it["query_prefix40_in_gold_title"])
        content_leaks = sum(1 for it in items if it["query_in_gold_content"])
        assert content_leaks == 0, "no item may have the query inside a gold chunk"
        if report["title_visible"]:
            assert prefix_leaks == len(items)
        else:
            assert prefix_leaks == 0, "follow-up set must be fully non-leaky"
            assert sum(1 for it in items if it["full_query_in_gold_title"]) == 0


def test_benchmark_counts_and_leaks() -> None:
    root, follow = _root(), _follow()
    assert root["counts"]["items"] == 424 and root["counts"]["gold_chunks_total"] == 754
    assert follow["counts"]["items"] == 5041 and follow["counts"]["gold_chunks_total"] == 5234
    assert root["counts"]["threads"] == 424 and follow["counts"]["threads"] == 3284
    assert root["counts"]["dropped_content_leak"] == 1
    assert root["counts"]["dropped_title_leak"] == 0
    assert follow["counts"]["dropped_content_leak"] == 8
    assert follow["counts"]["dropped_title_leak"] == 6
    assert root["counts"]["query_prefix40_in_gold_title"] == 424
    assert root["counts"]["full_query_in_gold_title"] == 27
    assert follow["counts"]["query_prefix40_in_gold_title"] == 0
    assert follow["counts"]["full_query_in_gold_title"] == 0


def test_reported_rates_match_per_item_hits() -> None:
    report = _load("rag_final_eval.json")
    n_by_prefix = {
        "root": len(_root()["items"]),
        "followup60": 60,
        "followup1000": 1000,
        "followup5041": len(_follow()["items"]),
    }
    for label, entry in report["new"].items():
        hits = entry["hits"]
        assert len(hits) == entry["n"] == n_by_prefix[label.split("|")[0]]
        assert round(sum(hits) / len(hits) * 100, 1) == entry["answer@10"]
    base = report["baseline"]
    for key in ("root", "followup60"):
        assert len(base["hits"][key]) == base["recomputed"][key]["n"] == len(base["hits"][key])
        assert round(sum(base["hits"][key]) / len(base["hits"][key]) * 100, 1) == base["recomputed"][key]["answer@10"]


def test_eval_sample_membership_is_reproducible_from_item_ids() -> None:
    """The 60/1,000/full follow-up runs must cover exactly the expected items."""
    import numpy as np

    report = _load("rag_final_eval.json")
    root_ids = [it["id"] for it in _root()["items"]]
    follow_ids = [it["id"] for it in _follow()["items"]]
    baseline_ids = [rec["id"] for rec in _load("rag_baseline_followup_sample.json")["records"]]
    rng = np.random.default_rng(7)
    thousand = [follow_ids[int(i)] for i in rng.choice(len(follow_ids), 1000, replace=False)]

    assert report["new"]["root|hybrid|expand=0"]["item_ids"] == root_ids
    assert report["new"]["root|hybrid|expand=1"]["item_ids"] == root_ids
    assert report["new"]["followup60|hybrid|expand=0"]["item_ids"] == baseline_ids
    assert report["new"]["followup60|hybrid|expand=1"]["item_ids"] == baseline_ids
    assert report["new"]["followup1000|hybrid|expand=0"]["item_ids"] == thousand
    assert report["new"]["followup1000|hybrid|expand=1"]["item_ids"] == thousand
    assert report["new"]["followup5041|hybrid|expand=0"]["item_ids"] == follow_ids
    assert report["new"]["followup5041|hybrid|expand=1"]["item_ids"] == follow_ids
    # tfidf runs use the same item order as their hybrid counterparts.
    assert report["new"]["root|tfidf|expand=0"]["item_ids"] == root_ids
    assert report["new"]["followup1000|tfidf|expand=0"]["item_ids"] == thousand


def test_item_ids_match_evidence_vector_lengths() -> None:
    report = _load("rag_final_eval.json")
    for label, entry in report["new"].items():
        ids = entry["item_ids"]
        assert len(ids) == entry["n"] == len(set(ids)), f"{label}: duplicate item ids"
        assert len(ids) == len(entry["hits"]) == len(entry["ranks"]) == len(entry["thread_hits"])
        assert len(ids) == len(entry["latency_ms"]) == len(entry["top_ids"])


def test_ranks_and_thread_hits_derive_from_raw_top_ids() -> None:
    """Re-derive MRR, answer@10 and thread-hit from the raw returned chunk ids."""
    report = _load("rag_final_eval.json")
    root_by_id = {it["id"]: it for it in _root()["items"]}
    follow_by_id = {it["id"]: it for it in _follow()["items"]}
    for label, entry in report["new"].items():
        is_root = label.startswith("root")
        benchmark = root_by_id if is_root else follow_by_id
        expected_hits: list[bool] = []
        expected_ranks: list[int | None] = []
        expected_thread: list[bool] = []
        for item_id, ids in zip(entry["item_ids"], entry["top_ids"], strict=True):
            item = benchmark[item_id]
            gold = set(item["gold_chunk_ids"])
            assert len(ids) <= 10
            expected_hits.append(any(cid in gold for cid in ids))
            if is_root:
                qc = item["question_chunk_id"]
                ranked = [cid for cid in ids if cid != qc]
            else:
                ranked = ids
            expected_ranks.append(next((i + 1 for i, cid in enumerate(ranked) if cid in gold), None))
            expected_thread.append(any(cid.startswith(f"rag_kb_{int(item['thread_id']):06d}") for cid in ids))
        assert expected_hits == entry["hits"], label
        assert expected_ranks == entry["ranks"], label
        assert expected_thread == entry["thread_hits"], label


def test_every_reported_rate_is_recomputable_from_per_item_evidence() -> None:
    """MRR, thread-hit, top-1 and latency must be derivable from the JSON alone."""
    report = _load("rag_final_eval.json")
    for label, entry in report["new"].items():
        n = entry["n"]
        ranks = entry["ranks"]
        thread_hits = entry["thread_hits"]
        latency_ms = entry["latency_ms"]
        assert len(ranks) == len(thread_hits) == len(latency_ms) == n, label
        # ranks: None or a positive int; each None corresponds to a miss
        assert all(rank is None or (isinstance(rank, int) and rank >= 1) for rank in ranks), label
        assert sum(1 for rank in ranks if rank is not None) == sum(entry["hits"]), label
        mrr = round(sum(1.0 / rank for rank in ranks if rank) / n, 4)
        assert mrr == entry["mrr"], (label, mrr, entry["mrr"])
        thread_pct = round(sum(thread_hits) / n * 100, 1)
        assert thread_pct == entry["thread_context_hit@10"], label
        sorted_lat = sorted(latency_ms)
        assert round(sorted_lat[n // 2], 1) == entry["median_ms"], label
        assert round(sorted_lat[int(n * 0.9)], 1) == entry["p90_ms"], label
        assert round(sum(latency_ms) / 1000, 2) == entry["total_sec"], label
        assert round(sum(latency_ms) / n, 1) == entry["mean_ms"], label
        if label.startswith("root"):
            assert len(entry["top1_question"]) == n
            assert sum(entry["top1_question"]) == entry["top1_question_chunk"], label
        else:
            assert "top1_question" not in entry and "top1_question_chunk" not in entry


def test_recomputed_baseline_matches_saved_summary() -> None:
    report = _load("rag_final_eval.json")
    root_saved = report["baseline"]["root"]
    root_re = report["baseline"]["recomputed"]["root"]
    # The saved baseline was measured on 425 items; one item (a leak under the
    # strict construction) is dropped, so counts differ by one while rates are
    # recomputed on the surviving 424.
    assert report["baseline"]["pairing"]["root"]["queries_dropped_by_strict_rebuild"] == ["ragq_089578"]
    assert root_re["n"] == 424
    assert root_re["top1_question_chunk"] == root_saved["top1_question_chunk"] == 342
    assert root_re["thread_context_hit@10"] == root_saved["thread_context_hit@10"]
    # Dropping the leaked item can shift the median by one rounding step; the
    # recomputed value must stay within a tenth of a second of the saved one.
    assert abs(root_re["median_sec"] - root_saved["median_sec"]) <= 0.1
    follow_saved = report["baseline"]["followup60"]
    follow_re = report["baseline"]["recomputed"]["followup60"]
    assert follow_re["n"] == 60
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


def test_adjacency_control_is_consistent() -> None:
    report = _load("rag_final_eval.json")
    control = report["adjacency_control"]
    root = control["root"]
    assert root["next_chunk_is_gold"]["n"] + root["not_adjacent_control"]["n"] == len(_root()["items"])
    follow = control["followup5041"]
    assert follow["next_chunk_is_gold"]["n"] + follow["not_adjacent_control"]["n"] == len(_follow()["items"])
    # The expansion effect must be concentrated in adjacent items; the control
    # group must not show a positive jump (that would mean expansion helps even
    # when the gold chunk is not the i+1 neighbour).
    for label, entry in (("root", root), ("followup5041", follow)):
        assert entry["next_chunk_is_gold"]["share_pct"] > 80, label
        assert entry["not_adjacent_control"]["delta_pp"] <= 5.0, label


def test_baseline_artifacts_pair_with_benchmarks() -> None:
    from scripts.eval_rag_retrieval import _pair_baseline

    root_items = _root()["items"]
    base_root = _load("rag_baseline_current_pipeline_full.json")["records"]
    paired_items, paired_records, diagnostics = _pair_baseline(base_root, root_items)
    assert diagnostics["saved_records"] == 425
    assert diagnostics["paired_records"] == 424
    assert diagnostics["queries_dropped_by_strict_rebuild"] == ["ragq_089578"]
    assert len(diagnostics["queries_with_gold_changed"]) == 2
    assert all(item["query"] == rec["query"] for item, rec in zip(paired_items, paired_records, strict=True))

    follow_items = _follow()["items"]
    base_follow = _load("rag_baseline_followup_sample.json")["records"]
    f_items, f_records, f_diag = _pair_baseline(base_follow, follow_items)
    assert f_diag["saved_records"] == f_diag["paired_records"] == 60
    assert f_diag["queries_dropped_by_strict_rebuild"] == []
    assert f_diag["queries_with_gold_changed"] == []
    for item, record in zip(f_items, f_records, strict=True):
        assert item["query"] == record["query"]
        assert sorted(item["gold_chunk_ids"]) == sorted(record["gold"])
        assert item["id"] == record["id"]
    assert len({rec["id"] for rec in base_follow}) == 60


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
