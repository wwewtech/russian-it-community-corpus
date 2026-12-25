"""Tests for the RAG evaluation script helpers (no real KB, no logs/).

``_evaluate`` is exercised through a tiny in-memory stub that implements the
``search`` contract, so the metric arithmetic, the root-set question-chunk
handling and the baseline pairing/recomputation are tested without loading the
345k-chunk knowledge base.
"""

from __future__ import annotations

from typing import Any

import pytest

from scripts.eval_rag_retrieval import (
    _adjacency_control,
    _baseline_answer_hits,
    _baseline_expanded_hits,
    _evaluate,
    _expand_ids,
    _forward_next_map,
    _pair_baseline,
    _recompute_baseline_summary,
    _significance,
)


class _StubRetriever:
    """Returns a fixed ranked chunk-id list per query."""

    def __init__(self, hits: dict[str, list[str]]) -> None:
        self.hits = hits
        self.expand_flags: list[bool] = []

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid", expand: bool = True) -> list[dict[str, Any]]:
        self.expand_flags.append(expand)
        ids = self.hits.get(query, [])[:top_k]
        if expand:
            # emulate a forward neighbour from the id suffix when present
            out = list(ids)
            for cid in ids:
                head, _, suffix = cid.rpartition("_")
                if suffix.isdigit() and len(out) < top_k:
                    out.append(f"{head}_{int(suffix) + 1:02d}")
            ids = out[:top_k]
        return [{"chunk_id": cid, "score": 1.0} for cid in ids]


def _items() -> list[dict[str, Any]]:
    return [
        {
            "id": "q1",
            "thread_id": 1,
            "query": "q1",
            "gold_chunk_ids": ["t1_01"],
            "question_chunk_id": "t1_00",
        },
        {
            "id": "q2",
            "thread_id": 2,
            "query": "q2",
            "gold_chunk_ids": ["t2_05", "t2_06"],
            "question_chunk_id": "t2_00",
        },
        {
            "id": "q3",
            "thread_id": 3,
            "query": "q3",
            "gold_chunk_ids": ["t3_09"],
            "question_chunk_id": "t3_00",
        },
    ]


def _tid_of() -> dict[str, int]:
    return {
        "t1_00": 1,
        "t1_01": 1,
        "t2_00": 2,
        "t2_05": 2,
        "t2_06": 2,
        "t3_00": 3,
        "t3_09": 3,
    }


def test_evaluate_rejects_an_empty_item_set() -> None:
    """An empty set would divide by zero; it must fail with a clear message."""
    stub = _StubRetriever({})
    with pytest.raises(SystemExit, match="empty item set"):
        _evaluate(stub, [], tid_of=_tid_of(), root_set=True, expand=False)  # type: ignore[arg-type]


def test_recompute_baseline_summary_rejects_empty_records() -> None:
    with pytest.raises(SystemExit, match="empty record set"):
        _recompute_baseline_summary([], [], root_set=True)


def test_adjacency_control_tolerates_empty_group() -> None:
    """A set with no non-adjacent items must not divide by zero."""
    control = _adjacency_control(
        [
            {"question_chunk_id": "t1_00", "gold_chunk_ids": ["t1_01"]},
        ],
        [True],
        [True],
        {"t1_00": "t1_01"},
    )
    assert control["next_chunk_is_gold"]["n"] == 1
    assert control["not_adjacent_control"] == {
        "n": 0,
        "share_pct": 0.0,
        "expand0_answer@10": None,
        "expand1_answer@10": None,
    }


def test_root_set_removes_question_chunk_and_computes_mrr() -> None:
    # Baseline-style: question chunk is ranked first, answer chunk second.
    stub = _StubRetriever({"q1": ["t1_00", "t1_01"], "q2": ["t2_00", "t2_05"], "q3": ["t3_00"]})
    summary, evidence = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=True,
        expand=False,
    )
    hits = evidence["hits"]
    assert hits == [True, True, False]
    assert summary["n"] == 3
    assert summary["answer@10"] == 66.7
    # q1: question chunk removed -> gold at rank 1; q2: gold at rank 1; q3: no gold.
    assert summary["mrr"] == round((1.0 + 1.0 + 0.0) / 3, 4)
    assert summary["top1_question_chunk"] == 3
    assert summary["thread_context_hit@10"] == 100.0
    assert stub.expand_flags == [False, False, False]
    # The per-item evidence lets every summary rate be recomputed:
    assert evidence["ranks"] == [1, 1, None]
    assert evidence["thread_hits"] == [True, True, True]
    assert evidence["top1_question"] == [True, True, True]
    assert evidence["item_ids"] == ["q1", "q2", "q3"]
    assert evidence["top_ids"] == [["t1_00", "t1_01"], ["t2_00", "t2_05"], ["t3_00"]]
    assert len(evidence["latency_ms"]) == 3
    assert round(sum(evidence["latency_ms"]), 2) >= 0


def test_followup_set_keeps_question_chunk_in_rank() -> None:
    # The question chunk is NOT removed on the follow-up set (it is not a
    # question chunk from the root benchmark; the baseline does not remove it
    # either).
    stub = _StubRetriever({"q1": ["t1_00", "t1_01"], "q2": ["t2_05"], "q3": ["t3_00"]})
    summary, evidence = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=False,
        expand=False,
    )
    hits = evidence["hits"]
    assert hits == [True, True, False]
    assert "top1_question_chunk" not in summary
    assert "top1_question" not in evidence
    # q1 gold at rank 2 (question chunk counts), q2 at rank 1, q3 none.
    assert summary["mrr"] == round((0.5 + 1.0 + 0.0) / 3, 4)
    assert summary["thread_context_hit@10"] == 100.0
    assert evidence["ranks"] == [2, 1, None]


def test_evaluate_with_expansion_interleaves_forward_neighbour() -> None:
    stub = _StubRetriever({"q1": ["t1_00"], "q2": ["t2_00"], "q3": ["t3_00"]})
    summary_exp, evidence_exp = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=True,
        expand=True,
        top_k=2,
    )
    hits_exp = evidence_exp["hits"]
    # Expanded top-2: q1 -> t1_00, t1_01 (gold); q2 -> t2_00, t2_01 (no gold);
    # q3 -> t3_00, t3_01 (no gold).
    assert hits_exp == [True, False, False]
    assert summary_exp["answer@10"] == 33.3
    assert stub.expand_flags == [True, True, True]


def test_forward_next_map_and_expand_roundtrip() -> None:
    ids = ["x_00", "x_01", "x_02", "y_00", "z_00", "z_01"]
    threads = [1, 1, 1, 2, 3, 3]
    nxt = _forward_next_map(ids, threads)
    assert nxt == {"x_00": "x_01", "x_01": "x_02", "z_00": "z_01"}
    assert _expand_ids(["x_01", "y_00", "z_00"], 3, nxt) == ["x_01", "x_02", "y_00"]
    # A chunk that was already emitted as a neighbour is not re-emitted or
    # expanded again when its own rank comes up (matches the pipeline).
    assert _expand_ids(["x_00", "x_01", "x_02"], 5, nxt) == ["x_00", "x_01", "x_02"]


def test_baseline_hit_helpers() -> None:
    items = _items()
    records = [
        {"hits": ["t1_00", "t1_01"], "elapsed_sec": 1.0},
        {"hits": ["t2_00"], "elapsed_sec": 2.0},
        {"hits": ["t3_00", "t3_01"], "elapsed_sec": 3.0},
    ]
    assert _baseline_answer_hits(records, items) == [True, False, False]
    next_of = _forward_next_map(["t1_00", "t1_01", "t2_00", "t2_01", "t3_00", "t3_01"], [1, 1, 2, 2, 3, 3])
    # Baseline expansion: q1 already hits; q2's t2_00 expands to t2_01 (not gold);
    # q3's t3_00 expands to t3_01 (not gold).
    assert _baseline_expanded_hits(records, items, next_of) == [True, False, False]
    # With gold at t2_01 the expansion does turn the miss into a hit.
    items2 = [dict(it) for it in items]
    items2[1]["gold_chunk_ids"] = ["t2_01"]
    assert _baseline_answer_hits(records, items2) == [True, False, False]
    assert _baseline_expanded_hits(records, items2, next_of) == [True, True, False]


def test_recompute_baseline_summary_matches_records() -> None:
    # The baseline recompute derives thread context from real KB chunk ids
    # (``rag_kb_<thread>[_<k>]``); use those shapes here.
    items = [
        {
            "id": "q1",
            "thread_id": 1,
            "query": "q1",
            "gold_chunk_ids": ["rag_kb_000001_01"],
            "question_chunk_id": "rag_kb_000001_00",
        },
        {
            "id": "q2",
            "thread_id": 2,
            "query": "q2",
            "gold_chunk_ids": ["rag_kb_000002_05"],
            "question_chunk_id": "rag_kb_000002_00",
        },
        {
            "id": "q3",
            "thread_id": 3,
            "query": "q3",
            "gold_chunk_ids": ["rag_kb_000003_09"],
            "question_chunk_id": "rag_kb_000003_00",
        },
    ]
    records = [
        {"hits": ["rag_kb_000001_00", "rag_kb_000001_01"], "elapsed_sec": 1.0, "thread_context_hit": True},
        {"hits": ["rag_kb_000002_00", "rag_kb_000002_05"], "elapsed_sec": 3.0, "thread_context_hit": True},
        # Hits from an unrelated thread: answer miss AND thread-context miss.
        {"hits": ["rag_kb_000099_00"], "elapsed_sec": 2.0, "thread_context_hit": False},
    ]
    out = _recompute_baseline_summary(records, items, root_set=True)
    assert out["n"] == 3
    assert out["answer@10"] == 66.7
    assert out["mrr"] == round((1.0 + 1.0 + 0.0) / 3, 4)
    # Only the first two top-1s are the question chunk.
    assert out["top1_question_chunk"] == 2
    assert out["thread_context_hit@10"] == 66.7
    assert out["median_sec"] == 2.0
    assert out["p90_sec"] == 3.0


def test_significance_helper_shapes() -> None:
    base = [False, True, False, True]
    new = [True, True, False, True]
    sig = _significance(base, new)
    assert sig["a_only_pass"] == 0 and sig["b_only_pass"] == 1
    assert sig["p_value"] == 1.0 and sig["significant"] is False
    assert sig["variant_a"] == "base" and sig["variant_b"] == "new"


def test_pair_baseline_by_query_reports_drops_and_gold_changes() -> None:
    items = [
        {"id": "q1", "thread_id": 1, "query": "one?", "gold_chunk_ids": ["g1"], "question_chunk_id": "q1"},
        {"id": "q2", "thread_id": 2, "query": "two?", "gold_chunk_ids": ["g2", "g2b"], "question_chunk_id": "q2"},
        {"id": "new", "thread_id": 3, "query": "new?", "gold_chunk_ids": ["g3"], "question_chunk_id": "q3"},
    ]
    records = [
        {"id": "q1", "query": "one?", "gold": ["g1"]},
        {"id": "q2", "query": "two?", "gold": ["g2"]},  # gold widened by the strict rebuild
        {"id": "qdrop", "query": "dropped?", "gold": ["gx"]},
    ]
    paired_items, paired_records, diag = _pair_baseline(records, items)
    assert [it["id"] for it in paired_items] == ["q1", "q2"]
    assert [rec["id"] for rec in paired_records] == ["q1", "q2"]
    assert diag == {
        "saved_records": 3,
        "paired_records": 2,
        "queries_dropped_by_strict_rebuild": ["qdrop"],
        "queries_with_gold_changed": ["q2"],
    }


def test_pair_baseline_rejects_duplicate_queries() -> None:
    """Two items with the same query text would make query pairing ambiguous."""
    items = [
        {"id": "q1", "thread_id": 1, "query": "same?", "gold_chunk_ids": ["g1"], "question_chunk_id": "q1"},
        {"id": "q2", "thread_id": 2, "query": "same?", "gold_chunk_ids": ["g2"], "question_chunk_id": "q2"},
    ]
    records = [{"id": "q1", "query": "same?", "gold": ["g1"]}]
    with pytest.raises(SystemExit, match="not unique"):
        _pair_baseline(records, items)


def test_adjacency_control_splits_adjacent_and_control_items() -> None:
    items = [
        {"thread_id": 1, "question_chunk_id": "x_00", "gold_chunk_ids": ["x_01"]},  # adjacent
        {"thread_id": 1, "question_chunk_id": "x_00", "gold_chunk_ids": ["x_00", "x_01"]},  # adjacent
        {"thread_id": 2, "question_chunk_id": "y_00", "gold_chunk_ids": ["y_02"]},  # not adjacent
        {"thread_id": 2, "question_chunk_id": "y_00", "gold_chunk_ids": ["y_00", "y_02"]},  # not adjacent
    ]
    next_of = {"x_00": "x_01", "y_00": "y_01"}
    h0 = [False, True, False, True]
    h1 = [True, True, True, True]
    control = _adjacency_control(items, h0, h1, next_of)
    adj = control["next_chunk_is_gold"]
    ctl = control["not_adjacent_control"]
    assert adj["n"] == 2 and round(adj["share_pct"], 1) == 50.0
    assert adj["expand0_answer@10"] == 50.0 and adj["expand1_answer@10"] == 100.0
    assert ctl["n"] == 2 and ctl["expand0_answer@10"] == 50.0 and ctl["expand1_answer@10"] == 100.0
    # An item whose gold is not the neighbour must not gain from expansion:
    # in the control group here expansion still hits only because the hits say so;
    # the helper reports the raw numbers, the test only pins the split.
    assert adj["share_pct"] == 50.0 and ctl["share_pct"] == 50.0
