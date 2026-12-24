"""Tests for the RAG evaluation script helpers (no real KB, no logs/).

``_evaluate`` is exercised through a tiny in-memory stub that implements the
``search`` contract, so the metric arithmetic, the root-set question-chunk
handling and the baseline pairing/recomputation are tested without loading the
345k-chunk knowledge base.
"""

from __future__ import annotations

from typing import Any

from scripts.eval_rag_retrieval import (
    _baseline_answer_hits,
    _baseline_expanded_hits,
    _evaluate,
    _expand_ids,
    _forward_next_map,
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


def test_root_set_removes_question_chunk_and_computes_mrr() -> None:
    # Baseline-style: question chunk is ranked first, answer chunk second.
    stub = _StubRetriever({"q1": ["t1_00", "t1_01"], "q2": ["t2_00", "t2_05"], "q3": ["t3_00"]})
    summary, hits = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=True,
        expand=False,
    )
    assert hits == [True, True, False]
    assert summary["n"] == 3
    assert summary["answer@10"] == 66.7
    # q1: question chunk removed -> gold at rank 1; q2: gold at rank 1; q3: no gold.
    assert summary["mrr"] == round((1.0 + 1.0 + 0.0) / 3, 4)
    assert summary["top1_question_chunk"] == 3
    assert summary["thread_context_hit@10"] == 100.0
    assert stub.expand_flags == [False, False, False]


def test_followup_set_keeps_question_chunk_in_rank() -> None:
    # The question chunk is NOT removed on the follow-up set (it is not a
    # question chunk from the root benchmark; the baseline does not remove it
    # either).
    stub = _StubRetriever({"q1": ["t1_00", "t1_01"], "q2": ["t2_05"], "q3": ["t3_00"]})
    summary, hits = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=False,
        expand=False,
    )
    assert hits == [True, True, False]
    assert "top1_question_chunk" not in summary
    # q1 gold at rank 2 (question chunk counts), q2 at rank 1, q3 none.
    assert summary["mrr"] == round((0.5 + 1.0 + 0.0) / 3, 4)
    assert summary["thread_context_hit@10"] == 100.0


def test_evaluate_with_expansion_interleaves_forward_neighbour() -> None:
    stub = _StubRetriever({"q1": ["t1_00"], "q2": ["t2_00"], "q3": ["t3_00"]})
    summary_exp, hits_exp = _evaluate(
        stub,  # type: ignore[arg-type]
        _items(),
        tid_of=_tid_of(),
        root_set=True,
        expand=True,
        top_k=2,
    )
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
