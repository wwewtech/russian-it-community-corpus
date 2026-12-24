"""Branch-level tests for the BM25 retriever (defensive paths, cache validation, limits).

Complements ``tests/test_rag_bm25.py``: these tests target the less common
branches — NaN domains/thread ids, corrupt or stale cache metadata, cache write
failures, an index whose candidate set is below or above the 500-candidate cap,
and the keyword-coverage corner cases that make the lexical re-rank drop
candidates. All fixtures are synthetic; nothing depends on ``logs/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ricc.rag import rag_pipeline as rp
from ricc.rag.rag_pipeline import LocalRAGPipeline

pytestmark = pytest.mark.skipif(rp.np is None, reason="numpy is required for the BM25 retriever")


def _rows(n: int = 6) -> list[dict[str, object]]:
    topics = ["kafka", "nginx", "postgres", "python", "docker", "redis", "k8s", "git", "linux", "sql"]
    rows: list[dict[str, object]] = []
    for i in range(n):
        rows.append(
            {
                "chunk_id": f"rag_kb_{i:06d}_00",
                "thread_id": i,
                "title": f"Doc {i} about {topics[i % len(topics)]}",
                "topic_domain": topics[i % len(topics)],
                "topic_tags": [topics[i % len(topics)]],
                "content": f"{topics[i % len(topics)]} idempotent producer retries configure example number {i}",
                "date_range": "2024-01",
            }
        )
    return rows


def _pipeline(tmp_path: Path, rows: list[dict[str, object]] | None = None, **kwargs: object) -> LocalRAGPipeline:
    tmp_path.mkdir(parents=True, exist_ok=True)
    kb = tmp_path / "kb.parquet"
    pd.DataFrame(rows if rows is not None else _rows()).to_parquet(kb, index=False)
    return LocalRAGPipeline(kb, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------- data hygiene


def test_nan_domain_is_excluded_from_filter_map_but_searchable(tmp_path: Path) -> None:
    rows = _rows()
    rows[0]["topic_domain"] = float("nan")  # float NaN in an object column
    rag = _pipeline(tmp_path, rows)
    assert len(rag) == 6
    hits = rag.search("idempotent producer", top_k=6, expand=False)
    assert any(hit["chunk_id"] == "rag_kb_000000_00" for hit in hits)
    # Filtering by a real domain still works and never returns the NaN row.
    filtered = rag.search("idempotent producer", top_k=6, domain_filter="nginx", expand=False)
    assert filtered and all(hit["domain"] == "nginx" for hit in filtered)
    assert all(hit["chunk_id"] != "rag_kb_000000_00" for hit in filtered)
    # The NaN domain is not advertised in stats; real domains are.
    domains = rag.get_stats()["domains"]
    assert "nginx" in domains and "docker" in domains
    assert all(isinstance(domain, str) for domain in domains)


def test_none_and_nan_thread_ids_do_not_break_expansion(tmp_path: Path) -> None:
    rows = _rows(6)
    rows[0]["thread_id"] = None
    rows[1]["thread_id"] = float("nan")
    # A mixed object column holds None literally; a numeric column turns it into NaN.
    rows[2]["thread_id"] = 3
    rows[3]["thread_id"] = 3
    rag = _pipeline(tmp_path, rows)
    # The thread map skips None and NaN threads: rows 2 and 3 (both thread 3)
    # are the only pair, so 2 -> 3 is the single forward edge.
    assert rag._thread_next == {"rag_kb_000002_00": "rag_kb_000003_00"}
    hits = rag.search("idempotent producer", top_k=6, expand=True)
    assert hits
    assert all(hit["chunk_id"] for hit in hits)


def test_thread_ids_that_cannot_be_checked_for_na_are_kept(tmp_path: Path) -> None:
    # An object thread_id column can hold values for which pd.isna returns an
    # array and `if` raises (e.g. a list); the builder must keep the chunk, not
    # crash. parquet cannot store such a mixed column, so patch the in-memory df.
    rag = _pipeline(tmp_path)
    df = rag.df_kb.copy()
    df["thread_id"] = pd.Series([[1, 2], 1, 1, 2, 3, 4], dtype=object)
    rag.df_kb = df
    rag._build_thread_map()
    # threaded rows 1 and 2 form an edge; the list-valued row is kept in the
    # KB but has no map entry.
    assert rag._thread_next == {
        "rag_kb_000001_00": "rag_kb_000002_00",
    }
    assert len(rag) == 6


def test_thread_map_without_thread_id_column_is_empty(tmp_path: Path) -> None:
    rows = _rows(3)
    for row in rows:
        row.pop("thread_id")
    rag = _pipeline(tmp_path, rows)
    assert rag._thread_next == {}
    hits = rag.search("idempotent producer", top_k=3, expand=True)
    assert len(hits) == 3


# ----------------------------------------------------------------- candidate cap


def test_more_than_500_candidates_uses_top_k_selection(tmp_path: Path) -> None:
    rows = []
    for i in range(620):
        rows.append(
            {
                "chunk_id": f"rag_kb_{i:06d}_00",
                "thread_id": i,
                "title": f"Kafka producer guide {i}",
                "topic_domain": "kafka",
                "topic_tags": ["kafka"],
                "content": f"kafka idempotent producer retries configure example number {i}",
                "date_range": "2024-01",
            }
        )
    rag = _pipeline(tmp_path, rows)
    hits = rag.search("kafka idempotent producer", top_k=10, expand=False)
    assert rag.retriever == "hybrid-bm25"
    assert len(hits) == 10
    assert len({hit["chunk_id"] for hit in hits}) == 10
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)
    # id 619 has the largest BM25 idf/tf contribution only if tf differs; all
    # contents are equal apart from the number, so the ranking is deterministic.
    again = rag.search("kafka idempotent producer", top_k=10, expand=False)
    assert [hit["chunk_id"] for hit in again] == [hit["chunk_id"] for hit in hits]


# --------------------------------------------------------------- query corners


def test_query_of_only_stop_words_returns_no_bm25_candidates(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # "как/что/для" are 3+ chars so _extract_keywords keeps them, but the BM25
    # query-term filter drops them -> no candidates -> [] (not an exception).
    assert rag.search("как что для", top_k=3) == []
    assert rag.retriever == "hybrid-bm25"


def test_stop_only_query_with_tfidf_mode_falls_back_to_lexical(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("как что для", top_k=3, mode="tfidf")
    # tfidf finds no BM25 candidates -> None -> lexical fallback; no keyword in
    # content -> [].
    assert hits == []
    assert rag.retriever == "lexical"


def test_lexical_mode_respects_domain_filter(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=5, mode="lexical", domain_filter="nginx")
    assert hits and all(hit["domain"] == "nginx" for hit in hits)


def test_lexical_mode_top_k_stops_early(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    one = rag.search("idempotent producer", top_k=1, mode="lexical")
    three = rag.search("idempotent producer", top_k=3, mode="lexical")
    assert len(one) == 1 and len(three) == 3
    assert one[0]["chunk_id"] == three[0]["chunk_id"]


def test_hybrid_lexical_rerank_drops_candidates_without_keywords(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # Force keyword extraction to return a term that occurs nowhere: BM25 still
    # produces its own candidates from the raw query, the lexical re-rank rejects
    # all of them (covers the `lex <= 0` break in _hybrid_rank).
    with patch.object(rp, "_extract_keywords", return_value=["nowhereterm"]):
        hits = rag.search("kafka idempotent producer", top_k=3, expand=False)
    assert hits == []
    assert rag.retriever == "hybrid-bm25"


def test_tfidf_rerank_returns_none_when_all_scores_are_zero(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # Zero cosine for every candidate and no keyword coverage -> all combos are
    # 0 -> _tfidf_rerank returns None -> the lexical fallback returns [].
    with patch("sklearn.metrics.pairwise.cosine_similarity") as cos:
        cos.return_value = np.zeros((6, 1), dtype=np.float32)
        with patch.object(rp, "_extract_keywords", return_value=["nowhereterm"]):
            hits = rag.search("kafka idempotent producer", top_k=3, mode="tfidf")
    assert hits == []
    assert rag.retriever == "lexical"


def test_expansion_skips_neighbour_missing_from_index(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # Corrupt the thread map so the neighbour is not a row in the KB.
    rag._thread_next = {"rag_kb_000000_00": "rag_kb_999999_99"}
    hits = rag.search("kafka idempotent producer", top_k=3, expand=True)
    # Row 0's neighbour is skipped; the remaining slots are filled by the next
    # ranked rows (row 1 and row 2) without duplicating anything.
    assert [hit["chunk_id"] for hit in hits] == [
        "rag_kb_000000_00",
        "rag_kb_000001_00",
        "rag_kb_000002_00",
    ]


# --------------------------------------------------------------- BM25 internals


def test_ensure_bm25_does_not_retry_after_failure(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    calls = {"n": 0}

    def boom(*args: object, **kwargs: object) -> bool:
        calls["n"] += 1
        raise RuntimeError("no index")

    with patch.object(LocalRAGPipeline, "_build_bm25", side_effect=boom):
        first = rag.search("kafka idempotent producer", top_k=2)
        second = rag.search("kafka idempotent producer", top_k=2)
    assert first and second
    assert calls["n"] == 1
    assert rag.retriever == "lexical"
    assert rag.get_stats()["bm25_index_built"] is False


def test_empty_content_column_disables_bm25(tmp_path: Path) -> None:
    rows = [{"chunk_id": f"c{i}", "title": "t", "content": ""} for i in range(3)]
    rag = _pipeline(tmp_path, rows)
    assert rag.search("kafka", top_k=2) == []
    assert rag.retriever == "lexical"


def test_bm25_candidates_guard_empty_vocab_and_ids(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # Empty vocabulary: no candidates, no exception.
    rag._bm25 = np.zeros((len(rag._ids), 0), dtype=np.float32)
    rag._bm25_vocab = {}
    rag._bm25_attempted = True
    rag.retriever = "lexical"
    hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits == []
    assert rag.retriever == "hybrid-bm25"

    # Vocabulary maps a term but the index has zero docs -> k <= 0 guard.
    rag2 = _pipeline(tmp_path / "second")
    rag2._bm25 = np.zeros((0, 1), dtype=np.float32)
    rag2._bm25_vocab = {"kafka": 0}
    rag2._bm25_ids = []
    rag2._bm25_attempted = True
    assert rag2.search("kafka", top_k=2, expand=False) == []
    assert rag2.retriever == "hybrid-bm25"


# ------------------------------------------------------------------- cache paths


def _cache_files(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "dataset_output" / "intermediate" / "rag_index"
    npz = list(root.glob("bm25_*.npz"))
    meta = list(root.glob("bm25_*.json"))
    assert len(npz) == 1 and len(meta) == 1
    return npz[0], meta[0]


def _build_with_cache(tmp_path: Path) -> tuple[Path, Path]:
    kb = tmp_path / "dataset_output" / "parquet" / "kb.parquet"
    kb.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows()).to_parquet(kb, index=False)
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        rag = LocalRAGPipeline(kb)
        rag.search("kafka idempotent producer", top_k=2)
    return _cache_files(tmp_path)


def _assert_rebuilt(tmp_path: Path, *, expect_cache: bool) -> None:
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        rag = LocalRAGPipeline(tmp_path / "dataset_output" / "parquet" / "kb.parquet")
        hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits and hits[0]["chunk_id"] == "rag_kb_000000_00"
    assert rag.get_stats()["bm25_loaded_from_cache"] is expect_cache


@pytest.mark.parametrize(
    ("mutate", "expect_cache"),
    [
        (lambda m: m.update({"version": 999}), False),
        (lambda m: m.update({"k1": 9.9}), False),
        (lambda m: m.update({"b": 0.1}), False),
        (lambda m: m.update({"parquet_size": 1}), False),
        (lambda m: m.update({"parquet_mtime_ns": 1}), False),
        (lambda m: m.update({"n_docs": 1}), False),
        (lambda m: m.update({"ids": m["ids"][:-1]}), False),
        (lambda m: m.update({"ids": ["x"] * len(m["ids"])}), False),
        (lambda m: m.update({"vocab": {"kafka": 0}}), False),
        (lambda m: m.update({"vocab": {}}), False),
        (lambda m: None, True),
    ],
    ids=[
        "version",
        "k1",
        "b",
        "parquet-size",
        "parquet-mtime",
        "n-docs",
        "ids-short",
        "ids-renamed",
        "vocab-short",
        "vocab-empty",
        "valid",
    ],
)
def test_cache_metadata_validation(tmp_path: Path, mutate, expect_cache: bool) -> None:
    _, meta_path = _build_with_cache(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mutate(meta)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    _assert_rebuilt(tmp_path, expect_cache=expect_cache)


def test_cache_with_wrong_matrix_shape_is_rebuilt(tmp_path: Path) -> None:
    npz_path, meta_path = _build_with_cache(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Matrix has one row while metadata lists all ids -> shape mismatch.
    import scipy.sparse as sp

    sp.save_npz(npz_path, sp.csr_matrix(np.zeros((1, len(meta["vocab"])), dtype=np.float32)))
    _assert_rebuilt(tmp_path, expect_cache=False)


def test_cache_write_failure_does_not_break_search(tmp_path: Path) -> None:
    kb = tmp_path / "dataset_output" / "parquet" / "kb.parquet"
    kb.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows()).to_parquet(kb, index=False)
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2), patch("scipy.sparse.save_npz", side_effect=OSError("disk full")):
        rag = LocalRAGPipeline(kb)
        hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits and hits[0]["chunk_id"] == "rag_kb_000000_00"
    assert rag.get_stats()["bm25_index_built"] is True
    assert rag.get_stats()["bm25_loaded_from_cache"] is False


def test_no_cache_when_cache_paths_unavailable(tmp_path: Path) -> None:
    kb = tmp_path / "kb.parquet"
    pd.DataFrame(_rows()).to_parquet(kb, index=False)
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2), patch.object(LocalRAGPipeline, "_cache_paths", return_value=None):
        rag = LocalRAGPipeline(kb)
        hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits
    assert rag.get_stats()["bm25_loaded_from_cache"] is False
    assert not (tmp_path / "intermediate").exists()
