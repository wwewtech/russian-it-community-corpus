"""Tests for the BM25 + lexical re-rank + thread-expansion retriever.

These tests use small synthetic parquet fixtures; no real knowledge base or
``logs/`` artifact is required, so they run in a clean CI checkout. BM25 tests
are skipped if ``scipy`` is not installed (the pipeline itself then falls back
to lexical ranking).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from ricc.rag import rag_pipeline as rp
from ricc.rag.rag_pipeline import LocalRAGPipeline, _bm25_query_terms, _doc_tokens, _extract_keywords

pytestmark = pytest.mark.skipif(rp.np is None, reason="numpy is required for the BM25 retriever")


def _kb_rows() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "t1_00",
            "thread_id": 1,
            "title": "Kafka idempotent producer",
            "topic_domain": "kafka",
            "topic_tags": ["kafka"],
            "content": "Enable idempotence for the producer with retries and acks all.",
            "date_range": "2024-01",
        },
        {
            "chunk_id": "t1_01",
            "thread_id": 1,
            "title": "Kafka consumer",
            "topic_domain": "kafka",
            "topic_tags": ["kafka"],
            "content": "Consumer group rebalance when members leave.",
            "date_range": "2024-01",
        },
        {
            "chunk_id": "t1_02",
            "thread_id": 1,
            "title": "Kafka consumer followup",
            "topic_domain": "kafka",
            "topic_tags": ["kafka"],
            "content": "Session timeout and heartbeat settings for consumers.",
            "date_range": "2024-01",
        },
        {
            "chunk_id": "t2_00",
            "thread_id": 2,
            "title": "Nginx reverse proxy",
            "topic_domain": "nginx",
            "topic_tags": ["nginx"],
            "content": "proxy_pass upstream keepalive and worker processes.",
            "date_range": "2024-02",
        },
        {
            "chunk_id": "t2_01",
            "thread_id": 2,
            "title": "Nginx ssl",
            "topic_domain": "nginx",
            "topic_tags": ["nginx"],
            "content": "ssl_certificate and ssl_protocols for TLS termination.",
            "date_range": "2024-02",
        },
        {
            "chunk_id": "t3_00",
            "thread_id": 3,
            "title": "Postgres indexes",
            "topic_domain": "postgres",
            "topic_tags": ["postgres"],
            "content": "explain analyze and btree index for range queries.",
            "date_range": "2024-03",
        },
    ]


def _write_kb(path: Path, rows: list[dict[str, object]] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows if rows is not None else _kb_rows()).to_parquet(path, index=False)
    return path


def _pipeline(tmp_path: Path, rows: list[dict[str, object]] | None = None, **kwargs: object) -> LocalRAGPipeline:
    kb = _write_kb(tmp_path / "kb.parquet", rows)
    return LocalRAGPipeline(kb, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- BM25


def test_bm25_ranks_exact_title_match_first(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=5, expand=False)
    assert rag.retriever == "hybrid-bm25"
    assert hits
    assert hits[0]["chunk_id"] == "t1_00"
    assert all(hit["score"] > 0 for hit in hits)
    # Chunks with no query keyword in title/content are not returned.
    assert all(
        hit["chunk_id"] in {"t1_00", "t1_01", "t1_02"} or "idempotent" in hit["content"] or "producer" in hit["title"]
        for hit in hits
    )


def test_scores_are_non_increasing_and_deterministic(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    first = rag.search("kafka consumer group", top_k=5, expand=False)
    second = rag.search("kafka consumer group", top_k=5, expand=False)
    scores = [hit["score"] for hit in first]
    assert scores == sorted(scores, reverse=True)
    assert [hit["chunk_id"] for hit in first] == [hit["chunk_id"] for hit in second]


def test_lexical_mode_uses_keyword_coverage_only(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=3, mode="lexical", expand=True)
    assert rag.retriever == "lexical"
    assert hits and hits[0]["chunk_id"] == "t1_00"
    # Keyword coverage is over content only: t1_00's title matches both keywords,
    # but its content has only "producer".
    assert hits[0]["score"] == 1.5
    # Lexical mode never expands: only chunks containing the keywords appear.
    assert all("idempotent" in hit["title"].lower() or "idempotent" in hit["content"].lower() for hit in hits)


def test_use_tfidf_false_forces_lexical(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path, use_tfidf=False)
    hits = rag.search("idempotent producer", top_k=2)
    assert rag.retriever == "lexical"
    assert hits and hits[0]["chunk_id"] == "t1_00"
    assert rag.get_stats()["bm25_index_built"] is False


def test_tfidf_mode_returns_ranked_hits(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=3, mode="tfidf", expand=False)
    assert rag.retriever in {"hybrid-tfidf", "lexical"}
    assert hits and hits[0]["chunk_id"] == "t1_00"
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)


def test_empty_and_short_queries(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    assert rag.search("", top_k=5) == []
    assert rag.search("   ", top_k=5) == []
    assert rag.search("a b", top_k=5) == []
    assert rag.search("xyznonexistentterm123", top_k=5) == []
    assert rag.search("kafka", top_k=0) == []


# ----------------------------------------------------------------------- ranking


def test_top_k_limits_output(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    for k in (1, 2, 3):
        assert len(rag.search("kafka consumer", top_k=k)) <= k


def test_unknown_mode_falls_back_to_hybrid(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=2, mode="bogus", expand=False)
    assert rag.retriever == "hybrid-bm25"
    assert hits and hits[0]["chunk_id"] == "t1_00"


# --------------------------------------------------------------------- expansion


def test_forward_expansion_interleaves_next_chunk(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    plain = rag.search("idempotent producer", top_k=2, expand=False)
    expanded = rag.search("idempotent producer", top_k=2, expand=True)
    assert [hit["chunk_id"] for hit in plain] == ["t1_00"]
    # t1_01 is the forward neighbour of t1_00 (no query keywords of its own).
    assert [hit["chunk_id"] for hit in expanded] == ["t1_00", "t1_01"]
    # The neighbour inherits the parent's score, so scores stay non-increasing.
    assert expanded[1]["score"] == expanded[0]["score"]


def test_expansion_never_moves_backwards(tmp_path: Path) -> None:
    rows = _kb_rows()
    # Make the last chunk of thread 1 the only match for the query.
    rows[0]["title"] = "Kafka setup"
    rows[0]["content"] = "Enable duplicates handling with retries and acks all."
    rows[1]["content"] = "Consumer group rebalance when members leave."
    rows[2]["content"] = "idempotent producer retries exactly once"
    rag = _pipeline(tmp_path, rows)
    hits = rag.search("idempotent producer", top_k=2, expand=False)
    assert hits[0]["chunk_id"] == "t1_02"
    # t1_02 has no forward neighbour; expansion must not pull t1_01 in.
    expanded = rag.search("idempotent producer", top_k=2, expand=True)
    assert [hit["chunk_id"] for hit in expanded] == ["t1_02"]


def test_expansion_respects_domain_filter(tmp_path: Path) -> None:
    rows = _kb_rows()
    rows[0]["content"] = "idempotent producer retries exactly once"
    rows[1]["topic_domain"] = "nginx"
    rag = _pipeline(tmp_path, rows)
    hits = rag.search("idempotent producer", top_k=2, domain_filter="kafka", expand=True)
    assert [hit["chunk_id"] for hit in hits] == ["t1_00"]
    assert all(hit["domain"] == "kafka" for hit in hits)


def test_expansion_disabled_for_lexical_mode(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=2, mode="lexical", expand=True)
    assert [hit["chunk_id"] for hit in hits] == ["t1_00"]


def test_no_thread_ids_means_no_expansion(tmp_path: Path) -> None:
    rows = _kb_rows()
    for row in rows:
        row.pop("thread_id")
    rag = _pipeline(tmp_path, rows)
    hits = rag.search("idempotent producer", top_k=2, expand=True)
    assert [hit["chunk_id"] for hit in hits] == ["t1_00"]
    assert rag.retriever == "hybrid-bm25"


# ----------------------------------------------------------- domain and fallback


def test_domain_filter_restricts_hybrid_results(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("kafka consumer", top_k=5, domain_filter="kafka", expand=False)
    assert hits and all(hit["domain"] == "kafka" for hit in hits)
    # Unknown domain keeps the legacy fallback: unfiltered search.
    fallback = rag.search("kafka consumer", top_k=5, domain_filter="nonexistent", expand=False)
    assert fallback and fallback[0]["chunk_id"] == "t1_01"


def test_domain_filter_with_no_matching_candidate_falls_back(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    hits = rag.search("idempotent producer", top_k=3, domain_filter="nginx", expand=False)
    # Domain exists, but none of its chunks match the query: fall back rather than return [].
    assert hits and hits[0]["chunk_id"] == "t1_00"


def test_bm25_build_failure_falls_back_to_lexical(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    with patch.object(LocalRAGPipeline, "_build_bm25", side_effect=RuntimeError("no scipy")):
        hits = rag.search("idempotent producer", top_k=3, expand=False)
    assert rag.retriever == "lexical"
    assert hits and hits[0]["chunk_id"] == "t1_00"
    assert rag.get_stats()["bm25_index_built"] is False


def test_tfidf_vectorizer_failure_falls_back_to_lexical(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    with patch("sklearn.feature_extraction.text.TfidfVectorizer", side_effect=RuntimeError("boom")):
        hits = rag.search("idempotent producer", top_k=2, mode="tfidf")
    assert rag.retriever == "lexical"
    assert hits and hits[0]["chunk_id"] == "t1_00"


# -------------------------------------------------------------------- exclude ids


def test_exclude_thread_ids_drops_chunks_and_skips_cache(tmp_path: Path) -> None:
    rows = _kb_rows()
    rag = _pipeline(tmp_path, rows, exclude_thread_ids={2})
    assert len(rag) == 4
    hits = rag.search("nginx reverse proxy", top_k=3)
    assert all(hit["chunk_id"] not in {"t2_00", "t2_01"} for hit in hits)
    assert not (tmp_path / "intermediate" / "rag_index").exists()


# --------------------------------------------------------------------- cache


def test_bm25_cache_round_trip_and_validation(tmp_path: Path) -> None:
    kb = _write_kb(tmp_path / "dataset_output" / "parquet" / "kb.parquet")
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        first = LocalRAGPipeline(kb)
        first_hits = first.search("idempotent producer", top_k=2, expand=False)
        assert first.get_stats()["bm25_loaded_from_cache"] is False

        cache_dir = tmp_path / "dataset_output" / "intermediate" / "rag_index"
        npz_files = list(cache_dir.glob("bm25_*.npz"))
        json_files = list(cache_dir.glob("bm25_*.json"))
        assert len(npz_files) == 1 and len(json_files) == 1
        meta = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert meta["version"] == rp._CACHE_VERSION
        assert meta["k1"] == rp._BM25_K1 and meta["b"] == rp._BM25_B
        assert "ids" in meta and "vocab" in meta

        second = LocalRAGPipeline(kb)
        second_hits = second.search("idempotent producer", top_k=2, expand=False)
        assert second.get_stats()["bm25_loaded_from_cache"] is True
        assert [h["chunk_id"] for h in second_hits] == [h["chunk_id"] for h in first_hits]

        # A corrupt metadata file must trigger a rebuild, never a crash.
        json_files[0].write_text("{not json", encoding="utf-8")
        third = LocalRAGPipeline(kb)
        third_hits = third.search("idempotent producer", top_k=2, expand=False)
        assert third.get_stats()["bm25_loaded_from_cache"] is False
        assert [h["chunk_id"] for h in third_hits] == [h["chunk_id"] for h in first_hits]


def test_cache_is_rebuilt_when_parquet_changes(tmp_path: Path) -> None:
    kb = _write_kb(tmp_path / "dataset_output" / "parquet" / "kb.parquet")
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        first = LocalRAGPipeline(kb)
        first.search("idempotent producer", top_k=2)
        rows = _kb_rows()
        rows.append(
            {
                "chunk_id": "t4_00",
                "thread_id": 4,
                "title": "Kafka transactions",
                "topic_domain": "kafka",
                "topic_tags": ["kafka"],
                "content": "idempotent producer transactions across partitions",
                "date_range": "2024-04",
            }
        )
        _write_kb(kb, rows)
        second = LocalRAGPipeline(kb)
        second.search("idempotent producer", top_k=2)
        assert second.get_stats()["bm25_loaded_from_cache"] is False
        assert len(second) == 7


# ------------------------------------------------------------------- unit helpers


def test_bm25_query_terms_stop_filter_dedup_and_limit() -> None:
    terms = _bm25_query_terms("Как настроить Kafka producer? kafka producer настройка")
    assert terms == ["настроить", "kafka", "producer", "настройка"]
    long_query = " ".join(f"term{i}" for i in range(30))
    assert len(_bm25_query_terms(long_query)) == 12
    assert _bm25_query_terms("и в на") == []
    assert _bm25_query_terms("db") == ["db"]


def test_doc_tokens_lowercases_filters_stop_and_short() -> None:
    text = _doc_tokens("Kafka Producer", "как настроить kafka и a b")
    assert text == "kafka producer настроить kafka"


def test_extract_keywords_unchanged() -> None:
    assert _extract_keywords("Kafka (producer|consumer)") == ["kafka", "producer", "consumer"]
    assert len(_extract_keywords(" ".join(f"word{i}" for i in range(20)))) == 10
