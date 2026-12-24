"""Strict robustness tests for the RAG retriever.

Covers the defects found by the 2026-12-24 adversarial probes:

* concurrent first searches all end up on the BM25 path (one build, no silent
  fallback to lexical);
* ``top_k``/``domain_filter`` hostile values follow the documented contract
  instead of raising, even though the docstring says ``search()`` never raises;
* unhashable/missing domain and thread cells cannot crash construction;
* cache validation compares ids in order (a permuted id list is rejected);
* cache writes are atomic (temp files are cleaned up, no orphan .tmp files);
* ``format_rag_prompt`` tolerates missing keys and non-dict contexts.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from ricc.rag import rag_pipeline as rp
from ricc.rag.rag_pipeline import LocalRAGPipeline

pytestmark = pytest.mark.skipif(rp.np is None, reason="numpy is required for the BM25 retriever")


def _rows(n: int = 12) -> list[dict[str, object]]:
    topics = ["kafka", "nginx", "postgres", "python", "docker", "redis"]
    return [
        {
            "chunk_id": f"rag_kb_{i:06d}_00",
            "thread_id": i,
            "title": f"Doc {i} about {topics[i % len(topics)]}",
            "topic_domain": topics[i % len(topics)],
            "topic_tags": [topics[i % len(topics)]],
            "content": f"{topics[i % len(topics)]} idempotent producer retries configure example number {i}",
            "date_range": "2024-01",
        }
        for i in range(n)
    ]


def _pipeline(tmp_path: Path, rows: list[dict[str, object]] | None = None, **kwargs: object) -> LocalRAGPipeline:
    tmp_path.mkdir(parents=True, exist_ok=True)
    kb = tmp_path / "kb.parquet"
    pd.DataFrame(rows if rows is not None else _rows()).to_parquet(kb, index=False)
    return LocalRAGPipeline(kb, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------- concurrency


def test_concurrent_first_searches_all_use_bm25(tmp_path: Path) -> None:
    """Eight threads calling the first search at once must all get BM25 hits."""
    kb = tmp_path / "kb.parquet"
    pd.DataFrame(_rows(600)).to_parquet(kb, index=False)
    rag = LocalRAGPipeline(kb)
    barrier = threading.Barrier(8)
    results: list[tuple[str, int]] = []
    errors: list[str] = []
    lock = threading.Lock()
    original_build = LocalRAGPipeline._build_bm25
    build_calls = {"n": 0}

    def counting_build(self: LocalRAGPipeline, *args: object, **kwargs: object) -> bool:
        with lock:
            build_calls["n"] += 1
        return original_build(self, *args, **kwargs)  # type: ignore[arg-type]

    def worker() -> None:
        barrier.wait()
        try:
            hits = rag.search("kafka idempotent producer", top_k=5)
            with lock:
                results.append((rag.retriever, len(hits)))
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    with patch.object(LocalRAGPipeline, "_build_bm25", counting_build):
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

    assert not errors, errors
    assert len(results) == 8
    assert all(retriever == "hybrid-bm25" for retriever, _ in results), results
    assert all(length == 5 for _, length in results)
    assert build_calls["n"] == 1, "the index must be built exactly once"


def test_concurrent_searches_after_failed_build_stay_consistent(tmp_path: Path) -> None:
    """A failed build is remembered; concurrent callers all fall back to lexical."""
    kb = tmp_path / "kb.parquet"
    pd.DataFrame(_rows(600)).to_parquet(kb, index=False)
    rag = LocalRAGPipeline(kb)
    barrier = threading.Barrier(4)
    results: list[tuple[str, int]] = []
    errors: list[str] = []
    lock = threading.Lock()
    calls = {"n": 0}

    def boom(self: LocalRAGPipeline, *args: object, **kwargs: object) -> bool:
        with lock:
            calls["n"] += 1
        raise RuntimeError("no index")

    def worker() -> None:
        barrier.wait()
        try:
            hits = rag.search("kafka idempotent producer", top_k=3)
            with lock:
                results.append((rag.retriever, len(hits)))
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    with patch.object(LocalRAGPipeline, "_build_bm25", boom):
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

    assert not errors, errors
    assert len(results) == 4
    assert all(retriever == "lexical" for retriever, _ in results)
    assert all(length == 3 for _, length in results)
    assert calls["n"] == 1, "the failed build must not be retried by other threads"


# ------------------------------------------------------------- hostile inputs


@pytest.mark.parametrize("bad_top_k", [None, float("nan"), float("inf"), float("-inf"), [], {}, "abc"])
def test_invalid_top_k_returns_empty(tmp_path: Path, bad_top_k: object) -> None:
    rag = _pipeline(tmp_path)
    assert rag.search("kafka idempotent producer", top_k=bad_top_k) == []  # type: ignore[arg-type]


def test_odd_numeric_top_k_is_coerced(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    # float truncates as before; string digits work; bool follows int semantics.
    assert len(rag.search("kafka idempotent producer", top_k=2.7)) == 2  # type: ignore[arg-type]
    assert len(rag.search("kafka idempotent producer", top_k="3")) == 3  # type: ignore[arg-type]
    assert len(rag.search("kafka idempotent producer", top_k=True)) == 1  # type: ignore[arg-type]
    assert rag.search("kafka idempotent producer", top_k=0) == []
    assert rag.search("kafka idempotent producer", top_k=-5) == []


@pytest.mark.parametrize(
    "bad_filter",
    [["kafka"], {"kafka"}, b"kafka", 123, 1.5, [], {}],
)
def test_non_string_domain_filter_falls_back_to_unfiltered(tmp_path: Path, bad_filter: object) -> None:
    """A filter that is not a usable domain name must not raise (unhashable)."""
    rag = _pipeline(tmp_path)
    hits = rag.search("kafka idempotent producer", top_k=3, domain_filter=bad_filter)  # type: ignore[arg-type]
    assert len(hits) == 3


def test_empty_domain_filter_is_unfiltered(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    unfiltered = rag.search("kafka idempotent producer", top_k=3)
    assert rag.search("kafka idempotent producer", top_k=3, domain_filter="") == unfiltered


def test_non_string_query_returns_empty(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    for bad in (None, 123, b"kafka", ["kafka"], {"q": "kafka"}):
        assert rag.search(bad) == []  # type: ignore[arg-type]


def test_unhashable_domain_cell_does_not_crash(tmp_path: Path) -> None:
    rows = _rows(6)
    rag = _pipeline(tmp_path, rows)
    df = rag.df_kb.copy()
    df["topic_domain"] = pd.Series(["kafka", ["bad"], {"x": 1}, "nginx", "docker", "redis"], dtype=object)
    rag.df_kb = df
    rag._prepare_lists()
    assert "kafka" in rag._domains_present and "nginx" in rag._domains_present
    hits = rag.search("idempotent producer", top_k=6, domain_filter="nginx")
    assert hits and all(hit["domain"] == "nginx" for hit in hits)


def test_unhashable_thread_cell_does_not_crash(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    df = rag.df_kb.copy()
    df["thread_id"] = pd.Series([[1, 2], 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6], dtype=object)
    rag.df_kb = df
    rag._build_thread_map()
    # thread 1: rows 1,2; thread 2: rows 3,4; row 0 (list) is skipped.
    assert rag._thread_next["rag_kb_000001_00"] == "rag_kb_000002_00"
    assert rag._thread_next["rag_kb_000003_00"] == "rag_kb_000004_00"
    assert rag.search("kafka idempotent producer", top_k=3)


# ------------------------------------------------------------------ cache order


def _build_with_cache(tmp_path: Path, rows: int = 8) -> tuple[Path, Path]:
    kb = tmp_path / "dataset_output" / "parquet" / "kb.parquet"
    kb.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows(rows)).to_parquet(kb, index=False)
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        rag = LocalRAGPipeline(kb)
        rag.search("kafka idempotent producer", top_k=2)
    cache_dir = tmp_path / "dataset_output" / "intermediate" / "rag_index"
    npz = list(cache_dir.glob("bm25_*.npz"))
    meta = list(cache_dir.glob("bm25_*.json"))
    assert len(npz) == 1 and len(meta) == 1
    return npz[0], meta[0]


def test_cache_with_permuted_ids_is_rejected(tmp_path: Path) -> None:
    """Ids must match the KB rows in order, not just as a set."""
    _, meta_path = _build_with_cache(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["ids"] = list(reversed(meta["ids"]))
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    kb = tmp_path / "dataset_output" / "parquet" / "kb.parquet"
    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2):
        rag = LocalRAGPipeline(kb)
        hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits
    assert rag.get_stats()["bm25_loaded_from_cache"] is False


def test_cache_write_leaves_no_temp_files(tmp_path: Path) -> None:
    _build_with_cache(tmp_path)
    cache_dir = tmp_path / "dataset_output" / "intermediate" / "rag_index"
    names = sorted(p.name for p in cache_dir.iterdir())
    assert names == [n for n in names if not n.endswith(".tmp") and ".tmp." not in n], names
    assert sum(1 for n in names if n.endswith(".npz")) == 1
    assert sum(1 for n in names if n.endswith(".json")) == 1


def test_cache_write_failure_cleans_temp_files(tmp_path: Path) -> None:
    kb = tmp_path / "dataset_output" / "parquet" / "kb.parquet"
    kb.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows(8)).to_parquet(kb, index=False)

    real_replace = Path.replace

    def failing_replace(self: Path, target: Path) -> Path:
        if str(self).endswith(".tmp.npz"):
            raise OSError("disk full")
        return real_replace(self, target)

    with patch.object(rp, "_CACHE_MIN_CHUNKS", 2), patch.object(Path, "replace", failing_replace):
        rag = LocalRAGPipeline(kb)
        hits = rag.search("kafka idempotent producer", top_k=2, expand=False)
    assert hits
    assert rag.get_stats()["bm25_index_built"] is True
    cache_dir = tmp_path / "dataset_output" / "intermediate" / "rag_index"
    leftovers = [p.name for p in cache_dir.iterdir() if ".tmp." in p.name] if cache_dir.exists() else []
    assert leftovers == [], leftovers


# ------------------------------------------------------------------ prompt


def test_format_rag_prompt_tolerates_missing_keys(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    prompt = rag.format_rag_prompt("q", [{"chunk_id": "x"}])
    assert "q" in prompt and "Ответ эксперта:" in prompt
    prompt_none = rag.format_rag_prompt("q", [{"title": "t", "content": None}])
    assert "None" in prompt_none or "t" in prompt_none


def test_format_rag_prompt_tolerates_non_dict_context(tmp_path: Path) -> None:
    rag = _pipeline(tmp_path)
    prompt = rag.format_rag_prompt("q", ["plain text context"])  # type: ignore[list-item]
    assert "plain text context" in prompt
