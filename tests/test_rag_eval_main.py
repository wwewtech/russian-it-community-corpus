"""End-to-end test of ``scripts/eval_rag_retrieval.main`` on a tiny synthetic KB.

The helper-level tests cover the metric arithmetic; this test exercises the
wiring: argument parsing, benchmark/baseline pairing, sample construction,
running the real retriever, significance and the output JSON contract.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from scripts.eval_rag_retrieval import main

ROOT_Q = "Как настроить nginx reverse proxy для backend сервиса? Подскажите конфиг"
ROOT_A = "Используйте proxy_pass и proxy_set_header Host, тогда backend получит корректный заголовок. " * 3
FOLLOW_Q = "А как включить keepalive для upstream соединений в nginx? Нужен пример"
FOLLOW_A = "В блоке upstream добавьте keepalive 32 и директиву proxy_http_version 1.1. " * 3


@contextlib.contextmanager
def _isolated_stdout() -> Iterator[io.StringIO]:
    """Give ``main()`` a private buffer so pytest's capture is not disturbed.

    ``main()`` replaces ``sys.stdout`` with a ``TextIOWrapper``; letting that
    wrapper wrap pytest's capture stream would close it during garbage
    collection. A private BytesIO keeps the capture stream untouched.
    """
    buffer = io.BytesIO()
    wrapper = io.TextIOWrapper(buffer, encoding="utf-8")
    original = sys.stdout
    sys.stdout = wrapper
    try:
        yield wrapper
    finally:
        sys.stdout = original
        with contextlib.suppress(Exception):
            wrapper.detach()


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    kb = pd.DataFrame(
        [
            {
                "chunk_id": "rag_kb_000001_00",
                "thread_id": 1,
                "title": ROOT_Q,
                "content": ROOT_Q,
                "topic_domain": "devops",
            },
            {
                "chunk_id": "rag_kb_000001_01",
                "thread_id": 1,
                "title": ROOT_Q,
                "content": ROOT_A,
                "topic_domain": "devops",
            },
            {"chunk_id": "rag_kb_000002_00", "thread_id": 2, "title": "тред", "content": "тред"},
            {"chunk_id": "rag_kb_000002_01", "thread_id": 2, "title": "тред", "content": FOLLOW_Q},
            {"chunk_id": "rag_kb_000002_02", "thread_id": 2, "title": "тред", "content": FOLLOW_A},
        ]
    )
    kb_path = tmp_path / "kb.parquet"
    kb.to_parquet(kb_path, index=False)

    root_items = [
        {
            "id": "ragq_000001",
            "thread_id": 1,
            "query": ROOT_Q,
            "gold_chunk_ids": ["rag_kb_000001_01"],
            "question_chunk_id": "rag_kb_000001_00",
            "query_prefix40_in_gold_title": True,
            "full_query_in_gold_title": False,
        }
    ]
    follow_items = [
        {
            "id": "ragq_000002",
            "thread_id": 2,
            "query": FOLLOW_Q,
            "gold_chunk_ids": ["rag_kb_000002_02"],
            "question_chunk_id": "rag_kb_000002_01",
            "query_prefix40_in_gold_title": False,
            "full_query_in_gold_title": False,
        }
    ]
    root_bench = tmp_path / "root_bench.json"
    follow_bench = tmp_path / "follow_bench.json"
    root_bench.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "leak_filtered": True,
                "counts": {"items": 1},
                "title_visibility": {
                    "kb_max_title_chars": 93,
                    "kb_title_content_cap_chars": 90,
                    "kb_titles_truncated_with_ellipsis": 1,
                    "items_with_prefix40_in_gold_title": 1,
                    "items_with_full_query_in_gold_title": 0,
                    "items_total": 1,
                },
                "items": root_items,
            }
        ),
        encoding="utf-8",
    )
    follow_bench.write_text(
        json.dumps({"schema_version": 2, "leak_filtered": True, "counts": {"items": 1}, "items": follow_items}),
        encoding="utf-8",
    )
    baseline_root = tmp_path / "base_root.json"
    baseline_follow = tmp_path / "base_follow.json"
    baseline_root.write_text(
        json.dumps(
            {
                "summary": {"n": 1, "strict_recall@10": 0.0},
                "records": [
                    {
                        "id": "ragq_000001",
                        "query": ROOT_Q,
                        "gold": ["rag_kb_000001_01"],
                        "hits": ["rag_kb_000001_00"],
                        "elapsed_sec": 7.5,
                        "thread_context_hit": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    baseline_follow.write_text(
        json.dumps(
            {
                "summary": {"n": 1, "recall@10": 0.0},
                "records": [
                    {
                        "id": "ragq_000002",
                        "query": FOLLOW_Q,
                        "gold": ["rag_kb_000002_02"],
                        "hits": ["rag_kb_000002_01"],
                        "elapsed_sec": 7.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return kb_path, tmp_path


def test_eval_main_writes_the_full_report(tmp_path: Path) -> None:
    kb_path, base = _write_fixture(tmp_path)
    out = tmp_path / "eval.json"
    with _isolated_stdout():
        rc = main(
            [
                "--kb",
                str(kb_path),
                "--root-bench",
                str(base / "root_bench.json"),
                "--followup-bench",
                str(base / "follow_bench.json"),
                "--baseline-root",
                str(base / "base_root.json"),
                "--baseline-followup",
                str(base / "base_follow.json"),
                "--skip-full",
                "--skip-tfidf",
                "--out",
                str(out),
            ]
        )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema_version"] == 3
    assert report["benchmark"]["counts"]["root_items"] == 1
    assert report["benchmark"]["counts"]["followup_items"] == 1
    # The root description derives the content cap and full-title count from
    # title_visibility instead of hardcoding them.
    assert "90-char-truncated prefix" in report["benchmark"]["root"]
    assert "only 0/1 items" in report["benchmark"]["root"]

    # The real retriever must have run and produced per-item evidence for every
    # run, with all vectors the same length.
    for label, entry in report["new"].items():
        assert len(entry["hits"]) == entry["n"] == len(entry["item_ids"])
        assert len(entry["ranks"]) == len(entry["top_ids"]) == len(entry["latency_ms"]) == entry["n"]
        assert entry["item_ids"], label

    # The root run finds the reply chunk via BM25 + expansion; follow-up sample
    # is the single baseline query.
    assert report["new"]["root|hybrid|expand=0"]["n"] == 1
    assert report["new"]["followup60|hybrid|expand=0"]["item_ids"] == ["ragq_000002"]
    assert report["baseline"]["pairing"]["root"]["paired_records"] == 1
    assert report["baseline"]["pairing"]["followup60"]["paired_records"] == 1

    # Every significance key the report claims to have is present.
    for key in (
        "root_baseline_vs_new_hybrid_expand0",
        "root_baseline_vs_new_hybrid_expand1",
        "followup60_baseline_vs_new_hybrid_expand0",
        "followup60_baseline_vs_new_hybrid_expand1",
        "root_baseline_expand1_vs_new_hybrid_expand1",
        "followup60_baseline_expand1_vs_new_hybrid_expand1",
    ):
        assert key in report["significance"]

    # Adjacency control: root is always present; the full follow-up group is
    # omitted when --skip-full is used (this used to raise KeyError).
    control = report["adjacency_control"]
    assert list(control) == ["root"]
    assert control["root"]["next_chunk_is_gold"]["n"] + control["root"]["not_adjacent_control"]["n"] == 1


def test_eval_main_rejects_missing_input_files(tmp_path: Path) -> None:
    """Missing --kb/bench/baseline paths must fail clearly, not with FileNotFoundError."""
    kb_path, base = _write_fixture(tmp_path)
    out = tmp_path / "eval_missing_input.json"
    cases = [
        ("--kb", tmp_path / "no_such_kb.parquet"),
        ("--root-bench", tmp_path / "no_root.json"),
        ("--followup-bench", tmp_path / "no_follow.json"),
        ("--baseline-root", tmp_path / "no_base_root.json"),
        ("--baseline-followup", tmp_path / "no_base_follow.json"),
    ]
    for flag, missing in cases:
        argv = [
            "--kb",
            str(kb_path),
            "--root-bench",
            str(base / "root_bench.json"),
            "--followup-bench",
            str(base / "follow_bench.json"),
            "--baseline-root",
            str(base / "base_root.json"),
            "--baseline-followup",
            str(base / "base_follow.json"),
            "--skip-full",
            "--skip-tfidf",
            "--out",
            str(out),
        ]
        # Replace the argument named by `flag` with the missing path.
        idx = argv.index(flag)
        argv[idx + 1] = str(missing)
        with _isolated_stdout(), pytest.raises(SystemExit, match=f"{flag} file not found"):
            main(argv)


def test_eval_main_rejects_baseline_query_missing_from_benchmark(tmp_path: Path) -> None:
    kb_path, base = _write_fixture(tmp_path)
    baseline_follow = base / "base_follow.json"
    data = json.loads(baseline_follow.read_text(encoding="utf-8"))
    data["records"][0]["query"] = "совсем другой запрос, которого нет в бенчмарке?"
    baseline_follow.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "eval_missing.json"
    with _isolated_stdout(), pytest.raises(SystemExit, match="no saved baseline records match"):
        main(
            [
                "--kb",
                str(kb_path),
                "--root-bench",
                str(base / "root_bench.json"),
                "--followup-bench",
                str(base / "follow_bench.json"),
                "--baseline-root",
                str(base / "base_root.json"),
                "--baseline-followup",
                str(baseline_follow),
                "--skip-full",
                "--skip-tfidf",
                "--out",
                str(out),
            ]
        )
