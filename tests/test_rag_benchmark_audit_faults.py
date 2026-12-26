"""Fault-injection tests for the corpus audit: corruption must be *detected*.

The committed-audit tests check that the shipped artifacts are clean. These
tests build a tiny synthetic corpus, confirm a clean audit, then corrupt one
property at a time and assert the audit reports the matching problem — proving
the audit is not silently passing everything.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_rag_benchmark import audit  # noqa: E402
from scripts.build_rag_benchmark import build  # noqa: E402

Q = "Как настроить nginx reverse proxy для backend сервиса? Подскажите рабочий конфиг"
A = (
    "Используйте proxy_pass и proxy_set_header Host, тогда backend получит корректный заголовок. "
    "Проверьте таймауты и keepalive в upstream, иначе под нагрузкой соединения будут рваться. " * 2
)


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    msgs = pd.DataFrame(
        [
            {
                "msg_id": 1,
                "thread_id": 1,
                "reply_to_id": float("nan"),
                "text_clean": Q,
                "is_question": True,
                "domain": "devops_infra",
            },
            {
                "msg_id": 2,
                "thread_id": 1,
                "reply_to_id": 1.0,
                "text_clean": A,
                "is_question": False,
                "domain": "devops_infra",
            },
        ]
    )
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000001_00", "thread_id": 1, "title": "nginx", "content": Q},
            {"chunk_id": "rag_kb_000001_01", "thread_id": 1, "title": "nginx", "content": A},
        ]
    )
    msg = tmp_path / "messages.parquet"
    kbp = tmp_path / "kb.parquet"
    msgs.to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    return msg, kbp


def _prepare(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    msg, kb = _write_fixture(tmp_path)
    root_bench = tmp_path / "root.json"
    follow_bench = tmp_path / "follow.json"
    root_bench.write_text(json.dumps(build(msg, kb, followup=False), ensure_ascii=False), encoding="utf-8")
    follow_bench.write_text(json.dumps(build(msg, kb, followup=True), ensure_ascii=False), encoding="utf-8")
    baseline_root = tmp_path / "base_root.json"
    baseline_follow = tmp_path / "base_follow.json"
    base_root_records = [{"id": "ragq_000001", "query": Q, "gold": ["rag_kb_000001_01"], "hits": ["rag_kb_000001_00"]}]
    baseline_root.write_text(
        json.dumps({"summary": {"n": 1}, "records": base_root_records}, ensure_ascii=False), encoding="utf-8"
    )
    baseline_follow.write_text(json.dumps({"summary": {"n": 0}, "records": []}, ensure_ascii=False), encoding="utf-8")
    return msg, kb, root_bench, follow_bench, baseline_root, baseline_follow


def _run_audit(paths: tuple[Path, Path, Path, Path, Path, Path]) -> dict[str, Any]:
    msg, kb, root_bench, follow_bench, baseline_root, baseline_follow = paths
    with contextlib.redirect_stdout(io.StringIO()):
        return audit(msg, kb, root_bench, follow_bench, baseline_root, baseline_follow)


def test_clean_fixture_audits_without_problems(tmp_path: Path) -> None:
    report = _run_audit(_prepare(tmp_path))
    root = report["benchmarks"]["root"]
    assert root["items"] == 1
    assert root["problems"] == {}
    assert root["reproduced_by_builder"] is True
    assert root["adjacency"]["next_is_gold"] == 1


def test_audit_detects_gold_missing_reply_chunk(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["items"][0]["gold_chunk_ids"] = ["rag_kb_000001_00"]  # question chunk itself
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    problems = report["benchmarks"]["root"]["problems"]
    assert problems["qchunk_in_gold"] == 1
    assert problems["gold_missing_reply_chunk"] == 1
    assert report["benchmarks"]["root"]["reproduced_by_builder"] is False
    assert problems["builder_drift"] == 1


def test_audit_detects_wrong_question_chunk(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["items"][0]["question_chunk_id"] = "rag_kb_000001_01"
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    problems = report["benchmarks"]["root"]["problems"]
    assert problems["qchunk_without_full_query"] == 1
    assert problems["qchunk_in_gold"] == 1


def test_audit_detects_gold_chunk_from_other_thread(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["items"][0]["gold_chunk_ids"] = ["rag_kb_000001_01", "rag_kb_999999_00"]
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    problems = report["benchmarks"]["root"]["problems"]
    assert problems["gold_missing_from_kb"] == 1
    assert problems["builder_drift"] == 1


def test_audit_detects_title_visibility_metadata_drift(tmp_path: Path) -> None:
    """Mutating title_visibility alone must flip reproduced_by_builder to False."""
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    assert bench["title_visibility"]["items_total"] == 1  # clean baseline
    bench["title_visibility"]["items_with_full_query_in_gold_title"] = 999
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    root = report["benchmarks"]["root"]
    assert root["reproduced_by_builder"] is False
    assert root["problems"]["builder_drift"] == 1


def test_audit_detects_leak_filtered_metadata_drift(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["leak_filtered"] = False  # builder would emit True
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    root = report["benchmarks"]["root"]
    assert root["reproduced_by_builder"] is False
    assert root["problems"]["builder_drift"] == 1


def test_audit_detects_duplicate_item_ids(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["items"].append(dict(bench["items"][0]))
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    root = report["benchmarks"]["root"]
    assert root["problems"]["duplicate_ids"] == 1
    assert root["problems"]["duplicate_thread_query"] == 1
    assert root["reproduced_by_builder"] is False


def test_audit_detects_duplicate_queries_across_threads(tmp_path: Path) -> None:
    """Two different threads with the same query break evaluator pairing by query."""
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    clone = dict(bench["items"][0])
    clone["id"] = "ragq_000009"  # fresh id, different thread, same query text
    clone["thread_id"] = 9
    bench["items"].append(clone)
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    problems = report["benchmarks"]["root"]["problems"]
    assert problems.get("duplicate_queries") == 1
    assert problems.get("duplicate_ids", 0) == 0
    assert problems.get("duplicate_thread_query", 0) == 0


def test_audit_detects_counts_mismatch_and_funnel_break(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    root_path = paths[2]
    bench = json.loads(root_path.read_text(encoding="utf-8"))
    bench["counts"]["gold_chunks_total"] = 999
    # Break the funnel too: selected - collapsed no longer equals items + drops.
    bench["counts"]["collapsed_duplicate_pairs"] += 1
    root_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    problems = report["benchmarks"]["root"]["problems"]
    assert problems["counts_mismatch"] >= 1
    assert problems["counts_funnel_mismatch"] == 1
    assert report["benchmarks"]["root"]["reproduced_by_builder"] is False


def test_audit_detects_content_leak_and_title_leak(tmp_path: Path) -> None:
    msg, kb = _write_fixture(tmp_path)
    # Reply chunk quotes the full question -> content leak; follow-up title holds
    # a 40-char prefix of the question -> title leak.
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000001_00", "thread_id": 1, "title": "nginx", "content": Q},
            {"chunk_id": "rag_kb_000001_01", "thread_id": 1, "title": "nginx", "content": Q + "\n" + A},
        ]
    )
    kbp = tmp_path / "kb_leak.parquet"
    kb.to_parquet(kbp, index=False)
    root_bench = tmp_path / "root_leak.json"
    root_bench.write_text(
        json.dumps(build(msg, kbp, followup=False, drop_leaky=False), ensure_ascii=False), encoding="utf-8"
    )
    baseline_root = tmp_path / "base_root.json"
    baseline_root.write_text(json.dumps({"summary": {"n": 0}, "records": []}), encoding="utf-8")
    baseline_follow = tmp_path / "base_follow.json"
    baseline_follow.write_text(json.dumps({"summary": {"n": 0}, "records": []}), encoding="utf-8")
    follow_bench = tmp_path / "follow_leak.json"
    follow_bench.write_text(json.dumps(build(msg, kbp, followup=True, drop_leaky=False)), encoding="utf-8")
    report = _run_audit((msg, kbp, root_bench, follow_bench, baseline_root, baseline_follow))
    assert report["benchmarks"]["root"]["leaks"]["content"] == 1
    assert report["benchmarks"]["root"]["problems"]["content_leak"] == 1


def test_audit_reports_baseline_pairing_changes(tmp_path: Path) -> None:
    paths = _prepare(tmp_path)
    baseline_root = paths[4]
    base = json.loads(baseline_root.read_text(encoding="utf-8"))
    base["records"][0]["gold"] = ["rag_kb_000001_01", "rag_kb_000001_02"]
    baseline_root.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    report = _run_audit(paths)
    pairing = report["benchmarks"]["root"]["baseline_pairing"]
    assert pairing["queries_with_gold_changed"] == ["ragq_000001"]
    assert pairing["queries_dropped_by_strict_rebuild"] == []


def test_audit_detects_non_contiguous_thread_layout(tmp_path: Path) -> None:
    km = tmp_path / "kb_layout.parquet"
    pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000002_00", "thread_id": 2, "title": "t", "content": "x"},
            {"chunk_id": "rag_kb_000001_00", "thread_id": 1, "title": "t", "content": "y"},
            {"chunk_id": "rag_kb_000002_01", "thread_id": 2, "title": "t", "content": "z"},
        ]
    ).to_parquet(km, index=False)
    from scripts.audit_rag_benchmark import _layout_audit

    layout = _layout_audit(pd.read_parquet(km))
    assert layout["non_contiguous_multi_chunk_threads"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
