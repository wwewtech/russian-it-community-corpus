"""Tests for the corpus-derived RAG benchmark builder and evaluation helpers.

The builder is exercised end-to-end on a tiny synthetic message/KB fixture, so
the tests run in a clean CI checkout without the real corpus. They cover the
pairing rules (root vs follow-up, different chunks, substantive question and
reply), the unique-id scheme, the title-leak flag, and the evaluation helpers
(forward-neighbour map, expansion, sampling).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.build_rag_benchmark import _items_from_records, _pair_records, build
from scripts.eval_rag_retrieval import (
    _expand_ids,
    _forward_next_map,
    _sample_followup_thousand,
)

ROOT_Q = "Как настроить nginx reverse proxy для backend сервиса? Подскажите конфиг"
ROOT_A = "Используйте proxy_pass и proxy_set_header Host, тогда backend получит корректный заголовок. " * 3
FOLLOW_Q = "А как включить keepalive для upstream соединений в nginx? Нужен пример"
FOLLOW_A = "В блоке upstream добавьте keepalive 32 и директиву proxy_http_version 1.1. " * 3
FOLLOW_Q2 = "И ещё вопрос про worker_processes: как выбрать значение? Что посоветуете"
FOLLOW_A2 = "Обычно ставят auto, чтобы nginx сам подобрал число воркеров по ядрам. " * 3


def _messages() -> pd.DataFrame:
    rows = [
        # thread 1: root question + one reply (root/title-visible set)
        {
            "msg_id": 10,
            "thread_id": 1,
            "reply_to_id": float("nan"),
            "text_clean": ROOT_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 11,
            "thread_id": 1,
            "reply_to_id": 10.0,
            "text_clean": ROOT_A,
            "is_question": False,
            "domain": "devops_infra",
        },
        # thread 2: two follow-up questions, each with its own reply
        {
            "msg_id": 20,
            "thread_id": 2,
            "reply_to_id": float("nan"),
            "text_clean": "Тред про nginx",
            "is_question": False,
            "domain": "devops_infra",
        },
        {
            "msg_id": 21,
            "thread_id": 2,
            "reply_to_id": 20.0,
            "text_clean": FOLLOW_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 22,
            "thread_id": 2,
            "reply_to_id": 21.0,
            "text_clean": FOLLOW_A,
            "is_question": False,
            "domain": "devops_infra",
        },
        {
            "msg_id": 23,
            "thread_id": 2,
            "reply_to_id": 22.0,
            "text_clean": FOLLOW_Q2,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 24,
            "thread_id": 2,
            "reply_to_id": 23.0,
            "text_clean": FOLLOW_A2,
            "is_question": False,
            "domain": "devops_infra",
        },
        # thread 3: single-chunk thread -> must be ignored
        {
            "msg_id": 30,
            "thread_id": 3,
            "reply_to_id": float("nan"),
            "text_clean": ROOT_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 31,
            "thread_id": 3,
            "reply_to_id": 30.0,
            "text_clean": ROOT_A,
            "is_question": False,
            "domain": "devops_infra",
        },
        # thread 4: question and reply are in the same chunk (chunk 01 holds both)
        {
            "msg_id": 40,
            "thread_id": 4,
            "reply_to_id": float("nan"),
            "text_clean": ROOT_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 41,
            "thread_id": 4,
            "reply_to_id": 40.0,
            "text_clean": ROOT_A,
            "is_question": False,
            "domain": "devops_infra",
        },
        # thread 5: short reply (<100 chars) and question without '?' -> ignored
        {
            "msg_id": 50,
            "thread_id": 5,
            "reply_to_id": float("nan"),
            "text_clean": "Короткий вопрос?",
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 51,
            "thread_id": 5,
            "reply_to_id": 50.0,
            "text_clean": "Да.",
            "is_question": False,
            "domain": "devops_infra",
        },
    ]
    return pd.DataFrame(rows)


def _kb() -> pd.DataFrame:
    root_title = ROOT_Q
    rows = [
        # thread 1: question chunk 00, reply chunk 01
        {"chunk_id": "rag_kb_000001_00", "thread_id": 1, "title": root_title, "content": ROOT_Q},
        {"chunk_id": "rag_kb_000001_01", "thread_id": 1, "title": root_title, "content": ROOT_A},
        # thread 2: chunk 00 = thread root, chunk 01 = two questions, chunk 02 = both replies
        {"chunk_id": "rag_kb_000002_00", "thread_id": 2, "title": "Тред про nginx", "content": "Тред про nginx"},
        {
            "chunk_id": "rag_kb_000002_01",
            "thread_id": 2,
            "title": "Тред про nginx",
            "content": FOLLOW_Q + "\n" + FOLLOW_Q2,
        },
        {
            "chunk_id": "rag_kb_000002_02",
            "thread_id": 2,
            "title": "Тред про nginx",
            "content": FOLLOW_A + "\n" + FOLLOW_A2,
        },
        # thread 3: single chunk
        {"chunk_id": "rag_kb_000003_00", "thread_id": 3, "title": root_title, "content": ROOT_Q + "\n" + ROOT_A},
        # thread 4: question and reply are in the same chunk (chunk 01 holds both)
        {"chunk_id": "rag_kb_000004_00", "thread_id": 4, "title": "Тред 4", "content": "Другое сообщение треда"},
        {"chunk_id": "rag_kb_000004_01", "thread_id": 4, "title": "Тред 4", "content": ROOT_Q + "\n" + ROOT_A},
        # thread 5: short content
        {"chunk_id": "rag_kb_000005_00", "thread_id": 5, "title": "Короткий вопрос?", "content": "Короткий вопрос?"},
        {"chunk_id": "rag_kb_000005_01", "thread_id": 5, "title": "Короткий вопрос?", "content": "Да."},
    ]
    return pd.DataFrame(rows)


def _write(tmp_path: Path) -> tuple[Path, Path]:
    msg = tmp_path / "full_clean_messages.parquet"
    kb = tmp_path / "rag_knowledge_base.parquet"
    _messages().to_parquet(msg, index=False)
    _kb().to_parquet(kb, index=False)
    return msg, kb


def test_root_benchmark_selects_only_different_chunk_pairs(tmp_path: Path) -> None:
    msg, kb = _write(tmp_path)
    report = build(msg, kb, followup=False)
    items = report["items"]
    # Only thread 1 qualifies: threads 3, 4 and 5 fail the chunk/length rules.
    assert [it["thread_id"] for it in items] == [1]
    item = items[0]
    assert item["id"] == "ragq_000001"
    assert item["question_chunk_id"] == "rag_kb_000001_00"
    assert item["gold_chunk_ids"] == ["rag_kb_000001_01"]
    assert item["query"] == ROOT_Q
    assert item["query_prefix40_in_gold_title"] is True
    assert item["full_query_in_gold_title"] is True
    assert item["technical_marker"] is True
    assert item["reply_chunks"] == 1
    assert report["title_visible"] is True
    assert report["title_visibility"]["kb_max_title_chars"] > 0
    assert report["title_visibility"]["items_with_prefix40_in_gold_title"] == 1
    assert report["counts"]["items"] == 1
    assert report["counts"]["gold_chunks_total"] == 1


def test_title_visibility_counts_are_internally_consistent(tmp_path: Path) -> None:
    """full-query-in-title can never exceed prefix40-in-title; both are counted."""
    msg, kb = _write(tmp_path)
    for followup in (False, True):
        report = build(msg, kb, followup=followup)
        counts = report["counts"]
        vis = report["title_visibility"]
        assert vis["items_total"] == counts["items"]
        assert vis["items_with_prefix40_in_gold_title"] == counts["query_prefix40_in_gold_title"]
        assert vis["items_with_full_query_in_gold_title"] == counts["full_query_in_gold_title"]
        assert vis["items_with_full_query_in_gold_title"] <= vis["items_with_prefix40_in_gold_title"]
        assert vis["items_with_prefix40_in_gold_title"] <= counts["items"]
        assert 20 <= vis["kb_max_title_chars"] <= 200
        assert 10 <= vis["kb_title_content_cap_chars"] <= vis["kb_max_title_chars"]
        # The root description must quote the derived numbers, not stale literals.
        if not followup:
            description = report["description"]
            assert f"{vis['kb_title_content_cap_chars']}-char-truncated prefix" in description
            assert f"only {vis['items_with_full_query_in_gold_title']} of {vis['items_total']} items" in description
        # A full-query match implies a 40-char prefix match.
        for item in report["items"]:
            if item["full_query_in_gold_title"]:
                assert item["query_prefix40_in_gold_title"]


def test_empty_corpus_builds_an_empty_benchmark_without_crashing(tmp_path: Path) -> None:
    """Empty inputs must yield a well-formed empty report, not a ValueError."""
    msg = tmp_path / "empty_messages.parquet"
    kb = tmp_path / "empty_kb.parquet"
    pd.DataFrame(columns=["msg_id", "thread_id", "reply_to_id", "text_clean", "is_question", "domain"]).to_parquet(
        msg, index=False
    )
    pd.DataFrame(columns=["chunk_id", "thread_id", "content", "title", "topic_domain"]).to_parquet(kb, index=False)
    for followup in (False, True):
        report = build(msg, kb, followup=followup)
        assert report["items"] == []
        assert report["counts"]["items"] == 0
        assert report["counts"]["selected_pairs"] == 0
        assert report["title_visibility"] == {
            "kb_max_title_chars": 0,
            "kb_title_content_cap_chars": 0,
            "kb_titles_truncated_with_ellipsis": 0,
            "items_with_prefix40_in_gold_title": 0,
            "items_with_full_query_in_gold_title": 0,
            "items_total": 0,
        }


def test_followup_benchmark_gets_unique_ids_and_no_title_leak(tmp_path: Path) -> None:
    msg, kb = _write(tmp_path)
    report = build(msg, kb, followup=True)
    items = report["items"]
    # Thread 2 contributes two follow-up questions; both share one gold chunk.
    assert [it["thread_id"] for it in items] == [2, 2]
    assert [it["id"] for it in items] == ["ragq_000002_01", "ragq_000002_02"]
    assert len({it["id"] for it in items}) == 2
    assert all(it["gold_chunk_ids"] == ["rag_kb_000002_02"] for it in items)
    assert all(it["query_prefix40_in_gold_title"] is False for it in items)
    assert all(it["full_query_in_gold_title"] is False for it in items)
    assert report["title_visible"] is False
    assert report["title_visibility"]["items_with_prefix40_in_gold_title"] == 0
    assert report["counts"]["items"] == 2


def test_single_question_thread_keeps_plain_id(tmp_path: Path) -> None:
    msg, kb = _write(tmp_path)
    # Make thread 2 contribute only one follow-up question by dropping the second.
    msgs = _messages()
    msgs = msgs[~msgs["msg_id"].isin([23, 24])]
    msgs.to_parquet(msg, index=False)
    report = build(msg, kb, followup=True)
    assert [it["id"] for it in report["items"]] == ["ragq_000002"]


def test_items_from_records_dedupes_and_sorts(tmp_path: Path) -> None:
    records = [
        {
            "thread_id": 7,
            "q": "вопрос один?",
            "rchunk": "rag_kb_000007_01",
            "qchunk": "rag_kb_000007_00",
            "domain": "backend",
        },
        {
            "thread_id": 7,
            "q": "вопрос один?",
            "rchunk": "rag_kb_000007_02",
            "qchunk": "rag_kb_000007_00",
            "domain": "backend",
        },
        {
            "thread_id": 7,
            "q": "вопрос два?",
            "rchunk": "rag_kb_000007_01",
            "qchunk": "rag_kb_000007_00",
            "domain": "backend",
        },
    ]
    items = _items_from_records(records)
    # Items are ordered by (thread_id, question text): "вопрос два?" sorts first.
    assert [it["id"] for it in items] == ["ragq_000007_01", "ragq_000007_02"]
    assert [it["query"] for it in items] == ["вопрос два?", "вопрос один?"]
    assert items[1]["gold_chunk_ids"] == ["rag_kb_000007_01", "rag_kb_000007_02"]
    assert items[0]["gold_chunk_ids"] == ["rag_kb_000007_01"]
    assert items[1]["reply_chunks"] == 2 and items[1]["reply_messages"] == 2
    # No title flags on a record without them -> False, never missing.
    assert items[0]["query_prefix40_in_gold_title"] is False
    assert items[0]["full_query_in_gold_title"] is False


def test_pair_records_only_matches_within_same_thread() -> None:
    msgs = _messages()
    kb = _kb()
    thread_chunks: dict[int, list[tuple[str, str]]] = {}
    from scripts.build_rag_benchmark import _norm

    for cid, tid, content in zip(kb["chunk_id"], kb["thread_id"], kb["content"], strict=True):
        thread_chunks.setdefault(int(tid), []).append((str(cid), _norm(str(content))))
    records = _pair_records(msgs, thread_chunks, followup=False)
    # Only root questions (reply_to_id null) are paired; the reply must be in
    # the same thread. msg 40 (root) pairs with msg 41; msg 41's chunk is the
    # same as the question's chunk -> the builder later drops it.
    assert {rec["thread_id"] for rec in records} == {1, 3, 4, 5}
    for rec in records:
        assert rec["qchunk"] is not None and rec["rchunk"] is not None


# ------------------------------------------------------------ strict construction


def _strict_messages(rows: list[dict[str, object]] | None = None) -> pd.DataFrame:
    base = [
        {
            "msg_id": 1,
            "thread_id": 11,
            "reply_to_id": float("nan"),
            "text_clean": ROOT_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 2,
            "thread_id": 11,
            "reply_to_id": 1.0,
            "text_clean": ROOT_A,
            "is_question": False,
            "domain": "devops_infra",
        },
        {
            "msg_id": 3,
            "thread_id": 12,
            "reply_to_id": float("nan"),
            "text_clean": "Тред про keepalive",
            "is_question": False,
            "domain": "devops_infra",
        },
        {
            "msg_id": 4,
            "thread_id": 12,
            "reply_to_id": 3.0,
            "text_clean": FOLLOW_Q,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 5,
            "thread_id": 12,
            "reply_to_id": 4.0,
            "text_clean": FOLLOW_A,
            "is_question": False,
            "domain": "devops_infra",
        },
    ]
    return pd.DataFrame(base + (rows or []))


def test_strict_location_uses_full_text_not_80_char_prefix(tmp_path: Path) -> None:
    """A chunk that only quotes the first 80 chars must not be the question chunk."""
    long_q = ROOT_Q + " " + "дополнительное уточнение про конфигурацию upstream и таймауты " * 2
    # Thread 11: chunk _00 quotes only the first 80 chars; chunk _01 holds the
    # full question; chunk _02 holds the reply.
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000011_00", "thread_id": 11, "title": "t", "content": long_q[:80] + " (цитата)"},
            {"chunk_id": "rag_kb_000011_01", "thread_id": 11, "title": "t", "content": long_q},
            {"chunk_id": "rag_kb_000011_02", "thread_id": 11, "title": "t", "content": ROOT_A},
        ]
    )
    msgs = _strict_messages()
    msgs.loc[msgs["msg_id"] == 1, "text_clean"] = long_q
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    msgs.to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    report = build(msg, kbp, followup=False, drop_leaky=False)
    item = next(it for it in report["items"] if it["thread_id"] == 11)
    assert item["question_chunk_id"] == "rag_kb_000011_01", "prefix-only chunk must not be chosen"
    assert item["gold_chunk_ids"] == ["rag_kb_000011_02"]


def test_strict_reply_in_two_chunks_marks_both_as_gold(tmp_path: Path) -> None:
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000011_00", "thread_id": 11, "title": "t", "content": ROOT_Q},
            {"chunk_id": "rag_kb_000011_01", "thread_id": 11, "title": "t", "content": ROOT_A},
            # The same reply text appears again in a later chunk (repost).
            {"chunk_id": "rag_kb_000011_02", "thread_id": 11, "title": "t", "content": ROOT_A + " " + FOLLOW_A},
        ]
    )
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    _strict_messages().to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    report = build(msg, kbp, followup=False, drop_leaky=False)
    item = next(it for it in report["items"] if it["thread_id"] == 11)
    assert item["gold_chunk_ids"] == ["rag_kb_000011_01", "rag_kb_000011_02"]
    assert item["reply_chunks"] == 2


def test_strict_question_chunk_prefers_non_reply_chunk(tmp_path: Path) -> None:
    """Question quoted in a reply chunk: the non-reply question chunk wins."""
    kb = pd.DataFrame(
        [
            # Chunk 00 quotes the question (it is also a reply chunk); chunk 01 is the question.
            {"chunk_id": "rag_kb_000011_00", "thread_id": 11, "title": "t", "content": ROOT_A + "\n" + ROOT_Q},
            {"chunk_id": "rag_kb_000011_01", "thread_id": 11, "title": "t", "content": ROOT_Q},
        ]
    )
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    _strict_messages().to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    report = build(msg, kbp, followup=False, drop_leaky=False)
    item = next(it for it in report["items"] if it["thread_id"] == 11)
    assert item["question_chunk_id"] == "rag_kb_000011_01"
    assert item["gold_chunk_ids"] == ["rag_kb_000011_00"]


def test_strict_drops_question_and_reply_in_same_chunk(tmp_path: Path) -> None:
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000011_00", "thread_id": 11, "title": "t", "content": "другое"},
            {"chunk_id": "rag_kb_000011_01", "thread_id": 11, "title": "t", "content": ROOT_Q + "\n" + ROOT_A},
        ]
    )
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    _strict_messages().to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    report = build(msg, kbp, followup=False, drop_leaky=False)
    assert not [it for it in report["items"] if it["thread_id"] == 11]
    assert report["counts"]["dropped_same_chunk_or_overlap"] >= 1


def test_strict_drops_content_leak_and_followup_title_leak(tmp_path: Path) -> None:
    # Root thread 11: the reply quotes the full question, and is the only gold
    # chunk -> content leak. Follow-up thread 12: the reply chunk title contains
    # the 40-char question prefix -> title leak.
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000011_00", "thread_id": 11, "title": "t", "content": ROOT_Q},
            {"chunk_id": "rag_kb_000011_01", "thread_id": 11, "title": "t", "content": ROOT_Q + "\n" + ROOT_A},
            {"chunk_id": "rag_kb_000012_00", "thread_id": 12, "title": "t", "content": "Тред про keepalive"},
            {"chunk_id": "rag_kb_000012_01", "thread_id": 12, "title": "t", "content": FOLLOW_Q},
            {"chunk_id": "rag_kb_000012_02", "thread_id": 12, "title": FOLLOW_Q[:60], "content": FOLLOW_A},
        ]
    )
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    _strict_messages().to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    root = build(msg, kbp, followup=False, drop_leaky=True)
    assert not [it for it in root["items"] if it["thread_id"] == 11]
    assert root["counts"]["dropped_content_leak"] == 1
    follow = build(msg, kbp, followup=True, drop_leaky=True)
    assert not [it for it in follow["items"] if it["thread_id"] == 12]
    assert follow["counts"]["dropped_title_leak"] == 1
    assert follow["counts"]["query_prefix40_in_gold_title"] == 0
    # Without the filter the flags are recorded, not dropped.
    unfiltered = build(msg, kbp, followup=True, drop_leaky=False)
    item = next(it for it in unfiltered["items"] if it["thread_id"] == 12)
    assert item["query_prefix40_in_gold_title"] is True
    assert unfiltered["leak_filtered"] is False


def test_strict_same_query_twice_merges_gold(tmp_path: Path) -> None:
    """Two identical question messages in one thread collapse to one item."""
    rows = [
        {
            "msg_id": 6,
            "thread_id": 12,
            "reply_to_id": 5.0,
            "text_clean": FOLLOW_Q2,
            "is_question": True,
            "domain": "devops_infra",
        },
        {
            "msg_id": 7,
            "thread_id": 12,
            "reply_to_id": 6.0,
            "text_clean": FOLLOW_A2,
            "is_question": False,
            "domain": "devops_infra",
        },
        {
            "msg_id": 8,
            "thread_id": 12,
            "reply_to_id": 6.0,
            "text_clean": "Дополнительный ответ на тот же вопрос. " * 4,
            "is_question": False,
            "domain": "devops_infra",
        },
    ]
    kb = pd.DataFrame(
        [
            {"chunk_id": "rag_kb_000012_00", "thread_id": 12, "title": "t", "content": "Тред про keepalive"},
            {"chunk_id": "rag_kb_000012_01", "thread_id": 12, "title": "t", "content": FOLLOW_Q + "\n" + FOLLOW_Q2},
            {"chunk_id": "rag_kb_000012_02", "thread_id": 12, "title": "t", "content": FOLLOW_A + "\n" + FOLLOW_A2},
            {
                "chunk_id": "rag_kb_000012_03",
                "thread_id": 12,
                "title": "t",
                "content": "Дополнительный ответ на тот же вопрос. " * 4,
            },
        ]
    )
    msg = tmp_path / "m.parquet"
    kbp = tmp_path / "k.parquet"
    _strict_messages(rows).to_parquet(msg, index=False)
    kb.to_parquet(kbp, index=False)
    report = build(msg, kbp, followup=True, drop_leaky=True)
    items = [it for it in report["items"] if it["thread_id"] == 12]
    assert len(items) == 2
    # 3 qualifying (question, reply) pairs collapse into 2 items: two replies to
    # FOLLOW_Q2 merge into one gold set.
    q2 = next(it for it in items if it["query"] == FOLLOW_Q2)
    assert q2["gold_chunk_ids"] == ["rag_kb_000012_02", "rag_kb_000012_03"]
    assert q2["reply_chunks"] == 2
    assert report["counts"]["collapsed_duplicate_pairs"] == 1


# ------------------------------------------------------------------ eval helpers


def test_forward_next_map_orders_by_numeric_suffix() -> None:
    ids = ["a_00", "a_01", "a_02", "b_00", "c_10", "c_2", "d_00"]
    threads = [1, 1, 1, 2, 3, 3, 4]
    nxt = _forward_next_map(ids, threads)
    assert nxt == {"a_00": "a_01", "a_01": "a_02", "c_2": "c_10"}


def test_expand_ids_interleaves_forward_only() -> None:
    ids = ["a_00", "b_00", "c_00"]
    nxt = {"a_00": "a_01", "b_00": "b_01", "c_00": "c_01"}
    assert _expand_ids(ids, 4, nxt) == ["a_00", "a_01", "b_00", "b_01"]
    assert _expand_ids(ids, 2, nxt) == ["a_00", "a_01"]
    # No backward step: the neighbour of a_01 is not mapped.
    assert _expand_ids(["a_01"], 3, nxt) == ["a_01"]
    assert _expand_ids([], 5, nxt) == []


def test_followup_samples_are_deterministic_and_bounded() -> None:
    items = [{"id": f"q{i}", "thread_id": i, "query": f"q{i}", "gold_chunk_ids": [f"g{i}"]} for i in range(1500)]
    thousand = _sample_followup_thousand(items)
    assert len(thousand) == 1000 and len({it["id"] for it in thousand}) == 1000
    assert [it["id"] for it in thousand] == [it["id"] for it in _sample_followup_thousand(items)]
    # Small sets are bounded by their size.
    assert len(_sample_followup_thousand(items[:250])) == 250
    # The 60-item follow-up sample is the set of queries the saved baseline was
    # measured on (not a positional slice of the rebuilt benchmark), so its
    # membership is pinned by the committed baseline artifact in
    # tests/test_rag_benchmark.py.
