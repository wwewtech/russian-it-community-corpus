"""Build corpus-derived retrieval benchmarks: real questions and the chunks with their answers.

Two variants are built from the same corpus and the same RAG knowledge base:

* ``root`` (title-visible): a benchmark item is a thread-root question whose
  direct replies (a) exist in the same thread, (b) are long enough to be an
  answer, and (c) live in a *different* RAG chunk than the question. The
  shipped KB copies the thread root into each chunk's ``title``, so a retriever
  that indexes titles can match the question almost verbatim. This set measures
  the shipped KB as-is, title included; it is NOT a clean knowledge-retrieval
  test.
* ``followup`` (non-leaky): the question is itself a reply (``reply_to_id`` is
  not null), so its text is not the thread title. This is the honest set for
  comparing retrievers without the title shortcut.

The gold set is the set of chunks containing at least one direct reply to the
question. Questions and replies come from a tech-community chat, so most are
conversational; the benchmark measures retrieval of the actual reply chunk
among 345k chunks (production conditions), not curated IT-fact QA.

Usage:
    python scripts/build_rag_benchmark.py --kind root
    python scripts/build_rag_benchmark.py --kind followup
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

_WS_RE = re.compile(r"\s+")

# Loose marker for the technical subset. Deliberately broad, and the report
# says the subset is "questions mentioning a technical topic" rather than a
# curated IT benchmark.
TECH_MARKERS = (
    "python",
    "java",
    "javascript",
    "typescript",
    "docker",
    "nginx",
    "linux",
    "sql",
    "api",
    "postgres",
    "redis",
    "kafka",
    "git",
    "bash",
    "ssh",
    "http",
    "json",
    "сервер",
    "баг",
    "ошибк",
    "код",
    "функци",
    "скрипт",
    "алгоритм",
    "парсер",
    "приложен",
    "программ",
    "разработ",
    "тест",
    "база данных",
    "память",
    "процессор",
    "компьютер",
    "ноутбук",
    "телефон",
    "андроид",
    "ios",
    "windows",
    "браузер",
    "гпт",
    "gpt",
    "нейросет",
    "llm",
    "excel",
    "1с",
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pair_records(
    msgs: pd.DataFrame,
    thread_chunks: dict[int, list[tuple[str, str]]],
    *,
    followup: bool,
) -> list[dict[str, Any]]:
    """Build located question->reply records for one question kind."""
    if followup:
        questions = msgs[msgs["is_question"] & msgs["reply_to_id"].notna()].copy()
    else:
        questions = msgs[msgs["is_question"] & msgs["reply_to_id"].isna()].copy()
    replies = msgs[msgs["reply_to_id"].notna()][["msg_id", "reply_to_id", "thread_id", "text_clean"]]
    pairs = questions.merge(replies, left_on="msg_id", right_on="reply_to_id", suffixes=("", "_r"))
    pairs = pairs[pairs["thread_id"] == pairs["thread_id_r"]].copy()
    pairs["q"] = pairs["text_clean"].astype(str)
    pairs["a"] = pairs["text_clean_r"].astype(str)

    pair_records = cast(list[dict[str, Any]], pairs.to_dict("records"))
    for rec in pair_records:
        chunks = thread_chunks.get(int(rec["thread_id"]), [])
        qn = _norm(str(rec["q"]))[:80]
        rn = _norm(str(rec["a"]))[:80]
        rec["qchunk"] = next((cid for cid, nc in chunks if qn and qn in nc), None)
        rec["rchunk"] = next((cid for cid, nc in chunks if rn and rn in nc), None)
    return pair_records


def _items_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse located pairs to one item per (thread, question) with a gold chunk set.

    Item ids are unique: ``ragq_<thread_id>`` when the thread contributes one
    question, and ``ragq_<thread_id>_<k>`` (1-based, in question order) when it
    contributes several. The ``_<k>`` suffix is required because a thread can
    contain up to 15 distinct benchmark questions; without it ids collide and
    any downstream join on ``id`` becomes ambiguous.
    """
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(int(rec["thread_id"]), str(rec["q"]))].append(rec)
    questions_per_thread: dict[int, int] = defaultdict(int)
    for thread_id, _ in grouped:
        questions_per_thread[thread_id] += 1
    items: list[dict[str, Any]] = []
    seen_per_thread: dict[int, int] = defaultdict(int)
    for (thread_id, question), group in sorted(grouped.items()):
        gold = sorted({str(rec["rchunk"]) for rec in group if rec.get("rchunk") is not None})
        if not gold:
            continue
        question_chunk = next(
            (str(rec["qchunk"]) for rec in group if rec.get("qchunk") is not None),
            "",
        )
        seen_per_thread[thread_id] += 1
        item_id = (
            f"ragq_{thread_id:06d}"
            if questions_per_thread[thread_id] == 1
            else f"ragq_{thread_id:06d}_{seen_per_thread[thread_id]:02d}"
        )
        low = question.lower()
        items.append(
            {
                "id": item_id,
                "thread_id": thread_id,
                "query": question,
                "gold_chunk_ids": gold,
                "question_chunk_id": question_chunk,
                "query_in_gold_title": bool(group[0].get("query_in_gold_title", False)),
                "domain": str(group[0]["domain"]),
                "technical_marker": any(marker in low for marker in TECH_MARKERS),
                "reply_chunks": len(gold),
                "reply_messages": len(group),
            }
        )
    # Explicit order: by thread, then question text (the historical id order
    # was stable-sorted by the same key, so adding the id suffix must not
    # reorder items).
    items.sort(key=lambda item: (item["thread_id"], item["query"]))
    return items


def build(messages_path: Path, kb_path: Path, *, followup: bool = False) -> dict[str, Any]:
    """Build one retrieval benchmark variant (root/title-visible or follow-up/non-leaky)."""
    msgs = pd.read_parquet(
        messages_path,
        columns=["msg_id", "thread_id", "reply_to_id", "text_clean", "is_question", "domain"],
    )
    kb = pd.read_parquet(kb_path, columns=["chunk_id", "thread_id", "content", "title"])
    kb = kb.assign(ncontent=kb["content"].map(_norm))
    title_by = dict(zip(kb["chunk_id"], kb["title"].map(str), strict=True))

    thread_chunks: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for cid, tid, nc in zip(kb["chunk_id"], kb["thread_id"], kb["ncontent"], strict=True):
        thread_chunks[int(tid)].append((str(cid), str(nc)))
    multi = {tid for tid, chunks in thread_chunks.items() if len(chunks) > 1}

    all_records = _pair_records(msgs, thread_chunks, followup=followup)
    in_multi = [rec for rec in all_records if int(rec["thread_id"]) in multi]
    located = [rec for rec in in_multi if rec["qchunk"] is not None and rec["rchunk"] is not None]
    different = [rec for rec in located if rec["qchunk"] != rec["rchunk"]]

    # Substantive question and reply; the question must ask something.
    selected = [
        rec
        for rec in different
        if len(str(rec["a"])) >= 100 and 20 <= len(str(rec["q"])) <= 400 and "?" in str(rec["q"])
    ]
    # Does the retriever see the query text inside the gold chunk's title?
    for rec in selected:
        qn = _norm(str(rec["q"]))[:40]
        rec["query_in_gold_title"] = bool(qn and qn in _norm(title_by.get(str(rec["rchunk"]), "")))
    items = _items_from_records(selected)

    criteria = {
        "question": (
            "is_question=True, reply_to_id NOT null (follow-up), length 20-400 chars, contains '?'"
            if followup
            else "is_question=True, reply_to_id is null (thread root), length 20-400 chars, contains '?'"
        ),
        "reply": "direct reply to the question in the same thread, length >= 100 chars",
        "chunk": "question chunk and reply chunk must both exist and differ (multi-chunk threads only)",
        "gold": "all RAG chunks containing at least one direct reply to the question",
        "one_item_per": "unique (thread_id, question)",
        "technical_marker": "loose substring match against TECH_MARKERS; informational subset, not a curated IT exam",
    }
    selected_domains = pd.Series([str(rec["domain"]) for rec in selected]).value_counts()
    counts = {
        "question_reply_pairs": int(len(all_records)),
        "multi_chunk_pairs": int(len(in_multi)),
        "located_pairs": int(len(located)),
        "different_chunk_pairs": int(len(different)),
        "selected_pairs": int(len(selected)),
        "items": len(items),
        "technical_items": sum(1 for item in items if item["technical_marker"]),
        "threads": len({item["thread_id"] for item in items}),
        "multi_chunk_threads_in_kb": len(multi),
        "gold_chunks_total": sum(len(item["gold_chunk_ids"]) for item in items),
    }
    kind = "followup_question" if followup else "root_question"
    description = (
        "Retrieve the RAG chunk that contains the community's reply to a real follow-up question from the corpus. "
        "The question is not a thread root, so its text is not the thread title (non-leaky set). "
        "Questions and replies are from a tech-community chat; most are conversational, so this measures "
        "retrieval of the reply chunk in production conditions, not curated IT-fact QA."
        if followup
        else "Retrieve the RAG chunk that contains the community's reply to a real thread-root question from the "
        "corpus. The question is the thread root and the shipped KB copies it into the chunk title, so retrievers "
        "that index titles can match it nearly verbatim (title-visible set). Questions and replies are from a "
        "tech-community chat; most are conversational, so this measures retrieval in production conditions, not "
        "curated IT-fact QA."
    )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "benchmark": f"corpus_qa_reply_chunk_retrieval_{kind}",
        "kind": kind,
        "title_visible": not followup,
        "description": description,
        "corpus": {
            "messages_parquet": str(messages_path).replace("\\", "/"),
            "messages_sha256": _sha256(messages_path),
            "messages_rows": int(len(msgs)),
            "kb_parquet": str(kb_path).replace("\\", "/"),
            "kb_sha256": _sha256(kb_path),
            "kb_chunks": int(len(kb)),
        },
        "criteria": criteria,
        "counts": counts,
        "domain_distribution": {str(k): int(v) for k, v in selected_domains.items()},
        "items": items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--messages", type=Path, default=Path("dataset_output/parquet/full_clean_messages.parquet"))
    parser.add_argument("--kb", type=Path, default=Path("dataset_output/parquet/rag_knowledge_base.parquet"))
    parser.add_argument(
        "--kind",
        choices=("root", "followup"),
        default="root",
        help="root = thread-root questions (title-visible), followup = non-leaky follow-up questions",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or Path(f"reports/rag_retrieval_benchmark{'' if args.kind == 'root' else '_followup'}.json")

    report = build(args.messages, args.kb, followup=args.kind == "followup")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    counts = report["counts"]
    print(
        f"kind={args.kind} items={counts['items']} technical={counts['technical_items']} threads={counts['threads']} "
        f"gold_chunks={counts['gold_chunks_total']} -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
