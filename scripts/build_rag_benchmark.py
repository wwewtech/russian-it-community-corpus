"""Build corpus-derived retrieval benchmarks: real questions and the chunks with their answers.

Two variants are built from the same corpus and the same RAG knowledge base:

* ``root`` (title-visible / prefix-visible): a benchmark item is a thread-root
  question whose direct replies (a) exist in the same thread, (b) are long
  enough to be an answer, and (c) live in a *different* RAG chunk than the
  question. The shipped KB copies a **93-char-truncated prefix** of the thread
  root into each chunk's ``title`` (titles are hard-capped at 93 chars: 232,650
  of 345,836 KB chunks are exactly 93 chars), so a retriever that indexes titles
  can match the beginning of the question almost verbatim. For the 424 root
  items the gold title is always a prefix of the normalized query (424/424), and
  the full query fits in the title for only **27/424** (the other 394 queries
  are longer than 93 chars). This set measures the shipped KB as-is, title
  included; it is NOT a clean knowledge-retrieval test.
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
    """Build located question->reply records for one question kind.

    Locations use the FULL normalized message text, not a prefix: a question
    quoted inside some other message must not be mistaken for the question
    chunk, and a reply that appears in two chunks must mark both. Each record
    therefore carries ``qchunks``/``rchunks`` (all matching chunks) next to the
    historical ``qchunk``/``rchunk`` (first match) fields.
    """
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
        qn = _norm(str(rec["q"]))
        rn = _norm(str(rec["a"]))
        qchunks = [cid for cid, nc in chunks if qn and qn in nc]
        rchunks = [cid for cid, nc in chunks if rn and rn in nc]
        rec["qchunks"] = qchunks
        rec["rchunks"] = rchunks
        rec["qchunk"] = qchunks[0] if qchunks else None
        rec["rchunk"] = rchunks[0] if rchunks else None
    return pair_records


def _item_groups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse located pairs to raw items (no ids), one per (thread, question).

    Rules:
    * ``qchunks`` = every chunk containing the full question text;
    * ``rchunks`` = every chunk containing the full text of a qualifying reply;
    * the question chunk is the first question chunk that is NOT a reply chunk;
      when the question is quoted inside every question chunk, the first question
      chunk is used and the overlapping reply chunk is excluded from gold;
    * gold = all reply chunks except the question chunk; empty gold drops the
      item (question and answer are not in separate chunks).

    Records may carry either the list fields or the legacy singular
    ``qchunk``/``rchunk`` fields (the latter is treated as a one-element list).
    """
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(int(rec["thread_id"]), str(rec["q"]))].append(rec)
    items: list[dict[str, Any]] = []
    for (thread_id, question), group in sorted(grouped.items()):
        qchunks: list[str] = []
        rchunks: list[str] = []
        for rec in group:
            for cid in rec.get("qchunks") or ([rec["qchunk"]] if rec.get("qchunk") else []):
                if str(cid) not in qchunks:
                    qchunks.append(str(cid))
            for cid in rec.get("rchunks") or ([rec["rchunk"]] if rec.get("rchunk") else []):
                if str(cid) not in rchunks:
                    rchunks.append(str(cid))
        separate = [cid for cid in qchunks if cid not in rchunks]
        if not qchunks:
            continue
        question_chunk = separate[0] if separate else qchunks[0]
        gold = sorted(cid for cid in rchunks if cid != question_chunk)
        if not gold:
            continue
        low = question.lower()
        items.append(
            {
                "thread_id": thread_id,
                "query": question,
                "gold_chunk_ids": gold,
                "question_chunk_id": question_chunk,
                "query_prefix40_in_gold_title": bool(
                    group[0].get("query_prefix40_in_gold_title", group[0].get("query_in_gold_title", False))
                ),
                "full_query_in_gold_title": bool(group[0].get("full_query_in_gold_title", False)),
                "domain": str(group[0]["domain"]),
                "technical_marker": any(marker in low for marker in TECH_MARKERS),
                "reply_chunks": len(gold),
                "reply_messages": len(group),
            }
        )
    return items


def _assign_ids(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every item a unique id and a deterministic order.

    ``ragq_<thread_id>`` when the thread contributes one item, and
    ``ragq_<thread_id>_<k>`` (1-based, in question order) when it contributes
    several; the ``_<k>`` suffix prevents collisions when one thread holds up to
    15 benchmark questions. Items are ordered by (thread_id, question text).
    """
    questions_per_thread: dict[int, int] = defaultdict(int)
    for item in items:
        questions_per_thread[int(item["thread_id"])] += 1
    seen_per_thread: dict[int, int] = defaultdict(int)
    out: list[dict[str, Any]] = []
    for item in sorted(items, key=lambda it: (int(it["thread_id"]), str(it["query"]))):
        thread_id = int(item["thread_id"])
        seen_per_thread[thread_id] += 1
        item_id = (
            f"ragq_{thread_id:06d}"
            if questions_per_thread[thread_id] == 1
            else f"ragq_{thread_id:06d}_{seen_per_thread[thread_id]:02d}"
        )
        out.append({"id": item_id, **item})
    return out


def _items_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse located pairs to one item per (thread, question) with unique ids."""
    return _assign_ids(_item_groups(records))


def build(
    messages_path: Path,
    kb_path: Path,
    *,
    followup: bool = False,
    drop_leaky: bool = True,
) -> dict[str, Any]:
    """Build one retrieval benchmark variant (root/title-visible or follow-up/non-leaky).

    Construction rules (``schema_version`` 2):

    * every thread must have at least two KB chunks;
    * a question is ``is_question=True`` with the right ``reply_to_id`` kind,
      20–400 chars and a ``?``; it must be found in full (normalized text) in at
      least one chunk, and its direct reply must be at least 100 raw chars and
      also be found in full;
    * the question chunk is the first full-text question chunk that is NOT a
      reply chunk; if every question chunk also holds a reply, the pair is not
      a separate-chunk pair and is dropped;
    * gold = every chunk holding the full text of any qualifying direct reply,
      except the question chunk; gold must be non-empty;
    * with ``drop_leaky=True`` (default) an item is dropped when the full query
      text also occurs inside a gold chunk (a reply quoting the question) or,
      for the non-leaky follow-up set, when a 40-char query prefix occurs in a
      gold title.

    The builder counts every drop reason in ``counts`` so the filtering is
    auditable rather than silent.
    """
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
    located = [rec for rec in in_multi if rec["qchunks"] and rec["rchunks"]]

    # Substantive question and reply; the question must ask something.
    selected = [
        rec for rec in located if len(str(rec["a"])) >= 100 and 20 <= len(str(rec["q"])) <= 400 and "?" in str(rec["q"])
    ]

    # Group by (thread, question) so gold and leak flags aggregate over all
    # qualifying replies of that question.
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in selected:
        grouped[(int(rec["thread_id"]), str(rec["q"]))].append(rec)

    drops = {
        "same_chunk_or_overlap": 0,
        "content_leak": 0,
        "title_leak": 0,
    }
    raw_items: list[dict[str, Any]] = []
    for (thread_id, question), group in sorted(grouped.items()):
        qchunks: list[str] = []
        rchunks: list[str] = []
        for rec in group:
            for cid in rec["qchunks"]:
                if str(cid) not in qchunks:
                    qchunks.append(str(cid))
            for cid in rec["rchunks"]:
                if str(cid) not in rchunks:
                    rchunks.append(str(cid))
        separate = [cid for cid in qchunks if cid not in rchunks]
        # Prefer a question chunk that holds no qualifying reply; when the
        # question is quoted inside a reply chunk, the first question chunk is
        # still the question chunk and the overlap is handled per reply below.
        question_chunk = separate[0] if separate else qchunks[0]
        gold = sorted(cid for cid in rchunks if cid != question_chunk)
        if not gold:
            drops["same_chunk_or_overlap"] += 1
            continue
        qn = _norm(question)
        content_by_cid = dict(thread_chunks[thread_id])
        content_leak = any(qn in content_by_cid.get(g, "") for g in gold)
        # Title visibility is measured on a 40-char prefix: the KB hard-caps
        # titles at 93 chars, so the full question usually does not fit. The
        # full-query flag is recorded separately and honestly.
        prefix40_leak = any(qn[:40] in _norm(title_by.get(g, "")) for g in gold)
        full_title = any(qn in _norm(title_by.get(g, "")) for g in gold)
        if drop_leaky and content_leak:
            drops["content_leak"] += 1
            continue
        if drop_leaky and followup and prefix40_leak:
            drops["title_leak"] += 1
            continue
        low = question.lower()
        raw_items.append(
            {
                "thread_id": thread_id,
                "query": question,
                "gold_chunk_ids": gold,
                "question_chunk_id": question_chunk,
                "query_prefix40_in_gold_title": prefix40_leak,
                "full_query_in_gold_title": full_title,
                "query_in_gold_content": content_leak,
                "domain": str(group[0]["domain"]),
                "technical_marker": any(marker in low for marker in TECH_MARKERS),
                "reply_chunks": len(gold),
                "reply_messages": len(group),
            }
        )
    items = _assign_ids(raw_items)

    criteria = {
        "question": (
            "is_question=True, reply_to_id NOT null (follow-up), length 20-400 chars, contains '?', full text present in a KB chunk"
            if followup
            else "is_question=True, reply_to_id is null (thread root), length 20-400 chars, contains '?', full text present in a KB chunk"
        ),
        "reply": (
            "direct reply to the question in the same thread, length >= 100 chars, full text present in a KB chunk"
        ),
        "chunk": (
            "question chunk = first full-text question chunk that is not a reply chunk; "
            "gold = every full-text reply chunk except the question chunk; "
            "question and gold must be disjoint (multi-chunk threads only)"
        ),
        "gold": "all RAG chunks containing the full text of at least one direct reply to the question",
        "one_item_per": "unique (thread_id, question)",
        "leaks": (
            "dropped: full query text inside a gold chunk, or (follow-up only) a 40-char query prefix "
            "inside a gold chunk title"
            if drop_leaky
            else "not filtered (leak flags recorded per item)"
        ),
        "technical_marker": "loose substring match against TECH_MARKERS; informational subset, not a curated IT exam",
    }
    selected_domains = pd.Series([str(rec["domain"]) for rec in selected]).value_counts()
    counts = {
        "question_reply_pairs": int(len(all_records)),
        "multi_chunk_pairs": int(len(in_multi)),
        "located_pairs": int(len(located)),
        "selected_pairs": int(len(selected)),
        "collapsed_duplicate_pairs": int(len(selected) - len(grouped)),
        "dropped_same_chunk_or_overlap": drops["same_chunk_or_overlap"],
        "dropped_content_leak": drops["content_leak"],
        "dropped_title_leak": drops["title_leak"],
        "items": len(items),
        "technical_items": sum(1 for item in items if item["technical_marker"]),
        "threads": len({item["thread_id"] for item in items}),
        "multi_chunk_threads_in_kb": len(multi),
        "gold_chunks_total": sum(len(item["gold_chunk_ids"]) for item in items),
        "items_with_multiple_gold_chunks": sum(1 for item in items if len(item["gold_chunk_ids"]) > 1),
        "query_prefix40_in_gold_title": sum(1 for item in items if item["query_prefix40_in_gold_title"]),
        "full_query_in_gold_title": sum(1 for item in items if item["full_query_in_gold_title"]),
        "query_in_gold_content": sum(1 for item in items if item["query_in_gold_content"]),
    }
    kind = "followup_question" if followup else "root_question"
    title_series = kb["title"].astype(str)
    title_lens = title_series.str.len()
    truncated = title_series.str.endswith("...")
    max_title = int(title_lens.max()) if len(title_series) else 0
    # The KB truncates a long thread root to 90 characters and appends "..."
    # (total width 93). Record both: 93 is the stored width, 90 is the most
    # visible characters of the question. An empty KB has no titles at all.
    content_cap = int((title_series[truncated].str.len() - 3).max()) if truncated.any() else max_title
    full_title_items = sum(1 for item in items if item["full_query_in_gold_title"])
    description = (
        "Retrieve the RAG chunk that contains the community's reply to a real follow-up question from the corpus. "
        "The question is not a thread root, so its text is not in the thread title (non-leaky set). "
        "Questions and replies are from a tech-community chat; most are conversational, so this measures "
        "retrieval of the reply chunk in production conditions, not curated IT-fact QA."
        if followup
        else "Retrieve the RAG chunk that contains the community's reply to a real thread-root question from the "
        f"corpus. The question is the thread root and the shipped KB copies a {content_cap}-char-truncated prefix "
        "of it into each chunk title, so retrievers that index titles can match the beginning of the question "
        f"nearly verbatim (prefix-visible set; the full query fits in the title for only {full_title_items} of "
        f"{len(items)} items). Questions and replies are from a tech-community chat; most are conversational, so "
        "this measures retrieval in production conditions, not curated IT-fact QA."
    )
    return {
        "schema_version": 2,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "benchmark": f"corpus_qa_reply_chunk_retrieval_{kind}",
        "kind": kind,
        # Kept for compatibility: root is "title-visible" in the coarse sense that
        # the KB copies the thread root into titles. It is really PREFIX-visible:
        # titles are hard-capped at 93 chars (90 content + "..."), so the full
        # question fits only for a minority of root items (see title_visibility).
        "title_visible": not followup,
        "title_visibility": {
            "kb_max_title_chars": max_title,
            "kb_title_content_cap_chars": content_cap,
            "kb_titles_truncated_with_ellipsis": int(truncated.sum()),
            "items_with_prefix40_in_gold_title": sum(1 for item in items if item["query_prefix40_in_gold_title"]),
            "items_with_full_query_in_gold_title": sum(1 for item in items if item["full_query_in_gold_title"]),
            "items_total": len(items),
        },
        "leak_filtered": drop_leaky,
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
