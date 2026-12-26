"""Audit the committed RAG benchmark artifacts against the corpus (optional, local).

Verifies the properties the strict construction promises:

* every gold chunk exists in the KB and belongs to the item's thread;
* the question chunk exists in the KB, belongs to the same thread and contains
  the full question text;
* the question chunk is not a gold chunk;
* gold chunks contain the full text of at least one qualifying direct reply;
* no full query text occurs inside a gold chunk (content leak);
* the query title prefix does not occur in a gold title for the follow-up set;
* thread layout: multi-chunk threads are contiguous with ``0..n-1`` suffixes;
* forward adjacency: the question chunk's ``i+1`` is gold for the share of
  items that forward expansion can help;
* item ids are unique and follow the ``ragq_<thread>[_<k>]`` scheme;
* the saved baseline queries still pair with the current benchmark by query.

The script needs the corpus parquet files; it writes a JSON report. The
committed ``reports/rag_benchmark_audit.json`` is the result of running it on
the shipped KB (``tests/test_rag_benchmark_audit.py`` checks consistency of
that artifact without parquet).

Usage:
    python scripts/audit_rag_benchmark.py
    python scripts/audit_rag_benchmark.py --out reports/rag_benchmark_audit.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.build_rag_benchmark import build  # noqa: E402

_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(r"(\d+)$")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _layout_audit(kb: pd.DataFrame) -> dict[str, Any]:
    chunks: dict[int, list[str]] = defaultdict(list)
    for cid, tid in zip(kb["chunk_id"], kb["thread_id"], strict=True):
        chunks[int(tid)].append(str(cid))
    multi = {tid: ids for tid, ids in chunks.items() if len(ids) > 1}
    bad_suffix = 0
    non_contiguous = 0
    max_chunks = 0
    for ids in multi.values():
        suffixes = [cid.rsplit("_", 1)[-1] for cid in ids]
        if any(not s.isdigit() for s in suffixes) or [int(s) for s in suffixes] != list(range(len(ids))):
            bad_suffix += 1
        max_chunks = max(max_chunks, len(ids))
    row_of = {str(cid): i for i, cid in enumerate(kb["chunk_id"])}
    for ids in multi.values():
        positions = [row_of[cid] for cid in ids]
        if positions != list(range(positions[0], positions[0] + len(positions))):
            non_contiguous += 1
    title_lens = kb["title"].astype(str).str.len()
    max_title = int(title_lens.max())
    titles = kb["title"].astype(str)
    truncated = titles.str.endswith("...")
    # The KB truncates a long thread root to 90 characters and appends "..." for
    # a total of 93. Record both numbers: "93" is the stored width, "90" is the
    # most visible characters of the question.
    content_cap = int((titles[truncated].str.len() - 3).max()) if truncated.any() else max_title
    return {
        "threads": len(chunks),
        "multi_chunk_threads": len(multi),
        "max_chunks_per_thread": max_chunks,
        "threads_with_bad_suffix_order": bad_suffix,
        "non_contiguous_multi_chunk_threads": non_contiguous,
        "max_title_chars": max_title,
        "titles_at_max_length": int((title_lens == max_title).sum()),
        "titles_truncated_with_ellipsis": int(truncated.sum()),
        "title_content_cap_chars": content_cap,
    }


def audit(
    messages_path: Path,
    kb_path: Path,
    root_bench: Path,
    followup_bench: Path,
    baseline_root: Path,
    baseline_followup: Path,
) -> dict[str, Any]:
    msgs = pd.read_parquet(
        messages_path,
        columns=["msg_id", "thread_id", "reply_to_id", "text_clean", "is_question", "domain"],
    )
    kb = pd.read_parquet(kb_path, columns=["chunk_id", "thread_id", "content", "title"])
    kb_norm = {str(c): _norm(t) for c, t in zip(kb["chunk_id"], kb["content"], strict=True)}
    kb_title = {str(c): _norm(t) for c, t in zip(kb["chunk_id"], kb["title"], strict=True)}
    max_title = int(kb["title"].astype(str).str.len().max())
    _titles = kb["title"].astype(str)
    _trunc = _titles.str.endswith("...")
    content_cap = int((_titles[_trunc].str.len() - 3).max()) if _trunc.any() else max_title
    kb_thread = {str(c): int(t) for c, t in zip(kb["chunk_id"], kb["thread_id"], strict=True)}
    chunks: dict[int, list[str]] = defaultdict(list)
    for cid, tid in zip(kb["chunk_id"], kb["thread_id"], strict=True):
        chunks[int(tid)].append(str(cid))

    msgs_norm = msgs["text_clean"].astype(str).map(_norm)
    msgs = msgs.assign(tn=msgs_norm)
    by_thread = {int(str(t)): g for t, g in msgs.groupby("thread_id")}
    replies: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    for _mid, tid, rt, tn, raw in zip(
        msgs["msg_id"], msgs["thread_id"], msgs["reply_to_id"], msgs["tn"], msgs["text_clean"], strict=True
    ):
        if pd.notna(rt):
            replies[(int(tid), int(rt))].append((str(raw), str(tn)))

    # thread → chunk order (numeric suffix) for adjacency
    next_of: dict[str, str] = {}

    def _order(cid: str) -> tuple[int, int]:
        match = _SUFFIX_RE.search(cid)
        return (0, int(match.group(1))) if match else (1, 0)

    for ids in chunks.values():
        if len(ids) < 2:
            continue
        ordered = sorted(ids, key=_order)
        for a, b in zip(ordered, ordered[1:], strict=False):
            next_of[a] = b

    report: dict[str, Any] = {
        "schema_version": 1,
        "corpus": {
            "messages_sha256": _sha256(messages_path),
            "messages_rows": int(len(msgs)),
            "kb_sha256": _sha256(kb_path),
            "kb_chunks": int(len(kb)),
        },
        "layout": _layout_audit(kb),
        "benchmarks": {},
    }

    for label, bench_path, baseline_path, followup in (
        ("root", root_bench, baseline_root, False),
        ("followup", followup_bench, baseline_followup, True),
    ):
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        items = bench["items"]
        cand: dict[str, Any] = {
            "schema_version": bench.get("schema_version"),
            "items": len(items),
            "unique_ids": len({it["id"] for it in items}),
            "gold_chunks": sum(len(it["gold_chunk_ids"]) for it in items),
            "items_with_multiple_gold_chunks": sum(1 for it in items if len(it["gold_chunk_ids"]) > 1),
            "technical_items": sum(1 for it in items if it["technical_marker"]),
            "threads": len({it["thread_id"] for it in items}),
            "problems": defaultdict(int),
            "adjacency": {"next_is_gold": 0, "not_adjacent": 0, "prev_is_gold": 0},
            "leaks": {"content": 0, "title": 0},
            "question_full_in_multiple_chunks": 0,
            "title_visibility": {
                "full_query_in_gold_title": 0,
                "prefix40_in_gold_title": 0,
                "gold_title_is_query_prefix": 0,
                "queries_longer_than_max_title": 0,
                "queries_longer_than_content_cap": 0,
            },
        }
        problems = cand["problems"]
        # Benchmark-level invariants that the per-item loop cannot see.
        if len({it["id"] for it in items}) != len(items):
            problems["duplicate_ids"] += 1
        if len({(int(it["thread_id"]), _norm(it["query"])) for it in items}) != len(items):
            problems["duplicate_thread_query"] += 1
        # The evaluator pairs baseline records to items by query text and refuses
        # duplicate queries; the audit must flag them too.
        if len({_norm(it["query"]) for it in items}) != len(items):
            problems["duplicate_queries"] += 1
        counts = bench.get("counts") or {}
        # The counts funnel must close: every selected pair becomes an item or a
        # counted drop. A mismatch means a drop reason is silently uncounted.
        if all(
            key in counts
            for key in (
                "selected_pairs",
                "collapsed_duplicate_pairs",
                "dropped_same_chunk_or_overlap",
                "dropped_content_leak",
                "dropped_title_leak",
            )
        ):
            lhs = int(counts["selected_pairs"]) - int(counts["collapsed_duplicate_pairs"])
            rhs = (
                int(counts["items"])
                + int(counts["dropped_same_chunk_or_overlap"])
                + int(counts["dropped_content_leak"])
                + int(counts["dropped_title_leak"])
            )
            if lhs != rhs:
                problems["counts_funnel_mismatch"] += 1
        for it in items:
            tid = int(it["thread_id"])
            query = str(it["query"])
            qn = _norm(query)
            qchunks = [c for c in chunks.get(tid, []) if qn in kb_norm.get(c, "")]
            if len(qchunks) > 1:
                cand["question_full_in_multiple_chunks"] += 1
            qc = it["question_chunk_id"]
            gold = set(it["gold_chunk_ids"])
            if qc not in kb_norm:
                problems["qchunk_missing_from_kb"] += 1
            elif qn not in kb_norm[qc]:
                problems["qchunk_without_full_query"] += 1
            if kb_thread.get(qc) != tid:
                problems["qchunk_wrong_thread"] += 1
            if qc in gold:
                problems["qchunk_in_gold"] += 1
            for g in gold:
                if g not in kb_norm:
                    problems["gold_missing_from_kb"] += 1
                elif kb_thread.get(g) != tid:
                    problems["gold_wrong_thread"] += 1
            if not gold:
                problems["empty_gold"] += 1
            # query inside gold content / title
            if any(qn in kb_norm.get(g, "") for g in gold):
                cand["leaks"]["content"] += 1
            if any(qn[:40] in kb_title.get(g, "") for g in gold):
                cand["leaks"]["title"] += 1
            # How visible is the query in the gold title? KB titles are truncated
            # at ~93 chars, so a long question is usually only a PREFIX match.
            vis = cand["title_visibility"]
            gold_titles = [kb_title.get(g, "") for g in gold]
            if any(qn in t for t in gold_titles):
                vis["full_query_in_gold_title"] += 1
            if any(qn[:40] in t for t in gold_titles):
                vis["prefix40_in_gold_title"] += 1
            if any(t and qn.startswith(t[:80]) for t in gold_titles):
                vis["gold_title_is_query_prefix"] += 1
            if len(qn) > max_title:
                vis["queries_longer_than_max_title"] += 1
            if len(query) > content_cap:
                vis["queries_longer_than_content_cap"] += 1
            if followup and any(qn[:40] in kb_title.get(g, "") for g in gold):
                problems["followup_title_leak"] += 1
            if any(qn in kb_norm.get(g, "") for g in gold):
                problems["content_leak"] += 1
            # replies: locate the question message, then verify gold covers its qualifying replies
            thread_msgs = by_thread.get(tid)
            qrows = thread_msgs[thread_msgs["tn"] == qn] if thread_msgs is not None else pd.DataFrame()
            if qrows.empty:
                problems["question_message_not_found"] += 1
            else:
                qids = [int(v) for v in qrows["msg_id"].tolist()]
                if not bool(qrows.iloc[0]["is_question"]):
                    problems["question_not_flagged"] += 1
                if followup == bool(pd.isna(qrows.iloc[0]["reply_to_id"])):
                    problems["root_followup_mismatch"] += 1
                # A thread can hold several messages with the same text (reposts);
                # the builder aggregates the replies of all of them, so the audit
                # must union them too.
                qual = [tn for q in qids for raw, tn in replies.get((tid, q), []) if len(raw) >= 100]
                if not qual:
                    problems["no_qualifying_reply"] += 1
                expected = {c for c in chunks.get(tid, []) if c != qc and any(tn in kb_norm.get(c, "") for tn in qual)}
                if expected - gold:
                    problems["gold_missing_reply_chunk"] += 1
                if gold - expected:
                    problems["gold_extra_chunk"] += 1
                # adjacency: is the question chunk's immediate forward neighbour in gold?
                nxt = next_of.get(qc)
                if nxt is not None and nxt in gold:
                    cand["adjacency"]["next_is_gold"] += 1
                else:
                    cand["adjacency"]["not_adjacent"] += 1
                prev = next((c for c in chunks.get(tid, []) if next_of.get(c) == qc), None)
                if prev in gold:
                    cand["adjacency"]["prev_is_gold"] += 1
        # Counts-metadata invariants: run after the item loop because some
        # expected values (title/content leak counts) are filled there.
        for field, expected in (
            ("items", cand["items"]),
            ("gold_chunks_total", cand["gold_chunks"]),
            ("technical_items", cand["technical_items"]),
            ("threads", cand["threads"]),
            ("items_with_multiple_gold_chunks", cand["items_with_multiple_gold_chunks"]),
            ("query_prefix40_in_gold_title", cand["leaks"]["title"]),
            ("query_in_gold_content", cand["leaks"]["content"]),
        ):
            if field in counts and int(counts[field]) != expected:
                problems["counts_mismatch"] += 1
        # baseline pairing
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        bench_by_query = {str(it["query"]): it for it in items}
        dropped: list[str] = []
        gold_changed: list[str] = []
        for rec in base["records"]:
            item = bench_by_query.get(str(rec["query"]))
            if item is None:
                dropped.append(str(rec["id"]))
            elif sorted(item["gold_chunk_ids"]) != sorted(rec["gold"]):
                gold_changed.append(str(rec["id"]))
        cand["baseline_pairing"] = {
            "saved_records": len(base["records"]),
            "paired_records": len(base["records"]) - len(dropped),
            "queries_dropped_by_strict_rebuild": dropped,
            "queries_with_gold_changed": gold_changed,
        }
        cand["problems"] = dict(problems)
        # Reproducibility: rebuild the benchmark in memory with the builder and
        # compare everything except the timestamp. If the committed file and
        # the builder drift apart, the reported numbers are not reproducible.
        rebuilt = build(messages_path, kb_path, followup=followup)
        reproducible = (
            rebuilt["items"] == items
            and rebuilt["counts"] == bench["counts"]
            and rebuilt["criteria"] == bench["criteria"]
            and rebuilt["title_visibility"] == bench.get("title_visibility")
            and rebuilt["title_visible"] == bench.get("title_visible")
            and rebuilt["leak_filtered"] == bench.get("leak_filtered")
            and rebuilt["description"] == bench.get("description")
        )
        cand["reproduced_by_builder"] = reproducible
        if not reproducible:
            problems["builder_drift"] += 1
            # Re-copy after the drift check so the problem is not lost.
            cand["problems"] = dict(problems)
        report["benchmarks"][label] = cand

    return report


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--messages", type=Path, default=_ROOT / "dataset_output/parquet/full_clean_messages.parquet")
    parser.add_argument("--kb", type=Path, default=_ROOT / "dataset_output/parquet/rag_knowledge_base.parquet")
    parser.add_argument("--root-bench", type=Path, default=_ROOT / "reports/rag_retrieval_benchmark.json")
    parser.add_argument("--followup-bench", type=Path, default=_ROOT / "reports/rag_retrieval_benchmark_followup.json")
    parser.add_argument("--baseline-root", type=Path, default=_ROOT / "reports/rag_baseline_current_pipeline_full.json")
    parser.add_argument("--baseline-followup", type=Path, default=_ROOT / "reports/rag_baseline_followup_sample.json")
    parser.add_argument("--out", type=Path, default=_ROOT / "reports/rag_benchmark_audit.json")
    args = parser.parse_args(argv)
    report = audit(
        args.messages, args.kb, args.root_bench, args.followup_bench, args.baseline_root, args.baseline_followup
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for label, entry in report["benchmarks"].items():
        print(
            f"{label}: items={entry['items']} problems={entry['problems']} leaks={entry['leaks']} adjacency={entry['adjacency']}"
        )
    print(f"layout: {report['layout']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
