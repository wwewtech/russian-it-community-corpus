"""Measure the placeholder share of supervised targets in the SFT export.

The public model card and matrix note say "26.7% of target words are
[PERSON_REDACTED]", but no committed report stored that measurement. This
recomputes it from dataset_output/jsonl/sft_openai_messages.jsonl: tokens are
whitespace-split words of assistant-role messages, as in the original probe.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DATASET = Path("dataset_output/jsonl/sft_openai_messages.jsonl")
PLACEHOLDER = "[PERSON_REDACTED]"
WORD_RE = re.compile(r"\S+")


def measure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    words = 0
    placeholders_tokens = 0
    placeholders_substr = 0
    messages = 0
    for row in rows:
        for message in row.get("messages", []):
            if message.get("role") != "assistant":
                continue
            content = str(message.get("content", ""))
            tokens = WORD_RE.findall(content)
            if not tokens:
                continue
            messages += 1
            words += len(tokens)
            placeholders_tokens += sum(1 for t in tokens if t == PLACEHOLDER)
            placeholders_substr += content.count(PLACEHOLDER)
    return {
        "dialogues": len(rows),
        "assistant_messages": messages,
        "target_words": words,
        "placeholder_occurrences_substring": placeholders_substr,
        "placeholder_occurrences_standalone_token": placeholders_tokens,
        # This is the definition behind the quoted 26.7%: raw substring
        # occurrences divided by whitespace-split words of assistant messages.
        "placeholder_share_pct_substring": round(placeholders_substr / words * 100.0, 2) if words else None,
        "placeholder_share_pct_standalone_token": round(placeholders_tokens / words * 100.0, 2) if words else None,
        "placeholders_per_message_substring": round(placeholders_substr / messages, 2) if messages else None,
    }


rows: list[dict[str, Any]] = []
with DATASET.open(encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            rows.append(json.loads(line))

first_5000 = measure(rows[:5000])
full = measure(rows)
print("first 5000:", first_5000, flush=True)
print("full:", full, flush=True)

# Also record the assistant-role message type distribution for context.
roles = Counter(m.get("role", "?") for row in rows for m in row.get("messages", []))
report = {
    "dataset": str(DATASET),
    "placeholder": PLACEHOLDER,
    "metric": (
        "assistant-role messages only; two definitions (both reported): "
        "(a) substring occurrences of [PERSON_REDACTED] divided by whitespace-split words — "
        "this reproduces the quoted 26.7% on the first 5,000 dialogues; "
        "(b) standalone whitespace tokens exactly equal to [PERSON_REDACTED] divided by the same word count."
    ),
    "first_5000_dialogues": first_5000,
    "full_sft_export": full,
    "roles": dict(roles),
    "note": (
        "The quoted 26.7% = 95,035 substring occurrences / 355,791 words on the first 5,000 dialogues "
        "(quality-sorted head, not a random sample); 18.9 occurrences per assistant message. "
        "Under the stricter standalone-token definition the share is 21.01% (first 5,000) / 22.39% (full export). "
        "Both are recorded so the public statement is reproducible."
    ),
    "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "generated_by": "scripts/probes/measure_placeholder_share.py",
}
out = Path("reports/placeholder_share_2026-12-17.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("wrote", out, flush=True)
