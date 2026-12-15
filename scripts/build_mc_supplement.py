"""Build a multiple-choice supplement from the SFT train pool (cloze tasks).

Why: the canonical adapter scores 0/50 on RuMMLU CS while the base model
scores 13/50 — the SFT data (Telegram chat continuations) never teaches
the "answer with a single letter" format, and the placeholder prior made
it worse (fixed separately by --placeholder-target drop). This supplement
teaches the format from the corpus itself: take an assistant sentence
containing a taxonomy keyword, mask the keyword, and ask which term was
masked (distractors are other taxonomy keywords). No test questions are
used — items are derived exclusively from the trainable pool (the
canonical holdout tail is sliced off before scanning, exactly as the
trainer slices it).

Output rows are SFT dialogues in the exporter shape:
system (canonical) + user (suite MC prompt format) + assistant (letter).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT  # noqa: E402
from ricc.taxonomy.tagger import TechnicalTagger  # noqa: E402

_MASK = "____"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TEMPLATES = (
    "Какое техническое понятие пропущено в тексте?",
    "Вставьте пропущенный технический термин.",
    "О каком техническом понятии идёт речь в тексте?",
)


def _find_tag_span(sentence_lower: str, tag: str) -> tuple[int, int] | None:
    """First whole-word occurrence of tag in the lowercased sentence."""
    start = 0
    while True:
        idx = sentence_lower.find(tag, start)
        if idx < 0:
            return None
        end = idx + len(tag)
        before_ok = idx == 0 or not (sentence_lower[idx - 1].isalnum() or sentence_lower[idx - 1] in "_-")
        after_ok = end == len(sentence_lower) or not (sentence_lower[end].isalnum() or sentence_lower[end] in "_-")
        if before_ok and after_ok:
            return idx, end
        start = idx + 1


def build_mc_examples(
    dialogues: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
    tagger: TechnicalTagger | None = None,
) -> list[dict[str, Any]]:
    """Cloze MC dialogues derived from assistant turns of ``dialogues``."""
    tagger = tagger or TechnicalTagger()
    keyword_pool = sorted(tagger.all_keywords_set)
    rng = random.Random(seed)
    order = list(range(len(dialogues)))
    rng.shuffle(order)

    examples: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()
    for idx in order:
        if len(examples) >= count:
            break
        messages = dialogues[idx].get("messages", [])
        for turn in messages:
            if turn.get("role") not in ("assistant", "gpt"):
                continue
            content = turn.get("content")
            if not isinstance(content, str) or len(content) < 40:
                continue
            tags = tagger.extract_tags(content)
            if not tags:
                continue
            example = _example_from_text(content, tags, keyword_pool, rng, seen_sentences)
            if example is not None:
                examples.append(example)
                break
    return examples


def _example_from_text(
    content: str,
    tags: list[str],
    keyword_pool: list[str],
    rng: random.Random,
    seen_sentences: set[str],
) -> dict[str, Any] | None:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(content) if s.strip()]
    # Prefer the longest sentence (<= 320 chars) that contains exactly one tagged term.
    candidates: list[tuple[str, str, tuple[int, int]]] = []
    for sentence in sentences:
        if len(sentence) > 320:
            continue
        lower = sentence.lower()
        present = [t for t in tags if _find_tag_span(lower, t) is not None]
        if len(present) != 1:
            continue
        term = present[0]
        span = _find_tag_span(lower, term)
        if span is None:  # pragma: no cover - guarded by `present`
            continue
        candidates.append((sentence, term, span))
    if not candidates:
        return None
    sentence, term, (start, end) = max(candidates, key=lambda c: len(c[0]))
    digest = hashlib.sha256(sentence.encode("utf-8")).hexdigest()
    if digest in seen_sentences:
        return None

    lower = sentence.lower()
    distractors: list[str] = []
    guard = 0
    while len(distractors) < 3 and guard < 200:
        guard += 1
        cand = rng.choice(keyword_pool)
        if cand == term or cand in distractors or cand in lower:
            continue
        distractors.append(cand)
    if len(distractors) < 3:
        return None
    seen_sentences.add(digest)

    masked = sentence[:start] + _MASK + sentence[end:]
    options = distractors + [term]
    rng.shuffle(options)
    answer_idx = options.index(term)
    letter = "ABCD"[answer_idx]
    template = rng.choice(_TEMPLATES)
    question = f"{template}\nТекст: «{masked}»"
    user_text = (
        f"Вопрос: {question}\nВарианты ответа:\n"
        + "\n".join(f"{'ABCD'[i]}) {opt}" for i, opt in enumerate(options))
        + "\nУкажи только одну букву правильного ответа (A, B, C или D):"
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": letter},
        ]
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="SFT jsonl (exporter shape)")
    parser.add_argument("--output", type=Path, required=True, help="MC supplement jsonl to write")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-tail", type=int, default=1000)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = rows[: len(rows) - args.holdout_tail] if args.holdout_tail > 0 else rows
    examples = build_mc_examples(pool, count=args.count, seed=args.seed)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in examples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(examples)} MC examples to {args.output} (pool={len(pool)}, holdout_tail={args.holdout_tail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
