"""
Conversation Extractor for SFT, DPO, and RAG knowledge datasets.
"""

import json
import logging
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ricc.ingestion.schema import CleanedMessage, RAGChunk, SFTDialogue, SFTTurn
from ricc.lora.policy_gate import CANONICAL_HOLDOUT_TAIL
from ricc.settings import settings

logger = logging.getLogger(__name__)


def plan_holdout_thread_ids(sft_dialogues: list[SFTDialogue], holdout_tail: int = CANONICAL_HOLDOUT_TAIL) -> set[int]:
    """Thread ids of the canonical held-out tail of the quality-sorted SFT list.

    The tail definition is the existing canonical rule (last ``holdout_tail``
    dialogues of the quality-descending SFT export, the same slice the LoRA
    trainer reserves). Returns an empty set when the corpus is too small to
    reserve a tail — the split manifest records that as ``skipped_too_small``
    instead of silently pretending a holdout exists; the training policy
    gate still refuses to train in that situation.
    """
    if holdout_tail <= 0 or len(sft_dialogues) <= holdout_tail:
        return set()
    return {d.thread_id for d in sft_dialogues[-holdout_tail:]}


def exclude_holdout_threads(
    threads: dict[int, list[CleanedMessage]], holdout_thread_ids: set[int]
) -> dict[int, list[CleanedMessage]]:
    """Threads minus the held-out ones, for RAG/DPO extraction.

    The canonical holdout must be absent from every derived artifact, not
    only from SFT training rows: a holdout thread kept in the RAG index or
    DPO pairs leaks its question and answers into evaluation retrieval.
    """
    if not holdout_thread_ids:
        return threads
    return {tid: msgs for tid, msgs in threads.items() if tid not in holdout_thread_ids}


def write_split_manifest(
    path: Path,
    *,
    sft_dialogues: list[SFTDialogue],
    holdout_thread_ids: set[int],
    holdout_tail: int,
    rag_excluded_count: int,
    dpo_heuristic_excluded_count: int,
) -> dict[str, Any]:
    """Persist the split contract next to the other reports."""
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "applied" if holdout_thread_ids else "skipped_too_small",
        "holdout_tail_requested": holdout_tail,
        "holdout_thread_count": len(holdout_thread_ids),
        "holdout_dialogue_count": sum(1 for d in sft_dialogues if d.thread_id in holdout_thread_ids),
        "holdout_thread_ids": sorted(holdout_thread_ids),
        "sft_dialogue_count": len(sft_dialogues),
        "rag_chunks_excluded": rag_excluded_count,
        # Heuristic pairs are research-only (never exported as preference
        # ground truth); counted here so the exclusion is auditable.
        "dpo_heuristic_pairs_excluded": dpo_heuristic_excluded_count,
        "dpo_preference_export": "disabled_no_explicit_preference_source",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# Noise / trivial reaction phrases to filter out from high-quality SFT answers
TRIVIAL_REACTIONS = {
    "+",
    "-",
    "++",
    "+++",
    "да",
    "нет",
    "ок",
    "ладно",
    "понял",
    "спасибо",
    "спс",
    "пасиб",
    "сяб",
    "благодарю",
    "норм",
    "ага",
    "угу",
    "лол",
    "кек",
    "хаха",
    "ахах",
    "пхах",
    "хз",
    "не знаю",
    "жиза",
    "база",
    "согласен",
    "точно",
    "up",
    "ап",
    "топ",
    "класс",
    "огонь",
    "лайк",
    "рил",
    "хмм",
    "мда",
    "хм",
}

CODE_INDICATORS = [
    "def ",
    "class ",
    "import ",
    "from ",
    "return ",
    "async ",
    "await ",
    "SELECT ",
    "FROM ",
    "WHERE ",
    "docker run",
    "kubectl",
    "curl ",
    "npm ",
    "git ",
    "pip install",
    "func ",
    "package ",
    "const ",
    "let ",
    "var ",
    "```",
    "{",
    "}",
    "->",
    "=>",
    "==",
    "!=",
    "http://",
    "https://",
]

# Patterns indicating synthetic AI self-identification, chatbot boilerplate,
# or forwarded LLM outputs that should not contaminate human conversational SFT data.
AI_CONTAMINATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:как\s+)?(?:большая\s+)?языковая\s+модель\b", re.IGNORECASE),
    re.compile(r"\b(?:как\s+)?искусственный\s+интеллект\b", re.IGNORECASE),
    re.compile(
        r"\bя\s*[-—–]?\s*(?:языковая\s+модель|искусственный\s+интеллект|виртуальный\s+ассистент|бот|ии)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:as\s+an?\s+ai|as\s+a\s+language\s+model|i\s+am\s+an?\s+ai|i'm\s+a\s+language\s+model)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bнас\s*\(модели\s+[a-zA-Z0-9_-]+\)\s*тренируют", re.IGNORECASE),
    re.compile(r"\bмои\s+разработчики\s+из\s+(?:openai|anthropic|google|yandex)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:claude\s+[0-9.]+\s*(?:sonnet|opus|haiku)?|gemini\s+[0-9.]+\s*(?:pro|flash)?|chatgpt)\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
]


def is_llm_contaminated(text: str) -> bool:
    """Check whether text contains overt AI self-identification, chatbot meta-disclaimers,
    or forwarded chatbot transcripts that should not pollute human conversational data."""
    if not text:
        return False
    return any(p.search(text) for p in AI_CONTAMINATION_PATTERNS)


class ConversationExtractor:
    """
    Extracts high-quality SFT dialogues, DPO pairs, and RAG knowledge chunks from conversation threads.
    """

    def __init__(
        self,
        min_question_words: int = settings.MIN_QUESTION_WORDS,
        min_answer_words: int = settings.MIN_ANSWER_WORDS,
        min_quality_score: float = 2.0,
    ):
        self.min_question_words = min_question_words
        self.min_answer_words = min_answer_words
        self.min_quality_score = min_quality_score
        # Quarantine counters, reset per extract_sft_dialogues() call.
        self.quarantined_multiparty_chains = 0
        self.quarantined_cycle_messages = 0
        self.branched_threads = 0

    def compute_message_quality(self, msg: CleanedMessage) -> float:
        """Calculate quality score for an individual message."""
        text = msg.text_clean
        words = text.split()
        word_count = len(words)
        if word_count < 2:
            return 0.0

        # Penalize LLM contamination (forwarded bot transcripts / AI self-identification)
        if is_llm_contaminated(text):
            return 0.1

        # Check trivial reactions
        if text.lower().strip("!.?,") in TRIVIAL_REACTIONS:
            return 0.2

        score = 1.0
        # Word count bonus (up to 3 points)
        score += min(3.0, word_count / 15.0)

        # Technical keyword density bonus (moved up — code-only markers are
        # now scored via keyword density, not via a flat +2.0 boost that any
        # random "def " / "import " snippet could trigger).
        tech_words_count = 0
        text_lower = text.lower()
        for _domain, info in settings.DOMAIN_TAXONOMY.items():
            for kw in info["keywords"]:
                if kw in text_lower:
                    tech_words_count += 1
        score += min(3.0, tech_words_count * 0.6)

        # Punctuation & sentence structure bonus
        if len(re.findall(r"[.!?]", text)) >= 2:
            score += 0.5

        return round(score, 2)

    def _reply_chains(self, msgs: list[CleanedMessage]) -> tuple[list[list[CleanedMessage]], int]:
        """Split one thread into root-to-leaf reply chains.

        A thread component is a reply DAG; flattening it into one
        chronological list glued independent branches into a single fake
        dialogue. Each root-to-leaf path is a self-contained conversation.
        Threads without usable reply edges (temporal bursts) keep the
        whole list as one chain. Messages trapped in reply cycles are
        unreachable from any root and reported as leftover (quarantined).
        """
        by_id = {m.msg_id: m for m in msgs}
        children: dict[int, list[int]] = defaultdict(list)
        parent_of: dict[int, int] = {}
        for m in msgs:
            p = m.reply_to_id
            if p and p in by_id and p != m.msg_id:
                children[p].append(m.msg_id)
                parent_of[m.msg_id] = p

        if not parent_of:
            return [list(msgs)], 0

        roots = [m.msg_id for m in msgs if m.msg_id not in parent_of]
        chains: list[list[CleanedMessage]] = []
        covered: set[int] = set()
        stack: list[tuple[int, list[int]]] = [(root, [root]) for root in reversed(roots)]
        while stack:
            node, path = stack.pop()
            covered.add(node)
            kids = children.get(node, [])
            if not kids:
                chains.append([by_id[i] for i in path])
                continue
            for kid in reversed(kids):
                if kid not in path:
                    stack.append((kid, [*path, kid]))
        leftover = sum(1 for m in msgs if m.msg_id not in covered)
        return chains, leftover

    def _dialogue_from_chain(
        self, thread_id: int, chain: list[CleanedMessage], thread_msgs: list[CleanedMessage]
    ) -> SFTDialogue | None:
        """Build one SFT dialogue from a single root-to-leaf chain, or None.

        Roles come from an immutable author->role mapping (first author is
        ``user``, the other participant is ``assistant``) and are never
        flipped to force alternation: flipping relabelled a third
        participant's reply as a user query. Chains with other than two
        participants are quarantined until a speaker-aware representation
        exists. Quality/token accounting runs over the FINAL turns only —
        a trailing unanswered ``user`` turn is dropped before scoring.
        """
        authors = {m.author_id_anon for m in chain}
        if len(authors) != 2:
            if len(authors) > 2:
                self.quarantined_multiparty_chains += 1
            return None

        # Group consecutive messages from the same author.
        merged_turns: list[tuple[str, str, str, CleanedMessage]] = []  # (author_id, author_name, text, orig_msg)
        for m in chain:
            if not m.text_clean or len(m.text_clean.strip()) < 3:
                continue
            if merged_turns and merged_turns[-1][0] == m.author_id_anon:
                prev_author_id, prev_name, prev_text, orig = merged_turns[-1]
                merged_turns[-1] = (prev_author_id, prev_name, prev_text + "\n" + m.text_clean, orig)
            else:
                merged_turns.append((m.author_id_anon, m.author_anon, m.text_clean, m))

        if len(merged_turns) < 2:
            return None

        # Cap mega-threads: a dialogue with thousands of turns is a dumped
        # thread, not a valid SFT example. Keep the first settings.MAX_SFT_TURNS turns.
        if len(merged_turns) > settings.MAX_SFT_TURNS:
            merged_turns = merged_turns[: settings.MAX_SFT_TURNS]

        first_author_id = merged_turns[0][0]
        roles = {first_author_id: "user"}
        for author_id, _, _, _ in merged_turns:
            roles.setdefault(author_id, "assistant")

        # Ensure the dialogue ends with an assistant response BEFORE any
        # quality/token accounting, so a dropped turn cannot inflate scores.
        if roles[merged_turns[-1][0]] == "user":
            merged_turns.pop()
        if len(merged_turns) < 2:
            return None

        sft_turns: list[SFTTurn] = []
        total_tokens = 0
        dialogue_quality = 0.0
        for author_id, author_name, turn_text, orig_msg in merged_turns:
            total_tokens += int(len(turn_text.split()) * 1.35)
            dialogue_quality += self.compute_message_quality(orig_msg)
            sft_turns.append(
                SFTTurn(
                    role=roles[author_id],
                    author=author_name,
                    content=turn_text,
                    timestamp=orig_msg.timestamp,
                )
            )

        # Reject dialogues contaminated with AI self-identification or forwarded chatbot transcripts
        if any(is_llm_contaminated(t.content) for t in sft_turns):
            return None

        # Determine primary topic and tags across messages in this thread
        domain_counter: dict[str, int] = defaultdict(int)
        tags_collected: set[str] = set()
        for m in thread_msgs:
            domain_counter[m.domain] += 1
            tags_collected.update(m.tags)
        primary_domain = max(domain_counter.items(), key=lambda x: x[1])[0] if domain_counter else "general_tech_chat"
        avg_quality = round(dialogue_quality / len(sft_turns), 2)

        if avg_quality < self.min_quality_score and len(sft_turns) < 4:
            return None

        return SFTDialogue(
            thread_id=thread_id,
            chat_name=thread_msgs[0].chat_name,
            topic_domain=primary_domain,
            topic_tags=sorted(list(tags_collected))[:8],
            messages=sft_turns,
            quality_score=avg_quality,
            turn_count=len(sft_turns),
            total_tokens=total_tokens,
        )

    def extract_sft_dialogues(self, threads: dict[int, list[CleanedMessage]]) -> list[SFTDialogue]:
        """
        Extract multi-turn SFT dialogues from reconstructed threads.

        One dialogue per thread: for branched DAGs the highest-quality
        root-to-leaf chain represents the thread (other branches remain
        available in the RAG export), which keeps the one-dialogue-per-
        thread invariant the holdout tail slicing relies on.
        """
        self.quarantined_multiparty_chains = 0
        self.quarantined_cycle_messages = 0
        self.branched_threads = 0
        sft_dialogues: list[SFTDialogue] = []

        for thread_id, msgs in threads.items():
            if len(msgs) < 2:
                continue

            chains, leftover = self._reply_chains(msgs)
            self.quarantined_cycle_messages += leftover
            if len(chains) > 1:
                self.branched_threads += 1

            best: SFTDialogue | None = None
            for chain in chains:
                if len(chain) < 2:
                    continue
                candidate = self._dialogue_from_chain(thread_id, chain, msgs)
                if candidate is not None and (
                    best is None
                    or (candidate.quality_score, candidate.turn_count) > (best.quality_score, best.turn_count)
                ):
                    best = candidate
            if best is not None:
                sft_dialogues.append(best)

        # Sort dialogues by quality score descending
        sft_dialogues.sort(key=lambda d: (d.quality_score, d.turn_count), reverse=True)
        logger.info(
            "Extracted %d curated high-quality SFT dialogues "
            "(branched threads: %d, quarantined multiparty chains: %d, cycle-trapped messages: %d).",
            len(sft_dialogues),
            self.branched_threads,
            self.quarantined_multiparty_chains,
            self.quarantined_cycle_messages,
        )
        return sft_dialogues

    def extract_dpo_pairs(
        self, threads: dict[int, list[CleanedMessage]], *, allow_heuristic: bool = False
    ) -> list[dict[str, Any]]:
        """
        Extract preference pairs (prompt, chosen, rejected) for one root message.

        The quality heuristic (length + taxonomy-keyword score) is NOT a
        human preference: structurally it rewards long, keyword-dense
        answers regardless of correctness. Pairs from it are therefore
        disabled by default and, when explicitly requested for research
        (``allow_heuristic=True``), stamped with their provenance so no
        consumer can mistake them for preference ground truth. Only an
        explicit preference source (accepted answer, reaction/rating,
        human annotation) may re-enable production DPO export.
        """
        if not allow_heuristic:
            logger.warning(
                "DPO preference export is disabled: no explicit preference source "
                "(accepted answer / reaction / human annotation) exists in the corpus; "
                "heuristic length-keyword ranking must not be sold as preference data."
            )
            return []

        dpo_pairs: list[dict[str, Any]] = []

        for thread_id, msgs in threads.items():
            if len(msgs) < 3:
                continue

            root_msg = msgs[0]
            if len(root_msg.text_clean.split()) < self.min_question_words:
                continue

            # Only DIRECT replies to the root are candidates for its prompt;
            # answers to nested messages belong to those prompts, and taking
            # every later message paired responses with the wrong question.
            replies = [
                m
                for m in msgs[1:]
                if m.reply_to_id == root_msg.msg_id
                and m.author_id_anon != root_msg.author_id_anon
                and len(m.text_clean.strip()) > 3
            ]
            if len(replies) < 2:
                continue

            # Score each reply
            scored_replies = [(self.compute_message_quality(r), r) for r in replies]
            scored_replies.sort(key=lambda x: x[0], reverse=True)

            best_score, best_reply = scored_replies[0]
            worst_score, worst_reply = scored_replies[-1]

            # We need a significant quality margin to create a valid preference pair,
            # and NEITHER side may be contaminated by AI chatbot boilerplate.
            if (best_score - worst_score) >= 1.5 and best_score >= 3.0:
                if is_llm_contaminated(best_reply.text_clean) or is_llm_contaminated(worst_reply.text_clean):
                    continue
                dpo_pairs.append(
                    {
                        "thread_id": thread_id,
                        "prompt": root_msg.text_clean,
                        "chosen": best_reply.text_clean,
                        "rejected": worst_reply.text_clean,
                        "domain": root_msg.domain,
                        "chosen_quality": best_score,
                        "rejected_quality": worst_score,
                        "preference_source": "heuristic_quality_score",
                        "preference_is_ground_truth": False,
                    }
                )

        logger.info(f"Extracted {len(dpo_pairs)} heuristic research preference pairs (NOT ground truth).")
        return dpo_pairs

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return int(len(text.split()) * 1.35)

    def _pack_messages(
        self, lines: list[tuple[str, CleanedMessage]], max_tokens_per_chunk: int
    ) -> list[list[tuple[str, CleanedMessage]]]:
        """Greedily pack whole messages into chunks within the token budget.

        Messages are never split: a fenced code block or a long answer
        stays atomic in one chunk. A single message larger than the
        budget forms its own (oversized) chunk — visible in its
        ``token_count`` metadata — instead of being truncated.
        """
        packed: list[list[tuple[str, CleanedMessage]]] = []
        current: list[tuple[str, CleanedMessage]] = []
        current_tokens = 0
        for line, msg in lines:
            line_tokens = self._estimate_tokens(line)
            if current and current_tokens + line_tokens > max_tokens_per_chunk:
                packed.append(current)
                current = []
                current_tokens = 0
            current.append((line, msg))
            current_tokens += line_tokens
        if current:
            packed.append(current)
        return packed

    def extract_rag_chunks(
        self, threads: dict[int, list[CleanedMessage]], max_tokens_per_chunk: int = 800
    ) -> list[RAGChunk]:
        """
        Segment threads into structured RAG knowledge base chunks with rich metadata.

        Packing honours ``max_tokens_per_chunk`` at message boundaries:
        every chunk except a single oversized message stays within the
        budget. The previous implementation ignored the limit and emitted
        one chunk per thread regardless of size.
        """
        rag_chunks: list[RAGChunk] = []

        for thread_id, msgs in threads.items():
            if not msgs:
                continue

            # Determine thread metadata
            chat_name = msgs[0].chat_name
            authors = set(m.author_anon for m in msgs)
            domain_counter: dict[str, int] = defaultdict(int)
            all_tags: set[str] = set()
            for m in msgs:
                domain_counter[m.domain] += 1
                all_tags.update(m.tags)

            primary_domain = (
                max(domain_counter.items(), key=lambda x: x[1])[0] if domain_counter else "general_tech_chat"
            )

            # Generate informative title from root message
            first_clean = msgs[0].text_clean.replace("\n", " ")
            title = first_clean[:90] + ("..." if len(first_clean) > 90 else "")

            # Build content stream with author context, one entry per message
            lines: list[tuple[str, CleanedMessage]] = [
                (f"[{m.author_anon}]: {m.text_clean}", m) for m in msgs if len(m.text_clean.strip()) > 1
            ]
            if not lines:
                continue
            if self._estimate_tokens("\n".join(line for line, _ in lines)) < 15:
                continue

            packed = self._pack_messages(lines, max_tokens_per_chunk)
            multi = len(packed) > 1
            for index, chunk_lines in enumerate(packed):
                content = "\n".join(line for line, _ in chunk_lines)
                chunk_msgs = [m for _, m in chunk_lines]
                date_start = chunk_msgs[0].timestamp[:10]
                date_end = chunk_msgs[-1].timestamp[:10]
                date_range = f"{date_start} — {date_end}" if date_start != date_end else date_start
                chunk_id = f"rag_kb_{thread_id:06d}_{index:02d}" if multi else f"rag_kb_{thread_id:06d}"
                rag_chunks.append(
                    RAGChunk(
                        chunk_id=chunk_id,
                        thread_id=thread_id,
                        chat_name=chat_name,
                        title=title if title else f"Technical discussion in {chat_name}",
                        topic_domain=primary_domain,
                        topic_tags=sorted(list(all_tags))[:6],
                        content=content,
                        date_range=date_range,
                        participants_count=len(authors),
                        message_count=len(chunk_msgs),
                        token_count=self._estimate_tokens(content),
                    )
                )

        logger.info(f"Extracted {len(rag_chunks)} structured RAG knowledge base chunks.")
        return rag_chunks
