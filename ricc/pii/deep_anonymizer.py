"""
Ultra-Deep Morphological Case-Aware PII Anonymization Engine.
Performs dynamic name extraction, Russian grammatical declension (6 cases),
regex redaction, and Natasha NER with comprehensive whitelisting.
"""

import gzip
import json
import logging
import multiprocessing as mp
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

try:
    import pymorphy3 as pymorphy

    MORPH = pymorphy.MorphAnalyzer()
    HAS_MORPH = True
except Exception:
    try:
        import pymorphy2 as pymorphy

        MORPH = pymorphy.MorphAnalyzer()
        HAS_MORPH = True
    except Exception:
        MORPH = None
        HAS_MORPH = False

import contextlib

from ricc.ingestion.schema import CleanedMessage, NormalizedMessage
from ricc.pii.lexical_name_scrubber import LexicalNameScrubber
from ricc.pii.ner_scrubber import (
    TECH_WHITELIST,
    NERPIIScrubber,
    NERScrubError,
)
from ricc.pii.regex_scrubber import RegexPIIScrubber

logger = logging.getLogger(__name__)

# Resource guard: no legitimate Telegram message approaches this size, and
# every scrub pass costs at least linearly in input length. Messages over
# the cap are quarantined (counted), never silently truncated — truncation
# would change the dialogue's meaning; quarantine keeps it visible.
MAX_MESSAGE_CHARS = 200_000

# A word token: the unit the harvested name forms are matched on.
_WORD_TOKEN_RE = re.compile(r"\w+")

# Common Russian first names for dictionary matching
# The name lexicon lives in ricc.pii.name_lexicon so that the NER and the
# lexical scrubber share one list. Re-exported here for backwards
# compatibility with existing imports.
from ricc.pii.name_lexicon import COMMON_RU_FIRST_NAMES  # noqa: E402


class DeepPIIAnonymizer:
    """
    Production-grade PII Anonymizer with dynamic author name harvesting,
    Russian case inflections, deterministic regex rules, and Natasha NER.
    """

    def __init__(self, enable_ner: bool = True, *, require_ner: bool = True) -> None:
        self.regex_scrubber = RegexPIIScrubber()
        # Lexical pass for the names the NER model cannot see: Natasha only
        # recognises capitalised names, so a name typed in lower case
        # ("друг владимир") would otherwise reach the corpus.
        self.lexical_scrubber = LexicalNameScrubber()
        # ``require_ner`` is the fail-closed switch. With it on (the default,
        # and what the production pipeline uses) an unusable NER engine aborts
        # the run instead of silently exporting regex-only text. With it off
        # the run continues, but ``ner_status`` records the degradation so
        # the release gate can refuse to publish the artifacts.
        self.require_ner = require_ner
        self.ner_status = "disabled" if not enable_ner else "unavailable"
        self.ner_failure_reason: str | None = None
        self._ner_degraded_logged = False
        self.ner_scrubber: NERPIIScrubber | None = None
        if enable_ner:
            self.ner_scrubber = NERPIIScrubber(strict=require_ner)
            self.ner_status = self.ner_scrubber.status
            self.ner_failure_reason = self.ner_scrubber.failure_reason

        # User ID and pseudonym mappings
        self.user_id_to_anon: dict[str, str] = {}
        self.raw_name_to_anon: dict[str, list[str]] = {}
        # Author key -> display pseudonym: the authoritative id-to-name map.
        # Two authors sharing a display name get different pseudonyms, and
        # each id always resolves to its own.
        self.user_id_to_anon_name: dict[str, str] = {}
        self.username_handles_map: dict[str, str] = {}

        # Set of all inflected name forms to redact in text
        self.name_forms_to_mask: set[str] = set()
        self.name_regex_patterns: list[re.Pattern[str]] = []
        # Cache of the inflected forms of a display-name word. The same
        # name occurs in thousands of messages and one pymorphy3 parse
        # costs milliseconds, so without this cache the harvest of the
        # whole corpus takes hours instead of minutes.
        self._name_forms_cache: dict[str, tuple[str, ...]] = {}

        # Database connection strings pattern (e.g. postgresql://user:pass@host:5432/db)  # pragma: allowlist secret
        self.db_url_pattern = re.compile(
            r"\b(?:postgres|postgresql|mysql|mongodb|redis|amqp)://[^\s]+\b", re.IGNORECASE
        )

        # Telegram forward / quote pattern: > [Name]: or Forwarded from Name
        self.tg_forward_pattern = re.compile(r"(?i)(?:переслано от|forwarded from)\s+([A-Za-zА-Яа-яЁё0-9_\-\s]{2,30})")

        # Statistics
        self.stats: dict[str, int] = defaultdict(int)

    def disable_ner(self, reason: str = "disabled by request") -> None:
        """Turn the NER layer off explicitly.

        The run is marked as NER-less on purpose: regex-only validation is
        not equivalent to a Zero-PII attestation, so the release gate must
        be able to see this and refuse to publish the artifacts.
        """
        self.ner_scrubber = None
        self.ner_status = "disabled"
        self.ner_failure_reason = reason
        logger.warning("NER layer disabled (%s); this run is NOT publishable", reason)

    def get_stats_summary(self) -> dict[str, Any]:
        """Summary of the anonymization counters plus the NER attestation.

        Carries the NER attestation keys as well: a release gate must be
        able to tell a genuinely NER-scrubbed corpus from a regex-only one.
        """
        summary: dict[str, Any] = dict(self.stats)
        summary["ner_status"] = self.ner_status
        summary["ner_failure_reason"] = self.ner_failure_reason
        summary["ner_quarantined_messages"] = int(self.stats.get("ner_quarantined_messages", 0))
        summary["ner_required"] = self.require_ner
        return summary

    def register_authors(self, authors: list[tuple[str, str]]) -> None:
        """
        Pre-register all known authors across the corpus to harvest and inflect their names.
        authors is a list of (raw_author_id, raw_author_name)
        """
        logger.info(f"Harvesting and inflecting names for {len(authors)} unique authors...")

        for raw_id, raw_name in authors:
            self._get_or_create_pseudonym(raw_id, raw_name)
            self._harvest_name_inflections(raw_name)

        # Compile regex patterns for harvested names
        self._recompile_name_patterns()
        logger.info(f"Generated {len(self.name_forms_to_mask):,} inflected name forms for deep redaction.")

    def _get_or_create_pseudonym(self, raw_id: str, raw_name: str) -> tuple[str, str]:
        """Get or assign persistent pseudonym.

        Two authors sharing the same display name must stay distinct: the
        name index keeps a LIST of pseudonyms per name and an author always
        resolves to the pseudonym assigned to their id, never to another
        author who happens to carry the same display name.
        """
        key = str(raw_id).strip()
        if not key or key.lower() in ("none", "unknown", "anonymous", "null"):
            key = str(raw_name).strip()

        if key not in self.user_id_to_anon:
            idx = len(self.user_id_to_anon) + 1
            anon_id = f"user_{idx:05d}"
            anon_name = f"Developer_{idx:05d}"
            self.user_id_to_anon[key] = anon_id
            self.user_id_to_anon_name[key] = anon_name
            # Same display name as an existing author is a collision, not the
            # same person: keep per-name lists so lookups stay name-only safe.
            name_key = str(raw_name).strip()
            self.raw_name_to_anon.setdefault(name_key, []).append(anon_name)
            self.stats["authors_anonymized"] += 1

        anon_id = self.user_id_to_anon[key]
        # The id's own pseudonym always wins; the name index is only a
        # fallback for authors never registered (e.g. forward headers).
        own_name = self.user_id_to_anon_name.get(key)
        if own_name is not None:
            anon_name = own_name
        else:
            name_anons = self.raw_name_to_anon.get(str(raw_name).strip()) or []
            anon_name = name_anons[0] if name_anons else f"Developer_{len(self.user_id_to_anon):05d}"
        return anon_id, anon_name

    def _harvest_name_inflections(self, raw_name: str) -> None:
        """Extract first/last names from display name and generate all 6 Russian grammatical cases.

        The forms of a word are cached, so a name that occurs in thousands
        of messages is parsed only once.
        """
        if not raw_name:
            return

        # Clean display name from emojis and special chars
        clean_name = re.sub(r"[^\w\sа-яёА-ЯЁa-zA-Z]", " ", raw_name).strip()
        words = clean_name.split()

        for w in words:
            forms = self._name_forms_of(w)
            if forms:
                self.name_forms_to_mask.update(forms)

    def _name_forms_of(self, word: str) -> tuple[str, ...]:
        """The maskable forms of one display-name word, computed once."""
        cached = self._name_forms_cache.get(word)
        if cached is not None:
            return cached

        forms: list[str] = []
        w_lower = word.lower()
        # A known first name or a capitalised word. Harvesting runs only on
        # confirmed author display names, so a capitalised Latin token
        # ("John Smith") is a name token too — restricting harvesting to
        # Cyrillic left transliterated/Latin display names unmasked.
        is_name = w_lower in COMMON_RU_FIRST_NAMES or (
            len(word) >= 3 and word[0].isupper() and (any("\u0400" <= c <= "\u04ff" for c in word) or word.isascii())
        )
        if (
            len(w_lower) >= 3
            and w_lower not in TECH_WHITELIST
            and w_lower not in ("chat", "channel", "admin", "bot")
            and is_name
        ):
            forms.append(w_lower)

            if HAS_MORPH and MORPH is not None and any("\u0400" <= c <= "\u04ff" for c in w_lower):
                try:
                    # Collect forms from every plausible parse, not only the
                    # first: an ambiguous surname's other parses carry case
                    # forms the first parse never generates.
                    for p in MORPH.parse(w_lower)[:8]:
                        # Generate all case forms: nomn, gent, datv, accs, ablt, loct
                        for case in ("nomn", "gent", "datv", "accs", "ablt", "loct"):
                            inflected = p.inflect({case})
                            if inflected and inflected.word not in TECH_WHITELIST and len(inflected.word) >= 3:
                                forms.append(inflected.word.lower())
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug("pymorphy inflection probe skipped for %r: %s", w_lower, exc)
            elif any("\u0400" <= c <= "\u04ff" for c in w_lower):
                # Without morphology only the base form is masked; inflected
                # spellings of the same name can survive. Record it in the
                # run stats so the degradation is visible, not silent.
                self.stats["morphology_unavailable_name_words"] += 1

        result = tuple(forms)
        self._name_forms_cache[word] = result
        return result

    def _mask_name_forms(self, text: str) -> str:
        """Mask every harvested name form that occurs in the text as a whole word.

        The harvested forms are single words, so they are matched on the word
        tokens of the message: one pass with a set lookup instead of one scan
        per compiled pattern. The corpus harvests 112k forms, which compile to
        1124 patterns; scanning them over every message cost 28 ms per message
        - more than 22 hours for the whole corpus - while the token pass costs
        microseconds and masks exactly the same words.
        """
        if not self.name_forms_to_mask or not text:
            return text

        def _sub_name(m: re.Match[str]) -> str:
            token = m.group(0)
            if "_" in token:
                # A handle or a hashtag carries the name in one of its parts
                # ("#александр_опрышко"). The parts that are a known name
                # are masked, the rest of the handle survives.
                parts = []
                for part in token.split("_"):
                    lowered = part.lower()
                    if part and lowered not in TECH_WHITELIST and lowered in self.name_forms_to_mask:
                        self.stats["morph_names"] += 1
                        parts.append("[PERSON_REDACTED]")
                    else:
                        parts.append(part)
                return "_".join(parts)
            lowered = token.lower()
            if lowered in TECH_WHITELIST or lowered not in self.name_forms_to_mask:
                return token
            self.stats["morph_names"] += 1
            return "[PERSON_REDACTED]"

        return _WORD_TOKEN_RE.sub(_sub_name, text)

    def _recompile_name_patterns(self) -> None:
        """Compile regex patterns from harvested inflected names."""
        # Sort by length descending so longer compound names are matched first
        sorted_names = sorted(list(self.name_forms_to_mask), key=lambda x: len(x), reverse=True)
        if not sorted_names:
            return

        # Split into batches of 100 names per regex for performance
        self.name_regex_patterns = []
        batch_size = 100
        for i in range(0, len(sorted_names), batch_size):
            batch = sorted_names[i : i + batch_size]
            escaped = [re.escape(n) for n in batch]
            pat_str = r"(?i)(?<!\w)(" + "|".join(escaped) + r")(?!\w)"
            with contextlib.suppress(Exception):
                self.name_regex_patterns.append(re.compile(pat_str))

    def scrub_text(self, text: str) -> str:
        """
        Execute full deep multi-pass PII scrubbing on text.
        """
        if not text:
            return ""

        # Pass 1: Database connection strings with passwords
        def _sub_db(m: re.Match[str]) -> str:
            self.stats["db_urls"] += 1
            return "[DATABASE_URL_REDACTED]"

        text = self.db_url_pattern.sub(_sub_db, text)

        # Pass 2: Forwarded headers.
        # Use the captured name (m.group(1)) to register a stable pseudonym,
        # so the same forward header always maps to the same `Developer_XXXXX`
        # instead of a static `[PERSON_REDACTED]` token. This matches the
        # author pseudonymization done by `_get_or_create_pseudonym` and
        # preserves cross-message identity within the same chat.
        def _sub_fwd(m: re.Match[str]) -> str:
            captured = m.group(1).strip()
            self.stats["forward_headers"] += 1
            if captured:
                _anon_id, anon_name = self._get_or_create_pseudonym(captured, captured)
                return f"Forwarded from {anon_name}"
            return "Forwarded from [PERSON_REDACTED]"

        text = self.tg_forward_pattern.sub(_sub_fwd, text)

        # Pass 3: Deterministic RegEx (Phones, Emails, Crypto, API Keys, IPs, Invites)
        text, reg_stats = self.regex_scrubber.scrub(text, self.username_handles_map)
        for k, v in reg_stats.items():
            self.stats[k] += v

        # Pass 4: Morphological Name Scrubber (all inflected case forms of known participants)
        text = self._mask_name_forms(text)

        # Pass 5: Natasha Neural NER (PER & LOC)
        if self.ner_scrubber is not None:
            if self.ner_scrubber.status == "active":
                # A per-message NER failure raises NERScrubError: the text
                # still holds the entities this pass must mask, so it must
                # not be exported as if it had been scrubbed.
                text, ner_stats = self.ner_scrubber.scrub(text)
                self.stats["ner_per"] += ner_stats.get("ner_per", 0)
                self.stats["ner_loc"] += ner_stats.get("ner_loc", 0)
            elif not self._ner_degraded_logged:
                self._ner_degraded_logged = True
                logger.error(
                    "NER layer is %s (%s); this run is NOT publishable",
                    self.ner_status,
                    self.ner_failure_reason or "no reason recorded",
                )

        # Pass 5b: Lexical personal names. The NER model only recognises
        # capitalised names, so lower-case names are invisible to it.
        text, lex_stats = self.lexical_scrubber.scrub(text)
        self.stats["lex_names"] += lex_stats.get("lex_names", 0)

        # Pass 6: Collapse repetitive redact tokens & clean formatting
        text = re.sub(r"(\[PERSON_REDACTED\]\s*){2,}", "[PERSON_REDACTED] ", text)
        text = re.sub(r"(\[PHONE_REDACTED\]\s*){2,}", "[PHONE_REDACTED] ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def anonymize_message(self, msg: NormalizedMessage) -> CleanedMessage | None:
        """Process a single NormalizedMessage into CleanedMessage.

        Returns ``None`` when the message had to be quarantined because NER
        failed on it (or it exceeds the resource-guard size cap). In
        fail-closed mode the NER error propagates instead and the whole
        export is blocked.
        """
        if len(msg.text_raw) > MAX_MESSAGE_CHARS:
            self.stats["oversized_quarantined_messages"] += 1
            return None
        anon_id, anon_name = self._get_or_create_pseudonym(msg.author_id_raw, msg.author_raw)
        try:
            clean_text = self.scrub_text(msg.text_raw)
        except NERScrubError:
            if self.require_ner:
                raise
            self.stats["ner_quarantined_messages"] += 1
            logger.error("NER failed on a message; quarantined instead of exported unscreened")
            return None

        self.stats["messages_processed"] += 1
        is_q = "?" in clean_text
        tok_approx = int(len(clean_text.split()) * 1.35)

        return CleanedMessage(
            msg_id=msg.msg_id,
            chat_id=msg.chat_id,
            chat_name=msg.chat_name,
            timestamp=msg.timestamp.isoformat(),
            unixtime=msg.unixtime,
            author_anon=anon_name,
            author_id_anon=anon_id,
            text_clean=clean_text,
            reply_to_id=msg.reply_to_id,
            domain="general_tech_chat",
            tags=[],
            sentiment_score=0,
            token_count_approx=tok_approx,
            is_question=is_q,
            thread_id=None,
        )

    def process_all(self, messages: list[NormalizedMessage]) -> list[CleanedMessage]:
        """
        Process all messages in full: pre-registers all author names, inflects them, and scrubs text.
        """
        logger.info(f"Executing deep multi-pass PII scrubbing across {len(messages):,} messages...")
        return list(self.process_stream(iter(messages), messages))

    def process_stream(
        self,
        messages: Iterable[NormalizedMessage],
        all_messages: Iterable[NormalizedMessage] | None = None,
    ) -> Iterator[CleanedMessage]:
        """Scrub a stream of messages without materialising it.

        The corpus is 2.8M messages, so holding the input list and the
        output list at the same time costs several gigabytes. This method
        takes an ITERABLE and yields the cleaned messages one by one.

        The name harvesting needs to see every author BEFORE any text is
        scrubbed — the inflected forms of a name are only known once the
        name has been seen. So the author pass runs first, and only the
        AUTHOR identities are kept (a few thousand), never the messages.

        ``all_messages`` is for the case where the caller can supply the
        corpus twice (a list, or a re-iterable source): the author pass
        reads it and the scrubbing pass streams ``messages``. When it is
        omitted, the author pass reads ``messages`` itself — which
        consumes a one-shot generator, so in that case the caller must
        pass a re-iterable source (a list) for ``messages``.
        """
        # Step 1: pre-register every author, so the inflected forms of a
        # name are known before any text is scrubbed.
        author_source = all_messages if all_messages is not None else messages
        self._register_authors_and_forwards(author_source)

        # Step 2: scrub, yielding as we go. Quarantined messages (NER
        # failure in quarantine mode) are skipped, never yielded unscreened.
        for message in messages:
            cleaned = self.anonymize_message(message)
            if cleaned is None:
                continue
            yield cleaned

    def _register_authors_and_forwards(self, source: Iterable[NormalizedMessage]) -> None:
        """Pre-register authors AND names captured by forwarded headers.

        Forward-header pseudonyms are otherwise created lazily during
        scrubbing (``_sub_fwd``), which makes their numbering depend on
        scrub order. Registering them here — in first-appearance order,
        after all authors, exactly as the sequential scrub would create
        them — keeps numbering identical while making the scrub phase
        itself read-only w.r.t. the pseudonym maps (parallel-safe).
        Oversized messages are skipped: they are quarantined before
        scrubbing, so they never created forward pseudonyms either.
        """
        author_pairs: list[tuple[str, str]] = []
        forward_names: list[str] = []
        seen_forwards: set[str] = set()
        for message in source:
            author_pairs.append((message.author_id_raw, message.author_raw))
            if len(message.text_raw) > MAX_MESSAGE_CHARS:
                continue
            for match in self.tg_forward_pattern.finditer(message.text_raw):
                captured = match.group(1).strip()
                if captured and captured not in seen_forwards:
                    seen_forwards.add(captured)
                    forward_names.append(captured)
        self.register_authors(author_pairs)
        for name in forward_names:
            self._get_or_create_pseudonym(name, name)

    def _worker_state(self) -> dict[str, Any]:
        """Serializable snapshot of the scrub-phase state for workers."""
        return {
            "enable_ner": self.ner_scrubber is not None,
            "require_ner": self.require_ner,
            "user_id_to_anon": dict(self.user_id_to_anon),
            "user_id_to_anon_name": dict(self.user_id_to_anon_name),
            "raw_name_to_anon": {k: list(v) for k, v in self.raw_name_to_anon.items()},
            "username_handles_map": dict(self.username_handles_map),
            "name_forms": sorted(self.name_forms_to_mask),
        }

    def process_all_parallel(
        self, messages: list[NormalizedMessage], *, workers: int = 8, consume: bool = False
    ) -> list[CleanedMessage]:
        """Scrub a materialised corpus across worker processes, in order.

        Author/forward registration runs in this process first (the
        deterministic part); the per-message scrub then runs in parallel
        workers holding read-only copies of the pseudonym maps and
        compiled name patterns. Output order and pseudonym numbering are
        identical to :meth:`process_stream`; per-chunk stats are summed
        back into ``self.stats``. Fail-closed NER semantics are preserved:
        a worker NER failure raises out of the pool instead of yielding
        unscreened text.

        With ``consume=True`` the caller surrenders the input list: each
        chunk is deleted from the front as soon as it is written to disk,
        so the peak is one corpus (raw remainder + growing output), not
        two. The list is empty on return. Only the parallel path drains;
        the sequential fallback leaves the list intact.
        """
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self._register_authors_and_forwards(iter(messages))
        if workers == 1 or len(messages) < 1000:
            cleaned_seq: list[CleanedMessage] = []
            for message in messages:
                cleaned_one = self.anonymize_message(message)
                if cleaned_one is not None:
                    cleaned_seq.append(cleaned_one)
            return cleaned_seq

        # Chunk exchange goes through temp files, never through pool pipes:
        # at corpus scale the registration snapshot (hundreds of thousands
        # of name forms) plus MB-sized chunk payloads deadlock a Windows
        # spawn pool (every process at 0 CPU, observed 2026-12-11). Workers
        # read the state file themselves in the initializer and return only
        # (index, stats, count); results travel as .jsonl.gz files.
        chunk_count = workers * 16
        base, extra = divmod(len(messages), chunk_count)
        cleaned: list[CleanedMessage] = []
        with tempfile.TemporaryDirectory(prefix="pii_scrub_") as tmp:
            root = Path(tmp)
            state_path = root / "state.json"
            state_path.write_text(json.dumps(self._worker_state()), encoding="utf-8")
            jobs: list[tuple[int, str, str]] = []
            start = 0
            for i in range(chunk_count):
                stop = start + base + (1 if i < extra else 0)
                if stop > start:
                    chunk_path = root / f"chunk_{i:04d}.jsonl.gz"
                    _dump_jsonl_gz((m.model_dump(mode="json") for m in messages[start:stop]), chunk_path)
                    jobs.append((i, str(chunk_path), str(root / f"result_{i:04d}.jsonl.gz")))
                    if consume:
                        del messages[:stop]
                        start = 0
                        continue
                start = stop
            with mp.Pool(
                processes=workers,
                initializer=_init_scrub_worker,
                initargs=(str(state_path),),
            ) as pool:
                for _index, chunk_stats, _count in pool.imap_unordered(_scrub_chunk_file, jobs):
                    for key, value in chunk_stats.items():
                        self.stats[key] += value
            for _i, _chunk_path, result_path in jobs:
                cleaned.extend(CleanedMessage.model_validate(record) for record in _load_jsonl_gz(Path(result_path)))
        return cleaned


def _dump_jsonl_gz(records: Iterable[Mapping[str, Any]], path: Path) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


_WORKER_ANONYMIZER: DeepPIIAnonymizer | None = None


def _init_scrub_worker(state_path: str) -> None:
    """Pool initializer: build a scrubber from the registration snapshot file."""
    global _WORKER_ANONYMIZER
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    anonymizer = DeepPIIAnonymizer(enable_ner=bool(state["enable_ner"]), require_ner=bool(state["require_ner"]))
    anonymizer.user_id_to_anon = dict(state["user_id_to_anon"])
    anonymizer.user_id_to_anon_name = dict(state["user_id_to_anon_name"])
    anonymizer.raw_name_to_anon = {k: list(v) for k, v in state["raw_name_to_anon"].items()}
    anonymizer.username_handles_map = dict(state["username_handles_map"])
    anonymizer.name_forms_to_mask = set(state["name_forms"])
    anonymizer._recompile_name_patterns()
    _WORKER_ANONYMIZER = anonymizer


def _scrub_chunk_file(job: tuple[int, str, str]) -> tuple[int, dict[str, int], int]:
    """Scrub one chunk file into its result file; returns (index, stats, count)."""
    index, chunk_path, result_path = job
    anonymizer = _WORKER_ANONYMIZER
    if anonymizer is None:
        raise RuntimeError("scrub worker used before _init_scrub_worker")
    messages = [NormalizedMessage.model_validate(r) for r in _load_jsonl_gz(Path(chunk_path))]
    # Return the per-chunk DELTA: a worker processes several chunks, so its
    # stats are cumulative across chunks and summing raw snapshots would
    # double-count earlier chunks.
    before = dict(anonymizer.stats)
    cleaned = [r for r in (anonymizer.anonymize_message(m) for m in messages) if r is not None]
    _dump_jsonl_gz((r.model_dump(mode="json") for r in cleaned), Path(result_path))
    # Include zero-valued keys first seen in this chunk (detector counters
    # merged with += 0), so merged stats match the sequential key set exactly.
    delta = {
        key: int(value) - int(before.get(key, 0))
        for key, value in anonymizer.stats.items()
        if key not in before or int(value) != int(before.get(key, 0))
    }
    return index, delta, len(cleaned)
