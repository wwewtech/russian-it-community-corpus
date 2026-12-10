"""
Exact and normalized hash deduplication.
"""

import hashlib
import logging
import re
from collections.abc import Iterable, Iterator

from ricc.ingestion.schema import CleanedMessage

logger = logging.getLogger(__name__)


# Fenced or inline code spans keep their punctuation: ``==`` and ``!=``
# are different branches, not duplicates. Stripping every operator made
# semantically opposite code snippets hash-identical.
_CODE_SPAN_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


def normalize_text_for_hash(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation and collapsing whitespace.

    Code spans (fenced or inline) are normalized by whitespace only, so
    operators inside code survive and ``a == b`` does not collapse with
    ``a != b``; prose punctuation is still stripped as before.
    """
    text = text.lower()
    parts: list[str] = []
    last = 0
    for match in _CODE_SPAN_RE.finditer(text):
        parts.append(re.sub(r"[^\w\s]", "", text[last : match.start()]))
        parts.append(" ")
        parts.append(re.sub(r"\s+", " ", match.group(0)))
        parts.append(" ")
        last = match.end()
    parts.append(re.sub(r"[^\w\s]", "", text[last:]))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


class ExactDeduplicator:
    """
    Deduplicator based on MD5/SHA-256 hashes of normalized strings.

    The fingerprints are stored as raw 8-byte digests rather than 32
    character hex strings: at the corpus scale that is 8 bytes per
    message instead of ~90 (a Python str plus the hex representation), so
    the index stays small while the corpus is streamed.
    """

    def __init__(self, min_len_to_dedup: int = 15):
        self.min_len_to_dedup = min_len_to_dedup
        # digest -> (chat_id, msg_id) of the KEPT first occurrence. The
        # kept key is what a removed duplicate's replies must re-link to:
        # without an alias, deleting a parent silently orphaned its reply
        # chain (the graph builder then fell back to temporal bursts).
        self.seen_hashes: dict[bytes, tuple[int, int]] = {}
        # (chat_id, removed msg_id) -> (chat_id, kept msg_id), same chat
        # only: a reply in chat B must never be re-pointed at chat A's copy.
        self.removed_aliases: dict[tuple[int, int], tuple[int, int]] = {}

    def deduplicate(self, messages: list[CleanedMessage]) -> tuple[list[CleanedMessage], int]:
        """
        Filter out exact identical messages (e.g. repeated bot warnings, spam slogans).
        """
        counter = [0]
        unique_msgs: list[CleanedMessage] = []
        for message in self._unique_stream(messages, counter):
            unique_msgs.append(message)
        return unique_msgs, counter[0]

    def deduplicate_stream(self, messages: Iterable[CleanedMessage]) -> Iterator[CleanedMessage]:
        """Yield the unique messages, dropping exact duplicates.

        The corpus is 2.8M messages, so the list and the result must not
        be held at the same time. This generator keeps only the
        fingerprints.
        """
        counter = [0]
        yield from self._unique_stream(messages, counter)

    def _unique_stream(self, messages: Iterable[CleanedMessage], counter: list[int]) -> Iterator[CleanedMessage]:
        """The shared implementation; ``counter[0]`` receives the duplicate count."""
        for msg in messages:
            norm_text = normalize_text_for_hash(msg.text_clean)
            if len(norm_text) < self.min_len_to_dedup:
                # Keep short conversational acknowledgments
                yield msg
                continue

            # MD5 here is a non-cryptographic content fingerprint for
            # duplicate detection only (not passwords/signatures), so
            # usedforsecurity=False documents that intent for scanners.
            digest = hashlib.md5(norm_text.encode("utf-8"), usedforsecurity=False).digest()
            kept_key = self.seen_hashes.get(digest)
            if kept_key is not None:
                counter[0] += 1
                if kept_key[0] == msg.chat_id:
                    self.removed_aliases[(msg.chat_id, msg.msg_id)] = kept_key
                continue
            self.seen_hashes[digest] = (msg.chat_id, msg.msg_id)
            yield msg

        logger.info(f"Exact deduplication: filtered {counter[0]} duplicate messages.")
