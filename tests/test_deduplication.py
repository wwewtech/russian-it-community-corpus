"""
Unit tests for Exact and MinHash LSH fuzzy deduplication.
"""

import unittest

from ricc.deduplication.exact_dedup import ExactDeduplicator
from ricc.deduplication.minhash_lsh import MinHashLSH
from ricc.ingestion.schema import CleanedMessage


class TestDeduplication(unittest.TestCase):
    def setUp(self):
        self.exact_dedup = ExactDeduplicator(min_len_to_dedup=10)
        self.minhash_lsh = MinHashLSH(threshold=0.70)

    def test_exact_dedup(self):
        msgs = [
            CleanedMessage(
                msg_id=1,
                chat_id=1,
                chat_name="C",
                timestamp="2026-01-01",
                unixtime=1,
                author_anon="A",
                author_id_anon="u1",
                text_clean="Привет всем разработчикам в этом чате!",
            ),
            CleanedMessage(
                msg_id=2,
                chat_id=1,
                chat_name="C",
                timestamp="2026-01-01",
                unixtime=2,
                author_anon="B",
                author_id_anon="u2",
                text_clean="Привет всем разработчикам в этом чате!",
            ),
            CleanedMessage(
                msg_id=3,
                chat_id=1,
                chat_name="C",
                timestamp="2026-01-01",
                unixtime=3,
                author_anon="C",
                author_id_anon="u3",
                text_clean="Совершенно другое сообщение по делу",
            ),
        ]
        unique, removed = self.exact_dedup.deduplicate(msgs)
        self.assertEqual(len(unique), 2)
        self.assertEqual(removed, 1)

    def test_minhash_fuzzy_dedup(self):
        t1 = "Внимание! Подписывайтесь на наш официальный канал про IT и разработку сервисов."
        t2 = "Внимание!! Подписывайтесь на наш официальный канал про IT и разработку полезных сервисов."
        t3 = "Как правильно поднять PostgreSQL в Docker контейнере с постоянным volume хранилищем?"

        is_dup1, _, _ = self.minhash_lsh.insert(1, t1)
        self.assertFalse(is_dup1)

        is_dup2, _, sim = self.minhash_lsh.insert(2, t2)
        self.assertTrue(is_dup2)
        self.assertGreaterEqual(sim, 0.70)

        is_dup3, _, _ = self.minhash_lsh.insert(3, t3)
        self.assertFalse(is_dup3)


class TestCodeOperatorSensitivity(unittest.TestCase):
    """Code differing only by an operator (== vs !=) must not deduplicate."""

    def setUp(self):
        self.exact_dedup = ExactDeduplicator(min_len_to_dedup=10)
        self.minhash_lsh = MinHashLSH(threshold=0.70)

    def _msg(self, msg_id: int, text: str, chat_id: int = 1) -> CleanedMessage:
        return CleanedMessage(
            msg_id=msg_id,
            chat_id=chat_id,
            chat_name="C",
            timestamp="2026-01-01",
            unixtime=msg_id,
            author_anon="A",
            author_id_anon=f"u{msg_id}",
            text_clean=text,
        )

    def test_exact_dedup_keeps_operator_distinct_code(self) -> None:
        eq = self._msg(1, "проверка условия ```if value == limit: return ok``` в коде")
        ne = self._msg(2, "проверка условия ```if value != limit: return ok``` в коде")
        unique, removed = self.exact_dedup.deduplicate([eq, ne])
        self.assertEqual(removed, 0)
        self.assertEqual(len(unique), 2)

    def test_minhash_signatures_differ_by_operator(self) -> None:
        sig_eq = self.minhash_lsh.compute_minhash("if value == limit then return the cached result")
        sig_ne = self.minhash_lsh.compute_minhash("if value != limit then return the cached result")
        similarity = self.minhash_lsh.jaccard_similarity(sig_eq, sig_ne)
        self.assertLess(similarity, 1.0)

    def test_exact_dedup_records_same_chat_alias_only(self) -> None:
        text = "одинаковое длинное сообщение для дедупликации номер один"
        first = self._msg(20, text, chat_id=1)
        same_chat_dup = self._msg(21, text, chat_id=1)
        other_chat_dup = self._msg(22, text, chat_id=2)
        unique, removed = self.exact_dedup.deduplicate([first, same_chat_dup, other_chat_dup])
        self.assertEqual(removed, 2)
        self.assertEqual(self.exact_dedup.removed_aliases, {(1, 21): (1, 20)})


if __name__ == "__main__":
    unittest.main()
