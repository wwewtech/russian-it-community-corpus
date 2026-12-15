"""MC supplement generator: cloze items from the train pool only."""

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ricc.taxonomy.tagger import TechnicalTagger  # noqa: E402
from scripts.build_mc_supplement import build_mc_examples  # noqa: E402


def _keyword() -> str:
    tags = TechnicalTagger()
    pool = tags.all_keywords_set
    for preferred in ("docker", "linux", "python", "sql"):
        if preferred in pool:
            return preferred
    return sorted(pool)[0]


def _dialogue(term: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "расскажи подробнее"},
            {
                "role": "assistant",
                "content": (
                    f"Мы используем {term} каждый день для деплоя сервисов на сервере. "
                    "Это сильно упрощает автоматизацию рутинных операций команды."
                ),
            },
        ]
    }


class TestBuildMcExamples(unittest.TestCase):
    def setUp(self) -> None:
        self.term = _keyword()

    def test_example_format_and_answer(self) -> None:
        examples = build_mc_examples([_dialogue(self.term)], count=5, seed=42)
        self.assertEqual(len(examples), 1)
        msgs = examples[0]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
        user = msgs[1]["content"]
        self.assertTrue(user.startswith("Вопрос: "))
        self.assertIn("Укажи только одну букву правильного ответа (A, B, C или D):", user)
        options = dict(re.findall(r"^([ABCD])\) (.+)$", user, flags=re.MULTILINE))
        self.assertEqual(sorted(options), ["A", "B", "C", "D"])
        self.assertEqual(len(set(options.values())), 4)
        letter = msgs[2]["content"]
        self.assertIn(letter, "ABCD")
        self.assertEqual(options[letter], self.term)
        masked_match = re.search(r"Текст: «(.*)»", user, flags=re.DOTALL)
        self.assertIsNotNone(masked_match)
        masked = masked_match.group(1)  # type: ignore[union-attr]
        self.assertIn("____", masked)
        self.assertNotIn(self.term, masked.lower())

    def test_deterministic_under_seed(self) -> None:
        pool = [_dialogue(self.term), _dialogue(self.term)]
        first = build_mc_examples(pool, count=5, seed=7)
        second = build_mc_examples(pool, count=5, seed=7)
        self.assertEqual(first, second)

    def test_no_tag_dialogue_yields_nothing(self) -> None:
        rows = [
            {"messages": [{"role": "assistant", "content": "просто обычное сообщение без технических терминов совсем"}]}
        ]
        self.assertEqual(build_mc_examples(rows, count=5, seed=42), [])

    def test_user_turn_terms_are_not_masked(self) -> None:
        dialogue = _dialogue(self.term)
        dialogue["messages"][1]["content"] = f"Что такое {self.term} простыми словами?"
        examples = build_mc_examples([dialogue], count=5, seed=42)
        self.assertEqual(len(examples), 1)
        user = examples[0]["messages"][1]["content"]
        self.assertIn(self.term, user)


if __name__ == "__main__":
    unittest.main()
