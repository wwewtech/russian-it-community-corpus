"""Tests for the lexical personal name detector and the NER name gate.

The NER model recognises entities by capitalisation, so names typed in
lower case are invisible to it; and its PER tagger fires on product
names in a technical corpus. These tests pin both behaviours down:

* the lexical pass masks a name that sits in a name-shaped context and
  leaves ordinary words that merely look like names alone;
* the NER pass only masks an entity that actually contains a personal
  name, so enabling NER cannot erase the technical vocabulary.
"""

import unittest

from ricc.pii.deep_anonymizer import DeepPIIAnonymizer
from ricc.pii.lexical_name_scrubber import LexicalNameScrubber
from ricc.pii.ner_scrubber import NERPIIScrubber


class _FakeSpan:
    def __init__(self, start: int, stop: int, text: str, type: str) -> None:
        self.start = start
        self.stop = stop
        self.text = text
        self.type = type


def _fake_doc_cls(spans: list[_FakeSpan]):
    class _FakeDoc:
        def __init__(self, text: str) -> None:
            self.text = text
            self.spans = spans

        def segment(self, segmenter) -> None:
            pass

        def tag_ner(self, tagger) -> None:
            pass

    return _FakeDoc


class TestLexicalNameScrubber(unittest.TestCase):
    def setUp(self) -> None:
        self.scrubber = LexicalNameScrubber()

    def _scrub(self, text: str) -> str:
        return self.scrubber.scrub(text)[0]

    def test_masks_lower_case_name_addressed_with_a_verb(self) -> None:
        out = self._scrub("егор отпишись в комменты")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("егор", out)

    def test_masks_capitalised_name_followed_by_a_surname(self) -> None:
        out = self._scrub("Алексей Лимонов")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("Лимонов", out)

    def test_masks_capitalised_name_at_the_start_followed_by_a_verb(self) -> None:
        out = self._scrub("Олег успокойся")
        self.assertIn("[PERSON_REDACTED]", out)

    def test_masks_vocative_with_a_comma(self) -> None:
        out = self._scrub("Гриша, 14 лет")
        self.assertIn("[PERSON_REDACTED]", out)

    def test_keeps_ordinary_words_that_look_like_names(self) -> None:
        for text in (
            "в той части света, где есть и правые",
            "да при чем тут любовь, если Президент",
            "дрался как лев, когда память забилась",
            "я не роман, но я работал",
            "Одна надежда была на телегу",
        ):
            with self.subTest(text=text):
                self.assertEqual(self._scrub(text), text)

    def test_keeps_brand_and_product_names(self) -> None:
        for text in (
            "мы юзаем линукс и телеграм",
            'слова "Алиса", "Яндекс" и созвучные',
        ):
            with self.subTest(text=text):
                self.assertEqual(self._scrub(text), text)

    def test_masks_name_introduced_by_a_marker(self) -> None:
        out = self._scrub("ибо вчера друг владимир улетел")
        self.assertIn("[PERSON_REDACTED]", out)

    def test_keeps_the_dative_of_a_pronoun_that_shares_a_name_form(self) -> None:
        # "тому" is the dative of "тот"; the name "Тома" used to drag the
        # form into the lexicon and it masked 7693 messages of ordinary prose.
        text = "В пример тому Финны у них тоже есть"
        self.assertEqual(self._scrub(text), text)

    def test_keeps_a_common_word_in_front_of_a_capitalised_word(self) -> None:
        # A capitalised word is not a surname when the parser does not know
        # it as one: a brand, a country, an ordinary noun.
        for text in (
            "идут кругом любовь Россия стоит в полный",
            "Отдам его жене, себе жду 16 про",
            "купил себе и жене Huawei Nova",
        ):
            with self.subTest(text=text):
                self.assertEqual(self._scrub(text), text)

    def test_masks_a_capitalised_name_that_opens_a_message(self) -> None:
        out = self._scrub("Валентин привет")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("Валентин", out)

    def test_masks_a_lower_case_surname_next_to_a_name(self) -> None:
        out = self._scrub("павел кушелев написал в чат")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("кушелев", out)

    def test_masks_a_patronymic_next_to_a_name(self) -> None:
        out = self._scrub("иван иванович опередил всех")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("иванович", out)

    def test_keeps_a_possessive_phrase(self) -> None:
        # "мой" and "его" are not name introducers: they introduce the
        # possessor, not a person.
        text = "моя жена и мой код"
        self.assertEqual(self._scrub(text), text)

    def test_introducer_broken_by_a_comma_does_not_mask(self) -> None:
        text = "дядя, тёти, мамы, папы - люди за 40"
        self.assertEqual(self._scrub(text), text)

    def test_masks_a_name_after_a_preposition(self) -> None:
        # A preposition puts the name into a case an ordinary word of the
        # same shape cannot take.
        out = self._scrub("у игоря линка самые объективные обзоры")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("игоря", out)

    def test_keeps_a_common_word_after_a_preposition(self) -> None:
        # The preposition only matters for a word of the lexicon: an
        # ordinary word after a preposition is never a name.
        text = "в мире и в доме"
        self.assertEqual(self._scrub(text), text)

    def test_masks_a_name_introduced_by_a_pronoun(self) -> None:
        out = self._scrub("я вадим")
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertNotIn("вадим", out)

    def test_keeps_a_word_after_a_weak_introducer(self) -> None:
        # "его жена" is not a name, and "жене" is not a name form either.
        text = "Отдам его жене, себе жду 16 про"
        self.assertEqual(self._scrub(text), text)

    def test_reports_the_number_of_masked_names(self) -> None:
        _text, stats = self.scrubber.scrub("Олег успокойся")
        self.assertEqual(stats["lex_names"], 1)


class TestNERNameGate(unittest.TestCase):
    def _scrubber(self, spans: list[_FakeSpan]) -> NERPIIScrubber:
        scrubber = object.__new__(NERPIIScrubber)
        scrubber.enabled = True
        scrubber.status = "active"
        scrubber.failure_reason = None
        scrubber.Doc = _fake_doc_cls(spans)
        scrubber.segmenter = None
        scrubber.ner_tagger = None
        return scrubber

    def test_brand_entity_is_not_masked_as_a_person(self) -> None:
        text = "мы юзаем линукс и телеграм"
        spans = [
            _FakeSpan(text.find("линукс"), text.find("линукс") + 6, "линукс", "PER"),
            _FakeSpan(text.find("телеграм"), text.find("телеграм") + 8, "телеграм", "PER"),
        ]
        out, stats = self._scrubber(spans).scrub(text)
        self.assertEqual(out, text)
        self.assertEqual(stats["ner_per"], 0)

    def test_personal_name_entity_is_masked(self) -> None:
        text = "Иван Петров пришёл"
        spans = [_FakeSpan(0, 11, "Иван Петров", "PER")]
        out, stats = self._scrubber(spans).scrub(text)
        self.assertIn("[PERSON_REDACTED]", out)
        self.assertEqual(stats["ner_per"], 1)


class TestAnonymizerNameHandling(unittest.TestCase):
    def test_names_are_masked_and_brands_are_kept(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        self.assertIn("[PERSON_REDACTED]", anonymizer.scrub_text("Олег успокойся"))
        self.assertIn("линукс", anonymizer.scrub_text("мы юзаем линукс и телеграм"))

    def test_lexical_masks_are_counted(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        anonymizer.scrub_text("Олег успокойся")
        self.assertEqual(anonymizer.stats["lex_names"], 1)


if __name__ == "__main__":
    unittest.main()
