"""Lexical (non-NER) personal name detection.

Natasha recognises PER entities by capitalisation, so a name typed in
lower case - "друг владимир улетел" - is invisible to it, and even a
capitalised name in a sentence it cannot parse ("Олег успокойся")
stays in the corpus. The lexical pass closes that gap with the project
name lexicon plus a context test, so ordinary words that merely look
like names ("света" = light, "ник" = a screen nickname, "Алиса" = the
Yandex assistant) survive.

Context signals, all evaluated against the surrounding words:

* surname - a capitalised word or a surname initial right after the
  token ("Алексей Лимонов", "Андрей Т.");
* introducer - a word that introduces a person right before it
  ("друг Владимир", "зовут так", "С ДР Алиса");
* vocative - the token opens the message or follows a comma and is
  itself followed by a comma ("Гриша, 14 лет");
* verb_follow - the next word is a verb, which reads as an address to
  a person ("егор отпишись", "Олег успокойся").

Not every lexicon word is a name in every reading. "Света" is the
genitive of "свет", "коли" is a conjunction, "тому" is the dative of
"тот", "жене" is the dative of "жена". Such a token is only masked on
evidence that its ordinary reading cannot explain - a surname right
after it or an introducer right before it - while a token whose
dominant reading is a personal name ("Антон", "Антону") is masked on
the weaker signals as well.

The ambiguity of a word is not guessed but read off the morphology:
pymorphy3 parses every lexicon form, and a form whose dominant parse
is not a personal name has an ordinary reading that dominates in
ordinary prose. The hand-written list of such words in name_lexicon
only adds the cases the parser cannot see, because in this corpus
they are read as something else ("паша" = a trifle, "максим" = the
MAXIM program, "Алиса" = the Yandex assistant).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ricc.pii.name_lexicon import (
    AMBIGUOUS_PERSONAL_NAME_WORDS,
    NAME_INTRODUCERS,
    NAME_LEXICON,
    NAME_PREPOSITIONS,
    WEAK_NAME_INTRODUCERS,
)

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_SURNAME_INITIAL_RE = re.compile(r"^[A-ZА-ЯЁ][.]")

_CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")


class LexicalNameScrubber:
    """Masks personal names that the NER model cannot see."""

    def __init__(
        self,
        lexicon: set[str] | None = None,
        ambiguous: set[str] | None = None,
        introducers: set[str] | None = None,
    ) -> None:
        self.lexicon = lexicon if lexicon is not None else NAME_LEXICON
        self.manual_ambiguous = ambiguous if ambiguous is not None else AMBIGUOUS_PERSONAL_NAME_WORDS
        self.introducers = introducers if introducers is not None else NAME_INTRODUCERS
        self.weak_introducers = WEAK_NAME_INTRODUCERS
        self.prepositions = NAME_PREPOSITIONS
        self._morph: Any | None = None
        self._morph_failed = False
        self.lexicon_forms = self._build_inflected_forms(self.lexicon)
        self.ambiguous_forms = self._build_ambiguous_forms()

    # -- morphology ------------------------------------------------------- #

    def _get_morph(self) -> Any | None:
        """The shared pymorphy3 analyzer, or None when it is unavailable."""
        if self._morph is None:
            if self._morph_failed:
                return None
            try:
                import pymorphy3

                self._morph = pymorphy3.MorphAnalyzer()
            except Exception as exc:  # pragma: no cover - environment dependent
                self._morph_failed = True
                logger.warning("pymorphy3 unavailable, name morphology disabled: %s", exc)
                return None
        return self._morph

    def _inflected_forms(self, word: str) -> set[str]:
        """Every case form of one lexicon word.

        "Антону" and "Антон" must both be recognised, otherwise a name
        written in an oblique case slips through. A form is kept only
        when it still normalises back to a lexicon word, so that the
        forms of a homonym are not dragged in ("лев" the animal also
        produces "лева" the adjective).
        """
        forms: set[str] = set()
        morph = self._get_morph()
        if morph is None:
            return forms
        try:
            parsed = morph.parse(word)
        except Exception:  # pragma: no cover - defensive
            return forms
        for form in parsed:
            for case in _CASES:
                try:
                    inflected = form.inflect({case})
                except Exception:  # pragma: no cover - defensive
                    continue
                if inflected is None or len(inflected.word) < 3:
                    continue
                normal = getattr(inflected, "normal_form", "")
                if normal and normal.lower() not in self.lexicon:
                    continue
                forms.add(inflected.word.lower())
        return forms

    def _build_inflected_forms(self, lexicon: set[str]) -> set[str]:
        """The lexicon plus the inflected forms of every name in it."""
        forms = set(lexicon)
        for word in lexicon:
            forms |= self._inflected_forms(word)
        return forms

    def _build_ambiguous_forms(self) -> set[str]:
        """Lexicon forms whose ordinary reading dominates over a name.

        The hand-written list covers the words this corpus reads as
        something else even though the parser calls them a name. For
        everything else the parser decides: a form whose dominant parse
        is not a personal name ("коли" - a conjunction, "тому" - the
        dative of "тот", "кости" - the plural of "кость") keeps its
        ordinary reading and needs a name context to be masked.
        """
        forms = set(self.manual_ambiguous)
        for word in self.manual_ambiguous:
            forms |= self._inflected_forms(word)

        morph = self._get_morph()
        if morph is None:
            logger.warning("no morphology available, only the hand-written ambiguous list is applied")
            return forms

        for form in self.lexicon_forms:
            try:
                parsed = morph.parse(form)
            except Exception:  # pragma: no cover - defensive
                continue
            if not parsed:
                continue
            dominant = parsed[0]
            if "Name" not in str(dominant.tag):
                # The dominant reading is not a personal name, so the word
                # keeps its ordinary meaning in prose.
                forms.add(form)
        return forms

    def _is_verb(self, word: str) -> bool:
        """True when the word is tagged as a verb or an infinitive."""
        morph = self._get_morph()
        if morph is None:
            return False
        try:
            parsed = morph.parse(word)
        except Exception:  # pragma: no cover - defensive
            return False
        return any("VERB" in p.tag or "INFN" in p.tag for p in parsed)

    # -- context signals -------------------------------------------------- #

    @staticmethod
    def _is_capitalised(word: str) -> bool:
        return word[:1].isupper()

    def _surname_end(self, text: str, words: list[re.Match[str]], index: int) -> int | None:
        """End offset of a surname right after the token, if there is one.

        A surname is a capitalised word, or a surname initial, that sits
        directly next to the given name. It is masked together with the
        given name: the family name is the identifying part.
        """
        if index + 1 >= len(words):
            return None
        nxt = words[index + 1]
        token = nxt.group(0)
        between = text[words[index].end() : nxt.start()]
        if not between.isspace():
            # Only a name written directly next to the surname counts.
            # A comma or a quote separates two independent mentions.
            return None
        if len(token) >= 3 and self._looks_like_surname(token):
            # A family name is a name whether it is capitalised
            # ("Павел Кушелев") or not ("павел кушелев"), and so is a
            # patronymic ("иван иванович").
            return nxt.end()
        tail = text[nxt.start() :].lstrip()
        if _SURNAME_INITIAL_RE.match(tail):
            return nxt.end()
        return None

    def _looks_like_surname(self, token: str) -> bool:
        """True when the capitalised token is a family or patronymic name.

        Capitalisation alone is not enough: "купил себе и жене Huawei" and
        "идут кругом любовь Россия" are not names, they are a brand and a
        country next to an ordinary word. Only a token the parser knows as
        a surname ("Дуров", "Лимонов") or as a patronymic ("Викторович")
        is a family name here.
        """
        morph = self._get_morph()
        if morph is None:
            return False
        try:
            parsed = morph.parse(token)
        except Exception:  # pragma: no cover - defensive
            return False
        return any("Surn" in p.tag or "Patr" in p.tag for p in parsed)

    def _introducer_signal(
        self, text: str, words: list[re.Match[str]], index: int, *, strong_only: bool = False
    ) -> bool:
        """A word that introduces a person right before the token.

        The introducer must sit directly next to the name. A comma breaks
        the phrase: "дядя, тёти, мамы, папы" is a list of relatives, not
        a person introduced by "дядя".

        A weak introducer ("его", "мой", "я") is followed by an ordinary
        word more often than by a person, so it is reported separately and
        only used for a name whose dominant reading is a personal name.
        """
        if index == 0:
            return False
        prev = words[index - 1]
        word = prev.group(0).lower()
        if word not in self.introducers and (strong_only or word not in self.weak_introducers):
            return False
        return "," not in text[prev.end() : words[index].start()]

    def _preposition_signal(self, text: str, words: list[re.Match[str]], index: int) -> bool:
        """A name in an oblique case right after a preposition.

        "с Иваном", "у Гали", "за Павла" - a preposition puts the name
        into a case it cannot be in in nominative, which a common word
        of the same shape ("с светом") cannot take.
        """
        if index == 0:
            return False
        prev = words[index - 1]
        if prev.group(0).lower() not in self.prepositions:
            return False
        if "," in text[prev.end() : words[index].start()]:
            return False
        morph = self._get_morph()
        if morph is None:
            return False
        try:
            parsed = morph.parse(words[index].group(0).lower())
        except Exception:  # pragma: no cover - defensive
            return False
        if not parsed:
            return False
        dominant = parsed[0]
        if "Name" not in str(dominant.tag):
            return False
        return "nomn" not in str(dominant.tag)

    def _vocative_position(self, text: str, words: list[re.Match[str]], index: int) -> bool:
        """The token opens the message or follows a comma."""
        if index == 0:
            return True
        return text[: words[index].start()].rstrip().endswith(",")

    def _vocative_signal(self, text: str, words: list[re.Match[str]], index: int) -> bool:
        """The token is in a vocative position and is followed by a comma."""
        if not self._vocative_position(text, words, index):
            return False
        return text[words[index].end() :].lstrip().startswith(",")

    def _verb_signal(self, words: list[re.Match[str]], index: int) -> bool:
        """The next word is a verb, which reads as an address to a person."""
        if index + 1 >= len(words):
            return False
        return self._is_verb(words[index + 1].group(0))

    def _verb_before_signal(self, words: list[re.Match[str]], index: int) -> bool:
        """A capitalised token right after a verb reads as an address.

        "Мутит Паша с шифрованием" - the verb before the name is what makes
        it an address rather than a subject.
        """
        if index == 0:
            return False
        return self._is_verb(words[index - 1].group(0))

    # -- detection -------------------------------------------------------- #

    def scrub(self, text: str) -> tuple[str, dict[str, int]]:
        """Mask personal names in the text that the NER model cannot see."""
        stats = {"lex_names": 0}
        if not text:
            return text, stats

        words = list(_WORD_RE.finditer(text))
        if not words:
            return text, stats

        spans: list[tuple[int, int]] = []
        for index, match in enumerate(words):
            token = match.group(0)
            lowered = token.lower()
            if lowered not in self.lexicon_forms:
                continue

            capitalised = self._is_capitalised(token)
            if capitalised and match.start() > 0 and text[match.start() - 1] in "\u00ab\u00bb\"'":
                # A quoted capitalised word is a product or a title, not a
                # person: the Yandex assistant is always quoted.
                continue

            surname_end = self._surname_end(text, words, index)
            strong_introducer = self._introducer_signal(text, words, index, strong_only=True)
            introducer = strong_introducer or self._introducer_signal(text, words, index)
            vocative_position = self._vocative_position(text, words, index)
            vocative_comma = self._vocative_signal(text, words, index)
            end = surname_end if surname_end is not None else match.end()

            if lowered in self.ambiguous_forms:
                # The word has an ordinary reading that dominates in prose
                # ("света" = light, "коли" = a conjunction). Only a surname
                # or a strong introducer settles that it is a person here.
                if surname_end is not None or strong_introducer:
                    spans.append((match.start(), end))
                continue

            if capitalised:
                if surname_end is not None or introducer or vocative_position or self._verb_before_signal(words, index):
                    # A capitalised word that opens a sentence or follows a
                    # comma and is a personal name by the parser is an
                    # address: "Валентин привет", "О, Олег!".
                    spans.append((match.start(), end))
                continue
            if (
                surname_end is not None
                or introducer
                or vocative_comma
                or self._verb_signal(words, index)
                or self._preposition_signal(text, words, index)
            ):
                spans.append((match.start(), end))

        if not spans:
            return text, stats

        # Merge overlapping spans so that a name and its surname are
        # masked as one placeholder.
        merged: list[tuple[int, int]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        out = text
        for start, end in reversed(merged):
            out = out[:start] + "[PERSON_REDACTED]" + out[end:]
            stats["lex_names"] += 1
        return out, stats
