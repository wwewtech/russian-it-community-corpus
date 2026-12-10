"""
NLP / NER PII Scrubber using Natasha for Russian Named Entity Recognition (PER, LOC).
"""

import logging
import re
from typing import Any

from ricc.pii.name_lexicon import NAME_LEXICON

logger = logging.getLogger(__name__)

# Capitalised Latin multiword sequence ("John Smith"): enough to route
# Latin-only text to NER instead of skipping it for lack of Cyrillic.
_LATIN_CAPITAL_SEQUENCE_RE = re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b")

# High-priority whitelist of technical terms, libraries, tools, and tech companies
TECH_WHITELIST: set[str] = {
    # Programming Languages & Runtimes
    "python",
    "питон",
    "пайтон",
    "golang",
    "го",
    "голанг",
    "rust",
    "раст",
    "java",
    "джава",
    "жаба",
    "kotlin",
    "котлин",
    "c++",
    "плюсы",
    "c#",
    "шарп",
    "javascript",
    "typescript",
    "js",
    "ts",
    "php",
    "пыха",
    "ruby",
    "руби",
    "swift",
    "свифт",
    "scala",
    "скала",
    "lua",
    "erlang",
    "elixir",
    "r",
    # Frameworks & Libraries
    "fastapi",
    "django",
    "джанго",
    "flask",
    "фласк",
    "pydantic",
    "sqlalchemy",
    "alembic",
    "celery",
    "asyncio",
    "aiohttp",
    "tornado",
    "react",
    "реакт",
    "next",
    "nextjs",
    "vue",
    "vuejs",
    "вье",
    "nuxt",
    "angular",
    "ангуляр",
    "svelte",
    "tailwind",
    "тайлвинд",
    "shadcn",
    "шадсн",
    "bootstrap",
    "pytorch",
    "пайторч",
    "торч",
    "tensorflow",
    "тензорфлоу",
    "keras",
    "transformers",
    "huggingface",
    "хаггингфейс",
    "unsloth",
    "langchain",
    "llamaindex",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "sklearn",
    # AI Models & Vendors
    "deepseek",
    "дипсик",
    "openai",
    "опенаи",
    "anthropic",
    "антропик",
    "chatgpt",
    "чатгпт",
    "gpt",
    "gpt-4",
    "gpt-4o",
    "gpt-3.5",
    "claude",
    "клод",
    "llama",
    "лама",
    "llama-3",
    "llama3",
    "mistral",
    "мистраль",
    "qwen",
    "квен",
    "gemini",
    "гемини",
    "джемини",
    "grok",
    "грок",
    "midjourney",
    "миджорни",
    "stable diffusion",
    "diffusion",
    "comfyui",
    "ollama",
    "vllm",
    "sglang",
    "cursor",
    "курсор",
    "copilot",
    "копилот",
    "windsurf",
    "cline",
    # Databases & Storage
    "postgres",
    "postgresql",
    "постгрес",
    "постгре",
    "mysql",
    "мускул",
    "sqlite",
    "clickhouse",
    "кликхаус",
    "redis",
    "редис",
    "mongodb",
    "монго",
    "elasticsearch",
    "elastic",
    "эластик",
    "cassandra",
    "qdrant",
    "кдрант",
    "chroma",
    "chromadb",
    "pinecone",
    "weaviate",
    "milvus",
    "neo4j",
    # DevOps, Infra & Cloud
    "docker",
    "докер",
    "kubernetes",
    "k8s",
    "кубер",
    "кубернетес",
    "helm",
    "ansible",
    "ансибл",
    "terraform",
    "терраформ",
    "nginx",
    "нжинкс",
    "нгинкс",
    "caddy",
    "traefik",
    "apache",
    "апач",
    "kafka",
    "кафка",
    "rabbitmq",
    "кролик",
    "linux",
    "линукс",
    "ubuntu",
    "убунту",
    "debian",
    "дебиан",
    "centos",
    "alpine",
    "arch",
    "windows",
    "виндовс",
    "винда",
    "macos",
    "макос",
    "мак",
    "hetzner",
    "хетзнер",
    "хецнер",
    "aws",
    "amazon",
    "амазон",
    "gcp",
    "google",
    "гугл",
    "azure",
    "ажур",
    "yandex",
    "яндекс",
    "selectel",
    "селектел",
    "timeweb",
    "таймвеб",
    "digitalocean",
    "ovh",
    "vps",
    "vds",
    # Tools & Platforms
    "telegram",
    "телеграм",
    "телега",
    "тг",
    "tg",
    "github",
    "гитхаб",
    "гит",
    "git",
    "gitlab",
    "гитлаб",
    "jira",
    "джира",
    "confluence",
    "конфлюенс",
    "notion",
    "ноушен",
    "slack",
    "слак",
    "discord",
    "дискорд",
    "zoom",
    "зум",
    "habr",
    "хабр",
    "vc",
    "vc.ru",
    "pikabu",
    "пикабу",
    "reddit",
    "реддит",
    "apple",
    "эппл",
    "microsoft",
    "майкрософт",
    "meta",
    "мета",
    "nvidia",
    "нвидиа",
    # Tech Terms
    "sft",
    "dpo",
    "rlhf",
    "rag",
    "lora",
    "qlora",
    "bpe",
    "cuda",
    "vram",
    "gpu",
    "cpu",
    "tpu",
    "api",
    "rest",
    "grpc",
    "graphql",
    "crud",
    "ci",
    "cd",
    "ssl",
    "tls",
    "vpn",
    "wireguard",
    "vless",
    "shadowsocks",
    "proxy",
    "jwt",
    "oauth",
    "auth",
    "cors",
    "dns",
    "http",
    "https",
    "ssh",
    "ip",
}


class NERUnavailableError(RuntimeError):
    """The NER engine could not be initialized.

    Raised in strict mode: without NER the corpus is exported with personal
    names and locations only partially scrubbed, so the export must be
    refused instead of silently degraded to regex-only.
    """


class NERScrubError(RuntimeError):
    """NER failed while scrubbing a single message.

    The message still contains the entities this pass must mask, so it may
    not be exported as if it had been scrubbed: it is either quarantined or
    the whole export is blocked.
    """


class NERPIIScrubber:
    """
    Scrubber powered by Natasha NER for identifying Person and Location entities.

    Fail-closed by default:

    * if the engine cannot be initialized the constructor raises instead of
      degrading to a regex-only "success";
    * if scrubbing a single message fails, the call raises instead of
      returning the original text as if it had been scrubbed.

    ``status`` records the outcome ("active" / "unavailable") and
    ``failure_reason`` the cause, so a release gate can tell a scrubbed
    corpus from a merely regex-filtered one.
    """

    def __init__(self, *, strict: bool = True) -> None:
        self.enabled = False
        self.status = "unavailable"
        self.failure_reason: str | None = None
        # Morphology is optional for PER/LOC tagging, and Natasha builds it
        # on pymorphy2, whose dictionary lookup hard-depends on setuptools'
        # ``pkg_resources`` — a module modern Python distributions no
        # longer ship. Degrading morphology must never degrade NER itself.
        self.morph_vocab: Any | None = None
        self.morph_tagger: Any | None = None
        self._morph: Any | None = None
        self._morph_failed = False
        try:
            from natasha import (
                Doc,
                MorphVocab,
                NewsEmbedding,
                NewsMorphTagger,
                NewsNERTagger,
                Segmenter,
            )

            self.segmenter = Segmenter()
            self.emb = NewsEmbedding()
            self.ner_tagger = NewsNERTagger(self.emb)
            self.Doc = Doc
            try:
                self.morph_vocab = MorphVocab()
                self.morph_tagger = NewsMorphTagger(self.emb)
            except Exception as exc:
                logger.warning(
                    "Natasha morphology unavailable (%s); PER/LOC NER is unaffected",
                    exc,
                )
            self.enabled = True
            self.status = "active"
            logger.info("Natasha NER engine initialized successfully.")
        except Exception as exc:
            self.enabled = False
            self.status = "unavailable"
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            logger.error("Natasha NER could not be initialized: %s", self.failure_reason)
            if strict:
                raise NERUnavailableError(
                    f"NER unavailable, refusing to export unscreened text: {self.failure_reason}"
                ) from exc

    def _is_personal_name(self, span_text: str) -> bool:
        """True when the entity span contains a known personal name.

        The span holds an inflected form ("Иваном"), so the word is
        reduced to its lemma before it is looked up.
        """
        for word in span_text.strip().lower().split():
            if word in NAME_LEXICON:
                return True
            lemma = self._lemma(word)
            if lemma and lemma in NAME_LEXICON:
                return True
            if any(word.startswith(name) for name in NAME_LEXICON if len(name) >= 4):
                return True
        return False

    def _lemma(self, word: str) -> str | None:
        """Normal form of a word, or None when no morphology is available."""
        morph = getattr(self, "_morph", None)
        if morph is None:
            if getattr(self, "_morph_failed", False):
                return None
            try:
                import pymorphy3

                morph = pymorphy3.MorphAnalyzer()
                self._morph = morph
            except Exception as exc:  # pragma: no cover - environment dependent
                self._morph_failed = True
                logger.warning("pymorphy3 unavailable, name matching falls back to prefixes: %s", exc)
                return None
        try:
            parsed = morph.parse(word)
        except Exception:  # pragma: no cover - defensive
            return None
        return parsed[0].normal_form if parsed else None

    def scrub(self, text: str) -> tuple[str, dict[str, int]]:
        """
        Identify PER and LOC entities in text and mask them.
        """
        stats = {"ner_per": 0, "ner_loc": 0}
        if not text or not self.enabled:
            return text, stats

        # Fast pre-filtering: NER is only needed with an uppercase letter.
        # Cyrillic text always qualifies; Latin-only text qualifies when it
        # contains a capitalised multiword sequence — skipping every
        # non-Cyrillic message left Latin-script names entirely unscreened.
        if not any(c.isupper() for c in text):
            return text, stats
        has_cyrillic = any("\u0400" <= c <= "\u04ff" for c in text)
        if not has_cyrillic and not _LATIN_CAPITAL_SEQUENCE_RE.search(text):
            return text, stats

        try:
            doc = self.Doc(text)
            doc.segment(self.segmenter)
            doc.tag_ner(self.ner_tagger)

            spans_to_replace = []
            for span in doc.spans:
                # Normalize text of span
                span_text = span.text.strip().lower()

                # Check whitelist
                if span_text in TECH_WHITELIST:
                    continue
                words = span_text.split()
                if any(w in TECH_WHITELIST for w in words):
                    continue

                if span.type == "PER":
                    # The Natasha PER tagger fires on product names in a
                    # technical corpus ("телеграм", "гугл", "линукс").
                    # A span is only treated as a person when it contains a
                    # known personal name; otherwise enabling NER would
                    # erase the very vocabulary the corpus is about.
                    if self._is_personal_name(span.text):
                        spans_to_replace.append((span.start, span.stop, "[PERSON_REDACTED]", "ner_per"))
                elif span.type == "LOC" and span_text not in {
                    "рф",
                    "россия",
                    "сша",
                    "европа",
                    "москва",
                    "спб",
                    "питер",
                }:
                    spans_to_replace.append((span.start, span.stop, "[LOCATION_REDACTED]", "ner_loc"))

            if not spans_to_replace:
                return text, stats

            # Sort spans in reverse order so replacements don't offset index positions
            spans_to_replace.sort(key=lambda x: x[0], reverse=True)

            clean_text = text
            for start, stop, replacement, stat_key in spans_to_replace:
                clean_text = clean_text[:start] + replacement + clean_text[stop:]
                stats[stat_key] += 1

            return clean_text, stats

        except Exception as exc:
            # Fail closed: the original text still holds the personal names
            # and locations this pass exists to mask. Returning it as a
            # successful scrub is a silent PII leak into the corpus.
            logger.error("NER scrubbing failed on a message: %s", exc)
            raise NERScrubError(f"NER failed on message, refusing to export unscreened text: {exc}") from exc
