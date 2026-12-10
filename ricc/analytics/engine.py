"""
Statistical and Semantic Analytics Engine for IT Community Datasets.
Computes longitudinal activity, domain distributions, lexical statistics, and interaction graphs.
"""

import logging
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, TypedDict, cast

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

try:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


from ricc.analytics.metrics import (
    analyze_sentiment,
    compute_percentiles,
    compute_shannon_entropy,
)
from ricc.analytics.network import SocialNetworkAnalyzer
from ricc.ingestion.schema import CleanedMessage
from ricc.settings import settings

logger = logging.getLogger(__name__)

# =========================================================================
# Type Definitions for Return Types
# =========================================================================


class PercentileStats(TypedDict, total=False):
    mean: float
    median: float
    std: float
    min: float
    max: float
    p25: float
    p75: float
    p90: float
    p95: float
    p99: float


class VolumeStatistics(TypedDict):
    total_messages: int
    unique_authors: int
    date_start: str
    date_end: str
    total_days_active: int
    messages_per_day: float
    tokens_per_day: float
    total_characters: int
    total_words: int
    total_tokens_estimated: int
    vocabulary_unique_words: int
    character_length_distribution: PercentileStats
    word_count_distribution: PercentileStats
    token_count_distribution: PercentileStats
    author_activity_distribution: PercentileStats


class TemporalDynamics(TypedDict, total=False):
    peak_hour: int
    peak_weekday: str
    hourly_distribution: dict[str, int]
    weekday_distribution: dict[str, int]
    yearly_volume: dict[int, int]
    monthly_volume: dict[str, int]
    monthly_avg_character_length: dict[str, float]
    inter_arrival_seconds_distribution: PercentileStats


class LexicalAnalytics(TypedDict):
    shannon_entropy: float
    type_token_ratio_ttr: float
    root_ttr: float
    top_unigrams: list[dict[str, Any]]
    top_bigrams: list[dict[str, Any]]
    top_trigrams: list[dict[str, Any]]
    top_fourgrams: list[dict[str, Any]]


class DomainSlangAnalytics(TypedDict):
    slang_terms_detected_count: int
    top_slang_terms: list[dict[str, Any]]
    domain_message_distribution: dict[str, dict[str, Any]]
    top_technical_tags: list[dict[str, Any]]


class SentimentAndSyntax(TypedDict):
    sentiment: dict[str, Any]
    questions_count: int
    questions_ratio_percentage: float
    code_snippets_count: int
    code_snippets_ratio_percentage: float


class SocialNetworkAnalytics(TypedDict, total=False):
    nodes: int
    edges: int
    density: float
    average_degree: float
    top_influential: list[dict[str, Any]]
    communities: list[list[str]]


class TopicCluster(TypedDict, total=False):
    topic_id: int
    label: str
    top_keywords: list[str]


class LongitudinalTrend(TypedDict, total=False):
    message_count: int
    top_general_words: list[str]
    top_tech_keywords: list[str]


class NoiseAndQuality(TypedDict):
    short_messages_under_20_chars: int
    short_messages_ratio_percentage: float
    empty_messages_count: int
    empty_messages_ratio_percentage: float
    high_emotion_messages_count: int
    high_emotion_ratio_percentage: float


class QualityBreakdown(TypedDict):
    volume_score: int
    author_diversity_score: int
    technical_density_score: int
    dialogue_continuity_score: int
    lexical_diversity_score: int
    pii_compliance_score: int


class DatasetQualityScore(TypedDict):
    total_score: int
    max_score: int
    score_breakdown: QualityBreakdown
    quality_tier: str
    tier_description: str


class FullAnalysisReport(TypedDict, total=False):
    report_metadata: dict[str, Any]
    volume_statistics: VolumeStatistics
    temporal_dynamics: TemporalDynamics
    lexical_analytics: LexicalAnalytics
    domain_slang_analytics: DomainSlangAnalytics
    sentiment_and_syntax: SentimentAndSyntax
    social_network: SocialNetworkAnalytics
    author_signature_phrases: dict[str, list[str]]
    topic_clusters_lda: list[TopicCluster]
    longitudinal_evolution_8_years: dict[int, LongitudinalTrend]
    noise_and_quality: NoiseAndQuality
    quality_and_readiness: DatasetQualityScore


# Russian IT Domain Lexicon and Slang for targeted entity discovery
RUSSIAN_IT_SLANG_TERMS: set[str] = {
    "деплой",
    "деплоить",
    "задеплоил",
    "прод",
    "продакшн",
    "проде",
    "мерж",
    "смержить",
    "стек",
    "стека",
    "пыха",
    "пыхе",
    "жаба",
    "джава",
    "кубер",
    "кубере",
    "кубик",
    "шадсн",
    "курсор",
    "курсоре",
    "дипсик",
    "дипсика",
    "дипсике",
    "коммит",
    "коммитить",
    "парсер",
    "парсить",
    "собес",
    "собесы",
    "джун",
    "джуна",
    "мидл",
    "сеньор",
    "тимлид",
    "лид",
    "апворк",
    "апворке",
    "хостинг",
    "хостинге",
    "вдс",
    "вдска",
    "докер",
    "докере",
    "селектел",
    "хетзнер",
    "хетцнере",
    "микросервис",
    "бд",
    "база",
    "базы",
    "монолит",
    "оффер",
    "репа",
    "репозиторий",
    "пуллреквест",
    "пр",
    "хэндлер",
    "эндпоинт",
    "вебхук",
    "кликхаус",
    "кликхаусе",
    "редис",
    "редисе",
    "кафка",
    "кафке",
    "постгрес",
    "постгре",
    "прокси",
    "впн",
    "шлюз",
    "эквайринг",
    "инвойс",
    "страйп",
    "пэйпал",
    "крипта",
    "биток",
    "эфир",
    "нода",
    "ноды",
    "фронт",
    "бэк",
    "бекенд",
    "бэкенд",
    "апишка",
    "либа",
    "костыль",
    "костыли",
    "баг",
    "фиксы",
    "багфикс",
    "хотфикс",
    "галера",
    "пет",
    "петпроект",
    "стартап",
    "фаундер",
    "питч",
    "венчур",
    "ангел",
    "раунд",
    "бутстрап",
    "саас",
    "saas",
    "митап",
    "синк",
    "таска",
    "спринт",
    "бэклог",
}


class DeepChatAnalyzer:
    """
    Comprehensive analytical engine providing statistical, semantic, temporal,
    lexical, network, and commercial readiness evaluation of large conversational corpora.
    """

    def __init__(self, messages: list[CleanedMessage], sample_limit_for_nlp: int | None = None):
        self.messages = messages
        self.total_messages = len(messages)

        # Chronological sorting
        self.sorted_messages = sorted(messages, key=lambda m: m.unixtime)

        # Message indexes.
        # msg_id is only unique WITHIN a chat, so index by the composite (chat_id, msg_id) key;
        # a global msg_id index would resolve replies to messages in other chats.
        self.msg_by_id: dict[tuple[int, int], CleanedMessage] = {(m.chat_id, m.msg_id): m for m in messages}
        self.authors = set(m.author_anon for m in messages)
        self.author_messages: dict[str, list[CleanedMessage]] = defaultdict(list)
        for m in messages:
            self.author_messages[m.author_anon].append(m)

        # Dates & timestamps. ALIGNED with self.messages: every message
        # gets a slot (None when its timestamp does not parse). The old
        # compacted list shifted every later date onto the wrong message
        # whenever one timestamp was invalid, silently corrupting monthly
        # and yearly aggregates.
        self.timestamps: list[datetime | None] = []
        for m in messages:
            try:
                self.timestamps.append(datetime.fromisoformat(m.timestamp))
            except (TypeError, ValueError):
                self.timestamps.append(None)

        valid_timestamps = [dt for dt in self.timestamps if dt is not None]
        self.min_date = min(valid_timestamps) if valid_timestamps else None
        self.max_date = max(valid_timestamps) if valid_timestamps else None
        self.sample_limit_for_nlp = sample_limit_for_nlp
        self.total_days = (self.max_date - self.min_date).days if self.min_date and self.max_date else 1

        # Tokenization & lemmatization
        logger.info("Tokenizing messages for statistical analysis...")
        self.tokenized_corpus: list[list[str]] = []
        self.all_words: list[str] = []
        self.all_lemmas: list[str] = []

        # Use full dataset or sampling for heavy morphological analysis
        nlp_messages = messages
        if sample_limit_for_nlp and len(messages) > sample_limit_for_nlp:
            logger.info(f"Subsampling {sample_limit_for_nlp} messages for NLP lemmatization...")
            nlp_messages = messages[:sample_limit_for_nlp]

        for m in nlp_messages:
            tokens = self._tokenize_clean(m.text_clean)
            self.tokenized_corpus.append(tokens)
            self.all_words.extend(tokens)

        self.word_freq = Counter(self.all_words)
        self.vocab_size = len(self.word_freq)
        self.total_word_count = len(self.all_words)

        logger.info(
            f"Initialized DeepChatAnalyzer with {self.total_messages} messages and {self.vocab_size} unique words."
        )

    def _tokenize_clean(self, text: str) -> list[str]:
        """Tokenize and clean Russian/English text with optional lemmatization."""
        if not text:
            return []
        raw_tokens = re.findall(r"[а-яёa-z0-9]+(?:[-\'][а-яёa-z0-9]+)?", text.lower())
        tokens = [t for t in raw_tokens if len(t) >= 2 and not t.isdigit() and t not in settings.STOPWORDS_RU]

        if HAS_MORPH and MORPH is not None and len(tokens) <= 50:
            lemmas = []
            for t in tokens:
                try:
                    p = MORPH.parse(t)[0]
                    lemmas.append(p.normal_form)
                except Exception:
                    lemmas.append(t)
            return [lemma for lemma in lemmas if lemma not in settings.STOPWORDS_RU and len(lemma) >= 2]
        return tokens

    # =========================================================================
    # 1. GENERAL VOLUME & DESCRIPTIVE STATISTICS
    # =========================================================================
    def compute_volume_statistics(self) -> VolumeStatistics:
        """Compute exhaustive volume, length, and token statistics."""
        char_lengths = [len(m.text_clean) for m in self.messages]
        word_counts = [len(m.text_clean.split()) for m in self.messages]
        token_estimates = [m.token_count_approx for m in self.messages]

        char_stats = cast(PercentileStats, compute_percentiles(char_lengths))
        word_stats = cast(PercentileStats, compute_percentiles(word_counts))
        token_stats = cast(PercentileStats, compute_percentiles(token_estimates))

        total_tokens = sum(token_estimates)
        total_chars = sum(char_lengths)
        total_words = sum(word_counts)

        # Messages per author stats
        msgs_per_author = [len(msgs) for msgs in self.author_messages.values()]
        author_msg_stats = cast(PercentileStats, compute_percentiles(msgs_per_author))

        # Daily message rate
        msgs_per_day = round(self.total_messages / max(1, self.total_days), 2)
        tokens_per_day = round(total_tokens / max(1, self.total_days), 2)

        return {
            "total_messages": self.total_messages,
            "unique_authors": len(self.authors),
            "date_start": self.min_date.strftime("%Y-%m-%d %H:%M:%S") if self.min_date else "N/A",
            "date_end": self.max_date.strftime("%Y-%m-%d %H:%M:%S") if self.max_date else "N/A",
            "total_days_active": self.total_days,
            "messages_per_day": msgs_per_day,
            "tokens_per_day": tokens_per_day,
            "total_characters": total_chars,
            "total_words": total_words,
            "total_tokens_estimated": total_tokens,
            "vocabulary_unique_words": self.vocab_size,
            "character_length_distribution": char_stats,
            "word_count_distribution": word_stats,
            "token_count_distribution": token_stats,
            "author_activity_distribution": author_msg_stats,
        }

    # =========================================================================
    # 2. TEMPORAL DYNAMICS & ACTIVITY PATTERNS
    # =========================================================================
    def compute_temporal_dynamics(self) -> TemporalDynamics:
        """Analyze temporal activity patterns by hour, day of week, month, and year."""
        if not any(dt is not None for dt in self.timestamps):
            return {}

        hour_dist = [0] * 24
        weekday_dist = [0] * 7
        monthly_volume: dict[str, int] = defaultdict(int)
        monthly_char_sums: dict[str, int] = defaultdict(int)
        yearly_volume: dict[int, int] = defaultdict(int)

        weekday_names = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]

        for msg, dt in zip(self.messages, self.timestamps, strict=True):
            if dt is None:
                continue
            hour_dist[dt.hour] += 1
            weekday_dist[dt.weekday()] += 1
            month_key = dt.strftime("%Y-%m")
            monthly_volume[month_key] += 1
            monthly_char_sums[month_key] += len(msg.text_clean)
            yearly_volume[dt.year] += 1

        peak_hour = max(range(24), key=lambda h: hour_dist[h])
        peak_weekday_idx = max(range(7), key=lambda d: weekday_dist[d])
        peak_weekday_name = weekday_names[peak_weekday_idx]

        # Monthly averages from (sum, count) pairs — no per-message lists.
        monthly_avg_length = {
            m: round(monthly_char_sums[m] / monthly_volume[m], 1) for m in monthly_char_sums if monthly_volume[m]
        }

        # Inter-message delay distribution (seconds)
        inter_arrival_times = []
        for i in range(1, len(self.sorted_messages)):
            delta = self.sorted_messages[i].unixtime - self.sorted_messages[i - 1].unixtime
            if delta >= 0 and delta <= 86400:
                inter_arrival_times.append(delta)

        arrival_stats = cast(PercentileStats, compute_percentiles(inter_arrival_times)) if inter_arrival_times else {}

        return {
            "peak_hour": peak_hour,
            "peak_weekday": peak_weekday_name,
            "hourly_distribution": {f"{h:02d}:00": count for h, count in enumerate(hour_dist)},
            "weekday_distribution": {name: weekday_dist[i] for i, name in enumerate(weekday_names)},
            "yearly_volume": dict(sorted(yearly_volume.items())),
            "monthly_volume": dict(sorted(monthly_volume.items())),
            "monthly_avg_character_length": dict(sorted(monthly_avg_length.items())),
            "inter_arrival_seconds_distribution": arrival_stats,
        }

    # =========================================================================
    # 3. LEXICAL & N-GRAM ANALYSIS
    # =========================================================================
    def compute_lexical_analytics(self) -> LexicalAnalytics:
        """Compute vocabulary distributions, N-grams, and Shannon entropy."""
        # Top unigrams
        top_unigrams = self.word_freq.most_common(50)

        # Bigrams
        bigrams: Counter[str] = Counter()
        trigrams: Counter[str] = Counter()
        fourgrams: Counter[str] = Counter()

        for tokens in self.tokenized_corpus:
            n = len(tokens)
            if n >= 2:
                for i in range(n - 1):
                    bigrams[f"{tokens[i]} {tokens[i + 1]}"] += 1
            if n >= 3:
                for i in range(n - 2):
                    trigrams[f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}"] += 1
            if n >= 4:
                for i in range(n - 3):
                    fourgrams[f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]} {tokens[i + 3]}"] += 1

        entropy = compute_shannon_entropy(self.word_freq)

        # Type-Token Ratio
        ttr = round(self.vocab_size / self.total_word_count, 5) if self.total_word_count else 0.0
        root_ttr = round(self.vocab_size / math.sqrt(self.total_word_count), 2) if self.total_word_count else 0.0

        return {
            "shannon_entropy": entropy,
            "type_token_ratio_ttr": ttr,
            "root_ttr": root_ttr,
            "top_unigrams": [{"word": w, "count": c} for w, c in top_unigrams],
            "top_bigrams": [{"ngram": g, "count": c} for g, c in bigrams.most_common(30)],
            "top_trigrams": [{"ngram": g, "count": c} for g, c in trigrams.most_common(20)],
            "top_fourgrams": [{"ngram": g, "count": c} for g, c in fourgrams.most_common(15)],
        }

    # =========================================================================
    # 4. RUSSIAN IT DOMAIN SLANG & TECH ENTITIES
    # =========================================================================
    def compute_domain_slang_analytics(self) -> DomainSlangAnalytics:
        """Detect and quantify authentic Russian IT slang and technology keywords."""
        slang_counts: Counter[str] = Counter()
        for w, c in self.word_freq.items():
            if w in RUSSIAN_IT_SLANG_TERMS:
                slang_counts[w] = c

        # Domain breakdown
        domain_counts = Counter(m.domain for m in self.messages)
        tag_counts: Counter[str] = Counter()
        for m in self.messages:
            for t in m.tags:
                tag_counts[t] += 1

        return {
            "slang_terms_detected_count": len(slang_counts),
            "top_slang_terms": [{"term": t, "count": c} for t, c in slang_counts.most_common(35)],
            "domain_message_distribution": {
                d: {
                    "count": count,
                    "percentage": round(count / self.total_messages * 100, 2),
                }
                for d, count in domain_counts.most_common()
            },
            "top_technical_tags": [{"tag": t, "count": c} for t, c in tag_counts.most_common(40)],
        }

    # =========================================================================
    # 5. SENTIMENT, EMOTIONALITY & CODE ANALYSIS
    # =========================================================================
    def compute_sentiment_and_syntax(self) -> SentimentAndSyntax:
        """Calculate sentiment, question ratio, and code presence."""
        texts = [m.text_clean for m in self.messages]
        sentiment_res = analyze_sentiment(texts)

        question_msgs = sum(1 for m in self.messages if m.is_question)

        # Code snippets detector
        code_snippets_count = 0
        code_markers = ["```", "def ", "class ", "SELECT ", "import ", "const ", "func ", "{", "}", "->"]
        for t in texts:
            if any(marker in t for marker in code_markers):
                code_snippets_count += 1

        return {
            "sentiment": sentiment_res,
            "questions_count": question_msgs,
            "questions_ratio_percentage": round(question_msgs / self.total_messages * 100, 2)
            if self.total_messages
            else 0.0,
            "code_snippets_count": code_snippets_count,
            "code_snippets_ratio_percentage": round(code_snippets_count / self.total_messages * 100, 2)
            if self.total_messages
            else 0.0,
        }

    # =========================================================================
    # 6. SOCIAL NETWORK & INFLUENCE CENTRALITY
    # =========================================================================
    def compute_social_network_analytics(self) -> SocialNetworkAnalytics:
        """Construct directed interaction network and compute influence centrality."""
        sna = SocialNetworkAnalyzer(reply_window_minutes=30)
        return cast(SocialNetworkAnalytics, sna.analyze(self.messages))

    # =========================================================================
    # 7. AUTHOR SIGNATURE KEY PHRASES (TF-IDF)
    # =========================================================================
    def compute_author_key_phrases(
        self, top_authors_count: int = 25, top_words_per_author: int = 5
    ) -> dict[str, list[str]]:
        """Identify distinctive signature vocabulary for the most active participants."""
        top_authors = sorted(self.author_messages.items(), key=lambda x: len(x[1]), reverse=True)[:top_authors_count]

        author_vocab: dict[str, list[str]] = {}
        for author, msgs in top_authors:
            if len(msgs) < 30:
                continue
            author_words = []
            for m in msgs:
                author_words.extend(self._tokenize_clean(m.text_clean))

            author_counter = Counter(author_words)
            scores = {}
            for w, cnt in author_counter.items():
                if cnt >= 2:
                    global_cnt = self.word_freq.get(w, 1)
                    # TF-IDF-like score: specificity to author * author frequency
                    spec = cnt / (global_cnt + 2)
                    scores[w] = spec * math.log(cnt + 1)

            sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_words_per_author]
            author_vocab[author] = [w for w, s in sorted_words]

        return author_vocab

    # =========================================================================
    # 8. TOPIC MODELING & LDA CLUSTERING
    # =========================================================================
    def compute_topic_clusters_lda(self, n_topics: int = 8) -> list[TopicCluster]:
        """Latent Dirichlet Allocation (LDA) topic modeling over message clusters."""
        if not HAS_SKLEARN or self.total_messages < 50:
            return []

        # Create author-thread aggregated documents for stable LDA
        docs: list[str] = []
        for _author, msgs in list(self.author_messages.items())[:200]:
            doc_text = " ".join(m.text_clean for m in msgs[:100])
            if len(doc_text.split()) > 20:
                docs.append(doc_text)

        if len(docs) < n_topics:
            return []

        try:
            vectorizer = CountVectorizer(
                max_df=0.6,
                min_df=2,
                max_features=5000,
                stop_words=list(settings.STOPWORDS_RU),
            )
            dtm = vectorizer.fit_transform(docs)
            lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=15)
            lda.fit(dtm)

            feature_names = vectorizer.get_feature_names_out()
            topics_result = []

            for topic_idx, topic in enumerate(lda.components_):
                top_features_ind = topic.argsort()[-10:][::-1]
                top_words = [feature_names[i] for i in top_features_ind]

                # Derive semantic label
                label = f"Topic {topic_idx + 1}: {', '.join(top_words[:4])}"
                topics_result.append(
                    {
                        "topic_id": topic_idx + 1,
                        "label": label,
                        "top_keywords": top_words,
                    }
                )

            return cast(list[TopicCluster], topics_result)
        except Exception as e:
            logger.warning(f"LDA topic clustering failed: {e}")
            return []

    # =========================================================================
    # 9. 8-YEAR LONGITUDINAL EVOLUTION (2018 - 2026)
    # =========================================================================
    def compute_longitudinal_trends(self) -> dict[int, LongitudinalTrend]:
        """Track tech topics and vocabulary shifts year-by-year across the 8-year dataset.

        Message counts cover the full corpus; tokenization (the expensive
        morphological pass) honours the constructor's NLP sample limit
        instead of re-tokenizing every message, and yearly vocabulary is
        accumulated as incremental Counters rather than token lists.
        """
        yearly_counters: dict[int, Counter[str]] = defaultdict(Counter)
        yearly_msg_counts: dict[int, int] = defaultdict(int)

        pairs = list(zip(self.messages, self.timestamps, strict=True))
        for _m, dt in pairs:
            if dt is not None:
                yearly_msg_counts[dt.year] += 1

        nlp_pairs = pairs
        if self.sample_limit_for_nlp and len(pairs) > self.sample_limit_for_nlp:
            nlp_pairs = pairs[: self.sample_limit_for_nlp]
        for m, dt in nlp_pairs:
            if dt is None:
                continue
            yearly_counters[dt.year].update(self._tokenize_clean(m.text_clean))

        evolution = {}
        for year in sorted(yearly_msg_counts.keys()):
            counter = yearly_counters.get(year, Counter())
            top_tech = [
                w
                for w, c in counter.most_common(40)
                if w in RUSSIAN_IT_SLANG_TERMS
                or w in settings.DOMAIN_TAXONOMY["ai_ml_nlp"]["keywords"]
                or w in settings.DOMAIN_TAXONOMY["backend_databases"]["keywords"]
                or w in settings.DOMAIN_TAXONOMY["devops_infra"]["keywords"]
            ]
            evolution[year] = {
                "message_count": yearly_msg_counts[year],
                "top_general_words": [w for w, c in counter.most_common(8)],
                "top_tech_keywords": top_tech[:8],
            }

        return cast(dict[int, LongitudinalTrend], evolution)

    # =========================================================================
    # 10. NOISE & DATA INTEGRITY METRICS
    # =========================================================================
    def compute_noise_and_quality(self) -> NoiseAndQuality:
        """Compute noise ratios, short message percentages, and cleanliness indicators."""
        short_msgs = sum(1 for m in self.messages if len(m.text_clean.strip()) < 20)
        empty_or_no_words = sum(1 for m in self.messages if len(m.text_clean.split()) == 0)
        high_emotion = sum(1 for m in self.messages if abs(m.sentiment_score) >= 2)

        return {
            "short_messages_under_20_chars": short_msgs,
            "short_messages_ratio_percentage": round(short_msgs / self.total_messages * 100, 2)
            if self.total_messages
            else 0.0,
            "empty_messages_count": empty_or_no_words,
            "empty_messages_ratio_percentage": round(empty_or_no_words / self.total_messages * 100, 2)
            if self.total_messages
            else 0.0,
            "high_emotion_messages_count": high_emotion,
            "high_emotion_ratio_percentage": round(high_emotion / self.total_messages * 100, 2)
            if self.total_messages
            else 0.0,
        }

    # =========================================================================
    # 11. COMMERCIAL READINESS & VALUATION SCORING
    # =========================================================================
    def compute_dataset_quality_score(self) -> DatasetQualityScore:
        """
        Calculates an objective dataset quality index (0-100) based on
        volume, author diversity, technical domain density, dialogue ratio, and Shannon entropy.
        """
        score = 0
        breakdown: QualityBreakdown = {
            "volume_score": 0,
            "author_diversity_score": 0,
            "technical_density_score": 0,
            "dialogue_continuity_score": 0,
            "lexical_diversity_score": 0,
            "pii_compliance_score": 0,
        }

        # 1. Dataset Volume (>300k msgs = 25 pts, >100k = 18 pts, >30k = 10 pts)
        if self.total_messages >= 300000:
            breakdown["volume_score"] = 25
        elif self.total_messages >= 100000:
            breakdown["volume_score"] = 18
        elif self.total_messages >= 30000:
            breakdown["volume_score"] = 10
        else:
            breakdown["volume_score"] = 5
        score += breakdown["volume_score"]

        # 2. Author Diversity (>2000 authors = 20 pts, >500 = 15 pts, >100 = 10 pts)
        author_count = len(self.authors)
        if author_count >= 2000:
            breakdown["author_diversity_score"] = 20
        elif author_count >= 500:
            breakdown["author_diversity_score"] = 15
        elif author_count >= 100:
            breakdown["author_diversity_score"] = 10
        else:
            breakdown["author_diversity_score"] = 5
        score += breakdown["author_diversity_score"]

        # 3. Technical Density & Domain Specificity
        domain_msgs = sum(1 for m in self.messages if m.domain != "general_tech_chat")
        tech_ratio = domain_msgs / self.total_messages if self.total_messages else 0
        if tech_ratio >= 0.35:
            breakdown["technical_density_score"] = 20
        elif tech_ratio >= 0.20:
            breakdown["technical_density_score"] = 15
        else:
            breakdown["technical_density_score"] = 10
        score += breakdown["technical_density_score"]

        # 4. Informative Continuity & Dialogue Ratio (Questions > 15%)
        questions = sum(1 for m in self.messages if m.is_question)
        q_ratio = questions / self.total_messages if self.total_messages else 0
        if q_ratio >= 0.15:
            breakdown["dialogue_continuity_score"] = 15
        else:
            breakdown["dialogue_continuity_score"] = 8
        score += breakdown["dialogue_continuity_score"]

        # 5. Shannon Lexical Diversity (Entropy > 10 = 10 pts)
        entropy = compute_shannon_entropy(self.word_freq)
        if entropy >= 10.0:
            breakdown["lexical_diversity_score"] = 10
        elif entropy >= 7.0:
            breakdown["lexical_diversity_score"] = 7
        else:
            breakdown["lexical_diversity_score"] = 3
        score += breakdown["lexical_diversity_score"]

        # 6. PII Scrubbing and Cleanliness Compliance (Standard 10 pts)
        breakdown["pii_compliance_score"] = 10
        score += breakdown["pii_compliance_score"]

        total_score = min(100, score)

        if total_score >= 85:
            tier = "High Diversity & Coverage (Category A)"
            desc = "Широкий технический охват и достаточный объем для доменного обучения языковых моделей."
        elif total_score >= 70:
            tier = "Moderate Quality (Category B)"
            desc = "Умеренный технический объем с выраженной специализацией."
        else:
            tier = "Baseline (Category C)"
            desc = "Базовый уровень, требуется расширение выборки."

        return {
            "total_score": total_score,
            "max_score": 100,
            "score_breakdown": breakdown,
            "quality_tier": tier,
            "tier_description": desc,
        }

    # =========================================================================
    # 12. MASTER REPORT EXECUTION & EXPORT
    # =========================================================================
    def run_full_analysis(self) -> FullAnalysisReport:
        """Execute complete suite of analytical evaluations and return dictionary report."""
        logger.info("Executing comprehensive analytics suite...")

        report: FullAnalysisReport = {
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "engine_version": "1.0.0-OpenSource",
                "total_messages_analyzed": self.total_messages,
            },
            "volume_statistics": self.compute_volume_statistics(),
            "temporal_dynamics": self.compute_temporal_dynamics(),
            "lexical_analytics": self.compute_lexical_analytics(),
            "domain_slang_analytics": self.compute_domain_slang_analytics(),
            "sentiment_and_syntax": self.compute_sentiment_and_syntax(),
            "social_network": self.compute_social_network_analytics(),
            "author_signature_phrases": self.compute_author_key_phrases(),
            "topic_clusters_lda": self.compute_topic_clusters_lda(),
            "longitudinal_evolution_8_years": self.compute_longitudinal_trends(),
            "noise_and_quality": self.compute_noise_and_quality(),
            "quality_and_readiness": self.compute_dataset_quality_score(),
        }

        return report
