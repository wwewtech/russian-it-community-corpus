"""
Streamlit Web Data Studio & Analytics Dashboard for Russian IT Community Corpus.

The pure data-handling helpers live in :mod:`app_helpers` so they are
unit-testable without spinning up a Streamlit runtime. The functions
defined here are thin Streamlit-aware wrappers around those helpers.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app_helpers import (
    DEFAULT_PARQUET_ROWS,
    adversarial_summary,
    derive_pii_verdict,
    filter_messages,
    filter_sft,
    format_metric_int,
    format_tokens_millions,
    leak_breakdown,
)
from app_helpers import (
    load_dashboard_metrics as _load_dashboard_metrics,
)
from app_helpers import (
    load_json_file as _load_json_file,
)
from app_helpers import (
    load_jsonl_sample as _load_jsonl_sample,
)
from app_helpers import (
    load_markdown_file as _load_markdown_file,
)
from app_helpers import (
    load_parquet_sample as _load_parquet_sample,
)
from ricc.observability import maybe_start_metrics_server

# Configure Streamlit page
st.set_page_config(
    page_title="Russian IT Community Data Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Prometheus metrics endpoint for the ServiceMonitor
# (deploy/k8s/data-studio-servicemonitor.yaml). Port is env-configurable
# (RICC_METRICS_PORT, default 9090); the helper is a no-op-safe wrapper
# that survives Streamlit reruns and never crashes the app on a bound port.
_metrics_port = int(os.getenv("RICC_METRICS_PORT", "9090"))
maybe_start_metrics_server(_metrics_port)

# Paths
BASE_DIR = Path(__file__).resolve().parent
PARQUET_DIR = BASE_DIR / "dataset_output" / "parquet"
JSONL_DIR = BASE_DIR / "dataset_output" / "jsonl"
REPORTS_DIR = BASE_DIR / "reports"


# Bounded caches: without ttl/max_entries the dashboard kept the first
# version of every report/parquet sample forever (stale KPIs after a
# rebuild) and grew without bound across file arguments.
@st.cache_data(show_spinner=False, ttl=300, max_entries=32)
def load_parquet_sample(file_name: str, max_rows: int = DEFAULT_PARQUET_ROWS) -> pd.DataFrame:
    """Cached wrapper around :func:`app_helpers.load_parquet_sample`."""
    return _load_parquet_sample(PARQUET_DIR, file_name, max_rows=max_rows)


@st.cache_data(show_spinner=False, ttl=300, max_entries=32)
def load_json_file(file_path: Path) -> dict[str, Any]:
    """Cached wrapper around :func:`app_helpers.load_json_file`."""
    return _load_json_file(file_path)


@st.cache_data(show_spinner=False, ttl=300, max_entries=32)
def load_markdown_file(file_path: Path) -> str:
    """Cached wrapper around :func:`app_helpers.load_markdown_file`."""
    return _load_markdown_file(file_path)


@st.cache_data(show_spinner=False, ttl=300, max_entries=8)
def load_dpo_sample(max_rows: int = 200) -> list[dict[str, Any]]:
    """Cached DPO pairs sample — avoids re-reading JSONL on every rerun."""
    return _load_jsonl_sample(JSONL_DIR / "dpo_preference_pairs.jsonl", max_lines=max_rows)


@st.cache_data(show_spinner=False, ttl=60, max_entries=4)
def get_dashboard_metrics() -> dict[str, Any]:
    """Cached dashboard KPI metrics read from reports/ and lora_adapters/."""
    return _load_dashboard_metrics(REPORTS_DIR, BASE_DIR / "lora_adapters")


_DASHBOARD_METRICS = get_dashboard_metrics()


# Navigation Constants
NAV_MAIN = "Главная и метрики"
NAV_MESSAGES = "Просмотр сообщений"
NAV_SFT_DPO = "Диалоговая студия SFT и DPO"
NAV_CHAT = "Чат с LoRA-адаптером"
NAV_RAG = "База знаний RAG"
NAV_PII = "Проверка деидентификации"
NAV_RADAR = "Технологический радар"
NAV_BENCHMARK = "Доменный бенчмарк"
NAV_DOCS = "Документация и отчёты"

# Sidebar Header
st.sidebar.title("RICC Studio")
st.sidebar.caption("Russian IT Community Corpus · 2017–2026")
st.sidebar.markdown("---")

# Navigation
nav = st.sidebar.radio(
    "Разделы платформы:",
    [
        NAV_MAIN,
        NAV_MESSAGES,
        NAV_SFT_DPO,
        NAV_CHAT,
        NAV_RAG,
        NAV_PII,
        NAV_RADAR,
        NAV_BENCHMARK,
        NAV_DOCS,
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Метрики RICC:**\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['cleaned_messages'], sep=' ')}** чистых сообщений\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['unique_authors'], sep=' ')}** участников\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['sft_dialogues'], sep=' ')}** SFT диалогов\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['rag_chunks'], sep=' ')}** RAG чанков\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['dpo_pairs'], sep=' ')}** DPO пар\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['local_adapters'])}** LoRA адаптеров\n"
    f"- **{format_metric_int(_DASHBOARD_METRICS['community_nodes'])} community nodes** анонимизировано"
)

# =============================================================================
# 1. ГЛАВНАЯ И ОБЩИЕ МЕТРИКИ
# =============================================================================
if nav == NAV_MAIN:
    st.title("RICC: Russian IT Community Corpus")
    st.caption("Платформа подготовки данных и дообучения языковых моделей · 2017–2026")
    st.markdown(
        "Высокопроизводительный конвейер данных, деидентификации, реконструкции диалогов "
        "и мультиформатной подготовки обучающих выборок для современных LLM."
    )

    # Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всего сообщений", format_metric_int(_DASHBOARD_METRICS["cleaned_messages"]), "2017–2026")
    col2.metric("Уникальных участников", format_metric_int(_DASHBOARD_METRICS["unique_authors"]), "Псевдонимизировано")
    col3.metric("Объём BPE токенов", format_tokens_millions(_DASHBOARD_METRICS["total_tokens"]), "Tiktoken / BPE")
    col4.metric("SFT Диалогов", format_metric_int(_DASHBOARD_METRICS["sft_dialogues"]), "Multi-turn")

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Экспортированные ML датасеты")
        pq_details = _DASHBOARD_METRICS["parquet_details"]
        jl_details = _DASHBOARD_METRICS["jsonl_details"]

        def _jl_lines(name: str) -> str:
            val = jl_details.get(name, {}).get("valid_lines")
            return format_metric_int(val if isinstance(val, int) else None)

        st.markdown(
            f"""
            - **`full_clean_messages.parquet`**: {format_metric_int(_DASHBOARD_METRICS["cleaned_messages"])} сообщений
            - **`sft_dialogues.parquet`**: {format_metric_int(_DASHBOARD_METRICS["sft_dialogues"])} многоходовых диалогов
            - **`rag_knowledge_base.parquet`**: {format_metric_int(_DASHBOARD_METRICS["rag_chunks"])} чанков базы знаний
            - **`sft_openai_messages.jsonl`**: {_jl_lines("sft_openai_messages.jsonl")} записей ChatML
            - **`sft_alpaca_format.jsonl`**: {_jl_lines("sft_alpaca_format.jsonl")} пар инструкций
            - **`sft_sharegpt_format.jsonl`**: {_jl_lines("sft_sharegpt_format.jsonl")} записей ShareGPT
            - **`rag_chunks_kb.jsonl`**: {_jl_lines("rag_chunks_kb.jsonl")} документов для Vector DB
            - **`dpo_preference_pairs.jsonl`**: {format_metric_int(_DASHBOARD_METRICS["dpo_pairs"])} пар предпочтений
            """
        )

    with col_b:
        st.subheader("Аудит безопасности и комплаенса")
        val_data = load_json_file(REPORTS_DIR / "validation_results.json")
        # The red-team suite writes reports/pii_validation_report.json
        # (see Makefile `audit` target and ricc/validation/pii_redteam.py).
        # `zero_pii_audit_certificate.json` is kept as a legacy fallback only.
        cert_data = load_json_file(REPORTS_DIR / "pii_validation_report.json")
        if not cert_data:
            cert_data = load_json_file(REPORTS_DIR / "zero_pii_audit_certificate.json")

        # Delegate the verdict / breakdown maths to :mod:`app_helpers`
        # so the same logic is covered by ``tests/test_app.py`` and a
        # regression here can never silently flip the PASSED banner
        # back to the previous permissive ``or`` short-circuit.
        is_passed, total_leaks, sampled_count = derive_pii_verdict(val_data, cert_data)
        breakdown = leak_breakdown(cert_data, val_data)
        adv_passed, adv_total, adv_rate = adversarial_summary(cert_data)

        if is_passed:
            st.success("**Zero-PII Verification Status: PASSED**")
        else:
            st.error(f"**Zero-PII Verification Status: AUDIT REQUIRED ({total_leaks} leaks detected)**")

        st.write(f"- Проверено случайных сообщений: **{sampled_count:,}**")
        st.write(f"- Утечек телефонов: **{breakdown['phones']}**")
        st.write(f"- Утечек email: **{breakdown['emails']}**")
        st.write(f"- Утечек API-токенов/ключей: **{breakdown['api_keys']}**")
        st.write(f"- Утечек криптокошельков: **{breakdown['crypto_wallets']}**")
        if adv_total == 0:
            st.warning("Adversarial-отчёт отсутствует — стресс-тесты деидентификации не подтверждены.")
        else:
            st.write(f"- Стресс-тесты деидентификации (NER + падежи): **{adv_passed}/{adv_total} ({adv_rate:.1f}%)**")

# =============================================================================
# 2. ИССЛЕДОВАТЕЛЬ ДАТАСЕТА (EXPLORER)
# =============================================================================
elif nav == NAV_MESSAGES:
    st.title(f"Исследователь корпуса сообщений ({format_metric_int(_DASHBOARD_METRICS['cleaned_messages'])})")

    df = load_parquet_sample("full_clean_messages.parquet", max_rows=10000)

    if df.empty:
        st.warning("Датасет Parquet не найден. Запустите `python main.py` для генерации.")
    else:
        # Search & Filter Controls
        col1, col2, col3 = st.columns([2, 1, 1])
        search_query = col1.text_input("Поиск по тексту сообщения:", "")
        domains = ["Все домены"] + sorted(list(df["domain"].unique()))
        selected_domain = col2.selectbox("Фильтр по домену:", domains)
        is_q_only = col3.checkbox("Только вопросы (?)", False)

        filtered_df = filter_messages(
            df,
            search_query=search_query,
            selected_domain=selected_domain,
            is_q_only=is_q_only,
        )

        st.caption(f"Найдено записей в выборке: **{len(filtered_df):,}**")
        st.dataframe(
            filtered_df[
                ["msg_id", "timestamp", "author_anon", "domain", "text_clean", "token_count_approx", "sentiment_score"]
            ],
            use_container_width=True,
            height=500,
        )

# =============================================================================
# 3. SFT & DPO ДИАЛОГОВАЯ СТУДИЯ
# =============================================================================
elif nav == NAV_SFT_DPO:
    st.title("SFT & DPO Диалоговая Студия")

    tab1, tab2 = st.tabs(
        [
            f"Multi-Turn SFT Диалоги ({format_metric_int(_DASHBOARD_METRICS['sft_dialogues'])})",
            f"DPO Пары Предпочтений ({format_metric_int(_DASHBOARD_METRICS['dpo_pairs'])})",
        ]
    )

    with tab1:
        sft_df = load_parquet_sample("sft_dialogues.parquet", max_rows=2000)
        if sft_df.empty:
            st.warning("SFT Parquet не найден.")
        else:
            col1, col2 = st.columns(2)
            min_q = col1.slider("Минимальный скор качества:", 1.0, 5.0, 3.0, 0.5)
            min_turns = col2.slider("Минимум реплик в диалоге:", 2, 10, 2)

            filtered_sft = filter_sft(sft_df, min_quality=min_q, min_turns=min_turns)
            st.caption(f"Отобрано диалогов: **{len(filtered_sft):,}**")

            if not filtered_sft.empty:

                def _format_dialogue_option(i: int) -> str:
                    row = filtered_sft.iloc[i]
                    return (
                        f"Диалог #{row['thread_id']} | Домен: {row['topic_domain']} | "
                        f"Качество: {row['quality_score']}| Ходов: {row['turn_count']}"
                    )

                selected_idx = st.selectbox(
                    "Выберите диалог для просмотра:",
                    range(len(filtered_sft)),
                    format_func=_format_dialogue_option,
                )

                selected_dialogue = filtered_sft.iloc[selected_idx]
                st.markdown(
                    f"### Ветка диалога #{selected_dialogue['thread_id']} (Теги: `{', '.join(selected_dialogue['topic_tags'])}`)"
                )

                for turn in selected_dialogue["messages"]:
                    role = turn.get("role", "user")
                    author = turn.get("author", "Developer")
                    content = turn.get("content", "")

                    if role == "user":
                        with st.chat_message("user", avatar=""):
                            st.markdown(f"**{author} (User):**")
                            st.write(content)
                    else:
                        with st.chat_message("assistant", avatar=""):
                            st.markdown(f"**{author} (Assistant / Expert):**")
                            st.write(content)

    with tab2:
        dpo_samples = load_dpo_sample(200)
        if not dpo_samples:
            st.warning("DPO датасет не найден.")
        else:
            st.caption(f"Загружено DPO пар: **{len(dpo_samples):,}**")
            dpo_idx = st.selectbox(
                "Выберите пару предпочтений:",
                range(len(dpo_samples)),
                format_func=lambda i: f"Промпт #{i + 1}: {dpo_samples[i]['prompt'][:60]}...",
            )

            pair = dpo_samples[dpo_idx]
            st.markdown(f"#### Промпт / Вопрос пользователя:\n> {pair['prompt']}")

            col_chosen, col_rejected = st.columns(2)
            with col_chosen:
                st.success(f"**CHOSEN (Выбранный ответ, Скор: {pair.get('chosen_quality', 'N/A')})**")
                st.write(pair["chosen"])
            with col_rejected:
                st.error(f"**REJECTED (Отклоненный ответ, Скор: {pair.get('rejected_quality', 'N/A')})**")
                st.write(pair["rejected"])

# =============================================================================
# 3b. ЧАТ С LORA-АДАПТЕРОМ
# =============================================================================
elif nav == NAV_CHAT:
    import chat_ui

    st.title("Чат с LoRA-адаптером (RICC Zoo)")
    st.caption(
        "Инференс локального адаптера на GPU хоста. Политика обучения: только адаптеры с "
        "полной эпохой публикуются как финальные; PARTIAL-адаптеры помечены в интерфейсе."
    )

    adapter_ids = chat_ui.list_chat_adapters(BASE_DIR)
    if not adapter_ids:
        st.warning("Адаптеры не найдены в lora_adapters/ — запустите обучение (python -m ricc.lora.batch_train_zoo).")
    else:
        # Policy-compliant adapter is the recommended default partner.
        default_idx = (
            adapter_ids.index(chat_ui.POLICY_COMPLIANT_DEFAULT)
            if chat_ui.POLICY_COMPLIANT_DEFAULT in adapter_ids
            else 0
        )
        selected_adapter = st.selectbox("Адаптер:", adapter_ids, index=default_idx)

        summary = chat_ui.adapter_summary(BASE_DIR, selected_adapter)
        with st.sidebar:
            st.markdown("---")
            st.subheader("Провенанс адаптера")
            if summary["base_model"]:
                st.write(f"База: `{summary['base_model']}`")
            if summary["actual_steps"] is not None:
                st.write(f"Шаги: {summary['actual_steps']} / {summary['required_steps']} (полная эпоха)")
                coverage = summary["corpus_coverage_pct"]
                if coverage is not None:
                    st.progress(min(100.0, float(coverage)) / 100.0, text=f"Coverage корпуса: {coverage}%")
            if summary["compliant"]:
                st.success("Соответствует политике обучения (полная эпоха)")
            elif summary["actual_steps"] is not None:
                st.warning("PARTIAL: неполный прогон — демо, не финальный адаптер")
            else:
                st.info("training_meta.json отсутствует — legacy-адаптер до policy-gate")

        # Model choice follows the adapter's recorded base model when known.
        model_default = summary["base_model"] or "Qwen/Qwen2.5-0.5B-Instruct"
        model_name = st.text_input("Базовая модель (HF id):", value=model_default)

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # Render the conversation so far.
        for turn in st.session_state.chat_history:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])

        prompt = st.chat_input("Ваш технический вопрос сообществу:")
        if prompt:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Генерация ответа..."):
                    try:
                        reply = chat_ui.generate_reply(
                            query=prompt,
                            history=st.session_state.chat_history[:-1],
                            model_name=model_name,
                            adapter_id=selected_adapter,
                        )
                    except Exception as exc:  # noqa: BLE001 — the UI must show the error, not crash
                        # Never render the raw exception to users: loader
                        # messages can carry local paths and internal
                        # details. Log server-side with a correlation id.
                        import logging
                        import uuid

                        correlation_id = uuid.uuid4().hex[:8]
                        logging.getLogger(__name__).error(
                            "chat inference failed [%s]: %s", correlation_id, exc, exc_info=True
                        )
                        reply = (
                            "**Ошибка инференса.** "
                            f"Код ошибки: `{correlation_id}`. "
                            "Попробуйте позже или выберите другую модель."
                        )
                st.markdown(reply)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

        if st.button("Очистить историю"):
            st.session_state.chat_history = []
            st.rerun()

# =============================================================================
# 4. БАЗА ЗНАНИЙ RAG И СЕМАНТИЧЕСКИЙ ПОИСК
# =============================================================================
elif nav == NAV_RAG:
    st.title(f"Корпоративная база знаний RAG ({format_metric_int(_DASHBOARD_METRICS['rag_chunks'])} Чанков)")
    st.markdown("Структурированный архив практического опыта IT-сообщества с поддержкой семантического поиска.")

    rag_df = load_parquet_sample("rag_knowledge_base.parquet", max_rows=5000)

    if rag_df.empty:
        st.warning("RAG Parquet не найден.")
    else:
        search_kw = st.text_input(
            "Введите запрос для поиска по базе знаний (напр. 'FastAPI vs Django', 'Stripe платежи', 'DeepSeek VRAM'):",
            "FastAPI",
        )

        if search_kw:
            matches = rag_df[rag_df["content"].str.contains(search_kw, case=False, na=False, regex=False)]
            st.caption(f"Найдено релевантных чанков: **{len(matches):,}**")

            for _idx, row in matches.head(5).iterrows():
                with st.expander(
                    f"{row['title']} | Домен: {row['topic_domain']} | Дата: {row['date_range']}", expanded=True
                ):
                    st.markdown(
                        f"**ID чанка:** `{row['chunk_id']}` | **Токенов:** `{row['token_count']}` | **Участников:** `{row['participants_count']}`"
                    )
                    st.text(row["content"])

# =============================================================================
# 5. ZERO-PII ПЕСОЧНИЦА ДЕИДЕНТИФИКАЦИИ
# =============================================================================
elif nav == NAV_PII:
    st.title("Zero-PII Песочница деидентификации в реальном времени")
    st.markdown(
        "Протестируйте двухконтурный движок деидентификации (RegEx + Natasha NER + Морфологические склонения имен)."
    )

    default_test_text = (
        "Привет, Максим! Меня зовут Денис. Мой номер телефона +7 (999) 123-45-67, "
        "а рабочий email — denis.dev@company.ru. Оплату за сервер Hetzner переведи на USDT "
        "TRC20 кошелек TLsV52sRDL79HXGGm9yzwKibb6BeruhUzy или на Ethereum 0x71C7656EC7ab88b098defB751B7401B5f6d8976F. "
        "Вот ключ от OpenAI: sk-proj-1234567890abcdef1234567890abcdef. Спроси у Алексея Смирнова про PostgreSQL и Docker."
    )

    user_input = st.text_area(
        "Введите текст, содержащий персональные данные, телефоны, ключи или имена:", default_test_text, height=150
    )

    if st.button("Выполнить Zero-PII Очистку", type="primary"):
        from ricc.pii.deep_anonymizer import DeepPIIAnonymizer

        anonymizer = DeepPIIAnonymizer(enable_ner=True)
        anonymizer.name_forms_to_mask.update(
            ["максим", "максима", "максиму", "денис", "дениса", "денису", "алексей", "алексея", "смирнов", "смирнова"]
        )
        anonymizer._recompile_name_patterns()

        cleaned_res = anonymizer.scrub_text(user_input)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Исходный текст:")
            st.code(user_input, language="markdown")
        with col2:
            st.markdown("### Очищенный Zero-PII текст:")
            st.code(cleaned_res, language="markdown")

        st.markdown("### Обнаруженные и замаскированные сущности:")
        st.json(dict(anonymizer.stats))

# =============================================================================
# 6. ТЕХНОЛОГИЧЕСКИЙ РАДАР И ТРЕНДЫ
# =============================================================================
elif nav == NAV_RADAR:
    st.title("Технологический радар и 8-летние тренды (2018–2026)")

    analytics = load_json_file(REPORTS_DIR / "analytics_summary.json")
    if not analytics:
        st.warning("Аналитический отчет не найден. Запустите `python cli.py analyze`.")
    else:
        t_data = analytics.get("temporal_dynamics", {})
        s_data = analytics.get("domain_slang_analytics", {})

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("⏰ Распределение активности по часам суток (0–23)")
            hourly = t_data.get("hourly_distribution", {})
            if hourly:
                chart_data = pd.DataFrame(list(hourly.items()), columns=["Час", "Сообщений"]).set_index("Час")
                st.bar_chart(chart_data)

        with col2:
            st.subheader("Динамика сообщений по годам (2018–2026)")
            yearly = t_data.get("yearly_volume", {})
            if yearly:
                y_data = pd.DataFrame(list(yearly.items()), columns=["Год", "Сообщений"]).set_index("Год")
                st.line_chart(y_data)

        st.subheader("Топ сленговых технических терминов сообщества")
        slang_list = s_data.get("top_slang_terms", [])[:20]
        if slang_list:
            slang_df = pd.DataFrame(slang_list).set_index("term")
            st.bar_chart(slang_df)

# =============================================================================
# 7. ДОМЕННЫЙ БЕНЧМАРК (100 ВОПРОСОВ)
# =============================================================================
elif nav == NAV_BENCHMARK:
    st.title("Доменный бенчмарк оценки моделей (100 контрольных вопросов)")
    st.markdown(
        "Специализированный бенчмарк по Backend, AI/ML, DevOps, Fintech и Frontend для сравнительного тестирования LLM."
    )

    bench_data = load_json_file(REPORTS_DIR / "domain_benchmark_100.json")
    if not bench_data:
        st.warning("Файл бенчмарка не найден. Запустите `python cli.py benchmark`.")
    else:
        df_bench = pd.DataFrame(bench_data)
        dom_filter = st.selectbox("Фильтр по категории:", ["Все категории"] + sorted(list(df_bench["domain"].unique())))

        if dom_filter != "Все категории":
            df_bench = df_bench[df_bench["domain"] == dom_filter]

        st.dataframe(df_bench[["id", "domain", "query", "eval_focus"]], use_container_width=True, height=600)

# =============================================================================
# 8. БЕЛЫЕ КНИГИ И DATASET CARD
# =============================================================================
elif nav == NAV_DOCS:
    st.title("Документация, Отчёты и Каталог Моделей")

    report_type = st.radio(
        "Выберите документ для просмотра:",
        [
            "Dataset Card (Hugging Face)",
            "Model Card (Hugging Face)",
            "LoRA Model Zoo Catalog",
        ],
        horizontal=True,
    )

    if report_type == "Dataset Card (Hugging Face)":
        st.markdown(load_markdown_file(REPORTS_DIR / "DATASET_AND_ANALYTICS.md"))
    elif report_type == "Model Card (Hugging Face)":
        st.markdown(load_markdown_file(REPORTS_DIR / "HF_MODEL_CARD.md"))
    elif report_type == "LoRA Model Zoo Catalog":
        st.markdown(load_markdown_file(REPORTS_DIR / "LORA_MODEL_ZOO.md"))
