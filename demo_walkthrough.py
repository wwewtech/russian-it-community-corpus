"""
Interactive Demonstration & Tutorial Walkthrough for Russian IT Community Data Platform.
Run: python demo_walkthrough.py [--query TEXT] [--limit N] [--full]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

if sys.platform == "win32":
    _reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(_reconfigure):
        _reconfigure(encoding="utf-8")

from ricc.pii.deep_anonymizer import DeepPIIAnonymizer
from ricc.validation.benchmark import BenchmarkRunner

BASE_DIR = Path(__file__).resolve().parent
PARQUET_DIR = BASE_DIR / "dataset_output" / "parquet"
JSONL_DIR = BASE_DIR / "dataset_output" / "jsonl"
REPORTS_DIR = BASE_DIR / "reports"

# Must stay in sync with the sandbox list in app.py (PII tab) — both feed
# the same DeepPIIAnonymizer demo names through all Russian cases.
DEMO_NAME_FORMS = [
    "максим",
    "максима",
    "максиму",
    "денис",
    "дениса",
    "денису",
    "алексей",
    "алексея",
    "смирнов",
    "смирнова",
]


# Hard cap on rows materialised by the demo, even for --full: the old
# 2-billion-row "batch" tried to materialise entire parquet files.
DEMO_ROW_CAP = 200_000
_BATCH_ROWS = 65_536


def read_parquet_head(path: Path, n: int, columns: list[str] | None = None) -> tuple[pd.DataFrame, int]:
    """Return ``(head_df, total_rows)`` without loading the whole file.

    Total row count comes from the Parquet footer metadata; rows are
    collected in bounded batches (never one giant batch) up to ``n``.
    """
    import pyarrow.parquet as pq

    total = pq.read_metadata(path).num_rows
    if total == 0:
        return pd.DataFrame(), 0
    pf = pq.ParquetFile(path)
    frames: list[pd.DataFrame] = []
    collected = 0
    for batch in pf.iter_batches(batch_size=min(_BATCH_ROWS, n), columns=columns):
        frame = batch.to_pandas()
        frames.append(frame)
        collected += len(frame)
        if collected >= n:
            break
    if not frames:
        return pd.DataFrame(), total
    return pd.concat(frames, ignore_index=True).head(n), total


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"{title}")
    print("=" * 80)


def demo_sft_loading(limit: int) -> bool:
    print_section("1. ДЕМОНСТРАЦИЯ ЗАГРУЗКИ SFT ДИАЛОГОВ")
    sft_path = PARQUET_DIR / "sft_dialogues.parquet"
    if not sft_path.exists():
        print(f"Файл {sft_path} не найден — раздел пропущен.")
        return False
    df, total = read_parquet_head(sft_path, max(limit, 5))
    if df.empty:
        print("Parquet пуст — нечего показать.")
        return False
    print(f"SFT Parquet содержит {total:,} диалогов (показан 1 пример из первых {len(df):,}).")
    sample = df.iloc[0]
    print(f"\nПример диалога #{sample['thread_id']}:")
    print(f"Домен: {sample['topic_domain']} | Теги: {sample['topic_tags']} | Скор качества: {sample['quality_score']}")
    print("-" * 50)
    for msg in sample["messages"][:4]:
        role = msg.get("role", "user")
        author = msg.get("author", "Dev")
        text = msg.get("content", "")
        print(f"[{role.upper()} - {author}]:\n{text}\n")
    return True


def demo_rag_search(query: str, limit: int) -> bool:
    print_section("2. ДЕМОНСТРАЦИЯ ПОИСКА ПО БАЗЕ ЗНАНИЙ RAG")
    rag_path = PARQUET_DIR / "rag_knowledge_base.parquet"
    if not rag_path.exists():
        print(f"Файл {rag_path} не найден — раздел пропущен.")
        return False
    df, total = read_parquet_head(
        rag_path, limit, columns=["chunk_id", "title", "content", "date_range", "topic_domain"]
    )
    print(f"База знаний RAG содержит {total:,} документов (поиск по первым {len(df):,}).")
    matches = df[df["content"].str.contains(query, case=False, na=False, regex=False)].head(2)
    print(f"\nПоисковый запрос: '{query}' -> Найдено {len(matches)} релевантных кейсов:")
    for _idx, row in matches.iterrows():
        print(f"\n[Чанк {row['chunk_id']}] {row['title']} ({row['date_range']})")
        print(row["content"][:300] + "...\n")
    return True


def demo_deep_pii() -> None:
    print_section("3. ДЕМОНСТРАЦИЯ ГЛУБОКОЙ ZERO-PII ДЕИДЕНТИФИКАЦИИ")
    anonymizer = DeepPIIAnonymizer(enable_ner=True)
    anonymizer.name_forms_to_mask.update(DEMO_NAME_FORMS)
    anonymizer._recompile_name_patterns()

    raw_sample = (
        "Привет, Максим! Меня зовут Денис. Мой телефон +7 (999) 123-45-67, "
        "почта denis@mail.ru, кошелек USDT TRC20: TLsV52sRDL79HXGGm9yzwKibb6BeruhUzy. "
        "Ключ OpenAI: sk-proj-1234567890abcdef1234567890abcdef. Спроси у Алексея Смирнова про Docker и FastAPI."
    )
    print(f"ИСХОДНЫЙ ТЕКСТ:\n{raw_sample}\n")
    cleaned = anonymizer.scrub_text(raw_sample)
    print(f"ОЧИЩЕННЫЙ ZERO-PII ТЕКСТ:\n{cleaned}\n")


def demo_benchmark() -> None:
    print_section("4. ДЕМОНСТРАЦИЯ ДОМЕННОГО БЕНЧМАРКА (100 ВОПРОСОВ)")
    bench = BenchmarkRunner()
    print(f"Бенчмарк содержит {len(bench.questions)} вопросов по 5 направлениям:")
    for q in bench.questions[:3]:
        print(f"[{q['id']}] ({q['domain']}): {q['query']}")
        print(f"   Фокус оценки: {q['eval_focus']}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="RICC interactive data platform walkthrough")
    parser.add_argument("--query", default="FastAPI", help="RAG demo search query (literal substring)")
    parser.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="How many leading parquet rows to materialise for the SFT/RAG demos",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=f"Materialise up to the demo cap of {DEMO_ROW_CAP:,} leading rows (batched, bounded)",
    )
    args = parser.parse_args()
    limit = DEMO_ROW_CAP if args.full else max(args.limit, 5)

    print("\nЗАПУСК ИНТЕРАКТИВНОЙ ДЕМОНСТРАЦИИ DATA PLATFORM")
    skipped: list[str] = []
    if not demo_sft_loading(limit):
        skipped.append("SFT (dataset_output/parquet/sft_dialogues.parquet missing or empty)")
    if not demo_rag_search(args.query, limit):
        skipped.append("RAG (dataset_output/parquet/rag_knowledge_base.parquet missing)")
    demo_deep_pii()
    demo_benchmark()
    print("\n" + "=" * 80)
    if skipped:
        print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА С ПРОПУСКАМИ:")
        for name in skipped:
            print(f"  - ПРОПУЩЕНО: {name}")
        print("Запустите основной pipeline (python main.py), затем повторите демо.")
        print("=" * 80 + "\n")
        return 1
    print("ДЕМОНСТРАЦИЯ УСПЕШНО ЗАВЕРШЕНА!")
    print("Запустите Web Data Studio: streamlit run app.py")
    print("=" * 80 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
