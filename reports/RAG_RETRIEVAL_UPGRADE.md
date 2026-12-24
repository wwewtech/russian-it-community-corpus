# RAG retrieval upgrade: benchmark, BM25 hybrid retriever, speed 7.7 s → 0.017 s

**Дата:** 2026-12-24 · **Версия:** v12.5.1 (доп. проверки и исправления поверх v12.5.0) · **Статус:** готово к публикации

## Коротко

- Построен **золотой бенчмарк ретривала из самого корпуса**: вопрос из чата и чанк(и) с
  прямым ответом на него, в отдельных чанках. Два набора: `root` (425 вопросов,
  вопрос = корень треда, поэтому его текст присутствует в `title` каждого чанка —
  **title-visible**) и `followup` (5 051 вопрос-реплика, текст вопроса **не** в
  заголовке — неликовый набор). У каждого item теперь **уникальный id**:
  `ragq_<thread>` при одном вопросе в треде и `ragq_<thread>_<k>` при нескольких
  (в v12.5.0 у 2 753 follow-up items из 993 тредов id повторялись — исправлено,
  baseline-выборка перепривязана по тексту вопроса и gold).
- Измерен текущий пайплайн: медиана **7.71 с/запрос** (p90 9.28 с; 54.6 мин на 425
  запросов), strict recall@10 **11.3%** на root, **5.0%** на 60-вопросной выборке
  follow-up. Заявленные в постановке «20–30 секунд» **не подтвердились** — измерено
  7.7 с; это всё равно на 2–3 порядка медленнее нового ретривера.
- Реализован **BM25 + лексический re-rank + forward thread expansion**:
  глобальный разреженный индекс по `title + content`, top-500 кандидатов,
  lexical-переранжирование (та же формула, что была в старом коде), затем
  чанк-ответ `i+1` из того же треда вставляется сразу за вопросом.
- **Скорость:** медиана **17–21 мс/запрос** (разброс между прогонами; root — 20.8 мс
  без раскрытия и 18.1 мс с ним, followup5051 — 17.9/19.2 мс), 425 запросов —
  **7.8–10.2 с** вместо 54.6 мин, 5 051 запрос — 93–104 с. Индекс строится один раз
  (~27 с) и кэшируется; загрузка из кэша ~0.75–1.5 с.
- **Качество:** root (title-visible) 11.3% → **82.4%** без раскрытия и **95.5%** с
  раскрытием (McNemar: 0 улучшений у baseline, 302/358 у нового, p≈0). На
  неликовом follow-up без раскрытия прирост мал и **статистически не значим**
  (3.3% vs 5.0%, p=1.0), с раскрытием — **66.7%** (60 вопросов), **71.8%**
  (1 000), **71.6%** (5 051). Основная часть выигрыша — **раскрытие треда**, а не
  магия BM25; это раскрыто ниже.
- **Честное сравнение «раскрытие vs раскрытие»** (теперь зафиксировано в JSON и
  пересчитывается тестом): baseline + то же forward-раскрытие даёт **92.9%** на
  root и **65.0%** на followup60. Новый ретривер с раскрытием лучше на root
  (95.5% vs 92.9%; McNemar a_only=2, b_only=13, **p=0.0074** — значимо, но набор
  title-visible) и **не отличается** на неликовом followup60 (66.7% vs 65.0%;
  a_only=3, b_only=4, **p=1.0**).
- **Dense (e5-small) проверен и отвергнут:** recall@10 2.1% на root, 0/60 на
  follow-up, 892 с на построение эмбеддингов, 531 МБ, 930 с на 425 запросов.
  BM25+dense (dense-переранжирование кандидатов BM25, честный прогон без
  question-chunk) — **7.3–9.4%** на root, то есть ниже, чем BM25+lexical (82.4%).
  В поставку не входит. «Гибрид» в поставке = **BM25 + lexical re-rank +
  thread expansion**, не BM25+dense.

## 1. Бенчмарк

`scripts/build_rag_benchmark.py` строит пары прямо из `full_clean_messages.parquet`
и `rag_knowledge_base.parquet`:

- вопрос: `is_question=True`, длина 20–400, содержит `?`; для `root` — корень
  треда (`reply_to_id is null`), для `followup` — реплика (`reply_to_id` не null);
- ответ: прямой ответ на вопрос в том же треде, длина ≥ 100;
- gold = все RAG-чанки, содержащие хотя бы один такой ответ; вопрос и ответ
  обязаны лежать в **разных** чанках (только multi-chunk треды);
- один item на уникальную пару `(thread_id, question)`; id уникален:
  `ragq_<thread_id>` при одном вопросе в треде, `ragq_<thread_id>_<k>` (1-based,
  в порядке текста вопроса) при нескольких. В v12.5.0 у 2 753 follow-up items
  (993 треда, до 15 вопросов на тред) id совпадали; это исправлено, при этом
  состав и порядок items не изменились (проверено сравнением со снимком старого
  бенчмарка), а 60-вопросная baseline-выборка перепривязана: id обновлены,
  привязка проверяется по тексту вопроса и gold-чанкам.

| | root | followup |
|---|---|---|
| items | 425 | 5 051 |
| threads | 425 | 3 291 |
| gold chunks | 754 | 5 244 |
| technical (эвристика) | 131 | 328 |
| `query_in_gold_title` | 425/425 (100%) | 7/5 051 (0.14%) |
| title-visible | да, по построению | нет |

**Ограничения бенчмарка, которые нельзя игнорировать:**

1. `root` **не является честным тестом поиска знаний**: shipped-KB копирует
   корень треда в `title` каждого чанка, поэтому ретривер, индексирующий
   заголовки, находит вопрос почти дословно. Набор измеряет KB «как есть», а не
   семантический поиск.
2. `followup` — неликовый, но вопросы и ответы — реальная техническая
   переписка; большинство пар разговорные. Это измерение production-условий, а
   не курированного IT-экзамена.
3. Разметка «gold» — по прямому ответу, а не по экспертному суждению о
   релевантности; один вопрос может иметь несколько правильных чанков.
4. 60-вопросная выборка follow-up — та же, что использовалась для baseline
   (`items[::step][:60]`); 1 000 вопросов — seed 7, использовалась при подборе
   параметров; полный набор 5 051 — для итоговой проверки.

## 2. Baseline (старый пайплайн)

`LocalRAGPipeline` до изменений: `str.contains`-префильтр по 325k+ строк + fit
`TfidfVectorizer` на каждом запросе. Замеры:

| набор | n | answer/strict recall@10 | MRR | thread_context_hit@10 | медиана | p90 | всего |
|---|---|---|---|---|---|---|---|
| root | 425 | 11.3% | 0.0538 | 95.3% | 7.71 с | 9.28 с | 54.6 мин |
| followup (выборка) | 60 | 5.0% | 0.0135 | — | 7.48 с | 8.69 с | 7.1 мин |

Важно: старый пайплайн находил **вопросный чанк** (top1 = question chunk в 342/425
случаях) и почти всегда — **нужный тред** (thread_context_hit 95.3%), но
**ответный чанк** в top-10 попадал редко (11.3%). Это и есть главная проблема,
которую решает раскрытие треда.

Baseline + то же forward-раскрытие (`expand` w=1), для честного сравнения
«раскрытие vs раскрытие»: root k=10 **92.9%**, followup60 k=10 **65.0%**
(пересчитывается из `rag_final_eval.json` → `baseline.plus_forward_expansion`
и закреплено тестом `tests/test_rag_benchmark.py`). То есть без раскрытия
baseline 11.3% → 82.4% (новый BM25+lexical), а с раскрытием 92.9% → 95.5% на
root. На неликовом follow-up раскрытие даёт ~65–72% независимо от ретривера;
BM25 без раскрытия на follow-up **не лучше** baseline (3.3% vs 5.0% на 60 items,
p=1.0; 6.7% на 1 000 items без baseline-замера).

Попарные McNemar для «раскрытие vs раскрытие» (добавлены в v12.5.1):

| сравнение | a_only | b_only | p | significant |
|---|---|---|---|---|
| root: baseline+expand vs новый+expand | 2 | 13 | 0.0074 | да |
| followup60: baseline+expand vs новый+expand | 3 | 4 | 1.0 | **нет** |

Вывод не меняется: на root новый ретривер значимо лучше даже при одинаковом
раскрытии (но набор title-visible), на неликовом follow-up разницы между
ретриверами нет — работает именно раскрытие.

## 3. Что реализовано

`ricc/rag/rag_pipeline.py`:

1. **BM25** по `title + content`: сырые lower-case токены (≥2 символов, короткий
   RU/EN stop-list), `min_df=2`, 80k признаков, `k1=1.2`, `b=0.75`. Глобальная
   CSR-матрица весов; запрос — одно умножение `W @ qv` + `argpartition(500)`.
   Индекс строится лениво при первом hybrid/tfidf-поиске и кэшируется в
   `dataset_output/intermediate/rag_index/` (gitignored): `.npz` + `.json` с
   fingerprint parquet (size, mtime, row count), конфигом и id. Кэш валидируется
   и при устаревании/повреждении перестраивается. Загрузка ~0.75 с.
2. **Лексический re-rank** кандидатов: `_extract_keywords` (3+ символа, ≤10) и
   score `1.5 × (число ключей в title+content)` — та же формула, что в старом
   коде; кандидаты с нулевым покрытием отбрасываются, tie-break по BM25.
3. **Forward thread expansion** (по умолчанию вкл., `expand=False` выкл.):
   после каждого ранжированного чанка вставляется его следующий чанк в том же
   треде. Чанки треда в KB идут подряд с числовым суффиксом, поэтому ответ —
   обычно `i+1`. Сосед наследует score родителя (scores не возрастают), при
   `domain_filter` сосед с другим доменом пропускается.
4. **Деградация:** без scipy/sklearn или при сбое сборки индекса — lexical
   fallback; `mode="lexical"` и `use_tfidf=False` — чистый lexical; `mode="tfidf"`
   — BM25-кандидаты + per-query TF-IDF cosine; пустой запрос / запрос без
   ключей / нет кандидатов → `[]`. `search()` не бросает исключений.
5. **Совместимость:** сигнатура `search(query, top_k=3, domain_filter=None,
   mode="hybrid", *, expand=True)`; `domain_filter`, не совпавший ни с одним
   чанком, откатывается к поиску без фильтра (как раньше); `_row_to_hit`,
   `format_rag_prompt`, `df`/`df_kb`, `get_stats`, `prefilter_cap`,
   `exclude_thread_ids` сохранены. В `get_stats` добавлены `bm25_index_built`,
   `bm25_build_sec`, `bm25_loaded_from_cache`.

CLI: `python cli.py rag QUERY [--top-k N] [--mode hybrid|lexical|tfidf] [--no-expand]`,
печатает retriever и время поиска.

## 4. Результаты

Все цифры — `reports/rag_final_eval.json`, получены production-кодом на полном
KB (345 836 чанков), top-10.

### 4.1 Качество

| набор | n | baseline | BM25+lex, без раскрытия | BM25+lex + раскрытие |
|---|---|---|---|---|
| root (title-visible) | 425 | 11.3% | **82.4%** | **95.5%** |
| followup60 | 60 | 5.0% | 3.3% | **66.7%** |
| followup1000 | 1 000 | — | 6.7% | **71.8%** |
| followup5051 | 5 051 | — | 6.1% | **71.6%** |

MRR: root 0.0538 → 0.7365 (без раскрытия) → 0.9108; followup1000 0.0259 → 0.3482.
thread_context_hit@10: root 95.3% → 96.2%; followup1000 81.6% (без раскрытия).

McNemar (paired, exact):

| сравнение | a_only (baseline pass, new fail) | b_only (new pass) | p | significant |
|---|---|---|---|---|
| root, baseline vs hybrid без раскрытия | 0 | 302 | 0.0 | да |
| root, baseline vs hybrid + раскрытие | 0 | 358 | 0.0 | да |
| followup60, baseline vs hybrid без раскрытия | 1 | 0 | 1.0 | **нет** |
| followup60, baseline vs hybrid + раскрытие | 0 | 37 | 0.0 | да |
| root, baseline+раскрытие vs hybrid+раскрытие | 2 | 13 | 0.0074 | да |
| followup60, baseline+раскрытие vs hybrid+раскрытие | 3 | 4 | 1.0 | **нет** |

Интерпретация: на **root** выигрыш огромный и значимый, но он title-visible —
BM25 видит вопрос в заголовке. На **неликовом** follow-up без раскрытия
выигрыша нет (даже небольшое ухудшение на 60 items, незначимое). Раскрытие
треда — это то, что реально поднимает answer@10 на follow-up до 66–72%; оно
использует структуру KB (ответ в соседнем чанке) и работает и со старым
baseline (65–66%), то есть **не является заслугой BM25**. Честная формулировка:
новый ретривер радикально быстрее и лучше ищет по title-visible запросам; для
неликовых запросов качество без раскрытия примерно на уровне baseline, а
основной прирост даёт thread expansion.

### 4.2 Скорость

| | baseline | новый (BM25+lexical+expand) |
|---|---|---|
| медиана / запрос | 7 710 мс | **17–21 мс** (root: 20.8/18.1 мс без/с раскрытием; followup5051: 17.9/19.2 мс) |
| p90 / запрос | 9 280 мс | 19.7–30.0 мс |
| 425 запросов | 54.6 мин | **7.8–10.2 с** |
| 5 051 запрос | — | 93–104 с (без/с раскрытием) |
| разовая сборка индекса | — | **27.2 с** (345 836 чанков) |
| загрузка кэша | — | **0.75–1.5 с** |
| чтение parquet | — | ~2.2–3.4 с |

Разброс медиан между прогонами (17–21 мс) — шум загрузки машины: eval гонялся
несколько раз, код и кэш те же; порядок величины и вывод «в сотни раз быстрее»
устойчивы. Точка окупаемости разовой сборки (~27 с) — примерно **4–5 запросов**
по сравнению с baseline (7.7 с на запрос). Кэш лежит в gitignored
`dataset_output/intermediate/rag_index/`; в чистом checkout первый запуск
заплатит 27 с, дальше — 0.75 с.

### 4.3 TF-IDF rerank и dense

- `mode="tfidf"` (BM25-кандидаты + per-query TF-IDF cosine): root 83.1%/96.2%
  (без/с раскрытием), медиана 93–105 мс; followup1000 5.8%, 87.5 мс (p90 284 мс —
  выбросы на длинных запросах). По качеству практически не отличается от lexical
  re-rank (82.4%/95.5%), но в 5 раз медленнее. Оставлен опционально, по
  умолчанию не используется.
- Dense `intfloat/multilingual-e5-small`: 384-мерные эмбеддинги 345 836 чанков,
  892 с на построение, 531 МБ, FAISS flat IP; recall@10 **2.1%** на root и
  **0/60** на follow-up (thread_hit@10 0/60), 930 с на 425 запросов. BM25+dense
  (dense-переранжирование top-500 кандидатов BM25, alpha 0.3–0.85, честный
  прогон с исключением question chunk из dense-индекса) — **7.3–9.4%** recall@10
  на root, то есть всё равно хуже чистого BM25+lexical (82.4%). Dense
  **не поставляется**; это отрицательный результат, зафиксированный в
  `reports/rag_final_eval.json` → `dense_negative_result`
  (`root`: `logs/rag_dense_results.json`; `followup60`:
  `logs/rag_dense_followup.json`; `honest_hybrid`:
  `logs/rag_dense_honest_hybrid.json`).

## 5. Воспроизведение

```bash
# 1. Бенчмарк (уже закоммичены reports/rag_retrieval_benchmark*.json)
python scripts/build_rag_benchmark.py --kind root
python scripts/build_rag_benchmark.py --kind followup

# 2. Baseline (исторические артефакты; ~55 мин на root)
python logs/bench_baseline_full.py
python logs/bench_baseline_followup.py

# 3. Новый ретривер (кэш индекса построится при первом запуске, ~27 с)
python scripts/eval_rag_retrieval.py --out reports/rag_final_eval.json

# 4. Тесты
python -m pytest -q --no-cov tests/test_rag_bm25.py tests/test_rag_pipeline.py \
  tests/test_rag_benchmark.py tests/test_rag_benchmark_build.py tests/test_rag_eval_script.py \
  tests/test_branch_paths.py::TestRagBranches tests/test_edge_paths.py::TestRagExtra \
  tests/test_hybrid_rag_slo.py::TestHybridRag
```

Скрипты baseline (`logs/bench_baseline_*.py`) и dense-эксперименты остаются в
gitignored `logs/` как исторические артефакты; production-код от них не зависит.
`reports/rag_baseline_*.json` закоммичены как исходные измерения.

## 6. Тесты и проверки (v12.5.1)

- `tests/test_rag_bm25.py` (23 теста): BM25-ранжирование, порядок и
  детерминизм, lexical-режим (score = 1.5 × покрытие content), `use_tfidf=False`,
  tfidf-режим, пустые/короткие запросы, top-k, неизвестный режим, forward
  expansion (вставка i+1, запрет шага назад, domain-filter, lexical-режим без
  раскрытия, KB без thread_id), domain filter и fallback, сбои BM25/TF-IDF →
  lexical, `exclude_thread_ids`, round-trip кэша и его валидация/пересборка,
  unit-тесты `_bm25_query_terms`/`_doc_tokens`/`_extract_keywords`.
- `tests/test_rag_benchmark.py` (9 тестов, только закоммиченные JSON — работает в
  чистом checkout): уникальность id и схема `ragq_<thread>[_<k>]`, инварианты
  items (gold ≠ question chunk, `reply_chunks == len(gold)`, длины/`?`, доля
  title-leak), пересчёт `answer@10`/MRR/`thread_context_hit` из per-item `hits`,
  сверка `baseline.recomputed` с сохранёнными summary, пересчёт McNemar из
  `hits` (включая новые сравнения «раскрытие vs раскрытие»), числа
  `baseline.plus_forward_expansion` (92.9 / 65.0), привязка baseline-артефактов
  к бенчмаркам.
- `tests/test_rag_benchmark_build.py` (8 тестов): end-to-end сборка бенчмарка на
  синтетических parquet — отбор пар (root/followup, разные чанки, длина,
  `?`), уникальные id, `query_in_gold_title`, дедупликация gold, `_pair_records`
  только внутри треда, `_forward_next_map`/`_expand_ids`, детерминированность
  выборок 60/1000.
- `tests/test_rag_eval_script.py` (7 тестов): `_evaluate` на stub-ретривере —
  root удаляет question chunk, followup — нет; MRR/answer/thread-hit;
  expansion; `_baseline_answer_hits`/`_baseline_expanded_hits`;
  `_recompute_baseline_summary`; `_significance`.
- `tests/test_rag_pipeline_branches.py` (29 тестов): NaN-домены и NaN/None/
  нехешируемые thread_id, >500 кандидатов, запросы из одних стоп-слов, нулевой
  TF-IDF → lexical fallback, отсутствующий сосед при раскрытии, отсутствие
  повторов после сбоя сборки, пустые vocab/index, 11 параметризованных проверок
  метаданных кэша (version/k1/b/size/mtime/rows/ids/vocab), битая форма матрицы,
  сбой записи кэша и недоступный cache path. Покрытие `ricc/rag/rag_pipeline.py`
  выросло с 93% до **98%**.
- Итого новых тестов: **53** (9 + 8 + 7 + 29); полный сьют — **1 317 passed,
  6 skipped**, покрытие **91.71%**; `mypy --strict` чист (123 файла);
  `ruff check`/`ruff format --check` чисты (205 файлов).
- Обновлены `tests/test_rag_pipeline.py` (метка `hybrid-bm25`) и
  `tests/test_branch_paths.py` (сбой TF-IDF проверяется в `mode="tfidf"`).
- Все тесты используют синтетические parquet-фикстуры или закоммиченные JSON;
  зависимость от `logs/` и реального KB отсутствует, поэтому suite проходит в
  чистом checkout/CI.

Дополнительные проверки артефактов (одноразовые скрипты в gitignored `logs/`):
`logs/audit_rag_artifacts.py` и `logs/audit_thread_layout.py` — сверили gold-чанки
с KB (0 отсутствующих, 0 в чужом треде, 0 question-chunk в gold, 0 пустых),
пересчитали title-leak (425/425 и 7/5 051), проверили layout тредов (9 873
multi-chunk, все с суффиксами `0..n-1` и подряд в KB, max 36 чанков) и
адъяcентность ответа: `i+1` вопроса в gold в **415/425** root и **4 418/5 051**
followup — то есть forward-раскрытие опирается на реальную структуру KB, а не на
случайность. `logs/experiment_dense_honest.py` перезапущен и сохранил
`logs/rag_dense_honest_hybrid.json` (BM25+dense 7.3–9.4%).

## 7. Что осталось за рамками

- Качество на неликовых запросах без раскрытия — на уровне baseline; улучшать
  его нужно либо лучшим ретривером (лемматизация/эмбеддинги не помогли:
  lemmatized BM25 хуже и медленнее, e5-small — отрицательный результат), либо
  переранжированием (cross-encoder) — не входило в задачу.
- Раскрытие окном только вперёд; `w=2` на followup1000 давал 75.8% (vs 71.8%)
  при похожей latency — оставлено `w=1` как более консервативное.
- Кэш индекса не инвалидируется при изменении кода токенизации, кроме
  `_CACHE_VERSION`; при изменении конфигурации BM25 версию нужно поднимать.
- `DEEP_AUDIT_REPORT.md` содержит старые описания RAG-пайплайна (фазы 0–7,
  325 690 чанков) — это исторический аудит; актуальное описание — этот отчёт и
  `docs/user-guide/rag-pipeline.md`.
