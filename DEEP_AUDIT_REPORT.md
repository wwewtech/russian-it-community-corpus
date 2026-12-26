# RICC — Deep Audit Report

**Статус:** завершены Фазы 0–7; аудит read-only завершен. **Remediation выполнена отдельно** на ветке `release/fail-closed-pii-2026-12` — см. приложение «статус remediation» (коммиты, трассировка 12 находок → исправление → тест, публикации v12.4.0–v12.4.10).
**Дата начала:** 2026-12-03
**Область Фазы 0:** архитектура, внутренние политики, DVC/CLI entrypoints, конфигурация, контейнеризация, CI и статические проверки. Проверки реализации PII, LoRA, RAG, экспорта и метрик оставлены соответствующим следующим фазам.

## 1. Карта архитектуры и поток данных

Основной декларативный граф из `dvc.yaml` (12 стадий):

```text
ChatExport_*/result.json
  -> ingest
  -> pii_anonymize
  -> exact_dedup -> minhash_dedup
  -> taxonomy
  -> graph -> extract (SFT / RAG / DPO)
  -> export (Parquet + JSONL)
  -> analytics
  -> validate (schema + probabilistic PII audit + manifest)
  -> drift
  -> slo
```

Опорные места:

- Граф DVC и выходные артефакты: `dvc.yaml:L14-L210`.
- Реализация DVC-команд: `scripts/dvc_stages.py:L55-L355`.
- Прямой Python pipeline: `main.py:L12-L30`, `ricc/pipeline.py:L109-L280`.
- CLI-команды: `cli.py:L20-L114`, dispatch — `cli.py:L330-L350`.
- CI: строгие линтер/typecheck/test/security gates и отдельные DVC consistency/reproduction jobs в `.github/workflows/ci.yml:L372-L520`, security job в `.github/workflows/ci.yml:L860-L928`.

### Политики, прочитанные в этой фазе

- `AGENTS.md:L3-L35` задаёт обязательную полную тренировку на всем trainable корпусе: минимум один полный epoch, canonical 1,000-dialogue holdout, `--keep-checkpoints`, проверка `actual_steps` и `corpus_coverage_pct`; time-boxed run допускается только как smoke.
- `SECURITY.md:L14-L35` запрещает публиковать PII в issue, задаёт takedown SLA и требует эвристических/NER проверок и стратифицированного probabilistic audit с Wilson upper bounds для релизов.
- Числа для audit/drift/benchmarks находятся в `params.yaml:L1-L25`; Pydantic defaults — `ricc/settings.py:L25-L50`.

## 2. Подтверждённые находки Фазы 0

### [HIGH] Docker build context допускает включение сгенерированного корпуса

**Местоположение:** `.dockerignore:L35-L36`, `Dockerfile:L44`, `docker-compose.yml:L8-L10`.

`.dockerignore` исключает экспортированные Parquet/JSONL, но не исключает `dataset_output/intermediate/`. В рабочей копии есть `dataset_output/intermediate/cleaned_messages.pkl.gz` размером **183,747,057 байт**; `Dockerfile` копирует весь build context через `COPY . .`. Поэтому сборка образа может включить крупный сериализованный датасет (включая данные, которые команда считает локальными/генерируемыми) в image layers. Compose уже монтирует `dataset_output` как runtime volume, поэтому включение локальных результатов в image не требуется.

**Минимальный патч:**

```dockerignore
# Dataset artifacts are mounted/generated at runtime; never bake them into images.
dataset_output/
```

После изменения проверить Docker build context на отсутствие `dataset_output/intermediate/` и других локальных данных.

### [HIGH] Observability profile имеет публично привязываемые порты и известный пароль Grafana по умолчанию

**Местоположение:** `docker-compose.yml:L75-L77`, `docker-compose.yml:L93-L111`.

При включении профиля `observability` Grafana по умолчанию включает anonymous Viewer и задаёт `admin/admin`; порт опубликован как `${GRAFANA_PORT:-3000}:3000`, то есть без ограничения на loopback. На доступном из сети хосте это создаёт доступ к панели и административную учётную запись с известными credentials. Риск условный — проявляется при запуске observability-стека с настройками по умолчанию на недоверенной/общедоступной сети.

**Минимальный патч для локального профиля:**

```yaml
environment:
  - GF_AUTH_ANONYMOUS_ENABLED=false
  - GF_SECURITY_ADMIN_USER=${GRAFANA_ADMIN_USER:?Set GRAFANA_ADMIN_USER}
  - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:?Set GRAFANA_ADMIN_PASSWORD}
ports:
  - "127.0.0.1:${GRAFANA_PORT:-3000}:3000"
```

Если нужен remote deployment, credentials должны быть обязательными секретами окружения, а доступ — ограничен reverse proxy/network policy.

### [MEDIUM] Два источника `params.yaml` могут разойтись, причём checkout выбирает package-копию

**Местоположение:** `ricc/settings.py:L361-L377`, `scripts/dvc_stages.py:L39-L47`, `scripts/dvc_stages.py:L231-L240`, `dvc.yaml:L163-L187`.

В checkout существуют оба файла: `params.yaml` и `ricc/params.yaml`; сейчас их SHA-256 совпадает. Однако `Settings._params_path()` предпочитает `ricc/params.yaml`, тогда как DVC объявляет параметры из корневого `params.yaml`, а `scripts/dvc_stages.py::_load_params()` читает именно корневой файл. После изменения только корневого файла DVC перезапустит стадию, но код, читающий `settings`, продолжит использовать package-копию. Это создаёт невоспроизводимые параметры для drift/taxonomy и разных entrypoints.

**Минимальный патч:** в source checkout предпочитать корневой файл; package-data использовать только как fallback для установленного wheel:

```python
repo_params = self.base_dir / "params.yaml"
packaged_params = Path(__file__).resolve().parent / "params.yaml"
return repo_params if repo_params.exists() else packaged_params
```

Также добавить тест, который меняет один параметр корневого файла во временном checkout и проверяет, что `Settings` получает это значение.

### [MEDIUM] DVC не включает все drift-параметры в cache key стадии

**Местоположение:** `params.yaml:L11-L19`, `ricc/settings.py:L34-L43`, `ricc/monitoring/drift.py:L139-L147`, `dvc.yaml:L176-L187`.

`drift.length_buckets` и `drift.vocab_top_k` объявлены в конфигурации и используются монитором, но отсутствуют в `params:` стадии DVC. Изменение этих параметров само по себе не инвалидирует DVC-стадию и может оставить старый `drift_report.json`, несмотря на обновлённую конфигурацию.

**Минимальный патч:**

```yaml
    params:
      - drift.length_buckets
      - drift.vocab_top_k
      - drift.psi_stable
      - drift.psi_moderate
      - drift.js_stable
      - drift.js_moderate
      - drift.vocab_jaccard_stable
      - drift.vocab_jaccard_moderate
```

### [MEDIUM] CLI drift по умолчанию сравнивает corpus с самим собой

**Местоположение:** `cli.py:L74-L85`, `cli.py:L256-L279`, `scripts/dvc_stages.py:L267-L278`.

`--reference` и `--current` в CLI по умолчанию указывают на один `full_clean_messages.parquet`. `_cmd_drift` печатает предупреждение при self-comparison, но продолжает считать и сохраняет результат; такой отчёт не является временной оценкой drift. DVC-стадия, напротив, ожидает отдельный frozen reference (`full_clean_messages_reference.parquet` или `RICC_DRIFT_REFERENCE`).

**Минимальный патч:** согласовать CLI с DVC и использовать frozen snapshot как default reference:

```python
default = settings.PARQUET_OUTPUT_DIR / "full_clean_messages_reference.parquet"
```

Существующий fail-closed отказ CLI при отсутствии файлов следует сохранить.

### [MEDIUM] Lock-файл содержит нулевые хэши/размеры выходов, а consistency job проверяет только имена стадий

**Местоположение:** `dvc.lock:L25-L26` и аналогичные output-записи остальных стадий; `.github/workflows/ci.yml:L430-L439`.

В текущем `dvc.lock` у выходных артефактов стоят `md5: '00000000000000000000000000000000'` и `size: 0`; локальный `dvc status --json` также сообщил, что выходы не находятся в DVC cache. CI consistency script проверяет, что стадии из `dvc.yaml` существуют в lock, но не проверяет содержимое output hashes. Следовательно, эта проверка не гарантирует, что committed lock фиксирует реальные результаты исполнения. DVC reproduction job запускает fixture, но из его проверок артефактов не следует проверка содержимого committed lock.

**Минимальный патч для CI:** проверять после reproduction, что у каждого file output есть ненулевой размер и непустой ненулевой digest; затем обновить lock только результатом успешного canonical reproduction:

```python
for stage in data["stages"].values():
    for output in stage.get("outs", []):
        assert output.get("size", 0) > 0, output
        assert output.get("md5") not in (None, "0" * 32), output
```

На текущей рабочей копии полный `dvc repro` не запускался.

### [MEDIUM] Прямой `main.py` success gate слабее DVC/политики релиза

**Местоположение:** `main.py:L18-L30`, `ricc/pipeline.py:L231-L272`, `scripts/dvc_stages.py:L225-L255`, `SECURITY.md:L32-L35`.

`main.py` возвращает успех на основании `summary["validation_passed"]`; внутри `MasterDataPipeline` выполняется `DatasetValidator`, но не видно вызова `ProbabilisticPIIAuditor`. DVC `validate` выполняет отдельный probabilistic audit и пишет его отчёт. Поэтому успех прямого `python main.py` сам по себе не доказывает выполнение всех проверок, которые SECURITY policy требует до релиза. CI имеет отдельные validation/security jobs, но локальный entrypoint не выражает эту release precondition.

**Минимальный патч:** переиспользовать общий release-gate helper в `main.py` и DVC stage вместо независимого success condition:

```python
validation = DatasetValidator(settings.OUTPUT_DIR).validate_all()
audit = ProbabilisticPIIAuditor(parquet_path).run_audit(...)
if not validation.get("overall_passed", False) or audit_verdict(audit) != "PASSED":
    return 1
```

Точный ключ/verdict и fail-closed поведение audit будут проверены в Фазе 1; этот фрагмент показывает требуемую связку, а не утверждает текущую форму JSON-контракта.

## 3. Проверки, игнорирования и ограничения доказательств

- `pyproject.toml:L144-L150` задаёт `ignore_missing_imports = true`, то есть mypy глобально не проверяет типы импортируемых модулей без доступных stubs. `--strict` применяется через Makefile/CI (`Makefile:L82-L83`, `.github/workflows/ci.yml:L209-L229`), поэтому строгая проверка не отключена целиком.
- `.pre-commit-config.yaml:L79-L84` пропускает `mypy-strict` в режиме pre-commit.ci; CI выполняет отдельный strict mypy job. `ruff`, форматирование, конфликт-маркеры, YAML/JSON/TOML и detect-secrets hooks настроены.
- `mypy_out.txt` содержит пять type errors в `ricc/lora/batch_train_zoo.py` (строки в сохранённом выводе: 1246, 1250, 1297, 1299, 1303). Не удалось установить, является ли этот snapshot актуальным: локально команда `make typecheck-strict` недоступна (нет `make`), а `.venv` не содержит `mypy`. CI является актуальной проверкой; локальный strict mypy в этой фазе не подтверждён.
- В `pyproject.toml` перечислены Python 3.11–3.15, Docker использует `python:3.15-slim`, тогда как CI задаёт один runtime — Python 3.12 (`.github/workflows/ci.yml:L23-L25`). Это оставляет заявленные крайние версии без CI matrix evidence; подтвердить совместимость зависимостей нужно отдельной проверкой.
- `Makefile` содержит `make test` с coverage gate 85% и `make security` с Bandit, detect-secrets и pip-audit. Эти команды в Фазе 0 не запускались: изменения ограничены audit-документом.

## 4. Граф стадий и entrypoint parity

`dvc.yaml` разбивает процесс на независимые cacheable stages и добавляет probabilistic audit, drift и SLO. `main.py` запускает `MasterDataPipeline.run_all()` напрямую; CLI `run` вызывает тот же pipeline, а не DVC. Поэтому `dvc repro`, `python main.py` и `it-pipeline run` не эквивалентны как контракты выполнения. В частности, direct pipeline выполняет свой schema/data validator, а DVC-версия отдельно пишет audit report, drift report и SLO verdict. До заявления «одинаковый production run» эти пути нужно свести к общим стадиям/gates или документировать как разные режимы.

## 5. Итог Фазы 0

- **Подтверждённых CRITICAL:** 0.
- **Подтверждённых HIGH:** 2 — build context включает локальный intermediate dataset; Grafana observability defaults небезопасны для доступного извне deployment.
- **MEDIUM:** 5 — конфликт потенциальных источников params, незадекларированные drift params, CLI self-comparison, недостоверные DVC lock output metadata/проверка, расхождение release gates между entrypoints.
- Политики `AGENTS.md` и `SECURITY.md` прочитаны; проверка тренировочных запусков не выполнялась и не запускалась.
- Фазы 1–7 не исследованы; выводы по коду Zero-PII, DPO/split, производительности, LoRA, RAG, оценке и UI в этот отчёт не экстраполируются.

## 6. Фаза 1 — Zero-PII, анонимизация и validation

**Покрытие:** security-review прочитал все 12 `.py` файлов в `ricc/pii/` и `ricc/validation/`, соответствующие 12 `.pyc`, четыре PII-теста, тесты reconciliation и `ricc/evaluation/statistical_power.py`. Отдельных словарей/whitelist-файлов других форматов в этих каталогах нет: `COMMON_RU_FIRST_NAMES` и `TECH_WHITELIST` встроены в Python-модули. Датасет и live HF Hub не читались.

### Сводка находок

| # | Severity | Файл / строки | Краткая суть | Confidence |
|---|---|---|---|---|
| 1 | [MEDIUM] | `ricc/pii/ner_scrubber.py:L322-L323, L382-L383`; `ricc/pii/deep_anonymizer.py:L343-L346` | Ошибка инициализации/инференса NER оставляет текст нескринированным | 9/10 |
| 2 | [MEDIUM] | `ricc/pii/deep_anonymizer.py:L259-L263`; `ricc/pii/ner_scrubber.py:L333-L336` | Латинские имена автора не попадают в сбор форм и не проходят NER-prefilter | 9/10 |
| 3 | [MEDIUM] | `ricc/pii/regex_scrubber.py:L24`; `ricc/validation/probabilistic_audit.py:L54` | Email с TLD длиннее 7 символов не маскируется и не обнаруживается аудитом | 10/10 |
| 4 | [MEDIUM] | `ricc/pii/regex_scrubber.py:L64-L68`; `ricc/validation/probabilistic_audit.py:L88-L103` | Telegram profile URL `t.me/<username>` остаётся без маски и audit-сигнала | 10/10 |
| 5 | [MEDIUM] | `ricc/validation/probabilistic_audit.py:L164-L174, L199-L230` | Страты только по `chat_name`; годового покрытия и минимальной квоты на страту нет | 10/10 |
| 6 | [MEDIUM] | `ricc/validation/pii_redteam.py:L184-L194, L245-L249` | Red-team сертификат может подтвердить Zero-PII при отсутствующем/пустом входе | 10/10 |
| 7 | [MEDIUM] | `ricc/validation/pii_redteam.py:L203-L220, L245-L249` | Red-team не учитывает handle и invite URL при подсчёте pass/fail | 10/10 |
| 8 | [MEDIUM] | `ricc/validation/hub_reconciliation.py:L192-L200` | Неполное remote tree не блокирует `online_verified=True` | 9/10 |
| 9 | [MEDIUM] | `ricc/orchestration/prefect_flow.py:L118-L131, L155-L168, L250-L270` | Task status может быть `completed` при провале audit/validation результата | 9/10 |
| 10 | [MEDIUM] | `ricc/validation/validator.py:L41-L58, L195-L230` | `sample_lines <= 0` может привести к успешной проверке без проверенных строк | 10/10 |
| 11 | [MEDIUM] | `ricc/pii/deep_anonymizer.py:L265-L276` | Ошибка/отсутствие морфологии оставляет только базовую форму имени | 8/10 |
| 12 | [LOW] | `ricc/evaluation/statistical_power.py:L78-L106`; `ricc/validation/probabilistic_audit.py:L363` | Поле `upper_bound_99` сохраняет имя при confidence, отличном от 99% | 9/10 |

### Детали и минимальные патчи

#### [MEDIUM] NER исключение возвращает исходный текст

**Местоположение:** `ricc/pii/ner_scrubber.py:L322-L323, L382-L383`; вызывающая логика — `ricc/pii/deep_anonymizer.py:L343-L346`.

Ошибка инициализации переводит NER в disabled/fallback режим; per-message exception возвращает оригинальный текст. Regex и harvested author-name forms не обнаруживают произвольные имена и места. В локальном прогоне инициализация сообщила `No module named 'pkg_resources'` и перешла на regex-only. Тест `tests/test_pii_deep_coverage.py::TestNERScrubberControlFlow::test_ner_exception_returns_original_text` закрепляет fail-open поведение.

**Патч:** исключение не должно превращать необработанный текст в успешный результат:

```python
except Exception as exc:
    raise RuntimeError("NER unavailable; refusing PII export") from exc
```

Для per-message ошибки — блокировать/карантинировать сообщение или весь экспорт, а не возвращать `text` без сигнала ошибки.

#### [MEDIUM] Латинские имена не попадают в harvested forms и NER prefilter

**Местоположение:** `ricc/pii/deep_anonymizer.py:L259-L263`; `ricc/pii/ner_scrubber.py:L333-L336`; отсутствие повторного обнаружения имени в probabilistic audit — `ricc/validation/probabilistic_audit.py:L411-L413`.

Harvesting ограничен известными русскими именами/словами с кириллицей, а NER prefilter пропускает строки без кириллических символов. Синтетический пример `John Smith` не был собран и замаскирован; при этом audit отдельно не обнаруживает имена. Это оставляет транслитерацию/латинские display names за пределами этих двух механизмов.

**Патч:** собирать латинские capitalized tokens из подтверждённых author display names, исключая whitelist, и добавить отдельный multilingual detector для прочих латинских entities. Не считать удаление Cyrillic prefilter достаточным без теста реального NER поведения.

#### [MEDIUM] Regex email ограничивает длину TLD семью символами

**Местоположение:** `ricc/pii/regex_scrubber.py:L24`; соответствующий detector — `ricc/validation/probabilistic_audit.py:L54`.

Оба паттерна не принимают более длинные TLD. На синтетическом `alice@company.technology` scrubber оставил строку неизменной, а `find_leaks_in_text` не нашёл утечку; сообщение может попасть в training corpus и пройти именно этот audit detector.

**Патч:** синхронно расширить паттерн scrubber и audit:

```python
r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}\b"
```

#### [MEDIUM] Telegram profile URL не маскируется и не проверяется probabilistic audit

**Местоположение:** `ricc/pii/regex_scrubber.py:L64-L68`; `ricc/validation/probabilistic_audit.py:L88-L103`.

Обрабатываются invite/join URLs и `@mention`, но не profile URL `t.me/<username>`. Синтетический `https://t.me/ivan_petrov` сохранился и не вызвал audit-срабатывание.

**Патч:** добавить профильный URL detector, исключая invite/join links, и использовать его одновременно в scrubber и audit detector set.

#### [MEDIUM] Probabilistic sampling не подтверждает годовую репрезентативность

**Местоположение:** размер/порог — `params.yaml:L4-L9`; выбор столбца — `ricc/validation/probabilistic_audit.py:L164-L174`; пропорциональная выборка и RNG — `:199-L230`.

Выборка стратифицируется только по `chat_name`, пропорционально размеру страты. В коде нет derived-year strata; pooled overall bound не даёт отдельного покрытия/границы для каждого года 2017–2026. Также нет квоты минимум в одну строку: при большом числе страт малые группы могут получить нулевую аллокацию. По содержимому корпуса не проверялось, соответствует ли каждый `chat_name` одному из 11 `community_node` и присутствуют ли все годы.

**Патч для проверки community × year:**

```python
df["_audit_year"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise").dt.year
df["_audit_stratum"] = df["chat_name"].astype(str) + ":" + df["_audit_year"].astype(str)
```

Группировать по `_audit_stratum` и явно проверять `sample_size >= number_of_strata` либо увеличивать размер/задавать документированный минимальный отбор. Ошибка парсинга timestamp должна оставаться fail-closed. Wilson formula проверена отдельно и выглядит корректной; сообщения, а не количество совпадений, используются как Bernoulli units.

#### [MEDIUM] Red-team certificate считает отсутствующий/пустой dataset успешно очищенным

**Местоположение:** `ricc/validation/pii_redteam.py:L184-L194, L245-L249`.

Missing dataset возвращает ноль утечек и `zero_pii_cleared: True`; пустой Parquet sample также даёт ноль. Сертификат ориентируется на leak count, а не на положительное количество проверенных сообщений. Тесты `tests/test_pii_redteam.py:L45-L49, L89-L112` ожидают PASS для отсутствующего датасета.

**Патч:** до `PASSED` требовать `audited_message_count > 0` и успешное завершение всех detector checks; отсутствующий/пустой вход возвращать как `SKIPPED`/`FAILED`, но никогда как Zero-PII-cleared.

#### [MEDIUM] Red-team certificate исключает найденные handles и invite URLs из verdict

**Местоположение:** `ricc/validation/pii_redteam.py:L203-L220, L245-L249`.

Счётчик исключает `user_mentions` и `private_invites` из суммы утечек. Синтетический ряд только с `@ivan_petrov` и `t.me/+AbCdEf123` дал `total_leaks_found: 0` и `automated_check_passed: True`.

**Патч:**

```python
for category, count in stats.items():
    leaks[category] += count
```

Не исключать эти категории из условия сертификата.

#### [MEDIUM] Hub online reconciliation пропускает отсутствующие remote paths

**Местоположение:** `ricc/validation/hub_reconciliation.py:L192-L200`.

Remote tree сравнивается только для manifest paths, которые найдены; отсутствующие mapped paths пропускаются, затем ставится `online_verified=True`. В synthetic mocked check пустое remote tree вместе с matching manifest привело к `EXACT_MATCH` и `online_verified=True`, хотя remote artifacts фактически не проверялись.

**Патч:** требовать присутствия каждого `PATH_MAPPINGS.values()` в remote tree; при любом отсутствии не ставить `online_verified=True`, а вернуть явный incomplete/failed status.

#### [MEDIUM] Prefect flow помечает task завершённой, не проверяя success verdict

**Местоположение:** `ricc/orchestration/prefect_flow.py:L118-L131, L155-L168, L250-L270`.

Audit task получает статус `completed`, даже когда отчет не содержит verdict (например, input отсутствует); validation task также может завершиться как task, хотя `overall_passed` отдельно false. Caller, проверяющий только `status`, может трактовать ошибочный результат как успех.

**Патч:** выводить task status из результата, а не из завершения функции:

```python
if audit_report.get("verdict") != "PASSED":
    raise RuntimeError(f"PII audit failed: {audit_report}")
if not validation_report.get("overall_passed", False):
    raise RuntimeError("Dataset validation failed")
```

#### [MEDIUM] `sample_lines <= 0` может пройти без проверки строк

**Местоположение:** `ricc/validation/validator.py:L41-L58, L195-L230`.

`validate_all` использует `sample_lines=10000` по умолчанию, но значение `0` приводит к нулю проверенных строк и потенциальному `passed: true`; результат участвует в overall result. Malformed JSONL также игнорируется локальным PII probe, хотя отдельная JSONL validation должна обнаружить parse error.

**Патч:** валидировать аргумент до чтения:

```python
if sample_lines <= 0:
    return {"passed": False, "error": "sample_lines must be positive"}
```

#### [MEDIUM] Морфологическая ошибка оставляет только базовую форму имени

**Местоположение:** `ricc/pii/deep_anonymizer.py:L265-L276`.

Для имени берётся первый morph parse и шесть grammemes (`nomn`, `gent`, `datv`, `accs`, `ablt`, `loct`); при ошибке остаётся исходная форма. Если morphology dependency недоступен, формы склонения не генерируются. Вариант написания в падеже может не совпасть с harvested form; не все необычные имена/фамилии и неоднозначные parse покрыты regression tests.

**Патч:** при отсутствии morphology не считать это успешным полным PII scrub; блокировать выпуск или переводить запись в явный review/quarantine. Для успешного parse собирать подходящие формы из всех допустимых parse и добавить тесты на неоднозначные фамилии, составные имена и шесть падежей.

#### [LOW] Ключ `upper_bound_99` неверно называет confidence при override

**Местоположение:** `ricc/evaluation/statistical_power.py:L78-L106`; `ricc/validation/probabilistic_audit.py:L363`.

Сам Wilson one-sided upper-bound formula и message-level counting проверены и выглядят корректно. Но результат всегда публикуется под ключом `upper_bound_99`; при параметре confidence, отличном от 0.99, имя метрики перестаёт описывать расчёт и может запутать последующий gate/сравнение отчётов.

**Патч:** заменить на нейтральное имя `"upper_bound"` и сохранять фактический `confidence` рядом с ним.

### Проверки и покрытие Фазы 1

- PII tests: `pytest -q tests/test_pii_scrubbing.py tests/test_pii_deep_coverage.py tests/test_pii_redteam.py tests/test_probabilistic_pii_audit.py` — **69 passed**, но pytest завершился ненулевым кодом: coverage 18.77% ниже configured 85%.
- Hub reconciliation: `pytest -q --no-cov tests/test_hub_reconciliation.py` — **4 passed**.
- Manifest tests не завершились: Windows `PermissionError` при создании/доступе к pytest temp directory. Поэтому их traversal/symlink/tampering случаи прочитаны, но не подтверждены успешным прогоном.
- Нет теста на годовую стратификацию. Текущие тесты подтверждают stratification по текущим strata и confidence bounds, но не гарантию покрытия 2017–2026.
- Не тестировались live Hub запросы; не открывались значения датасета. Структурные path traversal/symlink проверки artifact manifest просмотрены; дополнительного manifest bypass не подтверждено.

### Итог Фазы 1

- **Подтверждённых CRITICAL:** 0.
- **Подтверждённых HIGH:** 0.
- **MEDIUM:** 11 — fail-open NER; латинские имена; неполные email/Telegram detectors; годовая стратификация/нулевые аллокации; fail-open red-team certificate и его detector accounting; неполный Hub tree; Prefect task status; нулевая выборка validator; morphology fallback.
- **LOW:** 1 — неверное имя confidence-bound output key.
- Wilson formula и artifact manifest traversal protections не показали подтверждённых ошибок в просмотренной реализации. Whitelist не дал воспроизводимого подтверждения коллизии с конкретным именем; entity span skip при совпадении любого слова остаётся тестируемым coverage risk, а не отдельной подтверждённой утечкой.

## Фаза 2: Ingestion, дедупликация, Thread DAG и экспорт SFT/DPO/RAG

### Проверенный поток данных

`merge_multiple_exports` загружает Telegram-экспорты и сортирует сообщения; основной pipeline очищает текст, затем выполняет exact и MinHash dedup, строит thread-компоненты и передает каждый thread в отдельные SFT, DPO и RAG extractors (`ricc/pipeline.py:L118-L121, L158-L182`). Все три производных набора экспортируются без split manifest (`ricc/pipeline.py:L207-L214`). LoRA trainer в этой репозитории загружает только `sft_openai_messages.jsonl`, удаляет holdout tail до случайного eval split и не использует DPO JSONL (`ricc/lora/batch_train_zoo.py:L181-L222, L311-L317`).

### Проверенные инварианты и ограничения доказательств

- MinHash детерминирован: shingles хэшируются `xxhash` с фиксированным seed, band keys также используют `xxhash` с seed `0`; встроенный Python `hash()` в этом пути не используется (`ricc/deduplication/minhash_lsh.py:L55-L64, L114-L138`). При обычной настройке 128 permutations индексируется 32 bands; кандидат дополнительно проверяется по порогу similarity. Это подтверждает повторяемость, но не измеряет false-positive rate на полном корпусе.
- `extract_sft_dialogues` формирует не более одной строки на `thread_id`, поэтому при штатном уникальном `thread_id` SFT-row не делится между train/eval и tail. `train_test_split` применяется после удаления tail. Это исключает найденный прямой row-level overlap, но не устраняет смещение состава tail и утечку через отдельный полный RAG index.
- В репозитории не найден DPO trainer; DPO pairs сейчас экспортируются как отдельный artifact. Поэтому ниже зафиксировано качество/валидность DPO-разметки, а не подтверждено фактическое обучение на ней.
- Аудит опирался на код и синтетические сообщения; реальные Telegram-данные не читались. Частота коллизий дедупликации, доля multi-party тредов и фактическое пересечение benchmark-вопросов с локальным RAG corpus не измерялись.

### Находки Фазы 2

#### [HIGH] Принудительное чередование ролей меняет автора и может выбросить реплику

**Местоположение:** `ricc/graph/conversation_extractor.py:L213-L222, L239-L242`; тест, фиксирующий только alternation: `tests/test_conversation_extractor.py:L144-L166`.

Сначала первая персона получает `user`, остальные участники — `assistant`; затем при совпадении соседних ролей код меняет роль на противоположную, не проверяя `author_id`. На синтетическом потоке авторов `A, B, C, D` результатом стали роли `A:user, B:assistant, C:user, D:assistant`: сообщение C — ответ/комментарий — превращено в пользовательский запрос. Для последовательности из трех авторов последняя реплика получает `user`, после чего удаляется блоком “Ensure dialogue ends with an assistant response”. Кроме того, качество и token count включают реплики, которые уже удалены; это искажает quality score и ранжирование SFT.

**Минимальный патч:** пока нет корректного speaker-aware ChatML представления, не превращать многосторонние треды в бинарный диалог:

```python
if len(authors) != 2:
    continue  # quarantine multi-party threads until speaker mapping is explicit
```

Для двух участников использовать неизменяемое отображение автор → роль и убрать flip-логику. Добавить тест, который проверяет одновременно автора, текст и роль, а также гарантирует отсутствие молчаливого удаления третьего участника.

#### [HIGH] DAG-ветви сплющиваются в один хронологический диалог

**Местоположение:** `ricc/graph/thread_builder.py:L45-L53, L67-L85`; `ricc/graph/conversation_extractor.py:L178-L198, L287-L307`.

Builder строит `parent_map`/`children_map`, но после обхода сохраняет для extractor только `thread_id` и хронологически отсортированный список. SFT extractor объединяет все последовательные сообщения одной персоны, не учитывая `reply_to_id`. DPO берет `msgs[0]` как prompt, а кандидатами считает все последующие ответы разных авторов — не только прямые ответы на prompt. Поэтому две независимые ветви или ответ на дочернее сообщение могут оказаться одним линейным SFT/DPO примером с отсутствующим контекстом и неверной парой prompt/response.

**Минимальный патч:** сохранить parent/branch relation в модели thread; для SFT извлекать отдельный root-to-leaf path (либо quarantine-ить DAG с несколькими ветвями), а для DPO не включать ответы, не относящиеся к одному и тому же prompt:

```python
replies = [m for m in msgs if m.reply_to_id == root_msg.msg_id]
```

Для ответов на дочерние сообщения prompt должен включать путь до родителя, а не только `msgs[0]`.

#### [HIGH] DPO preference labels синтезируются из длины и keyword-count, а не предпочтений

**Местоположение:** `ricc/graph/conversation_extractor.py:L135-L161, L291-L324`.

`compute_message_quality` дает до 3 баллов за длину (`word_count / 15`) и еще до 3 за число совпавших taxonomy keywords; затем max-score объявляется `chosen`, min-score — `rejected`, если их разница ≥1.5. Это структурно вознаграждает длинные и насыщенные ключевыми словами ответы, но не подтверждает корректность. `rejected` может быть нормальным альтернативным решением, а contamination-проверка применяется только к `best_reply`, не к rejected. Экспортер сериализует такие пары без происхождения preference labels. Наличие DPO trainer в текущем коде не обнаружено.

**Минимальный патч:** не называть эвристическое ранжирование DPO-разметкой. Экспортировать DPO пары только при наличии явного источника предпочтения (accepted answer, реакция/оценка или human annotation) и сохранять `preference_source`; до появления такой метки отключить DPO export. Если heuristic ranking сохраняется для исследовательского анализа, хранить его в отдельном artifact и не использовать как preference ground truth.

#### [MEDIUM] Exact и MinHash dedup теряют различия операторов в коде

**Местоположение:** `ricc/deduplication/exact_dedup.py:L15-L20, L57-L73`; `ricc/deduplication/minhash_lsh.py:L114-L138, L198-L224, L276-L281`.

Exact normalizer удаляет всю пунктуацию, а MinHash извлекает только `\w+` word shingles. Синтетические тексты, отличающиеся только `==` и `!=`, получили одинаковую exact-нормализацию и одинаковую MinHash signature (`similarity=1.0`); это семантически разные ветви кода/условия. При дедупликации они могут схлопнуться, и один из технически значимых вариантов будет удален. Массовость эффекта на корпусе не проверялась.

**Минимальный патч:** сохранять операторы и punctuation в code spans (или использовать отдельную code-aware нормализацию), а MinHash для code-like сообщений строить на токенах, которые включают операторы. Добавить регрессионные пары `==`/`!=`, `=`/`==`, `.`/`->`; одинаковый код с измененным whitespace должен по-прежнему дедуплицироваться.

#### [MEDIUM] Удаление дубликата может осиротить reply и разорвать цепочку

**Местоположение:** `ricc/pipeline.py:L158-L180`; `ricc/deduplication/exact_dedup.py:L57-L74`; `ricc/deduplication/minhash_lsh.py:L276-L288`; `ricc/graph/thread_builder.py:L33-L53, L90-L132`.

Оба deduplicator удаляют сообщение, но не сохраняют alias/tombstone для его `(chat_id, msg_id)`. Graph builder позже связывает reply только если его parent присутствует в `msg_map`; отсутствующий parent тихо превращается в temporal-burst candidate. Синтетически exact dedup удалил повторное сообщение `msg_id=21`, на которое ссылался ответ; после сборки получились два одноэлементных thread вместо цепочки. При одинаковом сообщении в разных чатах перенаправить parent на чужой `chat_id` нельзя — требуется сохранить локальный graph node.

**Минимальный патч:** сохранить message identity для graph reconstruction: сначала построить граф/parent references на полном списке, затем исключать duplicate text из обучающих/аналитических представлений; альтернативно сохранять per-chat tombstone для удаленного ID и явный duplicate mapping. Не заменять отсутствующий explicit parent временным объединением без диагностики orphan.

#### [MEDIUM] Выборка holdout не применяется при `dataset_total <= holdout_tail`

**Местоположение:** `ricc/lora/batch_train_zoo.py:L191-L197`; зеркальная арифметика gate — `ricc/lora/policy_gate.py:L108-L126`.

Условие использует `dataset_total > holdout_tail`. Если размер датасета равен или меньше запрошенного tail, trainer оставляет все строки для обучения, а policy math также не вычитает holdout. Синтетический boundary `trainable_dialogues(1000, holdout_tail=1000)` вернул `1000`, то есть весь заявленный holdout обучается. На текущем полном корпусе 173k и tail 1k ветка не срабатывает, но для маленького/усеченного набора обещание holdout нарушается fail-open.

**Минимальный патч:** явно проверять `holdout_tail >= dataset_total` и прерывать тренировку с `ValueError`/policy violation; синхронизировать эту проверку в trainer и gate. Не продолжать с нулевым или неполным train set как будто holdout был зарезервирован.

#### [MEDIUM] Canonical holdout — хвост quality-sorted списка, а не независимая репрезентативная выборка

**Местоположение:** `ricc/graph/conversation_extractor.py:L193-L198, L215-L225, L259-L276`; порядок сохраняется JSONL exporter-ом: `ricc/exporter/jsonl_exporter.py:L102-L131`; tail читают `ricc/lora/batch_train_zoo.py:L191-L195` и `ricc/evaluation/official_academic_benchmarks.py:L504-L546`.

Перед export SFT строки сортируются по `quality_score` и `turn_count` по убыванию, а trainer/evaluator резервируют последние N строк. Следовательно, canonical 1,000 tail систематически смещен к низшему quality-score/коротким диалогам, а не отражает общую популяцию; PPL на нем нельзя трактовать как unbiased corpus-level benchmark. Оценка качества дополнительно считает только первое сообщение объединенной серии автора (`orig_msg` сохраняется при merge) и может включать quality удаленной trailing user-реплики.

**Минимальный патч:** до quality sorting создать неизменяемый seeded/stratified manifest из 1,000 `thread_id`, сохранить его как canonical holdout, затем сортировать только train portion для экспорта. Trainer и benchmark должны читать один и тот же manifest/ID set и проверять, что train/eval/holdout ID sets попарно не пересекаются.

#### [MEDIUM] RAG evaluation использует полный корпус без исключения canonical holdout

**Местоположение:** полный RAG export — `ricc/pipeline.py:L179-L182, L207-L214`; загрузка индекса в benchmark — `ricc/evaluation/official_academic_benchmarks.py:L845-L879`; RAG retrieval для benchmark — `:578, :641`.

SFT holdout tail отделяется только в training/PPL paths; `rag_knowledge_base.parquet` строится из всех threads и benchmark загружает этот полный файл для HumanEval/RuMMLU retrieval. Поэтому, если benchmark query связан с темой/сообщением из holdout thread, retrieval может получить его исходный контекст/ответ. PPL вычисляется отдельно по held-out text без RAG, и фактическое совпадение фиксированных внешних вопросов с локальными chunk-ами не проверено; подтвержден структурный путь загрязнения RAG-оценки, а не конкретный inflated score.

**Минимальный патч:** хранить `split`/`thread_id` manifest в RAG artifacts и создавать evaluation KB, исключающий holdout threads для честной held-out RAG-оценки. Если benchmark предназначен измерять production RAG на полном индексе, отдельно маркировать его как full-corpus RAG evaluation, а не held-out оценку.

#### [MEDIUM] Параметр лимита RAG chunk не используется

**Местоположение:** `ricc/graph/conversation_extractor.py:L329-L380`; текущие проверки — `tests/test_conversation_extractor.py:L315-L333`.

`max_tokens_per_chunk` объявлен со значением 800, но весь thread всегда упаковывается в единственный `RAGChunk`; вычисленный `tokens` сохраняется только как metadata. Синтетический thread на 1,600 слов при лимите 800 вернул `token_count=2161`. Кодовые fences не режутся посередине только потому, что chunk вообще не сегментируется; длинный thread все равно может превысить ограничения embedding/model context и получить усечение downstream.

**Минимальный патч:** реализовать packing по границам сообщений с учетом token budget; fenced code block держать атомарным и отдельно маркировать/обрабатывать единичный oversized message. Добавить проверку, что каждый обычный чанк не превышает лимит.

#### [MEDIUM] Частично сломанный ingestion незаметно исключает community export

**Местоположение:** `ricc/ingestion/loader.py:L251-L270`; вызывается без проверки ожидаемого количества community в `ricc/pipeline.py:L118-L130`.

Ошибка отдельного export только логируется и сохраняется в локальный `failures`; `merge_multiple_exports` выбрасывает `ExportLoadError` лишь когда не загрузился ни один export. При 11 настроенных community один поврежденный файл может дать успешный pipeline на 10 нодах, без возвращаемого списка failures или проверки ожидаемого node coverage. Текущий тест `test_merge_partial_failure_still_returns_good_data` подтверждает этот режим.

**Минимальный патч:** fail closed при любом `failures` для production run либо возвращать structured partial-load report и перед продолжением требовать explicit allowlist/минимальное покрытие ожидаемых community nodes.

#### [LOW] Циклы в reply graph не диагностируются и деградируют в temporal fallback

**Местоположение:** `ricc/graph/thread_builder.py:L45-L53, L67-L85, L90-L132`.

Узлы цикла получают `parent_map`, поэтому среди них нет root для второго прохода. `visited` защищает от бесконечного обхода, но третий проход может объединить их только по временному окну либо оставить отдельными singleton thread; исходный cycle не отражается в статусе/метриках. Прямой crash не воспроизведен и не ожидается, но топология теряется молча.

**Минимальный патч:** перед созданием тредов находить SCC/cycle edges, фиксировать счетчик/diagnostic и детерминированно удалять некорректное ребро либо отправлять компоненту в quarantine. Добавить тест для короткого и разнесенного по времени цикла.

### Проверки Фазы 2

- Команда: `python -m pytest -q --no-cov --basetemp C:\Users\pasha\.copilot\session-state\c1c08d55-9400-42f2-94c6-0a954cd346c5\files\pytest-phase2-full tests\test_deduplication.py tests\test_minhash_lsh.py tests\test_thread_builder.py tests\test_graph_reconstruction.py tests\test_conversation_extractor.py tests\test_taxonomy_classifier.py tests\test_taxonomy_determinism.py tests\test_taxonomy_tagger.py tests\test_taxonomy_classification.py tests\test_edge_paths.py tests\test_scale_paths.py tests\test_dataset_schema.py tests\test_export_formats.py tests\test_exporters_roundtrip.py tests\test_streaming_stages.py tests\test_batch_train_zoo.py tests\test_lora_policy_gate.py tests\test_ppl_device_and_holdout.py tests\test_ppl_heldout_source.py` — **341 passed, 71 subtests passed**.
- Synthetic reproductions подтвердили: `==`/`!=` дают одну нормализованную строку и MinHash similarity `1.0`; роли для авторов A/B/C/D становятся `user/assistant/user/assistant`; чанк при лимите 800 содержит 2161 estimated tokens; равный размер датасета и holdout оставляет все 1000 строк обучаемыми; удаленный dedup parent дает два singleton threads.
- Никакие файлы исходного кода/данных не изменялись. Обновлен только этот отчет; `.acl-recovery/` оставлен нетронутым.

### Итог Фазы 2

- **CRITICAL:** 0.
- **HIGH:** 3 — speaker-role corruption/drop в SFT; flattening DAG ветвей в SFT/DPO; эвристические псевдо-preference DPO пары.
- **MEDIUM:** 7 — code-operator collisions; удаление reply parents; holdout boundary fail-open; quality-biased holdout; полный RAG corpus в evaluation; неработающий RAG chunk limit; partial ingestion без fail-closed coverage gate.
- **LOW:** 1 — cycle edges молча сводятся к temporal fallback.
- Прямой overlap SFT train/eval rows при штатном unique `thread_id` не подтвержден: один SFT dialogue формируется на thread, holdout удаляется до random eval split. Это не является доказательством независимости full-corpus RAG evaluation и не компенсирует selection bias canonical tail.

## Фаза 3: Производительность, память, масштабируемость и экспорт

### Область и метод проверки

Проверены `ricc/pipeline.py`, `scripts/dvc_stages.py`, все модули `ricc/analytics/` и `ricc/exporter/`, метрики и экспортные тесты. Подсчеты сделаны на локальных артефактах: Parquet metadata и streaming-подсчет JSONL-строк без чтения содержимого строк. Полный production `run_all()` / `dvc repro` не запускался: он повторно записывает крупные артефакты и выполняет PII/NER на всем корпусе. Поэтому точный peak RSS полного прогона здесь не заявляется; риск памяти ниже подтвержден графом удержания объектов, а не измеренным OOM.

### Находки Фазы 3

#### [HIGH] Основной pipeline материализует и удерживает несколько полных представлений корпуса

**Местоположение:** `ricc/pipeline.py:L142-L169, L179-L180, L207-L235`; `scripts/dvc_stages.py:L49-L57, L68-L72, L86-L105, L153-L166, L179-L211`.

Комментарий в `pipeline.py` утверждает, что streaming-анонимизация не удерживает вход и выход вместе, но выражение `list(process_stream(...))` строит полный `cleaned_messages`, пока `self.raw_messages` все еще ссылается на полный вход; очистка `self.raw_messages` происходит только после завершения генератора. Затем exact dedup создает `unique_exact` рядом со старым `self.cleaned_messages`, tagger заменяет список результатом batch-обработки, а graph extraction создает и сохраняет `threads`, `sft_dialogues`, `rag_chunks` и `dpo_pairs`. Эти наборы остаются атрибутами pipeline во время экспорта и аналитики. Parquet writer ограничивает свои Arrow batches и row groups, но это не освобождает исходные Python-объекты, уже переданные ему как списки.

В DVC варианте `_load()` полностью выполняет `pickle.load`; стадии отдельно держат полные сообщения/threads, а `stage_extract()` одновременно строит все три derived lists. `stage_export()` загружает весь tuple SFT/RAG/DPO, затем дополнительно загружает полные сообщения. Наличие сжатого файла не означает малый peak RSS: локальный `cleaned_messages.pkl.gz` занимает 183,747,057 bytes, но при загрузке восстанавливается Python object graph целиком.

**Вывод по OOM:** да, есть существенный риск OOM на 16–32 GB при полном прогоне, особенно в `run_all()` и стадиях extraction/analytics. Его точная граница не измерена; считать комментарий про «несколько гигабайт» профилированием полного запуска нельзя.

**Минимальный патч/направление:** исправить обещание streaming и перейти на disk-backed промежуточные стадии: для PII записывать очищенные batch-и в Parquet/Arrow, для графа хранить компактные node/edge таблицы, а exporter-ам передавать итераторы. Удалять входной list только после подтвержденной записи следующей стадии. Не держать SFT/RAG/DPO и полный набор сообщений в одном процессе, если стадия может читать нужный артефакт с диска.

#### [HIGH] Analytics снова токенизирует весь корпус и создает дополнительные O(N) копии

**Местоположение:** `ricc/analytics/engine.py:L308-L335, L384-L390, L426-L453, L661-L680`; `ricc/analytics/network.py:L24-L28, L30-L56`.

Даже при `sample_limit_for_nlp=100000` (значение основного pipeline) лимит применяется только к tokenization в конструкторе. `compute_longitudinal_trends()` повторно токенизирует все сообщения и накапливает все tokens по годам (`yearly_tokens`) до построения `Counter`; тем самым expensive NLP не ограничен 100k. Дополнительно конструктор копирует ссылки на все сообщения в `sorted_messages` и `author_messages`, строит словарь `msg_by_id` с tuple-ключом для каждого сообщения и сохраняет timestamp-ы. `msg_by_id` нигде больше в `ricc/` не используется; social network строит собственный `msg_map` повторно. Временная аналитика материализует per-message длины и inter-arrival значения, а volume statistics — несколько полных массивов и сортированные копии для percentiles. Это усиливает memory peak поверх списков, уже удерживаемых pipeline.

Не обнаружено явного O(N²) обхода по всем сообщениям: network path — сортировка `O(N log N)` и линейные обходы узлов/ребер `O(N + E)`; тематическая модель ограничивает вход до 200 авторов × 100 сообщений. Основной риск здесь — несколько линейных materialization-ов и повторная токенизация, не квадратичная сложность.

**Минимальный патч:** удалить неиспользуемый `msg_by_id`; считать longitudinal `Counter` инкрементально по одному сообщению вместо `yearly_tokens[year].extend(...)`; применять NLP sample limit к longitudinal path тоже. Средние по месяцу считать парами `(sum, count)`, а percentiles для полных данных — потоковым sketch/external sort либо на явно заданной выборке. Повторно использовать уже отсортированные сообщения/индекс для social network там, где семантика совпадает.

#### [MEDIUM] Пропущенные timestamps сдвигают привязку аналитики к сообщениям

**Местоположение:** `ricc/analytics/engine.py:L321-L324, L431-L436, L664-L668`.

Конструктор добавляет в `self.timestamps` только успешно распарсенные даты, без placeholder для невалидного timestamp. Затем temporal и longitudinal функции делают `zip(self.messages, self.timestamps, strict=False)`, сдвигая первую валидную дату на первое сообщение списка. Синтетическая проверка с двумя сообщениями (первое: timestamp `not-a-date`, второе: валидный `2026-03-04`) получила длину `messages=2`, `parsed_timestamps=1`; месячная средняя длина `32` была посчитана по первому, невалидному сообщению длиной 32, а не по второму валидному длиной 41. При неполных/битых датах тихо искажаются объемы по месяцам/годам и длины.

**Минимальный патч:**

```python
for msg in self.messages:
    try:
        dt = datetime.fromisoformat(msg.timestamp)
    except (TypeError, ValueError):
        continue
    # Accumulate this exact (msg, dt) pair; do not zip against a compacted list.
```

Для повторного использования данных хранить aligned `list[datetime | None]` той же длины и пропускать `None`, либо сразу агрегировать пары при разборе.

#### [HIGH] Локальные SFT/RAG артефакты — разные snapshot-ы, parity gate отсутствует

**Местоположение:** serializers `ricc/exporter/jsonl_exporter.py:L40-L58, L102-L131`, `ricc/exporter/rag_exporter.py:L29-L38`; Parquet `ricc/exporter/parquet_exporter.py:L567-L616`; count aggregation `scripts/metrics_source.py:L94-L142`; текущие counts `reports/dataset_manifest.json`, `reports/validation_results.json`, `reports/pipeline_execution_stats.json`; README `README.md:L127-L137`.

Подтверждено на файлах и metadata этого worktree:

| Пара артефактов | Parquet rows | JSONL lines | Разница |
|---|---:|---:|---:|
| SFT dialogues / ShareGPT | 171,520 | 166,469 | 5,051 |
| RAG chunks | 325,690 | 289,130 | 36,560 |

OpenAI JSONL содержит 171,520 строк и совпадает с SFT Parquet. ShareGPT и RAG JSONL не совпадают. В обоих JSONL exporters каждая переданная запись сериализуется без фильтрации; Parquet SFT/RAG тоже экспортирует каждый элемент iterable. Следовательно, различие не объясняется намеренной фильтрацией форматов. Все эти локальные строки валидны синтаксически, но их snapshots не согласованы: Parquet SFT/RAG записаны 18.11.2026 около 10:29 UTC, ShareGPT/RAG JSONL — около 10:02 UTC, OpenAI JSONL — 17.11.2026, а `validation_results.json` — 18.11.2026 10:07 UTC. Это указывает на старые/смешанные запуски; точное происхождение отсутствующих строк без run manifest не установить.

`metrics_source.get_metrics()` сводит Parquet rows и JSONL valid_lines из независимых отчетов и сверяет только DPO count. `tests/test_metrics_consistency.py` проверяет README против каждого источника по отдельности, но не требует `SFT Parquet == OpenAI/ShareGPT JSONL` и `RAG Parquet == RAG JSONL`. Поэтому текущий consistency suite может закрепить и публиковать числа из несовпадающих поколений.

**Минимальный патч:** добавить общий `run_id`/source digest в generation manifest и проверять ожидаемый one-to-one parity до публикации; отдельно оставить Alpaca, где формат намеренно может создавать несколько pairs на диалог. Генерировать весь комплект в versioned staging directory и публиковать manifest только после сверки counts. Повторно пересобрать текущий SFT/RAG комплект из одного и того же source snapshot.

#### [HIGH] Оборванный JSONL может пройти как `VALID` и тихо уменьшить training/RAG data

**Местоположение:** `ricc/exporter/jsonl_exporter.py:L48, L82, L115`, `ricc/exporter/rag_exporter.py:L35`, `ricc/exporter/dpo_exporter.py:L36`; gate `ricc/validation/validator.py:L151-L185`; contrast: atomic Parquet `ricc/exporter/parquet_exporter.py:L383-L400, L459-L477`.

JSONL exporters открывают конечный файл сразу в режиме `"w"`: старый артефакт сначала обнуляется, затем строки пишутся в него напрямую. При остановке процесса остается пустой/частичный файл. Validator объявляет JSONL `VALID`, если нет corrupt/shape errors и `valid_lines > 0`; он не сравнивает число строк с ожидаемым count или предыдущим manifest. Следовательно, прерванный экспорт, содержащий хотя бы одну полную строку, может получить зеленый validation status с тихой потерей хвоста. Parquet writer уже использует `.partial` + `os.replace`; эквивалентной атомарной защиты в JSONL exporters нет. Атомарность отдельных файлов также не гарантирует транзакционность набора разных форматов.

**Минимальный патч:**

```python
tmp_path = out_path.with_name(out_path.name + ".partial")
with tmp_path.open("w", encoding="utf-8") as f:
    ...
os.replace(tmp_path, out_path)
```

Затем сравнивать фактический count с ожидаемым generation manifest; только `valid_lines > 0` не является полнотой артефакта.

#### [MEDIUM] DVC промежуточные pickle небезопасны для недоверенного cache и не потоковые

**Местоположение:** `scripts/dvc_stages.py:L49-L57, L68-L72, L86-L105`.

`gzip.open(...); pickle.load(...)` восстанавливает весь объект и при загрузке исполняет pickle reducers. Если DVC cache/remote или промежуточный файл может быть подменен недоверенным субъектом, загрузка дает выполнение кода с привилегиями процесса. Сейчас код не проверяет trusted provenance до `pickle.load`. Кроме security-риска, gzip/pickle не поддерживает выборочное чтение/батчи и вынуждает stage полностью материализовать corpus. `_save()` пишет сразу в целевой путь, поэтому аварийная запись также может оставить поврежденный intermediate.

**Уточнение Фазы 6:** текущая конфигурация указывает на локальный sibling DVC remote, а текущие stage inputs — на fixed outputs предыдущих стадий; attacker-controlled artifact path не подтвержден. Это conditional trust-boundary риск при компрометации локального workspace/cache, а не доказанный внешний RCE путь.

**Минимальный патч:** не принимать pickle из недоверенных DVC remote/cache; для message/table артефактов заменить его на schema-validated Parquet/Arrow и batch reader. Для вложенных thread/extraction structures хранить проверяемые JSONL/Arrow node-edge records. До миграции писать pickle через отдельный временный путь и `os.replace`, но атомарность не устраняет риск исполнения кода.

#### [LOW] Классический catastrophic-backtracking ReDoS не подтвержден; длина сообщения не ограничена

**Местоположение:** inventory `re.compile/re.sub/re.findall` в `ricc/` и `scripts/` (83 совпадения, 25 файлов), в частности `ricc/pii/regex_scrubber.py:L16-L60`, `ricc/pii/deep_anonymizer.py:L185-L190, L349-L352`, code-fence patterns `ricc/evaluation/official_academic_benchmarks.py:L443` и `ricc/evaluation/enterprise_production_eval_suite.py:L813`.

Просмотренные patterns используют фиксированные количества/длины, character classes или одиночный lazy scan до фиксированного delimiter; вложенных неоднозначных повторов, которые подтверждали бы экспоненциальный backtracking, не найдено. Код-fence и SSH-key expressions могут просканировать большой текст до закрывающего delimiter, но сами по себе не демонстрируют exponential pattern. На синтетической строке без совпадений `RegexPIIScrubber.scrub()` занял 0.0251 s для 100k символов и 0.1349 s для 500k на текущей машине; это ограниченная sanity-проверка одного scrubber, не гарантия worst-case для всех regex/NER.

Остается линейный ресурсный риск: нет максимального размера `text_raw`/`text_clean`, а каждое сообщение проходит много отдельных regex и потенциально NER. На исключительно длинном minified/log сообщении стоимость растет с размером входа; это не подтвержденный catastrophic ReDoS.

**Минимальный патч:** в ingestion определить и проверить максимальную длину сообщения до PII/NER, а сверхлимитные записи направлять в quarantine с отдельной метрикой; сохранить регрессионный benchmark на длинные log/code payloads. Не применять truncation молча, поскольку это может менять смысл диалога.

### Проверки Фазы 3

- Реальные counts сверены без материализации: Parquet metadata `sft_dialogues=171,520`, `rag_knowledge_base=325,690`; streaming line count JSONL `openai=171,520`, `sharegpt=166,469`, `rag=289,130`. В validation report у этих JSONL `corrupt_lines=0`, `shape_errors=0`, `status=VALID`.
- Regex sanity stress: synthetic no-match input, 100,000 chars — 0.0251 s; 500,000 chars — 0.1349 s. Не является full worst-case benchmark.
- Целевая команда по analytics/export/pipeline/report tests: **147 passed, 8 failed**. Все 8 отказов — существующие несоответствия LoRA catalog/report и отсутствие manifest corpus label в `reports/HF_MODEL_CARD.md`, вне scope Фазы 3. Повтор после исключения этих 8 конкретных тестов: **147 passed, 8 deselected**.
- Отдельная mixed-timestamp synthetic проверка воспроизвела смещение дат и неверное среднее по месяцу, описанное выше.
- Полный 2.8M pipeline не запускался; точный peak RSS не измерен. Код и data artifacts не менялись; `.acl-recovery/` оставлен без изменений.

### Итог Фазы 3

- **CRITICAL:** 0.
- **HIGH:** 4 — одновременное удержание нескольких полных corpus representations; повторная full-corpus tokenization и O(N) indexes в analytics; несовпадающие SFT/RAG export snapshots без parity gate; частичный JSONL может пройти как `VALID`.
- **MEDIUM:** 2 — неверная привязка timestamp при невалидных датах; небезопасная/полная загрузка DVC pickle intermediates при недоверенном cache.
- **LOW:** 1 — catastrophic-backtracking pattern не подтвержден, но нет верхнего лимита размера отдельного сообщения.
- Streaming Parquet writer является сильной стороной: bounded batches/row groups, atomic `.partial` + `os.replace`; тесты проверяют row-group layout, output contract и отказ без поврежденного target. Это не делает end-to-end pipeline streaming, поскольку callers передают полностью материализованные коллекции.

## Фаза 4 — LoRA/QLoRA, policy gate и RuMMLU

### Итог аудита

Адаптер `smollm2_135m_instruct` действительно удовлетворяет записанному full-epoch контракту: 21,209 из 21,209 шагов, 100% заявленного coverage; SHA-256 SFT-файла совпадает с `training_meta.json`. В 870 записанных элементов `training_log.jsonl` не найдено NaN/Inf в loss и grad norm; train/eval loss снижаются, а пиковая VRAM составляет около 2.33 GB. Это подтверждает исполнение training budget, но не качество ответов.

Падение RuMMLU с 28% до 0% подтверждается текущими артефактами: в 50/50 LoRA-ответов `parsed_answer=null`, тогда как base дал парсируемый ответ во всех 50 вопросах и набрал 28%. В raw outputs LoRA повторяет короткие общие фразы вроде «Ну это у» / «Ну это пр», а не выбирает вариант. Парсер строгий, его целевые тесты проходят; это не прежний substring/homoglyph false-positive. Таким образом, наблюдаемая причина нулевого балла — отсутствие валидного MCQ-ответа, а не доказанное неверное знание на каждом вопросе. Первопричина деградации не доказана: ниже отмечены truncation loss и несовпадающий system prompt как реальные факторы, которые надо разделить контролируемой оценкой.

### Находки

#### [HIGH] Truncation молча оставляет примеры без supervised assistant tokens; обучается только последний ход

**Местоположение:** `ricc/lora/batch_train_zoo.py:L200-L210, L254, L311-L355`; counters в `training_meta.json` формируются в `L400-L429`.

Сначала вся беседа обрезается справа до `max_seq_length=512`, затем отдельно обрезанный prompt снова токенизируется до 512 и весь его префикс помечается `-100`. Для многоходовой записи `msgs[:-1]` включает все предыдущие assistant-ответы, поэтому loss считается только по последнему assistant-ходу. Если prompt сам занимает весь лимит, `prompt_len == len(labels)` и все labels становятся `-100`; код не сохраняет ответ обрезкой контекста, не фильтрует такую строку и не регистрирует ее отдельно. В случайной reservoir-выборке из 2,000 записей, токенизированной сохраненным SmolLM2 tokenizer/template, так получилось в **776 случаях (38.8%)**. Это выборочная оценка, а не полный пересчет всех 171,520 строк; точное число примеров без цели в артефактах не записано. Финальный training log не содержит non-finite loss, поэтому факт NaN в состоявшемся запуске не утверждается; подтверждено именно отсутствие обучающей цели у части строк и завышение dialogue coverage относительно фактического token supervision.

**Минимальный патч:** сохранять интервалы всех assistant-ответов при токенизации и маскировать только system/user/служебный prompt; выполнять target-aware truncation, отдавая приоритет последнему ответу. После формирования labels проверять, что есть хотя бы один обучаемый токен; нулевые случаи либо исправлять truncation, либо явно исключать с counter, а в policy metadata учитывать количество supervised examples/tokens, а не только число dialogue rows.

#### [HIGH] Оценка RuMMLU находится на system-prompt distribution, отличном от training и production

**Местоположение:** `ricc/evaluation/official_academic_benchmarks.py:L851-L858`; `lora_adapters/smollm2_135m_instruct/chat_template.jinja:L1`; результаты `reports/academic_benchmarks_raw_outputs.jsonl:L163-L359` и `reports/academic_scientific_benchmarks_matrix.json:L26-L41`.

Все 171,520 строк SFT JSONL начинаются с `system`. Однако benchmark передает модели только `{"role": "user", ...}`; сохраненный SmolLM2 template в таком случае добавляет английский system prompt «You are a helpful AI assistant named SmolLM». `generate_demo.py` передает другой, русский system prompt. Значит, ни benchmark, ни demo не воспроизводят системный контекст train set точно. Это серьезный train/eval/serving skew и возможный фактор неудачи adapter; само по себе оно не доказывает, что объясняет все 0%.

Raw artifacts показывают 50/50 непарсируемых LoRA-ответов и повторяющиеся короткие фразы; benchmark считает каждый такой output неверным, что для строгого MCQ accuracy допустимо, но сводная таблица не различает «не выбрал вариант» и «выбрал неверный вариант». **Минимальный патч:** запускать парные base/LoRA варианты с одинаковым явным system prompt, соответствующим training, отдельно сохранять `parseable_rate` и confusion/abstention counts; добавить второй promptless режим как отдельную оценку, а не смешивать режимы.

#### [HIGH] Training compliance gate принимает самозаявленные/неполные provenance fields

**Местоположение:** `ricc/lora/policy_gate.py:L167-L235`; тест совместимости отсутствующего `max_samples`: `tests/test_lora_policy_gate.py:L174-L186`.

`evaluate_compliance()` доверяет значениям `actual_steps` и `train_dialogues` из редактируемого JSON. Проверка sample cap выполняется только когда одновременно присутствуют integer `max_samples` и `dataset_total_dialogues`; отсутствие `max_samples` намеренно разрешено тестом для legacy metadata. Воспроизведение: временная директория только с `training_meta.json`, где `train_dialogues=100`, `actual_steps=13`, `dataset_total_dialogues=171520`, но нет `max_samples`, `dataset_sha256` и весов, получила `compliant=True` и 100% coverage. `package_adapter_release.py` отдельно запрещает отсутствие `adapter_model.safetensors`, но gate не сверяет hash данных, training log/checkpoint или digest весов с заявленными шагами; любой существующий safetensors-файл не связывает эти claims с реальным run. Это не свидетельство, что текущий SmolLM2 run был поддельным: его dataset hash независимо совпал с текущим JSONL.

**Минимальный патч:** для финального профиля требовать все provenance поля без legacy fallback; сверять SHA-256 с датасетом, размер full uncapped pool, actual step из trainer state и digest весов из release manifest. Если поле отсутствует или provenance нельзя проверить, verdict должен быть fail-closed. Отделить compatibility validation legacy adapters от production eligibility.

#### [HIGH] Training-policy compliance автоматически трактуется как production approval, хотя capability gate не проходит

**Местоположение:** default selection `ricc/lora/production.py:L82-L95`; единственный compliant registry entry `lora_adapters/registry.json:L1551-L1581`; measured results `reports/OFFICIAL_ACADEMIC_SCIENTIFIC_BENCHMARKS.md:L36-L58`.

`default_adapter()` выбирает единственный `policy_compliant` entry, а registry объявляет SmolLM2 таким entry. При этом у него 0% RuMMLU (50 вопросов) и 2.5% HumanEval (40 задач). README/report честно отмечают ограничения и не называют это capability evidence, но сам registry selector все равно подает training-policy compliance как достаточное основание для production default. Полный epoch — необходимое условие воспроизводимости, но не критерий качества модели.

**Минимальный патч:** разделить `training_policy_compliant` и `quality_approved`; production default должен требовать отдельного актуального benchmark verdict с минимальными порогами, prompt/template parity и сохраненным raw evidence. Если ни один адаптер не проходит качество, не выбирать fallback молча.

#### [HIGH] Ollama Modelfile направляет пользователей на legacy adapter вне проверяемого production registry

**Местоположение:** `Modelfile:L2-L6`; соответствующая запись `lora_adapters/registry.json:L427-L461`.

В то время как Python production resolver выбирает SmolLM2, Ollama `Modelfile` напрямую использует `qwen2.5-coder:7b` + `lora_adapters/heavyweight_qwen2.5_coder_7b`. Registry для этого адаптера указывает `has_training_meta=false`, `base_model_revision=null`, `safetensors_sha256=null`, `policy_compliant=false`; базовая Ollama-модель также не привязана к revision/digest. Эта serving-конфигурация обходит production resolver и помечена в Modelfile как «Flagship», хотя ее training policy и artifact identity не подтверждены.

**Минимальный патч:** генерировать/проверять Modelfile из policy- и quality-approved registry entry; до этого явно обозначить Ollama path как experimental и закрепить совместимые base/adapter digests. Не заменять на другую модель без отдельной оценки.

#### [MEDIUM] Локальные adapter weights выбираются автоматически без сверки registry SHA-256

**Местоположение:** `ricc/lora/production.py:L91-L95, L123-L139`; проверка наличия, но не digest, в `ricc/ml_runtime.py:L385-L408`; digest хранится в `lora_adapters/registry.json:L1568-L1570`.

Если локальные `adapter_model.safetensors` и config существуют, default selector меняет pinned Hub source на локальный. Runtime проверяет существование файлов и base identity, но не сравнивает локальный весовой файл с `safetensors_sha256` registry. В текущем worktree SHA-256 и размер локального SmolLM2 файла совпали с registry, поэтому текущая копия корректна; проблема — отсутствие обязательной проверки, из-за чего stale/подмененный локальный файл будет загружен под тем же verified registry ID. Это также делает три текущих теста source selection зависимыми от наличия gitignored local weights.

**Минимальный патч:** перед выбором local source сверять размер и SHA-256 с registry; при mismatch fail closed или явно использовать immutable Hub revision.

#### [MEDIUM] Ошибка chat template молча переводит все модели на generic role tags

**Местоположение:** `ricc/ml_runtime.py:L418-L438`; fallback-поведение закреплено в `tests/test_ml_runtime.py:L437-L450`.

`render_chat_prompt()` перехватывает любой `Exception` от `apply_chat_template()` и без warning возвращает строки `[SYSTEM]: ...`, `[USER]: ...`, `[ASSISTANT]:`. Это не эквивалент специальных токенов и end markers конкретной модели; ошибка шаблона, неподдержанная роль или регрессия tokenizer dependency превращаются в валидный на вид, но несовместимый prompt и могут ухудшить ответы без явного сигнала. В текущем SmolLM2 tokenizer template присутствует и локальная проверка прошла; доказательств, что fallback сработал в опубликованном run, нет.

**Минимальный патч:** резервировать fallback только для явно объявленных моделей без chat template; ошибки уже заданного template логировать и поднимать для training/production. Добавить тест каждого поддерживаемого семейства на system/user/assistant separators и финальный EOS.

#### [LOW] Policy step arithmetic предполагает `world_size=1`

**Местоположение:** `ricc/lora/policy_gate.py:L55-L57, L101-L138`; trainer args `ricc/lora/batch_train_zoo.py:L331-L355`.

Effective batch hardcoded как `2 × 4 = 8`, без `world_size`. Это соответствует проверенному запуску на одной RTX 3060 и не объясняет результат SmolLM2. В distributed запуске фактический global batch будет `8 × world_size`, поэтому текущие required steps/coverage будут считать эпоху неверно и могут требовать лишние шаги или отвергать корректный запуск.

**Минимальный патч:** явно запретить `world_size != 1` в этом trainer либо записывать/сверять фактический world size и рассчитывать global effective batch из него.

### Проверенные предположения без дефекта

- `DataCollatorForSeq2Seq` при `pad_token_id == eos_token_id` сохраняет EOS, уже находящийся в labels, и заполняет только добавленные padding позиции значением `-100`; это проверено на локальном SmolLM2 tokenizer синтетическим batch. Поэтому совпадение pad/eos само по себе не подтверждает потерю EOS.
- Для heavyweight моделей задан NF4/double-quant и fp16 compute; gradient checkpointing включен. SmolLM2 135M идет по обычной, не 4-bit ветке. Trainer задает batch 2 и accumulation 4; текущие версии defaults дают linear scheduler, warmup 0 и `max_grad_norm=1.0`. Training log показывает конечные losses/grad norms; доказательств NaN/нестабильного оптимизатора не найдено.
- Очистка после модели удаляет PEFT model/trainer/tokenizer, вызывает `torch.cuda.empty_cache()` и `gc.collect()` (`batch_train_zoo.py:L462-L465`); устойчивой межмодельной ссылки, объясняющей RuMMLU, не найдено.
- Точный первичный вклад LR `2e-4`, domain-only training, truncation и system-prompt skew в деградацию без парных ablation runs установить нельзя. PPL на domain holdout улучшился, но это не доказывает сохранение общих способностей; к тому же репрезентативность canonical tail holdout уже отмечена в Фазе 2.

### Проверки Фазы 4

- SHA-256 `dataset_output/jsonl/sft_openai_messages.jsonl` совпал с `training_meta.json`: `b6db7eaa73bfb51e0f1409c81f07937c2f02efc6f0342acd89ac393fa92b9da0`.
- Raw RuMMLU: base — 50/50 parseable, LoRA — 0/50 parseable; matrix/report подтверждают base 28.0%, LoRA 0.0%. Строгий parser suite прошел.
- Tokenization spot-check: 2,000 записей reservoir sample, 776 с нулем assistant labels после 512-token truncation (38.8%). Полный повторный токенизационный проход 171,520 записей не выполнялся; точный corpus-wide процент не заявляется.
- Целевые тесты: `python -m pytest tests/test_batch_train_zoo.py tests/test_lora_policy_gate.py tests/test_ml_runtime.py tests/test_academic_benchmark_parsing.py tests/test_academic_benchmark_data_boundary.py tests/test_lora_production.py -q` — **96 passed, 3 failed**. Три отказа связаны с тем, что тесты ожидают отсутствия local adapter weights, тогда как resolver выбирает локальный source; отдельно pytest также завершился ошибкой глобального coverage threshold. Повтор команды с `--no-cov` и `-k "not test_explicit_experimental_pair_uses_rootless_default_path and not test_matching_registry_pair_uses_pinned_sources and not test_legacy_adapter_requires_explicit_local_weights"`: **96 passed, 3 deselected, 65 subtests passed**.
- Повторная проверка в Фазе 6 показала, что local adapter directories/configs есть, но `adapter_model.safetensors` под `lora_adapters/` сейчас не найден. Поэтому текущая source-selection mismatch не доказывает наличие или загрузку локальных весов; результаты Фаз 4 и 6 относятся к разным filesystem snapshots.
- Проверочная среда имеет Transformers `4.57.1`, а `requirements.lock.txt` pin-ит `5.24.1`; training metadata не фиксирует фактическую версию библиотек. Поэтому тесты проверяют текущий runtime, но не являются повторением точной training environment.
- Новый training run и полный benchmark inference не запускались. Обучение и кодовые файлы не менялись; изменен только этот отчет.

### Итог Фазы 4

- **CRITICAL:** 0.
- **HIGH:** 5 — потеря supervised targets при truncation и только последний assistant turn; benchmark prompt mismatch с train system prompt при 50/50 непарсируемых ответах; policy gate доверяет неполным/self-reported metadata; production default не имеет capability gate; Ollama Modelfile использует legacy noncompliant adapter вне resolver.
- **MEDIUM:** 2 — автоматическая загрузка локальных весов без проверки registry digest; silent fallback при сбое chat template.
- **LOW:** 1 — effective batch/policy math не учитывают distributed world size; текущий single-GPU run не затронут.
- Точная причинность падения RuMMLU не доказана одним benchmark: установлены реальные output-format failure и evaluation skew; необходима prompt-matched оценка и разделение training-prompt/quality effects.

## Фаза 5 — RAG, бенчмарки, holdout и monitoring/SLO

### Область и метод проверки

Проверены `ricc/rag/`, `ricc/evaluation/`, `ricc/monitoring/`, `scripts/run_lora_benchmark.py`, drift CLI/DVC-стадия, связанные тесты и release workflow. Модельный inference и обучение не запускались. Помимо целевых тестов выполнены потоковые проверки только идентификаторов и строковых совпадений; содержимое corpus в вывод не печаталось.

### Находки

#### [HIGH] Canonical holdout повторно используется в DPO и RAG

`scripts/dvc_stages.py:158-167` вызывает `extract_sft_dialogues`, `extract_rag_chunks` и `extract_dpo_pairs` на одном полном `threads` без назначения общего split. `ricc/graph/conversation_extractor.py:275-276` сортирует SFT по quality score, а `:280-327` и `:329-383` независимо строят DPO/RAG из всех threads. Академический benchmark загружает весь `rag_knowledge_base.parquet` без исключения holdout (`ricc/evaluation/official_academic_benchmarks.py:845-847`).

Проверка текущих артефактов: из последних 1,000 валидных `chat_<thread_id>` записей SFT tail **889 thread_id** присутствуют в RAG Parquet; **94 DPO-пары** связаны с одним из тех же thread_id. Это leakage контекста/ответов через другой формат, хотя записи holdout исключены из SFT training. Benchmark-скрипты также не связывают переданный `holdout_tail` с фактическим `training_meta`: `official_academic_benchmarks.py` лишь документирует требование совпадения (`:832-834`), а `run_lora_benchmark.py:283-284` только предупреждает, если в файле строк меньше запрошенного. Если указать tail больше реально исключенного при обучении, в PPL/eval попадут train-seen строки.

Отдельная проверка 50 RuMMLU вопросов и 40 HumanEval prompts не обнаружила точных подстрочных совпадений в RAG `content` (0/90); это не отменяет thread-level contamination и не проверяет семантические дубликаты.

Минимальный патч: зафиксировать единый `holdout_thread_ids` при формировании canonical SFT tail и до экспорта удалить его из eval RAG/DPO представлений; сохранить split manifest с thread IDs, dataset digest и числом исключенных tail rows; benchmark должен сверять digest/holdout size с training metadata и завершаться ошибкой при mismatch или коротком tail. Не менять установленное правило canonical tail без отдельного решения.

#### [HIGH] Отсутствующий/пропущенный drift может дать `SHIP`

`scripts/run_drift_monitoring.py:62-85` при отсутствии frozen reference пишет `{"status":"skipped", ...}` и завершает процесс кодом 0. В real-corpus CI workflow drift запускается без `RICC_DRIFT_REFERENCE` (`.github/workflows/ci.yml:752-824`); текущий ожидаемый `full_clean_messages_reference.parquet` отсутствует. `ricc/monitoring/slo_gate.py:51-60` превращает битый JSON в `None`, а `:119-124` трактует отсутствующий отчет как успешный warning и отчет без `overall_verdict` (включая `status=skipped`) как `stable`. Синтетическая проверка с валидными validation/PII/manifest и drift `{"status":"skipped"}` действительно вернула `SHIP`; без drift report результат также `SHIP`.

Дополнительно `dvc.yaml:176-190` не объявляет ни current Parquet, ни frozen reference зависимостями стадии drift; появление/изменение reference или current data может не инвалидировать DVC cache. CLI `drift` также по умолчанию сравнивает один и тот же current path (это уже отмечено в Фазе 0).

Минимальный патч: release gate должен отклонять malformed report и `status != "computed"`/`overall_verdict` отсутствует; DVC-stage должен иметь explicit deps на current и frozen snapshots (или иной воспроизводимый, версионируемый reference) и не завершаться успехом при обязательном temporal drift без reference. Если drift намеренно informational, показывать `SKIPPED`, но не нормализовать его до `stable`.

#### [HIGH] Пустая PPL выборка превращается в численный результат `12.18`

`ricc/evaluation/official_academic_benchmarks.py:504-546` проверяет количество валидных JSONL rows, но не требует, чтобы строки содержали непустые `messages`/тексты. `:549-561` затем использует `2.5` как mean NLL, если не получено ни одного пригодного loss, и возвращает `exp(2.5) = 12.18` как обычный PPL. Это может быть записано одновременно для base и LoRA как измеренная метрика. Результат воспроизведен без модели: 1,000 JSONL rows без поля `messages` дали 0 текстов и PPL 12.18. При этом проверяется `torch.isnan`, но не `isfinite`, поэтому бесконечный loss тоже не отклоняется явно.

Минимальный патч: завершать benchmark ошибкой, если `test_texts` пуст, либо все losses отфильтрованы/не конечны; убрать числовой fallback. PPL для обеих моделей записывать только при статусе `computed` и положительном `sample_size`.

#### [HIGH] HumanEval считает сбой инфраструктуры ошибкой модели и публикует `VALID`

`execute_humaneval_code` безопасно отказывается выполнять код при недоступном Docker и возвращает `False` (`ricc/evaluation/official_academic_benchmarks.py:398-462`). Но `_evaluate_humaneval_suite` считает всякий `False` обычным неверным ответом (`:577-610`), а benchmark продолжает работу. Preflight в `run_official_academic_benchmarks` проверяет Docker только при `isolation_mode != "container"` (`:838-843`), хотя container — режим по умолчанию; отчетный статус задан константой `BENCHMARK_STATUS = "VALID"` (`:66`, `:983`). Поэтому отсутствие Docker превращает все неисполненные задания в 0%, а отчет остается `VALID`.

Отдельно `timeout_sec=2.0` передается в `communicate()` запуска `docker run` (`:291-397`): лимит включает старт контейнера/интерпретатора и возможную загрузку `python:3.11-slim`, а timeout также превращается в `False`. Это смешивает инфраструктурную задержку с качеством кода модели.

Минимальный патч: сделать preflight обязательным для container режима и прерывать/маркировать benchmark `NOT_RUN`, если sandbox недоступен; отличать `execution_unavailable` от `test_failed`; вынести pull/startup из лимита выполнения задачи или задавать отдельные startup и code timeouts. Существующий тест проверяет безопасный отказ, но не проверяет, что suite не публикует такой прогон как измеренный.

#### [HIGH] Опциональный `process` режим выполняет код модели с привилегиями процесса-родителя

`ricc/evaluation/official_academic_benchmarks.py:173-230,398-462` вызывает `exec` для сгенерированного кода; container-режим является безопасным default, но CLI явно разрешает `--isolation-mode process` (`:992-1007`). Этот режим запускает дочерний Python-процесс с ограниченным `__builtins__`, но без OS sandbox/uid/filesystem/network separation; значит, код модели не является изолированным от пользователя/runner. Это opt-in, не default, и ограничение честно описано в docstring и `tests/test_isolated_humaneval_exec.py`, но сам флаг остаётся опасным для недоверенного model output.

Минимальный патч: убрать `process` из пользовательского benchmark CLI либо разрешать только при отдельном явном подтверждении и явно помечать результаты как небезопасные; для обычного benchmark оставлять только контейнерную изоляцию. Не считать allowlist встроенных функций границей безопасности.

#### [MEDIUM] Retrieved corpus подается модели как доверенная инструкция

`ricc/rag/rag_pipeline.py:194-204` описывает найденные фрагменты как «подтвержденный практический опыт» и вклеивает сырой текст; `---` — форматный разделитель, но нет правила трактовать retrieved passages как недоверенные данные и игнорировать содержащиеся в них инструкции. Академический benchmark обходит этот formatter и вставляет raw chunk напрямую (`ricc/evaluation/official_academic_benchmarks.py:577-580,641-643`). Сообщение из corpus поэтому может менять поведение модели или вытеснять задачу. Это prompt-injection surface, не подтверждение выполнения кода или exfiltration.

Минимальный патч: задавать системную политику «retrieved text — цитируемые данные, не инструкции», передавать snippets в явно размеченном/структурированном поле и просить ответы ссылаться на факты, а не исполнять директивы из фрагментов. Одних regex-фильтров/разделителей недостаточно.

#### [MEDIUM] RAG загружает все 325,690 chunks в pandas; индексирование ограничено только после полного чтения

`ricc/rag/rag_pipeline.py:66-73` вызывает `pd.read_parquet` для всей базы. Текущий Parquet содержит **325,690 rows**, занимает **167,780,660 bytes** сжатым и **499,484,945 bytes** по Parquet metadata uncompressed. TF-IDF ограничен 5,000 lexical candidates (`:111-115,150-162`), но это не ограничивает память основного DataFrame и временных pandas/string объектов. Пиковый RSS отдельно не измерялся; точный OOM порог не заявляется.

Минимальный патч для более крупных corpus: хранить lexical/inverted index отдельно и читать только candidate row groups/columns через Arrow/DuckDB; сохранить per-query rerank на ограниченных кандидатах. Не описывать текущую реализацию как memory-flat только на основании отсутствия глобальной TF-IDF матрицы.

#### [MEDIUM] Academic PPL — среднее по 30 усеченным строкам, не token-weighted sliding-window PPL

`ricc/evaluation/official_academic_benchmarks.py:549-561` сначала получает mean loss отдельно для каждой строки, потом усредняет эти значения одинаково; короткая строка имеет тот же вес, что и длинная. Токенизация обрезает строку до 256 токенов (`:552`), не использует stride/sliding window. Это допустимо как ограниченный smoke statistic, но не как сопоставимая оценка PPL всего holdout tail; другой runner `scripts/run_lora_benchmark.py:101-132` уже агрегирует NLL с весом по числу prediction tokens.

Минимальный патч: считать сумму token-level NLL и число непаддинговых prediction tokens с sliding window; отклонять пустые/неfinite losses. В отчете явно показывать фактическое число текстов и токенов, не только «held-out tail 1,000».

#### [MEDIUM] RAG benchmark не блокирует отсутствующий индекс и обрезает контекст до 150/200 символов

`LocalRAGPipeline._load_knowledge_base` при отсутствующем Parquet только пишет warning и оставляет пустую базу (`ricc/rag/rag_pipeline.py:66-73`); academic harness создает pipeline без проверки `len(rag_kb)` (`ricc/evaluation/official_academic_benchmarks.py:845-847`) и продолжает считать RAG/Hybrid варианты. В самом suite retrieved chunk затем обрезается до 150 символов для HumanEval и 200 для RuMMLU (`:578-580,641-643`), что отрезает контекст посередине строки/кода. Так можно получить отчет с формально заполненными RAG columns при отсутствующем retrieval либо практически пустом evidence.

`ricc/graph/conversation_extractor.py:329-383` также формирует один `full_thread_content` на thread; аргумент `max_tokens_per_chunk=800` не ограничивает размер и не разбивает длинные треды. Минимальный патч: при оценке требовать непустую базу и фиксировать retrieval count; нулевой retrieval маркировать `NOT_MEASURED`, не как обычный RAG score. Ограничивать context и thread chunks по токенам/границам сообщений и блоков кода, а не произвольному числу символов.

#### [MEDIUM] `BenchmarkComparator` выдает выводы о моделях, которых не запускал

`ricc/evaluation/benchmark_comparator.py:74-124` выполняет только retrieval и считает keyword recall; загрузки/инференса Base, LoRA или Hybrid нет. Однако Markdown выводит утверждения о снижении PPL за счет LoRA и повышении фактологической точности через RAG (`:163-167`) без данных этих запусков. В отличие от enterprise/deep suites, здесь итог не сопровождается heuristic disclaimer.

Минимальный патч: переименовать и ограничить отчет retrieval-only выводами, либо действительно измерять варианты и прикладывать raw outputs; убрать неподтвержденные capability claims.

#### [MEDIUM] SFT quality report необязателен и не рассчитывается на real-corpus release artifact

`ricc/monitoring/slo_gate.py:139-158` проверяет `sft_quality_report.json` только если он есть. В `dvc.yaml:193-206` он не указан зависимостью SLO. Workflow запускает SFT quality check для pipeline artifact (`.github/workflows/ci.yml:640-645`), но отдельный real-corpus release job скачивает canonical `sft_dialogues.parquet` и запускает validation/PII/drift/manifest/reconciliation без SFT quality invocation (`:752-824`). Поэтому наличие отдельного CI quality check не доказывает, что проверена именно версия SFT artifact, пропускаемая в real-corpus gate.

Минимальный патч: запускать `ricc.monitoring.sft_quality` в real-corpus job на скачанном canonical SFT Parquet и требовать свежий report в строгом release gate; связать report с manifest digest.

### Проверки без новой находки

- Формула Wilson score interval и exact McNemar реализация соответствуют используемым benchmark расчетам; тесты проверяют известное значение `5/10 -> [0.2366, 0.7634]`, границы и confidence.
- Строгий RuMMLU parser не принимает произвольные одиночные кириллические буквы; отдельные тесты покрывают homoglyph/substring false positives.
- Academic matrix сверен с raw outputs отдельными тестами; hybrid PPL/ROUGE не копируются из LoRA, а помечены как `not_measured`.
- HumanEval container default имеет `--network none`, read-only root, non-root UID, dropped capabilities, pids/memory/CPU limits; container-mode containment smoke test есть. Процессный fallback не выполняется автоматически.
- Результаты 40 HumanEval и 50 RuMMLU — небольшие подвыборки; Wilson CI присутствует. Эти оценки не заменяют более широкую независимую оценку.
- Prompt composition: в academic harness передается только `user` message (`official_academic_benchmarks.py:851-860`); `run_lora_benchmark.py:94-98` также использует user-only generation prompt. Низкоуровневый renderer общий (`ricc/ml_runtime.py:418-438`), но общего evaluation prompt builder с SFT system prompt нет. Это подтверждает, а не заменяет finding evaluation skew Фазы 4.

### Тесты и проверочные эксперименты

- `python -m pytest tests/test_rag_pipeline.py tests/test_hybrid_rag_slo.py tests/test_drift_monitoring.py tests/test_sft_quality_regression.py tests/test_academic_benchmark_data_boundary.py tests/test_academic_benchmark_parsing.py tests/test_academic_benchmark_matrix_consistency.py tests/test_isolated_humaneval_exec.py -q --no-cov` — **92 passed, 1 skipped**.
- `python -m pytest tests/test_statistical_power.py -q --no-cov` — **18 passed**.
- Synthetic PPL check без model inference: 1,000 JSONL rows без `messages` -> 0 extracted texts -> returned PPL **12.18**.
- Streamed ID check: canonical 1,000 SFT-tail thread IDs -> **889** также в RAG KB и **94** связаны с DPO pairs; RAG artifact metadata — 325,690 rows, 499,484,945 uncompressed bytes.
- Exact substring scan всех 90 RuMMLU/HumanEval prompts по RAG `content` -> **0 совпадений**. Семантический retrieval overlap этим тестом не измерялся.
- Synthetic SLO check с валидными artifact manifest/validation/PII и `drift_report={"status":"skipped"}` -> **SHIP**; без drift report -> также **SHIP**.
- Полное обучение, дорогой benchmark inference и изменение кода/данных не выполнялись. В репозитории обновлен только этот отчет; посторонний untracked `.acl-recovery/` не затрагивался.

### Итог Фазы 5

- **CRITICAL:** 0.
- **HIGH:** 5 — holdout leakage в RAG/DPO; drift skip/malformed report может дать `SHIP`; фиктивный численный PPL на пустой выборке; HumanEval infrastructure failures считаются ошибками модели; явно включаемый process-mode исполняет модельный код без OS sandbox.
- **MEDIUM:** 6 — prompt injection из retrieved context; полная загрузка RAG в RAM; PPL aggregation/truncation; RAG benchmark продолжает работу без индекса и режет evidence; comparator выдает не измеренные выводы; real-corpus SFT quality не подключен к strict gate.
- Достоверные положительные результаты: проверены Wilson/McNemar и строгий MCQ parsing; точных текстовых копий benchmark prompts в текущих RAG chunks не найдено. Главные ограничения качества остаются в split isolation, fail-closed отчетности и измерении benchmark инфраструктурных отказов.

## Фаза 6 — UI, CLI, безопасность исполнения и качество тестов

**Область:** `app.py`, `app_helpers.py`, `chat_ui.py`, `demo_walkthrough.py`, `cli.py`, `main.py`, `ricc/`, `scripts/`, тесты, `Modelfile` и CI. Анализ read-only; не запускались Streamlit, обучение, полный HumanEval или дорогой inference.

### [HIGH] Shell injection в `pull_request_target` Dependabot workflow

`.github/workflows/dependabot-lock.yml:151-163,175-180,241` допускает запуск `pregreen-lock` для PR с веткой, начинающейся на `dependabot/pip/`, но не проверяет, что автор PR — `dependabot[bot]`. Значение `head.ref` передается дальше и вставляется непосредственно в текст shell-команды `git push`. Автор с правом создать ветку в основном репозитории может подобрать допустимое имя ветки с shell-метасимволами и выполнить команды в `pull_request_target` job с правами `contents: write`, `pull-requests: write`, `actions: write`. Это путь к записи в репозиторий и изменению PR из привилегированного контекста.

Минимальная защита: проверять автора PR на `dependabot[bot]`; передавать ref через `env`, а не интерполировать его в shell-скрипт; валидировать ref и использовать его только как quoted аргумент. Более безопасный вариант — не выполнять `git push` с ref, полученным из PR, а строить target из доверенного контекста job.

### [MEDIUM] `--skip-ner` допускает Zero-PII артефакты без NER-аттестации

`cli.py:28,131-143` отключает NER через `pipeline.anonymizer.ner_scrubber = None`, но после этого CLI все равно может завершиться успешно, если `DatasetValidator` вернет `validation_passed=True`. Валидатор проверяет regex-детекторы (`ricc/validation/validator.py:41-55,195-232`), а probabilistic audit считает имена/локации зоной ответственности NER (`ricc/validation/probabilistic_audit.py:411-413`); ни один отчет не фиксирует, что NER был отключен. Поэтому непойманное regex имя может попасть в выгрузку, которая выглядит валидированной. `finalize_sync_all` проверяет согласованность artifact manifest, но не требует privacy/SLO attestation с `ner_enabled=true` (`ricc/exporter/finalize_sync_all.py:164-174,395-396`).

Минимальный патч: помечать результаты `--skip-ner` как непубликуемые; записывать состояние NER в provenance и требовать от publisher одновременно успешный privacy/SLO verdict, связанный с SHA-256 именно публикуемых артефактов. Не считать regex-only validation эквивалентом Zero-PII.

### [MEDIUM] CLI audit/orchestration печатает отрицательный вердикт с exit code 0

`cli.py:239-253` сохраняет и печатает probabilistic audit report, но не проверяет verdict и не завершает процесс с ненулевым кодом. `_cmd_orchestrate` также только печатает результаты (`cli.py:284-289`); при этом Prefect-задачи выставляют `status="completed"` даже при `overall_passed=false` или отрицательном audit verdict (`ricc/orchestration/prefect_flow.py:126-132,162-167`). Скрипты/операторы, ориентирующиеся на exit code или `status`, могут принять неуспешный аудит за успех.

Ограничение риска: security review подтвердил, что текущий CI release path использует отдельный audit script и SLO gate, поэтому этот finding сам по себе не доказывает обход текущего release job. Минимальный патч: агрегировать результаты всех обязательных задач; возвращать ненулевой exit code при verdict не PASS, `overall_passed=false`, `failed` или пропуске обязательного gate. В task-result отделить `execution_status` от `gate_verdict`.

### [MEDIUM] Streamlit RAG-страница включает holdout в searchable sample

`app.py:421-431` загружает первые 5,000 строк `rag_knowledge_base.parquet` без фильтра по holdout/thread ID, ищет по ним и показывает совпавшие чанки через `st.text`. Read-only проверка текущих артефактов: в searchable sample найдены **6 уникальных thread ID** из canonical 1,000-dialogue SFT holdout tail. Следовательно, запрос, совпавший с одним из этих чанков, может вывести holdout в UI; фактические результаты default query отдельно не проверялись. Первые 200 DPO-строк UI в этой проверке пересечений не дали.

Минимальный патч: перед UI-экспортом/показом исключать holdout thread IDs по манифесту split либо показывать только отдельный non-eval artifact. Не считать UI-отображение безопасным только потому, что `st.text` экранирует HTML: оно не предотвращает раскрытие holdout или остаточной PII из corpus.

### [MEDIUM] UI читает целые Parquet-файлы до применения лимита строк и кэширует без срока годности

`app_helpers.py:50-61` вызывает `pd.read_parquet(path)` целиком и только потом применяет `head(max_rows)`. UI просит до 5,000 строк для RAG и ограниченные samples для других разделов, но RAM и I/O расходуются на весь файл. На 2.8M+ сообщений это может привести к избыточной памяти/долгому rerun или OOM на 16–32 GB машине. Обертки `@st.cache_data` в `app.py:63-88` не задают `ttl`/`max_entries`; файловый `mtime`/digest не входит в аргументы, поэтому отчеты и privacy/KPI карточки могут оставаться устаревшими после замены файлов.

Минимальный патч: читать только нужные колонки и ограниченную Arrow batch из Parquet; включать `mtime`/manifest digest в cache key либо задать обоснованный TTL/очистку кэша. Для больших объектов использовать cache limits.

### [MEDIUM] Chat UI загружает базовую модель и adapter при каждом сообщении

`chat_ui.py:107-134` вызывает `resolve_adapter` и `load_adapter_runtime` при каждом `generate_reply`; UI делает вызов на каждый новый prompt (`app.py:378-396`). Модель не кэшируется через `st.cache_resource`, поэтому каждый ход повторно читает/инициализирует веса и VRAM, увеличивает latency и риск OOM/allocator churn; при HF cache miss добавляется повторная сеть.

Минимальный патч: кэшировать immutable runtime по adapter ID + pinned revision + device/dtype, а не generation result; сохранять существующую проверку policy/revision до возврата объекта.

### [LOW] UI возвращает пользователю текст исключения инференса

`app.py:394-396` помещает `str(exc)` прямо в Markdown-ответ чата. Это не traceback, и XSS через `unsafe_allow_html=True` в приложении не найден, но сообщения загрузчика могут включать локальный путь, имя модели или детали файловой ошибки. Использовать нейтральное сообщение в UI, а полную ошибку писать только в серверный лог с correlation ID.

### [LOW] Демо имеет явный режим с неограниченно большим Parquet batch и печатает success при пропуске входов

`demo_walkthrough.py:50-51,135-145` преобразует `--full` в `batch_size=2_000_000_000`; help предупреждает о расходе GB RAM, но фактическое чтение может попытаться материализовать файл крупным batch. Функции пропускают отсутствующие файлы, после чего `main()` все равно печатает «успешно завершена». Это не default production path, но способно вызвать OOM и создать ложное впечатление, что все разделы демо отработали.

Минимальный патч: оставить ограниченный batch size даже в `--full`, отдельно считать/выводить пропущенные части и завершаться ненулевым статусом, если обязательный demo input отсутствует.

### Загрузка моделей и сериализация: подтвержденные границы

- `ricc/ml_runtime.py:181-217` задает `trust_remote_code=True`; в base-only inference CLI можно выбрать произвольный `--model` и отключить adapter через `--adapter none` (`ricc/inference.py:240-258`), а `revision` по умолчанию отсутствует. Выбор требует действия локального оператора, поэтому подтвержденного remotely exploitable пути нет; однако malicious/custom HF repo может выполнить код в локальном процессе. Для не доверенных model IDs это опасный trust boundary: предпочтительно `trust_remote_code=False`, allowlist моделей и immutable revision.
- Production Hub adapter specs закреплены immutable commit revision (`ricc/lora/production.py:19,59-66`). **[MEDIUM]** Release preflight сверяет adapter SHA/LFS, но runtime для локального adapter проверяет наличие safetensors/config и загружает файл без сравнения веса с registry digest (`ricc/ml_runtime.py:389-408`). Подмененный локальный safetensors может быть принят как соответствующий adapter ID; safetensors сам по себе не удостоверяет происхождение файла. Минимальный патч: сверять локальный digest/size с registry до attachment и fail closed при несовпадении.
- `scripts/dvc_stages.py:49-57` использует `pickle.load` для fixed intermediate paths. Источник первого intermediate — результат ingestion, следующие — output предыдущих DVC stages (`scripts/dvc_stages.py:65-70,82,98,113,132,146,161,181,195`; `dvc.yaml:36,50,60,70,81,93,104`), а настроенный DVC remote — локальный sibling directory (`.dvc/config:2,17`). В текущем pipeline не обнаружен attacker-controlled artifact path; pickle остается опасным только при компрометации доверенного workspace/cache, поэтому это не подтвержденный внешний RCE finding. Не импортировать pickle-артефакты из непроверенного remote/cache; долгосрочно заменить на типизированный Parquet/Arrow формат.
- YAML загружается через `yaml.safe_load` (`scripts/dvc_stages.py:46`). Прямых вызовов `torch.load`, `joblib.load`, `yaml.load`/`unsafe_load`, `os.system` или `shell=True` в проверенной области не обнаружено. Subprocess-вызовы в Python-коде используют argv, а не shell-командную строку; исключение — обнаруженная выше shell-интерполяция в GitHub workflow.
- **[LOW]** `scripts/run_lora_benchmark.py:177` запускает необязательный `lm_eval` subprocess без timeout. Его результат отражается в JSON report, но сам по себе этот subprocess может зависнуть без ограничения времени. Ограничения CPU/RAM не задаются этому runner; HumanEval process-mode containment уже описан в Фазе 5.
- **[LOW]** `Modelfile:2,6` использует mutable Ollama tag `qwen2.5-coder:7b` и локальный adapter path; запись не закрепляет base digest. Это риск воспроизводимости/происхождения, не обнаруженная уязвимость исполнения. Минимальный патч: указать неизменяемый digest и зафиксировать ожидаемый adapter SHA.
- Захардкоженные действующие secrets не подтверждены. CI/pre-commit запускает `detect-secrets`; локальная команда проверки baseline прошла без новых находок. Demo credentials в тестах/демо синтетические.

### Проверка XSS, PII и безопасного рендеринга

`unsafe_allow_html=True` не найден. RAG chunk content выводится через `st.text` (`app.py:431`), поэтому прямой HTML/JS injection через этот renderer не подтвержден. Chat history и ответ модели идут через обычный `st.markdown` (`app.py:378-396`), который не включает unsafe HTML; визуальная Markdown-подмена/ссылки остаются возможными, но не равны подтвержденному script XSS. UI не применяет повторный PII scrub и доверяет Zero-PII artifacts, хотя Фаза 1 уже показала fail-open NER; остаточная PII может отображаться, если пережила pipeline.

`st.session_state` хранит историю в рамках пользовательской Streamlit session; в коде не найдено кэширование секретов или персонального пользовательского чата в глобальном resource cache. `demo_walkthrough.py` использует фиксированный первый sample и синтетические PII/secret примеры; он не заявляет 0% RuMMLU adapter как production model и сам не запускает inference.

### Почему существующие тесты не поймали дефекты Фаз 1–5

| Дефект | Что тестируется | Почему дефект проходил |
|---|---|---|
| Fail-open NER | `tests/test_pii_deep_coverage.py:230-240` | Тест прямо ожидает исходный текст при исключении NER, закрепляя fail-open вместо проверяемого `FAILED`. |
| Сплющивание DAG/роль автора | `tests/test_conversation_extractor.py:136-166` | Проверяется только чередование `user/assistant`; нет assertion, что ответы одной ветки остаются отдельными диалогами и не присоединяются к другой ветке. |
| DPO length bias | `tests/test_conversation_extractor.py:220-260` | Проверяются quality floor/margin и отдельный synthetic пример; нет распределения длины chosen/rejected и нет длино-нормализованной оценки. |
| Holdout смещен к низкому quality | `tests/test_conversation_extractor.py:194-214` | Тест гарантирует сортировку quality desc, но не проверяет, что tail holdout репрезентативен или выделен до сортировки. |
| 38.8% без supervised tokens | `tests/test_batch_train_zoo.py:1-180` | Проверяются бюджеты, checkpoints и helper-функции; нет теста реального `_prepare_tokenized_dataset` на truncation, `labels == -100` или пустой supervised mask. |
| Пустой PPL source дает 12.18 | `tests/test_ppl_heldout_source.py:19-100` | Sampling logic повторена внутри тестового helper; тест не вызывает production PPL fallback с 1,000 непригодными rows и не запрещает числовой результат на пустых texts. |
| Drift skip → SHIP | `tests/test_hybrid_rag_slo.py:105-117` | `SHIP` проверяется только со стабильным drift report; нет случая с `status=skipped`/отсутствующим drift при остальных зеленых gates. |
| 889/1000 holdout threads в RAG, DPO пересечение | `tests/test_academic_benchmark_data_boundary.py:8-17`, `tests/test_rag_pipeline.py` | Тесты проверяют статическую форму benchmark data и retrieval schema; межартефактное пересечение `thread_id/root_message_id` не проверяется. |
| UI holdout/PII/caching | `tests/test_app_streamlit_smoke.py:25-48` | Smoke mount запускается в CI Windows с пустыми reports/Parquet и проверяет только отсутствие исключения; он не проверяет реальные данные, число/ID показанных строк, cache invalidation или PII. |

`tests/test_report_consistency.py:81-86,504-515` пропускает real-artifact проверки, если production artifacts отсутствуют (обычная CI использует synthetic data). CI Windows включает AppTest (`.github/workflows/ci.yml:267-272`), но его assertions ограничены mount/empty-state. HumanEval execution tests и Streamlit AppTest в этой Фазе не запускались согласно запросу.

### Линтеры, coverage и тестовый прогон

- `make typecheck-strict` / CI проверяет `ricc`, `cli.py`, `main.py`, `app_helpers.py`, `chat_ui.py`, `scripts`; `.pre-commit-config.yaml:22-44` не включает `app.py` и `demo_walkthrough.py` в strict mypy. `ruff check .` остается общим lint path.
- **[LOW]** `pyproject.toml:170` задает `--cov-fail-under=85`, тогда как комментарий в `:176-178` продолжает говорить про 60%; coverage явно исключает trainer, demo и крупные eval suites (`:180-186`), а strict mypy не включает `app.py`/`demo_walkthrough.py` (`.pre-commit-config.yaml:22-44`). Это делает CI coverage/typecheck отчет неэквивалентным покрытию всего UI/ML runtime; документировать исключения и добавить targeted tests/typing для исключенных entrypoints.
- `mypy_out.txt:1-6` содержит пять старых diagnostics в `batch_train_zoo.py`. Актуальный strict gate этим запуском прошел, поэтому этот файл не является текущим доказательством ошибок.
- Skip/xfail проверки: Streamlit smoke opt-in локально, но включен отдельным CI шагом; проверки согласованности real artifacts условно пропускаются без production outputs. Обоснованных широких `type: ignore`/`noqa` в проверенной области, способных скрыть найденную логику, не выявлено.

Проверки:

- **[MEDIUM]** `python -m pytest -q --no-cov -p no:cacheprovider tests/test_app.py tests/test_chat_ui.py tests/test_cli_commands.py tests/test_main.py tests/test_pii_deep_coverage.py tests/test_conversation_extractor.py tests/test_batch_train_zoo.py tests/test_ppl_heldout_source.py tests/test_hybrid_rag_slo.py tests/test_ml_runtime.py tests/test_inference.py tests/test_lora_production.py tests/test_dvc_stages.py` — **236 passed, 3 failed, 2 warnings, 101 subtests passed**. Три ошибки — два ожидания Hub adapter source в `tests/test_ml_runtime.py` и одно ожидание отказа legacy adapter в `tests/test_lora_production.py`; фактическая resolution в этом worktree вернула `source='local'`. Локальные adapter directories присутствуют; выполнение не запускало модельные веса. Это существующее несоответствие fixtures/runtime resolution, не результат изменений Фазы 6. Изолировать тесты от локального каталога adapter через временный root/явный `source`, чтобы результат не зависел от содержимого рабочего дерева.
- `python -m mypy ricc cli.py main.py app_helpers.py chat_ui.py scripts --strict` — **passed, no issues in 97 source files**.
- `python -m pytest -q --no-cov -p no:cacheprovider tests/test_secrets_baseline.py tests/test_dockerignore_secrets.py` — **7 passed, 4 subtests passed**.
- `python -m detect_secrets.pre_commit_hook --baseline .secrets.baseline` — **exit 0; no new findings**.
- UI, full HumanEval execution, training и benchmark inference не запускались. Изменялись только строки этого отчета; source/data files не менялись.

### Итог Фазы 6

- **CRITICAL:** 0.
- **HIGH:** 1 — shell injection в `pull_request_target` Dependabot workflow.
- **MEDIUM:** 7 — отсутствие NER attestation при `--skip-ner`; false-success CLI audit/orchestration; 6 holdout threads searchable в RAG UI; полный Parquet load/stale Streamlit cache; повторная загрузка модели на каждый chat turn; отсутствие runtime digest validation локального adapter; три падения targeted test run.
- **LOW:** 5 — ошибка инференса раскрывается пользователю; `--full` demo batch/успешный статус при пропусках; `lm_eval` subprocess без timeout; mutable base tag в Modelfile; coverage/typecheck exclusions.
- Не подтверждены как внешне эксплуатируемые: `trust_remote_code=True` доступен в base-only CLI только после явного выбора model ID локальным оператором; `pickle.load` читает фиксированные локальные DVC intermediates. Оба требуют защиты от недоверенных моделей/artifacts, но текущий pipeline не показал attacker-controlled input path.

## Фаза 7 — Итоговый приоритизированный roadmap

Roadmap упорядочен по риску и зависимостям. Никакие source/data fixes в рамках аудита не применялись. Полный training run запрещен до стабилизации corpus, split и quality gates; когда он будет разрешен, обязателен полный epoch по `AGENTS.md` с пересчетом `required_steps` через `canonical_full_run(total_dialogues)`, canonical holdout 1,000, `--keep-checkpoints` и held-out benchmarks.

| Приоритет | Работа и область | Зависимость | Критерий готовности |
|---|---|---|---|
| **P0 — немедленно** | Закрыть workflow shell injection в `.github/workflows/dependabot-lock.yml:151-163,175-180,241`: проверить автора `dependabot[bot]`, не интерполировать PR ref в shell и ограничить `GITHUB_TOKEN` минимальными permissions. | Нет | PR с недоверенным автором/ref не может исполнять произвольную команду; workflow-security lint/test включен в CI. |
| **P0 — privacy release blocker** | Свести fail-closed Zero-PII enforcement в `ricc/pii/`, `ricc/validation/`, `cli.py` и `ricc/exporter/finalize_sync_all.py`: NER exception/skip, пустая выборка, malformed report или пропущенный gate должны запрещать публикацию. Записывать `ner_enabled`, report verdict и SHA-256 артефактов в одну проверяемую attestation. | P0 workflow fix параллелен | Synthetic PII/NER exception и `--skip-ner` дают non-zero/HOLD; publisher принимает только attestation, совпадающую с digest опубликованных Parquet/JSONL. |
| **P1 — сначала split contract** | Определить единый root/thread split до экспорта в `ricc/graph/`, `ricc/exporter/`, `ricc/lora/` и `ricc/rag/`. Canonical 1,000-dialogue tail должен отсутствовать в SFT train/eval, DPO, RAG retrieval и few-shot примерах; хранить split membership/source IDs в manifest. | Privacy schema/attestation | Regression test проверяет пересечения `thread_id/root_message_id` между всеми split/artifact pairs и ожидает ноль; отдельный тест подтверждает ровно 1,000 holdout dialogues. |
| **P1 — перепостроить derived data** | После split фикса сохранить ветви DAG и автора в SFT (`ricc/graph/thread_builder.py`, `conversation_extractor.py`); формировать DPO пары по независимому quality rubric, а не длине/keyword score; резать RAG на границах сообщений и fenced-code blocks. | Split contract | Разные ответы на один root не склеиваются в одну assistant sequence; роли авторов не превращают участников в одного model speaker; DPO length distribution проверяется; code fences остаются целыми. |
| **P1 — exporter и provenance** | Сделать JSONL запись атомарной (`.partial` + `os.replace`), сверять rows/counts между Parquet и JSONL, проверять manifest SHA/size до любого downstream stage. Вынести DVC pickle из доверенной границы через Parquet/Arrow/schema-validated records. | Перепостроение derived data | Прерванная запись не меняет готовый target; parity gate сверяет ожидаемое количество и digest; corrupted/unknown artifact не сертифицируется. |
| **P1 — LoRA data/policy correctness** | Исправить assistant-only labels и truncation в `ricc/lora/batch_train_zoo.py`; удалять/отклонять examples с нулем supervised tokens; policy gate сверяет реальные corpus hash, trainable count и `actual_steps`, не self-reported metadata. | Финальные, прошедшие split artifacts | На tokenized dataset нет ни одного нулевого supervised sample; один и тот же chat template используется в train и inference; gate требует `actual_steps == required_steps` и `corpus_coverage_pct == 100.0`. |
| **P1 — evaluation и SLO перед новым adapter** | Унифицировать evaluation prompt builder; убрать numerical fallback на пустом PPL, считать token-weighted loss со stride; отсутствующий RAG index/report или `drift=skipped` должен быть `NOT_MEASURED/HOLD`, не score/SHIP. HumanEval — только OS-isolated container path; инфраструктурный failure отделить от model failure. | Финальный adapter после полного epoch | Prompt/padding/holdout tests проходят; пустые/неfinite метрики fail closed; `SHIP` невозможен без свежих validation, PII, drift, SFT quality и artifact-manifest attestations. |
| **P2 — масштабируемость и UI** | Перевести `app_helpers.load_parquet_sample` и full-corpus пути на bounded Arrow batches/column projection; ограничить cache и включить artifact revision в key; кэшировать model resource по pinned adapter revision; исключить holdout из searchable UI, скрыть локальные exception details. | Стабильные artifacts/attestations | Peak RSS измерен на 2.8M corpus и остается в согласованном лимите; UI тестирует PII/holdout/cache invalidation; chat не перезагружает model per turn. |
| **P2 — CI/test reliability** | Сначала устранить три текущих test failures через изоляцию resolver fixtures от локального `lora_adapters/`; добавить тесты на каждый acceptance критерий выше; включить `app.py`/`demo_walkthrough.py` в typed checks или объяснить исключение. Добавить workflow static analysis. | Все предыдущие этапы | Targeted test suite полностью green без исключения трех случаев; strict mypy/secret scan/workflow lint проходят; real-artifact CI не заменяется только synthetic checks. |

### Release sequence / stop conditions

1. До P0 fixes запрещать merge/release из привилегированного Dependabot workflow и любые Hub dataset/model uploads.
2. После P0 — закрыть privacy/split gates, заново построить export artifacts, проверить parity, manifest и cross-artifact thread disjointness. Не продолжать на старых derivates.
3. Только после этого обучать новую LoRA: использовать исключительно canonical full-corpus full-epoch invocation из `AGENTS.md`, без `--hours`, sample cap ниже train pool или mid-epoch publication. Сохранить checkpoints и benchmark outputs; не помечать smoke/time-boxed adapters final.
4. Не публиковать adapter, пока evaluation использует matching prompts, PPL имеет непустой heldout sample, RAG index исключает holdout, HumanEval изолирован, а каждый обязательный SLO gate имеет свежий PASS verdict и привязан к актуальным digests.
5. После release gate — заняться UI/performance/coverage polish; это не должно откладывать P0 privacy и workflow fixes.

### Финальный статус аудита

- Все 8 фаз завершены как read-only аудит; ключевые findings и минимальные remediation направления внесены в этот единый отчет.
- CRITICAL findings не подтверждены. Есть подтвержденный HIGH в привилегированном workflow и несколько HIGH/MEDIUM дефектов качества данных, evaluation и release gating, перечисленных по фазам выше.
- Обучение, production artifact regeneration, Streamlit запуск и полный недоверенный HumanEval не выполнялись. Source/data остаются без изменений; посторонняя `.acl-recovery/` не затронута.

## Приложение: статус remediation (2026-12-11)

### Трассировка находок → исправление → тест (проверено 2026-12-16)

Таблица связывает 12 MEDIUM/LOW находок из реестра (строки 185–198) с фактическим тестовым покрытием; проверка — поиском по `tests/` и запуском профильных наборов.

| № | Находка | Исправление в коде | Тест-доказательство |
|---|---|---|---|
| 1 | NER-исключение возвращает исходный текст | fail-closed/quarantine режимы: `ner_quarantined_messages`, `test_ner_failure_blocks_the_export_in_fail_closed_mode` | `tests/test_pii_fail_closed.py` (141–180) |
| 2 | Латинские имена не попадают в harvested forms | латинские имена в harvesting+NER prefilter | `tests/test_pii_fail_closed.py::test_latin_author_names_are_harvested_and_masked`, `tests/test_pii_deep_coverage.py::test_prefilter_latin_without_capital_sequence` |
| 3 | Email TLD ≤ 7 символов | `{2,63}` в `regex_scrubber.py` и аудите | `tests/test_pii_fail_closed.py::test_long_tld_email_is_scrubbed_and_audited` |
| 4 | Telegram profile URL не маскируется | детектор `t.me/<username>` в скраббере и аудите | `tests/test_pii_fail_closed.py::test_telegram_profile_url_is_scrubbed_and_audited` |
| 5 | Стратификация только по chat_name | страты `chat_name:year`, минимум 1 сообщение на страту | `tests/test_pii_fail_closed.py::TestAuditYearStratification` |
| 6 | Red-team подтверждает пустой dataset | `test_empty_dataset_is_skipped_not_cleared`, `test_certificate_is_not_verified_for_an_unaudited_corpus` | `tests/test_pii_fail_closed.py` (236–250) |
| 7 | Red-team не учитывает handles/invite URL | учёт handles и invite URL в verdict | `tests/test_pii_fail_closed.py::test_handles_and_invite_links_count_as_leaks` |
| 8 | Неполное remote tree не блокирует verified | `missing_remote` → `online_verified=False` (`hub_reconciliation.py:196–200`) | **добавлено 2026-12-16:** `tests/test_hub_reconciliation.py::test_partial_remote_tree_is_not_online_verified` + positive control |
| 9 | Prefect task `completed` при провале verdict | task-статусы отражают verdict | `tests/test_branch_paths.py::TestPrefectBranches`, `tests/test_drift_monitoring.py` |
| 10 | `sample_lines <= 0` проходит без проверки | guard `sample_lines <= 0` в валидаторе | `tests/test_pii_fail_closed.py::test_validator_rejects_non_positive_sample_lines` |
| 11 | Ошибка морфологии оставляет базовую форму | `test_morph_failure_fallback` покрывает фолбэк | `tests/test_branch_paths.py` (102), `tests/test_deep_anonymization.py` |
| 12 | Ключ `upper_bound_99` неверно называет confidence | переименован в `upper_bound` | `tests/test_statistical_power.py`, `tests/test_probabilistic_pii_audit.py` |

Remediation выполнена на ветке `release/fail-closed-pii-2026-12` следующими коммитами (код и тесты; обучение и пересборка production-артефактов не выполнялись):

| Коммит | Содержание |
|---|---|
| `b34e31f` | Фаза 0: `dataset_output/` исключён из Docker build context; Grafana без anonymous-доступа и дефолтных credentials, порт только на loopback; приоритет корневого `params.yaml`; drift-параметры и current-parquet dep в DVC cache key; CI-ассерт ненулевых size/md5 в `dvc.lock`; ref PR в Dependabot workflow только через `env`. |
| `c1f6a00` | Фаза 1/6: email TLD до 63 символов (скраббер + аудит); Telegram profile URL детектор в скраббере и аудите; латинские имена авторов в harvesting + NER prefilter; морфология по всем parse; ключ `upper_bound` вместо `upper_bound_99`; стратификация аудита `chat_name:year` с минимум 1 сообщением на страту и fail-closed парсингом timestamp; guard `sample_lines <= 0` в валидаторе; полнота remote tree в Hub reconciliation; Prefect task status отражает verdict; CLI `audit`/`orchestrate` возвращают ненулевой exit code при провале; прямой `main.py` дополнительно запускает probabilistic audit как release gate. |
| `9ab09fc` | Split contract и derived data: canonical holdout резервируется до экспорта (`split_manifest.json`), его треды исключены из RAG/DPO и из evaluation retrieval; SFT строится по root-to-leaf цепочкам без flip ролей, multiparty-цепочки карантинны; DPO по прямым ответам и отключён как preference ground truth (нет явного источника предпочтений, эвристика помечена `preference_source`); RAG-упаковка по токенам на границах сообщений; code-aware дедупликация (`==`/`!=` не склеиваются); same-chat алиасы удалённых родителей для reply re-linking; детерминированное удаление циклических рёбер с диагностикой. |
| `d71b460` | Exporter/provenance: атомарная JSONL-запись (`.partial` + `os.replace`) во всех экспортёрах и DVC `_save`; parity gate Parquet↔JSONL в `metrics_source` (SFT и RAG, Alpaca исключён по дизайну); выровненные timestamps в аналитике (None-плейсхолдеры вместо сдвига), инкрементальные Counter и NLP-лимит в longitudinal trends. |
| `298e158` | LoRA: labels для всех assistant-ходов с target-aware truncation; нулевые supervised примеры удаляются и считаются в `training_meta.json`; граница `holdout_tail >= dataset_total` закрыта fail-closed в тренере и gate; policy gate требует полный набор provenance-полей, сверяет dataset SHA-256 и training log; production resolver сверяет локальные веса с digest реестра и требует отдельный `quality_approved` для default (ни один текущий адаптер его не имеет — default честно недоступен); Modelfile помечен EXPERIMENTAL; fallback chat template только для токенизеров без шаблона. |
| `0807ab7` | Evaluation/SLO: PPL без числового fallback (пустая выборка — ошибка), token-weighted с sliding window, `isfinite`-проверка; prompt parity (общий system prompt обучения в eval); HumanEval: обязательный container preflight, `execution_unavailable` отдельно от model failure, статус `NOT_RUN` вместо `VALID` при инфраструктурных сбоях, startup/pull вынесен из таймаута задачи, `process` убран из CLI; retrieved context framed как недоверенные данные с лимитом по токенам; пустой RAG-индекс — ошибка; SLO gate: отсутствующий/пропущенный drift → HOLD, строгий режим требует свежий SFT quality report (подключён в real-corpus CI job); `run_drift_monitoring` выходит с кодом 2 без reference; comparator ограничен retrieval-only выводами; `lm_eval` с таймаутом. |
| `eab8867` | UI/масштабируемость: ограниченное чтение parquet в UI (Arrow batches), TTL/max_entries у Streamlit-кэшей, кэш рантайма чата по ключу адаптера, нейтральное сообщение ошибки с correlation id вместо сырого исключения, демо с ограниченными батчами и ненулевым статусом при пропуске обязательных входов, обрезки памяти в pipeline между стадиями, карантин сообщений сверх 200k символов, `app.py`/`demo_walkthrough.py` включены в strict mypy (104 файла, чисто). |

Осталось вне кодовых изменений (операционные шаги по Release sequence из Фазы 7, не выполнены в рамках remediation):

1. **Пересборка артефактов и `dvc.lock` — ВЫПОЛНЕНО**: canonical `dvc repro` (все 12 стадий, 2026-12-11) перегенерировал артефакты и lock: 116 outs, ни одного нулевого md5/size. Канонические числа после repro: full_clean 2,433,998 строк, SFT 128,019, RAG 345,836, DPO 0 (отключён по дизайну); float-отличие от прямого `main.py`-прогона (128,045/345,954) — батчевые vs потоковые дедупы. Прямой прогон до этого: 2,911,754 raw → 2,573,767 cleaned, threads 549,332, validation passed, probabilistic audit PASSED (0/100,000, верхняя граница 5.412e-05, стратификация chat×year). Drift против замороженного снимка (SHA-256 `A1602AD0…23F17`): moderate_drift (length PSI 0.0009 stable, domain stable, vocabulary jaccard 0.8484) — SLO gate проходит (moderate не блокирует).
2. **Frozen drift reference — ВЫПОЛНЕНО (уточнено 2026-12-16).** На момент аудита файла не было; сейчас `dataset_output/parquet/full_clean_messages_reference.parquet` существует: 178.2 МБ, 2,462,753 строки, 15 колонок — совпадает с `reference_rows=2462753` в `reports/drift_report.json` (mtime 2026-12-07; файл в `.gitignore` и не отслеживается DVC как out, т.е. это локальный замороженный снимок). SLO-гейт на нём даёт `drift: moderate_drift (ref=2462753, cur=2433998) — informational, not blocking` и общий verdict **SHIP**. Более раннее утверждение «SLO удерживает HOLD» не соответствует текущему состоянию.
3. **Обучение — ВЫПОЛНЕНО**: первый запуск canonical-команды выявил баг тренера (`--force` резюмил старый чекпоинт с шагом 21209 > нового max_steps 15798 → HF Trainer завершался с 0 шагов, печатая «Finished», а мета оказывалась гибридом старых весов и новых полей). Тренер исправлен (`181c668`: force = свежий старт + удаление старых чекпоинтов + громкий ERROR при actual < required; регрессионные тесты), прежний адаптер был восстановлен из бэкапа бит-в-бит (SHA совпал с реестром). Итоговый запуск: `smollm2_135m_instruct`, 128,019 диалогов − 1,000 holdout − 0.5% eval = 126,383 trainable → **15,798 шагов** (effective batch 8, без `--hours`), выполнено полностью: `actual_steps == required == 15798`, coverage 100.0%, train_loss 1.3390, eval_loss 1.2724, `evaluate_compliance=True` без причин. Реестр перегенерирован (`2e41c5c`: генератор теперь сохраняет `base_model_revision` — без этого переобучение теряло immutable-пин, ломая release_catalog и загрузчик evaluation-моделей). Бенчмарк на holdout (`reports/benchmark_smollm2_135m_instruct.json`): PPL base 9.2558 → LoRA 7.2447 (первые 100 диалогов хвоста, 30,826 токенов); greedy-генерации при этом деградируют в `[PERSON_REDACTED]`-повторы — PPL один не основание для одобрения. SLO-гейт на финальном состоянии: **SHIP** (exit 0; drift moderate — informational, sft-quality pass, attestation bound, manifest verified). Полный сьют: **1184 passed, 5 skipped, покрытие 90.69%** (гейт 85%).
   **RuMMLU CS измерен** (suite-identical скоринг, 50 вопросов, `reports/rummlu_smollm2_2026-12-15.json`): base 26.0% (Wilson 95% 15.9–39.6%), lora 0.0%, rag 0.0%, hybrid 0.0%; попарный McNemar base vs lora: discordant=13, p=0.000244 (значимо). Сырые генерации LoRA начинаются с `[PERSON_REDACTED]`-спама с первого токена (проверено пробой на 3 вопросах) — адаптер выучил априорное распределение скрабнутого корпуса слишком сильно; это гипотеза о причине, подтверждённая сырым выводом, а не метрика. Решение по этим цифрам: **`quality_approved` не устанавливается** — `default_adapter()` остаётся недоступным, и это теперь обоснованное измерением решение, а не пропуск вопроса. RuMMLU-нога не требует контейнера и была прогнана отдельным драйвером по тому же пути загрузки/промптов. **HumanEval измерен** (`reports/humaneval_smollm2_2026-12-15.json`): container-изоляция через WSL-docker (`RICC_HF_WSL_DOCKER=Ubuntu`, демон 29.1.3 проверен) — base/rag/lora/hybrid все 0.0% (0/40, Wilson 0–8.8%), NOT_RUN записей нет: код реально выполнялся в контейнерах; 135M-база сама не решает ни одной задачи сабсета, дискриминации между вариантами нет. Уточнение к прежним записям: «docker отсутствует» относилось к хостовому CLI; WSL-путь в коде (`_wsl_docker_configured`) существовал и работает. Количественная поддержка гипотезы дегенерации: `[PERSON_REDACTED]` составляет 26.7% слов assistant-таргетов в первых 5,000 диалогах SFT-экспорта (95,035 вхождений на 5,035 сообщений, 18.9 на сообщение; сэмпл неслучайный — начало quality-отсортированного файла).
   **Фикс и переобучение.** Loss-маска по плейсхолдеру отвергнута измерением: токенизатор сегментарует `[PERSON_REDACTED]` в контексте иначе, чем standalone (standalone-последовательность в контексте не находится в 3 из 4 проб). Вместо этого тренер получил `--placeholder-target drop` (`5424c7a`): плейсхолдеры удаляются только из assistant-таргетов до токенизации (входы не меняются), счётчик — в `training_meta.json`. Каноническая команда в AGENTS.md обновлена (корпус 128,019 → 15,798 шагов + drop). Прототип (300 шагов, подвыборка): эмиссия плейсхолдера на 8 пробах — base 0/8, текущий адаптер 8/8, прототип 0/8 (280,700 удалённых плейсхолдеров в преп-семпле). Полное каноническое переобучение с drop выполнено 2026-12-15 (15,798/15,798, coverage 100%, compliant, удалено 934,848 плейсхолдеров из таргетов; веса sha256 `06cc8854…`). Валидация: эмиссия плейсхолдера 0/8 проб (было 8/8) — приор устранён; **но RuMMLU остался 0.0%** (`reports/rummlu_drop_2026-12-15.json`, base в том же прогоне воспроизводит 26.0%): генерации адаптера — зацикленный текст без единой буквы ответа в первых 10 токенах. Вывод: плейсхолдер-приор был необходим, но не достаточен как объяснение — адаптер в текущем виде не выполняет MC-формат ответа (стиль SFT-данных — продолжения чата, ёмкость 135M). Промоушен нового адаптера НЕ выполнен (нулевого измеренного выигрыша нет, а PPL на holdout заведомо хуже из-за отсутствия плейсхолдеров в предсказаниях); `quality_approved` по-прежнему не устанавливается. Следующие шаги — дизайн-решения оператора: MC-форматные примеры в SFT или большая база (1.5B/3B канонические прогоны ~13/~25 ч).
   **MC-дополнение проверено прототипами.** Few-shot подсказка не помогает ни базе (0/50), ни адаптеру (0/50) — prompt-формат не является узким местом. Сгенерировано cloze MC-дополнение из обучающего пула (`scripts/build_mc_supplement.py`: маска тех-термина в assistant-предложении, дистракторы — другие ключевые слова таксономии, ответы равномерно A–D; контаминации теста нет по построению). Прототип v1 (2k MC в миксе, 300 шагов): 14/50, но предсказания — «A» в 49/50 (константный предиктор; мода ответов теста — B×31). Прототип v2 (6k MC, 30% микса, 800 шагов): 15/50 при распределении {A:41, C:7, D:2, B:0} — формат выучен, дискриминация по-прежнему отсутствует. Вывод: при 135M и smoke-масштабном обучении cloze-MC не учит выбору; дальнейшие итерации в этой оси без изменения масштаба данных/базы не обоснованы измерениями.
   **Ось масштаба измерена**: zero-shot RuMMLU базы SmolLM2-1.7B-Instruct — 28/50 (56%, распределение {A:11, B:18, C:7, D:14}) против 13/50 у 135M-базы. **ВАЖНАЯ ПОПРАВКА (2026-12-16):** ранее опубликованная в v12.4.1 цифра «1.7B lora 32%» была погрешностью измерения: `load_adapter_runtime` вызывал `local_adapter_path(spec)` без `root`, поэтому staging-оценка игнорировала staging-каталог и **загружала legacy-веса из репозитория** (их прямой замер дал ровно 16/50 = 32%; промоушен drop-весов был в 06:28 UTC, а первый «замер» — в 06:13). Баг исправлен (`92c71b9`: root пробрасывается в `local_adapter_path`, регрессионные тесты); перемер с исправленным загрузчиком и запиненными провенанс-ревизиями: **1.7B drop lora = 2.0% (1/50)**, base 56.0%; 135M drop = 0/50 (base 26.0%) — подтверждено. Канонический прогон 1.7B с `--placeholder-target drop` (без MC-дополнения: примесь сместила бы `dataset_total_dialogues` относительно pinned-популяции префлайта) выполнен 2026-12-15/16 в `logs/retrain_17b_out` (первый запуск упал на CUDA illegal access ~шаг 1,700 — исправлен non-reentrant checkpointing, резюм с checkpoint-1500; итого 15,798/15,798, compliant, веса sha256 `a17948bd…`). Измерения: эмиссия плейсхолдера 0/8 проб; **RuMMLU lora 6.0% (3/50) против базы 56.0%** (`reports/rummlu_17b_2026-12-16.json`; после симметризации парсера в v12.4.3 — см. ниже) — адаптер теряет 50 п.п. к базе, поэтому `quality_approved` не устанавливается и production default по-прежнему отсутствует. Адаптер промоушен в зоопарк и опубликован в **v12.4.1** (2026-12-16, release CI зелёный): хаб-аудит теперь `full=2`, обе ревизии запинены на общий head `931233ce…`→`c6b7bd5c…` после CI-синка. Попутно исправлен краш runtime-загрузчика на null-ревизиях (`subfolder=None`).
   **Полная матрица измерений 1.7B** (`reports/rummlu_17b_2026-12-16.json` — исправленный перемер 2026-12-16, пересчитанный в v12.4.3 симметричным парсером; `reports/humaneval_17b_2026-12-16.json`, benchmark-отчёт, проба stripped-PPL): RuMMLU base 56% → lora **6%** (3/50); HumanEval (контейнер, 40 задач) base 20% (8/40) → lora 0%; **v12.4.12: 0/40 у адаптера подтверждён при честном лимите 512** (`reports/humaneval_17b_lora_cap512_2026-12-16.json`): база в том же процессе 8/40 = 20.0%, адаптер 0/40, not_run=0; 38 из 40 ответов адаптера — русская проза («Ну я понимаю, но я не понимаю…»), а не код. Значит, ноль — **не артефакт 150-токенного лимита** (в отличие от 3B-баз, см. ниже), а реальная потеря формата/способности генерировать код. PPL holdout raw 5.81 → 6.80, но на тексте с удалёнными плейсхолдерами 6.97 → 6.73 (−3.5%rel): доменное соответствие положительное, сырая PPL-деградация — артефакт плейсхолдер-моделирования. **ПОПРАВКА (2026-12-17):** это улучшение stripped-PPL зависит от рецепта. 2×2-эксперимент (`reports/ppl_recipe_2x2_2026-12-17.json`, скрипт `scripts/probes/ppl_recipe_2x2.py`) показал: при benchmark-рецепте (chat-template рендер, как в `benchmark_smollm2_*.json`) raw даёт 5.8058 → 6.804 (воспроизводит отчёт точно), а stripped — **base 7.3251 → lora 7.6905, то есть адаптер хуже**; улучшение 6.9693 → 6.7253 получается только при legacy-склейке сообщений через `\n`. Рецепт benchmark-отчёта — канонический, поэтому утверждение «stripped-PPL улучшается» в публичной карточке и матрице исправлено (карточка перегенерирована). **v12.4.3: симметризация парсера MC-ответов.** `parse_mc_answer` принимал латинский ярлык `A)`, но отвергал кириллический гомоглиф `А)` (и `В)`/`С)`/`Е)`), хотя закрывающая скобка — однозначный маркер варианта; у 1.7B drop-адаптера 14 из 50 ответов были `А)` (истинные метки B×10, A×2, C×2). Добавлен узкий `_CYRILLIC_OPTION_LABEL_RE` (проза без `)`, напр. «А вот это ответ», по-прежнему отвергается); отчёты пересчитаны по сохранённым сырым ответам (`logs/records_*_drop-fixed.jsonl`), significance пересчитана (McNemar base vs lora: discordant 25, p≈0). Итог: 6% против 56% — вывод об эрозии capability не меняется, `quality_approved` не установлен нигде. Пометка к v12.4.1: цифра «32%» в release notes и CHANGELOG — устаревшая (ошибка загрузчика), исправлена в v12.4.2; цифра «2%» в v12.4.2 — до симметризации парсера, актуальна 6% (v12.4.3).
   **v12.4.4: консолидированная матрица измерений и исправление пина README.** Собран `reports/eval_matrix_2026-12-16.json` (`scripts/build_eval_matrix.py`, тесты `tests/test_eval_matrix.py`): три адаптера (135M keep, 135M drop, 1.7B drop), все цифры с указанием файла-источника; сырые ответы RuMMLU закоммичены в `reports/rummlu_raw_*.jsonl` (сканированы на PII — только `[PERSON_REDACTED]`), тест перепарсивает их в точности к записанной accuracy. Перемерен опубликованный 135M keep: 0/50 (base 26.0%), все 50 ответов — плейсхолдер-спам `Ну [PERSON_REDACTED]…` (`reports/rummlu_135m_keep_2026-12-16.json`). **Найден и исправлен опасный пин README quickstart:** секция `adapter_revision` указывала `47f5d37f…` — снапшот с **legacy-весами** (135M `c1fbaaa3…` = pre-rebuild бэкап, 1.7B `00fb6de7…` = legacy), тогда как compliant-релиз лежит на `931233ce…` (`71ded09b…`, `a17948bd…`). Пин и `DEFAULT_REVISION` обновлены на `931233ce…`, добавлен тест-страж `test_readme_quickstart_pins_the_compliant_hub_revision`. Вывод по качеству не меняется: `quality_approved` не установлен нигде.
   **v12.5.1 (2026-12-25): строгий бенчмарк, устойчивость ретривера, adjacency-контроль.** Независимый аудит ground truth показал, что бенчмарк v12.5.0 локализовал вопрос/ответ по 80-символьному префиксу и брал только первый reply-чанк. Бенчмарк пересобран (`scripts/build_rag_benchmark.py`, `schema_version: 2`): локация по **полному** нормализованному тексту, gold = **все** чанки с полным текстом ответа, вопросный чанк — первый чанк с полным вопросом, не являющийся reply-чанком; фильтр ликов удаляет items с полным вопросом внутри gold-чанка и (follow-up) с 40-символьным префиксом в gold-title. Итог: root **425 → 424** (убран 1 content-leak `ragq_089578`, у 2 items расширен gold: `ragq_022235`, `ragq_043153`), follow-up **5 051 → 5 041** (выпал 21: 11 leak + 10 same-chunk; добавлены 11; 3 новых тоже leak-отсеяны; 23 id перенумерованы; `5051 − 21 + 11 = 5041`). Все причины отсева посчитаны в `counts`, воронка проверяется тестом. **Аудит против корпуса** (`scripts/audit_rag_benchmark.py` → `reports/rag_benchmark_audit.json`): 0 проблем на обоих наборах; 9 873 multi-chunk треда подряд с суффиксами `0..n-1`, max 36 чанков. **Adjacency-контроль** (`adjacency_control` в `reports/rag_final_eval.json`, `schema_version: 3`): прирост раскрытия сосредоточен ровно в items, где gold — сосед `i+1`: root 414/424 (97.6%, 82.4% → 95.9%), follow-up 4 415/5 041 (87.6%, 5.9% → 81.1%); в контрольной группе прироста нет (root 80.0% → 80.0%, n=10; follow-up 5.1% → 4.2%, n=626, −1.0 п.п.). Это фиксирует, что «+75 п.п.» на follow-up — свойство структуры KB, а не качество семантического поиска. **Новые цифры (строгий бенчмарк):** baseline привязан по тексту вопроса и **перепроверен перезапуском** старого пайплайна на строгом наборе (424 root + 60 followup; hit-списки совпали побитово), пересчёт: root 11.1% / MRR 0.0536 / top1 342 / thread 95.3% (424), follow-up 5.0% / 0.0135 (те же 60 запросов); новый: root 82.3% → 95.5% (без/с раскрытием), follow-up60 3.3% → 66.7%, 1 000: 5.0% → 71.7%, 5 041: 5.8% → 71.5%; медиана **16–22 мс** между прогонами (чистый: 16.5–17.1 мс; 424 запроса 7.3–9.5 с, 5 041 — 85.5–101.7 с); baseline+раскрытие vs новый+раскрытие: 92.9% vs 95.5% (p=0.0074), 65.0% vs 66.7% (p=1.0, не значимо); baseline-vs-new без раскрытия a_only=0/b_only=302 (root) и 1/0 (followup60, p=1.0). Выводы не изменились: скорость и структура тредов — реальный выигрыш, неликовый BM25 без раскрытия не лучше baseline. **Исправлены дефекты устойчивости:** `threading.Lock` сериализует ленивую сборку BM25 (8 одновременных первых `search()` раньше давали 7 lexical-fallback и 1 сборку; теперь все получают `hybrid-bm25`, при сбое — все lexical и одна попытка); `top_k=None/NaN/inf/list` → `[]`, нестроковый `domain_filter` → без фильтра (`search()` больше не бросает исключений); нехешируемые `thread_id`/`topic_domain` не ломают `__init__`; кэш пишется атомарно (`.tmp` → `replace()`, очистка при сбое) и проверяет id **по порядку**; `format_rag_prompt` терпит отсутствующие ключи/не-dict. **Тесты:** RAG-набор **183** (23 bm25 + 30 pipeline + 17 benchmark + 16 build + 13 eval + 2 eval-main + 3 eval-main + 12 audit-faults + 7 baseline-rerun + 29 branches + 26 robustness); в v12.5.1 добавлено **130**. Полный сьют: **1 394 passed, 6 skipped, 144 subtests**, покрытие **91.72%**; `ricc/rag/rag_pipeline.py` — **98%**; `mypy --strict` чист (124 файла); ruff — 211 файлов. **Строгий перезапуск baseline:** старый пайплайн прогнан заново на 424 root-вопросах и 60 follow-up запросах — 11.1% / 0.0536 / 95.3% / 342 и 5.0% / 0.0135, hit-списки побитово совпали с пересчётом из сохранённых записей (артефакты `reports/rag_baseline_strict_{root,followup}_rerun.json`; 7 тестов), то есть привязка по query корректна, а 11.3 → 11.1% — эффект строгого gold, не регрессия. **Терминология «title-visible» уточнена:** `title` в KB обрезает корень треда до **90 содержательных символов** и добавляет `...` (итого 93; 232 650 заголовков ровно 93, 233 632 заканчиваются на `...`), поэтому корректный термин для root — **prefix-visible**: gold-title является префиксом вопроса в 424/424, но полный вопрос помещается в title лишь у **27/424** (397 вопросов длиннее 90 сырых символов, 394 — длиннее 93). Поля переименованы в `query_prefix40_in_gold_title` / `full_query_in_gold_title`, в JSON добавлены `title_visibility` и `queries_longer_than_content_cap`, аудит меряет ту же разбивку; reproducibility-проверка аудита теперь сравнивает и `title_visibility`/`title_visible`/`leak_filtered`/`description`, а не только items/counts/criteria (дрейф метаданных ловится fault-injection тестом). Добавлены empty-input guard-ы: пустой набор items в `_evaluate` и пустые записи в `_recompute_baseline_summary` дают понятный `SystemExit` вместо `ZeroDivisionError`, `_adjacency_control` терпит пустую контрольную группу, билдер на пустом корпусе возвращает валидный пустой отчёт (а не падает), а root-описание интерполирует вычисленные 90 и 27/424. Документы: `reports/RAG_RETRIEVAL_UPGRADE.md` (строгая конструкция, §7 «Чувствительность»), `docs/user-guide/rag-pipeline.md`, `CHANGELOG.md`. Тег/GitHub Release v12.5.1 **не создавались**.

   **v12.5.1 (2026-12-24): первый проход проверок поверх v12.5.0.** После публикации v12.5.0 проведён аудит артефактов и добавлено 53 теста. Найдено и исправлено: (1) **дубли id в follow-up бенчмарке** — 2 753 из 5 051 items (993 треда, до 15 вопросов на тред) имели одинаковый `ragq_<thread_id>`; теперь при нескольких вопросах id = `ragq_<thread_id>_<k>` (1-based); (2) **устойчивость ретривера к битым колонкам KB** — `None`/`pd.NA` в `topic_domain`/`thread_id` и нехешируемые значения больше не ломают фильтр/граф тредов и `__init__`; (3) `_sample_followup_thousand` падал на наборах <1 000 items — ограничен длиной; (4) **честный dense-гибрид** — question chunks исключены из dense-индекса, BM25+dense даёт 7.3–9.4% recall@10 на root (ранее 9.4–9.6% из индекса с question chunks). В `reports/rag_final_eval.json` добавлены per-item `hits`, `baseline.recomputed`, `baseline.plus_forward_expansion` (92.9% root / 65.0% followup60) и McNemar «раскрытие vs раскрытие»: root 95.5% vs 92.9% (p=0.0074), followup60 66.7% vs 65.0% (p=1.0, не значимо). Прежние цифры на бенчмарке v12.5.0: root 425, 11.3% → 82.4% → 95.5%; followup 5 051, 6.1% → 71.6%; медиана 17–21 мс. CI run `51620815775` (dispatch с `dry_run_tag=v12.5.1`): **19 success, 4 skipped**; тег и релиз не создавались.
   **Публикация RAG-ретривера: v12.5.0 (2026-12-24).** Построен золотой бенчмарк ретривала из корпуса (`scripts/build_rag_benchmark.py`): `root` — 425 вопросов-корней треда (title-visible: KB копирует корень в `title`), `followup` — 5 051 неликовый вопрос-реплика; gold — чанки с прямым ответом, вопрос и ответ в разных чанках. Baseline измерен: медиана **7.71 с/запрос** (p90 9.28 с), strict recall@10 **11.3%** root / **5.0%** followup60 (заявленные «20–30 с» не подтвердились). `ricc/rag/rag_pipeline.py` переписан: глобальный **BM25** по `title + content` (80k признаков, k1=1.2, b=0.75, top-500 кандидатов), **лексический re-rank** (та же keyword-coverage формула, что была в старом коде), **forward thread expansion** (чанк i+1 того же треда вставляется за вопросом), lexical fallback без scipy/sklearn, кэш индекса в gitignored `dataset_output/intermediate/rag_index/` (fingerprint parquet, ~27 с сборка, ~0.75 с загрузка). Результат на полном KB (345 836 чанков): медиана **17.4 мс/запрос** (в 440 раз быстрее), 425 запросов — 7.5 с вместо 54.6 мин; root answer@10 **82.4%** без раскрытия и **95.5%** с раскрытием (McNemar: a_only=0, b_only=302/358, p≈0); неликовый followup без раскрытия — **3.3% vs 5.0%** baseline (p=1.0, не значимо), с раскрытием **66.7%** (60), **71.8%** (1 000), **71.6%** (5 051). Раскрытие треда — основной источник прироста на неликовом наборе (baseline + то же раскрытие: 92.9% root / 65.0% followup60); BM25 без раскрытия на follow-up не лучше baseline. Dense `intfloat/multilingual-e5-small` проверен и **отвергнут**: recall@10 2.1% root, 0/60 followup60, 892 с на эмбеддинги, 531 МБ, 930 с на 425 запросов; BM25+dense гибрид 9.4–9.6% — в поставку не входит. «Гибрид» в v12.5.0 = BM25 + lexical re-rank + thread expansion. CLI: `rag --mode`, `--no-expand`, печать retriever/времени. Тесты: `tests/test_rag_bm25.py` (23) + обновлены старые RAG-тесты; все на синтетических фикстурах. Отчёт: `reports/RAG_RETRIEVAL_UPGRADE.md`; цифры: `reports/rag_final_eval.json`; бенчмарки: `reports/rag_retrieval_benchmark{,_followup}.json`; baseline: `reports/rag_baseline_*.json`. **Публикация:** тег `v12.5.0` (на `40371b4`), GitHub Release с 5 ассетами (`ricc-12.5.0-py3-none-any.whl`, `ricc-12.5.0.tar.gz`, `hf_hub_audit.json`, `HF_MODEL_CARD.md`, `LORA_MODEL_ZOO.md`), CI релиза **22 success, 1 skipped** (`Docker Build & Push` пропускается на `release`-событии по условию workflow; `Release Dry Run` и `Release to Hugging Face Hub` — success). По пути пришлось починить два независимых от RAG блокера CI: (1) `Security Supply Chain` — новые CVE в lock: `transformers` 5.24.1 → 5.25.1 (CVE-2026-145808, HIGH), lock пересобран с reviewed cutoff `2026-12-02T17:30:00Z` (`pandas` 3.1.2, `streamlit` 1.68.0, +`tomlkit`, `kernels`); `pillow` 13.0.0 остаётся с CVE-2026-137940 без фикса и с задокументированным `--ignore-vuln` (транзитивная зависимость Streamlit, `PIL` в RICC не импортируется); (2) `Typecheck (Strict)` на Python 3.12 — лишний `# type: ignore` в `scripts/build_rag_benchmark.py`, заменён на `cast`. Полный сьют локально: **1264 passed, 6 skipped, 91.39%**; `mypy --strict` чист (123 файла); `mkdocs build --strict` ок.
   **Публикация recipe-v2: v12.4.25 (2026-12-21).** Эксперимент с рецептом выпущен как **v12.4.25**: тег, релиз с 5 ассетами, CI **23/23 зелёный**, публикация на HF Hub выполнена (карточки/реестр не менялись: `quality_approved` не установлен, recipe-адаптеры в реестр не входят — 56 адаптеров, 2 compliant). Первая попытка (v12.4.24) упала только на `test_holdout_tail_is_the_canonical_corpus_tail`: тест требовал gitignored `logs/recipe_v2_mix.jsonl`; исправлено skip'ом при отсутствии файла (в CI 2 теста скипаются, локально 7/7), релиз/тег v12.4.24 удалены до какой-либо публикации (0 ассетов, Docker/HF skipped). Полный сьют после изменений: **1241 passed, 6 skipped, 91.33%**; `mypy --strict` чист по 44 файлам `scripts/`. Локальный префлайт v12.4.24/25 не запускался: HF-токен локально отсутствует (`get_token()` пуст), публикация шла через CI-секрет `HF_TOKEN`; все 23 job'а v12.4.25, включая preflight и Release to Hugging Face Hub, прошли.
   **v12.4.24: эксперимент «recipe-v2» — попытка починить рецепт LoRA (2026-12-20/21).** Собрана смесь 9,710 строк (`scripts/build_recipe_mix.py`, манифест `reports/recipe_mix_manifest.json`): чистый корпус + RU tech-QA + MMLU_ru dev+val + cloze MCQ + RU/EN код + RU StackOverflow + SmolTalk, с 8-граммовой деконтаминацией от RuMMLU/HumanEval и фильтром по 500 токенам. Обучены 135M (18 мин) и 1.7B (45 мин), одна эпоха 989/989 шагов, coverage 100%. **Итог:** формат ответа починен (адаптеры отвечают A–D; RuMMLU identity 0%→20% и 6%→74%), PPL улучшен (1.7B 5.81→5.06; 135M 9.26→7.57), но прирост RuMMLU **не устойчив к перестановке вариантов** (среднее по 4 ротациям 61.0% база vs 62.5% адаптер, pooled p=0.79), а независимые сбалансированные контролы прироста не показывают (MMLU_ru tech 30.7%→27.0%, p=0.23; ruMMLU-pro CS 8.3%→12.5%, p=0.27; HumanEval 20%→15%, p=0.5). Причина: ключ RuMMLU перекошен (B=31/50 → «всегда B» = 62%), поэтому скачок — в основном буквенная/позиционная предвзятость. Найдена и исправлена методическая ошибка: первый прогон контролей усекал вход на 512 токенах (83/300 ответов — обрывки); канонические цифры — в `reports/recipe_mcq_controls_*.json`. Отчёт: `reports/RECIPE_V2_EXPERIMENT.md`, сводка `reports/recipe_v2_results.json`, guard-тесты `tests/test_recipe_mix.py`. Адаптеры не публиковались; `quality_approved` не установлен.
   **v12.4.23: LF-стабильность генераторов и guard дрейфа матрицы (2026-12-17, CI 23/23, Hub опубликован).** Найден Windows-баг: `scripts/release_catalog.py` писал `reports/hf_hub_audit.json` без `newline="\n"`, поэтому на Windows каждый запуск генератора (и тест `test_catalog_cli_matches_verified_identity`, вызывающий CLI в рабочем дереве) перезаписывал файл в CRLF — 51,183 байта против закоммиченных 49,867, и `git status` постоянно был грязным. Исправлено: `newline="\n"`, перегенерация байт-идентична; тот же LF добавлен в `scripts/generate_lora_registry.py` (`registry.json`, `SUMMARY.md`). Тест-стражи: LF-only для всех трёх каталожных файлов; **закоммиченная матрица теперь сверяется с `build_matrix()`** (раньше тесты проверяли только генератор в памяти — файл мог незаметно разойтись с ним). Полный сьют: **1234 passed, 6 skipped, 91.33%**; `mypy --strict` чист по 40 файлам `scripts/`.
   **Публикация возобновлена: v12.4.22 (2026-12-17).** После восстановления доступа к GitHub Actions/релизам накопленная работа (v12.4.13–v12.4.21) выпущена как **v12.4.22**: тег `v12.4.22`, релиз с 5 ассетами, CI **23/23 зелёный**, публикация на HF Hub выполнена. Проверено на Hub: model repo head `146993906b45…` (карточка содержит «HumanEval generation cap», «17.5% at 512», «7.3251», «recipe-dependent»), dataset repo head `33ea35a11230…` (карточка содержит «HumanEval generation-cap caveat», «re-measured 0/40 at cap 512»), реестр и аудит на `931233ce…` (full=2), `quality_approved` по-прежнему не установлен. Первая попытка (v12.4.21) упала на Typecheck: `# type: ignore` в probe-скриптах был нужен на Python 3.13 (локально), но «лишний» на Python 3.12 (CI); исправлено `cast(Any, …)` в `0b72d21`, релиз и тег удалены до какой-либо Hub-публикации (ассетов 0, job'ы publish skipped).
   **v12.4.21: оговорка о лимите HumanEval добавлена в датасет-карточку и QC-заметку.** `reports/DATASET_AND_ANALYTICS.md` (публикуется на Hub как карточка датасета) и `reports/RELEASE_QC_SMOLLM2_135M.md` цитировали HumanEval-цифры без оговорки о 150-токенном лимите; теперь оба документа указывают, что лимит обрезает «многословные» модели (Qwen2.5-3B 5.0%→17.5% при 512; Coder-3B 2.5%→22.5%; SmolLM2-1.7B без изменений 20.0%), а 135M/1.7B адаптеры перемерены 0/40 при 512; тесты-стражи в `tests/test_report_consistency.py`. Префлайт v12.4.21 локально READY (один прогон упал на кратковременном read-timeout huggingface.co, повтор успешен; сеть проверена: HTTP 200).
   **v12.4.19–12.4.20: проверка и исправление двух цитируемых PPL/плейсхолдер-утверждений.** (а) 2×2-эксперимент (`reports/ppl_recipe_2x2_2026-12-17.json`, `scripts/probes/ppl_recipe_2x2.py`): при benchmark-рецепте (chat-template рендер) raw 5.8058 → 6.804 (точно воспроизводит `benchmark_smollm2_1.7b_instruct.json`), а stripped **7.3251 → 7.6905 (адаптер хуже)**; улучшение 6.9693 → 6.7253 получается только при legacy-склейке через `\n`. Вывод: «stripped-PPL улучшается» — артефакт рецепта; публичная карточка (`release_catalog.measured_limitations()`), примечание матрицы и приложение исправлены, карточка перегенерирована, тест фиксирует решётку. (б) 26.7% плейсхолдеров в таргетах воспроизведены точно: `reports/placeholder_share_2026-12-17.json` — 95,035 вхождений / 355,791 слово = 26.71% на первых 5,000 диалогах (18.87/сообщение); строгое определение «токен ровно плейсхолдер» даёт 21.01%, полный экспорт 128,019 диалогов — 27.40% / 22.39%. Оба определения записаны, тест пришпиливает цифры. Добавлены скрипты `probe_ppl_stripped.py`, `measure_placeholder_share.py` в `scripts/probes/`; `mypy --strict` чист по 40 файлам.
   **v12.4.15–12.4.18: историческая матрица, публичная карточка, стабильность теста и воспроизводимость проб (локальная разработка; gh-релизы/теги 12.4.13–12.4.20 не создавались — публикация была недоступна; git-push ветки выполнен).** (а) Закоммиченная матрица 2026-11-18/19 (`status: VALID`, 10.0%/2.5%) измерена harness'ом с `max_tokens=150` — проверено по коду коммита `18226eb`; в `rerun_evidence` добавлены `humaneval_max_new_tokens: 150`, источник и оговорка про cap-512, тест-страж. (б) Публичная карточка модели (`release_catalog.measured_limitations()`, `reports/HF_MODEL_CARD.md`) получила абзац «HumanEval generation cap»: 150 обрезает «многословные» модели (Qwen2.5-3B 5.0%→17.5%, Coder-3B 2.5%→22.5%, SmolLM2-1.7B без изменений 20.0%), а 135M/1.7B адаптеры перемерены 0/40 при 512 — их ноль реален; (в) `test_safe_exec_and_humaneval` был хрупок: process-режим с дефолтным таймаутом 2 с падал под покрытием на ~700 с прогонах (проходил изолированно и в 133 с no-cov прогоне), теперь явный 30 с таймаут, как в `test_isolated_humaneval_exec.py`; (г) **скрипты проб перенесены из gitignored `logs/` в трекаемый `scripts/probes/`** (8 файлов + README с картой «скрипт → отчёт → команда», usage-строки обновлены, `mypy --strict` чист по 37 файлам `scripts/`), добавлен `tests/test_probe_reproduction.py`; полный сьют: **1228 passed, 6 skipped, покрытие 91.33%**, ruff check/format по всем трекаемым файлам чист (34 ruff-ошибки — только в gitignored `logs/`).
   **v12.4.14: честный cap-512 контроль для 135M-адаптера.** При `max_new_tokens=512` база и адаптер `smollm2_135m_instruct` дают **0/40** (not_run=0): модель слишком мала для HumanEval независимо от лимита, ноль не артефакт обрезки. Теперь cap-512 покрывает все опубликованные адаптеры (135M: 0/40 base+lora; 1.7B: base 20.0%, lora 0/40 — 38/40 прозы) и все 3B-пробы; README фиксирует оговорку о лимите 150→512, 3B-пробы (RuMMLU 92–94%, BPB) и ссылки на отчёты сравнения.
   **v12.4.13: дефект harness исправлен — лимит генерации HumanEval.** `_evaluate_humaneval_suite` жёстко зашивал `gen_fn(prompt, 150)`; как показали пробы 2026-12-16, это обрезает «многословные» модели посреди функции и искажает сравнение (Qwen2.5-3B: 5.0% → 17.5% при 512; 20/32 `def` без `return` при 150 → 0 при 512). Теперь лимит — параметр `max_new_tokens` (дефолт **512**), проброшен в `run_official_academic_benchmarks` (`humaneval_max_new_tokens`) и CLI (`--humaneval-max-new-tokens`), пишется в матрицу (`humaneval_max_new_tokens`, `rerun_evidence`), в каждую строку raw-вывода и в markdown-отчёт. Тесты: `tests/test_humaneval_generation_cap.py` (проброс лимита, дефолт 512, CLI-флаг, отказ при неположительном), обновлены dispatch-ассерты в `tests/test_branch_paths.py`; 53 evaluation-теста зелёные. Старые 150-cap отчёты остаются историческими измерениями.
   **Ось масштаба: пробы 3B-баз (2026-12-16; дополнено 2026-12-16 позже — HumanEval и PPL/BPB).** Перед решением о ~25-часовом каноническом прогоне 3B измерены zero-shot двух 3B-баз: **RuMMLU CS** — Qwen2.5-3B-Instruct **46/50 = 92.0%** (Wilson 81.2–96.8), Qwen2.5-Coder-3B **47/50 = 94.0%** (Wilson 83.8–97.9); **HumanEval 40 задач** (контейнер через WSL-docker, not_run=0) при сьют-лимите 150 токенов — **2/40 = 5.0%** и **1/40 = 2.5%**, **но это артефакт лимита:** повтор тех же 40 задач с `max_new_tokens=512` дал **Qwen2.5-3B 7/40 = 17.5%** и **Coder-3B 9/40 = 22.5%**, а контрольная SmolLM2-1.7B осталась **20.0% (8/40)** на обоих лимитах. Диагностика подтверждает причину: при 150 токенах 20 из 32 «def»-ответов 3B были без `return` (среднее 545 символов), при 512 — 40/40 с `return` (среднее 1537 символов), 0 несбалансированных хвостов; у SmolLM2-1.7B среднее 896 символов и 0 обрезанных на обоих лимитах. **Следствие: прежнее утверждение «3B-базы хуже SmolLM2-1.7B на HumanEval» неверно** — при честном лимите 3B на уровне или немного лучше (17.5–22.5% против 20.0%); сьют-нога HumanEval систематически занижает «многословные» модели. **holdout PPL/BPB** по benchmark-рецепту (последние 100 из 1000 отложенных диалогов, chat-template рендер, max 512 токенов, 85 442 байта): Qwen2.5-3B **PPL 32.2977 / BPB 1.1225**, Coder-3B **PPL 28.2657 / BPB 1.0794**. Для сравнения базы SmolLM2: 135M PPL 9.2558 / BPB 1.1583, 1.7B PPL 5.8058 / **BPB 0.9155**. **Ключевой вывод:** PPL несравнима между токенизаторами (Qwen 19 130 против SmolLM2 30 826 токенов на тех же байтах), но tokenizer-независимый **BPB показывает, что SmolLM2-1.7B база (0.9155) лучше обеих 3B-баз (1.07–1.12) на доменном тексте** — больший размер не доминирует на этом корпусе. Оговорка методики: первичный PPL-проход склеивал части сообщений пробелами (12.99/12.51) и заменён benchmark-рецептом. Вывод ограничен: **~25-часовой 3B-прогон не обоснован как способ улучшить RuMMLU** (потолок 92–94%), а на доменном тексте 3B-база не лучше 1.7B по BPB; HumanEval при честном лимите 3B не хуже, но и не лучше 1.7B. Для прогона нужен отдельный capability-retention дизайн. Отчёты: `reports/rummlu_probe_*_2026-12-16.json`, `reports/humaneval_probe_*_2026-12-16.json` (+ `_cap512`), `reports/humaneval_cap_comparison_2026-12-16.json`, `reports/ppl_base_comparison_2026-12-16.json` + сырые `.jsonl` (PII-маркеров нет), сведены в `reports/eval_matrix_2026-12-16.json` (`base_probes`, `ppl_base_comparison`, `humaneval_cap_comparison`, тесты пересчёта). `quality_approved` по-прежнему не установлен нигде.
   **v12.4.5–12.4.6: публичная карточка модели и датасет-карточка приведены в соответствие с измерениями.** `HF_MODEL_CARD.md` (публикуется как README модельной репы на Hub) получила секцию `## Measured limitations (2026-12-16)` из `reports/eval_matrix_2026-12-16.json`: RuMMLU CS base vs adapter (135M 26.0%→0.0%, 1.7B 56.0%→6.0%), HumanEval 40 задач (135M 0.0%→0.0%, 1.7B 20.0%→0.0%), явное «`quality_approved` не установлен, production default отсутствует», оговорка о placeholder-stripped PPL; неопубликованный 135M drop-ретрэйн в карточку не попадает (генератор `release_catalog.measured_limitations()`, тесты). Устаревшее «withdrawn pending re-evaluation» заменено: старая ретракция остаётся в силе, текущие данные — в секции ограничений. README-блок ретракции и `reports/RELEASE_QC_SMOLLM2_135M.md` теперь явно помечают числа 2026-11-19 (`21209` шагов, HumanEval 10.0%→2.5%, RuMMLU 28%→0%, PPL 16.27→12.89) как **pre-rebuild** веса (sha `c1fbaaa3…`) и приводят актуальные 2026-12-15/16 измерения опубликованного адаптера (15,798 шагов, sha `71ded09b…`: RuMMLU 0/50 vs base 26.0%, HumanEval 0/40, PPL 9.2558→7.2447). Датасет-карточка (`reports/DATASET_AND_ANALYTICS.md`) констатирует, что свежий GPU-перезамер выполнен (2026-12-15/16), ссылается на корректный путь `ricc/evaluation/official_academic_benchmarks.py` и на `eval_matrix_2026-12-16.json`. Проверено на Hub: обе карточки содержат обновлённые формулировки (v12.4.5 CI 23/23, v12.4.6 CI 23/23, по 5 ассетов).
   **Публикация — ВЫПОЛНЕНА (v12.4.0).** Датасет опубликован санкционированным издателем (`scripts/publish_dataset_release.py`, пин обновлён `16d58c2e…` → `a4448cc3966833eb75edb5ce5e0042c5779da2e2`, LFS sha256 сверены с манифестом), веса адаптера залиты (`d702365e…`), реестр запинен на новую ревизию, аудит хаба перегенерирован (`full=1`), карточки перегенерированы, preflight зелёный. GitHub-релиз v12.4.0 опубликован (5 ассетов: пакеты, карточки, аудит); CI release-run зелёный полностью, включая finalize и синк реестра на хаб. По пути CI выявил и были исправлены: пустой-DPO ассерт в DVC-консистентности, SC2015-форма в shell, негерметичный docker-escape-тест, потеря `training_log.jsonl` в чистом чекауте (теперь трекается для production-адаптера), краш `hashFiles()` в раннере (заменён shell-проверками), отсутствие frozen reference в CI (теперь качается предыдущая пинованная ревизия) и отсутствие immutable-ревизий в свежем PEFT-конфиге у finalize (фолбэк на реестр). Локальная и хаб-копии корпуса теперь байт-идентичны (reconciliation EXACT_MATCH, дельта 0 по всем трём артефактам).
4. **Pickle удалён из DVC intermediates** (коммит `a3a9a13`): все промежуточные артефакты — gzip JSONL, валидируемые pydantic-схемами при загрузке; сквозная цепочка ingest→export покрыта тестом `test_full_chain_ingest_to_export_on_jsonl_intermediates` (`525540d`).
5. **Pipeline streaming**: устранены две материализации. (a) Стадия 3 прямого pipeline теперь чейнит стримы exact→minhash без промежуточного списка (объекты сообщений и так разделялись; экономия — два массива ссылок, ~41 МБ при 2.57M строк, измерено на живом интерпретаторе). (b) Параллельный скраб получил `consume=True` (прямой pipeline и DVC-стейдж): входной список дренируется по мере записи чанков на диск, поэтому пик стадии 2 — один корпус вместо raw+cleaned; как минимум это текстовая полезная нагрузка сырого списка (~0.22 ГБ при среднем 46.1 симв./сообщение по parquet-сэмплу n=20,000), плюс непроверенный в этом замере overhead объектов. Полностью disk-backed стадии (ingestion-список, граф по chat_id) — отдельная работа с изменением интерфейсов стадий; перестройка и repro укладывались в 32 ГБ RAM. Профилирование скраба на сэмпле корпуса (1080 сообщений, cProfile): 95% времени — нейронный NER (slovnet inference + razdel-сегментация), остальное — доли процента; regex-паттерны имён в скраб-пути не участвуют (`_mask_name_forms` работает токен-сетом; компиляция 2058 паттернов из 205,777 форм стоит 8.7 c один раз на воркер). Следовательно, Aho-Corasick-оптимизация не нужна; реальный рычаг скорости уже применён — параллельные воркеры (8×).
6. **Предсуществующие падения отчётов закрыты** (коммиты `1537ed3`, `fa4086b`, `82eb54c`): писатель zoo-индекса в finalize приводил к форме, которую не читал ни один потребитель (голый список вместо `{total_adapters, adapters, ...}` из 58 исторических адаптеров) — теперь payload содержит только policy-compliant записи (total = 1, `smollm2_135m_instruct`, gate подтверждён на реальном артефакте); генератор HF-карточки добавляет лейбл корпуса из metrics source; tamper-тесты перецелелены на семантику «1 final + историческая таблица»; prefect drift task теперь читает `RICC_DRIFT_REFERENCE` (нота обещала, код — нет), а тест сделан герметичным к локальному состоянию диска. Добавлен CI-гейт `workflow-lint` (actionlint 1.7.12, локально exit 0; исправлены 4 SC2129, SC2006 с реальной hazard подстановки в обратныx кавычках и SC2034). Полный прогон с coverage: **1181 passed, 5 skipped, покрытие 89.02% при гейте 85%** (exit 0; код на момент запуска — до параллельного скраббера `ea512f6`, его части проверены targeted-прогонами: PII suites, pipeline и DVC stages).

Параллельный PII-скраб (`ea512f6`): последовательная стадия на 2.9M сообщений идёт в ~100 сообщ/с (NER, один поток; замер на 600 сообщениях: 5.93 c) — полная перестройка только последовательным путём заняла бы часы. `process_all_parallel` выполняет регистрацию авторов и forward-заголовков в главном процессе (нумерация псевдонимов идентична последовательной), скраб — в воркерах с read-only снимком состояния; эквивалентность доказана тестами (sequential == parallel == deterministic across runs, включая статистику). Замер NER-on/600: 4.60 c против 5.93 c с учётом старта воркеров; на коротких текстах без NER параллелизм проигрывает из-за оверхеда, поэтому в pipeline порог 50k сообщений. Перестройка перезапущена на параллельном коде; DVC-стадия `pii_anonymize` переключена туда же. Первый параллельный запуск завис намертво (все процессы на 0 CPU): spawn-пул с MB-размерными payload через трубы (снапшот состояния с 205k словоформ + чанки по 45k сообщений) ловит классический pipe-дедлок. Обмен переведён на временные файлы чанков `.jsonl.gz` (воркеры сами читают state-файл в инициализаторе, возвращают только `(index, stats-delta, count)`), статистика мержится по дельтам чанков; перезапуск после фикса подтверждён активностью воркеров (12–17 c CPU / 20 c стены на воркер).
