# Changelog

All notable changes to RICC are documented here.

> Full history: [`CHANGELOG.md`](https://github.com/wwewtech/russian-it-community-corpus/blob/main/CHANGELOG.md) in the repository root. This page mirrors the most recent releases; the root changelog is the source of truth.

## [12.5.1] - 2026-12-25

### Added
- **Strict benchmark construction** (`schema_version: 2`): question and reply are located by full normalized text (not an 80-char prefix), gold contains every chunk with the full reply, and leaky items are dropped (query inside a gold chunk; follow-up: 40-char query prefix in a gold title). Root 425 → **424**, follow-up 5,051 → **5,041**; every drop reason is counted and asserted by tests.
- **Corpus audit** (`scripts/audit_rag_benchmark.py` → `reports/rag_benchmark_audit.json`): re-derives every item from the raw parquet; **0 construction problems**, 9,873 multi-chunk threads contiguous with `0..n-1` suffixes (max 36).
- **Adjacency control** in `reports/rag_final_eval.json` (`schema_version: 3`): the expansion gain exists only where gold is the question chunk's `i+1` neighbour — root 414/424 (82.4% → 95.9%), follow-up 4,415/5,041 (5.9% → 81.1%); control groups do not improve (root 80.0% → 80.0%, n=10; follow-up 5.1% → 4.2%, n=626).
- **130 new tests** (all CI-safe): benchmark guards (17), strict builder (16), eval helpers (13), eval main end-to-end (3), audit guard (7), audit fault-injection (12), baseline re-run guards (7), retriever robustness (26), branch paths (29). RAG test set: 183. Full suite: 1,394 passed, 6 skipped, coverage 91.72%; `rag_pipeline.py` 98%. The end-to-end eval test caught a real `--skip-full` KeyError in the adjacency control (fixed). Empty-item/empty-corpus inputs now fail with clear errors (or return a valid empty report) instead of ZeroDivisionError/ValueError.
- **Baseline re-run** of the old pipeline on the strict set reproduces the paired recompute exactly: 424 root queries (11.1% / 0.0536 / 95.3% / 342) and 60 follow-up queries (5.0% / 0.0135), same hit lists; artifacts `reports/rag_baseline_strict_{root,followup}_rerun.json`.

### Fixed
- **Duplicate follow-up item ids** (2,753 of 5,051 items shared an id in the same thread); ids are now `ragq_<thread_id>_<k>` when a thread contributes several questions.
- **Concurrent lazy index build**: 8 parallel first searches used to give 7 lexical fallbacks while 1 thread built the index; a lock now serializes the build so all reuse it (failed build → all lexical, one attempt).
- **`search()` never raises on hostile arguments**: `top_k=None/NaN/inf/list` → `[]`, non-string `domain_filter` → unfiltered fallback; corrupt unhashable KB cells no longer crash `__init__`; atomic cache writes and order-validated cache ids; `format_rag_prompt` tolerates missing keys.
- **Baseline pairing**: saved baseline records are paired to the rebuilt benchmark by query text; recomputed root 11.1% / MRR 0.0536 on 424 items (same 60 follow-up queries: 5.0% / 0.0135). `_sample_followup_thousand` bounded by set size; BM25+dense comparison excludes question chunks (7.3–9.4% root).
- **Numbers on the strict benchmark**: root 11.1% → 82.3% → 95.5%; follow-up 60: 5.0% → 3.3% → 66.7%; 1,000: 5.0% → 71.7%; 5,041: 5.8% → 71.5%; median 16.8–17.4 ms. Baseline+expansion vs new+expansion: 92.9% vs 95.5% (root, p=0.0074), 65.0% vs 66.7% (follow-up, p=1.0).

## [12.5.0] - 2026-12-24

### Added
- **Corpus-derived retrieval benchmark** (`scripts/build_rag_benchmark.py`): `root` — 425 thread-root questions (title-visible by construction), `followup` — 5,051 non-leaky follow-up questions; gold = chunks with the direct reply in a different chunk. Baseline measured: median **7.71 s/query**, strict recall@10 11.3% root / 5.0% follow-up 60.
- **Fast hybrid RAG retriever** (`ricc/rag/rag_pipeline.py`): global sparse BM25 over `title + content` (80k features, top-500 candidates), lexical keyword re-rank (same coverage formula as before), forward thread expansion (chunk `i+1` in the same thread), lexical fallback when scipy/sklearn is unavailable, index cache under gitignored `dataset_output/intermediate/rag_index/` (~27 s build once, ~0.75 s load). CLI: `rag --mode`, `--no-expand`, prints retriever and latency.

### Changed
- **RAG latency: 7.71 s → 17.4 ms median per query** (425 queries: 54.6 min → 7.5 s). Root answer@10 11.3% → 82.4% (95.5% with expansion). Non-leaky follow-up: 6.7% without expansion (60-item sample 3.3% vs 5.0% baseline, McNemar p=1.0, not significant), 71.8% with expansion (1,000 items; full 5,051: 6.1% / 71.6%). The non-leaky gain is mostly thread expansion, not BM25.
- **Dense e5-small evaluated and rejected** (2.1% recall@10 root, 0/60 follow-up, 892 s build, 531 MB, 930 s for 425 queries): not shipped. The delivered "hybrid" is BM25 + lexical re-rank + thread expansion.
- Report: `reports/RAG_RETRIEVAL_UPGRADE.md`; numbers: `reports/rag_final_eval.json`; docs: `docs/user-guide/rag-pipeline.md`. The "20–30 s" baseline premise was not confirmed (measured 7.71 s).

## [Unreleased]

### Added
- **Fail-closed PII layer.** The Natasha NER engine is now required: an unusable engine aborts the PII stage instead of silently degrading, a failure on a single message quarantines that message, and the run writes `reports/pii_attestation.json` with the NER status. The SLO gate and the publisher read that attestation fail-closed - no attestation, no SHIP, no publication.
- **Lexical personal-name detection** (`ricc/pii/lexical_name_scrubber.py`, `ricc/pii/name_lexicon.py`). Natasha only recognises capitalised names, so lower-case names and names in sentences it cannot parse stayed in the corpus. The lexical pass masks them with a name lexicon plus contextual signals, and the morphology decides whether a form is a name at all - "тому" keeps its ordinary reading.
- **Dataset release script** (`scripts/publish_dataset_release.py`): verifies the artifacts against the manifest, refuses to publish while the Zero-PII certificate is not `PASSED`, uploads the corpus and both attestations in one commit and re-pins the revision.
- **Privacy attestation bound to the corpus** (`reports/pii_attestation.json`, schema v2): the sha256 and the size of every canonical artifact are recorded next to the NER status, the SLO gate and both publish paths verify that binding fail-closed, and the attestation is published next to the corpus so the real-corpus CI gate verifies the published proof against the files it downloaded.

### Fixed
- **Secret assignments in the hyphenated form** (`api-key:`) and **handles glued to a word** (`/cmd@bot`): the auditor could flag what the scrubber never cleaned.
- **Telegram-forward adversarial vector** now accepts the stable `Developer_XXXXX` pseudonym when the real name is gone - the suite is 14/14.
- **Memory peak of the PII stage** (one corpus in memory) and **name masking performance** (token pass instead of 1124 regexes per message).

### Changed
- **Corpus rebuilt and published**: revision `50fb01ce3a85a7d57b72111ae21c5f17bebd05e9` carries the rebuilt corpus, revision `16d58c2e94fae18a41b7ea54a5c59e25c02edffd` adds the privacy attestation bound to it (same parquet bytes): 2,462,753 clean messages, 171,326 SFT dialogues, 331,789 RAG chunks, 56,156 DPO pairs. Reconciliation reports `EXACT_MATCH` (verified online) and the SLO gate reports `SHIP`; the Zero-PII certificate is `PASSED`.
- **Documented figures come from the manifest** via `scripts/metrics_source.py` and `scripts/sync_dataset_docs.py`.

## [12.3.0] - 2026-11-22

### Fixed
- Release preflight now verifies every canonical dataset artifact by immutable Git/LFS revision, byte size and SHA256, every compliant adapter by registry digest and policy-compliant remote training provenance, and every wheel/sdist before the first possible release mutation. The same checks are runnable read-only with `workflow_dispatch` and `scripts/release_preflight.py` — no GitHub publication, Docker push or HF writes.
- **Hub classification evidence.** A read-only audit of 61 weight paths identifies exactly one full-corpus full-epoch adapter, five time-boxed runs, 52 legacy artifacts without training provenance and three nested legacy checkpoints. Old files remain untouched but are not labeled final. Model card, machine-readable audit and registry from the immutable revision are part of the release flow.
- **Dataset schema contract republished.** Three parquet artifacts now have the current contract metadata and retain all 2,816,434 messages / 171,520 dialogues / 325,690 RAG chunks. CI uses the immutable revision `63fb17666b9d7fd9cd34a7fea9b0d119b49cef07`, without `--allow-legacy-metadata`.
- **Full-Corpus training policy remains enforced:** no new training was shortened or any incomplete adapter promoted beyond experimental status.
- **Reproducible dependency updates.** The universal lock contains exact pins and SHA-256 hashes for wheels and sdists. Dependabot updates use a same-repository, trusted-base refresh workflow; the resolver advances its cutoff explicitly rather than editing a timestamp without using it.
- **Honest release catalog and quickstart.** Only the verified `smollm2_135m_instruct` full-epoch adapter is presented as final, with its actual SmolLM2 base model and immutable base/adapter commit revisions. Historical Hub adapters are classified, not deleted.

## [12.2.0] - 2026-10-14

### Added
- **GPU/ML error taxonomy (P3)**: `ricc/errors.py` extended with `MLError`
  (`TrainingError`, `InferenceError`, `EvaluationError`, `TokenizerError`,
  `CheckpointError`, `AdapterLoadError`, `QuantizationError`) and `GPUError`.
- **Monitoring stack (P4)**: ServiceMonitor, Prometheus rules (12 alerts),
  Grafana dashboard (18 panels); metrics server in the Streamlit app.
- **LoRA run metrics**: `ricc_lora_train_total{model,adapter,status}` counter.
- **Drift gauges wired in**: PSI / JS-divergence / vocab-Jaccard gauges.
- **Security gate hardening (P5)**: pip-audit promoted to a hard gate.
- **mkdocs docs gate**: `mkdocs build --strict` in CI.

### Changed
- **mypy strict rollout complete**: every `ricc/` module passes `mypy --strict`.
- **pre-commit hygiene**: Black fallback hook removed; mypy hook is local.

### Fixed
- Hybrid RAG retrieval upgraded (lexical pre-filter + per-query TF-IDF re-rank).
- SLO release gate (`ricc/monitoring/slo_gate.py` + `make slo`).
- Loader crash on list-shaped exports; Docker hardening; SLO verdict mapping
  (`PASSED` accepted).

## [12.1.0] - 2026-10-10

### Added
- Real-corpus SLO gate job (`slo-real`): downloads the canonical parquet trio at the pinned HF revision `81a3495`, regenerates audit/drift/manifest/reconciliation and runs the strict gate (artifact `slo-verdict-real`).
- SLO verdict published as artifact and to the GitHub step summary.
- `requirements.lock.txt` (104 exact pins) + `scripts/lock_requirements.py`.
- `scripts/generate_adapter_cards.py`: all 56 adapter cards regenerated from `registry.json`.

### Fixed
- Committed reports regenerated from the real parquet (validation, drift, stats, manifest, reconciliation).
- PII validator community-names false positives removed (481 → 0 on 10k sample).
- SLO gate fail-closed only on the explicit synthetic marker.
- `test_pipeline.py` no longer poisons committed reports mid-session.
- CI: coverage.xml artifacts, pinned `ubuntu-24.04`, actions bumped (Node 20 warnings cleared).

## [12.0.4] - 2026-09-08

### Added
- **Unified Configuration**: `ricc/settings.py` using `pydantic-settings.BaseSettings` — single source of truth merging `config.py` + `params.yaml` with env var overrides (`RICC__`)
- **Observability Module**: `ricc/observability/__init__.py` with structured logging (structlog) + Prometheus metrics
- **Error Taxonomy**: `ricc/errors.py` with complete typed exception hierarchy
- **CI/CD Pipeline**: `.github/workflows/ci.yml` with lint (ruff), typecheck (mypy strict), test (pytest cov≥85%), Docker build/push, SLO gate, HF Hub release
- **Pre-commit Hooks**: `.pre-commit-config.yaml` mirroring CI
- **DVC Pipeline**: `dvc.yaml` with 12 reproducible stages matching `MasterDataPipeline`
- **Secrets Management**: `.env.example` template + `.secrets.baseline` for detect-secrets
- **Hardened Docker**: `Dockerfile` + `docker-compose.yml` with `read_only`, `no-new-privileges`, tmpfs mounts
- **MkDocs Documentation**: `mkdocs.yml` with Material theme

### Changed
- Migrated 11 source files from `ricc.config` imports to `ricc.settings`
- Removed `ahocorasick` from dependencies (optional, Windows compatibility)

## [12.0.3] - 2026-08-30

### Added
- Probabilistic PII audit with stratified sampling + Wilson CI + power analysis
- Drift monitoring: PSI + Jensen-Shannon + Vocabulary Jaccard
- SLO gate with 6 checks (validation, pii-audit, drift, pipeline-volume, artifact-manifest, hub-reconciliation)
- LoRA batch training for 20+ models with model zoo registry
- Hybrid RAG pipeline (lexical retrieval; no embeddings)
- Dataset reconciliation with pinned Hub revision
- Artifact manifest with SHA256 verification

### Changed
- Refactored `MasterDataPipeline` to 7 explicit stages
- Centralized runtime env setup in `ricc/bootstrap.py`
- MinHash LSH optimized with precomputed permutations

## [12.0.0] - 2026-08-28

### Added
- Initial production release
- End-to-end pipeline: ingestion → PII → dedup → taxonomy → graph → export → analytics
- Dual-layer PII scrubbing (Regex + Natasha NER) + pseudonymization
- 8 IT domain taxonomy with 268 keywords
- Thread DAG reconstruction with reply-time heuristics
- SFT/DPO/RAG extraction from conversations
- Multi-format export (Parquet, ShareGPT, Alpaca, ChatML, RAG JSONL, DPO)
- Deep analytics engine with statistical + semantic metrics
- Streamlit Data Studio for interactive exploration

---

**Versioning**: Semantic Versioning (MAJOR.MINOR.PATCH)
- MAJOR: Breaking API changes
- MINOR: New features, backward compatible
- PATCH: Bug fixes, backward compatible
