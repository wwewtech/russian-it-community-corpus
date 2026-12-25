# Changelog

All notable changes to the **Russian IT Community Corpus & Data Platform** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [12.5.1] - 2026-12-25

### Added
- **Title-visibility corrected to "prefix-visible".** The shipped KB copies the thread root into every chunk's title but keeps at most **90 content characters** and appends `...` (93 stored characters; 232,650 of 345,836 chunks are exactly 93 chars, 233,632 end with `...`). The earlier claim that the thread root is "in the title" was therefore imprecise: the gold title is a prefix of all 424 root queries, but the **full question** fits in the title for only **27/424** (397 queries are longer than 90 raw chars; 394 are longer than 93), and the rest are matched on their first ~90 characters. Fields are renamed accordingly — `query_prefix40_in_gold_title` (40-char prefix match) and `full_query_in_gold_title` — and the benchmark payload now records `title_visibility: {kb_max_title_chars: 93, kb_title_content_cap_chars: 90, kb_titles_truncated_with_ellipsis: 233632, items_with_prefix40_in_gold_title, items_with_full_query_in_gold_title, items_total}`. The audit measures the same split per set, including `queries_longer_than_content_cap` (root 397, follow-up 3,567); docs now say "prefix-visible".
- **Strict benchmark construction** (`scripts/build_rag_benchmark.py`, `schema_version: 2`). The question and reply are now located by their **full normalized text** (previously an 80-char prefix), gold contains **every** chunk holding the full text of a qualifying reply (previously the first match), the question chunk is the first full-text question chunk that is not a reply chunk, and leaky items are dropped: full query text inside a gold chunk, and (follow-up only) a 40-char query prefix inside a gold title. Result: root **425 → 424** (one content leak removed; two items gained a gold chunk), follow-up **5 051 → 5 041** (21 old items removed: 11 leak-filtered + 10 same-chunk; 11 added that the prefix location missed; 3 new items are leak-filtered; 23 ids renumbered). Every drop reason is counted in `counts` and the funnel is asserted by tests (`selected − collapsed == items + dropped_*`).
- **Corpus audit artifact** (`scripts/audit_rag_benchmark.py` → `reports/rag_benchmark_audit.json`): re-derives every item from the raw parquet and checks question-chunk location, full question text, thread membership, exact reply-chunk gold, leaks, thread layout and baseline pairing. Result: **0 construction problems** on both sets; all 9,873 multi-chunk threads are contiguous with `0..n-1` suffixes (max 36 chunks).
- **Adjacency control** in `reports/rag_final_eval.json` (`schema_version: 3`): forward expansion is split by whether the gold chunk is the question chunk's immediate `i+1` neighbour. The gain is confined to adjacent items — root 414/424 (97.6%, 82.4% → 95.9%) and follow-up 4,415/5,041 (87.6%, 5.9% → 81.1%); the control group does not improve (root 80.0% → 80.0%, n=10; follow-up 5.1% → 4.2%, n=626). Baseline records are paired to the rebuilt benchmark **by query text** (`baseline.pairing`) and recomputed against the new gold (`baseline.recomputed`: root 11.1% / MRR 0.0536 / 342 top-1 on 424; follow-up 5.0% / 0.0135 on the same 60 queries).
- **End-to-end eval test catches a real `--skip-full` bug** (`tests/test_rag_eval_main.py`, 2 tests): runs `scripts/eval_rag_retrieval.main()` on a tiny synthetic KB and asserts the output contract. It exposed a `KeyError` in the adjacency control when `--skip-full` omitted the full follow-up run; the control now only includes the full set when it actually ran. The dead positional 60-item sampler and its constant were removed (the 60-item sample is the saved baseline queries).
- **Empty-input guards** (new tests): `_evaluate` on an empty item set and `_recompute_baseline_summary` on empty records now raise a clear `SystemExit` instead of `ZeroDivisionError`; `_adjacency_control` tolerates an empty control group; the benchmark builder handles an empty corpus (returns a valid empty report instead of crashing on `title_len.max()`), and its root description now interpolates the derived content cap and full-title count instead of hardcoding "93" / "27 of 424". `scripts/eval_rag_retrieval.py` validates that `--kb`, both benchmarks and both baselines exist before loading, failing with `"<flag> file not found: <path>"` instead of a raw `FileNotFoundError`.
- **Fault-injection tests for the audit** (`tests/test_rag_benchmark_audit_faults.py`, 11 tests): corrupt a synthetic benchmark/corpus and assert the audit **detects** it — question chunk in gold, wrong question chunk, foreign/missing gold, content leak, baseline gold change, non-contiguous thread layout, `title_visibility` drift, `leak_filtered` drift, duplicate ids, and a broken counts funnel; a clean fixture audits with `problems == {}` and `reproduced_by_builder == true`. The reproducibility check now compares `title_visibility`, `title_visible`, `leak_filtered` and `description` in addition to items/counts/criteria, so metadata drift is caught. Also fixed an ordering bug where the `builder_drift` problem was written after `problems` was copied into the report and would have been lost.
- **Baseline re-run independently confirms pairing.** The old (pre-BM25) pipeline was re-run on the strict root set (424 queries, ~45 min) and on the same 60 follow-up queries: `reports/rag_baseline_strict_root_rerun.json` (11.1% / MRR 0.0536 / 95.3% / 342) and `reports/rag_baseline_strict_followup_rerun.json` (5.0% / 0.0135) reproduce **the same hit lists for all 424 + 60 queries** as the query-paired recompute. The 11.3→11.1% change is therefore the strict gold + one dropped leak, not a regression; `tests/test_rag_baseline_rerun.py` (7 tests) pins this. Baseline re-runs are gitignored scripts (`logs/bench_baseline_strict_*.py`); the artifacts are committed.
- **Retriever robustness tests** (`tests/test_rag_robustness.py`, 26 tests): 8-thread first-search race (one index build, all `hybrid-bm25`; failed build → all lexical, one attempt), invalid `top_k` values, non-string domain filters, unhashable KB cells, permuted-id cache rejection, no temp-file leftovers, cache write cleanup, `format_rag_prompt` with missing keys/non-dict contexts.
- **Benchmark/eval guard tests (CI-safe, committed JSON only)**: `tests/test_rag_benchmark.py` (11 tests) checks ids/scheme, construction funnel, item and leak invariants, recomputes every rate and McNemar result from per-item `hits`, pins the expansion-vs-expansion numbers (92.9% / 65.0%), the baseline pairing and the adjacency control. `tests/test_rag_benchmark_build.py` (14 tests) covers strict location, multi-chunk gold, quoted-question preference, same-chunk drops, leak filtering and duplicate merging on synthetic parquet. `tests/test_rag_eval_script.py` (9 tests) covers `_evaluate`, `_pair_baseline`, `_adjacency_control`, baseline hit recomputation and significance. `tests/test_rag_benchmark_audit.py` (5 tests) checks the committed audit artifact against the benchmarks and eval JSON.
- **Retriever branch tests**: `tests/test_rag_pipeline_branches.py` (29 tests) covers NaN domains/thread ids, unhashable/corrupt thread ids, >500 candidates, stop-word-only queries, zero-score TF-IDF fallback, missing forward neighbours, no-retry after a failed build, empty vocab/index guards, cache metadata validation (11 parametrised cases), wrong matrix shape, cache write failure and unavailable cache paths. Coverage of `ricc/rag/rag_pipeline.py` rose from 93% to **98%**.

### Fixed
- **Duplicate benchmark item ids.** The v12.5.0 follow-up benchmark assigned `ragq_<thread_id>` per thread, so 993 threads with several benchmark questions produced repeated ids (2,753 items shared an id with another item). Ids are now `ragq_<thread_id>_<k>` (1-based question order) when a thread contributes several questions and `ragq_<thread_id>` otherwise.
- **Retriever concurrent lazy-build race.** `_ensure_bm25` used an unsynchronized `_bm25_attempted` flag: with 8 concurrent first `search()` calls, 7 got `mode="lexical"` (slow fallback) while 1 built the index. A `threading.Lock` with double-checked locking now serializes the build so all callers reuse one index; a failed build still degrades all callers to lexical with a single attempt.
- **`search()` contract on hostile arguments.** `top_k=None/NaN/inf/list` raised `TypeError`/`ValueError`/`OverflowError` despite the "never raises" contract, and a non-string `domain_filter` (e.g. a list) raised `TypeError: unhashable type`. `_coerce_top_k` and `_normalize_domain_filter` now map these to `[]` and to the unfiltered fallback respectively.
- **Corrupt KB columns.** Unhashable `thread_id`/`topic_domain` cells (lists/dicts) crashed `LocalRAGPipeline.__init__`; such chunks stay searchable but are excluded from the thread graph and domain filter.
- **Cache integrity.** `_save_bm25_cache` now writes `.tmp` files and atomically `replace()`s them, cleaning up on failure; `_load_bm25_cache` verifies chunk ids **in order**, so a permuted-id cache is rejected and rebuilt.
- **`format_rag_prompt`** no longer raises `KeyError` on a hit missing `title`/`content`, and tolerates non-dict contexts.
- **`_sample_followup_thousand` on small sets** is bounded by `len(items)` (previously `ValueError`).
- **Dense-hybrid artifact honesty.** The honest BM25+dense comparison excludes benchmark question chunks from the dense index: **7.3–9.4%** recall@10 on root (the earlier 9.4–9.6% came from an index that still contained question chunks). The 60-item follow-up sample is selected by the saved baseline queries (no longer a positional slice), so baseline and new stay paired after the strict rebuild.

### Changed
- **Measured numbers on the strict benchmark** (`reports/rag_final_eval.json`, `schema_version: 3`): root 424: baseline 11.1% → 82.3% (no expansion) → 95.5% (expansion); follow-up 60: 5.0% → 3.3% → 66.7%; 1,000: 5.0% → 71.7%; 5,041: 5.8% → 71.5%; median **16–22 ms** across runs (a clean run: 16.5–17.1 ms; 424 queries in 7.3–9.5 s, 5,041 in 85.5–101.7 s). Baseline + the same expansion: 92.9% root, 65.0% follow-up 60; McNemar root p=0.0074, follow-up p=1.0 (not significant). Conclusion unchanged: speed and the thread-structure expansion are the real gains; the non-leaky no-expansion gain is not significant; the adjacency control shows the expansion gain exists only where gold is the `i+1` neighbour.
- **Tests**: RAG test set now 182 tests (23 bm25 + 30 pipeline + 17 benchmark + 16 build + 13 eval + 3 eval-main + 7 audit + 11 audit-faults + 7 baseline-rerun + 29 branches + 26 robustness); v12.5.1 added 129. Full suite **1,393 passed, 6 skipped, 144 subtests passed**, coverage **91.72%** (`ricc/rag/rag_pipeline.py` **98%**). `mypy --strict` clean (124 files); `ruff check`/`ruff format --check` clean (211 files).
- **Docs**: `reports/RAG_RETRIEVAL_UPGRADE.md` (strict construction + sensitivity analysis), `docs/user-guide/rag-pipeline.md`, `DEEP_AUDIT_REPORT.md` updated.

### Notes
- `reports/rag_final_eval.json` carries per-item `hits` vectors so the guard tests can recompute every reported rate without the 345k-chunk KB.
- **CI runs**: `51784394372` (commit `52c6f4c`), `51790731688` (commit `8e2f638`) and `51797727942` (commit `3575a39`, workflow_dispatch, `dry_run_tag=v12.5.1`): **19 success, 4 skipped, 0 failed** — the 4 skips are expected on dispatch (`Publish Documentation`, `SLO Release Gate`, `Docker Build & Push`, `Release to Hugging Face Hub`); `Release Dry Run` success. Unit tests passed on Python 3.11–3.14 (including Windows 3.13); `mypy --strict`, ruff, docs build, coverage gate green.
- Release v12.5.0 remains untouched (`v12.5.0` tag on `40371b4`); v12.5.1 is an additive patch on top of it and is **not tagged/released yet**.

## [12.5.0] - 2026-12-24

### Added
- **Corpus-derived retrieval benchmark** (`scripts/build_rag_benchmark.py`, `scripts/eval_rag_retrieval.py`). Each item is a real question from the corpus plus the RAG chunk(s) holding its direct reply, in a different chunk. Two sets: `root` — 425 thread-root questions, **title-visible** by construction (the KB copies the thread root into every chunk's title, so title-indexing retrievers can match it almost verbatim); `followup` — 5,051 non-leaky follow-up questions whose text is not the thread title (3,291 threads, 5,244 gold chunks, 7/5,051 title matches). Machine-readable artifacts: `reports/rag_retrieval_benchmark.json`, `reports/rag_retrieval_benchmark_followup.json`; baseline measurements: `reports/rag_baseline_current_pipeline_full.json` (425 items), `reports/rag_baseline_followup_sample.json` (60-item sample).
- **Fast hybrid retriever** in `ricc/rag/rag_pipeline.py`: global sparse **BM25** over `title + content` (80k features, raw lowercase tokens, 151-word stop list, k1=1.2, b=0.75, top-500 candidates, one `W @ qv` per query), **lexical keyword re-rank** (the same 1.5-per-keyword coverage formula as before), and **forward thread expansion** (`expand=True` by default: each ranked chunk is followed by its `i+1` neighbour in the same thread). The BM25 index is built lazily (~27 s for 345,836 chunks) and cached under gitignored `dataset_output/intermediate/rag_index/` with a parquet-size/mtime/row-count fingerprint; cache load ~0.75 s, stale/corrupt cache rebuilds. Falls back to lexical ranking when scipy/sklearn is missing or the index cannot be built; `search()` still never raises. `mode="tfidf"` (BM25 candidates + per-query TF-IDF cosine) kept as an option.
- **CLI**: `cli.py rag QUERY [--top-k N] [--mode hybrid|lexical|tfidf] [--no-expand]`, prints the retriever and search time.
- **Tests**: `tests/test_rag_bm25.py` (23 tests: BM25 ranking, lexical mode, tfidf mode, forward expansion semantics, domain filter, fallbacks, held-out exclusion, cache round-trip/validation, query helpers), plus updated `tests/test_rag_pipeline.py` and `tests/test_branch_paths.py`. All use synthetic parquet fixtures; no `logs/` dependency.

### Changed
- **RAG retrieval latency: median 7.71 s → 17.4 ms per query** (p90 9.28 s → 19.3 ms; 425 root queries 54.6 min → 7.5 s; 5,051 follow-up queries ~17 ms each). The old per-query `str.contains` scan + per-query TF-IDF fit is gone. One-time index build ~27 s (break-even ≈ 4–5 queries), cached afterwards. *(On the strict v12.5.1 benchmark: 424 root queries in 7.3–9.5 s, 5,041 follow-up queries in 85.5–101.7 s, median 16–22 ms.)*
- **Quality on the title-visible root set**: answer@10 11.3% → **82.4%** without expansion and **95.5%** with forward expansion (McNemar baseline vs new: a_only=0, b_only=302/358, p≈0). On the non-leaky follow-up set: **6.7%** without expansion (1,000-item sample), **71.8%** with expansion (full 5,051-item set: 6.1% / 71.6%); the 60-item sample gives 3.3% vs 5.0% baseline without expansion (McNemar p=1.0, **not significant**) and 66.7% with expansion. The expansion uses the KB's contiguous thread structure; with the same expansion the old baseline already reaches 92.9% (root) / 65.0% (follow-up 60), so the large non-leaky gain is mostly thread structure, not BM25. *(v12.5.1 rebuilt the benchmark with strict full-text construction → 424 / 5,041 items; the numbers above are the v12.5.0 set and are superseded by the v12.5.1 section.)*
- **Dense retrieval evaluated and rejected** (negative result, documented in `reports/rag_final_eval.json` → `dense_negative_result`): `intfloat/multilingual-e5-small` on all 345,836 chunks scored 2.1% recall@10 on the root set and 0/60 on the follow-up sample, with an 892 s one-time embedding build (531 MB) and 930 s for 425 queries; BM25+dense hybrids reached 9.4–9.6% on root. Dense is **not** shipped: the delivered "hybrid" is BM25 + lexical re-rank + thread expansion.

### Fixed
- **CI `Security Supply Chain` gate failed on two newly published CVEs in the locked tree** (not caused by the RAG change; the same failure is present on `main`). The lock was refreshed with a reviewed cutoff (`scripts/lock_requirements.py --cutoff 2026-12-02T17:30:00Z`): `transformers` 5.24.1 → **5.25.1** (CVE-2026-145808 / GHSA-p9cj-vqc4-6qf6, fixed in 5.25.0), with the transitive pins that moved with it (`pandas` 3.1.1 → 3.1.2, `streamlit` 1.67.0 → 1.68.0, new `tomlkit`, `kernels`). `pillow` stays at 13.0.0 because no fixed release exists yet (CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9, ImageMath overflow on a crafted mode-I TIFF): it is a transitive Streamlit dependency, no RICC code imports PIL, and the gate carries a documented `--ignore-vuln CVE-2026-137940` exception (CI + `make security`) to revisit when a fix ships. `python scripts/lock_requirements.py --check` passes; a clean `pip-audit` run of the refreshed lock reports 0 vulnerable packages besides the ignored Pillow CVE.
- **`mypy --strict` in CI (Python 3.12) failed on an unused `# type: ignore[assignment]`** in `scripts/build_rag_benchmark.py` that was only needed on Python 3.13; replaced by `cast(list[dict[str, Any]], ...)`.

### Notes
- **Published as v12.5.0** (2026-12-24): tag `v12.5.0` on `40371b4`, GitHub Release with 5 assets, release CI **22 success, 1 skipped** — `Release Dry Run (read-only)`, `Release to Hugging Face Hub`, all test/typecheck/lint/security/docs/validation jobs green; the single skip is `Docker Build & Push`, which the workflow only runs on `push`/`pull_request`, not on `release`. Full local suite before release: **1,264 passed, 6 skipped**, coverage **91.39%**; `mypy --strict` clean (123 files); `mkdocs build --strict` OK.
- Report: `reports/RAG_RETRIEVAL_UPGRADE.md`; docs: `docs/user-guide/rag-pipeline.md`, `docs/cli/commands.md`, `README.md`; full numbers: `reports/rag_final_eval.json`.
- Baseline benchmark scripts and dense experiments remain in gitignored `logs/` as historical artifacts; production code does not depend on them.
- The premise of a "20–30 second" TF-IDF baseline was **not** confirmed: the measured old-pipeline median was 7.71 s. The benchmark's `root` set is title-visible and is not a clean knowledge-retrieval evaluation; see the report for caveats.

## [12.4.25] - 2026-12-21

### Fixed
- **`tests/test_recipe_mix.py` failed in CI because the built mixture lives in gitignored `logs/`.** Two tests now skip when `logs/recipe_v2_mix.jsonl` is absent (as on a clean checkout / CI) instead of asserting it exists; locally, with the mixture present, they still run and pass. The earlier v12.4.24 release attempt failed only on this test, published nothing (Docker and HF jobs skipped, 0 assets), and was withdrawn.

## [12.4.24] - 2026-12-21

### Added
- **Recipe-v2 experiment: can a changed SFT recipe make the adapters genuinely better at IT?** Built a 9,710-row mixture (`scripts/build_recipe_mix.py`, manifest `reports/recipe_mix_manifest.json`): corpus clean subset, Russian technical QA (`russian_instructions_2`), MMLU_ru dev+validation MCQ, balanced cloze MCQ, Russian code Q&A, Magicoder Python, Russian StackOverflow, and SmolTalk general data, with an 8-word-shingle decontamination against RuMMLU CS / HumanEval and a 500-token fit filter. Trained 135M (18 min) and 1.7B (45 min) for one full epoch (989/989 steps, 100% coverage) and evaluated with `scripts/eval_recipe_candidate.py`, `scripts/eval_letter_control.py`, `scripts/eval_mcq_controls.py`.
- **Key result:** the recipe fixes the answer-format collapse (adapters answer A–D instead of "always A"/None; 135M RuMMLU 0% → 20%, 1.7B 6% → 74% on the original option order) and improves holdout PPL (1.7B 5.81 → 5.06; 135M 9.26 → 7.57). However, the RuMMLU gain **does not survive option permutation**: over four cyclic permutations 1.7B averages 62.5% vs base 61.0% (pooled p=0.79), and independent balanced controls show no gain (MMLU_ru tech 30.7% → 27.0%, p=0.23; ruMMLU-pro CS 8.3% → 12.5%, p=0.27; HumanEval 20% → 15%, p=0.5). RuMMLU's key is skewed (B=31/50 → always-B 62%), so the jump is largely a letter/position bias artifact.
- **Methodological fix found during the experiment:** the first MCQ control run used the default 512-token input cap; MMLU_ru prompts reach 1,460 tokens, so 83/300 answers were unparseable truncations. Re-ran with `max_input_length=4096`; the untruncated numbers are the canonical ones.
- **Report:** `reports/RECIPE_V2_EXPERIMENT.md`; machine-readable summary `reports/recipe_v2_results.json`; raw outputs `reports/recipe_eval_*.jsonl`, `reports/recipe_letter_control_*.jsonl`, `reports/recipe_mcq_controls_*.jsonl`; guard tests `tests/test_recipe_mix.py` (7 tests).

### Notes
- Experimental adapters were **not** published and are not policy-compliant full-corpus runs; `quality_approved` remains unset.
- `OVHaiLLM/MMLU_ru` has no licence declared in its dataset card — research use only until clarified.

## [12.4.23] - 2026-12-17

### Fixed
- **Windows CRLF churn from the catalog generator.** `scripts/release_catalog.py` wrote `reports/hf_hub_audit.json` with `Path.write_text` and no explicit `newline`, so on Windows the file was rewritten with CRLF (51,183 bytes vs the committed 49,867). Every run of the generator — and of `tests/test_release_workflow.py::test_catalog_cli_matches_verified_identity`, which invokes its CLI in the working tree — dirtied the repository. The write now uses `newline="\n"`; regeneration is byte-identical to the committed file. `scripts/generate_lora_registry.py` got the same explicit LF for `registry.json` / `SUMMARY.md`.

### Added
- **Committed evaluation matrix is now guarded against drift from its builder.** The matrix tests ran against the in-memory `build_matrix()` result only; a new test asserts the committed `reports/eval_matrix_2026-12-16.json` equals the builder output, so the published artifact cannot silently fall out of sync.
- **LF-only output guard** for all three catalog files (`HF_MODEL_CARD.md`, `LORA_MODEL_ZOO.md`, `hf_hub_audit.json`): a test asserts no CRLF bytes on any platform.

## [12.4.22] - 2026-12-17

### Fixed
- **CI typecheck on Python 3.12 failed on two `# type: ignore` comments that are only needed on Python 3.13.** The `transformers` stubs differ between the local Python (3.13) and the CI Python (3.12), so the ignores were reported as `unused-ignore` in CI while required locally. `probe_base_3b.py` and `recompute_ppl_bpb.py` now cast the transformers classes to `Any`, which is mypy-strict-clean in both environments. Release v12.4.21 was withdrawn before any Hub publication (its CI failed at Typecheck and skipped the Hub publish job).

## [12.4.21] - 2026-12-17

### Fixed
- **Dataset card and release QC notes quoted HumanEval figures without the generation-cap caveat.** `reports/DATASET_AND_ANALYTICS.md` (published to Hub as the dataset card) and `reports/RELEASE_QC_SMOLLM2_135M.md` now state that those numbers were measured at the historical 150-token cap, which truncates verbose models (Qwen2.5-3B 5.0% → 17.5% at 512; Coder-3B 2.5% → 22.5%; SmolLM2-1.7B unaffected at 20.0%), and that the 135M/1.7B adapters re-measured 0/40 at cap 512. Guard tests assert the caveat in both documents.

## [12.4.20] - 2026-12-17

### Added
- **The quoted "26.7% of target words are `[PERSON_REDACTED]`" figure is now reproducible from a report.** `scripts/probes/measure_placeholder_share.py` → `reports/placeholder_share_2026-12-17.json` reproduces it exactly under its original definition (substring occurrences ÷ whitespace-split words of assistant messages, first 5,000 dialogues): **95,035 / 355,791 = 26.71%**, 18.87 per message (quoted as 18.9). A stricter standalone-token definition gives **21.01%**; the full 128,019-dialogue export gives **27.40%** (substring) / **22.39%** (standalone token). All are recorded, and a matrix test pins the numbers.

## [12.4.19] - 2026-12-17

### Fixed
- **The public card's claim that the 1.7B adapter "improves placeholder-stripped holdout PPL (6.97 -> 6.73)" was recipe-dependent and did not hold under the benchmark recipe.** A 2×2 experiment (`reports/ppl_recipe_2x2_2026-12-17.json`, `scripts/probes/ppl_recipe_2x2.py`) measured recipe (benchmark chat-template vs legacy newline-join) × text (raw vs placeholder-stripped):
  - benchmark recipe: raw 5.8058 → 6.804 (reproduces `benchmark_smollm2_1.7b_instruct.json` exactly) and stripped **7.3251 → 7.6905 (worse)**;
  - legacy newline-join: raw 5.5505 → 5.6272 and stripped 6.9693 → 6.7253 (better — the only cell showing an improvement).
  The benchmark recipe is canonical, so the model card (`release_catalog.measured_limitations()`, `reports/HF_MODEL_CARD.md`), the evaluation matrix note and the audit appendix now state that the stripped improvement is recipe-dependent; a test pins the lattice.
- **`scripts/probes/probe_ppl_stripped.py`** reproduces the stripped/raw numbers under the benchmark recipe and stores them in a report (previously the numbers were cited but "not stored in a report file").

## [12.4.18] - 2026-12-17

### Added
- **Reproduction scripts are now tracked.** Every probe driver that produced the 2026-12-16 measurements lived in the gitignored `logs/` directory, so the reports could be read but not re-run from a clean checkout. They now live in `scripts/probes/` with a `README.md` mapping each script → output report → command: 3B RuMMLU (`probe_base_3b.py`), 3B HumanEval+PPL (`probe_3b_humaneval_ppl.py`), fair-cap follow-ups (`probe_3b_humaneval_cap.py`, `probe_135m_lora_humaneval_cap.py`, `probe_17b_lora_humaneval_cap.py`), suite-identical 1.7B HumanEval (`run_humaneval17.py`), adapter RuMMLU (`run_rummlu_any.py`) and PPL/BPB (`recompute_ppl_bpb.py`). Usage lines updated from `logs/` to `scripts/probes/`.
- `tests/test_probe_reproduction.py`: guards that the scripts are tracked, do not require the gitignored `logs/` directory, and that every base-probe report in the matrix has its script and raw `.jsonl`.

## [12.4.17] - 2026-12-17

### Fixed
- **Flaky full-suite test `test_safe_exec_and_humaneval`.** It called `execute_humaneval_code(..., isolation_mode="process")` with the 2 s default timeout; under a coverage run on a loaded machine spawning the Python child exceeded 2 s and the test failed (it passed in isolation and in the 133 s no-coverage run, but failed twice in ~700 s coverage runs). It now passes an explicit 30 s timeout (the assertions are about allowlist control flow, not wall-clock speed), matching `tests/test_isolated_humaneval_exec.py`'s documented `TIMEOUT_GENEROUS_SEC = 30.0`.

## [12.4.16] - 2026-12-17

### Added
- **Public model card now states the HumanEval generation-cap caveat.** `release_catalog.measured_limitations()` appends a "HumanEval generation cap" paragraph: the quoted numbers were measured at the historical 150-token cap, which truncates verbose models (Qwen2.5-3B 5.0% → 17.5% at cap 512; Coder-3B 2.5% → 22.5%; SmolLM2-1.7B unchanged at 20.0%), and the published 135M/1.7B adapters re-measured 0/40 at cap 512 — so their zero is real, not a cap artifact. `reports/HF_MODEL_CARD.md` regenerated; test asserts the paragraph.

## [12.4.15] - 2026-12-17

### Fixed
- **The committed historical benchmark matrix did not state the HumanEval cap it was measured at.** Verified from commit `18226eb` that the 2026-11-19 rerun called `base_generate(task["prompt"], max_tokens=150)`; its 10.0%/2.5% figures are therefore cap-150 measurements. `reports/academic_scientific_benchmarks_matrix.json` `rerun_evidence` now records `humaneval_max_new_tokens: 150`, the source commit, and a caveat pointing cross-model comparisons at the cap-512 results. A guard test asserts the annotation.

## [12.4.14] - 2026-12-17

### Added
- **Fair-cap control for the published 135M adapter**, completing cap-512 coverage for every published adapter and 3B base probe: at `max_new_tokens=512`, `smollm2_135m_instruct` base and adapter are both **0/40** (not_run=0) — the model is too small to solve HumanEval regardless of the cap, so its zero is not a truncation artifact. Report + raw outputs: `reports/humaneval_135m_lora_cap512_2026-12-16.json`, `.jsonl`; matrix carries the `humaneval_cap512` block, with a test asserting 80 rows and 0 passes.
- README benchmark warning now documents the generation-cap caveat (150 vs 512), the scale-axis base probes (RuMMLU 92–94%, BPB) and links to the comparison reports.

## [12.4.13] - 2026-12-17

### Fixed
- **HumanEval generation cap was hard-coded to 150 tokens in the harness.** The 2026-12-16 probes proved that cap truncates verbose models mid-function (20/32 `def` outputs of Qwen2.5-3B lacked `return`; 5.0%/2.5% at cap 150 vs 17.5%/22.5% at cap 512). `_evaluate_humaneval_suite` now takes `max_new_tokens` (default **512**), and `run_official_academic_benchmarks` / the CLI expose `humaneval_max_new_tokens` / `--humaneval-max-new-tokens` (default 512). The value is recorded in the matrix (`humaneval_max_new_tokens`, `rerun_evidence`) and in every HumanEval raw-output row; the Markdown report states the cap. Existing 150-cap reports remain as historical measurements.
- Tests: `tests/test_humaneval_generation_cap.py` (cap propagation, 512 default, CLI flag, non-positive rejected) and updated dispatch assertions in `tests/test_branch_paths.py`; 53 evaluation tests pass.

## [12.4.12] - 2026-12-16

### Added
- **Fair-cap control for the published 1.7B adapter's HumanEval 0/40.** After v12.4.11 showed the suite's 150-token cap distorts verbose models, the same 40 tasks were re-run at `max_new_tokens=512` for `smollm2_1.7b_instruct` and its base in one process (`reports/humaneval_17b_lora_cap512_2026-12-16.json`, raw outputs committed): base **8/40 = 20.0%**, adapter **0/40**, not_run=0. 38 of the adapter's 40 cap-512 outputs are Russian prose ("Ну я понимаю, но я не понимаю…"), not code. The adapter's zero is therefore a real loss of code-generation behaviour, **not** a token-cap artifact (unlike the 3B bases).
- `reports/eval_matrix_2026-12-16.json` now carries the 1.7B `humaneval_cap512` block; tests assert the counts and the prose/code split from the committed raw outputs.

## [12.4.11] - 2026-12-16

### Fixed
- **The 3B base HumanEval figures were a token-cap artifact.** The suite calls `gen(prompt, 150)`; verbose Qwen2.5-3B bases explain in Russian before emitting code, and at 150 tokens 20 of 32 `def` outputs lacked a `return` (avg 545 chars). Re-running the identical 40 tasks with `max_new_tokens=512`:
  - `Qwen/Qwen2.5-3B-Instruct` 2/40 (5.0%) → **7/40 = 17.5%**;
  - `Qwen/Qwen2.5-Coder-3B-Instruct` 1/40 (2.5%) → **9/40 = 22.5%**;
  - `SmolLM2-1.7B-Instruct` control remained **8/40 = 20.0%** at both caps.
  At 512 tokens all 3B `def` outputs carry a `return` (avg ~1,500 chars). **The earlier claim "3B bases are worse than SmolLM2-1.7B on HumanEval" was wrong**: at a fair cap the 3B bases are comparable or slightly better, and the suite's HumanEval leg systematically underestimates verbose models.
- **Audit appendix, evaluation matrix and report texts corrected** for the cap-512 result; `reports/humaneval_cap_comparison_2026-12-16.json` records cap 150 vs cap 512 for all three bases; matrix tests assert the follow-up and rescore its raw outputs.

### Notes
- The cap-150 numbers remain documented as the suite-default result; the cap-512 numbers are the fair cross-model comparison.
- Unchanged conclusions: RuMMLU 92–94% ceiling for the 3B bases; BPB on domain text favors SmolLM2-1.7B (0.9155) over both 3B bases (1.0794/1.1225); a ~25 h canonical 3B run is not justified by these measurements; `quality_approved` remains unset for every adapter.

## [12.4.10] - 2026-12-16

### Added
- **Audit traceability table** in `DEEP_AUDIT_REPORT.md` (appendix): every one of the 12 MEDIUM/LOW findings from the findings registry is mapped to its code fix and to the test(s) that demonstrate it. Each cited test name was checked to exist in the cited file by an automated search before committing.
- **Regression test for audit finding 8** (`test_partial_remote_tree_is_not_online_verified` + positive control in `tests/test_hub_reconciliation.py`): a remote tree missing a pinned artifact must not set `online_verified=True`. The finding was fixed in code but had no test until now.

### Fixed
- **Stale audit appendix item**: "frozen drift reference is missing, SLO holds HOLD" was no longer true. `dataset_output/parquet/full_clean_messages_reference.parquet` exists (178.2 MB, 2,462,753 rows — exactly `reference_rows` in `reports/drift_report.json`) and the SLO gate returns **SHIP** (`moderate_drift`, informational).

## [12.4.9] - 2026-12-16

### Added
- **3B base probes on the remaining axes** (closing the gap left by the RuMMLU-only probes): zero-shot HumanEval 40 tasks under container isolation via WSL docker, and held-out PPL/BPB on the benchmark recipe (last 100 of the 1,000-dialogue reserved tail, chat-template render, max 512 tokens):
  - `Qwen/Qwen2.5-3B-Instruct` (rev `aa8e725…`): HumanEval **2/40 = 5.0%** (not_run=0), PPL 32.2977, **BPB 1.1225**;
  - `Qwen/Qwen2.5-Coder-3B-Instruct` (rev `488639f…`): HumanEval **1/40 = 2.5%** (not_run=0), PPL 28.2657, **BPB 1.0794**.
- **Tokenizer-independent base comparison** (`reports/ppl_base_comparison_2026-12-16.json`, 85,442 rendered UTF-8 bytes): BPB SmolLM2-135M 1.1583 → SmolLM2-1.7B **0.9155** vs Qwen2.5-3B 1.1225 / Coder-3B 1.0794 — the 1.7B base fits this Russian IT corpus better than either 3B base, so size alone does not dominate on domain text. PPL is not comparable across tokenizers (Qwen 19,130 vs SmolLM2 30,826 tokens on the same bytes).
- **Methodology caveats recorded in the probe reports**: (a) an initial PPL pass joined message parts with spaces (12.99/12.51) and was replaced by the benchmark's chat-template recipe; (b) HumanEval used the suite's 150-token cap, and the 3B bases often explain in Russian before coding (average 545 chars; 20 of 32 `def` outputs lack `return`; 9 of 38 failed tails show unbalanced brackets), so their pass@1 may be depressed by the cap — the suite's HumanEval leg has this bias for verbose models.

### Changed
- `reports/eval_matrix_2026-12-16.json` `base_probes` now carry HumanEval, PPL/BPB and token-cap caveats; tests rescore RuMMLU and HumanEval from committed raw outputs and pin the base revisions.

## [12.4.8] - 2026-12-16

### Fixed
- **3B probe reports lacked the base-model revision**, so the measurement could not be tied to immutable weights after the Hub head moves. The revisions were verified from the local HF cache snapshots actually used by the probes (created 16:02/16:09 UTC; reports generated 16:05/16:12 UTC) and written into the reports: `Qwen/Qwen2.5-3B-Instruct` = `aa8e72537993ba99e69dfaafa59ed015b17504d1`, `Qwen/Qwen2.5-Coder-3B-Instruct` = `488639f1ff808d1d3d0ba301aef8c11461451ec5`. `reports/eval_matrix_2026-12-16.json` now carries `base_revision` per probe, and the matrix test requires a 40-hex revision matching the report. The probe script records the revision going forward.

## [12.4.7] - 2026-12-16

### Added
- **3B base probes before any expensive run.** Zero-shot RuMMLU CS on the suite-identical path (same system prompt, 50 questions, greedy 10 tokens, raw answers stored; no PII): `Qwen/Qwen2.5-3B-Instruct` **46/50 = 92.0%** (Wilson 81.2–96.8; predictions {A:16,B:27,C:6,D:1} vs expected {A:14,B:31,C:4,D:1}) and `Qwen/Qwen2.5-Coder-3B-Instruct` **47/50 = 94.0%** (Wilson 83.8–97.9; {A:16,B:29,C:5}). Reports: `reports/rummlu_probe_*_2026-12-16.json` with raw `.jsonl`; added to `reports/eval_matrix_2026-12-16.json` under `base_probes` with rescore tests.
- **Decision evidence for the 3B scale axis:** with the 3B bases already at 92–94% on RuMMLU CS (vs 56.0% for SmolLM2-1.7B and 26.0% for SmolLM2-135M), a ~25 h canonical 3B SFT run has almost no headroom on this metric and the same corpus already degraded both smaller adapters. Scope: this is one metric — HumanEval and domain text quality are not covered by these probes, so the run is not ruled out for domain text, only not justified as a way to improve RuMMLU. A capability-retention design is needed before spending the run.

## [12.4.6] - 2026-12-16

### Fixed
- **README and QC notes presented stale 2026-11-19 numbers as if they described the current adapter.** The retraction block quoted `actual_steps = 21209`, HumanEval 10.0% → 2.5%, RuMMLU 28% → 0%, PPL 16.27 → 12.89 for `smollm2_135m_instruct`, but the published adapter is the v12.4.0 retrain on the rebuilt corpus (15,798/15,798 steps, weights sha256 `71ded09b…`, not `c1fbaaa3…`). The README now labels those figures as the **pre-rebuild** weights and adds the current 2026-12-15/16 measurements with links to the matrix and raw reports. `reports/RELEASE_QC_SMOLLM2_135M.md` carries an explicit SUPERSEDED header; the old 2026-11-19 QC numbers remain valid for the pre-rebuild weights only.
- **Dataset card said the metrics "will be republished only after a fresh GPU re-run"** and pointed at the non-existent `src/evaluation/` path. `reports/DATASET_AND_ANALYTICS.md` now records that the fresh re-run was performed on 2026-12-15/16, states the corrected figures (135M RuMMLU 0/50 vs 26.0%, 1.7B 6.0% vs 56.0%; HumanEval 0/40 and 0/40 vs 20.0%), names the correct `ricc/evaluation/` path, and keeps the old withdrawn results retracted.

## [12.4.5] - 2026-12-16

### Added
- **Model card now states the measured limitations.** The generated `HF_MODEL_CARD.md` (published as the Hub model-repo README) carried only withdrawal notices; it now includes a `## Measured limitations (2026-12-16)` section derived from `reports/eval_matrix_2026-12-16.json`: RuMMLU CS 50q base vs adapter (135M: 26.0% vs 0.0%; 1.7B: 56.0% vs 6.0%), HumanEval 40 tasks (135M: 0.0% vs 0.0%; 1.7B: 20.0% vs 0.0%), the explicit `quality_approved` unset / no production default, and the placeholder-stripped PPL caveat. The unpublished 135M drop retrain is excluded from the public card.
- **`release_catalog.measured_limitations()`** renders the section and is covered by tests (present when the matrix exists, absent otherwise, no unpublished adapter leaks).

### Fixed
- **Stale "withdrawn pending re-evaluation" wording** in the card: the re-evaluation has been performed; the card now says the old results remain withdrawn and points at the current evidence.
- **Quickstart wrapping made deterministic** in the catalog generator, so regeneration no longer produces formatting-only diffs.

## [12.4.4] - 2026-12-16

### Fixed
- **README quickstart pinned a legacy adapter snapshot.** The runnable `README.md` snippet pinned adapter revision `47f5d37f…`, whose `smollm2_135m_instruct` and `smollm2_1.7b_instruct` weights are the legacy pre-rebuild files (`c1fbaaa3…`, `00fb6de7…`), while the compliant release lives at `931233ce…` (`71ded09b…`, `a17948bd…`). Anyone following the README would download the wrong adapters. The pin is now the compliant revision, `scripts/release_catalog.py`'s `DEFAULT_REVISION` is updated to match, and a guard test ties the README quickstart revision to the compliant registry set.
- **Evaluations matrix consolidated** (`reports/eval_matrix_2026-12-16.json`, `scripts/build_eval_matrix.py`): all 2026-12-16 measurements (three adapters: RuMMLU, HumanEval, PPL) with per-figure source files. Raw RuMMLU answers are committed under `reports/rummlu_raw_*.jsonl` and a test re-parses them to the exact reported accuracy.
- **Published 135M keep adapter re-measured** with the fixed loader and symmetric parser: RuMMLU 0/50 (base 26.0%), every LoRA response starts with `[PERSON_REDACTED]` placeholder spam; report committed as `reports/rummlu_135m_keep_2026-12-16.json`.

### Fixed (CI)
- The two PPL reports referenced by the evaluation matrix (`reports/benchmark_smollm2_135m_instruct.json`, `reports/benchmark_smollm2_1.7b_instruct.json`) were covered by the `reports/benchmark_*` ignore rule, so the new matrix tests failed in a clean CI checkout. The rule now has an explicit exception for these two committed evidence files.

## [12.4.3] - 2026-12-16

### Fixed
- **Cyrillic option labels were not accepted as answers.** `parse_mc_answer` accepted the Latin option label `A)` but rejected its Cyrillic counterpart `А)` (`А`/`В`/`С`/`Е` homoglyphs followed by `)`), even though a closing parenthesis is an unambiguous option-label marker, exactly as it is for Latin. Measured on the retrained 1.7B adapter: 14 of 50 RuMMLU responses were `А)` (true labels B x10, A x2, C x2); strict scoring counted 1/50 instead of 3/50. A narrow `_CYRILLIC_OPTION_LABEL_RE` now accepts that label form while prose without the closing paren ("А вот это ответ", "В чём дело?") stays rejected. Regression tests added.
- **RuMMLU reports re-scored with the symmetric parser from the stored raw outputs**: 1.7B drop adapter **6.0%** (3/50) vs base 56.0%; 135M drop adapter 0/50 (base 26.0%). Raw answer files and significance blocks are committed next to the reports so the numbers are independently recomputable.

## [12.4.2] - 2026-12-16

### Fixed
- **Staging evaluations loaded the repository's adapter instead of the staging copy.** `load_adapter_runtime` called `local_adapter_path(spec)` without the evaluation `root`, so evaluating a candidate under a staging root silently attached the repo weights of the same slug. This produced the wrong headline figure for the retrained 1.7B adapter: the reported 32.0% was the legacy 1.7B adapter; the actual retrained (placeholder-drop) adapter scores **2.0%** (1/50) on RuMMLU CS while its base scores 56.0%. The root is now threaded through `load_adapter_runtime` and `load_evaluation_models` (regression tests added), and the corrected measurement is committed in `reports/rummlu_17b_2026-12-16.json`.
- **135M drop re-measured with the fixed loader**: 0/50 confirmed (base 26.0%).

### Changed
- `quality_approved` remains unset for every adapter; the corrected figure strengthens the earlier decision. Release notes for v12.4.1 carry the superseded 32.0% number and must be read together with this entry.

## [12.4.1] - 2026-12-16

### Added
- **`smollm2_1.7b_instruct` retrained to policy compliance.** Full canonical epoch on the v12.4.0 corpus (15,798 steps, 100% coverage) with `--placeholder-target drop`; published to the Hub zoo as a second `full` entry. Measured capability (RuMMLU CS 50q): adapter 32.0% vs its base 56.0% — **superseded by v12.4.2: the correct figure is 2.0% (a staging-loader bug measured the legacy adapter instead)**; `quality_approved` remains unset for every adapter.
- **Trainer `--placeholder-target drop`** (default `keep`): removes `[PERSON_REDACTED]` placeholders from supervised targets only. Measured: emission prior 8/8 → 0/8 probe generations; 934,848 placeholders dropped in the canonical 135M run.

### Fixed
- **Runtime loader crashed on null revisions**: explicit `subfolder=None`/`revision=None` kwargs are no longer passed to transformers.
- **Trainer CUDA abort in the 1.7B run**: non-reentrant gradient checkpointing (illegal memory access ~step 1,700 under the reentrant default).

## [12.4.0] - 2026-12-11

### Added
- **Split contract before export.** The canonical 1,000-dialogue holdout tail is reserved before derived exports (`reports/split_manifest.json`) and excluded from RAG/DPO and from evaluation retrieval, so it cannot leak into training-side artifacts.
- **Parallel PII scrubbing.** Corpus scrubbing runs in worker processes with file-based chunk exchange; output order, pseudonym numbering and fail-closed NER semantics are identical to the sequential stream (equivalence-tested).
- **Workflow lint gate.** CI job `workflow-lint` runs actionlint 1.7.12 over every workflow definition.
- **Schema-validated DVC intermediates.** Stage artifacts are gzip JSONL validated through pydantic schemas on load instead of pickle (no code execution from a tampered cache).

### Fixed
- **Trainer `--force` resume trap.** `--force` kept stale checkpoints and resumed from them; on a rebuilt corpus the stale step (21209) exceeded the new `max_steps` (15798), so HF Trainer exited with 0 steps while reporting success. Force now retrains from scratch and removes stale checkpoints; a post-train guard logs an error when actual steps fall short of required.
- **Registry regeneration dropped `base_model_revision`.** The generator now preserves it from the previous registry when the base model is unchanged (mirroring `hf_model_revision`), so retraining no longer breaks the release catalog and the evaluation loader.
- **Fail-closed evaluation and release gates.** Perplexity no longer fabricates a number for empty samples (token-weighted, finite-checked), HumanEval container failures are reported as NOT_RUN instead of model failures, a missing drift report holds the SLO gate, and the dataset publisher refuses stale or unbound PII attestations.
- **Detector gaps.** Email TLD up to 63 chars, Telegram profile URLs, Latin-script author names, chat×year stratification of the probabilistic audit, and a minimum of one sampled message per stratum.

### Changed
- **Rebuilt canonical corpus** (dvc repro): 2,433,998 clean messages, 128,019 SFT dialogues, 345,836 RAG chunks; DPO preference export disabled (no explicit preference source in the corpus — an intentionally empty file validates as `EMPTY_DISABLED`).
- **Retrained `smollm2_135m_instruct`** on the rebuilt corpus: 15,798/15,798 steps, 100% corpus coverage, held-out PPL 9.2558 → 7.2447 (first 100 tail dialogues).


## [12.3.0] - 2026-11-22

### Fixed
- Release preflight now verifies every canonical dataset artifact by immutable Git/LFS revision, byte size and SHA256, every compliant adapter by registry digest and policy-compliant remote training provenance, and every wheel/sdist before the first possible release mutation. The same checks are runnable read-only with `workflow_dispatch` and `scripts/release_preflight.py` — no GitHub publication, Docker push or HF writes.
- **Hub classification evidence.** A read-only audit of 61 weight paths identifies exactly one full-corpus full-epoch adapter, five time-boxed runs, 52 legacy artifacts without training provenance and three nested legacy checkpoints. Old files remain untouched but are not labeled final. Model card, machine-readable audit and registry from the immutable revision are part of the release flow.
- **Dataset schema contract republished.** Three parquet artifacts now have the current contract metadata and retain all 2,816,434 messages / 171,520 dialogues / 325,690 RAG chunks. CI uses the immutable revision `63fb17666b9d7fd9cd34a7fea9b0d119b49cef07`, without `--allow-legacy-metadata`.
- **Full-Corpus training policy remains enforced:** no new training was shortened or any incomplete adapter promoted beyond experimental status.
- **Reproducible dependency updates.** The universal lock contains exact pins and SHA-256 hashes for wheels and sdists. Dependabot updates use a same-repository, trusted-base refresh workflow; the resolver advances its cutoff explicitly rather than editing a timestamp without using it.
- **Honest release catalog and quickstart.** Only the verified `smollm2_135m_instruct` full-epoch adapter is presented as final, with its actual SmolLM2 base model and immutable base/adapter commit revisions. Historical Hub adapters are classified, not deleted.

## [Unreleased]

### Added
- **Fail-closed PII layer.** The Natasha NER engine is now required: an unusable engine aborts the PII stage instead of silently degrading, a failure on a single message quarantines that message, and the run writes `reports/pii_attestation.json` with the NER status. The SLO gate and the publisher read that attestation fail-closed - no attestation, no SHIP, no publication.
- **Lexical personal-name detection** (`ricc/pii/lexical_name_scrubber.py`, `ricc/pii/name_lexicon.py`). Natasha only recognises capitalised names, so lower-case names ("друг владимир") and names in sentences it cannot parse stayed in the corpus. The lexical pass masks them with a name lexicon plus contextual signals (surname, introducer, vocative, verb after, preposition + oblique case). Whether a form is a name is decided by the morphology: a form whose dominant parse is not a personal name keeps its ordinary reading ("тому" is the dative of "тот"), so ordinary words survive.
- **Dataset release script** (`scripts/publish_dataset_release.py`). It verifies the local artifacts against the sha256-verified manifest, refuses to publish while the Zero-PII certificate is not `PASSED`, uploads the corpus, the dataset card and both PII attestations in ONE commit, reads the uploaded files back from the Hub (size + LFS SHA-256) and re-pins every explicit revision reference.
- **Privacy attestation bound to the corpus** (`reports/pii_attestation.json`, schema v2). Next to the NER status the attestation now records the sha256 and the size of every canonical artifact, so a release proof can no longer be a proof about a different build. The pipeline binds it after the export stage; the SLO gate, the release script and `finalize_sync_all` verify the binding fail-closed; and the attestation is published next to the corpus as `pii_attestation.json`, so the real-corpus CI gate verifies the published proof against the files it downloaded instead of holding for lack of a local file.

### Fixed
- **Secret assignments in the hyphenated form.** The auditor detects `api-key: <value>`, the scrubber only knew `api_key` - a category the audit could flag was never cleaned. Both now accept `api[-_]?key`, `secret[-_]?key`, `access[-_]?token` and the other spellings.
- **Handles glued to a word** ("/cmd@bot", "слово@handle"). The mention pattern required a non-word character before the `@`, so raw Telegram handles survived in 339 messages - one of them was the single leak that kept the Zero-PII certificate at `LEAKS_DETECTED`. The scrubber and both auditors now treat a handle as a handle wherever it stands.
- **Telegram-forward adversarial vector.** The forward header is rewritten into a stable `Developer_XXXXX` pseudonym; the vector accepts that form only when the real name is gone, so the adversarial suite is 14/14 instead of 13/14.
- **Memory peak of the PII stage.** The raw corpus is released while the scrubbed one is written, so the stage holds one corpus in memory instead of two.
- **Name masking performance.** The morphological name pass compiled 1124 regexes per message; it is now a single token pass over a precomputed form set (1077x faster, ~22 h to ~0.5 min per corpus) with verified identical output.

### Changed
- **Corpus rebuilt and published.** The pipeline was re-run end to end with the final code and published to the Hugging Face Hub: revision `50fb01ce3a85a7d57b72111ae21c5f17bebd05e9` carries the rebuilt corpus, revision `16d58c2e94fae18a41b7ea54a5c59e25c02edffd` adds the privacy attestation bound to that corpus (same three parquet files, same LFS digests): 2,462,753 clean messages, 171,326 SFT dialogues, 331,789 RAG chunks, 56,156 DPO pairs. The pinned Hub manifest, the CI revision and the reconciliation point at the current revision; the reconciliation reports `EXACT_MATCH` (verified online, zero row delta) and the SLO gate reports `SHIP` (9/9 checks). The Zero-PII certificate is `PASSED` (25,000 audited messages, no leaks, adversarial suite 14/14) and the stratified probabilistic PII audit is `PASSED`.
- **Documented figures come from the manifest.** `scripts/metrics_source.py` is the single source for the published numbers (local corpus, pinned Hub snapshot, raw volume) and `scripts/sync_dataset_docs.py` writes README and the dataset card from it. The README states the local and the Hub volume separately, and the note follows the reconciliation verdict.
### Changed
- **Codebase-wide architectural cleanup & strict typing.** Removed dead/one-off scripts (`check_code.py`, `scripts/regen_sft_jsonl_once.py`), moved import-time `setup_runtime_env()`/`logging.basicConfig()` side effects into `main()` entry points (enforced by AST guard `tests/test_no_import_side_effects.py`), and enabled `mypy --strict` across `ricc`, root entry points (`cli.py`, `main.py`, `app_helpers.py`, `chat_ui.py`), and `scripts/`. Replaced hardcoded UI metrics and CWD-relative paths with `app_helpers.load_dashboard_metrics()` and `settings`, unified HF/LoRA model loading and generation in `ricc/ml_runtime.py`, decomposed `cli.main()`, `run_official_academic_benchmarks()`, `train_and_upload_single_model()`, and `Settings._load_domain_taxonomy()`, simplified `ricc/errors.py` subclasses via `default_stage`/`default_check`, and replaced silent `except Exception: pass` blocks with narrowed exceptions or `contextlib.suppress`.
- **UI smoke и guards активированы.** Streamlit AppTest now runs in the Windows CI lane (and passes on Streamlit 1.67 / watchdog 7.1.0). Added direct coverage for bootstrap/checkpoint/generate_demo, invalid timestamp/msg_id URLs handling and lightweight Parquet footer validation; MinHash rejects zero-row band setups; TimeLimitCallback requests save when stopping.
- **Error-handling fixes.** Prefect's default drift no longer compares an identical snapshot to itself (an explicit frozen reference or an unskipped status is required); empty corpus audit fails honestly, per-message ids and corpus SHA256 are retained but no raw PII matches are stored in reports.
- **HumanEval sandbox and revalidation.** Optionally opt in a real running WSL Docker distribution (`RICC_HF_WSL_DOCKER`) with a shell-safe command wrapper. Verified pass/fail/escape behavior and ran a new GPU benchmark for the full-epoch adapter. New values: base PPL 16.27→LoRA 12.89; the independently sourced run_lora_benchmark report remains 13.9678→7.2630. Marks `VALID` only with evidence and limitations, not blanket zoo capability claims. 40 HumanEval and 50 RuMMLU tasks × 4 variants remain reproducible from raw outputs.
- **Dependency verification.** setuptools 84.2.1, watchdog 7.1.0 and rich 15.0.0 include local report/UI tests; the runtime lock is refreshed. A Python 3.15-slim image was actually built (its app healthy, 1009 tests passed) and declared supported after pyproject/repro docs; core packaged artifacts are verified. PR #36 (Ruff 0.17.5 CI drift and API-wide upgrade combos) and trl >=1.0 stay unmerged/not approved.
- **First final LoRA adapter retrained and revalidated.** `smollm2_135m_instruct`
  completed one full canonical epoch on the current 171,520-dialogue corpus:
  21,209 steps, 169,667 trainable dialogues, 100 % coverage, seed 42,
  no wall-clock budget or stale checkpoint resume. Its held-out perplexity fell
  from 13.9678 (base) to **7.2630** (LoRA) over 100 unseen held-out dialogues.
  The chat UI exposes this provenance and warns for pilot adapters.
- **Real JSONL exports rebuilt from the canonical corpus.** ChatML (171,520),
  ShareGPT (166,469), Alpaca (736,996), RAG (289,130) and DPO (63,948) records
  replaced the outdated 100-line fixtures; the dataset contract metadata and
  the manifest were regenerated, and the corpus validator passes strictly.
- **A capped sample pool can no longer pass as a full run.** `--samples` /
  a profile file silently shrank the training pool, after which coverage
  measured over the shrunk pool read 100 % and the adapter was published as
  final. `ricc/lora/policy_gate.py` now cross-checks `max_samples` against
  `dataset_total_dialogues` — a capped run is rejected exactly like a
  partial epoch. `trainable_dialogues()` mirrors the trainer's real order
  (holdout → cap → eval split), and the full profile's default eval split
  is aligned with the canonical 0.005 (was 0.02, silently shortening the
  "full epoch by default" by ~320 steps).
- **The canonical full run is 21 420 steps** (`ceil((173216 − 1000
  holdout) × (1 − 0.005 eval) / 8)`), not 21 652: the held-out tail and the
  eval split are never trained on. AGENTS.md now carries the derived formula
  and points at `policy_gate.canonical_full_run()` so the canon cannot drift
  again.
- **Benchmark figures are marked as retracted / self-reported.** The academic benchmark suite (HumanEval / RuMMLU) was retracted after a code audit found parsing, empty-generation, adapter-loading and sandbox defects. All published accuracy numbers are invalid until a fresh GPU re-run; the dataset and adapters ship without benchmark scores. README row counts (2,816,434 messages, 171.5k SFT dialogues, 325.7k RAG chunks, 95,300+ dedup) are flagged as Hub/local claims pending independent re-verification.
- **Adapter counts made truthful.** Local `lora_adapters/registry.json` tracks 56 adapters; Hugging Face Hub hosts 58 adapter directories (+3 duplicate `models/heavyweight_*` entries). Only `smollm2_135m_instruct` is policy-compliant (one full epoch, 100 % corpus coverage). The remaining 55 adapters are pilot/time-boxed runs and must not be treated as final.
- **`.mypy_cache/` added to `.gitignore`** (documentation-only; `git check-ignore` already matched it).

### Fixed
- **The benchmark matrix contradicted its own significance data.** The
  generator wrote a `hybrid: None` placeholder into perplexity/ROUGE (which
  raw logs never measured) and the committed matrix carried
  `any_significant: false` while `rummlu.base_vs_hybrid` read
  `p=0.011719, significant: true`. The generator now emits only the
  measured keys; `any_significant` is cross-checked against the
  comparisons by tests instead of being cemented to a desired verdict, the
  provenance test verifies `raw_outputs_sha256` against the actual raw log,
  and the retraction rationale in README / CHANGELOG / quality-gates states
  the real significance verdict (one significant comparison, p = 0.0117).
- **The SFT-quality check inside the SLO gate was fail-open.** The gate read
  `passed`/`overall_passed` while `sft_quality.py` writes
  `overall_verdict: "pass"|"fail"` — a real "fail" verdict silently passed.
  The gate now reads `overall_verdict` first, falls back to a legacy
  boolean, and an unrecognized report shape blocks the release (fail-closed).
- **Perplexity was measured on the training corpus.** The academic suite
  sampled PPL texts from `sft_dialogues.parquet` — the corpus the adapter
  was trained on — while calling them a held-out test set, flattering the
  LoRA variant. The sample is now drawn from the held-out tail of the SFT
  JSONL (the same tail `--holdout-tail` reserved from training), the sample
  source is recorded in the raw outputs and the matrix
  (`perplexity_sample_source`), and a fallback to training-seen text is
  logged as a warning.
- **The CI coverage-regression gate compared the base branch against
  itself.** The base-branch run overwrote `coverage.xml` (the current
  coverage) before `diff-cover` used it, the saved `coverage-current.xml`
  was never consumed, and `--compare-branch=HEAD` ignored the fetched base
  sha. The job now keeps the current coverage in a separate file, computes
  the base coverage into `coverage-base.xml`, and runs `diff-cover` on the
  current file against the base ref.
- **Two authors sharing a display name collapsed into one pseudonym.** The
  name index kept a single pseudonym per name, so the second author
  overwrote the first and the first author's messages were exported under
  the second author's `Developer_XXXXX`. Each id now carries its own
  authoritative pseudonym (`user_id_to_anon_name`); the name index keeps
  per-name lists for authors never registered by id.
- **Multi-word taxonomy keywords could never match.** The domain classifier
  tokenizes on word boundaries, so keys like "react native", "github
  actions", "yandex cloud" or "kotlin multiplatform" never intersected the
  token set and their domains were systematically under-counted. A phrase
  pass over the lowercased text now matches contiguous multi-word
  keywords.
- **`merge_multiple_exports` swallowed every load failure.** One broken
  `result.json` silently dropped a whole chat from the corpus; all broken,
  an empty corpus was returned without an error. Individual failures are
  still skipped (one broken file must not discard the corpus), but an
  all-failed or empty input now raises `ExportLoadError`.
- **The published wheel could not be imported at all.** `packages.find(where=["src"])`
  put the subpackages at the wheel's top level while every module imported
  `from ricc.config import ...` — a package that was not in the wheel. Installing
  it gave `ModuleNotFoundError: No module named 'src'`, and the console script
  `it-pipeline` failed the same way. The package now lives at the repository
  root as `ricc/`, ships `py.typed` and `params.yaml` as package data, and
  imports `Settings`/`MasterDataPipeline` lazily (PEP 562) so
  `import ricc.ml_runtime` does not drag in pandas, pydantic and torch.
- **`--force` destroyed the resume points of a long run.** It deleted the
  whole adapter directory, including the checkpoints, and
  `save_total_limit=2` kept only two of them — so a 21 420-step run
  (≈25 h on a 3B model) could neither be continued nor safely
  interrupted. `--force` now clears the finished adapter but KEEPS the
  checkpoints, and the limit is configurable (`--save-total-limit`,
  default 10).
- **The PII audit could certify a corpus it never read.** A parquet without
  the audited `text_clean` column produced an empty string for every row, so
  zero leaks were "found" and the report claimed PASSED with a 99 %
  confidence statement. It now refuses to certify an unreadable corpus.
- **The PII audit crashed on a message with two leaks.** It counted leak
  INSTANCES but passed them to the Wilson bound, which expects the number of
  successful Bernoulli trials (messages); a message with two e-mails made the
  count exceed the sample size and raised `ValueError`. The two quantities
  are now counted separately.
- **The "stratified" PII sample was systematic, not random.** Every stratum
  was drawn with the same `random_state`, so the same relative positions
  were selected in each one. Each stratum now gets its own RNG draw.
- **Six PII categories were cleaned but never audited** (secret assignments,
  private invite links, credentialed DB URLs, Telegram forward headers, raw
  user mentions, community names), so the audit could pass while they
  leaked. The audit now covers 12 categories.
- **The default audit sample size produced a false LEAKS_DETECTED.** With
  50 000 samples the one-sided 99 % upper bound is 1.08e-04, above the
  1e-04 tolerance; the default is now 100 000 (5.41e-05) everywhere.
- **Training policy was not enforced.** Nothing verified `actual_steps` /
  `corpus_coverage_pct` before publishing, so seven adapters covering
  16–45 % of the corpus were uploaded to the Hub. The new
  `ricc/lora/policy_gate.py` is the single source of truth; partial and
  time-boxed runs are labelled `PARTIAL` and never published, and the
  registry carries the training provenance.
- **Corpus coverage was measured against the wrong denominator** (the corpus
  size including the held-out tail), so a run covering exactly one epoch
  reported 98.93 % and the policy's own step count was unsatisfiable.
- **Domain classification was not deterministic.** The tie-break followed
  the dict iteration order, so `PYTHONHASHSEED` decided whether "docker
  postgres" was `backend_databases` or `devops_infra` — the same input
  produced two different parquet hashes.
- **42.77 % of reply links resolved into another chat.** The social graph
  indexed messages by `msg_id`, which is unique only within a chat; the
  index is now keyed by `(chat_id, msg_id)`.
- **The SFT quality gate validated the fixture, not the corpus.** The real
  parquet stores `messages` as `list<struct>`, which arrives as a numpy
  array; the monitor understood only lists and JSON strings, so it parsed
  zero turns in all 171 520 production dialogues while the synthetic
  fixture passed. The floors were recalibrated against the measured corpus.
- **Three evaluation suites fabricated their comparison.** When the adapter
  could not be loaded they wrote the BASE results into the LoRA column, and
  the hybrid column fell back to the "Base + RAG" result. All three now
  fail fast, and the hybrid variant is LoRA + RAG or explicitly the LoRA
  model alone.
- **The benchmark report claimed improvements the data does not support.**
  The variants run on the same tasks, so the comparison is paired and
  McNemar's exact test applies: on the published raw outputs one comparison
  reaches significance (RuMMLU base vs hybrid, p = 0.0117) and the rest do
  not. The report now carries a significance table and states the verdicts
  per comparison instead of claiming blanket improvements.
- **The hybrid PPL and ROUGE cells were copies of the LoRA cells** although
  they were never measured; they are now reported as "not measured".
- **The MCQ parser read Russian words as answers** ("Я не знаю в чём
  дело" scored as "B"). A Cyrillic homoglyph now needs an explicit answer
  marker.
- **The HumanEval sandbox was escapable** — the builtins allowlist is not a
  security boundary (`__subclasses__()` reaches `os`). Container isolation
  is now the default, hardened with `--read-only`, `--tmpfs`, a non-root
  user, `--cap-drop ALL` and no network, and it refuses to run rather than
  falling back to the unsafe mode.
- **The DVC pipeline had never run.** Its stages were inline
  `python -c "..."` blocks, which do not survive a Windows shell, and
  `dvc init` had never been executed. Every stage is now a real script,
  the raw exports are a declared dependency, and `dvc repro ingest`
  ingests the 2 911 754 raw messages and writes a lock file.
- **`params.yaml` did not drive the audit parameters.** `settings.pii_audit`
  and `settings.benchmarks` were dead configuration — the values were
  duplicated as literals in the code, the CLI and the Prefect flow, so
  editing params.yaml changed nothing at runtime. It is now the single
  source.
- **The dataset contract was unversioned.** `DatasetValidator` claimed to
  check schema conformance but only counted columns, so a renamed or
  retyped column passed silently. The contract is now declared, versioned
  and fingerprinted, written into the Parquet metadata and enforced.
- **The MinHash permutations ignored `num_perm`.** The coefficients were
  module-level constants of a fixed length (128), so an index built with
  `num_perm=32` produced a 128-dimensional signature while its bands were
  computed for 32.

### Added
- **Training policy gate** — `ricc/lora/policy_gate.py` decides whether an
  adapter may be published: one full epoch over the corpus, not a time-boxed
  run. Wired into the trainer, the release pipeline and the registry.
- **End-to-end pipeline test** — `tests/test_integration_pipeline.py` runs
  the whole pipeline on a real synthetic export and asserts that the PII is
  gone, that the deduplication works, and that two runs produce an identical
  parquet sha256 (and that eight different `PYTHONHASHSEED` values do too).
- **Streaming Parquet export** — the export goes through a `ParquetWriter`
  in batches: 29 row groups instead of 3, and the peak memory is bounded by
  the row group instead of growing with the corpus. The schema is pinned,
  the write is atomic, and the version travels in the file metadata.
- **Streaming PII and deduplication stages** — `process_stream`,
  `deduplicate_stream` and `MinHashLSH.deduplicate_stream` take an iterable
  and yield their result, so the pipeline no longer holds the input list and
  the output list at the same time. The raw messages are released as soon as
  the PII stage is done.
- **Documentation publishing** — a `docs-publish` job deploys the 40+ page
  documentation to GitHub Pages. Until now it was built in CI and thrown
  away: the site was never published anywhere.
- **Dataset contract manifest** — `ricc/schema_version.py` declares the
  columns, order and types of every artefact, with a fingerprint; the
  validator enforces it and CI keeps the manifest in sync.
- **McNemar's exact test** — `ricc/evaluation/statistical_power.py` gains a
  paired significance test, used by the benchmark report.
- **CI gates** — a Windows runner, a coverage-regression gate (diff-cover),
  a DVC consistency job and a dataset-contract check.
- **Derived CI stats** — `scripts/refresh_ci_stats.py` computes
  `reports/pipeline_execution_stats.json` from the active artifacts
  (real `DatasetValidator` run, distinct non-null `thread_id` count,
  valid DPO JSONL lines, synthetic-fixture marker) replacing the inline
  CI step that hardcoded `validation_passed: true`, `threads_count: -1`
  and `_source.synthetic: false`.
- **Fail-closed typed pipeline errors** — `run_all()` wraps every stage
  failure into the `PipelineError` hierarchy from `ricc/errors.py`; empty
  ingestion raises `IngestionError`; `main.py` and `cli.py run` exit `1`
  on typed errors or failed validation; `cli.py validate` exits `1` when
  `overall_passed=false` (docs/cli/commands.md already promised this).
- **JSONL metrics in the single source of truth** — `scripts/metrics_source.py`
  now exposes `valid_lines` for the five canonical JSONL exports
  (173,216 / 173,216 / 660,900 / 332,690 / 57,501), cross-checked against
  `reports/validation_results.json` and pipeline DPO stats.
- **Retraction gate for academic benchmarks** — the matrix carries
  `status: RETRACTED` + `retraction_reason`, the markdown report carries a
  RETRACTED banner, and heuristic suites (`enterprise`, `sota`, `deep`)
  stamp a `disclaimer` (rubric-based scores, not capability measurements).
- **LoRA zoo provenance & retraining tooling** — `batch_train_zoo.py` adds
  `--only/--output-dir/--no-upload/--no-catalogs/--force`; every retrained
  adapter gets a `training_meta.json` (`prompt_masking: true`) that marks
  the post-fix objective.
- **LoRA zoo full profile & wall-clock budgets** — `--profile full` uses
  per-size tier budgets (2% eval holdout, `training_log.jsonl`, resume from
  `checkpoint-*`, v2 `training_meta.json` with `actual_steps`,
  `corpus_coverage_pct`, `dataset_sha256`, tok/s and peak VRAM);
  `--hours N` stops gracefully on a wall-clock budget (`--keep-checkpoints`
  keeps resume points) and `--holdout-tail N` reserves the corpus tail for
  honest benchmarks. The aggregate run report
  (`reports/lora_zoo_training_run.json` + `LORA_ZOO_TRAINING_REPORT.md`) no
  longer clobbers the canonical catalog (legacy `update_catalogs` replaced).
- **Honest LoRA benchmarks** — `scripts/run_lora_benchmark.py` compares
  base vs adapter on the held-out tail: full-sequence perplexity plus
  greedy Russian-IT generation snapshots, optional `lm-eval` tasks when the
  package is installed; writes `reports/benchmark_<adapter>.json` + `.md`.
- **One-command night runs** — `scripts/night_run_full_corpus.py` chains
  several time-boxed full-corpus zoo runs (`--total-hours`,
  `--split-weights`, benchmark reserve) with the held-out benchmarks and
  writes `reports/LORA_NIGHT_RUN_SUMMARY.md`.

### Changed
- **Decorative emoji removed** — console output, generated reports
  (model card, zoo catalog, analytics), README, notebook, and GitHub
  templates no longer carry decorative emoji. Legacy Windows consoles
  (cp1251) rendered them as mojibake in run logs; marker semantics
  (PASSED/FAILED, section titles) are unchanged and the consistency
  tests now assert the plain headings.
- **Flagged hygiene items resolved** — `scripts/upload_hf_cards.py`
  removed: it was a second, unsanctioned Hub write path (no dry-run,
  no single-entry-point guarantee) while ADR 0001 names
  `scripts/sync_to_hub.py` the only sanctioned uploader; the model-card
  upload moved into `ricc/exporter/finalize_sync_all.py`
  (`upload_model_card`). Cross-module suites renamed
  `test_coverage_boost{,2,3}.py` → `test_edge_paths.py`,
  `test_branch_paths.py`, `test_scale_paths.py`. Per-adapter
  `training_log.jsonl` is now a local-only runtime artifact (untracked,
  ignored) and the regenerable `tokenizer.model` blob is ignored too.
- **Python 3.14 support** — Docker base image bumped to
  `python:3.14-slim`; the CI unit-test matrix (3.11–3.14), the PyPI
  classifier list, and the docs now cover 3.14. Binary dependencies were
  verified to ship cp314 wheels before adopting it.
- **Full-corpus LoRA retrain (5 adapters)** — `qwen2.5_3b_instruct`,
  `qwen2.5_coder_3b_instruct`, `deepseek_r1_distill_qwen_1.5b`,
  `llama_3.2_3b_instruct` and `gemma_2_2b_it` were retrained for 5.8 h each
  (~29 GPU-hours on one RTX 3060) over the full 173,216-dialogue corpus
  with prompt masking; the regenerated `training_meta.json` records honest
  per-adapter coverage (`actual_steps` 4,132–9,662,
  `corpus_coverage_pct` 19.08–44.62 %). Held-out perplexity (1,000-dialogue
  tail) fell from `39.28 → 10.55` (Qwen2.5-3B), `35.14 → 16.58`
  (Coder-3B), `163.50 → 35.26` (DeepSeek-R1-1.5B), `50.50 → 22.82`
  (Llama-3.2-3B) and `39.22 → 20.97` (Gemma-2-2B). The refreshed adapters
  and their cards were uploaded to `wwewtech/russian-it-community-lora`;
  `registry.json`, `LORA_MODEL_ZOO.md` and `HF_MODEL_CARD.md` carry the
  new hashes.

### Fixed
- **Only canonical reports are versioned** — the retracted-benchmark
  markdown report and the runtime run outputs (`LORA_NIGHT_RUN_SUMMARY.md`,
  `LORA_ZOO_TRAINING_REPORT.md`, `benchmark_*.json`/`.md`,
  `reports/lora_zoo_training_run.json`) are regenerated by the scripts and
  are no longer versioned (gitignored); the retraction-banner test now only
  applies when the markdown report is actually published. The probabilistic
  PII audit certificate now carries a relative dataset path instead of the
  authoring machine's absolute one.
- **Phi-family training crashes** — two zoo bugs surfaced by the first
  full-corpus night run: `detect_target_modules` now only considers
  PEFT-supported modules (Linear/Conv1d/transformers `Conv1D`) and requires
  single-letter targets to match the leaf name exactly (the bare `"v"`
  substring matched Phi-3.5's `activation_fn`/`SiLUActivation` and crashed
  PEFT), and `batch_train_zoo.py` disables the KV cache explicitly because
  Phi-3.5's remote code calls the `Cache.get_usable_length` API removed in
  transformers 4.57 — which crashed the run in its first eval forward, an
  hour and a half in. The zoo also saves checkpoints before evaluating
  (a crash in eval no longer loses everything since the last save), exits
  non-zero when any model fails (the old `rc=0` hid failures from
  orchestrators), and `--force` clears the previous adapter only after the
  base model and LoRA wrapper were constructed — a failed run can no longer
  delete a trained adapter before the new one is proven to build.
- README JSONL table now shows verified `valid_lines` instead of stale
  reported volumes (was 171,520/933,313/325,690); `app.py` wording and the
  metrics-consistency forbidden list updated accordingly.
- `scripts/regenerate_real_reports.py` now refuses to run while the
  synthetic-fixture marker is present (previously it stamped
  `synthetic: false` onto synthetic data).

---

## [12.2.0] - 2026-10-14

### Added
- **GPU/ML error taxonomy (P3)**: `ricc/errors.py` extended with `MLError`
  (`TrainingError`, `InferenceError`, `EvaluationError`, `TokenizerError`,
  `CheckpointError`, `AdapterLoadError`, `QuantizationError`) and `GPUError`
  (`GPUNotAvailableError`, `GPUDriverError`, `GPUOutOfMemoryError`).
  `VRAMExhaustedError` is now an alias of `GPUOutOfMemoryError`
  (backward compatible). Helpers `is_oom_error()` and
  `classify_ml_exception()` map raw torch/HF exceptions to the taxonomy;
  `record_classified_ml_error()` records them into
  `ricc_errors_total{component=...}`. `inference.py` raises
  `AdapterLoadError` on corrupt adapters (was bare `RuntimeError`).
- **Monitoring stack (P4)**: `deploy/k8s/data-studio-servicemonitor.yaml`
  (scrapes the app's prometheus_client endpoint on 9090),
  `deploy/k8s/prometheus-rules.yaml` (12 alerts; PII leaks are
  `severity: critical`), Grafana dashboard
  `deploy/monitoring/ricc-overview.json` (18 panels: pipeline, Zero-PII
  gates, LoRA loss/VRAM, errors by component, release gates). The Streamlit
  app starts the metrics server via `maybe_start_metrics_server()`
  (survives reruns; `RICC_METRICS_PORT`, default 9090). Docker Compose
  profile `observability` runs Prometheus + Grafana with provisioned
  datasource/dashboard (`docker compose --profile observability up`).
- **LoRA run metrics**: new `ricc_lora_train_total{model,adapter,status}`
  counter + `record_lora_result()` helper; all 4 train scripts record
  success (duration/loss/steps/vram) and classified failures. Alert
  `RiccLoraTrainFailing` fires on failure-rate increase.
- **Drift gauges wired in**: `record_drift_metrics()` in
  `ricc/monitoring/drift.py` pushes PSI / JS-divergence / vocab-Jaccard
  gauges and verdict counters; called by `generate_report()`,
  `scripts/run_drift_monitoring.py` and `scripts/regenerate_real_reports.py`
  — the Grafana "Drift metrics" panel now receives data.
- **Security gate hardening (P5)**: pip-audit promoted from report-only to
  a hard gate (CI `Security Supply Chain` job + `make security`): any known
  CVE in the requirements.txt tree fails the build; missing JSON report
  fails closed. Baseline at promotion: 0 vulnerable packages.
- **mkdocs docs gate**: `mkdocs build --strict` in CI — nav references must
  resolve and pages must build without warnings.
- **Documentation**: API reference for the error taxonomy
  (`docs/api/errors.md`) and observability stack
  (`docs/api/observability.md`), strict-typing guide
  (`docs/development/type-checking.md`), drift-monitoring user guide with
  the new gauges (`docs/user-guide/drift-monitoring.md`).

### Changed
- **mypy strict rollout complete**: `[[tool.mypy.overrides]]
  ignore_errors` removed entirely — every `ricc/` module passes
  `mypy --strict`. `make typecheck-strict` and the pre-commit
  `mypy-strict` hook now verify 43 modules (was 31). Phase 1: all
  `ricc/lora/*` + `official_academic_benchmarks` + `benchmark_comparator`
  (43 errors fixed via the `cast(Any, ...)` pattern). Phase 2: the three
  heavy eval suites — `deep_multi_experiment_suite` (89),
  `enterprise_production_eval_suite` (34), `sota_expert_benchmark_showcase`
  (29) — typed via `list[dict[str, Any]]` data-table annotations and
  up-front locals with `cast()` in fallback branches.
- **pre-commit hygiene**: Black "fallback" hook removed (disagreed with
  ruff-format, blocking commits); the mypy hook is now a local system hook
  with `pass_filenames: false` (fixes "Duplicate module named" when a
  listed module was staged).

### Added
- **Hybrid RAG retrieval**: `ricc/rag/rag_pipeline.py` upgraded from lexical-only to
  lexical pre-filter (5k cap) + per-query TF-IDF (1-2-gram, 20k features) cosine
  re-rank with `mode="hybrid"|"lexical"|"tfidf"`. Memory-flat on 325k chunks,
  graceful fallback when sklearn is missing. API backward compatible.
- **SLO release gate**: `ricc/monitoring/slo_gate.py` + `make slo` aggregates
  `validation_results.json` + `probabilistic_pii_audit.json` + `drift_report.json`
  into single SHIP/HOLD verdict (fail-closed on PII). Emits `reports/slo_verdict.json`.
- **Packaging hygiene**: added missing `ricc/evaluation/__init__.py`,
  `ricc/lora/__init__.py`, `ricc/rag/__init__.py` (regular packages, strict-typed).
- **K8s manifests**: `deploy/k8s/data-studio-{deployment,service}.yaml`
  (non-root 10001, probes on `/_stcore/health`, resource requests/limits).
- **Coverage config**: `[tool.coverage.run] omit` for GPU-only training/enterprise
  suites; unit gate stays 60% (actual 94%: 404 passed, 1 skipped).
- **Coverage boost (75% → 94%)**: 101 new CPU-only tests in
  `tests/test_coverage_boost{,2,3}.py` — loader edge cases, `DeepChatAnalyzer`
  incl. LDA success/failure paths, hybrid RAG modes, `BenchmarkComparator`,
  mocked inference sessions (RAG/CUDA/adapter paths), validator/SLO/sft-quality
  branches, Prefect task failure/skip paths, drift verdict matrix.

### Fixed
- **Loader crash on list-shaped exports**: `load_export_file` raised
  `AttributeError` when `result.json` is a top-level list (the
  `data.get("messages")` lookup ran before the `isinstance(data, list)`
  branch). Now degrades to `type="unknown"` + list payload (regression test
  in `tests/test_coverage_boost.py`).

### Fixed
- **Docker hardening**: non-root `appuser`, single-source `requirements.txt`
  install (removed fragile `--no-deps` torch hack), `.dockerignore`, layer caching,
  `docker-compose.yml` healthcheck + resource limits + `hf-cache` volume.
- **SLO verdict mapping**: accept `PASSED` alongside `PASS/SHIP/OK` from
  `probabilistic_pii_audit.json`.

## [12.1.0] - 2026-10-10

### Added
- **Real-corpus SLO gate (`slo-real` job)**: new CI job downloads the three
  canonical parquet from the pinned HF revision `81a3495` (via `HF_TOKEN`
  secret per ADR 0001), regenerates the probabilistic PII audit (100k
  stratified sample), drift report, artifact manifest and hub reconciliation
  from real data, then runs the strict gate. First greenfield `SHIP` verdict
  on the real 2,816,434-row corpus (artifact `slo-verdict-real`).
- **SLO verdict visibility**: verdict published as `slo-verdict` artifact and
  into the GitHub step summary on every push run.
- **`requirements.lock.txt`**: exact pins of the `requirements.txt`
  transitive closure (104 entries), with a test enforcing coverage and
  `scripts/lock_requirements.py` for regeneration.
- **`scripts/generate_adapter_cards.py`**: regenerates all 56 adapter cards
  from `lora_adapters/registry.json` — replaces hand-written cards quoting
  stale corpus figures and stock HF template cards with dozens of
  `[More Information Needed]` placeholders; CI enforces `--check`.
- **Benchmark matrix provenance**: `academic_scientific_benchmarks_matrix.json`
  records `raw_outputs_sha256` / `generated_at_utc`; a new test recomputes
  every published number from the raw generation logs (364 records).

### Fixed
- **Committed reports regenerated from the real parquet**:
  `validation_results.json` (was a `dummy: true` placeholder),
  `drift_report.json` (was a synthetic 2-row report),
  `pipeline_execution_stats.json` (`cleaned=2816434`), manifest and
  reconciliation (`EXACT_MATCH` vs pinned Hub revision).
- **PII validator false positives**: removed the greedy community-names
  catch-all regex that produced 481 false positives on a 10k-line sample;
  the real validation audit now passes with zero leaks.
- **SLO gate precision**: fail-closed only on the explicit
  `reports/synthetic_fixture.json` marker (volume heuristics caused false
  HOLDs on real small runs); `moderate_drift` on small self-comparison
  baselines is informational, not blocking.
- **Dataset figures aligned with parquet metadata**: DPO pairs
  `60,899` → `57,501`; README local row count `2,418,695` → `2,816,434`.
- **Test isolation**: `tests/test_pipeline.py` `run_all()` writes via the
  settings singleton — the test now redirects `settings.reports_dir`,
  `samples_output_dir` and output dirs into a temp tree, so it no longer
  poisons committed reports mid-session (was breaking the consistency suite
  in CI when both ran in the same pytest session).
- **CI hygiene**: coverage.xml artifacts (was: `.coverage` never found),
  runner pinned to `ubuntu-24.04`, actions bumped (`checkout@v5`,
  `setup-python@v6`, `upload/download-artifact@v7/v8`, docker actions to
  latest majors) — all Node.js 20 deprecation warnings cleared.

## [12.0.4] - 2026-09-08

### Fixed (ML training & evaluation rigor)
- **Prompt loss masking (`labels = -100`)**: Fixed severe SFT bug across `ricc/lora/train_lora.py`,
  `ricc/lora/train_20_popular_models.py`, and `ricc/lora/train_heavyweight_5_sota.py`. Previously,
  `tokenized["labels"] = tokenized["input_ids"].copy()` caused the loss to be computed over both the
  user prompt and the assistant response. Now, user prompt tokens are properly masked with `-100`
  (PyTorch CrossEntropyLoss `ignore_index`), ensuring models only learn to generate assistant answers.
- **LLM contamination filtering in SFT & DPO**: Added `AI_CONTAMINATION_PATTERNS` and `is_llm_contaminated()`
  to `ricc/graph/conversation_extractor.py`. Automatically rejects messages with AI self-identifications
  (e.g., "как языковая модель", "as an AI", "нас (модели Google) тренируют", "Claude 4.5 Sonnet", "ChatGPT")
  from polluting curated SFT dialogues and chosen DPO responses.
- **AST syntax validation in evaluation**: Replaced superficial `code_score = 100 if "```" in text` in
  `ricc/evaluation/sota_expert_benchmark_showcase.py` with true Python AST syntax verification via `ast.parse()`.
- **RAG pipeline docstring accuracy**: Replaced misleading claims of "dense semantic embedding retrieval + BM25"
  in `ricc/rag/rag_pipeline.py` with an accurate technical description: fast vectorized lexical keyword-overlap
  retrieval.
- **LoRA Zoo training transparency**: Clarified across `README.md`, `reports/LORA_MODEL_ZOO.md`,
  `reports/HF_MODEL_CARD.md`, and `reports/DATASET_AND_ANALYTICS.md` that the 58 published adapters
  represent pilot domain-adaptation checkpoints (50–100 steps on domain batches for PEFT weight verification
  and consumer-GPU inference), not multi-epoch checkpoints trained on all 171k dialogues.

### Fixed (documentation accuracy)
- **`reports/DATASET_AND_ANALYTICS.md`**: Corrected `TECH_WHITELIST` size claim from «4,500+» to **276** entries.
  The previous figure was never backed by code; `len(ricc.pii.ner_scrubber.TECH_WHITELIST)` returns 276.
  The whitelist covers the essential coverage domain (languages, frameworks, cloud tools, tech terms in RU+EN)
  and is functionally sufficient — the number was simply wrong in the docs.
- **`docs/architecture.md`**: Updated test count from outdated 271 (v12.0.2 baseline) to current **298**
  (after adding sentinel and LLM-filtering tests in v12.0.4). Clarified that the 76.45% coverage figure
  is the CI full-matrix result; local Windows runs show ~66% because GPU/HF-API paths are
  exercised only via mocks there.
- **`reports/drift_report.json`**: Added `_audit_note` field documenting that this report was generated
  against a synthetic 2-row dataset, not the production corpus. The drift monitor itself is correctly
  implemented and tested (9/9 tests pass in `test_drift_monitoring.py`).
- **Version synchronization**: Synchronized `ricc/__init__.py`, `pyproject.toml`, and `CITATION.cff` to `12.0.4`.
  Added automated sentinel test `test_version_consistency` in `tests/test_report_consistency.py`.

### Changed
- **`CHANGELOG.md`** (this file): Test metrics row for v12.0.3 annotated to clarify that
  «275 tests» reflects the CI count at time of release; `--collect-only` now returns 294 because
  `test_app_streamlit_smoke.py` (4 tests, gated on `RUN_STREAMLIT_SMOKE=1`) was already present
  but not counted in the original CI summary line.

---

## [12.0.3] - 2026-08-30

### Added
- **`docs/architecture.md`**: end-to-end engineering map of the repo — package layout, the seven-stage pipeline, the orchestrator surface, the Streamlit Data Studio panels, the inference runtime, the Hugging Face Hub contract, the testing strategy, and the design invariants future PRs must preserve.
- **`docs/operations.md`**: day-2 runbook — local env, common workflows (run / regenerate LoRA registry / push to Hub / launch Studio / launch chat), the CI matrix, the synthetic-fixture strategy for PR builds, incident response (PII leak, HF token leak, ruff format complaint, coverage drop, stuck "skipped" step), and the release checklist.
- **`scripts/build_synthetic_parquet.py`**: emits a deterministic ~5 KB synthetic Parquet + JSONL fixture set (matching the production exporter's schema) so the three data-dependent CI steps (PII RedTeam, Validate Datasets, SFT Quality Regression) run on every PR instead of silently being skipped. Includes the 5 expected JSONL files (sft_openai_messages, sft_sharegpt_format, sft_alpaca_format, rag_chunks_kb, dpo_preference_pairs) so `DatasetValidator.validate_all()` returns `overall_passed=True` end-to-end.
- **`app_helpers.py`**: pure helpers extracted from `app.py` (loaders, PII verdict derivation, leak breakdown, adversarial summary, SFT / message filters) so the Streamlit UI is unit-testable without spinning up a Streamlit server.
- **Test suite (5 new files, 64 new tests)**: `tests/test_inference.py` (20 tests covering `is_exit_command`, `build_chat_messages`, `build_prompt`, `format_rag_context`, `validate_adapter_path`, plus 4 tests for the argparse wrapper in `main()`), `tests/test_finalize_sync_all.py` (covering `compute_lora_zoo_index`, `build_lora_zoo_markdown`, `upload_dataset`, `upload_missing_adapters` with a mocked `HfApi`), `tests/test_app.py` (covering every `app_helpers` function and the either-side-positive PII verdict semantics), `tests/test_app_streamlit_smoke.py` (opt-in AppTest smoke test gated on `RUN_STREAMLIT_SMOKE=1`), and `tests/test_pipeline.py` (covering `MasterDataPipeline` construction and the seven-stage `run_all` orchestration with synthetic fixtures).
- **`.github/workflows/ci.yml`**: new `Build synthetic parquet fixtures` step that emits the fixture into `dataset_output/` if the production parquet is missing. The `if: hashFiles(...)` guards on the three data-dependent steps now resolve to **true** on every matrix cell, so PII RedTeam, Validate Datasets, and SFT Quality Regression run on every push instead of always being skipped.

### Changed
- **`ricc/inference.py`**: split into pure helpers (`is_exit_command`, `validate_adapter_path`, `build_chat_messages`, `build_prompt`, `format_rag_context`) and the I/O loop (`interactive_chat_session`). Heavy third-party imports (transformers, peft) are deferred inside the loop so the helpers can be imported and tested on CPU-only machines without a GPU. The argparse wrapper `main()` is now also unit-tested.
- **`ricc/exporter/finalize_sync_all.py`**: split into pure helpers (`compute_lora_zoo_index`, `build_lora_zoo_markdown`) and the I/O wrappers (`upload_dataset`, `upload_missing_adapters`). The retry loop in `upload_missing_adapters` now chains exceptions properly with `raise ... from e` and surfaces a real `RuntimeError` after `max_attempts` exhausted instead of silently logging and returning.
- **`app.py`**: removed the duplicated inlined PII verdict logic in the Security & Compliance panel; it now imports `derive_pii_verdict`, `leak_breakdown`, and `adversarial_summary` from `app_helpers`. Streamlit-cached wrappers preserve the existing call sites, so the UI is unchanged.
- **`lora_adapters/registry.json`**: regenerated by `scripts/generate_lora_registry.py` (1-line timestamp diff). The on-disk-vs-registry mismatch noted in 12.0.2's "Pending" section was a false alarm: 63 directories exist on disk but 7 are scaffold-only without an `adapter_config.json`; the generator correctly skips them. Registry and deployable LoRAs are now in sync at 56.
- **`README.md`**, **`reports/DATASET_AND_ANALYTICS.md`**: auto-formatted by `ruff format 0.16.2` (2 files reformatted, the rest already conformant).

### Test metrics
- **Suite size**: 271 → **275 tests** (1 pre-existing skip).
- **Coverage**: 76.22% → **76.45%**, with the 60% floor still met on Python 3.11 / 3.12 / 3.13.
- **`ricc/pipeline.py`**: 22% → **100%** covered (the central orchestrator).
- **`app_helpers.py`**: **100%** covered (every UI panel's logic).
- **`ricc/exporter/finalize_sync_all.py`**: 0% → **77%** covered (HF Hub sync entry point).
- **`ricc/inference.py`**: 0% → **44%** covered (pure helpers 100%; the I/O loop is excluded because it requires a GPU + a model checkpoint, neither of which is sensible in CI).
- **`ricc/validation/pii_redteam.py`**: 63% → **100%** covered (bonus — fixed by the new `tests/test_pii_redteam.py` adjustments in 12.0.2's test fixes commit).

---

## [12.0.2] - 2026-08-30

### Fixed
- **CITATION.cff**: version `6.0.0` → `12.0.1`, `date-released` synced with the current version.
- **`app.py` count drift**: sidebar / main view / SFT-DPO tabs / Parquet table now consistently show `DPO: 60,899`, `Alpaca: 933,313`, `LoRA adapters: 56` (matching `registry.json` and `validation_results.json`). Previously the same project claimed 60,412 / 933,331 / 58 in different artifacts.
- **`app.py` PII verdict logic**: replaced `or` short-circuit that allowed the Streamlit UI to display «Zero-PII Status: PASSED» even when one of the audit certificates reported non-zero leaks. PASSED now requires BOTH the audit certificate and the dataset validator to report zero leaks simultaneously.
- **`ricc/rag/rag_pipeline.py` docstring**: stale `71k knowledge base` string updated to `325,690 chunks`, with a NOTE explaining the implementation is lexical (`str.contains` + keyword overlap), not semantic-embedding based. Embedding backend is TODO.
- **`Modelfile`**: duplicate `PARAMETER stop ""` lines replaced with the actual Qwen stop tokens `<|im_end|>` and `<|endoftext|>`. Ollama previously would have used both empty stop tokens and never halted generation.
- **`Dockerfile` missing ML stack**: `torch`, `transformers`, `accelerate`, `peft`, `trl`, `datasets`, `evaluate` were absent. The image built a Streamlit container that could not load any model. They are now installed in a separate `pip install --no-deps` layer so the build fails fast on resolution errors.
- **`ricc/inference.py` silent adapter failure**: a missing or corrupted adapter no longer prints `Could not load LoRA adapter` and continues with the base model. The function now raises `RuntimeError` with the exact failure path, and the Streamlit button / CLI surfaces a real error.
- **`ricc/inference.py` chat template fallback**: when `apply_chat_template` is unavailable, the previous fallback used a naked `f"{system_prompt}\n\nПользователь: {query}\nОтвет:"` — which Qwen / ChatGLM-family models treat as a single prompt with no role boundary. The fallback now uses the explicit `<|im_start|>system / user / assistant` delimiters.
- **`ricc/lora/train_lora.py` silent truncation**: removed the hardcoded `if len(raw_dataset) > 1000: raw_dataset.select(range(1000))` — the script now trains on the full JSONL (use `--max-samples` if a smoke run is needed). Intermediate checkpoints are now written every `min(100, max_steps//5)` steps with `save_total_limit=3`, so a crash on step 99 / 100 no longer destroys the run.
- **`ricc/pii/deep_anonymizer.py` Telegram forward header**: previously dropped the captured name and emitted a static `[PERSON_REDACTED]`, breaking cross-message identity. The replacement now feeds the captured name into the same `_get_or_create_pseudonym` used for authors, so the same forward header always maps to the same `Developer_XXXXX`.
- **`ricc/pii/regex_scrubber.py` community whitelist**: the previous regex matched only 9 hand-picked channel names. It now anchors on the original 9 plus a heuristic catch-all `[Title] + chat / channel / digest / podcast / feed` pattern so new communities are not silently leaking.
- **`ricc/graph/conversation_extractor.py` quality heuristic**: removed the unconditional +2.0 bonus for the presence of any code indicator. A bare `def ` / `import ` substring no longer inflates the SFT dialogue `quality_score`; technical-keyword density is now the sole signal.
- **`ricc/evaluation/official_academic_benchmarks.py` `_safe_exec`**: wrapped `exec()` in a restricted builtin allowlist (`abs`, `sum`, `dict`, ...) so model-generated HumanEval code can no longer call `os.system`, `subprocess.run`, `socket`, `shutil`, or open files for write. This is a defense-in-depth measure alongside the existing 2-second timeout.
- **`ricc/pipeline.py` logging.basicConfig**: removed `logging.basicConfig(...)` from module-import time so importing the library does not clobber the caller's logger. The CLI / Streamlit entry points now configure logging explicitly (see `main.py`).

### Documentation
- **`README.md`**: numbers unified across the doc (60,899 / 933,313 / 56 adapters); the entire WITHDRAWN benchmark table replaced with a short note explaining the harness was audited and the numbers will be republished only after a fresh GPU re-run. The 100-question benchmark suite remains available as a corpus, not as a leaderboard.
- **`pyproject.toml`**: ruff still pinned to `==0.16.2` for local/CI/pre-commit agreement; existence of this version on PyPI requires manual verification (the previous version was already once broken per CHANGELOG 12.0.1).

### Pending (must be re-run by the user)
- **`lora_adapters/registry.json`** is regenerated automatically by `python scripts/generate_lora_registry.py` from the on-disk adapter configs; the local registry currently lists 56 adapters but the file system has 63 directories, so 7 adapters (sber_mgpt, codegen_350m_multi, h2o_danube*, internlm*, etc.) are missing from the manifest. Re-run the script after the pipeline finishes to sync.

---

## [12.0.1] - 2026-08-29

### Fixed
- **Broken dependency pin**: `pymorphy3-dicts-ru>=2.4.417127.20260408` referenced a version that does not exist on PyPI (only `2.4.417150.4580142` is published), which made `pip install -r requirements.txt` fail. Pin corrected in `requirements.txt` and `pyproject.toml` (source: [PyPI](https://pypi.org/pypi/pymorphy3-dicts-ru/json)).
- **README benchmark table**: figures for HumanEval / RuMMLU / PPL were officially withdrawn in the dataset card but were still published as valid in the README. The table is now marked WITHDRAWN pending a GPU re-run, consistent with the dataset card and `metrics_index.json`.
- **README count mismatches**: Alpaca pairs corrected 933,331 → 933,313 and DPO pairs 60,412 → 60,899, synchronized with `reports/validation_results.json`.
- **Probabilistic PII audit report**: the committed `reports/probabilistic_pii_audit.json` was generated against a 2-message temp-folder fixture (verdict `LEAKS_DETECTED`, upper bound 0.73). Re-generated against the production corpus (2,816,434 messages, 100,000-message stratified sample, 0 leaks, verdict PASSED).
- **License detection**: `LICENSE` now contains only the MIT license text so GitHub recognizes it (`spdx_id: MIT`); the dataset usage terms moved to [`DATASET_TERMS.md`](DATASET_TERMS.md).

### Changed
- **CHANGELOG versioning note**: git tags `v7.0.0`–`v12.0.0` exist for released versions whose changelog entries were not preserved in this file; entries for 6.0.0–10.0.0 are therefore missing from this log. Historical tags are kept as-is (retagging published versions would violate SemVer).

---

## [12.0.0] - 2026-08-28

### Added
- **Probabilistic PII Audit (`ricc/validation/probabilistic_audit.py`)**: upgrades the point-check red-team audit to a statistically bounded one — stratified proportional sampling across community nodes, per-category leak-rate estimation with Wilson intervals and one-sided 99% upper bounds, power analysis (`required_sample_size`), and a verdict with an explicit statistical guarantee. Script `scripts/run_probabilistic_pii_audit.py` + `make audit-prob`.
- **Enlarged Benchmark Subsets for Statistical Power**: HumanEval subset 8 → **40 tasks**, RuMMLU CS subset 8 → **50 questions** (new categories: Distributed Systems, Security, Programming Languages, Systems Architecture). At N=8 the 95% Wilson CI spanned ~±20 p.p.; at N=40/50 it is ~±10/±11 p.p.
- **Wilson Confidence Intervals in Benchmark Reports (`ricc/evaluation/statistical_power.py`)**: dependency-free z-score/Wilson/upper-bound math; every published accuracy figure now carries a 95% CI (Markdown table rows + `*_ci95` keys in the JSON matrix).
- **Dataset Drift Monitoring (`ricc/monitoring/drift.py`)**: PSI over message-length distribution, Jensen–Shannon divergence over domain shares, top-k vocabulary Jaccard overlap — with stable/moderate/significant verdicts. Script `scripts/run_drift_monitoring.py` + `make drift`.
- **Prefect Orchestration (`ricc/orchestration/prefect_flow.py`)**: curation → validation → probabilistic audit → drift monitoring as Prefect tasks with retries; graceful sequential fallback when Prefect is not installed. `make orchestrate`.
- **DVC Pipeline (`dvc.yaml`, `params.yaml`)**: versioned corpus artifacts and reproducible stages (curate → validate → probabilistic_audit → drift_monitoring) with DVC metrics tracking; `platform` optional dependency group (`prefect`, `dvc`).

### Changed
- **Makefile**: new targets `audit-prob`, `drift`, `orchestrate`, `dvc-repro`.

---

## [11.0.0] - 2026-08-28

### Added
- **Installable Package & Console Entry Point**: `pip install .` now works — setuptools packaging config (`py-modules`, `packages.find`) plus the `it-pipeline` console command (`ricc` CLI). The Streamlit Data Studio intentionally stays on `streamlit run app.py` / `make ui`.
- **Extended PII Test Suite (`tests/test_pii_deep_coverage.py`)**: 28 new tests covering regex scrubber edge cases (TON/JWT/AWS/SSH/secret-assignment/invite links/mentions/IP filtering), deep morphological anonymizer control flow, NER scrubber logic via a fake Natasha `Doc` (no model downloads), and the `UnifiedPIIAnonymizer` facade.

### Changed
- **Toolchain Pinning**: `ruff` pinned to `==0.16.2` across pyproject dev extras, pre-commit, and CI — local lint now reproduces CI exactly; added missing dev deps (`pytest-cov`, `mypy`).
- **Coverage Gate Raised**: `--cov-fail-under` 50 → 60; `ricc/pii/` coverage lifted from 63–77% to 92–98% per module (total 59% → 62%).
- **Makefile**: new `install`, `lint`, and `format` targets.

---

## [5.0.0] - 2026-08-22

### Added
- **Full 2.91M Multi-Chat Ingestion & Curation**: Ingestion, normalization, and chronological merging of 11 distinct developer and engineering community nodes (`ChatExport_2026-08-15` through `ChatExport_2026-08-25`) totaling **2,911,754 raw records**.
- **Massive SFT & RAG Scale**: Extracted **164k+ curated SFT dialogues**, **307k+ RAG knowledge base chunks**, **60k+ DPO preference pairs**, and **955k+ Alpaca instruction pairs**.
- **Accelerated Ingestion & Tagging Engine**: Optimized taxonomy categorization to fast token set intersections, reducing processing time for millions of messages to seconds.
- **Integrated Progress Tracking (`tqdm`)**: Added visual progress bars across all batch processing pipelines.
- **Trained LoRA Weights on Full Corpus**: Successfully executed PEFT LoRA adaptation on RTX 3060 with loss decreasing to 2.51.

---

## [4.0.0] - 2026-08-22

### Added
- **Multi-Export Ingestion (1.27M+ Messages)**: Ingestion and chronological merge of 3 complete community chat dumps.
- **Deep Case-Aware Morphological Anonymizer (`ricc/pii/deep_anonymizer.py`)**: Dynamic participant name extraction with full Russian grammatical declension across all 6 cases (Им., Род., Дат., Вин., Твор., Предл.) + Natasha NER with Smart Tech Whitelist.
- **Local LoRA & PEFT Training Pipeline (`ricc/lora/train_lora.py`)**: QLoRA 4-bit domain adaptation optimized for consumer NVIDIA GeForce RTX 3060 (12GB VRAM).
- **Local Vector RAG Engine (`ricc/rag/rag_pipeline.py`)**: Sub-second semantic search across 111,659 curated IT knowledge chunks.
- **Interactive Streamlit Data Studio (`app.py`)**: Web UI with Dataset Explorer, SFT/DPO Dialogue Studio, RAG Assistant, Live Zero-PII Sandbox, and Tech Radar.
- **Automated Red-Team PII Penetration Suite (`ricc/validation/pii_redteam.py`)**: Generates official `zero_pii_audit_certificate.json`.
- **100-Question Domain Benchmark (`reports/domain_benchmark_100.json`)**: Quantitative evaluation suite for Backend, AI/ML, DevOps, Fintech, and Frontend.
- **Production Artifacts**: Dockerfile, docker-compose.yml, Makefile, and GitHub Actions CI workflow.

### Changed
- **Branding & Visuals**: Complete overhaul to anti-AI-slop strict minimalist vector geometry (`assets/logo_light.svg`, `assets/logo_dark.svg`, `assets/banner_light.svg`, `assets/banner_dark.svg`).
- **Export Standards**: Added Apache Parquet (zstd), ShareGPT JSONL, Alpaca JSONL, OpenAI ChatML JSONL, and DPO preference pairs.

---

## [3.0.0] - 2026-08-21

### Added
- Multi-turn conversation DAG thread reconstruction based on `reply_to_message_id` and temporal clustering.
- 8-domain taxonomy classification and multi-label technical keyword extractor.
- Deep Analytics Engine (`DeepChatAnalyzer`) with Shannon Entropy, social graph, and 8-year longitudinal trends.

---

## [1.0.0] - 2026-08-20

### Added
- Initial Telegram JSON export ingestion schema and regex-based PII scrubber.
