# Reproduction probes

These scripts produced the committed base-model and adapter probes under
`reports/`. They are tracked so every number in `reports/eval_matrix_2026-12-16.json`
can be re-measured from the repository instead of only read.

They need a GPU (or CPU for the smaller models), the local corpus artifacts in
`dataset_output/`, and for HumanEval a Docker daemon (on Windows, set
`RICC_HF_WSL_DOCKER=Ubuntu` for the WSL Docker path).

| Script | Produces | Command |
|---|---|---|
| `probe_base_3b.py` | RuMMLU CS probes `reports/rummlu_probe_<slug>_2026-12-16.{json,jsonl}` | `python scripts/probes/probe_base_3b.py <hf_model_id> <slug>` |
| `probe_3b_humaneval_ppl.py` | HumanEval + PPL probes `reports/humaneval_probe_<slug>_2026-12-16.{json,jsonl}` | `python scripts/probes/probe_3b_humaneval_ppl.py <hf_model_id> <slug>` |
| `probe_3b_humaneval_cap.py` | fair-cap follow-ups `reports/humaneval_probe_<slug>_cap512_2026-12-16.{json,jsonl}` | `python scripts/probes/probe_3b_humaneval_cap.py <hf_model_id> <slug> 512` |
| `probe_135m_lora_humaneval_cap.py` | 135M fair-cap control `reports/humaneval_135m_lora_cap512_2026-12-16.{json,jsonl}` | `python scripts/probes/probe_135m_lora_humaneval_cap.py 512` |
| `probe_17b_lora_humaneval_cap.py` | 1.7B fair-cap control `reports/humaneval_17b_lora_cap512_2026-12-16.{json,jsonl}` | `python scripts/probes/probe_17b_lora_humaneval_cap.py 512` |
| `run_humaneval17.py` | suite-identical 1.7B HumanEval `reports/humaneval_17b_2026-12-16.json` | `python scripts/probes/run_humaneval17.py` |
| `run_rummlu_any.py` | RuMMLU for an adapter (fixed root + symmetric parser) | `python scripts/probes/run_rummlu_any.py <base_model> <slug> <root> <out_json> <label>` |
| `recompute_ppl_bpb.py` | PPL with the benchmark chat-template recipe + bits-per-byte | `python scripts/probes/recompute_ppl_bpb.py <hf_model_id> <slug>` |
| `probe_ppl_stripped.py` | raw vs placeholder-stripped PPL under the benchmark recipe (`reports/ppl_stripped_17b_2026-12-17.json`) | `python scripts/probes/probe_ppl_stripped.py` |
| `ppl_recipe_2x2.py` | 2×2 recipe × stripping lattice proving the stripped improvement is recipe-dependent (`reports/ppl_recipe_2x2_2026-12-17.json`) | `python scripts/probes/ppl_recipe_2x2.py` |
| `measure_placeholder_share.py` | reproduces the quoted 26.7% target-placeholder share (`reports/placeholder_share_2026-12-17.json`) | `python scripts/probes/measure_placeholder_share.py` |

Notes:

- The probes record the exact base-model revision in each report. RuMMLU probes
  save raw answers, so the scorer can be re-run without a GPU;
  `tests/test_eval_matrix.py` rescores the committed raw outputs.
- `recompute_ppl_bpb.py` writes its intermediate JSON under `logs/` (not tracked);
  the committed result is `reports/ppl_base_comparison_2026-12-16.json`.
- HumanEval here uses the suite's container executor; the historical 150-token
  cap that distorted verbose models is documented in
  `reports/humaneval_cap_comparison_2026-12-16.json`.
- `probe_ppl_stripped.py` / `ppl_recipe_2x2.py` exist because the earlier
  stripped-PPL improvement (6.97 -> 6.73) came from a newline-join probe, not
  from the benchmark chat-template recipe; under the benchmark recipe the
  adapter is worse on stripped text too (7.3251 -> 7.6905).
