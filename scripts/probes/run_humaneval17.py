"""HumanEval leg via WSL-docker container isolation (suite-identical path)."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS
from ricc.evaluation.official_academic_benchmarks import _evaluate_humaneval_suite
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion, load_evaluation_models
from ricc.rag.rag_pipeline import LocalRAGPipeline
from ricc.settings import settings

print(f"humaneval tasks: {len(HUMANEVAL_TASKS)}", flush=True)
manifest = json.loads(Path("reports/split_manifest.json").read_text(encoding="utf-8"))
holdout_ids = {int(t) for t in manifest["holdout_thread_ids"]}
rag_kb = LocalRAGPipeline(
    settings.PARQUET_OUTPUT_DIR / "rag_knowledge_base.parquet",
    exclude_thread_ids=holdout_ids or None,
)
tokenizer, _base, lora_model, provenance = load_evaluation_models(
    "HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2_1.7b_instruct", root=settings.BASE_DIR
)
print(f"provenance: {provenance}", flush=True)


def _gen(prompt_str: str, max_tokens: int) -> str:
    text, _e, _t = generate_chat_completion(
        lora_model,
        tokenizer,
        [
            {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
            {"role": "user", "content": prompt_str},
        ],
        max_new_tokens=max_tokens,
        temperature=0.2,
        do_sample=False,
    )
    return text


def _base_gen(prompt_str: str, max_tokens: int) -> str:
    with lora_model.disable_adapter():
        return _gen(prompt_str, max_tokens)


records: list[dict[str, Any]] = []
t0 = time.time()
pass_at_1, ci, significance, task_records = _evaluate_humaneval_suite(
    _base_gen, _gen, rag_kb, "container", records.append
)
elapsed = round(time.time() - t0, 1)
print(f"elapsed: {elapsed}s", flush=True)
for variant in ("base", "rag", "lora", "hybrid"):
    lo, hi = ci[variant]
    print(f"{variant}: pass@1={pass_at_1[variant]}% (Wilson95 {lo * 100:.1f}-{hi * 100:.1f}%)", flush=True)
not_run = [r for r in task_records if r.get("outcome") == "not_run"]
print(f"task_records: {len(task_records)}, not_run among them: {len(not_run)}", flush=True)

report = {
    "benchmark": "HumanEval (suite-identical scoring, container isolation via WSL docker)",
    "adapter": "smollm2_1.7b_instruct",
    "adapter_provenance": provenance,
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "elapsed_sec": elapsed,
    "pass_at_1_pct": pass_at_1,
    "wilson95": {k: [round(v[0] * 100, 1), round(v[1] * 100, 1)] for k, v in ci.items()},
    "significance": significance,
    "n_tasks": len(HUMANEVAL_TASKS),
    "not_run_records": len(not_run),
}
out = Path("reports/humaneval_17b_2026-12-16.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {out}", flush=True)
