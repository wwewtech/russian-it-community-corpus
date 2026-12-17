"""HumanEval at cap 512 for the published smollm2_135m_instruct base + adapter.

Completes the fair-cap coverage: 135M's 0/40 at cap 150 was never re-measured
at 512 (3B bases and the 1.7B adapter were). 135M is tiny; this runs fast.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS
from ricc.evaluation.official_academic_benchmarks import execute_humaneval_code
from ricc.evaluation.statistical_power import wilson_interval
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion, load_evaluation_models
from ricc.settings import settings

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 512

tokenizer, _base, lora_model, provenance = load_evaluation_models(
    "HuggingFaceTB/SmolLM2-135M-Instruct", "smollm2_135m_instruct", root=settings.BASE_DIR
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
counts = {"base": 0, "lora": 0}
executed = {"base": 0, "lora": 0}
not_run = {"base": 0, "lora": 0}
t0 = time.time()
for i, task in enumerate(HUMANEVAL_TASKS, 1):
    for variant, gen_fn in (("base", _base_gen), ("lora", _gen)):
        code = gen_fn(task["prompt"], CAP)
        ok: bool | None
        try:
            ok = execute_humaneval_code(code, task, isolation_mode="container")
        except Exception:
            ok = None
            not_run[variant] += 1
        if ok is not None:
            executed[variant] += 1
            counts[variant] += int(ok)
        records.append(
            {
                "benchmark": "HumanEval",
                "task_id": task["task_id"],
                "entry_point": task["entry_point"],
                "variant": variant,
                "prompt": task["prompt"],
                "raw_output": code,
                "outcome": "not_run" if ok is None else ("passed" if ok else "failed"),
                "passed": ok,
                "token_cap": CAP,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
    if i % 10 == 0:
        print(f"{i}/40 counts={counts} executed={executed} not_run={not_run}", flush=True)

elapsed = round(time.time() - t0, 1)
pct = {v: round(counts[v] / executed[v] * 100.0, 1) if executed[v] else 0.0 for v in counts}
ci = {v: wilson_interval(counts[v], executed[v], 0.95) if executed[v] else (0.0, 1.0) for v in counts}
raw_path = Path(f"reports/humaneval_135m_lora_cap{CAP}_2026-12-16.jsonl")
raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

report = {
    "benchmark": f"HumanEval 40 tasks, container isolation, max_new_tokens={CAP}",
    "adapter": "smollm2_135m_instruct",
    "adapter_provenance": provenance,
    "token_cap": CAP,
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "elapsed_sec": elapsed,
    "pass_at_1_pct": pct,
    "counts": counts,
    "executed": executed,
    "not_run": not_run,
    "wilson95_pct": {v: [round(ci[v][0] * 100, 1), round(ci[v][1] * 100, 1)] for v in counts},
    "n_tasks": len(HUMANEVAL_TASKS),
    "raw_outputs": str(raw_path),
    "note": (
        "Fair-cap re-measurement of the published 135M adapter. Suite run at cap 150 reported base 0/40 and lora 0/40."
    ),
}
out = Path(f"reports/humaneval_135m_lora_cap{CAP}_2026-12-16.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"cap={CAP}: pass@1={pct} counts={counts} not_run={not_run} elapsed={elapsed}s", flush=True)
print("wrote", out, flush=True)
