"""HumanEval for a 3B base at a larger generation cap (diagnose 150-token bias).

The suite calls gen(prompt, 150). Verbose bases often explain in Russian
before emitting code, so 150 tokens may cut the function off. This re-runs
the identical 40 tasks / prompt / container executor with max_new_tokens=512
and reports pass@1 + explicit truncation diagnostics.

Usage: python scripts/probes/probe_3b_humaneval_cap.py <model_id> <slug> [cap]
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS
from ricc.evaluation.official_academic_benchmarks import execute_humaneval_code
from ricc.evaluation.statistical_power import wilson_interval
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion, load_tokenizer_and_base_model

MODEL = sys.argv[1]
SLUG = sys.argv[2]
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 512

print(f"[{SLUG}] loading {MODEL} (cap={CAP}) ...", flush=True)
tok, model = load_tokenizer_and_base_model(MODEL, disable_kv_cache=True)
model.eval()
base_revision = getattr(model.config, "_commit_hash", None)
print(f"[{SLUG}] base_revision={base_revision}", flush=True)


def _gen(prompt_str: str, max_tokens: int) -> str:
    text, _e, _t = generate_chat_completion(
        model,
        tok,
        [
            {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
            {"role": "user", "content": prompt_str},
        ],
        max_new_tokens=max_tokens,
        temperature=0.2,
        do_sample=False,
    )
    return text


records: list[dict[str, Any]] = []
correct = 0
executed = 0
not_run = 0
t0 = time.time()
for i, task in enumerate(HUMANEVAL_TASKS, 1):
    code = _gen(task["prompt"], CAP)
    ok: bool | None
    try:
        ok = execute_humaneval_code(code, task, isolation_mode="container")
    except Exception:
        ok = None
        not_run += 1
    if ok is not None:
        executed += 1
        correct += int(ok)
    records.append(
        {
            "benchmark": "HumanEval",
            "task_id": task["task_id"],
            "entry_point": task["entry_point"],
            "variant": "base",
            "prompt": task["prompt"],
            "raw_output": code,
            "outcome": "not_run" if ok is None else ("passed" if ok else "failed"),
            "passed": ok,
            "token_cap": CAP,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    if i % 10 == 0:
        print(f"[{SLUG}] {i}/40 correct={correct} executed={executed} not_run={not_run}", flush=True)

elapsed = round(time.time() - t0, 1)
ci = wilson_interval(correct, executed, 0.95) if executed else (0.0, 1.0)
pct = round(correct / executed * 100.0, 1) if executed else 0.0


# Diagnostics: is the output cut off mid-code, and does it contain a function?
def diag(rows: list[dict[str, Any]]) -> dict[str, Any]:
    with_def = [r for r in rows if "def " in (r.get("raw_output") or "")]
    no_return = [r for r in with_def if "return" not in r["raw_output"]]
    unbalanced = 0
    for r in rows:
        if r.get("outcome") == "failed":
            tail = (r.get("raw_output") or "")[-80:]
            if tail.count("(") > tail.count(")") or tail.count("[") > tail.count("]"):
                unbalanced += 1
    kinds = Counter(
        "code" if ("```python" in (r.get("raw_output") or "") or "def " in (r.get("raw_output") or "")) else "prose"
        for r in rows
    )
    return {
        "avg_chars": round(sum(len(r.get("raw_output") or "") for r in rows) / len(rows), 1),
        "with_def": len(with_def),
        "def_without_return": len(no_return),
        "failed_unbalanced_tail": unbalanced,
        "kinds": dict(kinds),
    }


raw_path = Path(f"reports/humaneval_probe_{SLUG}_cap{CAP}_2026-12-16.jsonl")
raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

report = {
    "benchmark": f"HumanEval 40 tasks, container isolation, max_new_tokens={CAP}",
    "model": MODEL,
    "base_revision": base_revision,
    "slug": SLUG,
    "token_cap": CAP,
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "pass_at_1_pct": pct,
    "correct": correct,
    "executed": executed,
    "not_run": not_run,
    "wilson95_pct": [round(ci[0] * 100, 1), round(ci[1] * 100, 1)],
    "elapsed_sec": elapsed,
    "raw_outputs": str(raw_path),
    "diagnostics": diag(records),
}
out = Path(f"reports/humaneval_probe_{SLUG}_cap{CAP}_2026-12-16.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"[{SLUG}] cap={CAP}: {correct}/{executed} = {pct}% | diagnostics={report['diagnostics']}", flush=True)
print("wrote", out, flush=True)
