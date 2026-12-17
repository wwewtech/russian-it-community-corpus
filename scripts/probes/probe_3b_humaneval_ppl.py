"""Zero-shot HumanEval + held-out PPL probe for a 3B base model (no adapter).

Completes the 3B scale-axis evidence beyond RuMMLU: measures the untuned
base on the two axes the RuMMLU probe did not cover. Uses the suite's own
scoring/execution helpers and the benchmark's own PPL recipe
(scripts/run_lora_benchmark.py: last 100 holdout dialogues, max_seq 512).

Usage: python scripts/probes/probe_3b_humaneval_ppl.py <hf_model_id> <slug>
Requires RICC_HF_WSL_DOCKER=Ubuntu (or a local docker daemon) for HumanEval.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS
from ricc.evaluation.official_academic_benchmarks import execute_humaneval_code
from ricc.evaluation.statistical_power import wilson_interval
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion, load_tokenizer_and_base_model

MODEL = sys.argv[1]
SLUG = sys.argv[2]
DATASET = Path("dataset_output/jsonl/sft_openai_messages.jsonl")

print(f"[{SLUG}] loading {MODEL} ...", flush=True)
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


# --- HumanEval base-only, container isolation ---
he_records: list[dict[str, Any]] = []
correct = 0
executed = 0
not_run = 0
t0 = time.time()
for i, task in enumerate(HUMANEVAL_TASKS, 1):
    code = _gen(task["prompt"], 150)
    ok: bool | None
    try:
        ok = execute_humaneval_code(code, task, isolation_mode="container")
    except Exception:  # ContainerUnavailableError or other infra failure
        ok = None
        not_run += 1
    if ok is not None:
        executed += 1
        correct += int(ok)
    he_records.append(
        {
            "benchmark": "HumanEval",
            "task_id": task["task_id"],
            "entry_point": task["entry_point"],
            "variant": "base",
            "prompt": task["prompt"],
            "raw_output": code,
            "outcome": "not_run" if ok is None else ("passed" if ok else "failed"),
            "passed": ok,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    if i % 10 == 0:
        print(
            f"[{SLUG}] HumanEval {i}/{len(HUMANEVAL_TASKS)} correct={correct} executed={executed} not_run={not_run}",
            flush=True,
        )
he_elapsed = round(time.time() - t0, 1)
he_ci = wilson_interval(correct, executed, 0.95) if executed else (0.0, 1.0)
he_pct = round(correct / executed * 100.0, 1) if executed else 0.0
print(f"[{SLUG}] HumanEval {correct}/{executed} = {he_pct}% not_run={not_run} elapsed={he_elapsed}s", flush=True)

# --- Held-out PPL (same recipe as reports/benchmark_smollm2_*.json) ---
rows: list[dict[str, Any]] = []
tail = 1000
with DATASET.open(encoding="utf-8") as fh:
    ring: list[dict[str, Any]] = []
    for line in fh:
        if line.strip():
            ring.append(json.loads(line))
            if len(ring) > tail:
                ring.pop(0)
for row in ring[:100]:
    parts = [m.get("content", "") for m in row.get("messages", [])]
    text = " ".join(p for p in parts if p)
    if text.strip():
        rows.append({"text": text})

device = next(model.parameters()).device
total_nll = 0.0
total_tokens = 0
used = 0
with torch.no_grad():
    for row in rows:
        enc = tok(row["text"], max_length=512, truncation=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        if ids.shape[1] < 2:
            continue
        out = model(input_ids=ids, labels=ids)
        total_nll += float(out.loss) * (ids.shape[1] - 1)
        total_tokens += ids.shape[1] - 1
        used += 1
ppl = round(math.exp(total_nll / total_tokens), 4) if total_tokens else None
print(f"[{SLUG}] PPL ({used} dialogues, {total_tokens} tokens) = {ppl}", flush=True)

raw_he = Path(f"reports/humaneval_probe_{SLUG}_2026-12-16.jsonl")
raw_he.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in he_records) + "\n", encoding="utf-8")

report = {
    "benchmark": "HumanEval (40 tasks, container isolation via WSL docker) + held-out full-sequence PPL",
    "model": MODEL,
    "base_revision": base_revision,
    "slug": SLUG,
    "role": "base-model probe before a canonical run",
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "humaneval": {
        "pass_at_1_pct": he_pct,
        "correct": correct,
        "executed": executed,
        "not_run": not_run,
        "wilson95_pct": [round(he_ci[0] * 100, 1), round(he_ci[1] * 100, 1)],
        "elapsed_sec": he_elapsed,
        "raw_outputs": str(raw_he),
    },
    "ppl": {"perplexity": ppl, "dialogues": used, "tokens": total_tokens, "holdout_tail": tail, "max_seq_length": 512},
    "note": (
        "Suite-identical HumanEval prompt/system prompt and container execution; PPL recipe matches "
        "scripts/run_lora_benchmark.py (last 100 reserved-tail dialogues, full-sequence, max 512 tokens)."
    ),
}
out = Path(f"reports/humaneval_probe_{SLUG}_2026-12-16.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("wrote", out, flush=True)
