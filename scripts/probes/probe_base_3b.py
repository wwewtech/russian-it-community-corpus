"""Zero-shot RuMMLU CS probe for a base model (no adapter).

Cheap scale-axis evidence before committing to a ~25 h canonical 3B run:
records raw answers, strict+symmetric parse results, Wilson CI.
Usage: python scripts/probes/probe_base_3b.py <hf_model_id> <slug>
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer

from ricc.evaluation.academic_benchmark_data import RUMMLU_CS_QUESTIONS
from ricc.evaluation.official_academic_benchmarks import parse_mc_answer
from ricc.evaluation.statistical_power import wilson_interval
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion

MODEL = sys.argv[1]
SLUG = sys.argv[2]

print(f"[{SLUG}] loading {MODEL} ...", flush=True)
# `transformers` stubs differ between the local Python and the CI Python, so a
# `# type: ignore` here is "needed" on one and "unused" on the other. Casting
# the classes to Any keeps `mypy --strict` clean in both environments.
tok: Any = cast(Any, AutoTokenizer).from_pretrained(MODEL)
model: Any = cast(Any, AutoModelForCausalLM).from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
model.eval()
# Record the exact snapshot revision this probe ran against (Hub head may move).
base_revision = getattr(model.config, "_commit_hash", None) or try_to_load_from_cache(MODEL, "config.json")
if isinstance(base_revision, str) and "/snapshots/" in base_revision.replace("\\", "/"):
    base_revision = Path(base_revision).parent.name
print(f"[{SLUG}] base_revision={base_revision}", flush=True)

records: list[dict[str, Any]] = []
pred: Counter[str] = Counter()
correct = 0
t0 = time.time()
for i, q in enumerate(RUMMLU_CS_QUESTIONS, 1):
    prompt_q = (
        f"Вопрос: {q['question']}\nВарианты ответа:\n"
        + "\n".join(q["options"])
        + "\nУкажи только одну букву правильного ответа (A, B, C или D):"
    )
    text, _e, _t = generate_chat_completion(
        model,
        tok,
        [
            {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
            {"role": "user", "content": prompt_q},
        ],
        max_new_tokens=10,
        temperature=0.2,
        do_sample=False,
    )
    parsed = parse_mc_answer(text)
    ok = parsed == q["answer"]
    correct += int(ok)
    pred[str(parsed)] += 1
    records.append(
        {
            "benchmark": "RuMMLU_CS",
            "question": q["question"],
            "variant": "base",
            "prompt": prompt_q,
            "raw_output": text,
            "parsed_answer": parsed,
            "expected_answer": q["answer"],
            "passed": ok,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    if i % 10 == 0:
        print(f"[{SLUG}] {i}/50 correct={correct}", flush=True)

n = len(RUMMLU_CS_QUESTIONS)
ci = wilson_interval(correct, n, 0.95)
raw_path = Path(f"reports/rummlu_probe_{SLUG}_2026-12-16.jsonl")
raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
report = {
    "benchmark": "RuMMLU_CS (50 questions, suite-identical prompts/system prompt)",
    "model": MODEL,
    "base_revision": base_revision,
    "slug": SLUG,
    "role": "base-model probe before a canonical run",
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "elapsed_sec": round(time.time() - t0, 1),
    "correct": correct,
    "n_questions": n,
    "accuracy_pct": round(correct / n * 100.0, 1),
    "wilson95_pct": [round(ci[0] * 100, 1), round(ci[1] * 100, 1)],
    "predicted_distribution": {str(k): v for k, v in sorted(pred.items(), key=lambda kv: str(kv[0]))},
    "raw_outputs": str(raw_path),
}
out = Path(f"reports/rummlu_probe_{SLUG}_2026-12-16.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(
    f"[{SLUG}] {correct}/50 = {report['accuracy_pct']}% CI {report['wilson95_pct']} pred={report['predicted_distribution']}",
    flush=True,
)
print("wrote", out, flush=True)
