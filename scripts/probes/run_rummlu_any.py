"""RuMMLU CS driver with fixed root threading. Usage:
python scripts/probes/run_rummlu_any.py <base_model> <slug> <root> <out_json> <label>
"""

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ricc.evaluation.official_academic_benchmarks import _evaluate_rummlu_suite
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT
from ricc.ml_runtime import generate_chat_completion, load_evaluation_models
from ricc.rag.rag_pipeline import LocalRAGPipeline
from ricc.settings import settings

base_model, slug, root_arg, out_arg, label = sys.argv[1:6]
root = Path(root_arg)

manifest = json.loads(Path("reports/split_manifest.json").read_text(encoding="utf-8"))
holdout_ids = {int(t) for t in manifest["holdout_thread_ids"]}
rag_kb = LocalRAGPipeline(
    settings.PARQUET_OUTPUT_DIR / "rag_knowledge_base.parquet",
    exclude_thread_ids=holdout_ids or None,
)
tokenizer, _base_model, lora_model, provenance = load_evaluation_models(base_model, slug, root=root)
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
acc, ci, significance = _evaluate_rummlu_suite(_base_gen, _gen, rag_kb, records.append)
elapsed = round(time.time() - t0, 1)
rec_path = Path("logs") / f"records_{label}.jsonl"
rec_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
for variant in ("base", "rag", "lora", "hybrid"):
    lo, hi = ci[variant]
    print(f"{variant}: {acc[variant]}% (Wilson95 {lo * 100:.1f}-{hi * 100:.1f}%)", flush=True)

report = {
    "benchmark": "RuMMLU_CS (50 questions, suite-identical scoring)",
    "adapter": label,
    "adapter_provenance": provenance,
    "root": str(root),
    "generated_at_utc": datetime.now(UTC).isoformat(),
    "elapsed_sec": elapsed,
    "accuracy_pct": acc,
    "wilson95": {k: [round(v[0] * 100, 1), round(v[1] * 100, 1)] for k, v in ci.items()},
    "significance": significance,
    "n_questions": 50,
    "note": "Measured via the registry-pinned suite loader with the staging root threaded into local adapter loading.",
}
Path(out_arg).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out_arg, flush=True)
