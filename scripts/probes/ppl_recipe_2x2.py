"""2x2 experiment: PPL recipe x raw/stripped text for base vs 1.7B adapter.

The committed model card claims the 1.7B drop adapter "improves
placeholder-stripped holdout PPL (6.97 -> 6.73)". That figure came from a
probe that joined message contents with newlines. The benchmark report
(5.8058 -> 6.804) uses the chat-template render. This script computes all
four cells so the claim can be judged on identical-recipe comparisons only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ricc.ml_runtime import load_evaluation_models, render_chat_prompt
from ricc.settings import settings

DATASET = Path("dataset_output/jsonl/sft_openai_messages.jsonl")
PLACEHOLDER = "[PERSON_REDACTED]"


def holdout() -> list[list[dict[str, str]]]:
    ring: list[dict[str, Any]] = []
    with DATASET.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ring.append(json.loads(line))
                if len(ring) > 1000:
                    ring.pop(0)
    return [row.get("messages", []) for row in ring[:100] if row.get("messages")]


def strip(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": m.get("role", ""), "content": str(m.get("content", "")).replace(PLACEHOLDER, "")} for m in messages
    ]


def render_chat(tok: Any, messages: list[dict[str, str]]) -> str:
    return str(render_chat_prompt(tok, messages, add_generation_prompt=False))


def render_legacy(messages: list[dict[str, str]]) -> str:
    # What the original logs/probe_ppl_stripped.py did.
    parts = [m.get("content", "") for m in messages if m.get("content")]
    return "\n".join(parts)


def ppl(model: Any, tok: Any, texts: list[str]) -> dict[str, Any]:
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tok = 0
    used = 0
    with torch.no_grad():
        for text in texts:
            if not text.strip():
                continue
            enc = tok(text, max_length=512, truncation=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, labels=ids)
            total_nll += float(out.loss) * (ids.shape[1] - 1)
            total_tok += ids.shape[1] - 1
            used += 1
    mean = total_nll / total_tok
    return {
        "perplexity": round(math.exp(mean), 4),
        "mean_nll": round(mean, 4),
        "dialogues": used,
        "tokens": total_tok,
    }


dialogues = holdout()
tok, _base, lora_model, provenance = load_evaluation_models(
    "HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2_1.7b_instruct", root=settings.BASE_DIR
)

variants = {
    "chat_raw": [render_chat(tok, m) for m in dialogues],
    "chat_stripped": [render_chat(tok, strip(m)) for m in dialogues],
    "legacy_raw": [render_legacy(m) for m in dialogues],
    "legacy_stripped": [render_legacy(strip(m)) for m in dialogues],
}

results: dict[str, Any] = {}
for name, texts in variants.items():
    with lora_model.disable_adapter():
        base = ppl(lora_model, tok, texts)
    lora = ppl(lora_model, tok, texts)
    results[name] = {"base": base, "lora": lora}
    print(f"{name}: base={base['perplexity']} lora={lora['perplexity']}", flush=True)

report = {
    "benchmark": "2x2 PPL recipe x placeholder-stripping (base vs published 1.7B adapter)",
    "adapter": "smollm2_1.7b_instruct",
    "base_model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "adapter_provenance": provenance,
    "holdout_tail": 1000,
    "dialogues": len(dialogues),
    "results": results,
    "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "generated_by": "scripts/probes/ppl_recipe_2x2.py",
}
out = Path("reports/ppl_recipe_2x2_2026-12-17.json")
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print("wrote", out, flush=True)
