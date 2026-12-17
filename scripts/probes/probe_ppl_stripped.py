"""Placeholder-stripped holdout PPL: base vs the published 1.7B adapter.

The benchmark PPL (reports/benchmark_smollm2_1.7b_instruct.json) scores raw
holdout text, ~26.7% of whose words are [PERSON_REDACTED]; a drop-trained
adapter cannot predict them and is penalised by construction. Stripping the
placeholder from BOTH sides makes the comparison about domain fit.

This script uses the benchmark's exact recipe — chat-template render
(render_chat_prompt, add_generation_prompt=False), last 100 of the 1,000
dialogue reserved tail, full-sequence loss, max 512 tokens — and applies it
to (a) raw and (b) placeholder-stripped text, so raw PPL can be cross-checked
against the committed benchmark report (base 5.8058 / lora 6.804).

Usage: python scripts/probes/probe_ppl_stripped.py [--adapter smollm2_1.7b_instruct]
"""

from __future__ import annotations

import argparse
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


def holdout_tail(tail: int = 1000, limit: int = 100) -> list[list[dict[str, str]]]:
    ring: list[dict[str, Any]] = []
    with DATASET.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ring.append(json.loads(line))
                if len(ring) > tail:
                    ring.pop(0)
    return [row.get("messages", []) for row in ring[:limit] if row.get("messages")]


def _stripped(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": m.get("role", ""), "content": str(m.get("content", "")).replace(PLACEHOLDER, "")} for m in messages
    ]


def compute_ppl(model: Any, tok: Any, dialogues: list[list[dict[str, str]]]) -> dict[str, Any]:
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    used = 0
    with torch.no_grad():
        for messages in dialogues:
            text = render_chat_prompt(tok, messages, add_generation_prompt=False)
            if not text.strip():
                continue
            enc = tok(text, max_length=512, truncation=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, labels=ids)
            total_nll += float(out.loss) * (ids.shape[1] - 1)
            total_tokens += ids.shape[1] - 1
            used += 1
    mean_nll = total_nll / total_tokens if total_tokens else float("nan")
    return {
        "status": "ok" if total_tokens else "no_tokens",
        "mean_nll": round(mean_nll, 4) if total_tokens else None,
        "perplexity": round(math.exp(mean_nll), 4) if total_tokens else None,
        "dialogues": used,
        "tokens": total_tokens,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="smollm2_1.7b_instruct")
    parser.add_argument("--base-model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("reports/ppl_stripped_17b_2026-12-17.json"))
    args = parser.parse_args()

    dialogues = holdout_tail()
    tok, _base, lora_model, provenance = load_evaluation_models(args.base_model, args.adapter, root=settings.BASE_DIR)
    print(f"provenance: {provenance}", flush=True)
    print(f"dialogues: {len(dialogues)}", flush=True)

    raw: dict[str, Any] = {}
    stripped: dict[str, Any] = {}
    with lora_model.disable_adapter():
        raw["base"] = compute_ppl(lora_model, tok, dialogues)
        stripped["base"] = compute_ppl(lora_model, tok, [_stripped(m) for m in dialogues])
    raw["lora"] = compute_ppl(lora_model, tok, dialogues)
    stripped["lora"] = compute_ppl(lora_model, tok, [_stripped(m) for m in dialogues])

    report = {
        "benchmark": "Placeholder-stripped holdout PPL (benchmark chat-template recipe)",
        "adapter": args.adapter,
        "base_model": args.base_model,
        "adapter_provenance": provenance,
        "dataset": str(DATASET),
        "holdout_tail": 1000,
        "dialogues": len(dialogues),
        "placeholder": PLACEHOLDER,
        "recipe": (
            "render_chat_prompt(..., add_generation_prompt=False); last 100 of the 1,000-dialogue "
            "reserved tail; full-sequence loss; max 512 tokens — identical to scripts/run_lora_benchmark.py"
        ),
        "raw": raw,
        "stripped": stripped,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "generated_by": "scripts/probes/probe_ppl_stripped.py",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("raw:", json.dumps(raw), flush=True)
    print("stripped:", json.dumps(stripped), flush=True)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
