"""Recompute 3B PPL with the exact benchmark recipe + tokenizer-independent BPB.

The first probe joined message parts with spaces; reports/benchmark_smollm2_*.json
used the chat-template render (render_chat_prompt). PPL values are also not
comparable across tokenizers (Qwen: 16,500 tokens vs SmolLM2: 30,826 on the
same dialogues). This script recomputes PPL on the identical rendered text and
derives bits-per-byte, which is tokenizer-independent.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, cast

import torch
from transformers import AutoTokenizer

from ricc.ml_runtime import load_tokenizer_and_base_model, render_chat_prompt

DATASET = Path("dataset_output/jsonl/sft_openai_messages.jsonl")


def holdout_first_100() -> list[list[dict[str, Any]]]:
    ring: list[dict[str, Any]] = []
    with DATASET.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ring.append(json.loads(line))
                if len(ring) > 1000:
                    ring.pop(0)
    return [row.get("messages", []) for row in ring[:100] if row.get("messages")]


def rendered_bytes(tok: Any, dialogues: list[list[dict[str, Any]]]) -> int:
    total = 0
    for msgs in dialogues:
        text = render_chat_prompt(tok, msgs, add_generation_prompt=False)
        total += len(text.encode("utf-8"))
    return total


def ppl_recipe(model: Any, tok: Any, dialogues: list[list[dict[str, Any]]]) -> tuple[float, int, int]:
    device = next(model.parameters()).device
    model.eval()
    total_nll = 0.0
    total_tok = 0
    used = 0
    with torch.no_grad():
        for msgs in dialogues:
            text = render_chat_prompt(tok, msgs, add_generation_prompt=False)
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
    return total_nll, total_tok, used


def bpb(total_nll: float, nbytes: int) -> float:
    return round(total_nll / nbytes / math.log(2), 4)


dialogues = holdout_first_100()
print(f"dialogues: {len(dialogues)}", flush=True)

# --- exact re-render bytes for the SmolLM2 reports (tokenizers only, no weights) ---
smol = {}
for slug, model_id, report_name in (
    ("smollm2_135m_instruct", "HuggingFaceTB/SmolLM2-135M-Instruct", "benchmark_smollm2_135m_instruct.json"),
    ("smollm2_1.7b_instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "benchmark_smollm2_1.7b_instruct.json"),
):
    report = json.loads((Path("reports") / report_name).read_text(encoding="utf-8"))
    # See probe_base_3b.py: cast to Any keeps mypy stable across Python/stub versions.
    tok: Any = cast(Any, AutoTokenizer).from_pretrained(model_id)
    nbytes = rendered_bytes(tok, dialogues)
    base = report["perplexity"]["base"]
    lora = report["perplexity"]["lora"]
    smol[slug] = {
        "bytes": nbytes,
        "base_nll": base["mean_nll"],
        "base_tokens": base["tokens"],
        "base_ppl": base["perplexity"],
        "base_bpb": bpb(base["mean_nll"] * base["tokens"], nbytes),
        "lora_nll": lora["mean_nll"],
        "lora_tokens": lora["tokens"],
        "lora_ppl": lora["perplexity"],
        "lora_bpb": bpb(lora["mean_nll"] * lora["tokens"], nbytes),
    }
    print(slug, smol[slug], flush=True)

# --- 3B bases: recompute PPL with the chat-template recipe ---
MODEL = sys.argv[1]
SLUG = sys.argv[2]
tok, model = load_tokenizer_and_base_model(MODEL, disable_kv_cache=True)
base_revision = getattr(model.config, "_commit_hash", None)
total_nll, total_tok, used = ppl_recipe(model, tok, dialogues)
ppl = round(math.exp(total_nll / total_tok), 4)
nbytes = rendered_bytes(tok, dialogues)
result = {
    "slug": SLUG,
    "model": MODEL,
    "base_revision": base_revision,
    "ppl": ppl,
    "mean_nll": round(total_nll / total_tok, 4),
    "tokens": total_tok,
    "dialogues": used,
    "bytes": nbytes,
    "bpb": bpb(total_nll, nbytes),
    "recipe": "render_chat_prompt(..., add_generation_prompt=False), last-100 of 1000 holdout, max_seq 512",
}
print(json.dumps(result, ensure_ascii=False), flush=True)
out = Path(f"logs/ppl_recipe_{SLUG}.json")
out.write_text(json.dumps({"probes": smol}, ensure_ascii=False, indent=2), encoding="utf-8")
Path(f"logs/ppl_recipe_{SLUG}_3b.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out, flush=True)
