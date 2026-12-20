"""Evaluate a candidate recipe adapter: RuMMLU CS + independent MCQ controls + PPL.

Why this script exists (2026-12-20): the recipe-fix experiment trains on a
mixture that deliberately teaches the single-letter MCQ format (MMLU_ru
dev+validation, cloze MCQ). RuMMLU CS alone cannot prove capability gain:
its answer key is skewed (B=31/50, so "always B" already scores 62.0% while
the 1.7B base scores 56.0%). This driver therefore measures:

1. **RuMMLU CS** (50 questions, suite-identical prompt/parser) — the primary
   metric, plus the predicted-letter distribution and the trivial baselines
   ("always B" = 62.0%, "always A" = 28.0%);
2. **MMLU_ru technical test** (10 subjects x 4 options, dev+val-only training
   so the test split is untouched) — an independent, letter-balanced control
   (A/B/C/D roughly equal) where an answer-format shortcut cannot inflate the
   score. Answer options are deterministically reshuffled? No — they are used
   as published; the published split is already balanced;
3. **ruMMLU-pro computer science** (410 rows, 10 options) — a second control
   on a different source with 10-option answers;
4. **Holdout PPL** on the first 100 dialogues of the canonical 1,000-dialogue
   tail, using the benchmark chat-template recipe (`benchmark_smollm2_*.json`);
5. Optional **HumanEval** at cap 512 under container isolation.

Base and adapter are evaluated in the same process, greedily, with the suite's
system prompt and parser. A paired McNemar test is reported for RuMMLU.

Usage:
    python scripts/eval_recipe_candidate.py \
        --adapter-dir logs/recipe_out/smollm2_135m_instruct \
        --base HuggingFaceTB/SmolLM2-135M-Instruct \
        --out reports/recipe_eval_135m.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS, RUMMLU_CS_QUESTIONS  # noqa: E402
from ricc.evaluation.official_academic_benchmarks import (  # noqa: E402
    _paired_significance,
    execute_humaneval_code,
    parse_mc_answer,
)
from ricc.evaluation.statistical_power import wilson_interval  # noqa: E402
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT  # noqa: E402
from ricc.ml_runtime import (  # noqa: E402
    attach_lora_adapter,
    generate_chat_completion,
    load_tokenizer_and_base_model,
    render_chat_prompt,
)

HOLDOUT = Path("dataset_output/jsonl/sft_openai_messages.jsonl")


def holdout_messages(limit: int = 100, tail: int = 1000) -> list[list[dict[str, Any]]]:
    ring: list[dict[str, Any]] = []
    with HOLDOUT.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ring.append(json.loads(line))
                if len(ring) > tail:
                    ring.pop(0)
    return [row.get("messages", []) for row in ring[:limit] if row.get("messages")]


def ppl_recipe(model: Any, tok: Any, dialogues: list[list[dict[str, Any]]]) -> dict[str, Any]:
    import torch

    device = next(model.parameters()).device
    model.eval()
    total_nll = 0.0
    total_tok = 0
    used = 0
    with torch.no_grad():
        for msgs in dialogues:
            text = render_chat_prompt(tok, msgs, add_generation_prompt=False)
            enc = tok(text, max_length=512, truncation=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, labels=ids)
            total_nll += float(out.loss) * (ids.shape[1] - 1)
            total_tok += ids.shape[1] - 1
            used += 1
    mean = total_nll / max(1, total_tok)
    return {"perplexity": round(math.exp(mean), 4), "dialogues": used, "tokens": total_tok}


def load_control_mc() -> tuple[list[tuple[str, list[str], str]], list[tuple[str, list[str], str]]]:
    """(MMLU_ru tech test, ruMMLU-pro CS) as (question, options, answer)."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    tech = (
        "college_computer_science",
        "high_school_computer_science",
        "computer_security",
        "machine_learning",
        "electrical_engineering",
        "college_mathematics",
        "high_school_statistics",
        "college_physics",
        "high_school_physics",
        "college_chemistry",
    )
    info = HfApi().dataset_info("OVHaiLLM/MMLU_ru", files_metadata=True)
    mmlu: list[tuple[str, list[str], str]] = []
    for f in info.siblings or []:
        parts = f.rfilename.split("/")
        if not f.rfilename.endswith("data.parquet") or len(parts) < 2 or parts[0] not in tech or parts[1] != "test":
            continue
        df = pd.read_parquet(hf_hub_download(repo_id="OVHaiLLM/MMLU_ru", filename=f.rfilename, repo_type="dataset"))
        for _, r in df.iterrows():
            choices = [str(c).strip() for c in r["choices_ru"]]
            if len(choices) != 4:
                continue
            mmlu.append((str(r["question_ru"]).strip(), choices, "ABCD"[int(r["answer"])]))

    from datasets import load_dataset

    ds = load_dataset("t-tech/ruMMLU-pro", split="train")
    pro: list[tuple[str, list[str], str]] = []
    for row in ds:
        if row["category"] != "computer science":
            continue
        options = list(row["options"])
        if len(options) < 4:
            continue
        pro.append((str(row["question"]).strip(), [str(o) for o in options], str(row["answer"])))
    return mmlu, pro


def balanced_mcq(
    mmlu: list[tuple[str, list[str], str]], limit: int, seed: int = 42
) -> list[tuple[str, list[str], str]]:
    """Stratified sample by answer letter so the trivial-answer baseline is ~25%."""
    import random

    rng = random.Random(seed)
    by_letter: dict[str, list[tuple[str, list[str], str]]] = {}
    for item in mmlu:
        by_letter.setdefault(item[2], []).append(item)
    per = max(1, limit // max(1, len(by_letter)))
    out: list[tuple[str, list[str], str]] = []
    for letter in sorted(by_letter):
        pool = list(by_letter[letter])
        rng.shuffle(pool)
        out.extend(pool[:per])
    rng.shuffle(out)
    return out[:limit]


def mc_prompt(q: str, options: list[str], letters: str = "ABCD", *, prefixed: bool = False) -> str:
    """Format an MCQ prompt in the suite's exact shape.

    ``prefixed=True`` is for RuMMLU CS, whose option strings already carry
    "A) ..." labels; MMLU_ru and ruMMLU-pro store bare option text.
    """
    body = "\n".join(options) if prefixed else "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(options))
    return (
        f"Вопрос: {q}\nВарианты ответа:\n"
        + body
        + f"\nУкажи только одну букву правильного ответа ({', '.join(letters[:-1])} или {letters[-1]}):"
    )


def run_mcq(
    model: Any,
    variant_model: Any,
    tok: Any,
    items: list[tuple[str, list[str], str]],
    *,
    letters: str = "ABCD",
    label: str = "mmlu_ru_tech",
) -> dict[str, Any]:
    """Base + adapter on a list of (question, options, answer)."""
    variants = {"base": variant_model, "lora": model}
    counts = {"base": 0, "lora": 0}
    preds: dict[str, Counter[str | None]] = {"base": Counter(), "lora": Counter()}
    outcomes: dict[str, dict[str, bool | None]] = {"base": {}, "lora": {}}
    raw: list[dict[str, Any]] = []
    n = len(items)
    for i, (q, options, answer) in enumerate(items, 1):
        prompt = mc_prompt(q, options, letters)
        for variant, mdl in variants.items():
            ctx = mdl.disable_adapter() if variant == "base" else _nullcontext()
            with ctx:
                text, _e, _t = generate_chat_completion(
                    mdl,
                    tok,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                        {"role": "user", "content": prompt},
                    ],
                    max_new_tokens=10,
                    temperature=0.2,
                    do_sample=False,
                )
            parsed = parse_mc_answer(text, valid_letters=letters)
            ok = parsed == answer
            counts[variant] += int(ok)
            preds[variant][parsed] += 1
            outcomes[variant][f"{i}"] = ok
            raw.append(
                {
                    "benchmark": label,
                    "item": i,
                    "variant": variant,
                    "question": q,
                    "options": options,
                    "expected": answer,
                    "raw_output": text,
                    "parsed": parsed,
                    "passed": ok,
                }
            )
        if i % 100 == 0:
            print(f"  {label}: {i}/{n} counts={counts}", flush=True)
    sig = _paired_significance(outcomes, comparisons=(("base", "lora"),))
    return {
        "n": n,
        "accuracy_pct": {k: round(v / n * 100.0, 1) for k, v in counts.items()},
        "counts": counts,
        "predicted_letters": {
            k: {str(p): c for p, c in sorted(v.items(), key=lambda kv: str(kv[0]))} for k, v in preds.items()
        },
        "wilson95": {k: [round(x * 100, 1) for x in wilson_interval(counts[k], n, 0.95)] for k in counts},
        "significance": sig,
        "raw": raw,
    }


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--out", type=Path, default=Path("reports/recipe_eval_candidate.json"))
    parser.add_argument("--label", default="recipe-v2 candidate")
    parser.add_argument("--mcq-limit", type=int, default=300)
    parser.add_argument("--pro-limit", type=int, default=120)
    parser.add_argument("--skip-pro", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--humaneval-cap", type=int, default=0, help="0 = skip HumanEval")
    parser.add_argument("--rummlu-limit", type=int, default=50, help="50 = full RuMMLU CS")
    args = parser.parse_args(argv)

    t0 = time.time()
    tok, base = load_tokenizer_and_base_model(args.base)
    model = attach_lora_adapter(
        base,
        args.adapter_dir,
        model_name=args.base,
        adapter_id=args.adapter_dir.name,
        verify_files=False,
        expected_base_model=args.base,
    )
    print(f"loaded adapter {args.adapter_dir} on {args.base}", flush=True)

    report: dict[str, Any] = {
        "benchmark": "recipe-v2 candidate evaluation",
        "label": args.label,
        "base_model": args.base,
        "adapter_dir": str(args.adapter_dir),
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": {
            "decoding": "greedy, temperature=0.2, do_sample=False",
            "system_prompt": SYSTEM_PROMPT_DEFAULT,
            "mcq_limit": args.mcq_limit,
            "pro_limit": args.pro_limit,
            "rummlu_limit": args.rummlu_limit,
        },
    }

    # 1. RuMMLU CS (suite parser; base vs adapter)
    print("[1/5] RuMMLU CS ...", flush=True)
    rummlu_raw: list[dict[str, Any]] = []
    questions = RUMMLU_CS_QUESTIONS[: args.rummlu_limit]
    counts = {"base": 0, "lora": 0}
    preds: dict[str, Counter[str | None]] = {"base": Counter(), "lora": Counter()}
    outcomes: dict[str, dict[str, bool | None]] = {"base": {}, "lora": {}}
    for _i, q in enumerate(questions, 1):
        prompt = mc_prompt(str(q["question"]), [str(o) for o in q["options"]], prefixed=True)
        for variant, mdl in (("base", model), ("lora", model)):
            ctx = mdl.disable_adapter() if variant == "base" else _nullcontext()
            with ctx:
                text, _e, _t = generate_chat_completion(
                    mdl,
                    tok,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                        {"role": "user", "content": prompt},
                    ],
                    max_new_tokens=10,
                    temperature=0.2,
                    do_sample=False,
                )
            parsed = parse_mc_answer(text)
            ok = parsed == q["answer"]
            counts[variant] += int(ok)
            preds[variant][parsed] += 1
            outcomes[variant][str(q["id"])] = ok
            rummlu_raw.append(
                {
                    "benchmark": "RuMMLU_CS",
                    "id": q["id"],
                    "variant": variant,
                    "question": q["question"],
                    "options": q["options"],
                    "expected": q["answer"],
                    "raw_output": text,
                    "parsed": parsed,
                    "passed": ok,
                }
            )
    n_r = len(questions)
    report["rummlu"] = {
        "n": n_r,
        "accuracy_pct": {k: round(v / n_r * 100.0, 1) for k, v in counts.items()},
        "counts": counts,
        "predicted_letters": {
            k: {str(p): c for p, c in sorted(v.items(), key=lambda kv: str(kv[0]))} for k, v in preds.items()
        },
        "wilson95": {k: [round(x * 100, 1) for x in wilson_interval(counts[k], n_r, 0.95)] for k in counts},
        "trivial_baselines": {
            "always_B": round(sum(1 for q in questions if q["answer"] == "B") / n_r * 100.0, 1),
            "always_A": round(sum(1 for q in questions if q["answer"] == "A") / n_r * 100.0, 1),
            "majority_label": Counter(str(q["answer"]) for q in questions).most_common(1)[0][0],
        },
        "significance": _paired_significance(outcomes, comparisons=(("base", "lora"),)),
    }
    print("  RuMMLU:", report["rummlu"]["accuracy_pct"], "preds:", report["rummlu"]["predicted_letters"], flush=True)

    # 2-3. Independent controls
    print("[2/5] loading independent MCQ controls ...", flush=True)
    mmlu, pro = load_control_mc()
    print(f"  MMLU_ru tech test rows: {len(mmlu)} | ruMMLU-pro CS rows: {len(pro)}", flush=True)
    sample_mmlu = balanced_mcq(mmlu, args.mcq_limit)
    res_mmlu = run_mcq(model, model, tok, sample_mmlu, label="mmlu_ru_tech")
    report["mmlu_ru_tech"] = {k: v for k, v in res_mmlu.items() if k != "raw"}
    mmlu_raw = res_mmlu["raw"]
    del res_mmlu
    print("  MMLU_ru tech:", report["mmlu_ru_tech"]["accuracy_pct"], flush=True)

    if not args.skip_pro:
        import random

        rng = random.Random(42)
        pro_sample = list(pro)
        rng.shuffle(pro_sample)
        pro_sample = pro_sample[: args.pro_limit]
        res_pro = run_mcq(model, model, tok, pro_sample, letters="ABCDEFGHIJ", label="rummlu_pro_cs")
        report["rummlu_pro_cs"] = {k: v for k, v in res_pro.items() if k != "raw"}
        pro_raw = res_pro["raw"]
        del res_pro
        print("  ruMMLU-pro CS:", report["rummlu_pro_cs"]["accuracy_pct"], flush=True)
    else:
        pro_raw = []

    # 4. Holdout PPL (benchmark recipe)
    if not args.skip_ppl:
        print("[4/5] holdout PPL ...", flush=True)
        dialogues = holdout_messages(100, 1000)

        with model.disable_adapter():
            base_ppl = ppl_recipe(model, tok, dialogues)
        lora_ppl = ppl_recipe(model, tok, dialogues)
        report["ppl"] = {"base": base_ppl, "lora": lora_ppl, "dialogues": len(dialogues)}
        print("  PPL:", base_ppl["perplexity"], "->", lora_ppl["perplexity"], flush=True)

    # 5. HumanEval (optional)
    if args.humaneval_cap > 0:
        print(f"[5/5] HumanEval cap {args.humaneval_cap} ...", flush=True)
        he_counts = {"base": 0, "lora": 0}
        he_exec = {"base": 0, "lora": 0}
        he_not_run = {"base": 0, "lora": 0}
        he_raw: list[dict[str, Any]] = []
        for i, task in enumerate(HUMANEVAL_TASKS, 1):
            for variant in ("base", "lora"):
                ctx = model.disable_adapter() if variant == "base" else _nullcontext()
                with ctx:
                    text, _e, _t = generate_chat_completion(
                        model,
                        tok,
                        [
                            {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                            {"role": "user", "content": task["prompt"]},
                        ],
                        max_new_tokens=args.humaneval_cap,
                        temperature=0.2,
                        do_sample=False,
                    )
                he_ok: bool | None
                try:
                    he_ok = execute_humaneval_code(text, task, isolation_mode="container")
                except Exception:  # noqa: BLE001
                    he_ok = None
                    he_not_run[variant] += 1
                if he_ok is not None:
                    he_exec[variant] += 1
                    he_counts[variant] += int(he_ok)
                he_raw.append(
                    {
                        "benchmark": "HumanEval",
                        "task_id": task["task_id"],
                        "entry_point": task["entry_point"],
                        "variant": variant,
                        "raw_output": text,
                        "passed": he_ok,
                        "token_cap": args.humaneval_cap,
                    }
                )
            if i % 10 == 0:
                print(f"  HumanEval {i}/40 counts={he_counts} not_run={he_not_run}", flush=True)
        pct = {v: round(he_counts[v] / he_exec[v] * 100.0, 1) if he_exec[v] else 0.0 for v in he_counts}
        report["humaneval"] = {
            "token_cap": args.humaneval_cap,
            "pass_at_1_pct": pct,
            "counts": he_counts,
            "executed": he_exec,
            "not_run": he_not_run,
            "isolation": "container",
        }
        report["humaneval_raw"] = he_raw
        print("  HumanEval:", pct, flush=True)
    else:
        he_raw = []

    report["elapsed_sec"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    raw_path = args.out.with_suffix(".jsonl")
    with raw_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in rummlu_raw + mmlu_raw + pro_raw + he_raw:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({report['elapsed_sec']}s) and {raw_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
