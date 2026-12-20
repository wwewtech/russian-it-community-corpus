"""Independent MCQ controls with no input-length truncation.

The first control run reused generate_chat_completion's default
max_input_length=512. MMLU_ru prompts reach 1,460 tokens (p90=739), so the
question was cut mid-word and 83/300 answers were unparseable continuations.
This script re-runs the two independent controls with max_input_length=None
(bounded by the model's context) so the prompts are complete.

Usage:
    python scripts/eval_mcq_controls.py --adapter-dir logs/recipe_out/smollm2_1.7b_instruct \
        --base HuggingFaceTB/SmolLM2-1.7B-Instruct --label 17b \
        --out reports/recipe_mcq_controls_17b.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ricc.evaluation.official_academic_benchmarks import _paired_significance, parse_mc_answer  # noqa: E402
from ricc.evaluation.statistical_power import wilson_interval  # noqa: E402
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT  # noqa: E402
from ricc.ml_runtime import attach_lora_adapter, generate_chat_completion, load_tokenizer_and_base_model  # noqa: E402
from scripts.eval_recipe_candidate import balanced_mcq, load_control_mc, mc_prompt  # noqa: E402


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def run_control(
    model: Any,
    tok: Any,
    items: list[tuple[str, list[str], str]],
    *,
    letters: str,
    label: str,
    max_input_length: int = 4096,
) -> dict[str, Any]:
    counts = {"base": 0, "lora": 0}
    preds: dict[str, dict[str, int]] = {"base": {}, "lora": {}}
    unparsed = {"base": 0, "lora": 0}
    outcomes: dict[str, dict[str, bool | None]] = {"base": {}, "lora": {}}
    raw: list[dict[str, Any]] = []
    n = len(items)
    for i, (q, options, answer) in enumerate(items, 1):
        prompt = mc_prompt(q, options, letters)
        for variant in ("base", "lora"):
            ctx = model.disable_adapter() if variant == "base" else _nullcontext()
            with ctx:
                text, _e, _t = generate_chat_completion(
                    model,
                    tok,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT_DEFAULT},
                        {"role": "user", "content": prompt},
                    ],
                    max_new_tokens=10,
                    temperature=0.2,
                    do_sample=False,
                    max_input_length=max_input_length,
                )
            parsed = parse_mc_answer(text, valid_letters=letters)
            ok = parsed == answer
            counts[variant] += int(ok)
            preds[variant][str(parsed)] = preds[variant].get(str(parsed), 0) + 1
            if parsed is None:
                unparsed[variant] += 1
            outcomes[variant][str(i)] = ok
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
        if i % 50 == 0:
            print(f"  {label}: {i}/{n} counts={counts} unparsed={unparsed}", flush=True)
    sig = _paired_significance(outcomes, comparisons=(("base", "lora"),))
    return {
        "n": n,
        "max_input_length": max_input_length,
        "accuracy_pct": {k: round(v / n * 100.0, 1) for k, v in counts.items()},
        "counts": counts,
        "unparsed": unparsed,
        "predicted_letters": {k: dict(sorted(v.items())) for k, v in preds.items()},
        "wilson95": {k: [round(x * 100, 1) for x in wilson_interval(counts[k], n, 0.95)] for k in counts},
        "significance": sig,
        "raw": raw,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mcq-limit", type=int, default=300)
    parser.add_argument("--pro-limit", type=int, default=120)
    parser.add_argument("--max-input-length", type=int, default=4096)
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
    mmlu, pro = load_control_mc()
    sample_mmlu = balanced_mcq(mmlu, args.mcq_limit)
    res_mmlu = run_control(
        model, tok, sample_mmlu, letters="ABCD", label="mmlu_ru_tech", max_input_length=args.max_input_length
    )
    rng = random.Random(42)
    pro_sample = list(pro)
    rng.shuffle(pro_sample)
    res_pro = run_control(
        model,
        tok,
        pro_sample[: args.pro_limit],
        letters="ABCDEFGHIJ",
        label="rummlu_pro_cs",
        max_input_length=args.max_input_length,
    )

    report: dict[str, Any] = {
        "benchmark": "independent MCQ controls without input truncation",
        "label": args.label,
        "base_model": args.base,
        "adapter_dir": str(args.adapter_dir),
        "max_input_length": args.max_input_length,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "mmlu_ru_tech": {k: v for k, v in res_mmlu.items() if k != "raw"},
        "rummlu_pro_cs": {k: v for k, v in res_pro.items() if k != "raw"},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    raw = args.out.with_suffix(".jsonl")
    raw.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in res_mmlu["raw"] + res_pro["raw"]) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        "MMLU_ru:", report["mmlu_ru_tech"]["accuracy_pct"], "unparsed:", report["mmlu_ru_tech"]["unparsed"], flush=True
    )
    print(
        "ruMMLU-pro:",
        report["rummlu_pro_cs"]["accuracy_pct"],
        "unparsed:",
        report["rummlu_pro_cs"]["unparsed"],
        flush=True,
    )
    print(f"wrote {args.out} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
