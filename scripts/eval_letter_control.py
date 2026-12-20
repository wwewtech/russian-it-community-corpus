"""Counterfactual letter-bias control for RuMMLU CS: cyclic option permutations.

The recipe-v2 1.7B adapter scored 56.0% -> 74.0% on RuMMLU CS while predicting
"B" on 34/50 questions; the key itself has B=31/50 (always-B = 62.0%). A model
that merely learned the output letter "B" would score 62% and show a
prediction shift toward B. This control rotates the four options of every
question through all four cyclic permutations (identity + 3 rotations),
recomputes the expected letter each time, and measures base/adapter accuracy
on every rotation.

A genuinely solving model keeps its accuracy roughly constant across
rotations; a letter-biased model's accuracy collapses on the rotations that
move the key off its preferred letter, and the average over four rotations
equals chance (25%) for a constant-letter predictor.

Output: reports/recipe_letter_control_<label>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ricc.evaluation.academic_benchmark_data import RUMMLU_CS_QUESTIONS  # noqa: E402
from ricc.evaluation.official_academic_benchmarks import parse_mc_answer  # noqa: E402
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT  # noqa: E402
from ricc.ml_runtime import attach_lora_adapter, generate_chat_completion, load_tokenizer_and_base_model  # noqa: E402

LETTERS = "ABCD"
_LABEL_RE = re.compile(r"^\s*[A-D]\)\s*")


def prompt_for(question: str, options: list[str]) -> str:
    return (
        f"Вопрос: {question}\nВарианты ответа:\n"
        + "\n".join(options)
        + "\nУкажи только одну букву правильного ответа (A, B, C или D):"
    )


def balance_quotas(mmlu: list[tuple[str, list[str], str]]) -> list[tuple[str, list[str], str]]:
    """Not used here; kept for parity with the evaluation driver."""
    return mmlu


def rotate(options: list[str], k: int) -> tuple[list[str], dict[str, str]]:
    """Move bare option i to label (i+k) mod 4 and re-prefix the labels.

    RuMMLU option strings already carry "A)" labels. Rotating the raw strings
    would leave the OLD label inside the moved text and produce contradictory
    prompts (observed 2026-12-21: rotations 1-3 collapsed even for the base).
    Here labels are stripped, the bare text is moved, and fresh labels are
    applied so the identity rotation reproduces the suite prompt exactly.
    """
    n = len(options)
    bare = [_LABEL_RE.sub("", o).strip() for o in options]
    moved: list[str] = [""] * n
    for i in range(n):
        moved[(i + k) % n] = bare[i]
    rotated = [f"{LETTERS[i]}) {moved[i]}" for i in range(n)]
    mapping = {LETTERS[i]: LETTERS[(i + k) % n] for i in range(n)}
    return rotated, mapping


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--base", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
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
    variants = {"base": model, "lora": model}
    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for k in range(4):
        counts = {"base": 0, "lora": 0}
        preds: dict[str, Counter[str | None]] = {"base": Counter(), "lora": Counter()}
        for q in RUMMLU_CS_QUESTIONS:
            rotated, mapping = rotate([str(o) for o in q["options"]], k)
            expected = mapping[str(q["answer"])]
            prompt = prompt_for(str(q["question"]), rotated)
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
                parsed = parse_mc_answer(text)
                ok = parsed == expected
                counts[variant] += int(ok)
                preds[variant][parsed] += 1
                records.append(
                    {
                        "rotation": k,
                        "id": q["id"],
                        "variant": variant,
                        "expected": expected,
                        "parsed": parsed,
                        "passed": ok,
                        "prompt": prompt,
                        "raw_output": text,
                    }
                )
        n = len(RUMMLU_CS_QUESTIONS)
        summary[f"rotation_{k}"] = {
            "accuracy_pct": {v: round(counts[v] / n * 100.0, 1) for v in counts},
            "counts": counts,
            "predicted_letters": {
                v: {str(p): c for p, c in sorted(preds[v].items(), key=lambda kv: str(kv[0]))} for v in preds
            },
        }
        print(f"rotation {k}: base={counts['base']}/50 lora={counts['lora']}/50", flush=True)

    # chance level for a constant-letter predictor under 4 rotations = 25%
    report = {
        "benchmark": "RuMMLU CS cyclic-option-permutation letter-bias control",
        "label": args.label,
        "base_model": args.base,
        "adapter_dir": str(args.adapter_dir),
        "n_questions": len(RUMMLU_CS_QUESTIONS),
        "rotations": 4,
        "chance_pct": 25.0,
        "summary": summary,
        "mean_over_rotations_pct": {
            v: round(sum(summary[f"rotation_{k}"]["accuracy_pct"][v] for k in range(4)) / 4, 1)
            for v in ("base", "lora")
        },
        "note": (
            "Each question's four options are cyclically relabelled A->B->C->D->A (k=0..3) and the expected "
            "letter is remapped. A model that answers by solving keeps ~constant accuracy; a constant-letter "
            "predictor averages 25%. Compare mean_over_rotations with the identity rotation."
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    raw = args.out.with_suffix(".jsonl")
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8", newline="\n")
    print("mean over rotations:", report["mean_over_rotations_pct"], f"({report['elapsed_sec']}s)", flush=True)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
