"""Consolidate the 2026-12-16 measurement matrix from the stored reports.

Every number is copied from a committed report file; the source file and
the measurement conditions are recorded next to it. No figure is computed
or estimated here — missing data is recorded as null with a reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"


def _load(name: str) -> dict[str, Any]:
    path = REPORTS / name
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _base_probes() -> list[dict[str, Any]]:
    """Zero-shot probes for base models (scale-axis evidence: RuMMLU, HumanEval, PPL/BPB).

    These are NOT adapters: they measure the untuned bases so the cost of a
    canonical 3B run can be judged against measured ceilings on each axis.
    """
    probes: list[dict[str, Any]] = []
    for slug, model in (
        ("qwen2.5_3b_instruct", "Qwen/Qwen2.5-3B-Instruct"),
        ("qwen2.5_coder_3b_instruct", "Qwen/Qwen2.5-Coder-3B-Instruct"),
    ):
        report = _load(f"rummlu_probe_{slug}_2026-12-16.json")
        he_report = _load(f"humaneval_probe_{slug}_2026-12-16.json")
        if he_report.get("base_revision") != report.get("base_revision"):
            raise RuntimeError(f"{slug}: RuMMLU and HumanEval probes ran on different base revisions")
        probes.append(
            {
                "slug": slug,
                "base_model": model,
                "base_revision": report.get("base_revision", ""),
                "role": "base-model probe before a canonical run",
                "sources": {
                    "rummlu": f"rummlu_probe_{slug}_2026-12-16.json",
                    "humaneval": f"humaneval_probe_{slug}_2026-12-16.json",
                },
                "raw_outputs": f"rummlu_probe_{slug}_2026-12-16.jsonl",
                "humaneval_raw_outputs": f"humaneval_probe_{slug}_2026-12-16.jsonl",
                "rummlu_pct": report["accuracy_pct"],
                "wilson95_pct": report["wilson95_pct"],
                "predicted_distribution": report["predicted_distribution"],
                "n_questions": report["n_questions"],
                "humaneval_pass_at_1_pct": he_report["humaneval"]["pass_at_1_pct"],
                "humaneval_correct": he_report["humaneval"]["correct"],
                "humaneval_executed": he_report["humaneval"]["executed"],
                "humaneval_not_run": he_report["humaneval"]["not_run"],
                "humaneval_cap512": he_report["humaneval"].get("cap512_followup"),
                "ppl": {
                    "perplexity": he_report["ppl"]["perplexity"],
                    "bpb": he_report["ppl"]["bpb"],
                    "tokens": he_report["ppl"]["tokens"],
                    "dialogues": he_report["ppl"]["dialogues"],
                },
                "note": (
                    "HumanEval ran with the suite's 150-token generation cap; verbose bases often "
                    "explain in Russian first, so their pass@1 is depressed by the cap. The cap-512 "
                    "follow-up is the fair comparison (Qwen2.5-3B 17.5%, Coder-3B 22.5%, SmolLM2-1.7B "
                    "20.0% unchanged). PPL is tokenizer-dependent; BPB is not."
                ),
            }
        )
    return probes


def build_matrix() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    # --- smollm2_135m_instruct (published keep-targets adapter) ---
    r135 = _load("rummlu_135m_keep_2026-12-16.json")
    h135 = _load("humaneval_smollm2_2026-12-15.json")
    p135 = _load("benchmark_smollm2_135m_instruct.json")
    entries.append(
        {
            "adapter": "smollm2_135m_instruct",
            "training": "keep placeholders in targets (published v12.4.0)",
            "adapter_revision": r135["adapter_provenance"]["adapter_revision"],
            "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "sources": {
                "rummlu": "rummlu_135m_keep_2026-12-16.json",
                "humaneval": "humaneval_smollm2_2026-12-15.json",
                "ppl": "benchmark_smollm2_135m_instruct.json",
            },
            "raw_outputs": "rummlu_raw_135m_keep_2026-12-16.jsonl",
            "rummlu_pct": {"base": r135["accuracy_pct"]["base"], "lora": r135["accuracy_pct"]["lora"]},
            "humaneval_pass_at_1_pct": {
                "base": h135["pass_at_1_pct"]["base"],
                "lora": h135["pass_at_1_pct"]["lora"],
            },
            "ppl": {
                "base": p135["perplexity"]["base"]["perplexity"],
                "lora": p135["perplexity"]["lora"]["perplexity"],
                "dialogues": p135["perplexity"]["lora"]["dialogues"],
            },
        }
    )
    # Fair-cap control for the 135M adapter: 0/40 holds at cap 512.
    r135_cap = _load("humaneval_135m_lora_cap512_2026-12-16.json")
    entries[-1]["humaneval_cap512"] = {
        "sources": ["humaneval_135m_lora_cap512_2026-12-16.json"],
        "raw_outputs": "humaneval_135m_lora_cap512_2026-12-16.jsonl",
        "pass_at_1_pct": r135_cap["pass_at_1_pct"],
        "counts": r135_cap["counts"],
        "executed": r135_cap["executed"],
        "not_run": r135_cap["not_run"],
        "note": (
            "Fair-cap re-measurement at max_new_tokens=512: base 0/40 and adapter 0/40. "
            "The 135M model is too small to solve HumanEval regardless of the cap."
        ),
    }

    # --- smollm2_135m_instruct (placeholder-drop retrain, not published) ---
    r135d = _load("rummlu_drop_2026-12-16.json")
    entries.append(
        {
            "adapter": "smollm2_135m_instruct (placeholder-drop retrain)",
            "training": "drop placeholders from targets (full epoch, 15,798 steps; not published)",
            "published": False,
            "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "sources": {"rummlu": "rummlu_drop_2026-12-16.json"},
            "raw_outputs": "rummlu_raw_135m_drop_2026-12-16.jsonl",
            "rummlu_pct": {"base": r135d["accuracy_pct"]["base"], "lora": r135d["accuracy_pct"]["lora"]},
            "humaneval_pass_at_1_pct": None,
            "ppl": None,
            "note": "Full-epoch drop run was evaluated by RuMMLU only; 0/50, so it was not promoted.",
        }
    )

    # --- smollm2_1.7b_instruct (published drop adapter) ---
    r17 = _load("rummlu_17b_2026-12-16.json")
    h17 = _load("humaneval_17b_2026-12-16.json")
    p17 = _load("benchmark_smollm2_1.7b_instruct.json")
    entries.append(
        {
            "adapter": "smollm2_1.7b_instruct",
            "training": "drop placeholders from targets (published v12.4.1)",
            "adapter_revision": r17["adapter_provenance"]["adapter_revision"],
            "base_model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "sources": {
                "rummlu": "rummlu_17b_2026-12-16.json",
                "humaneval": "humaneval_17b_2026-12-16.json",
                "ppl": "benchmark_smollm2_1.7b_instruct.json",
            },
            "raw_outputs": "rummlu_raw_17b_drop_2026-12-16.jsonl",
            "rummlu_pct": {"base": r17["accuracy_pct"]["base"], "lora": r17["accuracy_pct"]["lora"]},
            "humaneval_pass_at_1_pct": {
                "base": h17["pass_at_1_pct"]["base"],
                "lora": h17["pass_at_1_pct"]["lora"],
            },
            "ppl": {
                "base": p17["perplexity"]["base"]["perplexity"],
                "lora": p17["perplexity"]["lora"]["perplexity"],
                "dialogues": p17["perplexity"]["lora"]["dialogues"],
            },
            "note": (
                "Raw holdout PPL penalises the drop adapter because 26.7% of target words are "
                "[PERSON_REDACTED] (substring occurrences / assistant words, first 5,000 dialogues; "
                "reproduced in placeholder_share_2026-12-17.json); the benchmark chat-template recipe gives raw base 5.8058 -> "
                "lora 6.804 and, on placeholder-stripped text, base 7.3251 -> lora 7.6905 (worse). "
                "An earlier probe that joined message contents with newlines reported 6.9693 -> "
                "6.7253 (better), so the stripped-PPL improvement is recipe-dependent and does NOT "
                "hold under the benchmark recipe (reports/ppl_recipe_2x2_2026-12-17.json)."
            ),
            "ppl_recipe_2x2": "ppl_recipe_2x2_2026-12-17.json",
        }
    )

    # --- Published 1.7B adapter: HumanEval at cap 512 (fair-cap control) ---
    r17_cap = _load("humaneval_17b_lora_cap512_2026-12-16.json")
    entries[-1]["humaneval_cap512"] = {
        "sources": ["humaneval_17b_lora_cap512_2026-12-16.json"],
        "raw_outputs": "humaneval_17b_lora_cap512_2026-12-16.jsonl",
        "pass_at_1_pct": r17_cap["pass_at_1_pct"],
        "counts": r17_cap["counts"],
        "executed": r17_cap["executed"],
        "not_run": r17_cap["not_run"],
        "note": (
            "Fair-cap re-measurement of the published adapter at max_new_tokens=512: base 20.0% "
            "(8/40), adapter 0/40. The adapter's 0/40 at the suite's cap 150 is therefore NOT a "
            "token-cap artifact; 38 of its 40 cap-512 outputs are Russian prose (not code)."
        ),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/build_eval_matrix.py",
        "generated_at_utc": "2026-12-16",
        "note": (
            "All figures are copied from the named report files. RuMMLU was re-scored with the "
            "symmetric option-label parser (v12.4.3) from stored raw outputs; HumanEval ran under "
            "docker container isolation via WSL. quality_approved is NOT set for any adapter. "
            "base_probes are zero-shot base-model measurements, not adapters."
        ),
        "adapters": entries,
        "base_probes": _base_probes(),
        "ppl_base_comparison": _load("ppl_base_comparison_2026-12-16.json"),
        "humaneval_cap_comparison": _load("humaneval_cap_comparison_2026-12-16.json"),
        "ppl_recipe_2x2": _load("ppl_recipe_2x2_2026-12-17.json"),
        "placeholder_share": _load("placeholder_share_2026-12-17.json"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORTS / "eval_matrix_2026-12-16.json")
    args = parser.parse_args(argv)
    matrix = build_matrix()
    args.out.write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out} ({len(matrix['adapters'])} adapters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
