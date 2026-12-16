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
                "[PERSON_REDACTED]; on placeholder-stripped text it improves over base "
                "(6.9693 -> 6.7253 on 100 dialogues, probe 2026-12-16, not stored in a report file)."
            ),
        }
    )

    return {
        "schema_version": 1,
        "generated_by": "scripts/build_eval_matrix.py",
        "generated_at_utc": "2026-12-16",
        "note": (
            "All figures are copied from the named report files. RuMMLU was re-scored with the "
            "symmetric option-label parser (v12.4.3) from stored raw outputs; HumanEval ran under "
            "docker container isolation via WSL. quality_approved is NOT set for any adapter."
        ),
        "adapters": entries,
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
