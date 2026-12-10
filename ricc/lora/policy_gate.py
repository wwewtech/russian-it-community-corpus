"""Training policy gate — the single source of truth for "may this adapter be published?".

The binding training policy (AGENTS.md) requires that a *real* training run
covers the full corpus for at least one complete epoch. Until this module
existed, nothing enforced it: adapters were uploaded to the Hugging Face Hub,
written into the registry, and shipped in model cards regardless of how much
of the corpus they had actually seen. Seven published adapters carried
``corpus_coverage_pct`` between 16.53 % and 44.62 %.

This module provides:

* :func:`effective_batch_size` — the trainer's real effective batch size;
* :func:`required_steps_for_epoch` — steps needed for one full epoch;
* :func:`compute_coverage` — coverage measured against the ACTUAL training
  set (not against a denominator that includes the held-out tail);
* :func:`evaluate_compliance` — the verdict for one adapter directory;
* :func:`assert_publishable` — raises :class:`PolicyViolation` when an
  adapter does not satisfy the policy.

Two defects this module also fixes:

1. **The coverage denominator was wrong.** The old formula was
   ``actual_steps * 8 / dataset_total`` where ``dataset_total`` included the
   1 000-dialogue held-out tail that was never trained on, so a run that
   covered 101 % of the real training set reported "100 %" while a run that
   covered exactly one real epoch reported "98.93 %". Coverage is now
   computed against the number of dialogues actually fed to the trainer.

2. **The policy's own step count was unsatisfiable.** Requiring
   ``actual_steps == ceil(total_dialogues / 8)`` while simultaneously
   subtracting the holdout and the eval split is contradictory: one real
   epoch over the trainable set is 21 420 steps, not 21 652. The canonical
   number is now DERIVED from the dataset instead of hardcoded, and
   :func:`canonical_full_run` returns the exact command to run.

3. **A capped sample pool must not look like a full run.** ``--samples`` /
   a profile file can silently shrink the training pool, after which
   coverage measured over the shrunk pool reads 100 % and the adapter is
   published. :func:`evaluate_compliance` now cross-checks ``max_samples``
   against ``dataset_total_dialogues``: a run whose sample pool was capped
   below the full corpus is never compliant, exactly like a partial epoch.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The trainer's effective batch size: per_device_train_batch_size (2) x
# gradient_accumulation_steps (4). Kept here so the policy and the code
# cannot drift apart silently.
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
EFFECTIVE_BATCH_SIZE = PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS

# Coverage threshold required by the binding policy.
REQUIRED_COVERAGE_PCT = 100.0

# The canonical held-out tail reserved for honest benchmarks.
CANONICAL_HOLDOUT_TAIL = 1000


class PolicyViolation(RuntimeError):
    """Raised when an adapter may not be published under the binding policy."""


@dataclass
class ComplianceReport:
    """Verdict for one adapter directory against the training policy."""

    adapter_id: str
    compliant: bool
    reasons: list[str] = field(default_factory=list)
    actual_steps: int | None = None
    required_steps: int | None = None
    coverage_pct: float | None = None
    train_dialogues: int | None = None
    has_meta: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "compliant": self.compliant,
            "reasons": list(self.reasons),
            "actual_steps": self.actual_steps,
            "required_steps": self.required_steps,
            "corpus_coverage_pct": self.coverage_pct,
            "train_dialogues": self.train_dialogues,
            "has_training_meta": self.has_meta,
        }


def effective_batch_size() -> int:
    """The trainer's effective batch size (dialogues consumed per step)."""
    return EFFECTIVE_BATCH_SIZE


def required_steps_for_epoch(train_dialogues: int) -> int:
    """Optimizer steps needed to cover ``train_dialogues`` once."""
    if train_dialogues <= 0:
        return 0
    return math.ceil(train_dialogues / EFFECTIVE_BATCH_SIZE)


def trainable_dialogues(
    total_dialogues: int,
    holdout_tail: int = 0,
    eval_frac: float = 0.0,
    max_samples: int | None = None,
) -> int:
    """Number of dialogues actually fed to the trainer.

    Mirrors the order of operations in ``batch_train_zoo.py``:
    the held-out tail is removed first, then the ``max_samples`` cap is
    applied, then the eval split is carved out of what remains.
    """
    remaining = total_dialogues
    if holdout_tail > 0:
        # A holdout at least as large as the corpus reserves NOTHING to
        # train on. The old ``remaining > holdout_tail`` guard silently
        # kept every row (the whole "holdout" trained on) — fail closed.
        if remaining <= holdout_tail:
            return 0
        remaining -= holdout_tail
    if max_samples is not None and max_samples > 0 and remaining > max_samples:
        remaining = max_samples
    if eval_frac > 0:
        remaining = int(remaining * (1.0 - eval_frac))
    return max(0, remaining)


def compute_coverage(actual_steps: int, train_dialogues: int) -> float:
    """Percentage of the ACTUAL training set covered by ``actual_steps``.

    The denominator is the number of dialogues the trainer saw, not the
    corpus size including the held-out tail.
    """
    if train_dialogues <= 0:
        return 0.0
    seen = actual_steps * EFFECTIVE_BATCH_SIZE
    return round(min(100.0, seen / train_dialogues * 100.0), 2)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_compliance(
    adapter_dir: str | Path,
    *,
    required_coverage_pct: float = REQUIRED_COVERAGE_PCT,
    dataset_path: str | Path | None = None,
) -> ComplianceReport:
    """Assess one adapter directory against the binding training policy.

    Fail-closed provenance: a final adapter must carry the full set of
    run-defining fields (sample cap, dataset identity, holdout size,
    eval fraction) and a trainer log consistent with the claimed step
    count. Self-reported ``actual_steps`` alone — verified against
    nothing — certifies editable JSON, not a training run. When
    ``dataset_path`` is given, the recorded dataset SHA-256 must match
    that file exactly.
    """
    path = Path(adapter_dir)
    adapter_id = path.name
    report = ComplianceReport(adapter_id=adapter_id, compliant=False)

    meta_path = path / "training_meta.json"
    if not meta_path.exists():
        report.reasons.append(
            "no training_meta.json — the adapter has no recorded training provenance "
            "(legacy/pilot checkpoint, never a full-corpus run)"
        )
        return report

    report.has_meta = True
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.reasons.append(f"training_meta.json is unreadable: {exc}")
        return report

    # --- Mandatory provenance fields (no legacy fallback) -------------------
    if not isinstance(meta.get("max_samples"), int):
        report.reasons.append("training_meta.json has no integer 'max_samples' — the sample-cap proof is missing")
    if not isinstance(meta.get("dataset_total_dialogues"), int):
        report.reasons.append("training_meta.json has no integer 'dataset_total_dialogues'")
    if not isinstance(meta.get("holdout_tail_dialogues"), int):
        report.reasons.append("training_meta.json has no integer 'holdout_tail_dialogues'")
    if not isinstance(meta.get("eval_frac"), (int, float)):
        report.reasons.append("training_meta.json has no numeric 'eval_frac'")
    dataset_sha = meta.get("dataset_sha256")
    if not (isinstance(dataset_sha, str) and re.fullmatch(r"[0-9a-f]{64}", dataset_sha)):
        report.reasons.append("training_meta.json has no valid 'dataset_sha256' (64-char hex)")
    elif dataset_path is not None:
        ds_path = Path(dataset_path)
        if not ds_path.is_file():
            report.reasons.append(f"dataset file not found for provenance verification: {ds_path}")
        elif _sha256_file(ds_path) != dataset_sha:
            report.reasons.append("dataset_sha256 mismatch: training_meta does not describe this dataset file")

    actual_steps = meta.get("actual_steps")
    if not isinstance(actual_steps, int):
        report.reasons.append("training_meta.json has no integer 'actual_steps'")
        return report
    report.actual_steps = actual_steps

    # Prefer the explicitly recorded trainable size; fall back to the
    # corpus size minus the holdout (and the sample cap, if one was set).
    train_dialogues = meta.get("train_dialogues")
    if not isinstance(train_dialogues, int) or train_dialogues <= 0:
        total = meta.get("dataset_total_dialogues")
        holdout = meta.get("holdout_tail_dialogues")
        eval_frac = meta.get("eval_frac")
        max_samples = meta.get("max_samples")
        if isinstance(total, int):
            train_dialogues = trainable_dialogues(
                total,
                holdout_tail=holdout if isinstance(holdout, int) else 0,
                max_samples=max_samples if isinstance(max_samples, int) else None,
                eval_frac=eval_frac if isinstance(eval_frac, (int, float)) else 0.0,
            )
    if not isinstance(train_dialogues, int) or train_dialogues <= 0:
        report.reasons.append("cannot determine the number of trainable dialogues")
        return report
    report.train_dialogues = train_dialogues

    required = required_steps_for_epoch(train_dialogues)
    report.required_steps = required

    coverage = compute_coverage(actual_steps, train_dialogues)
    report.coverage_pct = coverage

    if actual_steps < required:
        report.reasons.append(
            f"partial epoch: {actual_steps} steps < {required} required for one full epoch "
            f"over {train_dialogues} trainable dialogues"
        )
    if coverage < required_coverage_pct:
        report.reasons.append(f"corpus coverage {coverage:.2f}% < {required_coverage_pct:.2f}% required")

    # A capped sample pool is a shrunk run, not a full run: coverage over the
    # shrunk pool would read 100 % while most of the corpus was never seen.
    # The canonical full run passes --samples 200000, which is above the
    # corpus size and therefore never caps anything; a capping value is a
    # deliberate reduction of the training set and disqualifies the adapter.
    max_samples = meta.get("max_samples")
    dataset_total = meta.get("dataset_total_dialogues")
    if isinstance(max_samples, int) and isinstance(dataset_total, int):
        effective_pool = trainable_dialogues(
            dataset_total,
            holdout_tail=meta.get("holdout_tail_dialogues")
            if isinstance(meta.get("holdout_tail_dialogues"), int)
            else 0,
        )
        if effective_pool > max_samples:
            report.reasons.append(
                f"sample pool capped: max_samples={max_samples} < {effective_pool} dialogues "
                "available after the held-out tail — the run did not cover the full corpus"
            )

    # A wall-clock budget means the run was stopped early by definition.
    time_budget = meta.get("time_budget_hours")
    if time_budget is not None and time_budget > 0:
        report.reasons.append(
            f"run was time-boxed (time_budget_hours={time_budget}); a time-boxed run is "
            "never a final adapter under the binding policy"
        )

    # Trainer-state cross-check: the recorded step count must be consistent
    # with the training log the run actually produced. Logging cadence for
    # full runs is 25 steps, so a small tail gap is normal; a log ending
    # far before the claimed steps (or beyond them) contradicts the meta.
    log_path = path / "training_log.jsonl"
    if not log_path.is_file():
        report.reasons.append("no training_log.jsonl — trainer-state provenance missing")
    else:
        try:
            logged_steps = [
                int(json.loads(line)["step"])
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            logged_steps = []
            report.reasons.append("training_log.jsonl is unreadable")
        if logged_steps:
            max_logged_step = max(logged_steps)
            if max_logged_step > actual_steps or actual_steps - max_logged_step > 500:
                report.reasons.append(
                    f"training log contradicts actual_steps={actual_steps} (max logged step {max_logged_step})"
                )

    report.compliant = not report.reasons
    return report


def assert_publishable(
    adapter_dir: str | Path,
    *,
    required_coverage_pct: float = REQUIRED_COVERAGE_PCT,
    dataset_path: str | Path | None = None,
) -> None:
    """Raise :class:`PolicyViolation` unless the adapter satisfies the policy.

    Call this immediately before uploading an adapter, adding it to the
    registry, or writing its model card.
    """
    report = evaluate_compliance(adapter_dir, required_coverage_pct=required_coverage_pct, dataset_path=dataset_path)
    if not report.compliant:
        detail = "; ".join(report.reasons)
        raise PolicyViolation(
            f"adapter '{report.adapter_id}' does not satisfy the training policy: {detail}. "
            "Partial or time-boxed runs must not be published as final adapters."
        )


def is_publishable(
    adapter_dir: str | Path,
    *,
    required_coverage_pct: float = REQUIRED_COVERAGE_PCT,
    dataset_path: str | Path | None = None,
) -> bool:
    """Non-raising variant of :func:`assert_publishable`."""
    return evaluate_compliance(
        adapter_dir, required_coverage_pct=required_coverage_pct, dataset_path=dataset_path
    ).compliant


def canonical_full_run(
    total_dialogues: int,
    *,
    holdout_tail: int = CANONICAL_HOLDOUT_TAIL,
    eval_frac: float = 0.005,
    adapter_id: str = "<id>",
) -> dict[str, Any]:
    """The canonical full-corpus run for the current corpus size.

    The step count is DERIVED from the dataset (one full epoch over the
    trainable set) instead of being hardcoded, so it stays correct when the
    corpus grows.
    """
    trainable = trainable_dialogues(total_dialogues, holdout_tail=holdout_tail, eval_frac=eval_frac)
    steps = required_steps_for_epoch(trainable)
    # 200 000 exceeds the current corpus size, so the sample pool is never
    # actually capped; the value exists only as an explicit "no cap" marker.
    samples = 200_000
    if trainable > samples:
        samples = trainable
    return {
        "adapter_id": adapter_id,
        "total_dialogues": total_dialogues,
        "holdout_tail": holdout_tail,
        "eval_frac": eval_frac,
        "trainable_dialogues": trainable,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "required_steps": steps,
        "samples": samples,
        "command": (
            f"python -m ricc.lora.batch_train_zoo --only {adapter_id} --profile full "
            f"--samples {samples} --steps {steps} --eval-frac {eval_frac} "
            f"--holdout-tail {holdout_tail} --seed 42 --force --keep-checkpoints --no-upload"
        ),
    }
