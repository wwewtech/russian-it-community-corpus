"""
Prefect orchestration for the RICC data platform.

Wraps the curation pipeline stages as Prefect tasks so the platform can be
scheduled/observed by a real orchestrator (retries, caching, UI, logs) —
the senior-review "senior-level data platform" item alongside DVC and
drift monitoring.

Design notes:
* Prefect is an OPTIONAL dependency. When it is not installed the module
  degrades gracefully: the same stage functions run sequentially with
  plain status dicts, so `make orchestrate` works everywhere and CI does
  not need Prefect.
* Every task returns a status dict {"task": ..., "status": ..., ...} and
  never raises past the flow boundary — a failed validation must not
  abort the audit report generation.
"""

from __future__ import annotations

import logging
import os
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast, overload

logger = logging.getLogger(__name__)

# The Prefect decorators are typed generically so that `mypy --strict`
# does not treat every decorated stage as an untyped function. Without
# this, `prefect_flow` was the one module excluded from the strict gate
# (it has always been optional-dependency code, and the stubs were
# untyped). The stubs are now fully typed instead.
_F = TypeVar("_F", bound=Callable[..., Any])

try:  # Prefect is optional; see module docstring.
    from prefect import flow as _prefect_flow
    from prefect import get_run_logger as _prefect_get_run_logger
    from prefect import task as _prefect_task

    HAS_PREFECT = True
except ImportError:  # pragma: no cover - exercised only without prefect
    HAS_PREFECT = False


class _Decorator(Protocol):
    """Typing for the Prefect ``@task`` / ``@flow`` decorators.

    Prefect ships no type stubs, so the decorators are typed as returning
    the decorated function unchanged. Without this, mypy reports every
    decorated stage as an "untyped decorator" and the module has to be
    excluded from the strict gate.

    The overloads cover both call styles used in this module:
    ``@task`` (bare) and ``@task(name=..., retries=...)`` (configured).
    """

    @overload
    def __call__(self, fn: _F) -> _F: ...

    @overload
    def __call__(self, **kwargs: Any) -> Callable[[_F], _F]: ...


if HAS_PREFECT:
    task = cast("_Decorator", _prefect_task)
    flow = cast("_Decorator", _prefect_flow)
    get_run_logger = cast("Callable[[], Any]", _prefect_get_run_logger)
else:

    def task(*args: Any, **kwargs: Any) -> Any:
        """No-op stand-in for prefect.task when Prefect is absent."""

        def decorator(fn: _F) -> _F:
            return fn

        # Support both @task and @task(...)
        if args and callable(args[0]):
            return args[0]
        return decorator

    def flow(*args: Any, **kwargs: Any) -> Any:
        """No-op stand-in for prefect.flow when Prefect is absent."""

        def decorator(fn: _F) -> _F:
            return fn

        if args and callable(args[0]):
            return args[0]
        return decorator

    def get_run_logger() -> logging.Logger:
        return logger


# ---------------------------------------------------------------------------
# Stage tasks
# ---------------------------------------------------------------------------


@task(name="curate-corpus", retries=1, retry_delay_seconds=30)
def task_run_pipeline(pipeline_factory: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Run the full end-to-end curation pipeline (MasterDataPipeline)."""
    log = get_run_logger()
    try:
        if pipeline_factory is None:
            from ricc.pipeline import MasterDataPipeline

            pipeline_factory = MasterDataPipeline
        summary = pipeline_factory().run_all()
        return {"task": "curate-corpus", "status": "completed", "summary": summary}
    except Exception as exc:
        log.error("curate-corpus failed: %s\n%s", exc, traceback.format_exc())
        return {"task": "curate-corpus", "status": "failed", "error": str(exc)}


@task(name="validate-dataset")
def task_validate_dataset(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate dataset schema, JSONL integrity, and zero-PII leakage."""
    log = get_run_logger()
    try:
        from ricc.settings import settings
        from ricc.validation.validator import DatasetValidator

        validator = DatasetValidator(Path(output_dir) if output_dir else settings.OUTPUT_DIR)
        result = validator.validate_all()
        overall_passed = result.get("overall_passed", False)
        # The task status must reflect the gate verdict, not merely that
        # the function returned: callers gating on status alone would
        # otherwise treat a failed validation as success.
        return {
            "task": "validate-dataset",
            "status": "completed" if overall_passed else "failed",
            "overall_passed": overall_passed,
            "result": result,
        }
    except Exception as exc:
        log.error("validate-dataset failed: %s", exc)
        return {"task": "validate-dataset", "status": "failed", "error": str(exc)}


@task(name="probabilistic-pii-audit")
def task_probabilistic_pii_audit(
    parquet_path: str | Path | None = None,
    report_path: str | Path | None = None,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Run the stratified probabilistic PII audit with confidence bounds.

    ``sample_size=None`` means "use the configured value"
    (``settings.pii_audit.sample_size``, loaded from params.yaml).
    """
    log = get_run_logger()
    try:
        from ricc.settings import settings
        from ricc.validation.probabilistic_audit import ProbabilisticPIIAuditor

        path = Path(parquet_path) if parquet_path else settings.PARQUET_OUTPUT_DIR / "full_clean_messages.parquet"
        kwargs = {"sample_size": sample_size} if sample_size is not None else {}
        report = ProbabilisticPIIAuditor(path).run_audit(**kwargs)
        out = Path(report_path) if report_path else settings.REPORTS_DIR / "probabilistic_pii_audit.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        import json

        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        verdict = report.get("verdict")
        # Only a PASSED verdict is a completed gate; SKIPPED_*/FAILED and
        # LEAKS_DETECTED are failures even when the report was written.
        return {
            "task": "probabilistic-pii-audit",
            "status": "completed" if verdict == "PASSED" else "failed",
            "verdict": verdict,
            "report_path": str(out),
        }
    except Exception as exc:
        log.error("probabilistic-pii-audit failed: %s", exc)
        return {"task": "probabilistic-pii-audit", "status": "failed", "error": str(exc)}


@task(name="drift-monitoring")
def task_drift_monitoring(
    reference_path: str | Path | None = None,
    current_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare the current corpus snapshot against the reference snapshot."""
    log = get_run_logger()
    try:
        import pandas as pd

        from ricc.monitoring.drift import DatasetDriftMonitor
        from ricc.settings import settings

        # Explicit reference (argument or RICC_DRIFT_REFERENCE, mirroring
        # scripts/run_drift_monitoring.py) wins over the frozen default.
        explicit_ref = reference_path or os.environ.get("RICC_DRIFT_REFERENCE")
        ref = (
            Path(explicit_ref)
            if explicit_ref
            else settings.PARQUET_OUTPUT_DIR / "full_clean_messages_reference.parquet"
        )
        cur = Path(current_path) if current_path else settings.PARQUET_OUTPUT_DIR / "full_clean_messages.parquet"
        if not explicit_ref and not ref.exists():
            # Never silently compare the corpus to an identical copy of itself:
            # a routine full snapshot pairwise check means "no temporal data",
            # not "the dataset is verifiably stable". Opt-in via an explicit
            # reference path if same-snapshot analysis is deliberately wanted.
            return {
                "task": "drift-monitoring",
                "status": "skipped",
                "note": (f"no frozen temporal reference snapshot: {ref}; set reference_path or RICC_DRIFT_REFERENCE"),
                "reference_path": str(ref),
                "current_path": str(cur),
            }
        if not ref.exists() or not cur.exists():
            return {
                "task": "drift-monitoring",
                "status": "skipped",
                "note": f"snapshot missing: ref={ref.exists()} cur={cur.exists()}",
            }
        monitor = DatasetDriftMonitor(pd.read_parquet(ref), pd.read_parquet(cur))
        report = monitor.run()
        out = Path(report_path) if report_path else settings.REPORTS_DIR / "drift_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        import json

        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if Path(ref).resolve() == Path(cur).resolve():
            # An explicitly supplied same-file reference remains useful for
            # regression/self-checks, but may NOT be sold as temporal drift.
            report["analysis_scope"] = "same_snapshot_regression_only"
        else:
            report["analysis_scope"] = "temporal_snapshots"
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "task": "drift-monitoring",
            "status": "completed",
            "overall_verdict": report["overall_verdict"],
            "report_path": str(out),
        }
    except Exception as exc:
        log.error("drift-monitoring failed: %s", exc)
        return {"task": "drift-monitoring", "status": "failed", "error": str(exc)}


# ---------------------------------------------------------------------------
# Flow
# ---------------------------------------------------------------------------


@flow(name="ricc-curation-platform", log_prints=True)
def curate_corpus_flow(
    pipeline_factory: Callable[[], Any] | None = None,
    output_dir: str | Path | None = None,
    parquet_path: str | Path | None = None,
    reference_drift_path: str | Path | None = None,
    current_drift_path: str | Path | None = None,
    audit_report_path: str | Path | None = None,
    drift_report_path: str | Path | None = None,
    audit_sample_size: int | None = None,
    run_pipeline: bool = True,
) -> dict[str, Any]:
    """Full platform flow: curate -> validate -> probabilistic audit -> drift.

    Returns a dict of per-task statuses so callers (Makefile, CI, Prefect UI)
    can gate on individual stages.
    """
    results: dict[str, Any] = {}
    if run_pipeline:
        results["curate-corpus"] = task_run_pipeline(pipeline_factory)
    results["validate-dataset"] = task_validate_dataset(output_dir)
    results["probabilistic-pii-audit"] = task_probabilistic_pii_audit(
        parquet_path=parquet_path, report_path=audit_report_path, sample_size=audit_sample_size
    )
    results["drift-monitoring"] = task_drift_monitoring(
        reference_path=reference_drift_path, current_path=current_drift_path, report_path=drift_report_path
    )
    return results


def run_flow(**kwargs: Any) -> dict[str, Any]:
    """Entry point for `make orchestrate` — works with or without Prefect."""
    return curate_corpus_flow(**kwargs)
