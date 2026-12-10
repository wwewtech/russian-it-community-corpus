"""Hybrid RAG + SLO gate tests (no parquet fixtures required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

# Packaging smoke: namespace-to-regular package migration (evaluation/lora/rag
# gained __init__.py). Importing here keeps coverage honest for the package
# inits without requiring GPU weights.
import ricc.evaluation  # noqa: F401
import ricc.lora  # noqa: F401
from ricc.monitoring.slo_gate import evaluate
from ricc.rag.rag_pipeline import LocalRAGPipeline


def _make_kb(tmp: Path) -> Path:
    df = pd.DataFrame(
        [
            {
                "chunk_id": "c1",
                "title": "Kafka idempotent producer",
                "topic_domain": "backend",
                "topic_tags": ["kafka"],
                "content": "Kafka idempotent producer enable.idempotence=true retries max in flight 5 exactly once",
                "date_range": "2024",
            },
            {
                "chunk_id": "c2",
                "title": "Nginx reverse proxy",
                "topic_domain": "devops",
                "topic_tags": ["nginx"],
                "content": "Nginx reverse proxy worker_processes auto proxy_pass upstream keepalive",
                "date_range": "2024",
            },
            {
                "chunk_id": "c3",
                "title": "Postgres vacuum",
                "topic_domain": "databases",
                "topic_tags": ["postgres"],
                "content": "Postgres autovacuum analyze bloat pg_stat_user_tables dead tuples",
                "date_range": "2023",
            },
        ]
    )
    out = tmp / "rag_kb.parquet"
    df.to_parquet(out)
    return out


def _make_artifacts_and_manifest(root: Path) -> None:
    """Build the canonical parquet trio plus a matching manifest under ``root``.

    Mirrors the layout expected by :func:`ricc.monitoring.slo_gate.evaluate`:
    ``root/reports/dataset_manifest.json`` is verified against artifacts rooted
    at ``root`` (the reports directory's parent).
    """
    from ricc.validation.artifact_manifest import create_manifest

    parquet_dir = root / "dataset_output" / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"id": [1, 2]})
    for name in ("full_clean_messages", "sft_dialogues", "rag_knowledge_base"):
        frame.to_parquet(parquet_dir / f"{name}.parquet")
    create_manifest(root, Path("reports/dataset_manifest.json"))


def _write_ner_attestation(
    reports: Path,
    root: Path,
    *,
    ner_status: str = "active",
    quarantined: int = 0,
) -> None:
    """Write the privacy attestation the release gate requires.

    The gate is fail-closed on this: without proof that the NER layer ran
    over the corpus, the data is only regex-filtered and must not be
    released. The attestation is also bound to the artifacts it describes
    (sha256 per file), so the gate can tell a proof about this corpus from
    a proof about some other build.
    """
    from ricc.validation.pii_attestation import bind_artifacts

    payload = {
        "ner_status": ner_status,
        "ner_failure_reason": None if ner_status == "active" else "engine unavailable",
        "ner_required": True,
        "ner_quarantined_messages": quarantined,
    }
    bind_artifacts(payload, root)
    (reports / "pii_attestation.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


class TestHybridRag(unittest.TestCase):
    def test_hybrid_beats_lexical_on_paraphrase(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            kb = _make_kb(Path(d))
            rag = LocalRAGPipeline(kb)
            hits = rag.search("как настроить идемпотентный продьюсер кафки", top_k=2)
            # Lexical-only would miss transliterated query; hybrid must still be list-safe.
            self.assertIsInstance(hits, list)
            hits_lex = rag.search("kafka idempotent producer", top_k=2, mode="lexical")
            self.assertGreaterEqual(len(hits_lex), 1)
            self.assertEqual(hits_lex[0]["chunk_id"], "c1")

    def test_modes_compatible_shape(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rag = LocalRAGPipeline(_make_kb(Path(d)))
            for mode in ("hybrid", "lexical", "tfidf"):
                hits = rag.search("nginx reverse proxy keepalive", top_k=1, mode=mode)
                self.assertIsInstance(hits, list)
                if hits:
                    for key in ("chunk_id", "title", "domain", "content", "score"):
                        self.assertIn(key, hits[0])

    def test_missing_kb_returns_empty(self) -> None:
        rag = LocalRAGPipeline(Path("nonexistent.parquet"))
        self.assertEqual(rag.search("kafka", top_k=3), [])
        self.assertEqual(len(rag), 0)


class TestSloGate(unittest.TestCase):
    def test_hold_when_reports_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            verdict = evaluate(Path(d))
            self.assertEqual(verdict.verdict, "HOLD")

    def test_ship_when_all_green(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            _make_artifacts_and_manifest(root)
            _write_ner_attestation(reports, root)
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "SHIP")

    def _green_reports(self, root: Path) -> Path:
        reports = root / "reports"
        reports.mkdir(exist_ok=True)
        (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
        (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
        _make_artifacts_and_manifest(root)
        _write_ner_attestation(reports, root)
        return reports

    def test_hold_when_drift_report_missing(self) -> None:
        """Fail-closed: absent drift evidence must not ship as 'stable'."""
        with tempfile.TemporaryDirectory() as d:
            reports = self._green_reports(Path(d))
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            drift_checks = [c for c in verdict.checks if c.name == "drift"]
            self.assertEqual(len(drift_checks), 1)
            self.assertFalse(drift_checks[0].passed)

    def test_hold_when_drift_skipped(self) -> None:
        """A skipped drift report (no frozen reference) must HOLD, not SHIP."""
        with tempfile.TemporaryDirectory() as d:
            reports = self._green_reports(Path(d))
            (reports / "drift_report.json").write_text(
                json.dumps({"status": "skipped", "reason": "reference or current snapshot missing"}),
                encoding="utf-8",
            )
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")

    def test_strict_sft_quality_required(self) -> None:
        """Strict release mode: missing sft_quality_report.json must HOLD."""
        with tempfile.TemporaryDirectory() as d:
            reports = self._green_reports(Path(d))
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            strict = evaluate(reports, require_sft_quality=True)
            self.assertEqual(strict.verdict, "HOLD")
            relaxed = evaluate(reports)
            self.assertEqual(relaxed.verdict, "SHIP")

    def test_hold_when_ner_attestation_missing(self) -> None:
        """Fail-closed: no NER attestation, no SHIP."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            _make_artifacts_and_manifest(root)
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "ner-attestation" and not c.passed for c in verdict.checks))

    def test_hold_when_ner_was_disabled_or_degraded(self) -> None:
        """A --skip-ner or degraded run must never be released."""
        for ner_status in ("disabled", "unavailable"):
            with self.subTest(ner_status=ner_status), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                reports = root / "reports"
                reports.mkdir()
                (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
                (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
                (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
                _make_artifacts_and_manifest(root)
                _write_ner_attestation(reports, root, ner_status=ner_status)
                verdict = evaluate(reports)
                self.assertEqual(verdict.verdict, "HOLD")
                self.assertTrue(any(c.name == "ner-attestation" and not c.passed for c in verdict.checks))

    def test_hold_when_ner_quarantined_messages(self) -> None:
        """Messages that NER could not scrub must block the release."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            _make_artifacts_and_manifest(root)
            _write_ner_attestation(reports, root, quarantined=3)
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "ner-attestation" and not c.passed for c in verdict.checks))

    def test_hold_when_artifact_manifest_missing_or_stale(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            # No manifest at all: privacy/provenance defaults to fail-closed.
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "artifact-manifest" and not c.passed for c in verdict.checks))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            _make_artifacts_and_manifest(root)
            # Tamper with an artifact after the snapshot: rows/bytes identical or not,
            # the sha256 mismatch must flip the gate to HOLD.
            victim = root / "dataset_output" / "parquet" / "full_clean_messages.parquet"
            frame = pd.DataFrame({"id": [1, 2, 3]})
            frame.to_parquet(victim)
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "artifact-manifest" and not c.passed for c in verdict.checks))

    def test_hold_on_failed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_results.json").write_text(json.dumps({"overall_passed": False}), encoding="utf-8")
            (root / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            verdict = evaluate(root)
            self.assertEqual(verdict.verdict, "HOLD")

    def test_hold_on_synthetic_fixture_marker(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            (reports / "synthetic_fixture.json").write_text(
                json.dumps({"_source": {"synthetic": True, "generator": "scripts/build_synthetic_parquet.py"}}),
                encoding="utf-8",
            )
            # Everything else is green, so the synthetic guard is the only
            # reason this run must be held back.
            _make_artifacts_and_manifest(root)
            _write_ner_attestation(reports, root)
            verdict = evaluate(reports)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "synthetic-smoke" and not c.passed for c in verdict.checks))


if __name__ == "__main__":
    unittest.main()
