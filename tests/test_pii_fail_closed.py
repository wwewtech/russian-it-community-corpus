"""
Fail-closed privacy tests for the NER scrubber, the deep anonymizer and the
red-team audit.

These lock in the behaviour that a broken, degraded or disabled NER layer
must never produce a publishable, "Zero-PII certified" artifact:

* an unusable NER engine raises instead of degrading to regex-only;
* a per-message NER failure raises or quarantines the message instead of
  returning the original text as if it had been scrubbed;
* an unaudited corpus is never reported as Zero-PII cleared;
* Telegram handles and private invite links count towards the leak verdict.
"""

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

from ricc.ingestion.schema import NormalizedMessage
from ricc.pii.deep_anonymizer import DeepPIIAnonymizer
from ricc.pii.ner_scrubber import (
    NERPIIScrubber,
    NERScrubError,
    NERUnavailableError,
)
from ricc.validation.pii_attestation import verify_attestation, write_attestation
from ricc.validation.pii_redteam import RedTeamPIIAuditor


class _ExplodingNer:
    """A NER engine whose per-message scrub always fails."""

    enabled = True
    status = "active"
    failure_reason = None

    def scrub(self, text):
        raise NERScrubError("model failure")


def _msg(msg_id: int, text: str) -> NormalizedMessage:
    return NormalizedMessage(
        msg_id=msg_id,
        chat_id=1,
        chat_name="test_chat",
        timestamp=datetime(2024, 1, 1, 12, 0, 0),
        unixtime=1700000000,
        author_raw="Иван",
        author_id_raw="42",
        text_raw=text,
    )


class TestNERFailClosed(unittest.TestCase):
    def test_unavailable_engine_raises_in_strict_mode(self) -> None:
        with mock.patch.dict(sys.modules, {"natasha": None}), self.assertRaises(NERUnavailableError):
            NERPIIScrubber()

    def test_unavailable_engine_is_recorded_in_lenient_mode(self) -> None:
        with mock.patch.dict(sys.modules, {"natasha": None}):
            scrubber = NERPIIScrubber(strict=False)
        self.assertFalse(scrubber.enabled)
        self.assertEqual(scrubber.status, "unavailable")
        self.assertTrue(scrubber.failure_reason)

    def test_engine_reports_active_when_initialised(self) -> None:
        scrubber = NERPIIScrubber()
        self.assertTrue(scrubber.enabled)
        self.assertEqual(scrubber.status, "active")
        self.assertIsNone(scrubber.failure_reason)


class TestAnonymizerFailClosed(unittest.TestCase):
    def test_ner_failure_blocks_the_export_in_fail_closed_mode(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        anonymizer.ner_scrubber = _ExplodingNer()
        with self.assertRaises(NERScrubError):
            anonymizer.anonymize_message(_msg(1, "Встретился с Иваном в Казани"))

    def test_ner_failure_quarantines_the_message_in_quarantine_mode(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False, require_ner=False)
        anonymizer.ner_scrubber = _ExplodingNer()
        result = anonymizer.anonymize_message(_msg(1, "Встретился с Иваном в Казани"))
        self.assertIsNone(result)
        self.assertEqual(anonymizer.stats["ner_quarantined_messages"], 1)
        self.assertEqual(anonymizer.stats["messages_processed"], 0)

    def test_quarantined_message_is_not_yielded(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False, require_ner=False)
        anonymizer.ner_scrubber = _ExplodingNer()
        messages = [_msg(1, "первое"), _msg(2, "второе")]
        self.assertEqual(list(anonymizer.process_stream(messages)), [])

    def test_disabling_ner_marks_the_run_as_not_publishable(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        anonymizer.disable_ner("disabled via --skip-ner")
        self.assertEqual(anonymizer.ner_status, "disabled")
        self.assertIsNone(anonymizer.ner_scrubber)

    def test_stats_summary_carries_the_ner_attestation(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        summary = anonymizer.get_stats_summary()
        self.assertEqual(summary["ner_status"], "disabled")
        self.assertEqual(summary["ner_quarantined_messages"], 0)
        self.assertIn("ner_failure_reason", summary)
        self.assertIn("ner_required", summary)


class TestRedTeamFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _parquet(self, rows: list[dict]) -> Path:
        path = Path(self.temp_dir.name) / "synthetic.parquet"
        pd.DataFrame(rows).to_parquet(path)
        return path

    def _empty_parquet(self) -> Path:
        path = Path(self.temp_dir.name) / "empty.parquet"
        pd.DataFrame(
            {
                "text_clean": pd.Series(dtype="str"),
                "chat_name": pd.Series(dtype="str"),
                "chat_id": pd.Series(dtype="int64"),
            }
        ).to_parquet(path)
        return path

    def test_handles_and_invite_links_count_as_leaks(self) -> None:
        path = self._parquet(
            [
                {
                    "text_clean": "Напиши @ivan_petrov или по ссылке t.me/+AbCdEf123",
                    "chat_name": "community_node_01",
                    "chat_id": 1,
                }
            ]
        )
        res = RedTeamPIIAuditor(path).audit_production_parquet()
        breakdown = res["leak_breakdown"]
        self.assertGreaterEqual(breakdown.get("user_mentions", 0), 1)
        self.assertGreaterEqual(breakdown.get("private_invites", 0), 1)
        self.assertFalse(res["automated_check_passed"])
        self.assertFalse(res["zero_pii_cleared"])

    def test_empty_dataset_is_skipped_not_cleared(self) -> None:
        res = RedTeamPIIAuditor(self._empty_parquet()).audit_production_parquet()
        self.assertEqual(res["status"], "SKIPPED")
        self.assertEqual(res["sampled_messages_audited"], 0)
        self.assertFalse(res["zero_pii_cleared"])
        self.assertFalse(res["automated_check_passed"])

    def test_certificate_is_not_verified_for_an_unaudited_corpus(self) -> None:
        auditor = RedTeamPIIAuditor(Path(self.temp_dir.name) / "missing.parquet")
        out = Path(self.temp_dir.name) / "cert.json"
        cert = json.loads(auditor.generate_audit_certificate(out).read_text(encoding="utf-8"))
        self.assertEqual(cert["verification_status"], "NOT_VERIFIED")
        self.assertEqual(cert["production_parquet_audit"]["status"], "SKIPPED")
        self.assertIn("verdict_reason", cert)

    def test_certificate_passes_for_a_clean_audited_corpus(self) -> None:
        path = self._parquet(
            [
                {
                    "text_clean": "Обсуждаем архитектуру микросервисов и очереди сообщений.",
                    "chat_name": "community_node_01",
                    "chat_id": 1,
                }
            ]
        )
        auditor = RedTeamPIIAuditor(path)
        out = Path(self.temp_dir.name) / "cert_clean.json"
        cert = json.loads(auditor.generate_audit_certificate(out).read_text(encoding="utf-8"))
        self.assertEqual(cert["ner_status"], "active")
        self.assertEqual(cert["verification_status"], "PASSED")


class TestPrivacyAttestation(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.reports = Path(self.temp_dir.name) / "reports"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_attestation_roundtrip(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        anonymizer.disable_ner("disabled via --skip-ner")
        path = write_attestation(anonymizer, self.reports)
        self.assertTrue(path.is_file())
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["ner_status"], "disabled")
        ok, detail = verify_attestation(self.reports)
        self.assertFalse(ok)
        self.assertIn("disabled", detail)

    def test_verify_fails_closed_when_attestation_is_missing(self) -> None:
        ok, detail = verify_attestation(self.reports)
        self.assertFalse(ok)
        self.assertIn("missing", detail)

    def test_verify_fails_closed_for_a_malformed_attestation(self) -> None:
        self.reports.mkdir(parents=True, exist_ok=True)
        (self.reports / "pii_attestation.json").write_text("{not json", encoding="utf-8")
        ok, _detail = verify_attestation(self.reports)
        self.assertFalse(ok)

    def test_verify_accepts_an_active_ner_attestation(self) -> None:
        self.reports.mkdir(parents=True, exist_ok=True)
        (self.reports / "pii_attestation.json").write_text(
            json.dumps(
                {
                    "ner_status": "active",
                    "ner_failure_reason": None,
                    "ner_required": True,
                    "ner_quarantined_messages": 0,
                }
            ),
            encoding="utf-8",
        )
        ok, detail = verify_attestation(self.reports)
        self.assertTrue(ok, detail)

    def test_verify_rejects_quarantined_messages(self) -> None:
        self.reports.mkdir(parents=True, exist_ok=True)
        (self.reports / "pii_attestation.json").write_text(
            json.dumps(
                {
                    "ner_status": "active",
                    "ner_failure_reason": None,
                    "ner_required": True,
                    "ner_quarantined_messages": 2,
                }
            ),
            encoding="utf-8",
        )
        ok, detail = verify_attestation(self.reports)
        self.assertFalse(ok)
        self.assertIn("quarantined", detail)


if __name__ == "__main__":
    unittest.main()
