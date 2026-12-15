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
from ricc.validation.pii_attestation import (
    CANONICAL_ARTIFACTS,
    bind_attestation,
    verify_attestation,
    verify_binding,
    write_attestation,
)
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


class TestParallelScrubEquivalence(unittest.TestCase):
    """Parallel scrubbing must be byte-identical to the sequential stream."""

    def _corpus(self) -> list[NormalizedMessage]:
        from datetime import datetime

        def msg(msg_id: int, author: str, author_id: str, text: str) -> NormalizedMessage:
            return NormalizedMessage(
                msg_id=msg_id,
                chat_id=1,
                chat_name="test_chat",
                timestamp=datetime(2024, 1, 1, 12, 0, 0),
                unixtime=1700000000 + msg_id,
                author_raw=author,
                author_id_raw=author_id,
                text_raw=text,
            )

        return [
            msg(1, "Иван Петров", "user1", "Привет, Мария! Почта maria@example.com и телефон +7 999 123-45-67"),
            msg(2, "Мария Сидорова", "user2", "Forwarded from Пётр Николаев: посмотри этот пост про Docker"),
            msg(3, "John Smith", "user3", "Hello Ivan, please check the server at 10.0.0.5 today"),
            msg(4, "Иван Петров", "user1", "Forwarded from Пётр Николаев: ещё один пересланный пост"),
            msg(5, "Мария Сидорова", "user2", "Спасибо, Иван! Всё работает после фикса конфигурации nginx"),
        ]

    @staticmethod
    def _project(messages: list) -> list[tuple[str, str, str]]:
        return [(m.author_id_anon, m.author_anon, m.text_clean) for m in messages]

    def test_parallel_matches_sequential_exactly(self) -> None:
        # >1000 messages so the parallel path (not the sequential fallback)
        # is exercised, including per-chunk stats delta merging.
        base = self._corpus()
        messages = [
            message.model_copy(update={"msg_id": copy_index * 100 + message.msg_id})
            for copy_index in range(400)
            for message in base
        ]
        sequential = DeepPIIAnonymizer(enable_ner=False)
        expected = sequential.process_all(messages)

        parallel = DeepPIIAnonymizer(enable_ner=False)
        actual = parallel.process_all_parallel(messages, workers=2)

        self.assertEqual(self._project(actual), self._project(expected))
        self.assertEqual(dict(parallel.stats), dict(sequential.stats))

    def test_parallel_is_deterministic_across_runs(self) -> None:
        messages = self._corpus()
        first = DeepPIIAnonymizer(enable_ner=False).process_all_parallel(messages, workers=2)
        second = DeepPIIAnonymizer(enable_ner=False).process_all_parallel(messages, workers=3)
        self.assertEqual(self._project(first), self._project(second))

    def test_parallel_consume_drains_input_and_matches(self) -> None:
        """consume=True surrenders the input list (peak = one corpus).

        The drained list must be empty on return and the output identical
        to the sequential stream, stats included.
        """
        base = self._corpus()
        messages = [
            message.model_copy(update={"msg_id": copy_index * 100 + message.msg_id})
            for copy_index in range(300)
            for message in base
        ]
        expected = DeepPIIAnonymizer(enable_ner=False).process_all(list(messages))

        parallel = DeepPIIAnonymizer(enable_ner=False)
        actual = parallel.process_all_parallel(messages, workers=2, consume=True)

        self.assertEqual(messages, [])
        self.assertEqual(self._project(actual), self._project(expected))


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


class TestAttestationBinding(unittest.TestCase):
    """The attestation must be bound to the corpus it describes.

    A release proof that is not bound to the artifacts cannot be told
    apart from a proof about some other build, so the binding is
    verified fail-closed by the release gate and by the publisher.
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.reports = self.root / "reports"
        self.reports.mkdir(parents=True, exist_ok=True)
        self.parquet_dir = self.root / "dataset_output" / "parquet"
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        for name in ("full_clean_messages", "sft_dialogues", "rag_knowledge_base"):
            pd.DataFrame({"id": [1, 2]}).to_parquet(self.parquet_dir / f"{name}.parquet")
        self.attestation = self.reports / "pii_attestation.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_attestation(self) -> None:
        payload = {
            "ner_status": "active",
            "ner_failure_reason": None,
            "ner_required": True,
            "ner_quarantined_messages": 0,
        }
        self.attestation.write_text(json.dumps(payload), encoding="utf-8")

    def test_bind_attestation_records_the_digest_of_every_artifact(self) -> None:
        self._write_attestation()
        path = bind_attestation(self.reports, self.root)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(set(payload["artifacts"]), set(CANONICAL_ARTIFACTS))
        for relative, entry in payload["artifacts"].items():
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertEqual(entry["bytes"], (self.root / relative).stat().st_size)
        ok, detail = verify_binding(self.reports, self.root)
        self.assertTrue(ok, detail)

    def test_verify_binding_fails_closed_for_a_tampered_artifact(self) -> None:
        self._write_attestation()
        bind_attestation(self.reports, self.root)
        victim = self.parquet_dir / "full_clean_messages.parquet"
        raw = bytearray(victim.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        victim.write_bytes(bytes(raw))
        ok, detail = verify_binding(self.reports, self.root)
        self.assertFalse(ok)
        self.assertIn("sha256", detail)

    def test_verify_binding_fails_closed_without_a_binding(self) -> None:
        self._write_attestation()
        ok, detail = verify_binding(self.reports, self.root)
        self.assertFalse(ok)
        self.assertIn("not bound", detail)

    def test_verify_binding_fails_closed_when_the_attestation_is_missing(self) -> None:
        ok, detail = verify_binding(self.reports, self.root)
        self.assertFalse(ok)
        self.assertIn("missing", detail)


class TestAuditDetectorCoverage(unittest.TestCase):
    """Regression tests for detector gaps found by the deep audit (Phase 1)."""

    def test_long_tld_email_is_scrubbed_and_audited(self) -> None:
        from ricc.pii.regex_scrubber import RegexPIIScrubber
        from ricc.validation.probabilistic_audit import find_leaks_in_text

        text = "write to alice@company.technology please"
        scrubbed, stats = RegexPIIScrubber().scrub(text)
        self.assertEqual(stats["emails"], 1)
        self.assertNotIn("alice@company.technology", scrubbed)
        self.assertIn("emails", find_leaks_in_text(text))

    def test_telegram_profile_url_is_scrubbed_and_audited(self) -> None:
        from ricc.pii.regex_scrubber import RegexPIIScrubber
        from ricc.validation.probabilistic_audit import find_leaks_in_text

        text = "see https://t.me/ivan_petrov for details"
        scrubbed, stats = RegexPIIScrubber().scrub(text)
        self.assertEqual(stats["telegram_profiles"], 1)
        self.assertNotIn("ivan_petrov", scrubbed)
        self.assertIn("telegram_profiles", find_leaks_in_text(text))

    def test_private_invite_url_is_not_double_counted_as_profile(self) -> None:
        from ricc.pii.regex_scrubber import RegexPIIScrubber

        scrubbed, stats = RegexPIIScrubber().scrub("join https://t.me/+AbCdEf123 now")
        self.assertEqual(stats["private_invites"], 1)
        self.assertEqual(stats["telegram_profiles"], 0)

    def test_validator_rejects_non_positive_sample_lines(self) -> None:
        from ricc.validation.validator import DatasetValidator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "jsonl").mkdir()
            validator = DatasetValidator(root)
            for bad in (0, -5):
                result = validator.audit_pii_leakage(sample_lines=bad)
                self.assertFalse(result["passed"], f"sample_lines={bad} must fail closed")

    def test_oversized_message_is_quarantined_before_scrubbing(self) -> None:
        from ricc.pii.deep_anonymizer import MAX_MESSAGE_CHARS

        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        oversized = _msg(1, "x" * (MAX_MESSAGE_CHARS + 1))
        self.assertIsNone(anonymizer.anonymize_message(oversized))
        self.assertEqual(anonymizer.stats["oversized_quarantined_messages"], 1)

    def test_latin_author_names_are_harvested_and_masked(self) -> None:
        anonymizer = DeepPIIAnonymizer(enable_ner=False)
        anonymizer.register_authors([("42", "John Smith")])
        self.assertIn("john", anonymizer.name_forms_to_mask)
        self.assertIn("smith", anonymizer.name_forms_to_mask)
        scrubbed = anonymizer.scrub_text("John Smith said hello")
        self.assertNotIn("John", scrubbed)
        self.assertNotIn("Smith", scrubbed)


class TestAuditYearStratification(unittest.TestCase):
    """The probabilistic audit must cover every corpus year, not only the
    pooled chat population."""

    def _write_corpus(self, rows: list[dict]) -> Path:
        tmp = tempfile.mkdtemp()
        path = Path(tmp) / "corpus.parquet"
        pd.DataFrame(rows).to_parquet(path)
        return path

    def test_every_chat_year_stratum_is_sampled(self) -> None:
        from ricc.validation.probabilistic_audit import ProbabilisticPIIAuditor

        rows = []
        for year in (2020, 2021, 2022):
            for i in range(300):
                rows.append(
                    {
                        "chat_name": "community_node_01",
                        "text_clean": "чистый текст без персональных данных",
                        "timestamp": f"{year}-0{(i % 9) + 1}-15T10:00:00",
                    }
                )
        auditor = ProbabilisticPIIAuditor(self._write_corpus(rows))
        sample = auditor._stratified_sample(
            pd.read_parquet(auditor.parquet_path), sample_size=30, strata_column="chat_name"
        )
        self.assertEqual(len(sample), 30)
        report = auditor.run_audit(sample_size=30)
        self.assertEqual(report["sampling"]["strata_definition"], "chat_name:year")
        for year in (2020, 2021, 2022):
            key = f"community_node_01:{year}"
            self.assertIn(key, report["per_stratum"])
            self.assertGreaterEqual(report["per_stratum"][key]["messages"], 1)

    def test_unparseable_timestamp_fails_closed(self) -> None:
        from ricc.validation.probabilistic_audit import ProbabilisticPIIAuditor

        rows = [
            {"chat_name": "n1", "text_clean": "текст", "timestamp": "not-a-date"},
            {"chat_name": "n1", "text_clean": "текст", "timestamp": "2024-01-01T00:00:00"},
        ]
        report = ProbabilisticPIIAuditor(self._write_corpus(rows)).run_audit(sample_size=2)
        self.assertEqual(report["verdict"], "FAILED")
        self.assertEqual(report["status"], "FAILED_TIMESTAMP_PARSE")


if __name__ == "__main__":
    unittest.main()
