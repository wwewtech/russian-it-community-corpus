"""Edge-case paths across loader, analyzer engine, benchmark comparator, inference, SLO gate, validator, SFT quality, report generator, RAG, official benchmarks, metrics and finalize helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from ricc.ingestion.loader import (
    ExportLoadError,
    extract_raw_text,
    load_export_file,
    merge_multiple_exports,
    parse_timestamp,
)
from ricc.ingestion.schema import CleanedMessage


def _msg(i: int, text: str = "как настроить kafka продюсер", **kw) -> CleanedMessage:
    base = {
        "msg_id": i,
        "chat_id": 1001,
        "chat_name": "community_node_01",
        "timestamp": f"2024-01-0{(i % 5) + 1}T10:00:00",
        "unixtime": 1704000000 + i * 100,
        "author_anon": f"user_{(i % 3) + 1:02d}",
        "author_id_anon": f"hash_{(i % 3) + 1}",
        "text_clean": text,
    }
    base.update(kw)
    return CleanedMessage(**base)


class TestLoaderEdgeCases(unittest.TestCase):
    def test_extract_none_and_str(self) -> None:
        self.assertEqual(extract_raw_text(None), "")
        self.assertEqual(extract_raw_text("  привет  "), "привет")

    def test_extract_list_mixed(self) -> None:
        raw = ["Hello ", {"type": "bold", "text": "мир"}, 42, {"type": "x"}, None]
        self.assertEqual(extract_raw_text(raw), "Hello мир42")

    def test_extract_scalar_fallback(self) -> None:
        self.assertEqual(extract_raw_text(123), "123")

    def test_parse_unixtime(self) -> None:
        ts, ux = parse_timestamp({"date_unixtime": 1704000000})
        self.assertEqual(ux, 1704000000)
        # Wall-clock is UTC by contract (see parse_timestamp docstring):
        # 1704000000 == 2023-12-31 05:20:00 UTC on every host timezone.
        # (The old assertion round-tripped through naive .timestamp(),
        # which bakes in the machine-local UTC offset.)
        self.assertEqual((ts.year, ts.month, ts.day, ts.hour, ts.minute), (2023, 12, 31, 5, 20))

    def test_parse_bad_unixtime_falls_back_to_date(self) -> None:
        ts, ux = parse_timestamp({"date_unixtime": "not-a-number", "date": "2024-02-01T12:00:00"})
        self.assertEqual((ts.year, ts.month), (2024, 2))
        self.assertGreater(ux, 0)

    def test_parse_iso_z_and_formats(self) -> None:
        _, ux = parse_timestamp({"date": "2024-03-01T10:00:00Z"})
        self.assertGreater(ux, 0)
        ts, _ = parse_timestamp({"date": "2024-03-01 10:00:00"})
        self.assertEqual(ts.day, 1)
        ts, _ = parse_timestamp({"date": "01.03.2024 10:00:00"})
        self.assertEqual(ts.month, 3)

    def test_parse_numeric_date_and_epoch_fallback(self) -> None:
        ts, ux = parse_timestamp({"date": 1704000000})
        self.assertEqual(ux, 1704000000)
        ts, ux = parse_timestamp({})
        self.assertEqual((ux, ts.year), (0, 1970))

    def test_load_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_export_file(Path("nonexistent/result.json"))

    def test_load_directory_with_result_json(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            payload = {
                "type": "public_channel",
                "messages": [
                    {
                        "id": 1,
                        "type": "message",
                        "from": "Pavel",
                        "from_id": "u1",
                        "date_unixtime": 1704000000,
                        "text": "привет",
                    },
                ],
            }
            Path(d, "result.json").write_text(json.dumps(payload), encoding="utf-8")
            info, msgs = load_export_file(Path(d), node_index=2)
            self.assertEqual(info["name"], "community_node_02")
            self.assertEqual(len(msgs), 1)

    def test_load_list_payload_and_service_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            payload = [
                {
                    "id": 1,
                    "type": "service",
                    "action": "create_channel",
                    "title": "SecretChat",
                    "actor": "Admin",
                    "actor_id": "a1",
                    "date": "2024-01-01T00:00:00",
                    "text": "Channel SecretChat created",
                },
                {
                    "id": 2,
                    "type": "message",
                    "from_id": "u9",
                    "date_unixtime": 1704000100,
                    "text": ["x", {"text": "y"}],
                },
            ]
            p = Path(d, "result.json")
            p.write_text(json.dumps(payload), encoding="utf-8")
            _, msgs = load_export_file(p)
            self.assertIn("[COMMUNITY_NAME_REDACTED]", msgs[0].text_raw)
            self.assertEqual(msgs[1].text_raw, "xy")

    def test_load_media_types_and_reply_coercion(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            payload = {
                "messages": [
                    {
                        "id": 1,
                        "type": "message",
                        "from": "A",
                        "from_id": "1",
                        "date_unixtime": 1704000000,
                        "text": "p",
                        "photo": "x.jpg",
                    },
                    {
                        "id": 2,
                        "type": "message",
                        "from": "B",
                        "from_id": "2",
                        "date_unixtime": 1704000060,
                        "text": "v",
                        "voice_message": True,
                        "reply_to_message_id": "bad",
                    },
                    {
                        "id": 3,
                        "type": "message",
                        "from": "C",
                        "from_id": "3",
                        "date_unixtime": 1704000120,
                        "text": "f",
                        "file": "a.zip",
                        "forwarded_from": "SomeChannel",
                    },
                ]
            }
            p = Path(d, "result.json")
            p.write_text(json.dumps(payload), encoding="utf-8")
            _, msgs = load_export_file(p)
            self.assertEqual([m.media_type for m in msgs], ["photo", "voice", "document"])
            self.assertIsNone(msgs[1].reply_to_id)
            self.assertEqual(msgs[2].forwarded_from, "SomeChannel")

    def test_merge_skips_bad_dirs_and_sorts(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            good = Path(d, "good")
            good.mkdir()
            payload = {
                "messages": [
                    {
                        "id": 2,
                        "type": "message",
                        "from": "A",
                        "from_id": "1",
                        "date_unixtime": 1704000200,
                        "text": "second",
                    },
                    {
                        "id": 1,
                        "type": "message",
                        "from": "A",
                        "from_id": "1",
                        "date_unixtime": 1704000000,
                        "text": "first",
                    },
                ]
            }
            (good / "result.json").write_text(json.dumps(payload), encoding="utf-8")
            infos, msgs = merge_multiple_exports([Path(d, "missing"), good])
            self.assertEqual(len(infos), 1)
            self.assertEqual([m.text_raw for m in msgs], ["first", "second"])

    def test_merge_raises_when_every_export_fails(self) -> None:
        """All exports broken must raise, not silently return empty lists."""
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d, "bad")
            bad.mkdir()  # no result.json inside
            with self.assertRaises(ExportLoadError) as ctx:
                merge_multiple_exports([bad])
            self.assertIn(str(bad), str(ctx.exception))

    def test_merge_raises_on_empty_input(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ExportLoadError):
                merge_multiple_exports([])
            with self.assertRaises(ExportLoadError):
                merge_multiple_exports([Path(d, "never-existed")])

    def test_merge_partial_failure_still_returns_good_data(self) -> None:
        """One broken export among good ones: skip it, keep the rest."""
        with tempfile.TemporaryDirectory() as d:
            good1 = Path(d, "g1")
            good1.mkdir()
            (good1 / "result.json").write_text(
                json.dumps(
                    {
                        "name": "chat one",
                        "messages": [
                            {"id": 1, "type": "message", "from": "A", "from_id": "1", "date_unixtime": 1, "text": "x"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bad = Path(d, "bad")
            bad.mkdir()
            infos, msgs = merge_multiple_exports([good1, bad])
            self.assertEqual(len(infos), 1)
            self.assertEqual(len(msgs), 1)


class TestBenchmarkComparator(unittest.TestCase):
    def test_sample_structure(self) -> None:
        from ricc.evaluation.benchmark_comparator import BENCHMARK_SAMPLE

        self.assertGreaterEqual(len(BENCHMARK_SAMPLE), 5)
        for tc in BENCHMARK_SAMPLE:
            for key in ("id", "domain", "query", "expected_terms"):
                self.assertIn(key, tc)

    def test_run_with_empty_kb(self) -> None:
        from ricc.evaluation.benchmark_comparator import BenchmarkComparator

        comp = BenchmarkComparator(kb_path=Path("nonexistent.parquet"))
        results = comp.run_simulated_and_live_benchmark()
        self.assertIn("hardware", results)
        self.assertIn("aggregate_scores", results)
        self.assertEqual(results["aggregate_scores"]["total_test_cases"], 5)
        self.assertEqual(results["aggregate_scores"]["rag_retrieval_keyword_recall_pct"], 0.0)

    def test_run_with_stubbed_hits_and_report(self) -> None:
        from ricc.evaluation.benchmark_comparator import BenchmarkComparator

        comp = BenchmarkComparator(kb_path=Path("nonexistent.parquet"))
        hits = [
            {
                "content": "QLoRA uses 4-bit NormalFloat NF4 quantization to save VRAM with bitsandbytes double quantization",
                "title": "QLoRA VRAM",
            }
        ]
        with patch.object(comp.rag, "search", return_value=hits):
            results = comp.run_simulated_and_live_benchmark()
        self.assertGreater(results["aggregate_scores"]["rag_retrieval_keyword_recall_pct"], 0.0)
        self.assertEqual(results["test_cases"][0]["rag_top_chunk_title"], "QLoRA VRAM")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "bench.md")
            returned = comp.generate_markdown_report(results, out)
            self.assertEqual(returned, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("RAG", text)
            self.assertIn("ai_01", text)


class TestDeepChatAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from ricc.analytics.engine import DeepChatAnalyzer

        cls.analyzer = DeepChatAnalyzer(
            [
                _msg(1, "как настроить kafka idempotent producer деплой в прод"),
                _msg(2, "докер кубер постгрес редис отлично спасибо", domain="devops_infra"),
                _msg(3, "", is_question=True),
                _msg(4, "плохо упало ошибка баг", sentiment_score=-2),
                _msg(5, "select pg_stat_user_tables autovacuum analyze", domain="backend_databases", is_question=True),
                _msg(6, "коротко", timestamp="not-a-date"),
            ]
        )

    def test_volume_statistics(self) -> None:
        v = self.analyzer.compute_volume_statistics()
        self.assertEqual(v["total_messages"], 6)
        self.assertEqual(v["unique_authors"], 3)
        for key in ("character_length_distribution", "word_count_distribution", "author_activity_distribution"):
            self.assertIn(key, v)

    def test_tokenize_edge_cases(self) -> None:
        self.assertEqual(self.analyzer._tokenize_clean(""), [])
        self.assertEqual(self.analyzer._tokenize_clean("123 45"), [])

    def test_noise_and_quality(self) -> None:
        n = self.analyzer.compute_noise_and_quality()
        self.assertGreaterEqual(n["short_messages_under_20_chars"], 1)
        self.assertIn("empty_messages_count", n)

    def test_quality_score_tiers(self) -> None:
        q = self.analyzer.compute_dataset_quality_score()
        self.assertIn(
            q["quality_tier"],
            ("High Diversity & Coverage (Category A)", "Moderate Quality (Category B)", "Baseline (Category C)"),
        )
        self.assertLessEqual(q["total_score"], 100)

    def test_longitudinal_trends(self) -> None:
        evo = self.analyzer.compute_longitudinal_trends()
        self.assertIn(2024, evo)
        self.assertIn("message_count", evo[2024])

    def test_full_analysis_smoke(self) -> None:
        report = self.analyzer.run_full_analysis()
        for key in (
            "volume_statistics",
            "temporal_dynamics",
            "lexical_analytics",
            "noise_and_quality",
            "quality_and_readiness",
        ):
            self.assertIn(key, report)

    def test_sample_limit_branch(self) -> None:
        from ricc.analytics.engine import DeepChatAnalyzer

        msgs = [_msg(i, f"сообщение номер {i} kafka") for i in range(10)]
        a = DeepChatAnalyzer(msgs, sample_limit_for_nlp=3)
        self.assertEqual(a.total_messages, 10)


class TestInferenceExtra(unittest.TestCase):
    def test_validate_missing_dir_and_weights(self) -> None:
        from ricc.inference import validate_adapter_path

        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                validate_adapter_path("nope", Path(d))
            (Path(d) / "empty_adapter").mkdir()
            with self.assertRaises(RuntimeError):
                validate_adapter_path("empty_adapter", Path(d))

    def test_interactive_chat_mocked(self) -> None:
        import ricc.inference as inference

        tokenizer = MagicMock()
        tokenizer.pad_token = None
        tokenizer.eos_token = "<eos>"
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.return_value = {"input_ids": MagicMock()}
        model = MagicMock()
        model.generate.return_value = None
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model),
            patch("transformers.TextStreamer", return_value=MagicMock()),
            patch("builtins.input", side_effect=["привет как дела", "exit"]),
        ):
            inference.interactive_chat_session(model_name="m", adapter_id=None, use_rag=False, max_tokens=8)
        self.assertTrue(model.generate.called)

    def test_interactive_chat_with_rag_and_bad_adapter(self) -> None:
        import ricc.inference as inference

        rag = MagicMock()
        rag.search.return_value = [{"domain": "backend", "content": "kafka exactly once"}]
        tokenizer = MagicMock()
        tokenizer.pad_token = "p"
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.return_value = {"input_ids": MagicMock()}
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()),
            patch("transformers.TextStreamer", return_value=MagicMock()),
            patch("ricc.rag.rag_pipeline.LocalRAGPipeline", return_value=rag),
            patch.object(Path, "exists", return_value=True),
            patch("builtins.input", side_effect=["kafka exactly once semantics", "exit"]),
        ):
            inference.interactive_chat_session(model_name="m", adapter_id=None, use_rag=True)
        self.assertTrue(rag.search.called)

    def test_interactive_bad_adapter_raises(self) -> None:
        import ricc.inference as inference

        tokenizer = MagicMock()
        tokenizer.pad_token = "p"
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()),
            patch("builtins.input", side_effect=["hi", "exit"]),
            self.assertRaises(RuntimeError),
        ):
            inference.interactive_chat_session(model_name="m", adapter_id="missing_adapter_xyz", use_rag=False)


class TestSloGateExtra(unittest.TestCase):
    def test_load_json_edge_cases(self) -> None:
        from ricc.monitoring.slo_gate import _load_json

        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(_load_json(Path(d, "nonexistent.json")))
            bad = Path(d, "bad.json")
            bad.write_text("{oops", encoding="utf-8")
            self.assertIsNone(_load_json(bad))
            lst = Path(d, "list.json")
            lst.write_text("[1,2]", encoding="utf-8")
            self.assertIsNone(_load_json(lst))

    def test_evaluate_with_sft_and_empty_volume(self) -> None:
        from ricc.monitoring.slo_gate import evaluate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (root / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASSED"}), encoding="utf-8")
            (root / "sft_quality_report.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
            (root / "pipeline_execution_stats.json").write_text(
                json.dumps({"cleaned_messages_count": 0}), encoding="utf-8"
            )
            verdict = evaluate(root)
            self.assertEqual(verdict.verdict, "HOLD")
            self.assertTrue(any(c.name == "sft-quality" and not c.passed for c in verdict.checks))

    def test_sft_gate_reads_overall_verdict_fail(self) -> None:
        """sft_quality.py writes overall_verdict; a real fail must HOLD."""
        from ricc.monitoring.slo_gate import evaluate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (root / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASSED"}), encoding="utf-8")
            (root / "sft_quality_report.json").write_text(json.dumps({"overall_verdict": "fail"}), encoding="utf-8")
            verdict = evaluate(root)
            self.assertEqual(verdict.verdict, "HOLD")
            check = next(c for c in verdict.checks if c.name == "sft-quality")
            self.assertFalse(check.passed)
            self.assertIn("overall_verdict=fail", check.detail)

    def test_sft_gate_reads_overall_verdict_pass(self) -> None:
        from ricc.monitoring.slo_gate import evaluate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (root / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASSED"}), encoding="utf-8")
            (root / "sft_quality_report.json").write_text(json.dumps({"overall_verdict": "pass"}), encoding="utf-8")
            verdict = evaluate(root)
            check = next(c for c in verdict.checks if c.name == "sft-quality")
            self.assertTrue(check.passed, check.detail)

    def test_sft_gate_is_fail_closed_on_unknown_report_shape(self) -> None:
        """A report with no readable verdict must block, not silently pass."""
        from ricc.monitoring.slo_gate import evaluate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (root / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASSED"}), encoding="utf-8")
            (root / "sft_quality_report.json").write_text(json.dumps({"n_dialogues": 5}), encoding="utf-8")
            verdict = evaluate(root)
            self.assertEqual(verdict.verdict, "HOLD")
            check = next(c for c in verdict.checks if c.name == "sft-quality")
            self.assertFalse(check.passed)
            self.assertIn("fail-closed", check.detail)

    def test_main_writes_json_out(self) -> None:
        from ricc.monitoring.slo_gate import main

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reports = root / "reports"
            reports.mkdir()
            (reports / "validation_results.json").write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            (reports / "probabilistic_pii_audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            (reports / "drift_report.json").write_text(json.dumps({"overall_verdict": "stable"}), encoding="utf-8")
            from tests.test_hybrid_rag_slo import _make_artifacts_and_manifest, _write_ner_attestation

            _make_artifacts_and_manifest(root)
            _write_ner_attestation(reports, root)
            out = reports / "slo.json"
            argv = ["slo_gate", "--reports", str(reports), "--json-out", str(out)]
            with patch.object(sys, "argv", argv):
                self.assertEqual(main(), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["verdict"], "SHIP")

    def test_main_hold_exit_code(self) -> None:
        from ricc.monitoring.slo_gate import main

        with tempfile.TemporaryDirectory() as d, patch.object(sys, "argv", ["slo_gate", "--reports", d]):
            self.assertEqual(main(), 1)


class TestValidatorExtra(unittest.TestCase):
    def _validator(self, root: Path):
        from ricc.validation.validator import DatasetValidator

        return DatasetValidator(root)

    def test_parquet_missing_empty_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = self._validator(root)
            res = v.validate_parquet_files()
            self.assertFalse(res["passed"])
            (root / "parquet").mkdir()
            # The first file matches the published contract, so it is
            # VALID; the second is empty; the third is not a parquet file
            # at all. The validator must tell the three apart.
            from ricc.exporter.parquet_exporter import MESSAGE_SCHEMA

            df = pd.DataFrame(
                {
                    "msg_id": [1],
                    "chat_id": [1],
                    "chat_name": ["community_node_01"],
                    "timestamp": ["2026-01-01T00:00:00"],
                    "unixtime": [1767225600],
                    "author_anon": ["Developer_00001"],
                    "author_id_anon": ["user_00001"],
                    "text_clean": ["текст"],
                    "reply_to_id": [None],
                    "domain": ["devops_infra"],
                    "tags": [["nginx"]],
                    "sentiment_score": [0],
                    "token_count_approx": [3],
                    "is_question": [False],
                    "thread_id": [1],
                }
            )
            df.to_parquet(
                root / "parquet" / "full_clean_messages.parquet",
                index=False,
                engine="pyarrow",
                schema=MESSAGE_SCHEMA,
            )
            pd.DataFrame({"a": []}).to_parquet(root / "parquet" / "sft_dialogues.parquet")
            (root / "parquet" / "rag_knowledge_base.parquet").write_bytes(b"not a parquet")
            res = v.validate_parquet_files()
            self.assertFalse(res["passed"])
            self.assertEqual(res["details"]["sft_dialogues.parquet"]["status"], "EMPTY")
            self.assertEqual(res["details"]["rag_knowledge_base.parquet"]["status"], "CORRUPT")
            self.assertEqual(res["details"]["full_clean_messages.parquet"]["status"], "VALID")

    def test_jsonl_valid_corrupt_and_empty_lines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = self._validator(root)
            self.assertFalse(v.validate_jsonl_files()["passed"])
            jl = root / "jsonl"
            jl.mkdir()
            (jl / "sft_sharegpt_format.jsonl").write_text('{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
            (jl / "sft_alpaca_format.jsonl").write_text('{"a": 1}\n[oops]\n', encoding="utf-8")
            for name in ("sft_openai_messages.jsonl", "rag_chunks_kb.jsonl", "dpo_preference_pairs.jsonl"):
                (jl / name).write_text('{"ok": true}\n', encoding="utf-8")
            res = v.validate_jsonl_files()
            self.assertFalse(res["passed"])
            self.assertEqual(res["details"]["sft_alpaca_format.jsonl"]["status"], "INVALID")

    def test_jsonl_shape_is_checked_not_just_the_json_syntax(self) -> None:
        """A line that parses as JSON but is not a record is corrupt too.

        The consumers index into the declared fields, so a file of
        well-formed JSON objects with the wrong shape is just as broken
        as one with a syntax error.
        """
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = self._validator(root)
            jl = root / "jsonl"
            jl.mkdir()
            (jl / "sft_openai_messages.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
            for name, record in (
                ("sft_sharegpt_format.jsonl", {"conversations": []}),
                ("sft_alpaca_format.jsonl", {"instruction": "i", "output": "o"}),
                ("rag_chunks_kb.jsonl", {"content": "c"}),
                ("dpo_preference_pairs.jsonl", {"prompt": "p", "chosen": "c", "rejected": "r"}),
            ):
                (jl / name).write_text(json.dumps(record) + "\n", encoding="utf-8")
            res = v.validate_jsonl_files()
            # The one malformed shape is detected ...
            self.assertFalse(res["passed"])
            details = res["details"]["sft_openai_messages.jsonl"]
            self.assertEqual(details["status"], "INVALID")
            self.assertEqual(details["shape_errors"], 1)
            # ... and the well-formed ones are accepted.
            for name in (
                "sft_sharegpt_format.jsonl",
                "sft_alpaca_format.jsonl",
                "rag_chunks_kb.jsonl",
                "dpo_preference_pairs.jsonl",
            ):
                self.assertEqual(res["details"][name]["status"], "VALID", name)

    def test_pii_audit_missing_and_leaky(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = self._validator(root)
            self.assertFalse(v.audit_pii_leakage()["passed"])
            jl = root / "jsonl"
            jl.mkdir()
            line = json.dumps({"messages": [{"content": "позвони +79161234567 или напиши test@example.com"}]})
            (jl / "sft_openai_messages.jsonl").write_text(line + "\n", encoding="utf-8")
            res = v.audit_pii_leakage()
            self.assertGreater(res["total_leak_count"], 0)
            self.assertFalse(res["passed"])

    def test_sft_turn_conformance(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = self._validator(root)
            self.assertFalse(v.validate_sft_turn_structures()["passed"])
            jl = root / "jsonl"
            jl.mkdir()
            good = {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a"},
                ]
            }
            bad = {"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "q2"}]}
            wrong_start = {"messages": [{"role": "assistant", "content": "a"}]}
            (jl / "sft_openai_messages.jsonl").write_text(
                json.dumps(good) + "\n" + json.dumps(bad) + "\n" + json.dumps(wrong_start) + "\nnot-json\n",
                encoding="utf-8",
            )
            res = v.validate_sft_turn_structures()
            self.assertEqual(res["conforming_dialogues"], 1)
            self.assertEqual(res["non_conforming_dialogues"], 3)

    def test_pii_audit_sample_limit_break(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            jl = root / "jsonl"
            jl.mkdir()
            line = json.dumps({"messages": [{"content": "чистый текст без контактов"}]})
            (jl / "sft_openai_messages.jsonl").write_text(line + "\n" + line + "\n", encoding="utf-8")
            res = self._validator(root).audit_pii_leakage(sample_lines=1)
            self.assertEqual(res["sample_lines_checked"], 1)
            self.assertTrue(res["passed"])


class TestSftQualityExtra(unittest.TestCase):
    def test_iter_turns_shapes(self) -> None:
        from ricc.monitoring.sft_quality import _iter_turns

        self.assertEqual(_iter_turns([{"role": "user"}, "x"]), [{"role": "user"}])
        self.assertEqual(_iter_turns(json.dumps([{"role": "a", "content": "b"}])), [{"role": "a", "content": "b"}])
        self.assertEqual(_iter_turns("{bad"), [])
        self.assertEqual(_iter_turns(123), [])

    def test_bad_column_raises_and_empty_run(self) -> None:
        from ricc.monitoring.sft_quality import SFTDialogueQualityMonitor

        with self.assertRaises(ValueError):
            SFTDialogueQualityMonitor(pd.DataFrame({"nope": []}))
        mon = SFTDialogueQualityMonitor(pd.DataFrame({"messages": []}))
        rep = mon.run()
        self.assertEqual(rep["overall_verdict"], "no_data")

    def test_to_json_and_loaders(self) -> None:
        from ricc.monitoring.sft_quality import _load_dialogues

        with tempfile.TemporaryDirectory() as d:
            df = pd.DataFrame(
                {
                    "messages": [
                        [
                            {"role": "user", "content": "привет как настроить nginx"},
                            {"role": "assistant", "content": "worker_processes auto proxy_pass"},
                        ]
                    ]
                }
            )
            pq = Path(d, "dlg.parquet")
            df.to_parquet(pq)
            loaded = _load_dialogues(pq)
            self.assertEqual(len(loaded), 1)
            jl = Path(d, "dlg.jsonl")
            jl.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n\n", encoding="utf-8")
            self.assertEqual(len(_load_dialogues(jl)), 1)
            with self.assertRaises(ValueError):
                _load_dialogues(Path(d, "dlg.txt"))


class TestReportGeneratorExtra(unittest.TestCase):
    def test_ascii_bar(self) -> None:
        from ricc.analytics.report_generator import generate_ascii_bar

        self.assertEqual(generate_ascii_bar(1.0, 0.0), "")
        self.assertEqual(generate_ascii_bar(5.0, 10.0, width=10), "█" * 5 + "░" * 5)

    def test_export_json_markdown_terminal(self) -> None:
        from ricc.analytics.report_generator import ReportGenerator

        gen = ReportGenerator({})
        with tempfile.TemporaryDirectory() as d:
            jp = Path(d, "rep.json")
            self.assertEqual(gen.export_json(jp), jp)
            mp = gen.export_markdown(Path(d, "rep.md"))
            self.assertTrue(mp.exists())
        gen.print_terminal_summary()


class TestRagExtra(unittest.TestCase):
    def _kb(self, tmp: Path, n: int = 10) -> Path:
        rows = [
            {
                "chunk_id": f"c{i}",
                "title": f"kafka doc {i}",
                "topic_domain": "backend" if i % 2 == 0 else "devops",
                "topic_tags": ["kafka"],
                "content": f"kafka idempotent producer retries configuration example number {i}",
                "date_range": "2024",
            }
            for i in range(n)
        ]
        out = tmp / "kb.parquet"
        pd.DataFrame(rows).to_parquet(out)
        return out

    def test_prefilter_cap_and_modes(self) -> None:
        from ricc.rag.rag_pipeline import LocalRAGPipeline

        with tempfile.TemporaryDirectory() as d:
            rag = LocalRAGPipeline(self._kb(Path(d)), prefilter_cap=3)
            hits = rag.search("kafka producer", top_k=5)
            self.assertLessEqual(len(hits), 5)
            for mode in ("hybrid", "lexical", "tfidf"):
                self.assertIsInstance(rag.search("kafka producer", top_k=2, mode=mode), list)

    def test_domain_fallback_and_stats(self) -> None:
        from ricc.rag.rag_pipeline import LocalRAGPipeline

        with tempfile.TemporaryDirectory() as d:
            rag = LocalRAGPipeline(self._kb(Path(d)))
            hits = rag.search("kafka", top_k=2, domain_filter="nonexistent_domain")
            self.assertIsInstance(hits, list)
            stats = rag.get_stats()
            self.assertEqual(stats["chunks"], 10)
            self.assertIn("backend", stats["domains"])

    def test_row_with_scalar_tags_and_no_tfidf(self) -> None:
        from ricc.rag.rag_pipeline import LocalRAGPipeline

        with tempfile.TemporaryDirectory() as d:
            df = pd.DataFrame(
                [
                    {
                        "chunk_id": "x",
                        "title": "t",
                        "topic_domain": "backend",
                        "topic_tags": "kafka",
                        "content": "kafka rocks",
                        "date_range": "2024",
                    }
                ]
            )
            p = Path(d, "kb.parquet")
            df.to_parquet(p)
            rag = LocalRAGPipeline(p, use_tfidf=False)
            hits = rag.search("kafka", top_k=1)
            self.assertEqual(hits[0]["tags"], [])


class TestOfficialBenchmarksExtra(unittest.TestCase):
    def test_safe_exec_and_humaneval(self) -> None:
        # `_safe_exec` was removed (dead code — production path is
        # `_run_in_isolated_process`); its allowlist still backs the
        # sandboxed runner, so keep exercising `execute_humaneval_code`.
        from ricc.evaluation.official_academic_benchmarks import execute_humaneval_code

        task = {"entry_point": "add", "prompt": "def add(a, b):\n    return a + b", "test": "assert add(1, 2) == 3"}
        # Explicit process mode: the default is the container mode, which
        # needs a Docker daemon that this test must not depend on. The timeout
        # is generous on purpose: the assertions are about the allowlist
        # control flow, and spawning a Python child under coverage on a loaded
        # machine can exceed the 2 s default (it flaked in full-suite runs).
        generous = 30.0
        self.assertTrue(
            execute_humaneval_code(
                "```python\ndef add(a, b):\n    return a + b\n```", task, timeout_sec=generous, isolation_mode="process"
            )
        )
        self.assertFalse(
            execute_humaneval_code("def add(a, b):\n    return 0", task, timeout_sec=generous, isolation_mode="process")
        )
        task2 = {"entry_point": "mul", "prompt": "def mul(a, b):\n    return a * b", "test": "assert mul(2, 3) == 6"}
        self.assertTrue(
            execute_humaneval_code(
                "def mul(a, b):\n    return a * b", task2, timeout_sec=generous, isolation_mode="process"
            )
        )


class TestMetricsAndFinalizeExtra(unittest.TestCase):
    def test_metrics_fallbacks(self) -> None:
        import ricc.analytics.metrics as metrics

        self.assertEqual(metrics.count_tokens(""), 0)
        with patch.object(metrics, "TIKTOKEN_ENC", None):
            self.assertGreater(metrics.count_tokens("hello world test"), 0)
        self.assertEqual(metrics.compute_percentiles([])["mean"], 0.0)
        self.assertEqual(metrics.analyze_sentiment([])["neutral"], 0)

    def test_finalize_main_writes_reports(self) -> None:
        import ricc.exporter.finalize_sync_all as fin

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lora_adapters" / "demo").mkdir(parents=True)
            (root / "lora_adapters" / "demo" / "adapter_model.safetensors").write_bytes(b"\0" * 64)
            with (
                patch.object(fin, "HF_TOKEN", "test-token"),
                patch.object(fin.huggingface_hub, "HfApi"),
                patch.object(fin, "upload_dataset", side_effect=RuntimeError("no net")),
                patch.object(fin, "upload_missing_adapters", side_effect=RuntimeError("no net")),
                patch("pathlib.Path.cwd", return_value=root),
            ):
                import os

                old = os.getcwd()
                os.chdir(root)
                try:
                    # The release path is FAIL-CLOSED: an upload failure
                    # must abort the release instead of being swallowed
                    # with a warning (which previously let a release
                    # publish a broken artefact without failing).
                    with self.assertRaises(RuntimeError):
                        fin.main()
                finally:
                    os.chdir(old)

    def test_finalize_main_continues_when_uploads_succeed(self) -> None:
        """Live release verifies, but never replaces, the preflight catalog."""
        import ricc.exporter.finalize_sync_all as fin

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lora_adapters" / "demo").mkdir(parents=True)
            (root / "lora_adapters" / "demo" / "adapter_model.safetensors").write_bytes(b"\0" * 64)
            (root / "reports").mkdir()
            index = [
                {
                    "id": "demo",
                    "slug": "demo",
                    "size_mb": 0.0,
                    "base_model": "acme/base",
                    "base_model_revision": "1" * 40,
                    "hf_model_revision": "2" * 40,
                    "safetensors_sha256": "0" * 64,
                    "safetensors_bytes": 64,
                }
            ]
            (root / "reports" / "LORA_MODEL_ZOO.md").write_text(
                fin.build_lora_zoo_markdown(index) + "\n\nHistorical audit\n", encoding="utf-8"
            )
            with (
                patch.object(fin, "HF_TOKEN", "test-token"),
                patch.object(fin.huggingface_hub, "HfApi"),
                patch.object(fin, "upload_dataset"),
                patch.object(fin, "upload_model_card"),
                patch.object(fin, "upload_missing_adapters"),
                patch.object(fin, "compute_lora_zoo_index", return_value=index),
                patch("ricc.settings.settings.reports_dir", root / "reports"),
            ):
                fin.main()
            self.assertIn("Historical audit", (root / "reports" / "LORA_MODEL_ZOO.md").read_text(encoding="utf-8"))

    def test_finalize_main_rejects_missing_preflight_catalog(self) -> None:
        import ricc.exporter.finalize_sync_all as fin

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lora_adapters").mkdir()
            (root / "reports").mkdir()
            with (
                patch.object(fin, "HF_TOKEN", "test-token"),
                patch.object(fin.huggingface_hub, "HfApi"),
                patch.object(fin, "upload_dataset"),
                patch.object(fin, "compute_lora_zoo_index", return_value=[{"id": "demo"}]),
                patch("ricc.settings.settings.reports_dir", root / "reports"),
            ):
                with self.assertRaisesRegex(RuntimeError, "Missing preflight-generated"):
                    fin.main()
                fin.upload_dataset.assert_not_called()

    def test_finalize_main_rejects_catalog_that_differs_from_audit(self) -> None:
        import ricc.exporter.finalize_sync_all as fin

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lora_adapters").mkdir()
            (root / "reports").mkdir()
            record = {
                "id": "demo",
                "size_mb": 0.0,
                "base_model": "acme/base",
                "base_model_revision": "1" * 40,
                "hf_model_revision": "2" * 40,
                "adapter_dir": "lora_adapters/demo",
                "safetensors_sha256": "0" * 64,
                "safetensors_bytes": 64,
            }
            (root / "reports" / "LORA_MODEL_ZOO.md").write_text(
                f"demo acme/base {'1' * 40} {'2' * 40}", encoding="utf-8"
            )
            (root / "reports" / "hf_hub_audit.json").write_text(
                json.dumps({"revision": "2" * 40, "adapters": []}), encoding="utf-8"
            )
            with (
                patch.object(fin, "HF_TOKEN", "test-token"),
                patch.object(fin.huggingface_hub, "HfApi"),
                patch.object(fin, "upload_dataset"),
                patch.object(fin, "upload_model_card"),
                patch.object(fin, "upload_missing_adapters"),
                patch.object(fin, "compute_lora_zoo_index", return_value=[record]),
                patch("ricc.settings.settings.reports_dir", root / "reports"),
            ):
                with self.assertRaisesRegex(RuntimeError, "differs from the verified registry/audit"):
                    fin.main()
                fin.upload_dataset.assert_not_called()
                fin.upload_model_card.assert_not_called()
                fin.upload_missing_adapters.assert_not_called()

    def test_finalize_main_rejects_a_changed_preflight_catalog(self) -> None:
        import ricc.exporter.finalize_sync_all as fin

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lora_adapters").mkdir()
            (root / "reports").mkdir()
            (root / "reports" / "LORA_MODEL_ZOO.md").write_text("unverified catalog", encoding="utf-8")
            with (
                patch.object(fin, "HF_TOKEN", "test-token"),
                patch.object(fin.huggingface_hub, "HfApi"),
                patch.object(fin, "upload_dataset"),
                patch.object(fin, "upload_model_card"),
                patch.object(fin, "upload_missing_adapters"),
                patch.object(
                    fin,
                    "compute_lora_zoo_index",
                    return_value=[
                        {
                            "id": "demo",
                            "size_mb": 0.0,
                            "base_model": "acme/base",
                            "base_model_revision": "1" * 40,
                            "hf_model_revision": "2" * 40,
                            "safetensors_bytes": 64,
                        }
                    ],
                ),
                patch("ricc.settings.settings.reports_dir", root / "reports"),
            ):
                with self.assertRaisesRegex(RuntimeError, "omitted verified id"):
                    fin.main()
                fin.upload_dataset.assert_not_called()
                fin.upload_model_card.assert_not_called()
                fin.upload_missing_adapters.assert_not_called()


if __name__ == "__main__":
    unittest.main()
