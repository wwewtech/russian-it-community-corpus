"""Eval matrix consistency: every figure must match its named source report."""

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.build_eval_matrix import build_matrix  # noqa: E402


class TestEvalMatrixConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = build_matrix()
        self.by_adapter = {a["adapter"]: a for a in self.matrix["adapters"]}

    def _source(self, name: str) -> dict:
        return json.loads((REPO_ROOT / "reports" / name).read_text(encoding="utf-8"))

    def test_committed_matrix_matches_the_builder(self) -> None:
        """The committed report must equal what the builder produces today.

        The other tests run against the in-memory `build_matrix()` result; without
        this guard the committed JSON (the published artifact) could silently
        drift from its generator. Regenerate with `python scripts/build_eval_matrix.py`.
        """
        committed = json.loads((REPO_ROOT / "reports" / "eval_matrix_2026-12-16.json").read_text(encoding="utf-8"))
        self.assertEqual(
            committed,
            self.matrix,
            "reports/eval_matrix_2026-12-16.json is stale; run scripts/build_eval_matrix.py",
        )

    def test_every_figure_matches_its_report(self) -> None:
        for entry in self.matrix["adapters"]:
            sources = entry["sources"]
            if sources.get("rummlu"):
                report = self._source(sources["rummlu"])
                self.assertEqual(entry["rummlu_pct"]["base"], report["accuracy_pct"]["base"], entry["adapter"])
                self.assertEqual(entry["rummlu_pct"]["lora"], report["accuracy_pct"]["lora"], entry["adapter"])
            if sources.get("humaneval"):
                report = self._source(sources["humaneval"])
                self.assertEqual(entry["humaneval_pass_at_1_pct"]["base"], report["pass_at_1_pct"]["base"])
                self.assertEqual(entry["humaneval_pass_at_1_pct"]["lora"], report["pass_at_1_pct"]["lora"])
            if sources.get("ppl"):
                report = self._source(sources["ppl"])
                self.assertEqual(entry["ppl"]["base"], report["perplexity"]["base"]["perplexity"])
                self.assertEqual(entry["ppl"]["lora"], report["perplexity"]["lora"]["perplexity"])

    def test_all_drop_adapter_reports_use_the_symmetric_parser(self) -> None:
        for name in ("rummlu_drop_2026-12-16.json", "rummlu_17b_2026-12-16.json"):
            report = self._source(name)
            self.assertIn("symmetric", str(report.get("parser", "")), name)

    def test_raw_outputs_reproduce_the_reported_accuracy(self) -> None:
        """Committed raw answers must rescore to the reported RuMMLU figure.

        This is the reproducibility guard for the symmetric-parser rescore:
        anyone can re-parse reports/rummlu_raw_*.jsonl and get the exact
        accuracy_pct recorded in the report.
        """
        from ricc.evaluation.official_academic_benchmarks import parse_mc_answer

        for entry in self.matrix["adapters"]:
            raw_name = entry.get("raw_outputs")
            if not raw_name:
                continue
            rows = [
                json.loads(line)
                for line in (REPO_ROOT / "reports" / raw_name).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            report = self._source(entry["sources"]["rummlu"])
            for variant, expected_pct in report["accuracy_pct"].items():
                variant_rows = [r for r in rows if r["variant"] == variant]
                if not variant_rows:
                    continue
                correct = sum(parse_mc_answer(r["raw_output"]) == r["expected_answer"] for r in variant_rows)
                got = round(correct / len(variant_rows) * 100, 1)
                self.assertEqual(got, expected_pct, f"{entry['adapter']} {variant}")

    def test_base_probes_are_reproducible_from_raw(self) -> None:
        """Base probes match their reports and rescore from committed raw answers."""
        from ricc.evaluation.official_academic_benchmarks import parse_mc_answer

        probes = self.matrix.get("base_probes") or []
        self.assertEqual(len(probes), 2)
        for probe in probes:
            # A probe without the exact base revision cannot be reproduced
            # after the Hub head moves.
            self.assertRegex(probe.get("base_revision", ""), r"^[0-9a-f]{40}$", probe["slug"])
            report = self._source(probe["sources"]["rummlu"])
            self.assertEqual(probe["rummlu_pct"], report["accuracy_pct"], probe["slug"])
            self.assertEqual(probe["base_revision"], report["base_revision"], probe["slug"])
            self.assertEqual(probe["wilson95_pct"], report["wilson95_pct"], probe["slug"])
            rows = [
                json.loads(line)
                for line in (REPO_ROOT / "reports" / probe["raw_outputs"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 50)
            correct = sum(parse_mc_answer(r["raw_output"] or "") == r["expected_answer"] for r in rows)
            self.assertEqual(round(correct / len(rows) * 100, 1), probe["rummlu_pct"], probe["slug"])

            # HumanEval probe: report-backed, revision-consistent, raw outputs present.
            he_report = self._source(probe["sources"]["humaneval"])
            self.assertEqual(probe["humaneval_pass_at_1_pct"], he_report["humaneval"]["pass_at_1_pct"])
            self.assertEqual(probe["humaneval_not_run"], he_report["humaneval"]["not_run"])
            self.assertEqual(he_report["base_revision"], probe["base_revision"])
            he_rows = [
                json.loads(line)
                for line in (REPO_ROOT / "reports" / probe["humaneval_raw_outputs"])
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(he_rows), 40)
            executed = sum(1 for r in he_rows if r.get("outcome") != "not_run")
            passed = sum(1 for r in he_rows if r.get("outcome") == "passed")
            self.assertEqual(executed, probe["humaneval_executed"], probe["slug"])
            self.assertEqual(passed, probe["humaneval_correct"], probe["slug"])
            self.assertEqual(round(passed / executed * 100, 1), probe["humaneval_pass_at_1_pct"])
            # PPL/BPB are present and consistent with the saved recipe log.
            self.assertEqual(probe["ppl"]["perplexity"], he_report["ppl"]["perplexity"])
            self.assertEqual(probe["ppl"]["bpb"], he_report["ppl"]["bpb"])
            self.assertGreater(probe["ppl"]["tokens"], 0)

    def test_3b_probe_ceiling_documented(self) -> None:
        """The 3B base probes confirm a high zero-shot RuMMLU ceiling (46-47/50)."""
        by_slug = {p["slug"]: p for p in self.matrix["base_probes"]}
        self.assertGreaterEqual(by_slug["qwen2.5_3b_instruct"]["rummlu_pct"], 90.0)
        self.assertGreaterEqual(by_slug["qwen2.5_coder_3b_instruct"]["rummlu_pct"], 90.0)

    def test_135m_lora_humaneval_zero_holds_at_fair_cap(self) -> None:
        """135M base and adapter are 0/40 at cap 512 too; not a truncation artifact."""
        entry = next(a for a in self.matrix["adapters"] if a["adapter"] == "smollm2_135m_instruct")
        cap = entry["humaneval_cap512"]
        self.assertEqual(cap["pass_at_1_pct"], {"base": 0.0, "lora": 0.0})
        self.assertEqual(cap["not_run"], {"base": 0, "lora": 0})
        rows = [
            json.loads(line)
            for line in (REPO_ROOT / "reports" / "humaneval_135m_lora_cap512_2026-12-16.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 80)
        self.assertEqual(sum(1 for r in rows if r.get("passed")), 0)

    def test_17b_lora_humaneval_zero_is_not_a_cap_artifact(self) -> None:
        """The published 1.7B adapter's 0/40 holds at a fair cap; its base stays 20%."""
        entry = next(a for a in self.matrix["adapters"] if a["adapter"] == "smollm2_1.7b_instruct")
        cap = entry["humaneval_cap512"]
        self.assertEqual(cap["pass_at_1_pct"]["base"], 20.0)
        self.assertEqual(cap["pass_at_1_pct"]["lora"], 0.0)
        self.assertEqual(cap["not_run"], {"base": 0, "lora": 0})
        self.assertEqual(cap["counts"]["lora"], 0)
        # Raw outputs reproduce the cap-512 figures and show prose, not code, for the adapter.
        rows = [
            json.loads(line)
            for line in (REPO_ROOT / "reports" / "humaneval_17b_lora_cap512_2026-12-16.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        lora = [r for r in rows if r["variant"] == "lora"]
        self.assertEqual(len(lora), 40)
        prose = sum(1 for r in lora if "def " not in r["raw_output"])
        self.assertEqual(prose, 38)

    def test_cap512_followup_corrects_the_truncation_bias(self) -> None:
        """HumanEval at cap 512 is the fair comparison; cap 150 truncated verbose 3B bases."""
        cmp = self.matrix["humaneval_cap_comparison"]
        old = cmp["suite_cap_150"]
        fair = cmp["fair_cap_512"]
        # Both 3B bases improve substantially at a fair cap; SmolLM2-1.7B is unaffected.
        self.assertGreater(fair["qwen2.5_3b_instruct"]["pct"], old["qwen2.5_3b_instruct"]["pct"])
        self.assertGreater(fair["qwen2.5_coder_3b_instruct"]["pct"], old["qwen2.5_coder_3b_instruct"]["pct"])
        self.assertEqual(fair["smollm2_1.7b"]["pct"], old["smollm2_1.7b"]["pct"])
        # The 3B bases are no longer clearly below the 1.7B base at cap 512.
        self.assertGreaterEqual(fair["qwen2.5_3b_instruct"]["pct"], 15.0)
        self.assertGreaterEqual(fair["qwen2.5_coder_3b_instruct"]["pct"], 20.0)
        # The cap-150 truncation evidence: def outputs lacking return at cap 150.
        self.assertGreater(old["qwen2.5_3b_instruct"]["def_without_return"], 0)
        self.assertEqual(fair["qwen2.5_coder_3b_instruct"]["def_without_return"], 0)

    def test_cap512_raw_outputs_match_reports(self) -> None:
        for slug in ("qwen2.5_3b_instruct", "qwen2.5_coder_3b_instruct", "smollm2_1.7b"):
            cap512 = self._source(f"humaneval_probe_{slug}_cap512_2026-12-16.json")
            rows = [
                json.loads(line)
                for line in (REPO_ROOT / "reports" / cap512["raw_outputs"].split("reports")[-1].lstrip("\\/"))
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 40, slug)
            passed = sum(1 for r in rows if r.get("outcome") == "passed")
            self.assertEqual(passed, cap512["correct"], slug)
            self.assertEqual(round(passed / 40 * 100, 1), cap512["pass_at_1_pct"], slug)
            self.assertEqual(cap512["not_run"], 0, slug)

    def test_placeholder_share_reproduces_the_quoted_26_7_pct(self) -> None:
        """The 26.7% target-placeholder figure must be reproducible from a report.

        Definition: substring occurrences / whitespace words in assistant messages
        of the first 5,000 dialogues (quality-sorted head, not a random sample).
        A stricter standalone-token definition gives 21.01%; both are recorded.
        """
        report = json.loads((REPO_ROOT / "reports" / "placeholder_share_2026-12-17.json").read_text(encoding="utf-8"))
        first = report["first_5000_dialogues"]
        self.assertEqual(first["placeholder_share_pct_substring"], 26.71)
        self.assertEqual(first["placeholder_occurrences_substring"], 95035)
        self.assertEqual(first["assistant_messages"], 5035)
        self.assertEqual(round(first["placeholders_per_message_substring"], 1), 18.9)
        self.assertEqual(first["placeholder_share_pct_standalone_token"], 21.01)
        full = report["full_sft_export"]
        self.assertEqual(full["dialogues"], 128019)
        self.assertEqual(full["placeholder_share_pct_substring"], 27.4)

    def test_ppl_recipe_2x2_disproves_the_stripped_improvement(self) -> None:
        """The stripped-PPL improvement is recipe-dependent: benchmark recipe shows worse."""
        r = self.matrix["ppl_recipe_2x2"]["results"]
        # Benchmark chat-template recipe: adapter is worse on both raw and stripped text.
        self.assertGreater(r["chat_raw"]["lora"]["perplexity"], r["chat_raw"]["base"]["perplexity"])
        self.assertGreater(r["chat_stripped"]["lora"]["perplexity"], r["chat_stripped"]["base"]["perplexity"])
        # Raw chat-template values reproduce the committed benchmark report exactly.
        self.assertEqual(r["chat_raw"]["base"]["perplexity"], 5.8058)
        self.assertEqual(r["chat_raw"]["lora"]["perplexity"], 6.804)
        # The legacy newline-join probe is the only cell showing an improvement.
        self.assertLess(r["legacy_stripped"]["lora"]["perplexity"], r["legacy_stripped"]["base"]["perplexity"])
        self.assertEqual(r["legacy_stripped"]["base"]["perplexity"], 6.9693)
        self.assertEqual(r["legacy_stripped"]["lora"]["perplexity"], 6.7253)

    def test_ppl_base_comparison_prefers_1_7b_base_on_domain_text(self) -> None:
        """Tokenizer-independent BPB: SmolLM2-1.7B base beats both 3B bases on the corpus."""
        models = self.matrix["ppl_base_comparison"]["models"]
        self.assertLess(models["SmolLM2-1.7B base"]["bpb"], models["Qwen2.5-3B base"]["bpb"])
        self.assertLess(models["SmolLM2-1.7B base"]["bpb"], models["Qwen2.5-Coder-3B base"]["bpb"])
        # Same rendered bytes for all four models: BPB comparison is over identical text.
        for name, row in models.items():
            self.assertGreater(row["tokens"], 0, name)

    def test_no_adapter_is_quality_approved(self) -> None:
        registry = json.loads((REPO_ROOT / "lora_adapters" / "registry.json").read_text(encoding="utf-8"))
        approved = [a["slug"] for a in registry["adapters"] if a.get("quality_approved") is True]
        self.assertEqual(approved, [], "quality_approved is a human decision; the matrix must not imply one")

    def test_expected_three_rows(self) -> None:
        self.assertEqual(len(self.matrix["adapters"]), 3)
        self.assertIs(self.by_adapter["smollm2_135m_instruct (placeholder-drop retrain)"]["published"], False)
        # The two published adapters carry an immutable Hub revision.
        for slug in ("smollm2_135m_instruct", "smollm2_1.7b_instruct"):
            rev = self.by_adapter[slug].get("adapter_revision", "")
            self.assertRegex(rev, r"^[0-9a-f]{40}$", f"{slug} must pin its Hub revision")

    def test_rummlu_lora_not_better_than_base(self) -> None:
        for entry in self.matrix["adapters"]:
            self.assertLessEqual(
                entry["rummlu_pct"]["lora"],
                entry["rummlu_pct"]["base"],
                f"{entry['adapter']}: adapter must not beat base on RuMMLU (no quality approval)",
            )


if __name__ == "__main__":
    unittest.main()
