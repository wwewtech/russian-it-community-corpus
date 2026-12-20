"""Recipe-v2 mixture: decontamination, format and manifest guards."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "reports" / "recipe_mix_manifest.json"
MIX = REPO_ROOT / "logs" / "recipe_v2_mix.jsonl"
EVAL135 = REPO_ROOT / "reports" / "recipe_eval_135m.json"


class RecipeMixTest(unittest.TestCase):
    def test_decontaminator_rejects_benchmark_text(self) -> None:
        from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS, RUMMLU_CS_QUESTIONS
        from scripts.build_recipe_mix import Decontaminator

        guard = Decontaminator(k=8)
        task = HUMANEVAL_TASKS[0]
        self.assertFalse(guard.is_clean(task["prompt"]), "HumanEval prompt must be rejected")
        self.assertFalse(guard.is_clean("def has_close_elements(numbers, threshold):"), "entry point must be rejected")
        q = RUMMLU_CS_QUESTIONS[0]
        self.assertFalse(guard.is_clean(q["question"] + " " + " ".join(q["options"])), "RuMMLU text must be rejected")
        self.assertTrue(guard.is_clean("Как настроить nginx как reverse proxy для FastAPI?"))

    def test_html_cleaner_converts_code_tags(self) -> None:
        from scripts.build_recipe_mix import clean_html

        raw = "Используйте <code>print('x')</code> и <b>жирный</b> текст"
        cleaned = clean_html(raw)
        self.assertIn("`print('x')`", cleaned)
        self.assertNotIn("<code>", cleaned)
        self.assertNotIn("<b>", cleaned)

    def test_mc_user_matches_suite_shape(self) -> None:
        from scripts.build_recipe_mix import mc_user

        text = mc_user("Что такое GIL?", ["один", "два", "три", "четыре"])
        self.assertIn("Вопрос: Что такое GIL?", text)
        self.assertIn("A) один", text)
        self.assertIn("D) четыре", text)
        self.assertIn("Укажи только одну букву правильного ответа (A, B, C или D):", text)

    def test_manifest_is_consistent_with_committed_mixture(self) -> None:
        self.assertTrue(MANIFEST.is_file(), "recipe_mix_manifest.json missing")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_rows"], 9710)
        self.assertEqual(manifest["train_rows"], 8710)
        self.assertEqual(manifest["holdout_rows"], 1000)
        self.assertTrue(manifest["sha256"])
        # Composition must sum to train_rows and include the four recipe pillars.
        self.assertEqual(sum(manifest["composition_train"].values()), manifest["train_rows"])
        for pillar in ("mmlu_ru", "ri2_tech", "russian_code_qa", "magicoder", "smoltalk"):
            self.assertGreater(manifest["composition_train"].get(pillar, 0), 0, pillar)
        # Every raw pool must be larger than or equal to what was taken.
        for name, taken in manifest["composition_train"].items():
            if name == "cloze_mc":
                continue
            self.assertGreaterEqual(manifest["source_stats"][name]["admitted"], taken, name)

    def test_holdout_tail_is_the_canonical_corpus_tail(self) -> None:
        if not MIX.is_file():
            self.skipTest("mixture not built in this checkout (logs/ is gitignored; run scripts/build_recipe_mix.py)")
        mix_rows = [json.loads(line) for line in MIX.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(mix_rows), 9710)
        corpus_path = REPO_ROOT / "dataset_output" / "jsonl" / "sft_openai_messages.jsonl"
        if not corpus_path.is_file():
            self.skipTest("corpus not materialised in this checkout")
        corpus_rows = [
            json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        for mix_row, corpus_row in zip(mix_rows[-1000:], corpus_rows[-1000:], strict=False):
            self.assertEqual(mix_row["messages"], corpus_row["messages"])

    def test_mixture_answers_are_balanced(self) -> None:
        if not MIX.is_file():
            self.skipTest("mixture not built in this checkout (logs/ is gitignored)")
        rows = [json.loads(line) for line in MIX.read_text(encoding="utf-8").splitlines() if line.strip()]
        mcq = [r for r in rows if "Укажи только одну букву" in r["messages"][1]["content"]]
        self.assertGreaterEqual(len(mcq), 1500)
        counts = {k: sum(1 for r in mcq if r["messages"][2]["content"] == k) for k in "ABCD"}
        total = sum(counts.values())
        for letter, n in counts.items():
            self.assertGreater(n / total, 0.2, f"letter {letter} share too low: {counts}")
            self.assertLess(n / total, 0.3, f"letter {letter} share too high: {counts}")


class RecipeEvalReportTest(unittest.TestCase):
    def test_eval_report_shape_and_rescore(self) -> None:
        if not EVAL135.is_file():
            self.skipTest("135M recipe evaluation not run")
        report = json.loads(EVAL135.read_text(encoding="utf-8"))
        self.assertEqual(report["rummlu"]["n"], 50)
        self.assertEqual(report["rummlu"]["trivial_baselines"]["always_B"], 62.0)
        for key in ("base", "lora"):
            self.assertIn(key, report["rummlu"]["accuracy_pct"])
            self.assertIn(key, report["mmlu_ru_tech"]["accuracy_pct"])
        # Raw outputs must rescore to the reported RuMMLU accuracy.
        from ricc.evaluation.official_academic_benchmarks import parse_mc_answer

        raw_path = EVAL135.with_suffix(".jsonl")
        rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for variant in ("base", "lora"):
            correct = sum(
                1
                for r in rows
                if r["benchmark"] == "RuMMLU_CS"
                and r["variant"] == variant
                and parse_mc_answer(r["raw_output"]) == r["expected"]
            )
            self.assertEqual(correct, report["rummlu"]["counts"][variant], variant)


if __name__ == "__main__":
    unittest.main()
