"""The HumanEval generation cap must be configurable, not hard-coded to 150.

Measured 2026-12-16: with the old fixed 150-token cap, verbose Qwen2.5-3B
bases were truncated mid-function (20/32 `def` outputs lacked a `return`)
and scored 5.0%/2.5% instead of their fair-cap 17.5%/22.5%. These tests pin
the parameter and its propagation into the report and raw rows.
"""

from __future__ import annotations

import inspect
import unittest
from unittest.mock import patch

from ricc.evaluation.official_academic_benchmarks import (
    _evaluate_humaneval_suite,
    run_official_academic_benchmarks,
)


class TestHumanevalGenerationCap(unittest.TestCase):
    def test_suite_uses_configured_cap_not_hardcoded_150(self) -> None:
        """The suite must pass the configured cap to every generator call."""
        calls: list[int] = []

        def gen(prompt: str, max_tokens: int) -> str:
            calls.append(max_tokens)
            return "def f():\n    return 1\n"

        records: list[dict] = []
        from ricc.evaluation.official_academic_benchmarks import HUMANEVAL_TASKS

        tasks = HUMANEVAL_TASKS[:2]
        with (
            patch("ricc.evaluation.official_academic_benchmarks.HUMANEVAL_TASKS", tasks),
            patch("ricc.evaluation.official_academic_benchmarks.execute_humaneval_code", return_value=True),
            patch("ricc.evaluation.official_academic_benchmarks.LocalRAGPipeline") as rag_cls,
        ):
            rag_cls.return_value.search.return_value = []
            rag_cls.return_value.__len__.return_value = 1
            _evaluate_humaneval_suite(gen, gen, rag_cls.return_value, "container", records.append, max_new_tokens=512)

        self.assertTrue(calls, "generator must be called")
        self.assertTrue(all(cap == 512 for cap in calls), f"expected cap 512, got {set(calls)}")
        self.assertTrue(all(r["max_new_tokens"] == 512 for r in records), "raw rows must record the cap")
        self.assertEqual(len(records), 2 * 4, "2 tasks x 4 variants")

    def test_default_cap_is_512_not_150(self) -> None:
        params = inspect.signature(_evaluate_humaneval_suite).parameters
        self.assertEqual(params["max_new_tokens"].default, 512)
        run_params = inspect.signature(run_official_academic_benchmarks).parameters
        self.assertIn("humaneval_max_new_tokens", run_params)
        self.assertEqual(run_params["humaneval_max_new_tokens"].default, 512)

    def test_openapi_cli_exposes_the_flag_with_512_default(self) -> None:
        src = inspect.getsource(__import__("ricc.evaluation.official_academic_benchmarks", fromlist=["main"]).main)
        self.assertIn("--humaneval-max-new-tokens", src)
        self.assertIn("default=512", src)

    def test_nonpositive_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _evaluate_humaneval_suite(
                lambda p, n: "", lambda p, n: "", None, "container", lambda r: None, max_new_tokens=0
            )


if __name__ == "__main__":
    unittest.main()
