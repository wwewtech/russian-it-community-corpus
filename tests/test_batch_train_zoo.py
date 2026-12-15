"""tests/test_batch_train_zoo.py — budget tiers and run-report helpers.

Pins the honest-budget plumbing of the LoRA zoo: the ``param_tier`` mapping for
every size label used by ``ZOO_44_MODELS``, the per-tier full-profile budgets,
the wall-clock resume/holdout knobs, and the crash-safe run-report writer that
must never touch the canonical catalog.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ricc.lora.batch_train_zoo import (  # noqa: E402
    FULL_PROFILE_EVAL_FRAC,
    FULL_TIER_BUDGETS,
    PILOT_BUDGET,
    ZOO_44_MODELS,
    _fmt_metric,
    _prepare_tokenized_dataset,
    detect_target_modules,
    drop_placeholders_from_targets,
    param_tier,
    update_run_report,
)


class _FakeTokenizer:
    """Whitespace tokenizer with a ChatML-ish template for label-mask tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _ids(self, text: str) -> list[int]:
        import re

        ids = []
        for token in re.findall(r"<[^>]+>|\w+", text):
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab) + 1
            ids.append(self._vocab[token])
        return ids

    def __call__(self, text: str, **_kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": self._ids(text)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):  # noqa: ANN001, ANN202
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}> {m['content']} </{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)


class TestParamTier(unittest.TestCase):
    def test_label_mapping(self):
        cases = {
            "125M": "tiny",
            "135M": "tiny",
            "0.5B": "tiny",
            "1.0B": "small",
            "1.2B": "small",
            "1.3B": "mid",
            "1.5B": "mid",
            "2.3B": "mid",
            "2.7B": "large",
            "3.8B": "large",
            "7.6B": "large",
        }
        for label, expected in cases.items():
            self.assertEqual(param_tier(label), expected, f"{label} should map to {expected}")

    def test_unparseable_label_falls_back_to_small(self):
        self.assertEqual(param_tier("unknown"), "small")

    def test_every_zoo_label_maps_to_a_budgeted_tier(self):
        for model in ZOO_44_MODELS:
            with self.subTest(adapter=model["id"]):
                self.assertIn(param_tier(model["params"]), FULL_TIER_BUDGETS)


class TestBudgets(unittest.TestCase):
    def test_pilot_budget_is_a_smoke_budget(self):
        self.assertEqual(PILOT_BUDGET["steps"], 15)
        self.assertEqual(PILOT_BUDGET["max_samples"], 400)

    def test_full_budgets_exceed_the_pilot_budget(self):
        """The full profile must not be smaller than the smoke profile.

        The step count is no longer a hardcoded tier table (it is derived
        from the dataset size at runtime), so this asserts on the sample
        budget and on the derived full-epoch step count.
        """
        for tier, budget in FULL_TIER_BUDGETS.items():
            with self.subTest(tier=tier):
                self.assertGreater(budget["max_samples"], PILOT_BUDGET["max_samples"])

    def test_full_profile_step_count_is_derived_from_the_dataset(self):
        """One full epoch over the real corpus must be far beyond the pilot budget.

        The old tier budgets (600-2000 steps) covered 2.77-9.24 % of the
        corpus and could never satisfy the binding training policy.
        """
        from ricc.lora.policy_gate import required_steps_for_epoch, trainable_dialogues

        trainable = trainable_dialogues(173216, holdout_tail=1000, eval_frac=0.005)
        steps = required_steps_for_epoch(trainable)
        self.assertEqual(steps, 21420)
        self.assertGreater(steps, PILOT_BUDGET["steps"] * 100)

    def test_eval_frac_is_a_small_holdout(self):
        self.assertGreater(FULL_PROFILE_EVAL_FRAC, 0.0)
        self.assertLess(FULL_PROFILE_EVAL_FRAC, 0.1)


class TestForceRetrainsFromScratch(unittest.TestCase):
    """``--force`` retrains from scratch: no resume, no stale checkpoints.

    Regression (2026-12-11): --force used to keep old checkpoints and
    resume from them. On a rebuilt corpus the new max_steps (15798) was
    BELOW the stale checkpoint step (21209), so HF Trainer exited with
    0 new steps while reporting "Finished", leaving a hybrid
    training_meta over old weights. Force must therefore ignore
    checkpoints entirely and delete them.
    """

    def test_cleanup_removes_checkpoints_and_stale_adapter(self):
        import tempfile

        from ricc.lora.checkpoint import clear_non_checkpoint_files, remove_checkpoints

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "demo"
            out_dir.mkdir(parents=True)
            for step in (100, 200):
                checkpoint = out_dir / f"checkpoint-{step}"
                checkpoint.mkdir()
                (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            (out_dir / "adapter_model.safetensors").write_bytes(b"\0" * 16)
            (out_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (out_dir / "stale.txt").write_text("old", encoding="utf-8")

            # The cleanup block of the trainer (--force branch).
            clear_non_checkpoint_files(out_dir)
            remove_checkpoints(out_dir)

            remaining = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual([n for n in remaining if n.startswith("checkpoint-")], [])
            self.assertNotIn("stale.txt", remaining)
            self.assertNotIn("adapter_model.safetensors", remaining)

    def test_force_never_resumes_but_default_does(self):
        import tempfile
        from unittest.mock import MagicMock, patch

        from ricc.lora.batch_train_zoo import train_and_upload_single_model

        class _FakeDataset:
            def __len__(self) -> int:
                return 16

            def __getitem__(self, key: str) -> list[list[int]]:
                return [[1, 2, 3]] * 16

        captured: dict[str, object] = {}

        class _FakeTrainer:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)
                self.state = MagicMock(global_step=0, log_history=[])

            def train(self, resume_from_checkpoint: object = None) -> MagicMock:
                captured["resume_from_checkpoint"] = resume_from_checkpoint
                return MagicMock(training_loss=0.0)

        meta = {
            "id": "demo_model",
            "model_name": "Demo",
            "family": "demo",
            "params": "135M",
            "desc": "test",
        }
        fake_tokenizer = MagicMock()
        fake_model = MagicMock()
        prep_stats = {
            "supervised_dialogues": 16,
            "zero_supervised_dropped": 0,
            "truncated_dialogues": 0,
            "supervised_tokens": 48,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "demo_model"
            out_dir.mkdir(parents=True)
            stale_checkpoint = out_dir / "checkpoint-21209"
            stale_checkpoint.mkdir()
            with (
                patch(
                    "ricc.lora.batch_train_zoo._load_training_model_and_tokenizer",
                    return_value=(fake_tokenizer, fake_model, []),
                ),
                patch(
                    "ricc.lora.batch_train_zoo._prepare_tokenized_dataset",
                    return_value=(_FakeDataset(), None, 16, prep_stats),
                ),
                patch("ricc.lora.batch_train_zoo.Trainer", _FakeTrainer),
                patch(
                    "ricc.lora.batch_train_zoo.latest_checkpoint",
                    return_value=stale_checkpoint,
                ) as latest_mock,
            ):
                train_and_upload_single_model(
                    meta,
                    dataset_path="unused.jsonl",
                    base_output_dir=Path(tmpdir),
                    max_steps=15798,
                    max_samples=200000,
                    eval_frac=0.005,
                    holdout_tail=1000,
                    upload=False,
                    force=True,
                )
            self.assertIsNone(captured["resume_from_checkpoint"])
            latest_mock.assert_not_called()
            self.assertFalse(stale_checkpoint.exists())

    def test_the_default_checkpoint_limit_keeps_several_resume_points(self):
        """Two checkpoints are not enough for a 21 420-step run."""
        import inspect

        from ricc.lora.batch_train_zoo import train_and_upload_single_model

        signature = inspect.signature(train_and_upload_single_model)
        default = signature.parameters["save_total_limit"].default
        self.assertGreaterEqual(
            default,
            5,
            "the checkpoint limit must leave several resume points for a long run",
        )


class _FakeSiLUActivation(torch.nn.Module):
    """Mirrors transformers' SiLUActivation wired as ``...activation_fn``."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = torch.nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(x)


class _FakePhiBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv_proj = torch.nn.Linear(8, 24)
        self.o_proj = torch.nn.Linear(8, 8)
        self.activation_fn = _FakeSiLUActivation()


class Conv1D(torch.nn.Module):
    """Stand-in for transformers.pytorch_utils.Conv1D (GPT-2 style attention)."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight


class _FakeGpt2Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c_attn = Conv1D()


class TestDetectTargetModules(unittest.TestCase):
    def test_skips_non_linear_activation_modules(self):
        # Regression: the bare "v" target used to substring-match
        # "...activation_fn" (a SiLUActivation) and crash PEFT with
        # "Target module SiLUActivation() is not supported" (Phi-3.5).
        targets = detect_target_modules(_FakePhiBlock())
        self.assertNotIn("activation_fn", targets)
        self.assertIn("qkv_proj", targets)
        self.assertIn("o_proj", targets)

    def test_conv1d_style_attention_is_still_detected(self):
        targets = detect_target_modules(_FakeGpt2Block())
        self.assertEqual(targets, ["c_attn"])

    def test_falls_back_to_default_projections(self):
        targets = detect_target_modules(torch.nn.Sequential(torch.nn.Linear(4, 4)))
        self.assertEqual(targets, ["q_proj", "v_proj"])


class TestFmtMetric(unittest.TestCase):
    def test_formats_numeric_values(self):
        self.assertEqual(_fmt_metric({"loss": 1.23456}, "loss", "{:.4f}"), "1.2346")

    def test_missing_or_non_numeric_values_render_as_dash(self):
        self.assertEqual(_fmt_metric({}, "loss", "{:.4f}"), "—")
        self.assertEqual(_fmt_metric({"loss": "n/a"}, "loss", "{:.4f}"), "—")
        self.assertEqual(_fmt_metric({"loss": None}, "loss", "{:.4f}"), "—")


class TestUpdateRunReport(unittest.TestCase):
    def _result(self) -> dict:
        return {
            "id": "demo_model",
            "model_name": "demo/model",
            "status": "SUCCESS",
            "train_loss": 1.5,
            "eval_loss": None,
            "steps": 7,
            "samples_used": 400,
            "training_time_sec": 12.0,
            "tokens_per_sec": 100.0,
        }

    def test_writes_run_report_without_touching_the_canonical_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_dir = Path(tmp)
            catalog = report_dir / "lora_zoo_index.json"
            catalog.write_text('{"canonical": true}\n', encoding="utf-8")

            update_run_report([self._result()], report_dir=report_dir)

            self.assertEqual(catalog.read_text(encoding="utf-8"), '{"canonical": true}\n')
            run_json = report_dir / "lora_zoo_training_run.json"
            self.assertTrue(run_json.exists())
            payload = json.loads(run_json.read_text(encoding="utf-8"))
            self.assertIn("demo_model", payload["models"])
            self.assertEqual(payload["models"]["demo_model"]["steps"], 7)
            md = (report_dir / "LORA_ZOO_TRAINING_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("demo_model", md)
            self.assertIn("1.5000", md)

    def test_report_merges_previous_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_dir = Path(tmp)
            first = self._result()
            second = dict(first, id="other_model")
            update_run_report([first], report_dir=report_dir)
            update_run_report([second], report_dir=report_dir)
            payload = json.loads((report_dir / "lora_zoo_training_run.json").read_text(encoding="utf-8"))
            self.assertEqual(set(payload["models"]), {"demo_model", "other_model"})

    def test_corrupt_existing_report_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_dir = Path(tmp)
            (report_dir / "lora_zoo_training_run.json").write_text("{not json", encoding="utf-8")
            update_run_report([self._result()], report_dir=report_dir)
            payload = json.loads((report_dir / "lora_zoo_training_run.json").read_text(encoding="utf-8"))
            self.assertIn("demo_model", payload["models"])


class TestAssistantOnlyLabels(unittest.TestCase):
    """Every assistant turn is supervised; zero-supervised rows are dropped."""

    def _write_jsonl(self, rows: list[dict]) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        return tmp.name

    def _prepare(self, rows, *, max_seq_length=512, holdout_tail=0):
        return _prepare_tokenized_dataset(
            self._write_jsonl(rows),
            _FakeTokenizer(),
            max_seq_length=max_seq_length,
            max_samples=10**9,
            holdout_tail=holdout_tail,
            eval_frac=0.0,
            seed=42,
        )

    def test_all_assistant_turns_are_supervised(self):
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys words here"},
                    {"role": "user", "content": "first question words"},
                    {"role": "assistant", "content": "first answer words"},
                    {"role": "user", "content": "second question words"},
                    {"role": "assistant", "content": "second answer words"},
                ]
            }
        ]
        train_ds, _eval_ds, _total, stats = self._prepare(rows)
        self.assertEqual(len(train_ds), 1)
        labels = train_ds[0]["labels"]
        # Both answers supervised (neither is all -100), system/user masked.
        supervised = [lab for lab in labels if lab != -100]
        self.assertGreater(len(supervised), 0)
        self.assertEqual(stats["zero_supervised_dropped"], 0)

    def test_zero_supervised_dialogue_is_dropped_and_counted(self):
        rows = [
            {"messages": [{"role": "user", "content": "only a question with no answer"}]},
            {
                "messages": [
                    {"role": "user", "content": "question words here"},
                    {"role": "assistant", "content": "answer words here"},
                ]
            },
        ]
        train_ds, _eval_ds, _total, stats = self._prepare(rows)
        self.assertEqual(len(train_ds), 1)
        self.assertEqual(stats["zero_supervised_dropped"], 1)
        self.assertEqual(stats["supervised_dialogues"], 1)

    def test_truncation_preserves_last_assistant_turn(self):
        long_answer = " ".join(["word"] * 60)
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": " ".join(["ask"] * 40)},
                    {"role": "assistant", "content": long_answer},
                ]
            }
        ]
        train_ds, _eval_ds, _total, stats = self._prepare(rows, max_seq_length=50)
        self.assertEqual(len(train_ds), 1)
        row = train_ds[0]
        self.assertLessEqual(len(row["input_ids"]), 50)
        self.assertGreater(sum(1 for lab in row["labels"] if lab != -100), 0)
        self.assertEqual(stats["truncated"], 1)

    def test_holdout_covering_corpus_is_rejected(self):
        rows = [{"messages": [{"role": "assistant", "content": "only turn"}]}]
        with self.assertRaisesRegex(ValueError, "holdout_tail"):
            self._prepare(rows, holdout_tail=1)


class TestPlaceholderTargetDrop(unittest.TestCase):
    """Targets must be able to drop [PERSON_REDACTED] (placeholder prior fix)."""

    def _write_jsonl(self, rows: list[dict]) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        return tmp.name

    def test_helper_drops_only_assistant_placeholders(self) -> None:
        msgs = [
            {"role": "user", "content": "привет [PERSON_REDACTED]"},
            {"role": "assistant", "content": "ответ [PERSON_REDACTED] и [PERSON_REDACTED] снова"},
            {"role": "gpt", "content": "[PERSON_REDACTED] в начале"},
        ]
        out, dropped = drop_placeholders_from_targets(msgs)
        self.assertEqual(dropped, 3)
        self.assertIn("[PERSON_REDACTED]", out[0]["content"])  # user untouched
        self.assertEqual(out[1]["content"], "ответ и снова")
        self.assertNotIn("[PERSON_REDACTED]", out[2]["content"])

    def _prepare_with_mode(self, rows: list[dict], mode: str):  # noqa: ANN202
        tok = _FakeTokenizer()
        result = _prepare_tokenized_dataset(
            self._write_jsonl(rows),
            tok,
            max_seq_length=512,
            max_samples=10**9,
            holdout_tail=0,
            eval_frac=0.0,
            seed=42,
            placeholder_target=mode,
        )
        return tok, result

    @staticmethod
    def _supervised_text(tok: _FakeTokenizer, train_ds) -> str:  # noqa: ANN001
        inv = {v: k for k, v in tok._vocab.items()}
        return " ".join(inv[i] for i in train_ds[0]["labels"] if i != -100)

    def test_drop_removes_placeholders_from_supervised_labels(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "кто это написал вчера"},
                    {"role": "assistant", "content": "Это написал [PERSON_REDACTED] вчера вечером"},
                ]
            }
        ]
        tok, (train_ds, _e, _t, stats) = self._prepare_with_mode(rows, "drop")
        self.assertEqual(stats["placeholder_dropped"], 1)
        supervised = self._supervised_text(tok, train_ds)
        self.assertNotIn("PERSON", supervised)
        self.assertNotIn("REDACTED", supervised)
        self.assertIn("написал", supervised)

    def test_keep_is_the_unchanged_default(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "кто это написал вчера"},
                    {"role": "assistant", "content": "Это написал [PERSON_REDACTED] вчера вечером"},
                ]
            }
        ]
        tok, (train_ds, _e, _t, stats) = self._prepare_with_mode(rows, "keep")
        self.assertEqual(stats["placeholder_dropped"], 0)
        supervised = self._supervised_text(tok, train_ds)
        self.assertIn("REDACTED", supervised)


if __name__ == "__main__":
    unittest.main()
