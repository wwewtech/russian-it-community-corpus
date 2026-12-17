"""Release catalog and provenance are derived from verified registry records."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.release_catalog import validate_registry, write_release_catalog


class ReleaseCatalogTest(unittest.TestCase):
    def test_catalog_uses_registry_base_and_immutable_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = {
                "adapters": [
                    {
                        "slug": "smollm2_135m_instruct",
                        "base_model": "acme/actual-base",
                        "base_model_revision": "1" * 40,
                        "hf_model_revision": "2" * 40,
                        "policy_compliant": True,
                        "actual_steps": 8,
                        "required_steps": 8,
                        "corpus_coverage_pct": 100.0,
                        "safetensors_bytes": 1024,
                        "safetensors_sha256": "3" * 64,
                        "local_path": "lora_adapters/smollm2_135m_instruct/",
                    }
                ]
            }
            path = root / "registry.json"
            path.write_text(json.dumps(registry), encoding="utf-8")
            validate_registry(path)
            report = {
                "repo_id": "owner/repo",
                "revision": "2" * 40,
                "adapters": [
                    {
                        "id": "smollm2_135m_instruct",
                        "final": True,
                        "base_model": "acme/actual-base",
                        "classification": "full",
                        "actual_steps": 8,
                        "required_steps": 8,
                        "train_dialogues": 64,
                    },
                    {"id": "legacy", "final": False, "classification": "legacy_no_provenance"},
                ],
            }
            with patch("ricc.settings.settings") as settings:
                settings.REPORTS_DIR = root / "reports"
                write_release_catalog(root, report, path)
            card = (root / "reports/HF_MODEL_CARD.md").read_text(encoding="utf-8")
            self.assertIn('model_id = "acme/actual-base"', card)
            self.assertIn(f'base_revision = "{"1" * 40}"', card)
            self.assertIn(f'adapter_revision = "{"2" * 40}"', card)
            self.assertNotIn("Qwen2.5", card)
            self.assertIn("Legacy adapters without training provenance", card)

    def test_generator_writes_lf_only_outputs(self):
        """All three generated outputs must be LF-only on every platform.

        On Windows `Path.write_text` defaults to CRLF; the hf_hub_audit.json
        write lacked `newline="\\n"`, so every catalog run (and the test that
        invokes the CLI) rewrote 1,316 extra bytes and dirtied the tree.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = {
                "adapters": [
                    {
                        "slug": "smollm2_135m_instruct",
                        "base_model": "acme/actual-base",
                        "base_model_revision": "1" * 40,
                        "hf_model_revision": "2" * 40,
                        "policy_compliant": True,
                        "actual_steps": 8,
                        "required_steps": 8,
                        "corpus_coverage_pct": 100.0,
                        "safetensors_bytes": 1024,
                        "safetensors_sha256": "3" * 64,
                        "local_path": "lora_adapters/smollm2_135m_instruct/",
                    }
                ]
            }
            path = root / "registry.json"
            path.write_text(json.dumps(registry), encoding="utf-8")
            report = {
                "repo_id": "owner/repo",
                "revision": "2" * 40,
                "adapters": [
                    {
                        "id": "smollm2_135m_instruct",
                        "final": True,
                        "base_model": "acme/actual-base",
                        "classification": "full",
                        "actual_steps": 8,
                        "required_steps": 8,
                        "train_dialogues": 64,
                    }
                ],
            }
            with patch("ricc.settings.settings") as settings:
                settings.REPORTS_DIR = root / "reports"
                write_release_catalog(root, report, path)
            for name in ("HF_MODEL_CARD.md", "LORA_MODEL_ZOO.md", "hf_hub_audit.json"):
                raw = (root / "reports" / name).read_bytes()
                self.assertNotIn(b"\r\n", raw, f"{name} was written with CRLF")

    def test_model_card_includes_measured_limitations(self):
        """The public card must carry the measured 2026-12-16 caveats.

        A full epoch proves the run, not capability: the card quotes the
        evaluation matrix so it cannot read as a quality claim.
        """
        from scripts.release_catalog import measured_limitations

        section = measured_limitations()
        self.assertIsNotNone(section, "eval matrix must be present for the public card")
        assert section is not None
        self.assertIn("RuMMLU CS 50q: base 56.0% vs adapter 6.0%", section)
        self.assertIn("HumanEval 40 tasks: base 20.0% vs adapter 0.0%", section)
        self.assertIn("quality_approved", section)
        # The unpublished 135M drop retrain must NOT appear on the public card.
        self.assertNotIn("placeholder-drop retrain", section)
        # HumanEval cap caveat must be public: 150 truncates verbose models.
        self.assertIn("HumanEval generation cap", section)
        self.assertIn("17.5% at 512", section)
        self.assertIn("cap-512", section)

    def test_model_card_includes_measured_limitations_when_building(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = {
                "adapters": [
                    {
                        "slug": "smollm2_135m_instruct",
                        "base_model": "acme/actual-base",
                        "base_model_revision": "1" * 40,
                        "hf_model_revision": "2" * 40,
                        "policy_compliant": True,
                        "actual_steps": 8,
                        "required_steps": 8,
                        "corpus_coverage_pct": 100.0,
                        "safetensors_bytes": 1024,
                        "safetensors_sha256": "3" * 64,
                        "local_path": "lora_adapters/smollm2_135m_instruct/",
                    }
                ]
            }
            path = root / "registry.json"
            path.write_text(json.dumps(registry), encoding="utf-8")
            # The card reads the matrix from the same root; copy it in.
            reports = root / "reports"
            reports.mkdir()
            (reports / "eval_matrix_2026-12-16.json").write_text(
                (Path(__file__).resolve().parent.parent / "reports" / "eval_matrix_2026-12-16.json").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            report = {
                "repo_id": "owner/repo",
                "revision": "2" * 40,
                "adapters": [
                    {
                        "id": "smollm2_135m_instruct",
                        "final": True,
                        "base_model": "acme/actual-base",
                        "classification": "full",
                        "actual_steps": 8,
                        "required_steps": 8,
                        "train_dialogues": 64,
                    }
                ],
            }
            with patch("ricc.settings.settings") as settings:
                settings.REPORTS_DIR = root / "reports"
                write_release_catalog(root, report, path)
            card = (root / "reports/HF_MODEL_CARD.md").read_text(encoding="utf-8")
            self.assertIn("## Measured limitations (2026-12-16)", card)
            self.assertIn("not capability improvements", card)
            self.assertIn("have been withdrawn", card)

    def test_mismatched_registry_pin_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            path.write_text(
                json.dumps(
                    {
                        "adapters": [
                            {
                                "slug": "alpha",
                                "base_model": "acme/base",
                                "base_model_revision": "not-a-commit",
                                "hf_model_revision": "2" * 40,
                                "policy_compliant": True,
                                "actual_steps": 8,
                                "required_steps": 8,
                                "corpus_coverage_pct": 100.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "base_model_revision"):
                validate_registry(path)


if __name__ == "__main__":
    unittest.main()
