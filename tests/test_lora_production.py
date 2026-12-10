"""Registry-driven production adapter selection and path safety."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ricc.lora.production import default_adapter, local_adapter_path, resolve_adapter


def _synthetic_registry(root: Path, weights: bytes = b"weights") -> dict:
    """One compliant + quality-approved entry whose digest matches `weights`."""
    import hashlib

    entry = {
        "slug": "demo_adapter",
        "base_model": "Org/Base-Model",
        "base_model_revision": "a" * 40,
        "hf_model_revision": "b" * 40,
        "hf_model_repo": "org/adapters",
        "policy_compliant": True,
        "quality_approved": True,
        "safetensors_sha256": hashlib.sha256(weights).hexdigest(),
        "safetensors_bytes": len(weights),
    }
    (root / "lora_adapters").mkdir(parents=True, exist_ok=True)
    (root / "lora_adapters/registry.json").write_text(json.dumps({"adapters": [entry]}), encoding="utf-8")
    return entry


class TestProductionAdapterResolution(unittest.TestCase):
    def test_repository_default_requires_quality_approval(self):
        # The sole policy-compliant registry adapter (a full-epoch run)
        # carries no quality verdict: its measured benchmark results do
        # not approve it for production, so there is no silent default.
        with self.assertRaisesRegex(RuntimeError, "quality-approved"):
            default_adapter()

    def test_local_weights_select_local_not_hub(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _synthetic_registry(root)
            spec = default_adapter(root)
            self.assertEqual(spec.source, "hub")
            adapter = root / "lora_adapters" / spec.slug
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            spec = default_adapter(root)
            self.assertEqual(spec.source, "local")
            self.assertEqual(local_adapter_path(spec, root), adapter.resolve())

    def test_local_weights_digest_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _synthetic_registry(root)
            adapter = root / "lora_adapters" / "demo_adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"weigths")  # same size, wrong digest
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "do not match the registry SHA-256"):
                default_adapter(root)

    def _legacy_root(self, directory: str, *, with_weights: bool) -> Path:
        root = Path(directory)
        (root / "lora_adapters").mkdir()
        registry = json.loads(Path("lora_adapters/registry.json").read_text(encoding="utf-8"))
        for entry in registry["adapters"]:
            if entry.get("slug") == "qwen2.5_1.5b_instruct":
                # Simulate an unverified legacy checkout: no recorded digest.
                entry["safetensors_sha256"] = None
                entry["safetensors_bytes"] = None
        (root / "lora_adapters/registry.json").write_text(json.dumps(registry), encoding="utf-8")
        if with_weights:
            adapter = root / "lora_adapters" / "qwen2.5_1.5b_instruct"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        return root

    def test_experimental_adapter_is_explicitly_not_production(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._legacy_root(directory, with_weights=True)
            with self.assertWarnsRegex(UserWarning, "historical/experimental"):
                spec = resolve_adapter("qwen2.5_1.5b_instruct", root=root)
            self.assertFalse(spec.policy_compliant)
            self.assertEqual(spec.source, "local")

    def test_legacy_adapter_requires_explicit_local_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            bare_root = self._legacy_root(directory, with_weights=False)
            with self.assertRaisesRegex(RuntimeError, "not production-compliant"):
                resolve_adapter("qwen2.5_1.5b_instruct", root=bare_root)
        with tempfile.TemporaryDirectory() as directory:
            root = self._legacy_root(directory, with_weights=True)
            with self.assertWarnsRegex(UserWarning, "historical/experimental"):
                spec = resolve_adapter("qwen2.5_1.5b_instruct", root=root)
            self.assertEqual(spec.source, "local")
            self.assertFalse(spec.policy_compliant)

    def test_legacy_adapter_cannot_be_forced_to_hub(self):
        with self.assertRaisesRegex(RuntimeError, "cannot be selected as a pinned Hub release"):
            resolve_adapter("qwen2.5_1.5b_instruct", source="hub")

    def test_unknown_or_unsafe_adapter_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid adapter"):
            resolve_adapter("../outside")
        with self.assertRaisesRegex(RuntimeError, "not uniquely declared"):
            resolve_adapter("not-in-registry")


if __name__ == "__main__":
    unittest.main()
