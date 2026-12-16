import json
import tempfile
import unittest
from pathlib import Path

from ricc.validation.hub_reconciliation import (
    PATH_MAPPINGS,
    PINNED_HUB_REPO_ID,
    PINNED_HUB_REVISION,
    generate_reconciliation_report,
    load_pinned_hub_manifest,
    reconcile_artifacts,
)


class TestHubReconciliation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)

        self.mock_local_manifest = {
            "schema_version": 1,
            "artifacts": [
                {
                    "path": "dataset_output/parquet/full_clean_messages.parquet",
                    "sha256": "localhash1",
                    "bytes": 1000,
                    "rows": 50,
                },
                {
                    "path": "dataset_output/parquet/sft_dialogues.parquet",
                    "sha256": "localhash2",
                    "bytes": 2000,
                    "rows": 100,
                },
                {
                    "path": "dataset_output/parquet/rag_knowledge_base.parquet",
                    "sha256": "localhash3",
                    "bytes": 3000,
                    "rows": 150,
                },
            ],
        }

        self.mock_hub_manifest = {
            "schema_version": 1,
            "repo_id": PINNED_HUB_REPO_ID,
            "pinned_revision": PINNED_HUB_REVISION,
            "artifacts": {
                "data/full_clean_messages.parquet": {
                    "bytes": 1200,
                    "lfs_sha256": "hubhash1",
                    "published_rows": 60,
                },
                "data/sft_dialogues.parquet": {
                    "bytes": 2000,
                    "lfs_sha256": "localhash2",
                    "published_rows": 100,
                },
                "data/rag_knowledge_base.parquet": {
                    "bytes": 3500,
                    "lfs_sha256": "hubhash3",
                    "published_rows": 170,
                },
            },
        }

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_reconcile_divergence_detected(self) -> None:
        report = reconcile_artifacts(self.mock_local_manifest, self.mock_hub_manifest, strict=False)
        self.assertEqual(report["status"], "DOCUMENTED_DIVERGENCE")
        self.assertEqual(len(report["artifacts"]), 3)

        # Artifact 1 has divergence
        art1 = report["artifacts"][0]
        self.assertEqual(art1["delta_bytes"], -200)
        self.assertEqual(art1["delta_rows"], -10)
        self.assertFalse(art1["hashes_match"])

        # Artifact 2 matches exactly
        art2 = report["artifacts"][1]
        self.assertEqual(art2["delta_bytes"], 0)
        self.assertEqual(art2["delta_rows"], 0)
        self.assertTrue(art2["hashes_match"])

    def test_reconcile_strict_fails_on_divergence(self) -> None:
        report = reconcile_artifacts(self.mock_local_manifest, self.mock_hub_manifest, strict=True)
        self.assertEqual(report["status"], "STRICT_MISMATCH")

    def test_generate_report_io(self) -> None:
        local_p = self.root / "local.json"
        hub_p = self.root / "hub.json"
        out_p = self.root / "report.json"

        local_p.write_text(json.dumps(self.mock_local_manifest), encoding="utf-8")
        hub_p.write_text(json.dumps(self.mock_hub_manifest), encoding="utf-8")

        rep = generate_reconciliation_report(local_p, hub_p, out_p, online=False, strict=False)
        self.assertTrue(out_p.exists())
        self.assertEqual(rep["pinned_revision"], PINNED_HUB_REVISION)

    def test_partial_remote_tree_is_not_online_verified(self) -> None:
        """A remote tree missing a pinned artifact must NOT count as verified.

        Audit finding 8: partial remote trees (paths silently skipped) must
        not block online_verified or be reported as verified. Regression for
        `missing_remote` raising before online_verified is set.
        """
        from unittest.mock import patch

        local_p = self.root / "local.json"
        hub_p = self.root / "hub.json"
        out_p = self.root / "report.json"
        local_p.write_text(json.dumps(self.mock_local_manifest), encoding="utf-8")
        hub_p.write_text(json.dumps(self.mock_hub_manifest), encoding="utf-8")

        # Remote tree has only 2 of the 3 pinned artifacts.
        partial_tree = {
            "data/full_clean_messages.parquet": {"bytes": 1200, "lfs_sha256": "hubhash1"},
            "data/sft_dialogues.parquet": {"bytes": 2000, "lfs_sha256": "localhash2"},
        }
        with patch(
            "ricc.validation.hub_reconciliation.fetch_remote_hub_tree",
            return_value=partial_tree,
        ):
            rep = generate_reconciliation_report(local_p, hub_p, out_p, online=True, strict=False)
        self.assertFalse(rep["online_verified"], "partial remote tree must not be online_verified")

    def test_complete_matching_remote_tree_is_online_verified(self) -> None:
        """Positive control: a complete matching tree sets online_verified=True."""
        from unittest.mock import patch

        local_p = self.root / "local.json"
        hub_p = self.root / "hub.json"
        out_p = self.root / "report.json"
        local_p.write_text(json.dumps(self.mock_local_manifest), encoding="utf-8")
        hub_p.write_text(json.dumps(self.mock_hub_manifest), encoding="utf-8")

        complete_tree = {
            path: {"bytes": meta["bytes"], "lfs_sha256": meta["lfs_sha256"]}
            for path, meta in self.mock_hub_manifest["artifacts"].items()
        }
        with patch(
            "ricc.validation.hub_reconciliation.fetch_remote_hub_tree",
            return_value=complete_tree,
        ):
            rep = generate_reconciliation_report(local_p, hub_p, out_p, online=True, strict=False)
        self.assertTrue(rep["online_verified"])

    def test_load_real_pinned_manifest(self) -> None:
        real_manifest = Path("reports/pinned_hub_manifest.json")
        if real_manifest.exists():
            data = load_pinned_hub_manifest(real_manifest)
            self.assertEqual(data["repo_id"], PINNED_HUB_REPO_ID)
            self.assertEqual(data["pinned_revision"], PINNED_HUB_REVISION)
            self.assertEqual(set(data["artifacts"]), set(PATH_MAPPINGS.values()))
            for meta in data["artifacts"].values():
                self.assertEqual(len(meta["lfs_sha256"]), 64)
                int(meta["lfs_sha256"], 16)
                self.assertGreater(meta["bytes"], 0)
                self.assertGreater(meta["published_rows"], 0)
