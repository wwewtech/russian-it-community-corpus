"""Publish the rebuilt dataset to the Hugging Face Hub and re-pin the release.

Every step is explicit and verified:
* the token must have write scope on the namespace that owns the dataset;
* the local artifacts must match the sha256-verified dataset manifest;
* the uploaded files are read back from the Hub and their byte size and LFS
  sha256 must equal the local ones;
* the new commit revision is written into reports/pinned_hub_manifest.json, so
  the reconciliation gate compares the local corpus against what is really
  published instead of against a historical snapshot.

Nothing is deleted on the Hub: the previous snapshot stays reachable through
its own revision, so the publication is additive.

Usage:

    HF_TOKEN=... python scripts/publish_dataset_release.py --dry-run
    HF_TOKEN=... python scripts/publish_dataset_release.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.release_preflight import verify_write_permission  # noqa: E402

DATASET_REPO = "wwewtech/russian-it-community-corpus"

# The three canonical artifacts and the dataset card that are published.
ARTIFACTS = (
    ("dataset_output/parquet/full_clean_messages.parquet", "data/full_clean_messages.parquet"),
    ("dataset_output/parquet/sft_dialogues.parquet", "data/sft_dialogues.parquet"),
    ("dataset_output/parquet/rag_knowledge_base.parquet", "data/rag_knowledge_base.parquet"),
)
DATASET_CARD = "reports/DATASET_AND_ANALYTICS.md"
# The published Zero-PII certificate and the statistical PII attestation.
CERTIFICATE = "reports/pii_validation_report.json"
AUDIT_REPORT = "reports/probabilistic_pii_audit.json"
# The privacy attestation: the NER proof of the corpus, bound to the exact
# artefacts that are published next to it.
ATTESTATION = "reports/pii_attestation.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_rows(root: Path) -> dict[str, int]:
    """Row count of every published artifact, from the sha256-verified manifest."""
    manifest = json.loads((root / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
    rows: dict[str, int] = {}
    for artifact in manifest["artifacts"]:
        rows[Path(str(artifact["path"])).name] = int(artifact["rows"])
    return rows


def _verify_local(root: Path) -> dict[str, dict[str, Any]]:
    """Check every artifact against the manifest and return its publish metadata."""
    manifest = json.loads((root / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
    by_name = {Path(str(a["path"])).name: a for a in manifest["artifacts"]}
    rows = _manifest_rows(root)
    plan: dict[str, dict[str, Any]] = {}
    for local_rel, hub_rel in ARTIFACTS:
        local = root / local_rel
        if not local.exists():
            raise RuntimeError(f"missing local artifact: {local_rel}")
        entry = by_name.get(local.name)
        if entry is None:
            raise RuntimeError(f"artifact missing from the dataset manifest: {local_rel}")
        size = local.stat().st_size
        if size != int(entry["bytes"]):
            raise RuntimeError(f"size mismatch for {local_rel}: {size} != {entry['bytes']}")
        digest = _sha256(local)
        expected_sha = str(entry.get("sha256", ""))
        if expected_sha and digest != expected_sha:
            raise RuntimeError(f"sha256 mismatch for {local_rel}: {digest} != {expected_sha}")
        plan[hub_rel] = {
            "local": local,
            "bytes": size,
            "sha256": digest,
            "rows": rows.get(local.name, 0),
        }
    return plan


def _write_pin(root: Path, revision: str, plan: dict[str, dict[str, Any]], previous: str) -> Path:
    """Write the new pinned Hub manifest."""
    payload = {
        "schema_version": 1,
        "repo_id": DATASET_REPO,
        "previous_revision": previous,
        "artifacts": {
            hub_rel: {
                "bytes": meta["bytes"],
                "lfs_sha256": meta["sha256"],
                "published_rows": meta["rows"],
            }
            for hub_rel, meta in plan.items()
        },
        "pinned_revision": revision,
    }
    target = root / "reports" / "pinned_hub_manifest.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


def _require_clean_certificate(root: Path) -> dict[str, Any]:
    """The Zero-PII certificate must be PASSED before anything is published.

    The certificate is the public promise about the corpus, so it is also a
    gate: a corpus whose production sample still shows leaks, or whose
    certificate was never issued, must not reach the Hub.
    """
    path = root / CERTIFICATE
    if not path.exists():
        raise RuntimeError(f"missing PII certificate: {CERTIFICATE}")
    certificate: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    status = str(certificate.get("verification_status", ""))
    production = certificate.get("production_parquet_audit", {})
    if status != "PASSED":
        raise RuntimeError(
            f"refusing to publish: the PII certificate is {status!r} "
            f"({certificate.get('verdict_reason', 'no reason given')})"
        )
    if int(production.get("total_leaks_found", 1)) != 0:
        raise RuntimeError("refusing to publish: the certificate reports leaks in the production sample")
    if production.get("status") != "COMPLETED":
        raise RuntimeError("refusing to publish: the production sample was never audited")
    return certificate


def _require_bound_attestation(root: Path, plan: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The privacy attestation must prove that THIS corpus was NER-scrubbed.

    Two fail-closed checks: the NER status (an operational engine, nothing
    quarantined) and the artifact binding (the sha256 and the size of every
    published artifact). Without the binding the attestation could be a proof
    about a different build, so it must not travel with these files.
    """
    path = root / ATTESTATION
    if not path.is_file():
        raise RuntimeError(f"missing privacy attestation: {ATTESTATION}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    status = str(data.get("ner_status", "")).strip()
    if status != "active":
        raise RuntimeError(f"refusing to publish: the privacy attestation reports ner_status={status or 'unknown'}")
    quarantined = int(data.get("ner_quarantined_messages", 0) or 0)
    if quarantined:
        raise RuntimeError(f"refusing to publish: {quarantined} message(s) quarantined by NER")
    declared = data.get("artifacts")
    if not isinstance(declared, dict) or not declared:
        raise RuntimeError("refusing to publish: the privacy attestation is not bound to the artifacts")
    for local_rel, hub_rel in ARTIFACTS:
        entry = declared.get(local_rel)
        if not isinstance(entry, dict):
            raise RuntimeError(f"refusing to publish: the privacy attestation does not bind {local_rel}")
        meta = plan[hub_rel]
        if str(entry.get("sha256", "")) != meta["sha256"]:
            raise RuntimeError(f"refusing to publish: the privacy attestation does not match {local_rel}")
        if entry.get("bytes") != meta["bytes"]:
            raise RuntimeError(f"refusing to publish: the privacy attestation does not match the size of {local_rel}")
    return data


def _sanitized_audit(root: Path, target: Path) -> Path:
    """The statistical attestation, with the local absolute path removed."""
    audit = json.loads((root / AUDIT_REPORT).read_text(encoding="utf-8"))
    audit["dataset_path"] = "dataset_output/parquet/full_clean_messages.parquet"
    target.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


# Files that name the pinned revision explicitly. The release must not
# leave two different pins in the repository.
_REPIN_FILES = (
    "ricc/validation/hub_reconciliation.py",
    ".github/workflows/ci.yml",
    "tests/test_secrets_baseline.py",
    "docs/user-guide/validation-audits.md",
)


def _repin(root: Path, old_revision: str, new_revision: str) -> None:
    """Point every explicit reference at the new pinned revision."""
    for relative in _REPIN_FILES:
        path = root / relative
        if not path.exists():
            raise RuntimeError(f"cannot re-pin: missing {relative}")
        text = path.read_text(encoding="utf-8")
        if old_revision not in text:
            raise RuntimeError(f"cannot re-pin: {relative} does not name the old revision")
        updated = text.replace(old_revision, new_revision)
        path.write_text(updated, encoding="utf-8", newline="\n")
        print(f"re-pinned {relative}")


def _commit_release(api: Any, files: list[tuple[Path, str]], commit_message: str, attempts: int = 4) -> None:
    """Upload every release file and create ONE commit out of them.

    A single commit keeps the published corpus and its PII attestations
    consistent: either the new corpus and its certificate appear together, or
    neither does. The Hub content-addressed store drops connections on large
    files now and then, so a failed transfer is retried before the whole
    publication is given up.
    """
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import HFValidationError

    operations = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for local, remote in files]
    for attempt in range(1, attempts + 1):
        try:
            api.create_commit(
                repo_id=DATASET_REPO,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
            )
            return
        except HFValidationError:
            raise  # a malformed request will not become valid by retrying
        except Exception as exc:  # network errors are transient by nature
            print(f"commit attempt {attempt}/{attempts} failed: {exc}")
            if attempt == attempts:
                raise
            time.sleep(15 * attempt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without touching the Hub")
    parser.add_argument("--commit-message", default="Publish rebuilt fail-closed PII corpus")
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required to publish the dataset")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    identity = api.whoami()
    owner = verify_write_permission(identity, (DATASET_REPO,))
    print(f"authenticated as {owner}")

    plan = _verify_local(args.root)
    for hub_rel, meta in plan.items():
        print(f"plan: {hub_rel} <- {meta['local'].name} ({meta['bytes']} B, {meta['rows']} rows)")
    certificate = _require_clean_certificate(args.root)
    print(f"certificate: {certificate['verification_status']} ({certificate['verdict_reason']})")
    attestation = _require_bound_attestation(args.root, plan)
    print(f"attestation: ner_status={attestation['ner_status']}, bound to {len(attestation['artifacts'])} artifacts")
    if args.dry_run:
        print("dry run: nothing was uploaded")
        return 0

    previous_info = api.dataset_info(repo_id=DATASET_REPO, files_metadata=True)
    previous_revision = str(previous_info.sha)
    print(f"current Hub revision: {previous_revision}")
    pinned_before = json.loads((args.root / "reports" / "pinned_hub_manifest.json").read_text(encoding="utf-8"))
    old_pinned_revision = str(pinned_before.get("pinned_revision", ""))

    release_files: list[tuple[Path, str]] = [(meta["local"], hub_rel) for hub_rel, meta in plan.items()]
    card = args.root / DATASET_CARD
    if card.exists():
        release_files.append((card, "README.md"))
    release_files.append((args.root / CERTIFICATE, "zero_pii_audit_certificate.json"))
    release_files.append((args.root / ATTESTATION, "pii_attestation.json"))

    with tempfile.TemporaryDirectory(prefix="ricc-publish-") as tmp:
        audit_copy = _sanitized_audit(args.root, Path(tmp) / "probabilistic_pii_audit.json")
        release_files.append((audit_copy, "probabilistic_pii_audit.json"))
        for local, remote_path in release_files:
            print(f"publishing {remote_path} <- {local.name} ({local.stat().st_size} B)")
        _commit_release(api, release_files, args.commit_message)
        print("committed the release files in one commit")

    info = api.dataset_info(repo_id=DATASET_REPO, files_metadata=True)
    revision = str(info.sha)
    siblings = {f.rfilename: f for f in info.siblings or []}
    for hub_rel, meta in plan.items():
        remote = siblings.get(hub_rel)
        if remote is None:
            raise RuntimeError(f"uploaded file is missing on the Hub: {hub_rel}")
        if remote.size != meta["bytes"] or remote.lfs is None or str(remote.lfs.sha256) != meta["sha256"]:
            raise RuntimeError(f"remote content mismatch for {hub_rel}")
        print(f"verified {hub_rel}: {remote.size} B, LFS sha256 {remote.lfs.sha256}")

    attestation_remote = siblings.get("pii_attestation.json")
    if attestation_remote is None:
        raise RuntimeError("uploaded file is missing on the Hub: pii_attestation.json")
    if attestation_remote.size != (args.root / ATTESTATION).stat().st_size:
        raise RuntimeError("remote content mismatch for pii_attestation.json")
    print(f"verified pii_attestation.json: {attestation_remote.size} B")

    target = _write_pin(args.root, revision, plan, previous_revision)
    print(f"pinned revision: {revision} (was {previous_revision})")
    print(f"wrote {target}")

    if old_pinned_revision and old_pinned_revision != revision:
        _repin(args.root, old_pinned_revision, revision)
    print("run 'python -m ricc.validation.reconciliation --online' to verify the new pin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
