"""Privacy attestation for the PII scrubbing stage.

The release gate and the publisher must be able to tell a corpus that was
scrubbed by an operational NER engine from one that was merely regex
filtered. Both entrypoints - the direct pipeline and the DVC stage - write
the same attestation file, and both the SLO gate and the publisher verify
it before anything is released.

The attestation also binds itself cryptographically to the corpus it
describes: the sha256 of every canonical artifact is recorded next to the
NER status. A release proof that is not bound to the artifacts cannot be
told apart from a proof about a different corpus, so the binding is
verified fail-closed by the release gate and by the publisher, and the
attestation is published next to the corpus so that CI verifies the same
chain on the released snapshot.

Fail-closed by construction: a missing, malformed or degraded attestation
is never treated as "clean".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ATTESTATION_FILENAME = "pii_attestation.json"
SCHEMA_VERSION = 2

# The canonical corpus artifacts, relative to the repository root. The
# attestation binds itself to exactly these files.
CANONICAL_ARTIFACTS = (
    "dataset_output/parquet/full_clean_messages.parquet",
    "dataset_output/parquet/sft_dialogues.parquet",
    "dataset_output/parquet/rag_knowledge_base.parquet",
)


class AttestationError(RuntimeError):
    """The attestation cannot be built or verified."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_count(path: Path) -> int | None:
    """Row count of a parquet file, or None when it cannot be read."""
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        return None


def build_attestation(anonymizer: Any) -> dict[str, Any]:
    """Build the privacy attestation from the anonymizer state."""
    summary = anonymizer.get_stats_summary()
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "ner_status": str(summary.get("ner_status", "unknown")),
        "ner_failure_reason": summary.get("ner_failure_reason"),
        "ner_required": bool(summary.get("ner_required", True)),
        "ner_quarantined_messages": int(summary.get("ner_quarantined_messages", 0) or 0),
        "detectors": {k: v for k, v in summary.items() if isinstance(v, int)},
    }


def write_attestation(anonymizer: Any, reports_dir: Path) -> Path:
    """Write the privacy attestation and return the path it was written to."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / ATTESTATION_FILENAME
    payload = build_attestation(anonymizer)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _artifact_paths(parquet_dir: Path) -> dict[str, Path]:
    """Locate the canonical artifacts inside the parquet output directory.

    The keys are the canonical names of the release; the files are read
    from ``parquet_dir``, so a run with redirected output directories binds
    the artifacts it actually produced.
    """
    parquet_dir = Path(parquet_dir)
    return {relative: parquet_dir / Path(relative).name for relative in CANONICAL_ARTIFACTS}


def bind_artifacts(
    attestation: dict[str, Any],
    root: Path,
    parquet_dir: Path | None = None,
) -> dict[str, Any]:
    """Bind the attestation to the canonical artifacts.

    The binding is the cryptographic link between the proof and the corpus:
    the sha256 of every artifact, so that a later verification can tell
    whether the attestation still describes the files at hand. The files
    are read from ``parquet_dir`` (``<root>/dataset_output/parquet`` by
    default); the recorded keys stay the canonical artifact names, which is
    what the release gate and the publisher compare against.
    """
    if parquet_dir is None:
        parquet_dir = Path(root) / "dataset_output" / "parquet"
    artifacts: dict[str, dict[str, Any]] = {}
    for relative, path in _artifact_paths(parquet_dir).items():
        if not path.is_file():
            raise AttestationError(f"cannot bind the attestation: missing artifact {relative}")
        artifacts[relative] = {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "rows": _row_count(path),
        }
    attestation["artifacts"] = artifacts
    attestation["schema_version"] = SCHEMA_VERSION
    attestation.setdefault("generated_at", _now_iso())
    return attestation


def bind_attestation(
    reports_dir: Path,
    root: Path | None = None,
    parquet_dir: Path | None = None,
) -> Path:
    """Bind an existing attestation to the artifacts and write it back."""
    reports_dir = Path(reports_dir)
    root = Path(root) if root is not None else reports_dir.parent
    path = reports_dir / ATTESTATION_FILENAME
    if not path.is_file():
        raise AttestationError(f"cannot bind the attestation: {path} does not exist")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AttestationError("cannot bind the attestation: malformed attestation")
    bind_artifacts(data, root, parquet_dir)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def verify_attestation(reports_dir: Path) -> tuple[bool, str]:
    """Verify the privacy attestation.

    Returns (ok, detail). Never raises: the caller decides whether a failed
    attestation blocks the release (both the SLO gate and the publisher do).
    """
    path = Path(reports_dir) / ATTESTATION_FILENAME
    if not path.is_file():
        return False, f"missing privacy attestation: {path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable privacy attestation ({exc})"
    if not isinstance(data, dict):
        return False, "malformed privacy attestation"

    status = str(data.get("ner_status", "")).strip()
    quarantined = int(data.get("ner_quarantined_messages", 0) or 0)
    if status != "active":
        reason = data.get("ner_failure_reason")
        detail = f"ner_status={status or 'unknown'}"
        if reason:
            detail = f"{detail}, reason={reason}"
        return False, f"{detail} - the corpus is not a Zero-PII attestation"
    if quarantined:
        return False, f"{quarantined} message(s) quarantined by NER"
    return True, "ner_status=active, quarantined=0"


def verify_binding(
    reports_dir: Path,
    root: Path | None = None,
    parquet_dir: Path | None = None,
) -> tuple[bool, str]:
    """Verify that the attestation is bound to the artifacts it describes.

    Fail-closed: an attestation without the artifact binding proves
    nothing about the corpus at hand, and an artifact whose digest does
    not match the binding is not the corpus the attestation describes. The
    files are read from ``parquet_dir`` (``<root>/dataset_output/parquet``
    by default); the recorded keys stay the canonical artifact names.
    """
    reports_dir = Path(reports_dir)
    root = Path(root) if root is not None else reports_dir.parent
    if parquet_dir is None:
        parquet_dir = root / "dataset_output" / "parquet"
    path = reports_dir / ATTESTATION_FILENAME
    if not path.is_file():
        return False, f"missing privacy attestation: {path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable privacy attestation ({exc})"
    if not isinstance(data, dict):
        return False, "malformed privacy attestation"

    declared = data.get("artifacts")
    if not isinstance(declared, dict) or not declared:
        return False, "privacy attestation is not bound to the released artifacts"
    for relative, local in _artifact_paths(parquet_dir).items():
        entry = declared.get(relative)
        if not isinstance(entry, dict):
            return False, f"privacy attestation does not bind {relative}"
        if not local.is_file():
            return False, f"missing artifact for the attestation binding: {relative}"
        size = local.stat().st_size
        expected_bytes = entry.get("bytes")
        if not isinstance(expected_bytes, int) or expected_bytes != size:
            return False, f"artifact size does not match the attestation: {relative}"
        expected_sha = str(entry.get("sha256", ""))
        if not expected_sha or _sha256(local) != expected_sha:
            return False, f"artifact sha256 does not match the attestation: {relative}"
    return True, f"attestation bound to {len(CANONICAL_ARTIFACTS)} artifacts (sha256 verified)"


def main(argv: list[str] | None = None) -> int:
    """Bind the attestation to the artifacts, or verify an existing binding."""
    parser = argparse.ArgumentParser(description="Bind or verify the PII privacy attestation")
    parser.add_argument(
        "command", choices=("bind", "verify"), help="bind the attestation to the artifacts, or verify the binding"
    )
    parser.add_argument("--root", type=Path, default=None, help="repository root (default: parent of the reports dir)")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="parquet output directory (default: <root>/dataset_output/parquet)",
    )
    args = parser.parse_args(argv)
    root = args.root if args.root is not None else args.reports.resolve().parent
    if args.command == "verify":
        ok, detail = verify_binding(args.reports, root, args.parquet)
        print(detail)
        return 0 if ok else 1
    path = bind_attestation(args.reports, root, args.parquet)
    print(f"bound attestation written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
