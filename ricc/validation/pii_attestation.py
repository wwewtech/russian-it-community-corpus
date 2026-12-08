"""Privacy attestation for the PII scrubbing stage.

The release gate and the publisher must be able to tell a corpus that was
scrubbed by an operational NER engine from one that was merely regex
filtered. Both entrypoints - the direct pipeline and the DVC stage - write
the same attestation file, and both the SLO gate and the publisher verify
it before anything is released.

Fail-closed by construction: a missing, malformed or degraded attestation
is never treated as "clean".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ATTESTATION_FILENAME = "pii_attestation.json"


def build_attestation(anonymizer: Any) -> dict[str, Any]:
    """Build the privacy attestation from the anonymizer state."""
    summary = anonymizer.get_stats_summary()
    return {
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
