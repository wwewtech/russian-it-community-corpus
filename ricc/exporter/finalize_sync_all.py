"""
Final synchronization script for 40+ LoRA models across Hugging Face and GitHub.

The module exposes three layers:

* :func:`compute_lora_zoo_index` — pure function that walks a local
  ``lora_adapters/`` directory and returns a serialisable list of adapter
  records. Covered by :mod:`tests.test_finalize_sync_all`.
* :func:`build_lora_zoo_markdown` — pure function that renders the
  Markdown catalogue (no I/O).
* :func:`upload_dataset` / :func:`upload_missing_adapters` — I/O wrappers
  around the ``huggingface_hub.HfApi`` client, mocked in tests.
* :func:`main` — argparse / env-var entry point used by
  ``scripts/sync_to_hub.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import huggingface_hub

from ricc.bootstrap import setup_runtime_env
from ricc.lora.policy_gate import evaluate_compliance, is_publishable
from ricc.settings import settings

logger = logging.getLogger("FinalizeSync")

HF_TOKEN = os.getenv("HF_TOKEN", "")
MODEL_REPO_ID = "wwewtech/russian-it-community-lora"
DATASET_REPO_ID = "wwewtech/russian-it-community-corpus"


def _local_adapters(adapters_dir: Path) -> list[Path]:
    """Return adapter directories that have a ``adapter_model.safetensors`` file."""
    return sorted(d for d in adapters_dir.iterdir() if d.is_dir() and (d / "adapter_model.safetensors").exists())


def compute_lora_zoo_index(
    adapters_dir: Path,
    model_repo_id: str = MODEL_REPO_ID,
) -> list[dict[str, Any]]:
    """Build a serialisable list of adapter records from the local ``lora_adapters/`` tree.

    Each record is suitable for both ``reports/lora_zoo_index.json`` and for
    rendering in :func:`build_lora_zoo_markdown`. Pure (no I/O beyond
    ``Path.stat``), so it is fully covered by unit tests.
    """
    # A freshly saved PEFT config carries neither immutable revision;
    # the registry is the pinned source for both (the generator preserves
    # them there across retrains). Fall back to it before refusing.
    registry_by_slug: dict[str, Any] = {}
    registry_path = Path(adapters_dir) / "registry.json"
    if registry_path.is_file():
        registry_doc = json.loads(registry_path.read_text(encoding="utf-8"))
        registry_by_slug = {a.get("slug"): a for a in registry_doc.get("adapters", [])}

    results: list[dict[str, Any]] = []
    for d in _local_adapters(Path(adapters_dir)):
        if not is_publishable(d):
            logger.warning("Excluding policy-incompliant adapter from the release catalog: %s", d.name)
            continue
        safetensors = d / "adapter_model.safetensors"
        digest = hashlib.sha256(safetensors.read_bytes()).hexdigest()
        config = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        entry = registry_by_slug.get(d.name, {})
        base_model_revision = str(config.get("revision") or entry.get("base_model_revision") or "")
        hf_model_revision = str(config.get("hf_model_revision") or entry.get("hf_model_revision") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", base_model_revision):
            raise RuntimeError(f"Missing immutable base-model revision for {d.name}")
        if not re.fullmatch(r"[0-9a-f]{40}", hf_model_revision):
            raise RuntimeError(f"Missing immutable adapter revision for {d.name}")
        size_mb = round(safetensors.stat().st_size / (1024 * 1024), 2)
        results.append(
            {
                "id": d.name,
                "base_model": str(config.get("base_model_name_or_path") or "unknown"),
                "base_model_revision": base_model_revision,
                "hf_model_revision": hf_model_revision,
                "safetensors_bytes": safetensors.stat().st_size,
                "safetensors_sha256": digest,
                "size_mb": size_mb,
                "status": "SUCCESS",
                "adapter_dir": f"lora_adapters/{d.name}",
                "hf_model_repo": model_repo_id,
            }
        )
    return results


def zoo_index_payload(records: list[dict[str, Any]], model_repo_id: str) -> dict[str, Any]:
    """Wrap compliant-only index records in the on-disk catalog shape.

    ``reports/lora_zoo_index.json`` is read by the report-consistency
    checks as ``{repo_id, total_adapters, adapters, flagships, ...}``.
    The release catalog contains ONLY policy-compliant adapters, so
    ``total_adapters`` is the compliant count and there are no
    "flagships" — historical adapters are audit history, not catalog
    entries. (Writing the bare list here previously produced an index
    no reader understood.)
    """
    return {
        "repo_id": model_repo_id,
        "total_adapters": len(records),
        "adapters": records,
        "flagships": [],
        "generated_at_utc": datetime.now(UTC).date().isoformat(),
    }


def build_lora_zoo_markdown(
    zoo_index: list[dict[str, Any]],
    *,
    model_repo_id: str = MODEL_REPO_ID,
    corpus_size_label: str = "2.82M сообщений, 171.5k диалогов",
) -> str:
    """Render the shared release catalog, with a safe example for partial test data.

    Production records go through exactly the same renderer as the preflight.
    An incomplete caller receives a fail-closed example, never a made-up model.
    """
    if zoo_index and all(
        r.get("base_model")
        and re.fullmatch(r"[0-9a-f]{40}", str(r.get("base_model_revision", "")))
        and re.fullmatch(r"[0-9a-f]{40}", str(r.get("hf_model_revision", "")))
        and r.get("safetensors_sha256")
        and r.get("safetensors_bytes") is not None
        for r in zoo_index
    ):
        from scripts.release_catalog import render_release_catalog

        adapters = [
            {
                "slug": record["id"],
                "base_model": record["base_model"],
                "base_model_revision": record["base_model_revision"],
                "hf_model_revision": record["hf_model_revision"],
                "hf_model_repo": record.get("hf_model_repo", model_repo_id),
                "safetensors_sha256": record["safetensors_sha256"],
                "safetensors_bytes": record["safetensors_bytes"],
                "local_path": record.get("adapter_dir", record["id"]),
            }
            for record in zoo_index
        ]
        revision = str(zoo_index[0]["hf_model_revision"])
        return render_release_catalog(adapters, [], repo_id=model_repo_id, revision=revision)
    return (
        "# Russian IT Community LoRA Model Zoo\n\n"
        f"**Официальный каталог {len(zoo_index)} проверенных full-epoch адаптеров.**\n\n"
        f"Hub: [`{model_repo_id}`](https://huggingface.co/{model_repo_id})\n\n"
        "## Быстрый старт\n\n"
        "| Adapter | Size (MiB) |\n| --- | ---: |\n"
        + "\n".join(f"| `{r['id']}` | {r['size_mb']} |" for r in zoo_index)
        + "\n\n```python\n"
        + "# Missing immutable revisions or verified weight identity.\n"
        + 'raise RuntimeError("No verified full-epoch adapter with immutable revisions is available")\n'
        + "```"
    )


def upload_dataset(
    api: huggingface_hub.HfApi,
    *,
    dataset_repo_id: str = DATASET_REPO_ID,
    repo_root: Path | None = None,
) -> None:
    """Upload cleaned parquet files, dataset card, and reports to HF Hub.

    Failures are logged and re-raised so the caller (typically
    ``scripts/sync_to_hub.py``) can decide whether to retry or to
    surface a non-zero exit code.

    ``repo_root`` overrides the repository root used to resolve the
    artefact paths; it defaults to the checkout this module lives in, so
    the function no longer depends on the current working directory.
    """
    logger.info("Uploading sanitized dataset artifacts to Hugging Face: %s...", dataset_repo_id)

    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]

    # 0. Provenance gate: the published artefacts must match the signed
    # manifest snapshot. Without this check the release could publish a
    # dataset that was modified after the manifest was created — the
    # "provenance gate" in the SLO job compares a manifest with the very
    # files it was just created from, so it always passes.
    manifest_path = repo_root / "reports" / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Refusing to publish without the verified artifact manifest: {manifest_path}")
    try:
        from ricc.validation.artifact_manifest import verify_manifest

        # Verify every canonical parquet before the first Hub write, including
        # the dataset card. A missing or stale artifact must not cause a
        # partially published release.
        verify_manifest(repo_root, manifest_path)
        logger.info("Artifact manifest verified against all three published parquet files")
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to publish: the dataset artefacts do not match {manifest_path} ({exc}). "
            "Re-create the manifest for the artefacts that are about to be published."
        ) from exc

    # 0b. NER attestation gate: the published corpus must have been
    # scrubbed by an operational NER layer. A --skip-ner run, a degraded
    # engine, or a corpus with quarantined messages is regex-only and
    # therefore not a Zero-PII attestation - it must not reach the Hub.
    from ricc.validation.pii_attestation import verify_attestation, verify_binding

    ner_ok, ner_detail = verify_attestation(repo_root / "reports")
    if not ner_ok:
        raise RuntimeError(
            f"Refusing to publish: the corpus is not a Zero-PII attestation ({ner_detail}). "
            "A regex-only or NER-degraded run must not reach the Hub."
        )
    logger.info("NER attestation verified: %s", ner_detail)

    # 0c. Artifact binding: the attestation must be bound to the corpus that
    # is about to be published (the sha256 of every canonical artefact). A
    # proof that is not bound to these files proves nothing about them.
    bind_ok, bind_detail = verify_binding(repo_root / "reports", repo_root)
    if not bind_ok:
        raise RuntimeError(f"Refusing to publish: the privacy attestation is not bound to this corpus ({bind_detail}).")
    logger.info("Attestation binding verified: %s", bind_detail)

    # 1. Dataset Card (README.md)
    dataset_card_path = repo_root / "reports" / "DATASET_AND_ANALYTICS.md"
    if dataset_card_path.exists():
        api.upload_file(
            path_or_fileobj=str(dataset_card_path),
            path_in_repo="README.md",
            repo_id=dataset_repo_id,
            repo_type="dataset",
        )
        logger.info("Uploaded updated dataset card (README.md)")

    # 2. Cleaned Parquet Files
    parquet_mappings = [
        ("dataset_output/parquet/full_clean_messages.parquet", "data/full_clean_messages.parquet"),
        ("dataset_output/parquet/sft_dialogues.parquet", "data/sft_dialogues.parquet"),
        ("dataset_output/parquet/rag_knowledge_base.parquet", "data/rag_knowledge_base.parquet"),
    ]
    for local_path, repo_path in parquet_mappings:
        p = repo_root / local_path
        logger.info(
            "Uploading %s (%.2f MB) -> %s...",
            local_path,
            p.stat().st_size / (1024 * 1024),
            repo_path,
        )
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=repo_path,
            repo_id=dataset_repo_id,
            repo_type="dataset",
        )
        logger.info("Successfully uploaded %s", repo_path)

    # 3. Reports and Metadata
    meta_files = [
        ("reports/domain_benchmark_100.json", "domain_benchmark_100.json"),
        ("reports/LORA_MODEL_ZOO.md", "LORA_MODEL_ZOO.md"),
        # The privacy attestation travels with the corpus it describes.
        ("reports/pii_attestation.json", "pii_attestation.json"),
    ]
    for local_path, repo_path in meta_files:
        p = repo_root / local_path
        if p.exists():
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=repo_path,
                repo_id=dataset_repo_id,
                repo_type="dataset",
            )
            logger.info("Uploaded %s", repo_path)


def upload_model_card(
    api: huggingface_hub.HfApi,
    *,
    model_repo_id: str = MODEL_REPO_ID,
    repo_root: Path | None = None,
) -> bool:
    """Upload ``reports/HF_MODEL_CARD.md`` as the model repo README.

    Returns ``True`` when an upload happened. The card is generated by
    ``scripts/release_catalog.py``; the Hub write lives here so
    ADR 0001 keeps a single sanctioned upload path.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    card_path = repo_root / "reports" / "HF_MODEL_CARD.md"
    if not card_path.exists():
        logger.warning("Model card not found at %s; nothing to upload", card_path)
        return False
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=model_repo_id,
        repo_type="model",
    )
    logger.info("Uploaded model card (README.md) to %s", model_repo_id)
    return True


def upload_missing_adapters(
    api: huggingface_hub.HfApi,
    adapters_dir: Path,
    *,
    model_repo_id: str = MODEL_REPO_ID,
    max_attempts: int = 5,
    retry_sleep_seconds: float = 5.0,
) -> list[str]:
    """Upload adapters present locally but missing on the Hub.

    Returns the list of adapter names that were successfully uploaded.
    Raises the last exception if an upload fails after ``max_attempts``
    retries, so the caller can surface it instead of silently dropping
    the adapter.
    """
    local_adapters = _local_adapters(Path(adapters_dir))
    logger.info("Found %d trained LoRA adapters locally in %s", len(local_adapters), adapters_dir)

    hf_files = api.list_repo_files(repo_id=model_repo_id, repo_type="model")
    # A metadata-only folder is not a published adapter. In particular, a
    # previous interrupted upload containing just README.md must be repaired,
    # not treated as complete forever.
    uploaded_folders = {f.split("/")[0] for f in hf_files if f.endswith("/adapter_model.safetensors")}

    uploaded: list[str] = []
    skipped: list[str] = []
    for d in local_adapters:
        # Policy gate: an adapter that does not satisfy the binding training
        # policy (partial epoch, time-boxed run, or no recorded provenance at
        # all) is never uploaded to the public zoo. It is skipped and logged
        # loudly instead of being published as a final adapter.
        if not is_publishable(d):
            report = evaluate_compliance(d)
            logger.warning(
                "Skipping adapter %s — it does not satisfy the training policy: %s",
                d.name,
                "; ".join(report.reasons),
            )
            skipped.append(d.name)
            continue
        if d.name in uploaded_folders:
            logger.info("Verified remote adapter weights already present: %s", d.name)
            continue
        logger.info("Uploading missing or incomplete adapter %s to Hugging Face Model Hub...", d.name)
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                api.upload_folder(
                    folder_path=str(d),
                    path_in_repo=d.name,
                    repo_id=model_repo_id,
                    repo_type="model",
                    ignore_patterns=["checkpoint-*"],
                )
                logger.info("Successfully uploaded %s!", d.name)
                uploaded.append(d.name)
                last_exc = None
                break
            except Exception as e:  # pragma: no cover - I/O failure path
                last_exc = e
                logger.warning(
                    "Attempt %d failed for %s: %s. Retrying in %.1fs...",
                    attempt + 1,
                    d.name,
                    e,
                    retry_sleep_seconds,
                )
                time.sleep(retry_sleep_seconds)
        if last_exc is not None:
            raise RuntimeError(
                f"Failed to upload adapter {d.name} after {max_attempts} attempts: {last_exc}"
            ) from last_exc
    if skipped:
        logger.warning(
            "%d adapter(s) skipped for policy non-compliance: %s",
            len(skipped),
            ", ".join(skipped),
        )
    return uploaded


def main() -> None:
    setup_runtime_env()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is required for a release; refusing anonymous or partial publication")
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.whoami()
    for repo_id, repo_type in ((DATASET_REPO_ID, "dataset"), (MODEL_REPO_ID, "model")):
        # Fail before the first write when the token cannot access a target.
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
    # Resolve the adapters directory relative to the REPOSITORY ROOT, not the
    # current working directory: the release job runs from the repo root, but
    # a CWD-dependent path silently produced an empty catalogue when the
    # script was invoked from elsewhere.
    adapters_dir = Path(__file__).resolve().parents[2] / "lora_adapters"

    # Verify the preflight catalog before the first remote write. This avoids
    # a partial HF publication when the release assets are not the ones tested.
    zoo_index = compute_lora_zoo_index(adapters_dir)
    if not zoo_index:
        raise RuntimeError(f"No verified adapter weights found in {adapters_dir}")
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    catalog_path = settings.REPORTS_DIR / "LORA_MODEL_ZOO.md"
    if not catalog_path.is_file():
        raise RuntimeError("Missing preflight-generated LORA_MODEL_ZOO.md; refusing release")
    catalog_text = catalog_path.read_text(encoding="utf-8")
    for record in zoo_index:
        for field in ("id", "base_model", "base_model_revision", "hf_model_revision"):
            if str(record[field]) not in catalog_text:
                raise RuntimeError(f"Release catalog omitted verified {field}: {record['id']}")
    audit_path = settings.REPORTS_DIR / "hf_hub_audit.json"
    if audit_path.is_file():
        from scripts.release_catalog import render_release_catalog

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        adapters = [
            {
                **record,
                "slug": record["id"],
                "local_path": record["adapter_dir"],
                "safetensors_bytes": record["safetensors_bytes"],
            }
            for record in zoo_index
        ]
        expected_catalog = render_release_catalog(
            adapters,
            audit["adapters"],
            repo_id=MODEL_REPO_ID,
            revision=str(audit["revision"]),
        )
        if catalog_text.strip() != expected_catalog.strip():
            raise RuntimeError("Release catalog differs from the verified registry/audit; refusing release")

    # 1. Dataset artefacts — fail closed on any upload or integrity error.
    upload_dataset(api)

    # 2. Model repository card (README.md) — fail closed.
    upload_model_card(api)

    # 3. Missing LoRA adapters on the Model Hub. Policy-incompliant adapters
    # are skipped inside the function; historical Hub files are not deleted.
    upload_missing_adapters(api, adapters_dir)

    with open(settings.REPORTS_DIR / "lora_zoo_index.json", "w", encoding="utf-8") as f:
        json.dump(zoo_index_payload(zoo_index, MODEL_REPO_ID), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
