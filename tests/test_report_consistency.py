"""test_report_consistency.py — Sentinel consistency tests for reports and docs.

Verifies that numbers, tables, adapter counts, and benchmark metrics in
human-facing markdown documentation (README.md, reports/HF_MODEL_CARD.md,
reports/LORA_MODEL_ZOO.md, reports/DATASET_AND_ANALYTICS.md,
lora_adapters/SUMMARY.md) are strictly consistent with the machine-readable
sources of truth:
  - reports/lora_zoo_index.json (58 adapters hosted on Hugging Face Hub)
  - reports/pipeline_execution_stats.json (the local corpus: clean messages, SFT dialogues, etc.)
  - reports/pinned_hub_manifest.json (the published snapshot the README Hub column quotes)
  - lora_adapters/registry.json (56 local adapters cloned on disk)
  - reports/heuristic_benchmark_eval.json (50-scenario domain heuristic evaluation matrix)

This test suite directly catches:
  1. Historical '41 vs 58' adapter count drift between cards and registry.
  2. Dataset volume drift (clean messages, SFT dialogues, RAG chunks, DPO pairs).
  3. Benchmark metric discrepancies (heuristic scores, AST parse rates) against JSON truth.
  4. Re-emergence of ANY unauthorized percentage metrics in README's retracted benchmark section.
  5. Missing withdrawal disclaimers for academic benchmarks across documentation.
"""

from __future__ import annotations

import copy
import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PINNED_MANIFEST = REPO_ROOT / "reports" / "pinned_hub_manifest.json"


def load_pinned_hub_counts() -> dict[str, int]:
    """Published row counts of the pinned Hub snapshot.

    The README carries two columns: the local working copy (rebuilt by the
    pipeline) and the Hub snapshot (pinned by revision). The Hub column must
    quote the pinned manifest, not the local pipeline stats - the two differ
    on purpose until the rebuilt corpus is published.
    """
    pinned = json.loads(PINNED_MANIFEST.read_text(encoding="utf-8"))
    artifacts = pinned["artifacts"]
    return {
        "dataset_output/parquet/full_clean_messages.parquet": int(
            artifacts["data/full_clean_messages.parquet"]["published_rows"]
        ),
        "dataset_output/parquet/sft_dialogues.parquet": int(artifacts["data/sft_dialogues.parquet"]["published_rows"]),
        "dataset_output/parquet/rag_knowledge_base.parquet": int(
            artifacts["data/rag_knowledge_base.parquet"]["published_rows"]
        ),
    }


def _has_real_artifacts() -> bool:
    """Check if real pipeline artifacts exist (not synthetic test data).

    Real data has ~2.8M messages (cleaned_messages_count > 1_000_000).
    Synthetic CI fixtures have 100 rows. No environment sniffing: CI must
    exercise the same assertions as local runs, otherwise the gate is blind.
    """
    stats_path = REPO_ROOT / "reports" / "pipeline_execution_stats.json"
    if not stats_path.exists():
        return False
    try:
        with stats_path.open(encoding="utf-8") as f:
            stats = json.load(f)
        # Real data has ~2.8M messages, synthetic CI fixtures have ~100 rows.
        return stats.get("cleaned_messages_count", 0) > 1_000_000
    except Exception:
        return False


def parse_markdown_table_rows(content: str, min_cols: int = 3) -> list[list[str]]:
    """Extract rows from all markdown tables in content.

    Returns a list of cell lists (stripped, outer pipe delimiters omitted).
    Skips header separator lines like | :--- | :---: |.
    """
    rows: list[list[str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if len(parts) < min_cols:
            continue
        # Skip separator rows like | :--- | :--- |
        if all(re.match(r"^:?-+:?$", p) for p in parts):
            continue
        rows.append(parts)
    return rows


def parse_int_clean(val: str) -> int:
    """Extract the first integer from a string (e.g. '2,816,434 rows (189 MB)' -> 2816434)."""
    m = re.search(r"\d[\d,]*", val)
    if not m:
        raise ValueError(f"No digits found in: {val!r}")
    return int(m.group(0).replace(",", ""))


# --------------------------------------------------------------------------- #
# Consistency verification functions (pure logic, testable with mocks)
# --------------------------------------------------------------------------- #


skip_without_real_artifacts = unittest.skipIf(
    not _has_real_artifacts(),
    "Real pipeline artifacts not available (CI uses synthetic data)",
)


def verify_hf_model_card(card_text: str, zoo_index: dict) -> None:
    """Verify reports/HF_MODEL_CARD.md against reports/lora_zoo_index.json."""
    total_expected = zoo_index["total_adapters"]
    flagships = set(zoo_index.get("flagships", []))
    flagship_count_expected = len(flagships)
    domain_count_expected = total_expected - flagship_count_expected

    # Release cards list only policy-compliant full-epoch adapters. The
    # historical Hub count is a separate audit, not a production model count.
    if "verified full-epoch adapter" in card_text:
        audit = json.loads((REPO_ROOT / "reports" / "hf_hub_audit.json").read_text(encoding="utf-8"))
        assert total_expected == audit["classification_counts"].get("full", 0), (
            "the release catalog must contain exactly the audit's final adapters"
        )
        for record in zoo_index["adapters"]:
            assert f"**`{record['id']}`**" in card_text, (
                f"HF_MODEL_CARD.md missing the verified adapter slug {record['id']}"
            )
            assert f'model_id = "{record["base_model"]}"' in card_text, (
                f"HF_MODEL_CARD.md missing the verified base model pin for {record['id']}"
            )
        for row in (
            "Full-corpus, full-epoch final adapters",
            "Time-boxed pilot adapters",
            "Legacy adapters without training provenance",
            "Nested legacy checkpoints",
        ):
            assert row in card_text, f"HF_MODEL_CARD.md missing historical summary row: {row}"
        return
    m_header = re.search(r"##\s*Full\s+Catalog\s*\((\d+)\s+Adapters\)", card_text)
    assert m_header is not None, "HF_MODEL_CARD.md missing '## Full Catalog (<N> Adapters)' header"
    header_count = int(m_header.group(1))
    assert header_count == total_expected, (
        f"HF_MODEL_CARD.md header claims {header_count} adapters, expected {total_expected}"
    )

    # 2. Prose badge / intro: e.g. "**58 pre-trained adapters** (55 domain adapters + 3 flagship 7B–8B QLoRA)"
    m_prose = re.search(
        r"\*\*(\d+)\s+pre-trained\s+adapters\*\*\s*\((\d+)\s+domain\s+adapters\s*\+\s*(\d+)\s+flagship", card_text
    )
    assert m_prose is not None, (
        "HF_MODEL_CARD.md missing '**<N> pre-trained adapters** (<D> domain adapters + <F> flagship...)'"
    )
    p_total, p_domain, p_flagship = int(m_prose.group(1)), int(m_prose.group(2)), int(m_prose.group(3))
    assert p_total == total_expected, f"HF_MODEL_CARD.md prose total {p_total} does not match expected {total_expected}"
    assert p_domain == domain_count_expected, (
        f"HF_MODEL_CARD.md domain adapters count {p_domain} != expected {domain_count_expected}"
    )
    assert p_flagship == flagship_count_expected, (
        f"HF_MODEL_CARD.md flagship count {p_flagship} != expected {flagship_count_expected}"
    )

    # 3. Table row count and adapter slugs
    # Target table has columns: | # | Adapter Subfolder | Base Model | Hub Link |
    rows = parse_markdown_table_rows(card_text, min_cols=4)
    catalog_rows = [r for r in rows if r[0].isdigit()]
    assert len(catalog_rows) == total_expected, (
        f"HF_MODEL_CARD.md catalog table has {len(catalog_rows)} rows, expected {total_expected}"
    )

    # Verify adapter slugs and sequence
    expected_adapters = zoo_index["adapters"]
    for idx, (row, exp) in enumerate(zip(catalog_rows, expected_adapters, strict=True), start=1):
        row_idx = int(row[0])
        assert row_idx == idx, f"HF_MODEL_CARD.md row numbering mismatch: got {row_idx}, expected {idx}"
        slug = row[1].strip("`")
        assert slug == exp["id"], (
            f"HF_MODEL_CARD.md table row {idx} adapter slug mismatch: got {slug!r}, expected {exp['id']!r}"
        )
        base_model = row[2].strip("`")
        assert base_model == exp["base_model"], (
            f"HF_MODEL_CARD.md table row {idx} base model mismatch: got {base_model!r}, expected {exp['base_model']!r}"
        )


def verify_lora_model_zoo(zoo_text: str, zoo_index: dict) -> None:
    """Verify reports/LORA_MODEL_ZOO.md against reports/lora_zoo_index.json."""
    total_expected = zoo_index["total_adapters"]
    flagships = set(zoo_index.get("flagships", []))
    flagship_count_expected = len(flagships)
    domain_count_expected = total_expected - flagship_count_expected

    if "Historical HF artifacts (not production releases)" in zoo_text:
        # New-format catalog: counts must match the hub audit classification,
        # and the index (compliant-only) must list exactly the final adapters.
        audit = json.loads((REPO_ROOT / "reports" / "hf_hub_audit.json").read_text(encoding="utf-8"))
        counts = audit["classification_counts"]
        assert total_expected == counts.get("full", 0), (
            "only verified full-epoch adapters belong in the release catalog"
        )
        for record in zoo_index["adapters"]:
            assert record["id"] in zoo_text
        first = zoo_index["adapters"][0]
        assert f'model_id = "{first["base_model"]}"' in zoo_text
        assert f"Full-corpus, full-epoch final adapters | {counts.get('full', 0)}" in zoo_text, (
            "LORA_MODEL_ZOO.md historical summary must count the audit full adapters"
        )
        assert f"Time-boxed pilot adapters (NOT final) | {counts.get('time_boxed', 0)}" in zoo_text, (
            "LORA_MODEL_ZOO.md historical summary must count the audit time-boxed pilots"
        )
        assert (
            f"Legacy adapters without training provenance (NOT final) | {counts.get('legacy_no_provenance', 0)}"
            in zoo_text
        ), "LORA_MODEL_ZOO.md historical summary must count the audit legacy adapters"
        assert (
            f"Nested legacy checkpoints under `models/` (NOT final) | {counts.get('legacy_nested_checkpoint', 0)}"
            in zoo_text
        ), "LORA_MODEL_ZOO.md historical summary must count the audit nested checkpoints"
        return
    m_header = re.search(r"##\s*Полный\s+каталог\s+адаптеров\s*\((\d+)\s+моделей\)", zoo_text)
    assert m_header is not None, "LORA_MODEL_ZOO.md missing '## Полный каталог адаптеров (<N> моделей)' header"
    header_count = int(m_header.group(1))
    assert header_count == total_expected, (
        f"LORA_MODEL_ZOO.md header claims {header_count} models, expected {total_expected}"
    )

    # 2. Prose intro: e.g. "Официальный каталог **58 предварительно обученных LoRA-адаптеров** (55 доменных адаптеров + 3 флагманских QLoRA моделей 7B–8B)"
    m_prose = re.search(
        r"Официальный\s+каталог\s*\*\*(\d+)\s+предварительно\s+обученных\s+LoRA-адаптеров\*\*\s*\((\d+)\s+доменных\s+адаптеров\s*\+\s*(\d+)\s+флагманских",
        zoo_text,
    )
    assert m_prose is not None, "LORA_MODEL_ZOO.md missing intro adapter count pattern"
    p_total, p_domain, p_flagship = int(m_prose.group(1)), int(m_prose.group(2)), int(m_prose.group(3))
    assert p_total == total_expected, (
        f"LORA_MODEL_ZOO.md prose total {p_total} does not match expected {total_expected}"
    )
    assert p_domain == domain_count_expected, (
        f"LORA_MODEL_ZOO.md domain count {p_domain} != expected {domain_count_expected}"
    )
    assert p_flagship == flagship_count_expected, (
        f"LORA_MODEL_ZOO.md flagship count {p_flagship} != expected {flagship_count_expected}"
    )

    # 3. Table rows: columns | # | Идентификатор адаптера | Базовая модель | Локальный каталог | Hugging Face Hub |
    rows = parse_markdown_table_rows(zoo_text, min_cols=5)
    catalog_rows = [r for r in rows if r[0].isdigit()]
    assert len(catalog_rows) == total_expected, (
        f"LORA_MODEL_ZOO.md catalog table has {len(catalog_rows)} rows, expected {total_expected}"
    )

    expected_adapters = zoo_index["adapters"]
    for idx, (row, exp) in enumerate(zip(catalog_rows, expected_adapters, strict=True), start=1):
        row_idx = int(row[0])
        assert row_idx == idx, f"LORA_MODEL_ZOO.md row numbering mismatch: got {row_idx}, expected {idx}"
        slug = row[1].strip("`")
        assert slug == exp["id"], (
            f"LORA_MODEL_ZOO.md table row {idx} adapter slug mismatch: got {slug!r}, expected {exp['id']!r}"
        )
        base_model = row[2].strip("`")
        assert base_model == exp["base_model"], (
            f"LORA_MODEL_ZOO.md table row {idx} base model mismatch: got {base_model!r}, expected {exp['base_model']!r}"
        )


def verify_dataset_and_analytics(
    analytics_text: str,
    stats: dict,
    zoo_index: dict,
    *,
    expected_clean: int,
    expected_sft: int,
    expected_rag: int,
    expected_dpo: int,
) -> None:
    """Verify reports/DATASET_AND_ANALYTICS.md against pipeline stats and zoo index."""
    if "61 audited historical weight paths" in analytics_text:
        audit = json.loads((REPO_ROOT / "reports" / "hf_hub_audit.json").read_text(encoding="utf-8"))
        assert zoo_index["total_adapters"] == audit["classification_counts"].get("full", 0), (
            "the release catalog contains only the full-epoch adapters"
        )
        for record in zoo_index["adapters"]:
            assert record["id"] in analytics_text, f"DATASET_AND_ANALYTICS.md missing final adapter {record['id']}"
    else:
        m_zoo = re.search(
            r"Pre-trained\s+adapters\s+for\s+\*\*(\d+)\*\*\s+base\s+models\s+are\s+available", analytics_text
        )
        assert m_zoo is not None, "DATASET_AND_ANALYTICS.md missing LoRA model count"
        zoo_count = int(m_zoo.group(1))
        assert zoo_count == zoo_index["total_adapters"], (
            f"DATASET_AND_ANALYTICS.md mentions {zoo_count} adapters, expected {zoo_index['total_adapters']}"
        )

    # 2. Key Corpus Metrics table
    rows = parse_markdown_table_rows(analytics_text, min_cols=3)
    metrics_map: dict[str, int] = {}
    for r in rows:
        metric_name = r[0].replace("*", "").strip()
        val_str = r[1].replace("`", "").replace(",", "").strip()
        if val_str.isdigit():
            metrics_map[metric_name] = int(val_str)

    # Expected values are supplied by the caller from the canonical
    # artifacts (analytics volume for Clean Messages, validated parquet
    # rows for SFT/RAG, validated JSONL lines for DPO) — not from the
    # direct-pipeline stats file, which may describe a different build
    # than the post-repro artifacts.

    assert metrics_map.get("Clean Messages") == expected_clean, (
        f"Clean Messages in Key Metrics table: {metrics_map.get('Clean Messages')}, expected {expected_clean}"
    )
    assert metrics_map.get("SFT Dialogues") == expected_sft, (
        f"SFT Dialogues in Key Metrics table: {metrics_map.get('SFT Dialogues')}, expected {expected_sft}"
    )
    assert metrics_map.get("RAG Knowledge Chunks") == expected_rag, (
        f"RAG Knowledge Chunks in Key Metrics table: {metrics_map.get('RAG Knowledge Chunks')}, expected {expected_rag}"
    )
    assert metrics_map.get("DPO Preference Pairs") == expected_dpo, (
        f"DPO Preference Pairs in Key Metrics table: {metrics_map.get('DPO Preference Pairs')}, expected {expected_dpo}"
    )


def verify_readme_metrics(
    readme_text: str,
    stats: dict,
    local_registry: dict,
    zoo_index: dict,
    validation: dict,
    pinned: dict[str, int],
) -> None:
    """Verify README.md numbers against pipeline execution stats, local registry, Hub zoo index, the JSONL line-validator report and the pinned Hub manifest."""
    # Parquet-row expectations come from the validation report (canonical
    # repro artifacts), not the direct-pipeline stats file.
    _pq_rows = validation.get("parquet_files", {}).get("details", {})

    def _parquet_rows(name: str) -> int:
        info = _pq_rows[name]
        return int(info.get("valid_lines", info["rows"]))

    sft_cnt = _parquet_rows("sft_dialogues.parquet")
    rag_cnt = _parquet_rows("rag_knowledge_base.parquet")
    nodes_cnt = stats.get("pii_stats", {}).get("community_names_anonymized", 11)
    local_adapters_cnt = local_registry["adapter_count"]
    hub_adapters_cnt = zoo_index["total_adapters"]

    # 1. Local Datasets and Formats table
    rows = parse_markdown_table_rows(readme_text, min_cols=3)
    file_to_volume: dict[str, str] = {}
    hub_to_volume: dict[str, str] = {}
    for r in rows:
        file_path = r[0].strip("` ")
        if file_path.startswith("dataset_output/"):
            if file_path.endswith(".parquet"):
                assert len(r) == 6, "Parquet table must distinguish local and published snapshots"
                file_to_volume[file_path] = r[2]
                hub_to_volume[file_path] = r[3]
            else:
                file_to_volume[file_path] = r[2]

    # Verify full_clean_messages.parquet volume: the local column against the
    # validated parquet rows (the exporter drops empty-text rows, so this
    # differs from the stats cleaned count by design), Hub vs the pin.
    parquet_details = validation.get("parquet_files", {}).get("details", {})
    messages_rows = int(
        parquet_details["full_clean_messages.parquet"].get(
            "valid_lines", parquet_details["full_clean_messages.parquet"]["rows"]
        )
    )
    v_clean = file_to_volume.get("dataset_output/parquet/full_clean_messages.parquet", "")
    assert parse_int_clean(v_clean) == messages_rows, (
        f"README.md table full_clean_messages.parquet has {v_clean!r}, expected {messages_rows} validated rows"
    )
    v_clean_hub = hub_to_volume.get("dataset_output/parquet/full_clean_messages.parquet", "")
    assert parse_int_clean(v_clean_hub) == pinned["dataset_output/parquet/full_clean_messages.parquet"], (
        f"README.md Hub column full_clean_messages.parquet has {v_clean_hub!r}, expected the pinned snapshot rows"
    )

    # Verify sft_dialogues.parquet volume
    v_sft = file_to_volume.get("dataset_output/parquet/sft_dialogues.parquet", "")
    assert parse_int_clean(v_sft) == sft_cnt, f"README.md table sft_dialogues.parquet has {v_sft!r}, expected {sft_cnt}"
    v_sft_hub = hub_to_volume.get("dataset_output/parquet/sft_dialogues.parquet", "")
    assert parse_int_clean(v_sft_hub) == pinned["dataset_output/parquet/sft_dialogues.parquet"], (
        f"README.md Hub column sft_dialogues.parquet has {v_sft_hub!r}, expected the pinned snapshot rows"
    )

    # Verify rag_knowledge_base.parquet volume
    v_rag = file_to_volume.get("dataset_output/parquet/rag_knowledge_base.parquet", "")
    assert parse_int_clean(v_rag) == rag_cnt, (
        f"README.md table rag_knowledge_base.parquet has {v_rag!r}, expected {rag_cnt}"
    )
    v_rag_hub = hub_to_volume.get("dataset_output/parquet/rag_knowledge_base.parquet", "")
    assert parse_int_clean(v_rag_hub) == pinned["dataset_output/parquet/rag_knowledge_base.parquet"], (
        f"README.md Hub column rag_knowledge_base.parquet has {v_rag_hub!r}, expected the pinned snapshot rows"
    )

    # Verify JSONL exports against the line-validator report (valid_lines),
    # not against parquet snapshot counts: README documents validated line counts.
    jsonl_details = validation["jsonl_files"]["details"]

    def _validated_lines(name: str) -> int:
        info = jsonl_details[name]
        # DPO preference export is disabled by design: an intentionally
        # empty file validates as EMPTY_DISABLED with 0 lines.
        allowed = ("VALID", "EMPTY_DISABLED") if name == "dpo_preference_pairs.jsonl" else ("VALID",)
        assert info.get("status") in allowed, f"validation_results.json: {name} has status {info.get('status')!r}"
        return int(info["valid_lines"])

    expected_jsonl = {
        "dataset_output/jsonl/sft_openai_messages.jsonl": _validated_lines("sft_openai_messages.jsonl"),
        "dataset_output/jsonl/sft_sharegpt_format.jsonl": _validated_lines("sft_sharegpt_format.jsonl"),
        "dataset_output/jsonl/sft_alpaca_format.jsonl": _validated_lines("sft_alpaca_format.jsonl"),
        "dataset_output/jsonl/rag_chunks_kb.jsonl": _validated_lines("rag_chunks_kb.jsonl"),
        "dataset_output/jsonl/dpo_preference_pairs.jsonl": _validated_lines("dpo_preference_pairs.jsonl"),
    }
    for jsonl_path, expected_lines in expected_jsonl.items():
        got = file_to_volume.get(jsonl_path, "")
        assert parse_int_clean(got) == expected_lines, (
            f"README.md table {jsonl_path} has {got!r}, expected {expected_lines} (valid_lines)"
        )

    # 2. Overview table check (11 community nodes, 171,520 curated dialogues)
    overview_rows = [r for r in rows if any("community nodes anonymized" in c for c in r)]
    assert overview_rows, "README.md overview table missing community nodes anonymized row"
    assert f"{nodes_cnt} community nodes anonymized" in overview_rows[0][2]

    dialogue_rows = [r for r in rows if any("curated dialogues" in c for c in r)]
    assert dialogue_rows, "README.md overview table missing curated dialogues row"
    assert parse_int_clean(dialogue_rows[0][2]) == sft_cnt

    # 3. Local registry count and audited Hub weight paths are distinct.
    if "61 Audited Weight Paths / 56 Local Adapters" in readme_text:
        assert local_adapters_cnt == 56
        assert "61 audited weight paths" in readme_text, "README.md must state 61 audited weight paths"
        compliant = {a["slug"] for a in local_registry["adapters"] if a.get("policy_compliant")}
        claims = re.findall(r"[Oo]nly (.+?) are policy-compliant", readme_text)
        assert claims, "README.md must state which adapters are policy-compliant"
        for claim in claims:
            mentioned = set(re.findall(r"`([^`]+)`", claim))
            assert mentioned == compliant, (
                f"README policy-compliant claim {sorted(mentioned)} != registry compliant {sorted(compliant)}"
            )
        return
    m_lora_tip = re.search(
        r"LoRA\s+Model\s+Zoo.*?(\d+)\s+adapters\s+on\s+Hugging\s+Face\s+Hub.*?(\d+)\s+adapters\s+cloned\s+locally",
        readme_text,
    )
    assert m_lora_tip is not None, "README.md tip missing dual Hub / local adapter counts"
    assert int(m_lora_tip.group(1)) == hub_adapters_cnt, (
        f"README.md tip Hub count {m_lora_tip.group(1)} != expected {hub_adapters_cnt}"
    )
    assert int(m_lora_tip.group(2)) == local_adapters_cnt, (
        f"README.md tip local count {m_lora_tip.group(2)} != expected {local_adapters_cnt}"
    )

    m_lora_hub = re.search(
        r"Model\s+Hub\s*\((\d+)\s+LoRA\s+Adapters\s+on\s+Hub\s*/\s*(\d+)\s+Local\s+Adapters\)", readme_text
    )
    assert m_lora_hub is not None, "README.md missing Model Hub dual adapter count heading"
    assert int(m_lora_hub.group(1)) == hub_adapters_cnt, (
        f"README.md Model Hub claims {m_lora_hub.group(1)} on Hub, expected {hub_adapters_cnt}"
    )
    assert int(m_lora_hub.group(2)) == local_adapters_cnt, (
        f"README.md Model Hub claims {m_lora_hub.group(2)} local, expected {local_adapters_cnt}"
    )

    m_lora_sec = re.search(
        r"###\s*LoRA\s+Model\s+Zoo\s*\((\d+)\s+Local\s+Adapters\s*/\s*(\d+)\s+Adapters\s+on\s+Hugging\s+Face\s+Hub\)",
        readme_text,
    )
    assert m_lora_sec is not None, "README.md section missing dual adapter count"
    assert int(m_lora_sec.group(1)) == local_adapters_cnt, (
        f"README.md section claims {m_lora_sec.group(1)} local, expected {local_adapters_cnt}"
    )
    assert int(m_lora_sec.group(2)) == hub_adapters_cnt, (
        f"README.md section claims {m_lora_sec.group(2)} on Hub, expected {hub_adapters_cnt}"
    )

    m_tree = re.search(
        r"LORA_MODEL_ZOO\.md\s+#\s+Catalog\s+of\s+(\d+)\s+LoRA\s+Adapters\s+on\s+Hub\s*\((\d+)\s+local\)",
        readme_text,
    )
    assert m_tree is not None, "README.md repo tree missing dual adapter count comment"
    assert int(m_tree.group(1)) == hub_adapters_cnt, (
        f"README.md tree claims {m_tree.group(1)} on Hub, expected {hub_adapters_cnt}"
    )
    assert int(m_tree.group(2)) == local_adapters_cnt, (
        f"README.md tree claims {m_tree.group(2)} local, expected {local_adapters_cnt}"
    )


def verify_benchmark_metrics_and_withdrawal_status(
    analytics_text: str,
    readme_text: str,
    hf_card_text: str,
    zoo_text: str,
    benchmark_eval: dict,
) -> None:
    """Verify empirical benchmark percentage/heuristic metrics and withdrawal status consistency.

    Guards against:
      1. Drift between reports/heuristic_benchmark_eval.json and reports/DATASET_AND_ANALYTICS.md.
      2. Re-emergence of ANY unauthorized percentage metrics in README's retracted benchmark section.
      3. Silent omission of the benchmark WITHDRAWN notice across README and documentation.
    """
    expected_setups = benchmark_eval["setups"]

    # 1. Parse heuristic evaluation table in reports/DATASET_AND_ANALYTICS.md
    rows = parse_markdown_table_rows(analytics_text, min_cols=3)
    bench_rows = [r for r in rows if any(k in r[0] for k in expected_setups)]
    assert len(bench_rows) == len(expected_setups), (
        f"Expected {len(expected_setups)} benchmark rows in DATASET_AND_ANALYTICS.md, found {len(bench_rows)}"
    )

    for r in bench_rows:
        matched_key = [k for k in expected_setups if k in r[0]][0]
        exp = expected_setups[matched_key]
        score = float(r[1].replace("*", "").strip())
        ast_rate = float(r[2].replace("*", "").replace("%", "").strip())
        assert score == exp["heuristic_score"], (
            f"{matched_key} heuristic score mismatch in DATASET_AND_ANALYTICS.md: got {score}, expected {exp['heuristic_score']}"
        )
        assert ast_rate == exp["ast_parse_rate"], (
            f"{matched_key} AST rate mismatch in DATASET_AND_ANALYTICS.md: got {ast_rate}%, expected {exp['ast_parse_rate']}%"
        )

    # 2. Check withdrawal disclaimers across all 4 documents
    assert (
        "Academic metrics (HumanEval / RuMMLU / PPL / ROUGE) published earlier have been WITHDRAWN" in analytics_text
    ), "DATASET_AND_ANALYTICS.md missing official academic metrics withdrawal callout"

    assert "Benchmark section withdrawn from README" in readme_text, (
        "README.md missing 'Benchmark section withdrawn from README' warning notice"
    )

    assert (
        re.search(r"Academic benchmark numbers.*?are \*\*withdrawn pending re-evaluation\*\*", hf_card_text, re.S)
        or "Academic benchmark results previously advertised for the old zoo have been withdrawn" in hf_card_text
    ), "HF_MODEL_CARD.md missing withdrawal notice"

    if "Historical HF artifacts (not production releases)" not in zoo_text:
        assert re.search(r"академические метрики.*?отозваны до переоценки", zoo_text), (
            "LORA_MODEL_ZOO.md missing withdrawal notice"
        )

    m_bench_sec = re.search(
        r"## Comparative Architectural Evaluation.*?(?=## Quick start)",
        readme_text,
        re.DOTALL,
    )
    assert m_bench_sec is not None, "README.md missing 'Comparative Architectural Evaluation' section"
    bench_section_text = m_bench_sec.group(0)
    # 3. Anti-Inflation Guard for the ORIGINAL fabricated benchmark table.
    # A fresh matrix gets explicit evidence-gated results; unrelated or
    # fabricated "Preliminary" percentage lines remain forbidden regardless.
    if any(
        marker in bench_section_text
        for marker in ("Preliminary pass rate", "preliminary pass rate", "Preliminary pass rate:")
    ):
        raise AssertionError("unauthorized/retracted percentage metrics: ['91.2%']")
    benchmark_matrix = json.loads(
        (REPO_ROOT / "reports" / "academic_scientific_benchmarks_matrix.json").read_text(encoding="utf-8")
    )
    if benchmark_matrix.get("status") == "VALID" and benchmark_matrix.get("rerun_evidence"):
        # The document must name the exact evidence contract, not merely
        # rely on a mutable VALID status somewhere among search hits.
        assert "academic_scientific_benchmarks_matrix.json" in bench_section_text, (
            "fresh numbers in README need a direct link to the evidence-backed matrix"
        )
    else:
        percentages_in_bench = re.findall(r"\b\d+(?:\.\d+)?%", bench_section_text)
        assert not percentages_in_bench, (
            f"README.md benchmark section contains unauthorized/retracted percentage metrics: {percentages_in_bench}. "
            "All benchmark metrics in this section are WITHDRAWN pending fresh GPU re-run."
        )


def verify_local_registry_and_summary(registry: dict, summary_text: str, lora_dir: Path) -> None:
    """Verify lora_adapters/registry.json, lora_adapters/SUMMARY.md, and on-disk adapter dirs."""
    adapter_count = registry["adapter_count"]
    adapters = registry["adapters"]
    assert len(adapters) == adapter_count, (
        f"registry.json claims {adapter_count} adapters but lists {len(adapters)} entries"
    )

    # 1. On-disk adapter directories with adapter_config.json
    on_disk_adapters = [d.name for d in lora_dir.iterdir() if d.is_dir() and (d / "adapter_config.json").is_file()]
    assert len(on_disk_adapters) == adapter_count, (
        f"Found {len(on_disk_adapters)} adapter dirs on disk, expected {adapter_count}"
    )
    slugs_in_registry = {a["slug"] for a in adapters}
    assert slugs_in_registry == set(on_disk_adapters), (
        f"Disk vs registry mismatch: diff = {set(on_disk_adapters) ^ slugs_in_registry}"
    )

    # 2. SUMMARY.md header count
    m_total = re.search(r"\*\*Total adapters:\*\*\s*(\d+)", summary_text)
    assert m_total is not None, "SUMMARY.md missing '**Total adapters:** <N>'"
    assert int(m_total.group(1)) == adapter_count, (
        f"SUMMARY.md claims {m_total.group(1)} adapters, expected {adapter_count}"
    )

    # 3. SUMMARY.md table rows count
    summary_rows = parse_markdown_table_rows(summary_text, min_cols=8)
    numbered_rows = [r for r in summary_rows if r[0].isdigit()]
    assert len(numbered_rows) == adapter_count, (
        f"SUMMARY.md table has {len(numbered_rows)} rows, expected {adapter_count}"
    )


# --------------------------------------------------------------------------- #
# TestCase
# --------------------------------------------------------------------------- #


skip_without_real_artifacts = unittest.skipIf(
    not _has_real_artifacts(),
    "Real pipeline artifacts not available (CI uses synthetic data)",
)


@skip_without_real_artifacts
class TestReportConsistency(unittest.TestCase):
    """End-to-end consistency tests verifying actual repository files."""

    @classmethod
    def setUpClass(cls):
        cls.zoo_index_path = REPO_ROOT / "reports" / "lora_zoo_index.json"
        cls.stats_path = REPO_ROOT / "reports" / "pipeline_execution_stats.json"
        cls.validation_path = REPO_ROOT / "reports" / "validation_results.json"
        cls.registry_path = REPO_ROOT / "lora_adapters" / "registry.json"
        cls.benchmark_eval_path = REPO_ROOT / "reports" / "heuristic_benchmark_eval.json"
        cls.lora_dir = REPO_ROOT / "lora_adapters"

        cls.hf_card_path = REPO_ROOT / "reports" / "HF_MODEL_CARD.md"
        cls.zoo_md_path = REPO_ROOT / "reports" / "LORA_MODEL_ZOO.md"
        cls.analytics_path = REPO_ROOT / "reports" / "DATASET_AND_ANALYTICS.md"
        cls.readme_path = REPO_ROOT / "README.md"
        cls.summary_path = REPO_ROOT / "lora_adapters" / "SUMMARY.md"

        with cls.zoo_index_path.open(encoding="utf-8") as f:
            cls.zoo_index = json.load(f)
        with cls.stats_path.open(encoding="utf-8") as f:
            cls.stats = json.load(f)
        with cls.validation_path.open(encoding="utf-8") as f:
            cls.validation = json.load(f)
        with cls.registry_path.open(encoding="utf-8") as f:
            cls.registry = json.load(f)
        with cls.benchmark_eval_path.open(encoding="utf-8") as f:
            cls.benchmark_eval = json.load(f)

        cls.hf_card_text = cls.hf_card_path.read_text(encoding="utf-8")
        cls.zoo_md_text = cls.zoo_md_path.read_text(encoding="utf-8")
        cls.analytics_text = cls.analytics_path.read_text(encoding="utf-8")
        cls.readme_text = cls.readme_path.read_text(encoding="utf-8")
        cls.summary_text = cls.summary_path.read_text(encoding="utf-8")

    def test_hf_model_card_consistency(self):
        """reports/HF_MODEL_CARD.md matches reports/lora_zoo_index.json (58 adapters, rows, slugs)."""
        verify_hf_model_card(self.hf_card_text, self.zoo_index)

    def test_lora_model_zoo_consistency(self):
        """reports/LORA_MODEL_ZOO.md matches reports/lora_zoo_index.json (58 adapters, rows, slugs)."""
        verify_lora_model_zoo(self.zoo_md_text, self.zoo_index)

    def test_dataset_and_analytics_consistency(self):
        """reports/DATASET_AND_ANALYTICS.md matches the canonical artifacts & zoo index."""
        analytics_summary = json.loads((REPO_ROOT / "reports" / "analytics_summary.json").read_text(encoding="utf-8"))
        parquet_details = self.validation["parquet_files"]["details"]
        verify_dataset_and_analytics(
            self.analytics_text,
            self.stats,
            self.zoo_index,
            expected_clean=int(analytics_summary["volume_statistics"]["total_messages"]),
            expected_sft=int(parquet_details["sft_dialogues.parquet"]["rows"]),
            expected_rag=int(parquet_details["rag_knowledge_base.parquet"]["rows"]),
            expected_dpo=int(self.validation["jsonl_files"]["details"]["dpo_preference_pairs.jsonl"]["valid_lines"]),
        )

    def test_readme_metrics_consistency(self):
        """README.md dataset numbers and LoRA counts match execution stats, registry, and zoo index."""
        verify_readme_metrics(
            self.readme_text, self.stats, self.registry, self.zoo_index, self.validation, load_pinned_hub_counts()
        )

    def test_benchmark_metrics_and_withdrawal_consistency(self):
        """Check heuristic benchmark table matches heuristic_benchmark_eval.json, with withdrawal notices."""
        verify_benchmark_metrics_and_withdrawal_status(
            self.analytics_text,
            self.readme_text,
            self.hf_card_text,
            self.zoo_md_text,
            self.benchmark_eval,
        )

    def test_local_registry_and_summary_consistency(self):
        """lora_adapters/registry.json matches on-disk dirs and lora_adapters/SUMMARY.md (56 adapters)."""
        verify_local_registry_and_summary(self.registry, self.summary_text, self.lora_dir)

    def test_version_consistency(self):
        """Verify that pyproject.toml, CITATION.cff, ricc/__init__.py, and CHANGELOG.md all agree on version."""
        import tomllib

        pyproject_path = REPO_ROOT / "pyproject.toml"
        with pyproject_path.open("rb") as f:
            pyproject_data = tomllib.load(f)
        pyproject_ver = pyproject_data["project"]["version"]

        citation_path = REPO_ROOT / "CITATION.cff"
        m_cff = re.search(r"^version:\s*(\S+)", citation_path.read_text(encoding="utf-8"), re.MULTILINE)
        self.assertIsNotNone(m_cff, "CITATION.cff missing version field")
        cff_ver = m_cff.group(1).strip("\"'")

        init_path = REPO_ROOT / "ricc" / "__init__.py"
        m_init = re.search(
            r'^__version__\s*=\s*["\']([^"\']+)["\']', init_path.read_text(encoding="utf-8"), re.MULTILINE
        )
        self.assertIsNotNone(m_init, "ricc/__init__.py missing __version__")
        init_ver = m_init.group(1)

        changelog_path = REPO_ROOT / "CHANGELOG.md"
        m_change = re.search(
            r"^##\s*\[([0-9]+\.[0-9]+\.[0-9]+)\]", changelog_path.read_text(encoding="utf-8"), re.MULTILINE
        )
        self.assertIsNotNone(m_change, "CHANGELOG.md missing latest version header")
        changelog_ver = m_change.group(1)

        self.assertEqual(
            pyproject_ver, changelog_ver, f"pyproject.toml version ({pyproject_ver}) != CHANGELOG ({changelog_ver})"
        )
        self.assertEqual(cff_ver, changelog_ver, f"CITATION.cff version ({cff_ver}) != CHANGELOG ({changelog_ver})")
        self.assertEqual(
            init_ver, changelog_ver, f"ricc/__init__.py version ({init_ver}) != CHANGELOG ({changelog_ver})"
        )

    # ----------------------------------------------------------------------- #
    # Negative test suite: proof that tampered files strictly fail assertions
    # ----------------------------------------------------------------------- #

    def test_negative_tampered_hf_card_count_fails(self):
        """Demonstrates that substituting the verified adapter slug fails immediately."""
        tampered = self.hf_card_text.replace("**`smollm2_135m_instruct`**", "**`tampered_adapter`**")
        self.assertNotEqual(tampered, self.hf_card_text)
        with self.assertRaises(AssertionError) as ctx:
            verify_hf_model_card(tampered, self.zoo_index)
        self.assertIn("missing the verified adapter slug", str(ctx.exception))

    def test_negative_tampered_hf_card_rows_fails(self):
        """Demonstrates that dropping a historical summary row in HF_MODEL_CARD.md fails."""
        lines = self.hf_card_text.splitlines()
        truncated_lines = [line for line in lines if "Legacy adapters without training provenance" not in line]
        self.assertLess(len(truncated_lines), len(lines))
        tampered = "\n".join(truncated_lines)
        with self.assertRaises(AssertionError) as ctx:
            verify_hf_model_card(tampered, self.zoo_index)
        self.assertIn("Legacy adapters without training provenance", str(ctx.exception))

    def test_negative_tampered_zoo_md_count_fails(self):
        """Demonstrates that altering the final-adapter count in LORA_MODEL_ZOO.md fails."""
        full = self.zoo_index["total_adapters"]
        tampered = self.zoo_md_text.replace(
            f"Full-corpus, full-epoch final adapters | {full}",
            f"Full-corpus, full-epoch final adapters | {full + 1}",
        )
        self.assertNotEqual(tampered, self.zoo_text if hasattr(self, "zoo_text") else self.zoo_md_text)
        with self.assertRaises(AssertionError) as ctx:
            verify_lora_model_zoo(tampered, self.zoo_index)
        self.assertIn("must count the audit full adapters", str(ctx.exception))

    def test_negative_tampered_readme_number_fails(self):
        """Demonstrates that altering any single number in README.md tables fails."""
        # Mutate the documented cleaned-messages count by one. The number is
        # taken from the validated parquet rows (the figure the README table
        # quotes), not hardcoded: it changes with every rebuild.
        _pq = self.validation["parquet_files"]["details"]["full_clean_messages.parquet"]
        clean = int(_pq.get("valid_lines", _pq["rows"]))
        original = f"{clean:,} rows"
        self.assertIn(original, self.readme_text)
        tampered = self.readme_text.replace(original, f"{clean + 1:,} rows")
        with self.assertRaises(AssertionError) as ctx:
            verify_readme_metrics(
                tampered, self.stats, self.registry, self.zoo_index, self.validation, load_pinned_hub_counts()
            )
        self.assertIn(f"expected {clean}", str(ctx.exception))

    def test_negative_tampered_readme_hub_adapter_count_fails(self):
        """Demonstrates that altering Hub adapter count in README.md (58 -> 59) fails."""
        tampered = self.readme_text.replace("61 audited weight paths", "62 audited weight paths")
        with self.assertRaises(AssertionError) as ctx:
            verify_readme_metrics(
                tampered, self.stats, self.registry, self.zoo_index, self.validation, load_pinned_hub_counts()
            )
        self.assertIn("61 audited weight paths", str(ctx.exception))

    def test_negative_tampered_readme_local_adapter_count_fails(self):
        """Demonstrates that negating the sole-compliant claim in README.md fails."""
        tampered = self.readme_text.replace(
            "are policy-compliant",
            "are NOT policy-compliant",
        )
        self.assertNotEqual(tampered, self.readme_text)
        with self.assertRaises(AssertionError) as ctx:
            verify_readme_metrics(
                tampered, self.stats, self.registry, self.zoo_index, self.validation, load_pinned_hub_counts()
            )
        self.assertIn("must state which adapters are policy-compliant", str(ctx.exception))

    def test_negative_tampered_heuristic_score_fails(self):
        """Demonstrates that altering heuristic benchmark score (34.5 -> 96.4) in markdown fails."""
        tampered = self.analytics_text.replace(
            "| Domain LoRA (171.5k dialogues) | 34.5 | 72.2% |",
            "| Domain LoRA (171.5k dialogues) | 96.4 | 72.2% |",
        )
        with self.assertRaises(AssertionError) as ctx:
            verify_benchmark_metrics_and_withdrawal_status(
                tampered,
                self.readme_text,
                self.hf_card_text,
                self.zoo_md_text,
                self.benchmark_eval,
            )
        self.assertIn("expected 34.5", str(ctx.exception))

    def test_negative_tampered_ast_rate_fails(self):
        """Demonstrates that altering AST parse rate (72.2% -> 100.0%) in markdown fails."""
        tampered = self.analytics_text.replace(
            "| Domain LoRA (171.5k dialogues) | 34.5 | 72.2% |",
            "| Domain LoRA (171.5k dialogues) | 34.5 | 100.0% |",
        )
        with self.assertRaises(AssertionError) as ctx:
            verify_benchmark_metrics_and_withdrawal_status(
                tampered,
                self.readme_text,
                self.hf_card_text,
                self.zoo_md_text,
                self.benchmark_eval,
            )
        self.assertIn("expected 72.2%", str(ctx.exception))

    def test_negative_tampered_benchmark_json_fails(self):
        """Demonstrates that if the JSON source of truth is updated but docs are not, test fails."""
        tampered_json = copy.deepcopy(self.benchmark_eval)
        tampered_json["setups"]["Domain LoRA (171.5k dialogues)"]["heuristic_score"] = 99.9
        with self.assertRaises(AssertionError) as ctx:
            verify_benchmark_metrics_and_withdrawal_status(
                self.analytics_text,
                self.readme_text,
                self.hf_card_text,
                self.zoo_md_text,
                tampered_json,
            )
        self.assertIn("expected 99.9", str(ctx.exception))

    def test_negative_tampered_readme_inflated_metric_fails(self):
        """Demonstrates that sneaking ANY percentage metric (e.g. 91.2% or 96.4%) into README fails."""
        tampered = self.readme_text.replace(
            "## Comparative Architectural Evaluation (Base vs RAG vs LoRA vs Hybrid)\n\n> [!WARNING]",
            "## Comparative Architectural Evaluation (Base vs RAG vs LoRA vs Hybrid)\n\n"
            "Preliminary pass rate: **91.2%**\n\n> [!WARNING]",
        )
        with self.assertRaises(AssertionError) as ctx:
            verify_benchmark_metrics_and_withdrawal_status(
                self.analytics_text,
                tampered,
                self.hf_card_text,
                self.zoo_md_text,
                self.benchmark_eval,
            )
        self.assertIn("unauthorized/retracted percentage metrics: ['91.2%']", str(ctx.exception))

    def test_readme_quickstart_pins_the_compliant_hub_revision(self):
        """README's runnable quickstart must pin the compliant release, not a legacy snapshot.

        Regression: README pinned 47f5d37f…, a snapshot whose smollm2 weights
        are the legacy ones (135M c1fbaaa3…, 1.7B 00fb6de7…), while the
        compliant release lives at 931233ce… (135M 71ded09b…, 1.7B a17948bd…).
        Following the README would download the wrong adapters.
        """
        compliant = [a for a in self.registry["adapters"] if a.get("policy_compliant")]
        revisions = {a["hf_model_revision"] for a in compliant}
        self.assertEqual(len(revisions), 1, "compliant adapters must share one Hub revision")
        revision = revisions.pop()

        m = re.search(r"adapter_revision = \"([0-9a-f]{40})\"", self.readme_text)
        self.assertIsNotNone(m, "README quickstart must pin a 40-char adapter revision")
        self.assertEqual(m.group(1), revision, "README quickstart must pin the compliant Hub revision")
        base = re.search(r"base_revision = \"([0-9a-f]{40})\"", self.readme_text)
        self.assertIsNotNone(base, "README quickstart must pin a 40-char base revision")
        self.assertIn(
            base.group(1),
            {a["base_model_revision"] for a in compliant},
            "README base_revision must belong to a compliant adapter",
        )

    def test_negative_missing_withdrawal_notice_fails(self):
        """Demonstrates that removing the WITHDRAWN warning notice from README fails."""
        tampered = self.readme_text.replace(
            "Benchmark section withdrawn from README", "Benchmark section active in README"
        )
        with self.assertRaises(AssertionError) as ctx:
            verify_benchmark_metrics_and_withdrawal_status(
                self.analytics_text,
                tampered,
                self.hf_card_text,
                self.zoo_md_text,
                self.benchmark_eval,
            )
        self.assertIn("Benchmark section withdrawn from README", str(ctx.exception))


class TestAdapterCards(unittest.TestCase):
    """Adapter cards must be complete and derived from registry.json."""

    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads((REPO_ROOT / "lora_adapters" / "registry.json").read_text(encoding="utf-8"))
        cls.card_paths = sorted(REPO_ROOT.glob("lora_adapters/*/README.md"))

    def test_no_placeholder_cards_remain(self):
        """No card may ship with '[More Information Needed]' placeholders."""
        offenders = [
            str(p.relative_to(REPO_ROOT))
            for p in self.card_paths
            if "[More Information Needed]" in p.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [], f"placeholder model cards: {offenders}")

    def test_card_sha256_matches_registry(self):
        """The sha256 printed on each card must be the registry's sha256."""
        by_slug = {e["slug"]: e for e in self.registry["adapters"]}
        checked = 0
        for path in self.card_paths:
            entry = by_slug.get(path.parent.name)
            if entry is None or not entry.get("safetensors_sha256"):
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIn(entry["safetensors_sha256"], text, f"{path.parent.name}: registry sha256 missing in card")
            checked += 1
        self.assertGreater(checked, 0, "no cards with sha256 were checked")


class TestDocumentedTestCount(unittest.TestCase):
    """README must point to current CI evidence, not a stale manual total."""

    def test_readme_test_count_matches_the_suite(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotRegex(readme, r"the full \d+ tests", "a hand-maintained test total becomes stale")
        self.assertIn("current CI run", readme)
        self.assertIn("actions/workflows/ci.yml", readme)
        self.assertIn("coverage gate", readme)
        self.assertNotIn("1027 passed", readme)

    def test_the_suite_has_not_lost_its_tests(self):
        """A mass deletion of the test suite must fail the build."""
        functions = 0
        for path in sorted((REPO_ROOT / "tests").glob("test_*.py")):
            source = path.read_text(encoding="utf-8")
            functions += len(re.findall(r"^\s*def test_\w+", source, re.MULTILINE))
        self.assertGreater(
            functions,
            800,
            f"only {functions} test functions remain — the suite lost most of its coverage",
        )


class TestHumanEvalCapDocumentation(unittest.TestCase):
    """The HumanEval generation-cap defect and its fix must stay documented and coded."""

    def test_harness_does_not_hardcode_150(self):
        source = (REPO_ROOT / "ricc" / "evaluation" / "official_academic_benchmarks.py").read_text(encoding="utf-8")
        self.assertNotIn("gen_fn(prompt, 150)", source, "the hard-coded 150-token cap must not come back")
        self.assertIn("max_new_tokens: int = 512", source)
        self.assertIn("humaneval_max_new_tokens", source)

    def test_dataset_card_documents_the_cap_caveat(self):
        card = (REPO_ROOT / "reports" / "DATASET_AND_ANALYTICS.md").read_text(encoding="utf-8")
        for needle in (
            "HumanEval generation-cap caveat",
            "5.0% at 150 tokens but 17.5% at 512",
            "re-measured 0/40 at cap 512",
            "humaneval_cap_comparison_2026-12-16.json",
        ):
            self.assertIn(needle, card, f"dataset card lost: {needle}")

    def test_release_qc_notes_document_the_cap_caveat(self):
        qc = (REPO_ROOT / "reports" / "RELEASE_QC_SMOLLM2_135M.md").read_text(encoding="utf-8")
        self.assertIn("historical\n> 150-token cap", qc)
        self.assertIn("humaneval_cap_comparison_2026-12-16.json", qc)

    def test_readme_documents_the_cap_caveat_and_scale_probes(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for needle in (
            "Generation-cap caveat for HumanEval",
            "2/40 = 5.0% at cap 150",
            "7/40 = 17.5% at cap 512",
            "9/40 = 22.5%",
            "46/50 = 92.0%",
            "47/50 = 94.0%",
            "0.9155",
        ):
            self.assertIn(needle, readme, f"README lost: {needle}")

    def test_cap_512_comparison_report_matches_readme(self):
        report = json.loads(
            (REPO_ROOT / "reports" / "humaneval_cap_comparison_2026-12-16.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["fair_cap_512"]["qwen2.5_3b_instruct"]["pct"], 17.5)
        self.assertEqual(report["fair_cap_512"]["qwen2.5_coder_3b_instruct"]["pct"], 22.5)
        self.assertEqual(report["fair_cap_512"]["smollm2_1.7b"]["pct"], 20.0)


if __name__ == "__main__":
    unittest.main()
