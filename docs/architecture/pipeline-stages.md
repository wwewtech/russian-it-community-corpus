# Pipeline Stages

`MasterDataPipeline` (`ricc/pipeline.py`) runs seven stages in sequence.
Each stage is wrapped in `time_stage()`, so its duration lands in the
`ricc_pipeline_stage_duration_seconds` histogram and its outcome in
`ricc_pipeline_stage_total{stage, status}`.

## Stage Diagram

```mermaid
flowchart TD
    Input["ChatExport_*/result.json"] --> S1["[1] Ingestion<br/>merge_multiple_exports()<br/>→ list[NormalizedMessage]"]
    S1 --> S2["[2] PII anonymization<br/>UnifiedPIIAnonymizer<br/>→ list[CleanedMessage]"]
    S2 --> S3["[3] Deduplication<br/>ExactDeduplicator + MinHashLSH"]
    S3 --> S4["[4] Taxonomy tagging<br/>TechnicalTagger → domain + tags"]
    S4 --> S5["[5] Graph extraction<br/>ThreadDAGBuilder + ConversationExtractor"]
    S5 --> SFT["list[SFTDialogue]"]
    S5 --> RAG["list[RAGChunk]"]
    S5 --> S6["[6] Export<br/>Parquet / JSONL (SFT, RAG, DPO)"]
    S6 --> S7["[7] Analytics & validation<br/>DeepChatAnalyzer + DatasetValidator"]
    S7 --> Output["dataset_output/ + reports/"]
```

## Stage Contracts

| Stage | Input → Output | Failure mode |
|---|---|---|
| 1 Ingestion | raw exports → `NormalizedMessage` | `IngestionError` on unreadable/malformed export |
| 2 PII | raw text → masked text + anon ids | `PIIAnonymizationError` |
| 3 Dedup | messages → deduplicated | `DeduplicationError` |
| 4 Taxonomy | text → domain/tags | `TaxonomyError` |
| 5 Graph | messages → threads/dialogues/chunks | `GraphExtractionError` |
| 6 Export | objects → parquet/jsonl | `ExportError` |
| 7 Analytics | artifacts → reports | `AnalyticsError` |

Typed errors carry `stage` context — see [Errors](../api/errors.md).

## Idempotence & State

The pipeline is stateless between runs: every run rebuilds from the raw
exports. Partial artifacts from a crashed run are overwritten; the
artifact manifest must be re-created after any successful run
(`python -m ricc.validation.artifact_manifest create ...`) so the
[SLO gate](../user-guide/slo-gate.md) can verify provenance.

## Runtime Environment

`ricc/bootstrap.setup_runtime_env()` centralizes UTF-8 stdio (Windows
cp1251 protection), `HF_HOME` → repo-local `.hf_cache`, tokenizers env
and structlog configuration. Entry points call it before importing heavy
third-party libraries — keep that ordering in new scripts.
