# Architecture Overview

RICC follows a **7-stage pipeline architecture** with clear separation of concerns, typed interfaces, and observability built-in.

## Pipeline Stages

```mermaid
graph TD
    A[Raw Telegram Exports] --> B[Ingestion]
    B --> C[PII Anonymization]
    C --> D[Deduplication]
    D --> E[Taxonomy Tagging]
    E --> F[Graph Extraction]
    F --> G[Export]
    G --> H[Analytics & Validation]
```

| Stage | Module | Input | Output |
|-------|--------|-------|--------|
| 1. Ingestion | `ricc.ingestion.loader` | JSON exports | `NormalizedMessage[]` |
| 2. PII Anonymization | `ricc.pii.deep_anonymizer` | `NormalizedMessage[]` | `CleanedMessage[]` |
| 3. Deduplication | `ricc.deduplication.*` | `CleanedMessage[]` | `CleanedMessage[]` (deduped) |
| 4. Taxonomy Tagging | `ricc.taxonomy.tagger` | `CleanedMessage[]` | `CleanedMessage[]` (tagged) |
| 5. Graph Extraction | `ricc.graph.*` | `CleanedMessage[]` | `SFTDialogue[]`, `RAGChunk[]`, `DPOPair[]` |
| 6. Export | `ricc.exporter.*` | Datasets | Parquet + JSONL |
| 7. Analytics/Validation | `ricc.analytics.*`, `ricc.validation.*` | Artifacts | Reports + SLO verdict |

## Key Design Principles

### 1. Type Safety
- All data models use **Pydantic v2** (`ricc/ingestion/schema.py`)
- `mypy --strict` on all `ricc/` modules
- Typed exception hierarchy (`ricc/errors.py`) for GPU/ML/pipeline errors

### 2. Single Source of Truth
- Configuration: `ricc/settings.py` (`pydantic-settings`)
- Pipeline params: `params.yaml` (DVC)
- No hardcoded values in business logic

### 3. Observability First
- Structured logging via `structlog` (JSON)
- Prometheus metrics on every stage
- SLO gate with SHIP/HOLD verdicts

### 4. Graceful Degradation
- Prefect orchestration optional (`try/except ImportError`)
- DVC optional (filesystem fallback)
- GPU training optional (CPU fallback)

### 5. Security by Default
- Zero-PII design (fail-closed)
- Read-only Docker containers
- No secrets in code (`.env.example` template)
- Artifact integrity via SHA256 manifests

## Data Flow

```mermaid
flowchart TD
    A["Telegram JSON"] --> B["NormalizedMessage (raw)"]
    B --> C["PII Scrubbing<br/>Regex + NER"]
    C --> D["CleanedMessage (anonymized)"]
    D --> E["Exact Deduplication (SHA256)"]
    E --> F["MinHash LSH<br/>Jaccard ≥ 0.80"]
    F --> G["CleanedMessage (deduplicated)"]
    G --> H["Domain Classification<br/>9 domains"]
    H --> I["Keyword Tagging<br/>Aho-Corasick"]
    I --> J["CleanedMessage (tagged)"]
    J --> K["Thread DAG<br/>reply-time heuristic"]
    K --> L["SFTDialogue / RAGChunk / DPOPair"]
    L --> M["Parquet + JSONL<br/>ShareGPT / Alpaca / ChatML"]
    M --> N["Analytics + Validation + PII Audit"]
    N --> O["SLO Gate → SHIP / HOLD"]
```

## Module Structure

```
ricc/
├── bootstrap.py          # Runtime env setup (UTF-8, HF, tokenizers)
├── settings.py           # Unified pydantic-settings config (the ONLY source)
├── errors.py             # Typed exception hierarchy
├── schema_version.py     # The published dataset contract (columns + version)
├── observability/        # Logging + metrics + run context
├── pipeline.py           # MasterDataPipeline orchestrator
├── ingestion/            # Load & normalize Telegram exports
├── pii/                  # PII scrubbing + anonymization
├── deduplication/        # Exact + MinHash LSH
├── taxonomy/             # Domain classification + tagging
├── graph/                # Thread DAG + conversation extraction
├── exporter/             # Parquet + JSONL exporters
├── analytics/            # Deep statistical/semantic analysis
├── validation/           # Schema + PII audit + artifact integrity
├── monitoring/           # Drift + SFT quality + SLO gate
├── lora/                 # LoRA training + model registry
├── rag/                  # Hybrid RAG pipeline
├── evaluation/           # Benchmark comparators
├── orchestration/        # Prefect flow (optional)
└── ricc/                 # Public API package
```

## Extensibility Points

- **Custom PII detectors** — Extend `RegexScrubber` or `NERScrubber`
- **New domains** — Add to `DOMAIN_TAXONOMY` in settings or `params.yaml`
- **Export formats** — Implement `Exporter` protocol
- **Validation checks** — Add to `DatasetValidator`
- **Drift metrics** — Extend `DatasetDriftMonitor`
