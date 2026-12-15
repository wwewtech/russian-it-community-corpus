"""
Master Pipeline Orchestrator for IT Community Data Engineering & Curation.
"""

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from ricc.analytics.engine import DeepChatAnalyzer, FullAnalysisReport
from ricc.analytics.report_generator import ReportGenerator
from ricc.deduplication.exact_dedup import ExactDeduplicator
from ricc.deduplication.minhash_lsh import MinHashLSH
from ricc.errors import (
    AnalyticsError,
    DeduplicationError,
    ExportError,
    GraphExtractionError,
    IngestionError,
    PIIAnonymizationError,
    PipelineError,
    TaxonomyError,
)
from ricc.exporter.dpo_exporter import DPOExporter
from ricc.exporter.jsonl_exporter import JSONLExporter
from ricc.exporter.parquet_exporter import ParquetExporter
from ricc.exporter.rag_exporter import RAGExporter
from ricc.graph.conversation_extractor import (
    ConversationExtractor,
    exclude_holdout_threads,
    plan_holdout_thread_ids,
    write_split_manifest,
)
from ricc.graph.thread_builder import ThreadDAGBuilder
from ricc.ingestion.loader import merge_multiple_exports
from ricc.ingestion.schema import CleanedMessage, NormalizedMessage, RAGChunk, SFTDialogue
from ricc.lora.policy_gate import CANONICAL_HOLDOUT_TAIL
from ricc.observability import (
    bind_run_context,
    pipeline_logger,
    record_stage_messages,
    time_stage,
)
from ricc.pii.anonymizer import UnifiedPIIAnonymizer
from ricc.settings import settings
from ricc.taxonomy.tagger import TechnicalTagger
from ricc.validation.benchmark import BenchmarkRunner
from ricc.validation.pii_attestation import bind_attestation, write_attestation
from ricc.validation.validator import DatasetValidator

# Stage name -> typed error raised when the stage body fails. Documented
# in docs/api/pipeline.md: run_all() surfaces PipelineError subclasses.
_STAGE_ERRORS: dict[str, type[PipelineError]] = {
    "ingestion": IngestionError,
    "pii_anonymization": PIIAnonymizationError,
    "deduplication": DeduplicationError,
    "taxonomy_tagging": TaxonomyError,
    "graph_extraction": GraphExtractionError,
    "export": ExportError,
    "analytics_validation": AnalyticsError,
}


@contextmanager
def _stage_guard(stage: str) -> Iterator[None]:
    """Log stage failure and re-raise as the stage-specific typed error.

    Any exception escaping a stage body becomes a PipelineError subclass
    (with ``stage`` set) so ``main.py``/``cli.py`` can report the failing
    stage and exit non-zero instead of dumping a bare traceback.
    """
    try:
        yield
    except PipelineError as exc:
        pipeline_logger.stage_end(stage, success=False, error=exc.message)
        raise
    except Exception as exc:  # noqa: BLE001 — deliberately re-wrapped into typed error
        typed = _STAGE_ERRORS[stage](f"{type(exc).__name__}: {exc}")
        typed.context["original_error"] = f"{type(exc).__name__}: {exc}"
        pipeline_logger.stage_end(stage, success=False, error=typed.message)
        raise typed from exc


class MasterDataPipeline:
    """
    Complete end-to-end data curation pipeline.
    """

    def __init__(
        self,
        raw_export_dirs: list[Path] | None = None,
        *,
        require_ner: bool = True,
        holdout_tail: int = CANONICAL_HOLDOUT_TAIL,
    ):
        # Canonical held-out tail reserved before any derived export: its
        # threads are excluded from RAG/DPO so the holdout cannot leak
        # through a side artifact (see split manifest).
        self.holdout_tail = holdout_tail
        self.raw_export_dirs = raw_export_dirs or settings.RAW_EXPORT_DIRS
        # ``require_ner`` is fail-closed by default: an unusable NER engine
        # aborts the pipeline instead of exporting regex-only text. It is
        # turned off only for explicitly non-publishable runs.
        self.anonymizer = UnifiedPIIAnonymizer(enable_ner=True, require_ner=require_ner)
        self.exact_dedup = ExactDeduplicator()
        self.minhash_lsh = MinHashLSH()
        self.tagger = TechnicalTagger()
        self.dag_builder = ThreadDAGBuilder()
        self.conv_extractor = ConversationExtractor()

        # Exporters
        self.parquet_exporter = ParquetExporter(settings.PARQUET_OUTPUT_DIR)
        self.jsonl_exporter = JSONLExporter(settings.JSONL_OUTPUT_DIR)
        self.rag_exporter = RAGExporter(settings.JSONL_OUTPUT_DIR)
        self.dpo_exporter = DPOExporter(settings.JSONL_OUTPUT_DIR)

        # Output states
        self.raw_messages: list[NormalizedMessage] = []
        self.cleaned_messages: list[CleanedMessage] = []
        self.threads: dict[int, list[CleanedMessage]] = {}
        self.sft_dialogues: list[SFTDialogue] = []
        self.rag_chunks: list[RAGChunk] = []
        self.dpo_pairs: list[dict[str, Any]] = []
        # Same-chat dedup aliases populated by the deduplication stage and
        # consumed by the graph stage for reply re-linking.
        self._parent_aliases: dict[tuple[int, int], tuple[int, int]] = {}
        self.analytics_report: FullAnalysisReport = {}
        self.validation_report: dict[str, Any] = {}

    def run_all(self) -> dict[str, Any]:
        """Execute all pipeline stages in sequence."""
        start_time = time.time()
        # Bind the run to every log line, so the messages of two runs can
        # be told apart and correlated with the artefacts of this one.
        run_id = bind_run_context(pipeline_name="ricc")
        pipeline_logger.stage_start("pipeline_start", run_id=run_id)
        pipeline_logger.progress("STARTING MASTER DATA ENGINEERING & CURATION PIPELINE")

        # Stage 1: Ingestion
        with _stage_guard("ingestion"), time_stage("ingestion"):
            pipeline_logger.stage_start("ingestion")
            chats_info, self.raw_messages = merge_multiple_exports(self.raw_export_dirs)
            if not self.raw_messages:
                # Fail closed: an empty ingestion must never masquerade as a
                # successful run that overwrites the published artifacts.
                raise IngestionError(
                    f"ingestion produced 0 messages from {self.raw_export_dirs} "
                    "(empty settings.RAW_EXPORT_DIRS?) — refusing to continue"
                )
            record_stage_messages("ingestion", len(self.raw_messages))
            pipeline_logger.stage_end("ingestion", success=True, messages=len(self.raw_messages))

        # The raw message count is part of the run summary, so it is kept
        # before the list itself is released.
        raw_messages_count = len(self.raw_messages)

        # Stage 2: PII Removal & User Pseudonymization
        with _stage_guard("pii_anonymization"), time_stage("pii_anonymization"):
            pipeline_logger.stage_start("pii_anonymization")
            # The streaming variant scrubs the corpus without holding the
            # input list and the output list at the same time; at 2.8M
            # messages that difference is several gigabytes. The raw list is
            # drained while it is scrubbed, so the peak is one corpus, not
            # two: the author pass reads the whole list first (it has to see
            # every author before any text is scrubbed), then the scrubbing
            # pass consumes the list from the front and the consumed prefix
            # is released in blocks.
            raw_messages = self.raw_messages

            def _drain() -> Iterator[NormalizedMessage]:
                index = 0
                while index < len(raw_messages):
                    yield raw_messages[index]
                    index += 1
                    if index % 50_000 == 0:
                        del raw_messages[:index]
                        index = 0

            # Large corpora scrub in parallel worker processes (NER/regex
            # are single-threaded per message): output order, pseudonym
            # numbering and fail-closed NER semantics are identical to the
            # sequential stream; see DeepPIIAnonymizer.process_all_parallel.
            if len(raw_messages) >= 50_000:
                # consume=True: the raw list is drained chunk by chunk as
                # the parallel scrubber writes its exchange files, so the
                # stage peak is one corpus, not raw + cleaned together.
                self.cleaned_messages = self.anonymizer.process_all_parallel(
                    raw_messages, workers=min(8, os.cpu_count() or 1), consume=True
                )
            else:
                self.cleaned_messages = list(self.anonymizer.process_stream(_drain(), raw_messages))
            pii_stats = self.anonymizer.get_stats_summary()
            record_stage_messages("pii_anonymization", len(self.cleaned_messages))
            pipeline_logger.stage_end(
                "pii_anonymization",
                success=True,
                phones=pii_stats.get("phones_scrubbed", 0),
                emails=pii_stats.get("emails_scrubbed", 0),
                wallets=pii_stats.get("crypto_wallets_scrubbed", 0),
                api_keys=pii_stats.get("api_keys_scrubbed", 0),
            )
            # The raw messages are no longer needed: dropping the
            # reference frees ~1.4 GB before the deduplication stage
            # builds its own index.
            self.raw_messages = []

            # Privacy attestation: the release gate and the publisher must be
            # able to tell an NER-scrubbed corpus from a regex-only one, so
            # the NER status is recorded next to the artefacts it describes.
            write_attestation(self.anonymizer, settings.REPORTS_DIR)

        # Stage 3: Exact & MinHash LSH Deduplication
        with _stage_guard("deduplication"), time_stage("deduplication"):
            pipeline_logger.stage_start("deduplication")
            # Chain the two streaming deduplicators directly instead of
            # materialising the exact-dedup output list first: the list
            # path kept the input list, the exact-output list and the
            # minhash-output list alive at once (~41 MB of reference
            # arrays at 2.57M rows; the message objects are shared).
            # Both stream variants share their implementation with the
            # list variants, so order, representative choice and
            # same-chat aliases are identical.
            stage3_input = self.cleaned_messages
            counts = {"exact_in": 0, "exact_out": 0}

            def _count_exact_in() -> Iterator[CleanedMessage]:
                for msg in stage3_input:
                    counts["exact_in"] += 1
                    yield msg

            def _count_exact_out() -> Iterator[CleanedMessage]:
                for msg in self.exact_dedup.deduplicate_stream(_count_exact_in()):
                    counts["exact_out"] += 1
                    yield msg

            self.cleaned_messages = list(self.minhash_lsh.deduplicate_stream(_count_exact_out(), show_progress=True))
            # Same-chat aliases of removed duplicates, for reply re-linking
            # in the graph stage (transitive resolution happens there).
            self._parent_aliases = {
                **self.exact_dedup.removed_aliases,
                **self.minhash_lsh.removed_aliases,
            }
            total_removed = len(stage3_input) - len(self.cleaned_messages)
            record_stage_messages("deduplication", total_removed)
            pipeline_logger.stage_end(
                "deduplication",
                success=True,
                removed=total_removed,
                exact_removed=counts["exact_in"] - counts["exact_out"],
            )

        # Stage 4: Domain Taxonomy & Technical Keyword Tagging
        with _stage_guard("taxonomy_tagging"), time_stage("taxonomy_tagging"):
            pipeline_logger.stage_start("taxonomy_tagging")
            self.cleaned_messages = self.tagger.tag_batch(self.cleaned_messages)
            record_stage_messages("taxonomy_tagging", len(self.cleaned_messages))
            pipeline_logger.stage_end("taxonomy_tagging", success=True)

        # Stage 5: Conversation Graph DAG & SFT/RAG Extraction
        with _stage_guard("graph_extraction"), time_stage("graph_extraction"):
            pipeline_logger.stage_start("graph_extraction")
            self.cleaned_messages, self.threads = self.dag_builder.build_threads(
                self.cleaned_messages, parent_aliases=self._parent_aliases or None
            )
            self.sft_dialogues = self.conv_extractor.extract_sft_dialogues(self.threads)
            # Split contract BEFORE derived exports: the canonical holdout
            # tail is reserved here and excluded from RAG/DPO, so it cannot
            # leak into evaluation through a side artifact.
            holdout_ids = plan_holdout_thread_ids(self.sft_dialogues, self.holdout_tail)
            train_threads = exclude_holdout_threads(self.threads, holdout_ids)
            holdout_threads = {tid: msgs for tid, msgs in self.threads.items() if tid in holdout_ids}
            self.rag_chunks = self.conv_extractor.extract_rag_chunks(train_threads)
            # Production DPO preference export stays disabled (no explicit
            # preference source); the heuristic counter is audit-only.
            self.dpo_pairs = self.conv_extractor.extract_dpo_pairs(train_threads)
            rag_excluded = len(self.conv_extractor.extract_rag_chunks(holdout_threads)) if holdout_threads else 0
            dpo_heuristic_excluded = (
                len(self.conv_extractor.extract_dpo_pairs(holdout_threads, allow_heuristic=True))
                if holdout_threads
                else 0
            )
            write_split_manifest(
                settings.REPORTS_DIR / "split_manifest.json",
                sft_dialogues=self.sft_dialogues,
                holdout_thread_ids=holdout_ids,
                holdout_tail=self.holdout_tail,
                rag_excluded_count=rag_excluded,
                dpo_heuristic_excluded_count=dpo_heuristic_excluded,
            )
            # Empty extraction is warned loudly but not fatal here: the
            # validation stage marks the run as failed (exit code 1 at the
            # entry points), and analytics may legitimately run on a subset.
            if not self.sft_dialogues:
                pipeline_logger.warning("graph_extraction produced 0 SFT dialogues; validation will fail")
            if not self.rag_chunks:
                pipeline_logger.warning("graph_extraction produced 0 RAG chunks; validation will fail")
            if not self.dpo_pairs:
                # Expected: production preference export is disabled until an
                # explicit preference source exists (see split manifest).
                pipeline_logger.warning("graph_extraction produced 0 DPO pairs (preference export disabled by design)")
            pipeline_logger.stage_end(
                "graph_extraction",
                success=True,
                threads=len(self.threads),
                sft_dialogues=len(self.sft_dialogues),
                rag_chunks=len(self.rag_chunks),
                dpo_pairs=len(self.dpo_pairs),
            )
            # Memory: the extracted dialogues/chunks fully represent the
            # threads now. Releasing the component dict before export and
            # analytics avoids holding a second full-corpus view (the same
            # message objects are already referenced by cleaned_messages).
            threads_count = len(self.threads)
            self.threads = {}

        # Stage 6: Multi-Format Production Exporter
        with _stage_guard("export"), time_stage("export"):
            pipeline_logger.stage_start("export")
            # Parquet
            self.parquet_exporter.export_messages(self.cleaned_messages)
            self.parquet_exporter.export_sft_dialogues(self.sft_dialogues)
            self.parquet_exporter.export_rag_chunks(self.rag_chunks)

            # JSONL
            self.jsonl_exporter.export_sharegpt(self.sft_dialogues)
            self.jsonl_exporter.export_alpaca(self.sft_dialogues)
            self.jsonl_exporter.export_openai_chatml(self.sft_dialogues)
            self.rag_exporter.export_rag_jsonl(self.rag_chunks)
            self.dpo_exporter.export_dpo_pairs(self.dpo_pairs)

            # Export sample previews
            settings.SAMPLES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(settings.SAMPLES_OUTPUT_DIR / "sft_sample_preview.json", "w", encoding="utf-8") as f:
                sample_sft = [d.model_dump() for d in self.sft_dialogues[:15]]
                json.dump(sample_sft, f, ensure_ascii=False, indent=2)

            with open(settings.SAMPLES_OUTPUT_DIR / "rag_sample_preview.json", "w", encoding="utf-8") as f:
                sample_rag = [c.model_dump() for c in self.rag_chunks[:15]]
                json.dump(sample_rag, f, ensure_ascii=False, indent=2)

            with open(settings.SAMPLES_OUTPUT_DIR / "dpo_sample_preview.json", "w", encoding="utf-8") as f:
                json.dump(self.dpo_pairs[:15], f, ensure_ascii=False, indent=2)

            # Bind the privacy attestation to the artefacts it describes: the
            # release gate and the publisher must be able to prove that the
            # attestation belongs to THIS corpus (sha256 per artefact) and
            # not to some other build.
            bind_attestation(settings.REPORTS_DIR, settings.BASE_DIR, settings.PARQUET_OUTPUT_DIR)

            # Memory: derived artifacts are on disk and bound; analytics
            # below needs only cleaned_messages. Release the in-memory
            # SFT/RAG/DPO collections instead of carrying them through.
            sft_count = len(self.sft_dialogues)
            rag_count = len(self.rag_chunks)
            dpo_count = len(self.dpo_pairs)
            self.sft_dialogues = []
            self.rag_chunks = []
            self.dpo_pairs = []

            pipeline_logger.stage_end("export", success=True)

        # Stage 7: Analytics, Reports & Validation
        with _stage_guard("analytics_validation"), time_stage("analytics_validation"):
            pipeline_logger.stage_start("analytics_validation")
            analyzer = DeepChatAnalyzer(self.cleaned_messages, sample_limit_for_nlp=100000)
            self.analytics_report = analyzer.run_full_analysis()

            # Generate Reports
            settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            report_gen = ReportGenerator(cast(dict[str, Any], self.analytics_report))
            report_gen.export_json(settings.REPORTS_DIR / "analytics_summary.json")
            report_gen.export_markdown(settings.REPORTS_DIR / "DEEP_ANALYTICAL_REPORT.md")

            # Export Benchmark
            bench = BenchmarkRunner()
            bench.export_benchmark_file(settings.REPORTS_DIR / "domain_benchmark_100.json")

            # Validation Suite
            validator = DatasetValidator(settings.OUTPUT_DIR)
            self.validation_report = validator.validate_all()
            with open(settings.REPORTS_DIR / "validation_results.json", "w", encoding="utf-8") as f:
                json.dump(self.validation_report, f, ensure_ascii=False, indent=2)

            pipeline_logger.stage_end("analytics_validation", success=True)

        total_time = time.time() - start_time
        pipeline_logger.stage_end("pipeline_start", success=True, duration_seconds=round(total_time, 2))

        # Print Visual Terminal Summary
        report_gen.print_terminal_summary()

        # Save pipeline execution summary
        exec_summary = {
            "execution_time_seconds": round(total_time, 2),
            "run_id": run_id,
            "raw_messages_count": raw_messages_count,
            "cleaned_messages_count": len(self.cleaned_messages),
            "threads_count": threads_count,
            "sft_dialogues_count": sft_count,
            "rag_chunks_count": rag_count,
            "dpo_pairs_count": dpo_count,
            "pii_stats": pii_stats,
            "validation_passed": self.validation_report.get("overall_passed", False),
        }
        with open(settings.REPORTS_DIR / "pipeline_execution_stats.json", "w", encoding="utf-8") as f:
            json.dump(exec_summary, f, ensure_ascii=False, indent=2)

        return exec_summary
