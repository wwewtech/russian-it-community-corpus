"""
RAG Knowledge Base JSONL and Vector-ready chunk exporter.

The writer streams: every chunk is serialised and written one line at a time,
so the peak memory does not grow with the corpus. The exporter therefore
accepts any ``Iterable`` of chunks (a generator included) and not only a
materialised list.
"""

import json
import logging
from collections.abc import Iterable, Sized
from pathlib import Path

from ricc.exporter.jsonl_exporter import atomic_jsonl_writer
from ricc.ingestion.schema import RAGChunk

logger = logging.getLogger(__name__)


class RAGExporter:
    """
    Exports structured RAG chunks for vector databases (Qdrant, Chroma, Pinecone, pgvector).
    """

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_rag_jsonl(self, chunks: Iterable[RAGChunk], file_name: str = "rag_chunks_kb.jsonl") -> Path:
        """Export RAG chunks to JSONL."""
        out_path = self.output_dir / file_name
        count = str(len(chunks)) if isinstance(chunks, Sized) else "all"
        logger.info(f"Exporting {count} RAG chunks to JSONL at {out_path}...")

        with atomic_jsonl_writer(out_path) as f:
            for c in chunks:
                f.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")

        logger.info(f"Saved RAG chunks JSONL at {out_path}")
        return out_path
