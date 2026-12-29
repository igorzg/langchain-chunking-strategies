"""Shared helpers for the chunking strategy examples.

Everything a strategy example needs is exported here: the base class to
subclass, the seams it is built from, and the objects a run produces.

    from chunking_core import ChunkingStrategy
"""

from .config import Settings, SettingsParser
from .corpus import Corpus
from .embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from .evaluate import EvaluationCase, Evaluator, RetrievalMetrics
from .pipeline import RetrievalPipeline
from .report import ChunkReporter, ChunkStats
from .strategy import ChunkingStrategy
from .sweep import SweepResult, TuningSweep
from .vectorstore import QdrantStore, VectorStore

__all__ = [
    "ChunkingStrategy",
    "ChunkReporter",
    "ChunkStats",
    "Corpus",
    "EmbeddingProvider",
    "EvaluationCase",
    "Evaluator",
    "OllamaEmbeddingProvider",
    "QdrantStore",
    "RetrievalMetrics",
    "RetrievalPipeline",
    "Settings",
    "SettingsParser",
    "SweepResult",
    "TuningSweep",
    "VectorStore",
]