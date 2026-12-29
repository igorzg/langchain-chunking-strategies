"""Shared helpers for the chunking strategy examples.

Everything a strategy example needs is exported here: the base class to
subclass, the seams it is built from, and the objects a run produces.

    from chunking_core import ChunkingStrategy
"""

from .bootstrap import Bootstrap, Interval
from .config import Settings, SettingsParser
from .corpus import Corpus
from .embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from .evaluate import EvaluationCase, Evaluator, RetrievalMetrics
from .pipeline import RetrievalPipeline
from .report import ChunkReporter, ChunkStats
from .strategy import ChunkingStrategy
from .sweep import SweepResult, TuningSweep
from .tokenize import TokenCounter
from .vectorstore import QdrantStore, VectorStore

__all__ = [
    "Bootstrap",
    "ChunkingStrategy",
    "ChunkReporter",
    "ChunkStats",
    "Corpus",
    "EmbeddingProvider",
    "EvaluationCase",
    "Evaluator",
    "Interval",
    "OllamaEmbeddingProvider",
    "QdrantStore",
    "RetrievalMetrics",
    "RetrievalPipeline",
    "Settings",
    "SettingsParser",
    "SweepResult",
    "TokenCounter",
    "TuningSweep",
    "VectorStore",
]