"""Shared helpers for the chunking strategy examples.

Everything a strategy example needs is exported here: the base class to
subclass, the seams it is built from, and the objects a run produces.

    from chunking_core import ChunkingStrategy
"""

from .annotation import (
    Agreement,
    AnnotationStore,
    JudgeAgreement,
    LabelDrafts,
    RelevanceApplier,
    llm_verdicts_from_report,
)
from .bootstrap import Bootstrap, Interval
from .chat import ChatModel, OllamaChat, ollama_model_digest
from .checkpoint import RunCheckpoint
from .config import Settings, SettingsParser
from .context_quality import ContextQuality, ContextQualityScorer
from .corpus import Corpus
from .dataset import (
    PROFILES,
    BenchmarkDataset,
    BenchmarkProfile,
    DatasetMetadata,
    DatasetRegistry,
    DatasetValidation,
    scope_lines,
)
from .embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from .evaluate import EvaluationCase, Evaluator, RelevantPassage, RetrievalMetrics
from .hybrid import BM25Index, HybridRetriever
from .logging import StructuredLogger, get_logger
from .metadata import MetadataEnricher
from .operational import (
    OperationalMetrics,
    OperationalProfiler,
    Stopwatch,
    TimedRetriever,
)
from .pipeline import RetrievalPipeline
from .configfile import ConfigFile
from .parsers import (
    CsvFileParser,
    DocumentParser,
    DocxFileParser,
    ParserRegistry,
    PdfFileParser,
    TextFileParser,
)
from .performance import (
    BatchWriter,
    EmbeddingCache,
    IncrementalIndexer,
    LazyChunker,
    ParallelEmbedder,
)
from .providers import (
    AnthropicChat,
    OpenAICompatibleChat,
    OpenAICompatibleEmbeddings,
    OpenAICompatibleEmbeddingProvider,
    ProviderRegistry,
    ProviderSpec,
)
from .provenance import (
    CompatibilityGuard,
    DatasetInfo,
    EnvironmentInfo,
    ExperimentConfig,
    ExperimentRun,
    RunRecorder,
    RunStore,
    StrategyResult,
)
from .rag_eval import (
    AnswerGenerator,
    AnswerJudge,
    AnswerMetrics,
    ContextChunk,
    DeterministicAnswerGenerator,
    DeterministicAnswerJudge,
    GeneratedAnswer,
    LLMAnswerJudge,
    LLMJudgeEvaluator,
    LLMJudgePrompt,
    LLMJudgeReport,
    LLMVerdict,
    ChatAnswerGenerator,
    OllamaAnswerGenerator,
    RagEvaluator,
    RagReport,
)
from .report import ChunkReporter, ChunkStats
from .rerank import LexicalReranker, Reranker, RerankingRetriever
from .strategy import ChunkingStrategy
from .sweep import SweepResult, TuningSweep
from .tokenize import TokenCounter
from .vectorstore import QdrantStore, VectorStore

__all__ = [
    "AnswerGenerator",
    "AnswerJudge",
    "AnswerMetrics",
    "BM25Index",
    "HybridRetriever",
    "BatchWriter",
    "EmbeddingCache",
    "IncrementalIndexer",
    "LazyChunker",
    "ParallelEmbedder",
    "Agreement",
    "AnnotationStore",
    "JudgeAgreement",
    "LabelDrafts",
    "RelevanceApplier",
    "llm_verdicts_from_report",
    "Bootstrap",
    "ChatModel",
    "ChunkingStrategy",
    "ChunkReporter",
    "ChunkStats",
    "CompatibilityGuard",
    "ContextQuality",
    "ContextQualityScorer",
    "ContextChunk",
    "Corpus",
    "scope_lines",
    "DatasetValidation",
    "DatasetRegistry",
    "DatasetMetadata",
    "BenchmarkProfile",
    "BenchmarkDataset",
    "PROFILES",
    "TextFileParser",
    "ConfigFile",
    "CsvFileParser",
    "DocxFileParser",
    "PdfFileParser",
    "ParserRegistry",
    "DocumentParser",
    "DatasetInfo",
    "DeterministicAnswerGenerator",
    "DeterministicAnswerJudge",
    "EmbeddingProvider",
    "EnvironmentInfo",
    "EvaluationCase",
    "Evaluator",
    "ExperimentConfig",
    "ExperimentRun",
    "GeneratedAnswer",
    "Interval",
    "LLMAnswerJudge",
    "LLMJudgeEvaluator",
    "LLMJudgePrompt",
    "LLMJudgeReport",
    "LLMVerdict",
    "MetadataEnricher",
    "ChatAnswerGenerator",
    "OllamaAnswerGenerator",
    "AnthropicChat",
    "OpenAICompatibleChat",
    "OpenAICompatibleEmbeddings",
    "OpenAICompatibleEmbeddingProvider",
    "ProviderRegistry",
    "ProviderSpec",
    "OllamaChat",
    "ollama_model_digest",
    "OllamaEmbeddingProvider",
    "OperationalMetrics",
    "OperationalProfiler",
    "QdrantStore",
    "RagEvaluator",
    "RagReport",
    "RelevantPassage",
    "RetrievalMetrics",
    "RetrievalPipeline",
    "LexicalReranker",
    "Reranker",
    "RerankingRetriever",
    "RunRecorder",
    "RunCheckpoint",
    "StructuredLogger",
    "get_logger",
    "RunStore",
    "Settings",
    "SettingsParser",
    "Stopwatch",
    "StrategyResult",
    "SweepResult",
    "TimedRetriever",
    "TokenCounter",
    "TuningSweep",
    "VectorStore",
]