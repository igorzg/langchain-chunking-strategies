# Architecture

The repository is a uv workspace of nine packages: `chunking-core` (the shared
library), `benchmark` (the experiment layer), and one package per chunking
strategy (`01-fixed-character` … `08-late-chunking`).

## Layers

```
datasets/demo/          built-in dataset: documents/, queries.json, manifest.json, annotations/
datasets/mini/          minimal example dataset
runs/                   persisted experiment runs + RAG reports

packages/chunking-core/src/chunking_core/
  corpus.py           Corpus            — dataset-backed document loader (Corpus(dataset))
  parsers.py          DocumentParser / ParserRegistry — text and PDF parsing
  dataset.py          BenchmarkDataset, DatasetRegistry, BenchmarkProfile, PROFILES
  performance.py      EmbeddingCache, ParallelEmbedder, BatchWriter, IncrementalIndexer, LazyChunker
  annotation.py       AnnotationStore, RelevanceApplier, JudgeAgreement
  config.py           Settings/Parser   — CLI surface, validation
  strategy.py         ChunkingStrategy  — abstract base (template method)
  metadata.py         MetadataEnricher  — chunk ids, offsets, hash, provenance
  context_quality.py  ContextQualityScorer — lexical context-quality measures
  evaluate.py         Evaluator         — graded IR metrics per query (takes a BenchmarkDataset)
  bootstrap.py        Bootstrap/Interval — confidence intervals, paired diffs
  tokenize.py         TokenCounter      — embedding-model tokenizer
  embeddings.py       EmbeddingProvider / OllamaEmbeddingProvider
  vectorstore.py      VectorStore / QdrantStore (+ stats)
  pipeline.py         RetrievalPipeline — store + evaluator
  rerank.py           Reranker / LexicalReranker / RerankingRetriever
  hybrid.py           BM25Index / HybridRetriever — dense + sparse RRF fusion
  sweep.py            TuningSweep       — chunk size × overlap on dev split
  operational.py      Stopwatch, TimedRetriever, OperationalProfiler
  provenance.py       ExperimentRun, RunRecorder, RunStore, CompatibilityGuard
  chat.py             ChatModel / OllamaChat
  providers.py        ProviderRegistry, OpenAICompatibleChat, AnthropicChat, OpenAICompatibleEmbeddings
  rag_eval.py         RagEvaluator, generators, judges, LLMJudgeEvaluator
  checkpoint.py       RunCheckpoint     — resumable long runs
  logging.py          StructuredLogger  — event key=value lines

packages/benchmark/src/benchmark/
  main.py             BenchmarkRunner / BenchmarkCli   (all 8 strategies, CIs)
  compare.py          CompareCli                        (diff two saved runs)
  report.py           ReportBuilder                     (Reports D and E)
  validate.py         ValidateCli                       (LLM judge vs human labels)
  throughput.py       ThroughputCli                     (embedding throughput by worker count)
  ablation.py         AblationRunner                    (controlled ablations)
  rag.py              RagBenchmarkRunner                (end-to-end RAG eval)
```

## Seams

Every strategy subclasses `ChunkingStrategy` and implements `split()`. The base
class owns the flow (`run()`): load corpus → split → enrich metadata → print →
index → retrieve → score → report. Two hooks cover strategies that differ:
`configure(parser)` adds CLI options; overriding `run()` replaces the flow.

`benchmark_retriever(k)` is the seam the benchmark uses: the default indexes the
chunks into Qdrant and returns a similarity retriever; 07 returns a
`ParentDocumentRetriever`; 08 returns an in-memory `_LateRetriever` over
precomputed late vectors. `cleanup_benchmark()` drops the store.

Other swap points: `EmbeddingProvider`, `VectorStore`, `AnswerGenerator`,
`AnswerJudge`, `Reranker`, `ChatModel`. Each has a default implementation.

## Data model

- `EvaluationCase` — query, graded `RelevantPassage`s (with ids), kind,
  difficulty, category, split, expected answer, source document ids.
- `RetrievalMetrics` — nine retrieval metrics plus five context-quality
  metrics, per-query `details` used for bootstrap and breakdowns.
- `OperationalMetrics` — chunks, token sizes, index seconds/throughput, query
  latency mean/p50/p95, peak RSS, storage points/bytes.
- `ExperimentRun` — run id, timestamps, dataset fingerprint, environment,
  config, results, duration, warnings.
- `RagReport` / `LLMJudgeReport` — lexical answer metrics / LLM-as-judge 0-5
  verdicts on the same answers.

## What is deliberately simple

- The context-quality and answer metrics are lexical and deterministic, not
  embedding-based: reproducible without a model, explicit about being a lower
  bound.
- `storage_vector_bytes` is points × dimension × 4, an estimate not a disk
  measurement; `peak_rss_mb` is a process high-water mark.
- The LLM judge is a secondary signal; no human labels exist here to validate it.
