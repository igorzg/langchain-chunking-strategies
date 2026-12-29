# Architecture

The repository is a uv workspace of ten packages: `chunking-core` (the shared
library), `benchmark` (the experiment layer), and one package per chunking
strategy (`01-fixed-character` … `08-late-chunking`).

## Layers

```
datasets/demo/          built-in dataset (YAML config): documents/, queries.yaml, manifest.yaml, annotations/
datasets/mini/          minimal example dataset
datasets/formats/       one document per format: csv, yaml, xml, docx, rst, toml
runs/                   persisted experiment runs + RAG reports

packages/chunking-core/src/chunking_core/
  corpus.py           Corpus            — dataset-backed document loader (Corpus(dataset))
  parsers.py          DocumentParser / ParserRegistry — text, PDF, DOCX, CSV/TSV parsing
  configfile.py       ConfigFile — YAML dataset config read/write (JSON fallback)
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

## End-to-end pipeline

```
documents/ in a dataset
  -> ParserRegistry.parse()            text / pdf (pypdf) / docx (zip+xml) / csv rows
  -> Corpus.load(kinds)                LangChain Document(source, kind, parser)
  -> ChunkingStrategy.split()          splitting algorithm (strategies 01-06, 08)
  -> MetadataEnricher.enrich()         ids, offsets, hashes, strategy/config, hierarchy
  -> EmbeddingProvider.embeddings()    provider (ollama default or OpenAI-compatible)
  -> VectorStore.add() / benchmark_retriever()
       - QdrantStore                  dense vectors; late chunking uses in-memory cosine
       - ParentDocumentRetriever (07) child chunks -> parent expansion
  -> Retriever.invoke(question)        top-k retrieval (+ optional LexicalReranker / BM25 RRF)
  -> Evaluator.score_at()              chunk-level IR metrics + context quality
  -> context assembly -> RagEvaluator.generate() (extractive or chat model)
       -> DeterministicAnswerJudge or LLMJudgeEvaluator
  -> report / provenance record        runs/<run_id>.json + .csv / RAG JSON + CSV
```

Three axes are deliberately distinct and must not be conflated in comparisons:

- **Chunking algorithms** (01–06): change how a document is split into chunks.
- **Retrieval architectures** (07 parent-document retrieval, reranking, BM25+RRF hybrid):
  change what is retrieved or expanded after splitting; they are not merely splitters.
- **Embedding architectures** (08 late chunking, embedding-model ablations): change how
  vectors are computed over a document (token-span pooling, different model); late
  chunking additionally uses a separate in-memory index and all-MiniLM-L6-v2, so it is
  not directly comparable to the Ollama/nomic Qdrant rows without qualification.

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
- `RetrievalMetrics` — eight retrieval metrics (`hit_rate`, `recall`, `precision`,
  `mrr`, `ndcg`, `map`, `mean_rank`, `retrieved_tokens`) plus six context-quality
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

## Repository layout

```
pyproject.toml            uv workspace root (not a package)
docker-compose.yml        Qdrant + Ollama for the end-to-end modes
datasets/demo/            the built-in demo dataset:
  manifest.yaml             name, version, license, purpose, provenance, kinds
  documents/                the demo corpus, one file per format
  queries.yaml              134 queries, train/dev/test splits
  annotations/              human labels template
datasets/mini/            minimal example dataset (1 document, 3 queries)
datasets/formats/         one document per format: csv, yaml, xml, docx, rst, toml
runs/                     persisted benchmark runs (json + csv) + RAG reports
docs/                     ARCHITECTURE, METHODOLOGY, OPERATIONS, RESULTS, RAG_EVAL, TESTING, CONSTRAINTS, DEPLOYMENT, FINDINGS

packages/
  chunking-core/          the shared library every strategy depends on
    src/chunking_core/    (see the Layers list below)
  benchmark/              the common benchmark across all eight strategies
    src/benchmark/main.py       BenchmarkRunner, BenchmarkCli
    src/benchmark/compare.py    CompareCli — diff two saved runs
    src/benchmark/report.py     ReportBuilder — robustness + overall comparison (Reports D/E)
    src/benchmark/ablation.py   AblationRunner — controlled ablations
    src/benchmark/rag.py        RagBenchmarkRunner/RagBenchmarkCli — end-to-end RAG eval
  <n>-<name>/             one package per strategy
    src/strategy_<n>_<name>/
      strategy.py           the ChunkingStrategy subclass
```

Everything lives under `packages/`, so the workspace has a single member directory:

```toml
[tool.uv.workspace]
members = ["packages/*"]
```

`packages/chunking-core` is a workspace member the examples depend on, so the corpus
loader, the Qdrant connection and the scoring code exist once.

Each example is one class:

| Example | Technique |
|---|---|
| `01-fixed-character` | `CharacterTextSplitter` |
| `02-recursive` | `RecursiveCharacterTextSplitter` — the recommended default |
| `03-structured` | `from_language(MARKDOWN/PYTHON/HTML)` + `RecursiveJsonSplitter` |
| `04-token-based` | `from_tiktoken_encoder`, `cl100k_base` |
| `05-structure-aware` | `MarkdownHeaderTextSplitter` + `HTMLHeaderTextSplitter` |
| `06-semantic` | `SemanticChunker` (`langchain-experimental`) |
| `07-parent-document` | `ParentDocumentRetriever` (`langchain-classic`) |
| `08-late-chunking` | token-span pooling from a whole-document embedding |

## Classes

Everything is class-based. The core exposes its seams as abstract types, and each
example is a subclass that only says how it chunks:

| Class | Role |
|---|---|
| `ChunkingStrategy` | abstract base: owns corpus loading, reporting, indexing and scoring; subclasses implement `split()` |
| `Corpus` | dataset-backed document loader: `Corpus(dataset).load(kinds)` |
| `ConfigFile` | reads/writes dataset config as YAML (JSON accepted): `read`, `write`, `resolve` |
| `EmbeddingProvider` / `OllamaEmbeddingProvider` | the embedding seam |
| `VectorStore` / `QdrantStore` | the storage seam: `add`, `retriever`, `drop` |
| `RetrievalPipeline` | wires a store to the evaluator |
| `Evaluator` | loads cases and returns `RetrievalMetrics` (eight retrieval + six context metrics) |
| `MetadataEnricher` | stamps stable IDs, offsets, content hash, token count and provenance onto chunks |
| `ExperimentRun` / `RunRecorder` / `RunStore` | provenance record, writing and loading of benchmark runs |
| `CompatibilityGuard` | refuses comparison of runs that measured different things |
| `OperationalProfiler` / `OperationalMetrics` | indexing time, throughput, query latency, memory and storage |
| `Stopwatch` / `TimedRetriever` | timing primitive and per-query latency recorder |
| `RagEvaluator` / `RagReport` | end-to-end answer evaluation: retrieve → generate → judge |
| `DeterministicAnswerGenerator` / `DeterministicAnswerJudge` | offline extractive generator and lexical judge |
| `ChatAnswerGenerator` (`OllamaAnswerGenerator` alias) | grounded generative answerer for any chat model |
| `OllamaChat` / `OpenAICompatibleChat` / `AnthropicChat` | chat clients: native Ollama, OpenAI-compatible APIs, Anthropic `/v1/messages` |
| `ProviderRegistry` | provider names → endpoint, env vars and default models; builds chat/embedding clients |
| `LLMJudgeEvaluator` / `LLMJudgeReport` | aggregates LLM-as-judge 0–5 verdicts (not ground truth) |
| `LLMAnswerJudge` / `LLMJudgePrompt` | the judge prompt and parse seam |
| `Bootstrap` / `Interval` | confidence intervals and paired comparisons |
| `ContextQualityScorer` | lexical context quality: relevance, redundancy, diversity, token efficiency, completeness |
| `Reranker` / `LexicalReranker` / `RerankingRetriever` | reranking seam for the rerank ablation |
| `RunCheckpoint` | resumable checkpoint for long runs |
| `StructuredLogger` | `event key=value` log lines |
| `TokenCounter` | token counts from the embedding model's own tokenizer |
| `ChunkReporter` / `ChunkStats` | statistics and console output |
| `Settings` / `SettingsParser` | command line parsing into one options object |
| `TuningSweep` / `SweepResult` | the size-and-overlap loop |

A subclass declares its defaults as class attributes and overrides `split()`:

```python
class RecursiveStrategy(ChunkingStrategy):
    name = "strategy-02-recursive"
    title = "02 Recursive (recommended default)"
    default_chunk_size = 800
    default_overlap = 120

    def split(self, documents):
        return RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.SEPARATORS,
            keep_separator="end",
        ).split_documents(documents)
```

Console scripts point at `StrategyClass.main`, so there is no per-example entry
point function. Strategies that need their own options override `configure()` to
add arguments; the values arrive in `settings.extras`. Strategies whose flow
differs from chunk-then-index override `run()` — that is how 07 (parent document)
and 08 (late chunking) work.
