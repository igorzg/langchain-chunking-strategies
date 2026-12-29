# LangChain chunking strategies — runnable monorepo

MIT licensed. See [LICENSE](LICENSE).

Every chunking strategy from *LangChain Chunking Strategies: A Practical Guide*, as a
separate package in a [uv](https://docs.astral.sh/uv/) workspace, plus an end-to-end
retrieval pipeline backed by **Qdrant** and **Ollama** so the strategies can be compared
on real numbers instead of opinions.

Each example has two modes:

- **`--mode chunk`** (default) — split the corpus and report chunk statistics. Needs
  nothing running.
- **`--mode index` / `retrieve` / `all`** — additionally embed, index into Qdrant, run
  the evaluation queries and report retrieval and context-quality metrics. Needs the
  compose services.

## Contents

- [Layout](#layout)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Setup](#setup)
- [Running an example](#running-an-example)
- [Datasets and profiles](#datasets-and-profiles)
- [Scoring](#scoring)
- [Common benchmark](#common-benchmark)
- [Run provenance and comparing runs](#run-provenance-and-comparing-runs)
- [Operational metrics](#operational-metrics)
- [End-to-end RAG evaluation](#end-to-end-rag-evaluation)
  - [LLM-as-judge with a real model](#llm-as-judge-with-a-real-model)
- [Reports D and E](#reports-d-and-e)
- [Ablations](#ablations)
- [Performance helpers](#performance-helpers)
- [Benchmark checkpoints](#benchmark-checkpoints)
- [Human labels and judge validation](#human-labels-and-judge-validation)
- [Unit tests](#unit-tests)
- [Measured on this corpus](#measured-on-this-corpus)
- [Tuning by measuring](#tuning-by-measuring)
- [Notes and constraints](#notes-and-constraints)

## Layout

```
pyproject.toml            uv workspace root (not a package)
docker-compose.yml        Qdrant + Ollama for the end-to-end modes
datasets/demo/            the built-in demo dataset:
  manifest.json             name, version, license, purpose, provenance, kinds
  documents/                the demo corpus, one file per format
  queries.json              134 queries, train/dev/test splits
  annotations/              human labels template
datasets/mini/            minimal example dataset (1 document, 3 queries)
runs/                     persisted benchmark runs (json + csv) + RAG reports
docs/                     ARCHITECTURE, METHODOLOGY, MIGRATION, DEPLOYMENT

packages/
  chunking-core/          the shared library every strategy depends on
    src/chunking_core/
      config.py               Settings, SettingsParser
      corpus.py               Corpus
      embeddings.py           EmbeddingProvider, OllamaEmbeddingProvider
      vectorstore.py          VectorStore, QdrantStore
      evaluate.py             Evaluator, EvaluationCase, RelevantPassage, RetrievalMetrics
      context_quality.py      ContextQualityScorer — redundancy, diversity, efficiency
      parsers.py              DocumentParser, TextFileParser, PdfFileParser, ParserRegistry
      dataset.py              BenchmarkDataset, DatasetRegistry, BenchmarkProfile, PROFILES, scope_lines
      performance.py          EmbeddingCache, ParallelEmbedder, BatchWriter, IncrementalIndexer, LazyChunker
      annotation.py           AnnotationStore, RelevanceApplier, JudgeAgreement
      hybrid.py               BM25Index, HybridRetriever — dense + sparse RRF fusion
      bootstrap.py            Bootstrap, Interval — confidence intervals
      chat.py                 ChatModel, OllamaChat — chat completion seam
      providers.py            ProviderRegistry, OpenAICompatibleChat, AnthropicChat, OpenAICompatibleEmbeddings
      checkpoint.py           RunCheckpoint — resume long runs
      logging.py              StructuredLogger — event key=value lines
      metadata.py             MetadataEnricher — chunk IDs, offsets, hashes
      operational.py          Stopwatch, TimedRetriever, OperationalProfiler, OperationalMetrics
      provenance.py           ExperimentRun, RunRecorder, RunStore, CompatibilityGuard
      rag_eval.py             RagEvaluator, OllamaAnswerGenerator, LLMJudgeEvaluator, LLMJudgePrompt
      rerank.py               Reranker, LexicalReranker, RerankingRetriever
      tokenize.py             TokenCounter — embedding-model tokenizer
      report.py               ChunkReporter, ChunkStats
      pipeline.py             RetrievalPipeline
      strategy.py             ChunkingStrategy — the base every strategy subclasses
      sweep.py                TuningSweep, SweepResult, SweepCli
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

## Architecture

Everything is class-based. The core exposes its seams as abstract types, and each
example is a subclass that only says how it chunks:

| Class | Role |
|---|---|
| `ChunkingStrategy` | abstract base: owns corpus loading, reporting, indexing and scoring; subclasses implement `split()` |
| `Corpus` | resolves `datasets/demo/documents` and loads documents, filtered by kind |
| `EmbeddingProvider` / `OllamaEmbeddingProvider` | the embedding seam |
| `VectorStore` / `QdrantStore` | the storage seam: `add`, `retriever`, `drop` |
| `RetrievalPipeline` | wires a store to the evaluator |
| `Evaluator` | loads cases and returns `RetrievalMetrics` (eight metrics) |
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
| `RunCheckpoint` | resumable checkpoint for long RAG runs |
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

## Documentation

Every class and method carries a pydoc docstring, including `Args:`, `Returns:`
and `Raises:` sections, so the API is browsable without leaving the terminal:

```bash
uv run python -m pydoc chunking_core.strategy     # one module
uv run python -m pydoc -k chunking                # keyword search across modules
uv run python -m pydoc -p 8080                    # browse in a browser
```

`-k` scans every installed module, so it prints deprecation warnings from
`langchain_experimental` and `torch` before the results. They are harmless — pipe
through `2>/dev/null` to hide them. A single module renders in well under a
second.

The docstrings deliberately record the non-obvious constraints rather than
restating the signature — for example that `QdrantStore.__init__` performs
network I/O, why `Evaluator.normalize` collapses whitespace before matching, or
that `RetrievalPipeline.score` returns `None` when no cases match the selected
kinds.

Longer documents live in [`docs/`](docs/):

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — layers, seams, data model
- [METHODOLOGY.md](docs/METHODOLOGY.md) — dataset, metrics, statistics, comparability
- [MIGRATION.md](docs/MIGRATION.md) — workspace layout, dataset v1→v2.1, API changes
- [FINDINGS.md](docs/FINDINGS.md) — Phase-1 audit: the issue, evidence, severity and status
- [DEPLOYMENT.md](docs/DEPLOYMENT.md) — configuration, reliability, scaling

## Setup

Requires `uv`, Docker and `make`.

The fastest path is one command:

```bash
make test
```

That installs dependencies, starts Qdrant and Ollama, waits for both to answer, fetches
`nomic-embed-text` if it is missing, runs all eight strategies end to end, and prints a
summary table. Per-strategy output is kept in `.test-output/` so a failure can be
inspected; the command exits non-zero if any strategy failed.

Other targets:

| Target | What it does |
|---|---|
| `make setup` | install deps, start services, fetch the model — without running anything |
| `make test` | everything above, then run all strategies and summarise |
| `make benchmark` | run **all eight** strategies on identical questions (held-out test split), saving a versioned run record |
| `make compare` | diff the two most recent saved runs (refuses incompatible ones) |
| `make rag-eval` | end-to-end RAG evaluation: extractive answers, lexical answer metrics |
| `make rag-eval-llm` | end-to-end RAG evaluation with `qwen2.5:3b` as generator and LLM-as-judge |
| `make report` | Reports D and E (robustness breakdown, overall comparison, Pareto) for the latest run |
| `make ablation` | controlled ablations: chunk size, overlap, rerank, parent, late vs standard |
| `make coverage` | unit tests with a coverage report (fails under 80%) |
| `make chunk` | run all strategies in chunk-only mode. **No Docker needed.** |
| `make datasets` | list and validate the datasets |
| `make sweep` | the chunk-size / overlap tuning sweep (dev split) |
| `make late` | the late-chunking example only |
| `make down` | stop the services, keep their data |
| `make clean` | stop the services and wipe their volumes and test output |

Doing it by hand instead:

```bash
uv sync --all-packages
docker compose up -d
docker compose --profile setup run --rm ollama-pull   # fetches nomic-embed-text (~274 MB)
uv run strategy-02-recursive --mode all
```

`uv sync --all-packages` matters: a plain `uv sync` at the workspace root installs only
the root project, which has no dependencies of its own.

Configuration is environment-only. `.env.example` lists every provider, model and
embedding variable with its default and resolution order; `uv run` does not auto-load a
`.env`, so pass it explicitly: `UV_ENV_FILE=.env uv run <command>` (or export the
variables in your shell).

## Running an example

```bash
uv run strategy-02-recursive                      # chunk only, no services needed
uv run strategy-02-recursive --mode all           # index, retrieve and score
uv run strategy-02-recursive --chunk-size 500 --overlap 50
uv run strategy-04-token --chunk-size 128         # size is in TOKENS for this example
uv run strategy-05-structure-aware --kinds markdown
uv run strategy-06-semantic --threshold 90
uv run strategy-07-parent-document --parent-chunk-size 3000
```

Every example accepts `--kinds` to pick corpus documents (`markdown python html json
prose longform pdf guide`), `--dataset` to pick a benchmark dataset (name or path;
default demo), `--collection` to choose a Qdrant collection, `--k` for how many chunks
to retrieve, `--split train|dev|test` to score one evaluation split, and `--no-reset`
to reuse an existing collection.

## Datasets and profiles

The dataset is a first-class, switchable object (`chunking_core.dataset.BenchmarkDataset`):
documents, queries, optional relevance labels and a manifest. The same engine, metrics,
ablations and reports run on any dataset directory with **no code changes**.

```bash
uv run chunking-datasets --validate                 # demo + every datasets/<name>/
uv run chunking-benchmark --dataset mini --profile demo
CHUNKING_DATASET=mini uv run strategy-02-recursive --mode index
```

- **One layout for every dataset** — `datasets/<name>/` with `manifest.json` (name,
  version, license, purpose, provenance, `kinds`), `documents/`, `queries.json`,
  optional `relevance.json`. The built-in `datasets/demo/` (8 documents, 134 queries,
  MIT, purpose `demo`) is the default and the reference implementation;
  `datasets/mini/` is a minimal example (1 document, 3 queries) that runs through the
  same benchmark. See [`datasets/README.md`](datasets/README.md).
- **`BenchmarkDataset` API** — `load_documents()`, `load_queries(split)`,
  `load_relevance()`, `validate()`, `metadata()`. `Corpus(dataset)` and
  `Evaluator(dataset=dataset)` are the only loaders; `DatasetRegistry` lists and opens
  datasets. There is no second corpus/eval path.
- **Validation** — errors block (missing files, duplicate query ids/questions/passage
  ids, a passage found in no document); warnings do not (no expected answer, unknown
  kind, missing manifest). `chunking-datasets --validate` runs it.
- **Profiles** — what a run may claim: `demo` (illustrative, generalization not
  established), `development` (tuning, `dev` split), `research` (comparative, repeats
  default 3). Every run prints a scope header naming the dataset, version, query count,
  profile and claim; runs record `profile` and dataset `name`/`purpose`, and
  `chunking-report` repeats the scope line.

## Scoring

`datasets/demo/queries.json` is a **versioned** dataset (v2.5.0; `schema`/`version`/
`provenance`) of 134 queries, each carrying graded relevant passages plus provenance:
`query_id`, `difficulty`, `category`, `document_type`, `expected_answer`,
`answer_sources`, `source_document_ids`, `relevant_passage_ids` (passages have stable
ids) and a `train` (14) / `dev` (45) / `test` (75) split. Corpus kinds include `pdf`
(`platform_faq.pdf`, parsed with pypdf) and `guide` — the real-world
`retrieval_guide.pdf` (the 18-page chunking guide, 17.7k chars). Query categories cover
`factual`, `multi-hop`, `tabular`, `negation`, `coreference`, `distributed`,
`ambiguous`, `code`, `long-document`, `hierarchical` and `across-documents`. Tune on `dev`, report on
`test`, keep `train` for exemplars. A retrieved chunk is relevant to a passage when it
contains it verbatim (whitespace-normalised); the passage's *grade* feeds graded NDCG.
Grades are seeded (primary = 3, supporting = 2) and are **not yet human judgments** —
see the dataset provenance note before quoting graded NDCG as a result.

Each example reports the standard IR metric set at depth `k` (default 5):

- **Hit@K** — share of queries with any relevant chunk in the top `k`.
- **Recall@K** — share of a query's graded passages found (passage-level).
- **Precision@K** — share of the `k` chunks that are relevant (chunk-level).
- **MRR@K** — mean reciprocal rank of the first relevant chunk.
- **NDCG@K** — graded, discounting passages by discovery position against the ideal ranking.
- **MAP@K** — binary chunk-level mean average precision.
- **Mean Rank** — average first-relevant rank (miss = `k+1`).
- **Retrieved tokens** — average token budget returned per query.

Context-quality metrics (lexical, per query, in `context_quality.py`):

- **context relevance** — share of the question's content tokens found in the context.
- **context redundancy** — mean pairwise Jaccard between retrieved chunk token sets.
- **context diversity** — `1 - context_redundancy`.
- **token efficiency** — share of retrieved tokens in chunks containing gold evidence.
- **duplicate context ratio** — share of chunks that near-duplicate an earlier chunk.
- **context completeness (coverage)** — share of the expected answer's content tokens
  present in the retrieved context (falls back to gold-evidence tokens when no expected
  answer); reported as "context coverage".

Token counts use the embedding model's own tokenizer (`nomic-embed-text` via
`tokenizers`), not `cl100k_base`, which undercounts a BERT model.

Each example only scores the queries whose `kind` matches the documents it loaded, so
the query count differs between examples. That is deliberate for the format-specific
examples, but it makes the headline table incomparable — which is why `make benchmark`
exists.

## Common benchmark

The per-example scores answer "does this strategy work on its own formats", not "which
strategy is best". `chunking-benchmark` closes that gap by running **all eight strategies**
on an identical set of documents, questions, retrieval depth and (for the Qdrant-backed
ones) embedding model, scoring the held-out `test` split:

```bash
make benchmark
# or
uv run chunking-benchmark --split test --ks 1 3 5 10 20
```

`--ks` sets the retrieval depths. When more than one is given, a headline table shows
hit/MRR/NDCG/MAP at each depth (a single retrieval pass, truncated per `k`). The detailed
per-strategy table and pairwise comparisons use the first `k` in the list.

`--repeats N` runs the whole benchmark N times (fresh index each pass) and prints a
run-to-run variance table (mean ± std) for the primary `k`; each repeat is saved as its
own run record with a `-r0`, `-r1`, … suffix. Deterministic metrics repeat exactly
(std 0) — the variance shows up in timings and stochastic LLM components, which is the
honest reason to use it.

The common corpus is `markdown` and `html` — the only kinds every strategy can process,
since the format-specific splitters require them while the generic ones handle anything.
Three rows carry caveats, printed next to their names: parent-document returns parent
chunks (matched children deduplicate onto one parent), late chunking retrieves in-memory
over late vectors using a local transformer rather than Ollama, and the two
format-specific strategies are fully comparable only on this Markdown+HTML corpus.

Every metric is reported with a **95% bootstrap confidence interval**, and each strategy
is compared pairwise against the recursive default, with a difference marked significant
only when its paired interval excludes zero. Use `--split all` to score both splits when
you want more signal than the small held-out set provides.

The honest headline on this corpus: **at k=1 the strategies separate** (semantic 100%
hit, the rest 82–91%), and **by k=5 they all tie at 100%** while the discriminator
becomes the **retrieved-token budget** — structure-aware spends ~346 tokens per query
against ~842 for the recursive default. That is the number to optimise, not hit rate.

Parent-document, structure-aware, structured and late chunking are no longer excluded;
their caveats are stated above instead of hidden.

## Run provenance and comparing runs

Every benchmark run is persisted with full provenance under `runs/`:

```
runs/<run_id>.json   full record: dataset fingerprint, env, config, raw per-query results
runs/<run_id>.csv    one row per strategy and depth, for spreadsheets
```

A run record (`ExperimentRun`) contains:

- **dataset** — version, SHA-256 and query count, so an edited dataset is detected
- **environment** — Python, platform and tracked package versions
- **config** — kinds, split, `ks`, seed, resamples, embedding model and endpoints
- **results** — per strategy: the aggregate metrics, the raw per-query details, and the
  **operational metrics** (see below)

The `run_id` is a UTC timestamp plus a hash of the dataset fingerprint and the config,
so two runs under identical conditions share the same suffix — a quick reproducibility
signal (`--no-save` skips persistence, `--runs-dir` changes the location).

```bash
make compare                  # equal to: uv run chunking-compare
uv run chunking-compare --list
uv run chunking-compare <base-run-id> <target-run-id>
```

`chunking-compare` diffs two runs per strategy and per common depth, including an
`(operational)` block when both runs carry operational metrics. It **refuses** to
compare runs that measured different things — different dataset version/content, corpus
kinds or split — and names the incompatibility rather than silently mixing results.
`--force` overrides with a warning.

## Operational metrics

Quality is only half the picture; the benchmark also measures cost per strategy.
`OperationalProfiler` (`chunking_core/operational.py`) records, for each strategy:

| Metric | Meaning |
|---|---|
| `chunks` | units the strategy produced (parents for 07) |
| `tokens_total` / `tokens_avg` / `tokens_median` / `tokens_p95` / `tokens_max` | chunk size in the embedding-model tokenizer |
| `index_seconds` | wall time for the chunk + embed + index step |
| `index_chunks_per_s`, `index_tokens_per_s` | indexing throughput |
| `query_latency_mean_ms`, `query_latency_p50_ms`, `query_latency_p95_ms` | per-`invoke` retrieval latency |
| `queries_timed` | how many queries were timed |
| `peak_rss_mb` | process peak RSS — a **ceiling**, not a per-strategy delta |
| `storage_points`, `storage_vector_bytes` | Qdrant points and an estimate of vector bytes (points × dimension × 4) |

They print as an "Operational profile" table after the confidence-interval table, are
stored on each strategy in the run record (`results[].operational`), and appear in the
CSV as extra columns.

Measured on the sample corpus (one run — timings are wall-clock and load-dependent):

| Strategy | Chunks | tok_avg | index_s | chunks/s | q_mean_ms | q_p95_ms | rss_mb | points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 4 | 201.8 | 1.60 | 2.5 | 91.3 | 146.3 | 155 | 4 |
| 02 Recursive (default) | 5 | 168.4 | 1.33 | 3.8 | 87.8 | 121.0 | 162 | 5 |
| 03 Structured | 7 | 113.0 | 1.92 | 3.6 | 58.6 | 122.7 | 171 | 7 |
| 04 Token-based | 4 | 203.8 | 1.39 | 2.9 | 60.1 | 88.8 | 211 | 4 |
| 05 Structure-aware | 13 | 47.3 | 2.25 | 5.8 | 31.7 | 53.0 | 212 | 13 |
| 06 Semantic | 4 | 196.2 | 3.22 | 1.2 | 25.6 | 42.7 | 215 | 4 |
| 07 Parent document | 2 | 390.5 | 0.99 | 2.0 | 28.0 | 58.2 | 220 | 9 |
| 08 Late chunking | 10 | 87.1 | 1.32 | 7.6 | 3.5 | 4.2 | 558 | 0 |

Caveats: timings are wall-clock, so compare runs on the same machine rather than across
hardware; `peak_rss_mb` is a process high-water mark that never falls within a process;
`storage_vector_bytes` is an estimate from point count and vector dimension, not a disk
measurement; the in-memory late-chunking strategy reports 0 storage points.

## End-to-end RAG evaluation

Retrieval metrics ask "was the right evidence found". `chunking-rag-eval` asks "did the
system produce a good answer from what it found": for each question it retrieves the
top-`k` chunks, generates an answer, and scores it against the expected answer and the
gold evidence.

```bash
make rag-eval
# or
uv run chunking-rag-eval --split test --k 5 --json runs/rag.json
```

**By default, generation is a deterministic extractive baseline and the judge is lexical.**
`DeterministicAnswerGenerator` picks the retrieved sentence that best matches the question
and cites its chunk; `DeterministicAnswerJudge` measures token overlap, not meaning. That
makes these numbers a reproducible lower bound, not a claim about a production LLM. The
JSON report carries the dataset fingerprint and environment provenance alongside the
per-query details; a CSV with one row per strategy is written next to it. Run
warnings (e.g. unparseable LLM verdicts, comparability caveats) and the model digest
are recorded there too.

A real generative model can take either role:

```bash
docker exec chunking-ollama ollama pull qwen2.5:3b          # once, ~1.9 GB
make rag-eval-llm
# == uv run chunking-rag-eval --generator model --judge llm --provider ollama \
#      --chat-model qwen2.5:3b --json runs/rag-llm.json
```

`ChatAnswerGenerator` answers grounded on the numbered evidence and cites the numbers it
used (`[1]`); `LLMJudgeEvaluator` scores each answer 0-5 on faithfulness, completeness and
relevance; the lexical metrics are computed on the same answers in the same pass, without
generating twice. `--generator model` alone runs lexical metrics on generated answers;
`--judge llm` alone judges the extractive answers (`--generator ollama` is a legacy alias
for `model`).

### Chat and embedding providers

`--provider` (or `CHAT_PROVIDER`) picks the chat model, and `EMBED_PROVIDER` picks the
embeddings model. Every provider that offers an OpenAI-compatible API shares one client
(`OpenAICompatibleChat` / `OpenAICompatibleEmbeddings`); Anthropic has its own
`/v1/messages` client and no embeddings API; Ollama keeps its native client.

| Provider | Kind | Default base URL | Key env | Default chat model | Embeddings |
|---|---|---|---|---|---|
| `ollama` | native | `http://localhost:11434` | – | `qwen2.5:3b` | yes (`nomic-embed-text`) |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` | `gpt-4o-mini` | yes (`text-embedding-3-small`) |
| `openai-compatible` | OpenAI-compatible | `OPENAI_COMPATIBLE_BASE_URL` | `OPENAI_COMPATIBLE_API_KEY` (optional) | `OPENAI_COMPATIBLE_MODEL` | yes |
| `vllm` | OpenAI-compatible | `http://localhost:8000/v1` | `VLLM_API_KEY` (optional, `EMPTY`) | `VLLM_MODEL` | yes |
| `lmstudio` | OpenAI-compatible | `http://localhost:1234/v1` | `LMSTUDIO_API_KEY` (optional, `lm-studio`) | `LMSTUDIO_MODEL` | yes |
| `gemini` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-2.5-flash` | yes (`text-embedding-004`) |
| `qwen` | OpenAI-compatible | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` (or `QWEN_API_KEY`) | `qwen-plus` | yes (`text-embedding-v3`) |
| `deepseek` | OpenAI-compatible | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` | **no** |
| `anthropic` | Anthropic | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` | **no** |

Model resolution: `--chat-model`, then `<PROVIDER>_MODEL`, then `CHAT_MODEL`, then the
default; embeddings use `EMBED_MODEL`. Base URLs and keys resolve from env the same way
(`--base-url` overrides). Example: `--provider openai --chat-model gpt-4o-mini` with
`OPENAI_API_KEY` exported; vLLM: `--provider vllm --chat-model my-model` (or `VLLM_MODEL`).

```bash
# Chat via OpenAI, embeddings via the local Ollama
CHAT_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-rag-eval --generator model --judge llm
# Retrieval through any OpenAI-compatible embeddings endpoint
EMBED_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-benchmark --kinds markdown --ks 5
```

`RagEvaluator` computes eight metrics (all `[0,1]`):

| Metric | Definition |
|---|---|
| `answer_correctness` | token F1 between answer and `expected_answer` |
| `answer_completeness` | recall of `expected_answer` tokens in the answer |
| `answer_relevance` | share of question content tokens present in the answer |
| `faithfulness` | share of answer tokens found in the retrieved context |
| `groundedness` | share of answer sentences fully supported by the context |
| `hallucination_rate` | `1 - faithfulness` (reported for clarity; it is the complement) |
| `citation_accuracy` | share of cited chunks that contain a gold evidence passage |
| `retrieval_to_answer_consistency` | share of answer tokens drawn from gold evidence |

Measured on the sample corpus (`test` split, `k=5`, `n=11`):

| Strategy | correct | complete | relevant | faithful | grounded | halluc | citation | consist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 02 Recursive (default) | 37.0% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.7% |
| 03 Structured | 39.7% | 84.5% | 60.3% | 100.0% | 100.0% | 0.0% | 90.9% | 31.1% |
| 04 Token-based | 40.0% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 31.9% |
| 05 Structure-aware | 53.7% | 74.5% | 58.5% | 100.0% | 100.0% | 0.0% | 90.9% | 51.9% |
| 06 Semantic | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 07 Parent document | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 08 Late chunking | 43.3% | 82.7% | 60.3% | 100.0% | 100.0% | 0.0% | 90.9% | 35.4% |

How to read this: **faithfulness, groundedness and hallucination are 100% / 0% by
construction** — the extractive generator can only copy a sentence from the retrieved
context, so it cannot hallucinate. Those metrics only become informative with a
generative model. The discriminating columns are `answer_correctness` (structure-aware
leads at 53.7%) and `retrieval_to_answer_consistency` (51.9%).

### LLM-as-judge with a real model

Run with `--generator model --judge llm --provider ollama --chat-model qwen2.5:3b` (`test` split, `k=5`,
`n=11` per strategy, 88/88 verdicts parsed):

| Strategy | faithfulness | completeness | relevance | mean |
|---|---:|---:|---:|---:|
| 01 Fixed character | 3.45 | 3.18 | 4.36 | 3.67 |
| 02 Recursive (default) | 4.18 | 3.82 | 4.36 | 4.12 |
| 03 Structured | 2.27 | 2.27 | 5.00 | 3.18 |
| 04 Token-based | 3.27 | 3.09 | 4.27 | 3.55 |
| 05 Structure-aware | 4.18 | 3.91 | 4.82 | 4.30 |
| 06 Semantic | 4.64 | 4.45 | 4.82 | 4.64 |
| 07 Parent document | 3.91 | 3.82 | 4.91 | 4.21 |
| 08 Late chunking | 3.73 | 3.36 | 4.36 | 3.82 |

The lexical metrics on the *same* answers (computed in the same pass) gave
`answer_correctness` from 25.8% (Structured) to 45.3% (Parent document), and
`faithfulness` from 62.2% to 85.9% — the deterministically-measured, model-free view of
the same generated answers. Full per-query details (answer text, citations, verdict) are
written to `runs/rag-llm.json` when you run `make rag-eval-llm` — the directory is
gitignored (generated, machine-specific), so it is not shipped in the repository.

**How far to trust this.** These are a 3B model's self-reported scores, not ground truth:

- **Not validated against human judgments** — no human-labelled answers exist in this
  repository. As a consistency check, the LLM mean correlates with the lexical
  `answer_correctness` at Pearson **0.56** across the 88 answers; the two rankings agree
  only partly (LLM top-3: Semantic, Structure-aware, Parent document; lexical top-3:
  Parent document, Structure-aware, Late chunking).
- **Prompt-sensitive.** The first instruction-first prompt scored a correct answer
  1/1/1 with this model; the current wording (question, reference answer, model answer
  and evidence first, rubric last, 0–5 scale) scores it 5/5/5, a missing answer 0/0/5
  and a wrong answer 0/2/3.
- **Not bit-reproducible.** At temperature 0 generation was repeatable on short prompts
  but not on full 5-context prompts; the two runs of the same configuration gave
  different lexical numbers (e.g. Fixed character `answer_correctness` 41.2% then
  28.3%). Treat LLM-generated evaluation as stochastic and compare within a run.
- **Different scale from the lexical metrics** — 0–5 ordinal scores, not `[0,1]` token
  overlap; do not average the two together.

`LLMAnswerJudge` and `LLMJudgePrompt` are the seam; the chat client comes from
`ProviderRegistry.create_chat` (`--provider`, default `CHAT_PROVIDER` or ollama).

## Reports D and E

`chunking-report` reads the latest saved run and prints:

- **Report D — robustness**: per strategy, the retrieval metrics averaged by
  `kind`, `category`, `difficulty`, `document_length` (short <1000, medium
  1000–1800, long ≥1800 chars of the source document) and `depth` (each scored
  `k`) — where does a strategy do particularly poorly?
- **Report E — overall comparison**: one row per strategy combining MRR, context coverage,
  retrieved tokens, p95 query latency, index time and chunk count, plus the
  **Pareto frontier** over quality/tokens/latency. An optional weighted
  composite (`--weights "mrr=0.5,tokens=0.3,latency=0.2"`) is explicit and
  always shows the normalised dimensions behind it.
- **Cost estimate**: index tokens + retrieved tokens across queries, priced at
  `--price-per-mtok` (default 0 — a local Ollama model has no per-token charge).

```bash
make report                       # latest run, all breakdowns + Pareto
uv run chunking-report --k 5 --breakdown category
```

## Ablations

`chunking-ablation` runs controlled experiments, each changing one thing and
reporting the same retrieval + context-quality metrics:

- **chunk-size** — recursive splitter at 300 / 500 / 800 / 1000 chars
- **overlap** — overlap 0 / 10 / 20% at fixed size; does overlap buy quality or
  just redundant context (`context_redundancy`, `duplicate_context_ratio`)?
- **rerank** — same chunks with and without `LexicalReranker`
- **parent** — parent-document retrieval vs recursive chunks
- **late** — late-chunking vectors vs standard chunk vectors (same chunks and
  questions)
- **embedding-model** — same chunks, same questions, different embedding models
  (`nomic-embed-text`, `all-minilm`, `mxbai-embed-large` via Ollama; `--models`
  selects them)
- **semantic-threshold** — semantic chunker at breakpoint thresholds 70 / 80 / 90 / 95
- **separators** — recursive splitter with alternative separator priorities
  (paragraph+line only, no character fallback, line first)
- **parent-size** — parent-document strategy at parent sizes 1000 / 2000 / 3000 / 4000
- **semantic-vs-recursive** — semantic chunking (p95) vs recursive 800/120 on the same
  corpus and questions
- **hybrid** — dense retrieval vs dense + BM25 fused with reciprocal rank fusion (RRF)

`--separators` is also a CLI option on the recursive, token-based and late-chunking
strategies, overriding the class-level separator list.

```bash
make ablation
uv run chunking-ablation --which overlap
uv run chunking-ablation --which embedding
```

Measured on the sample corpus (`test` split, `k=5`, `markdown+html`, `n=11`; one
run — small sample, read as direction not proof):

| Ablation | Variant | hit | MRR | tokens | redundancy |
|---|---|---:|---:|---:|---:|
| chunk size | 300 | 1.000 | 1.000 | 225 | 0.072 |
| | 500 | 1.000 | 0.909 | 496 | 0.068 |
| | 800 | 1.000 | 0.909 | 787 | 0.070 |
| | 1000 | 1.000 | 0.909 | 787 | 0.048 |
| overlap (size 800) | 0% | 1.000 | 0.909 | 787 | 0.070 |
| | 10% | 1.000 | 0.909 | 787 | 0.070 |
| | 20% | 1.000 | 0.932 | 862 | 0.113 |
| rerank | no rerank | 1.000 | 0.932 | 842 | 0.105 |
| | lexical rerank | 1.000 | 1.000 | 842 | 0.105 |
| parent vs recursive | recursive chunks | 1.000 | 0.932 | 842 | 0.105 |
| | parent document | 1.000 | 0.955 | 608 | 0.044 |
| late vs standard | standard vectors | 1.000 | 0.955 | 424 | 0.076 |
| | late vectors | 1.000 | 0.909 | 428 | 0.087 |
| embedding model | nomic-embed-text | 1.000 | 0.938 | 842 | 0.105 |
| | all-minilm | 1.000 | 1.000 | 842 | 0.105 |
| | mxbai-embed-large | 1.000 | 1.000 | 842 | 0.105 |
| semantic threshold | 70 | 1.000 | 1.000 | 448 | 0.066 |
| | 80 | 1.000 | 1.000 | 542 | 0.075 |
| | 90 | 1.000 | 1.000 | 787 | 0.079 |
| | 95 | 1.000 | 1.000 | 785 | 0.088 |
| separators | default (para,line,sent,word,char) | 1.000 | 0.938 | 842 | 0.105 |
| | paragraph,line only | 1.000 | 0.938 | 842 | 0.105 |
| | no character fallback | 1.000 | 0.938 | 842 | 0.105 |
| | line first | 1.000 | 0.938 | 859 | 0.115 |
| parent size | 1000 | 1.000 | 0.944 | 505 | 0.100 |
| | 2000 | 1.000 | 0.958 | 622 | 0.048 |
| | 3000 | 1.000 | 0.958 | 622 | 0.048 |
| | 4000 | 1.000 | 0.958 | 622 | 0.048 |
| semantic vs recursive | recursive 800/120 | 1.000 | 0.938 | 842 | 0.105 |
| | semantic p95 | 1.000 | 1.000 | 785 | 0.088 |
| dense vs hybrid | dense only | 1.000 | 0.938 | 842 | 0.105 |
| | dense + bm25 (rrf) | 1.000 | 1.000 | 842 | 0.105 |

Reading: smaller chunks (300) and reranking both improved MRR on this sample;
20% overlap **raised** context redundancy (0.070 → 0.113) for a marginal MRR
change; parent retrieval answered as well with fewer tokens; and late chunking
did **not** beat standard vectors on this easy single-hop set (0.909 vs 0.955)
— the "3% relative gain" from the literature did not reproduce at `n=11`. On
identical chunks, all-minilm and mxbai-embed-large scored MRR 1.000 against
nomic-embed-text 0.938 — at this sample size that is a 1-question difference,
not a model ranking (the embedding ablation also ran on `markdown+html`, n=11).

## Performance helpers

`chunking_core/performance.py` provides opt-in pieces, deterministic by default
(workers=1):

- **`EmbeddingCache`** — wraps an `Embeddings`, memoises by content hash, optional
  JSON persistence. Enable on the provider: `OllamaEmbeddingProvider(cache=True,
  cache_path="...")`; stats via `.stats` (`hits`/`misses`).
- **`ParallelEmbedder`** — embeds texts in batches, optionally with a bounded
  thread pool (`workers=N`). Keeps input order. Measured against Ollama
  (`chunking-throughput`, 50 chunks): workers 1 → 3.85 chunks/s, 2 → 3.97, 4 → 3.71 —
  **no speedup**, the Ollama server serialises requests; vectors identical across
  worker counts. Use workers=1 unless your embedding server tolerates concurrency.
- **`BatchWriter`** — writes chunks to a store in batches (`batch_size`).
- **`IncrementalIndexer`** — manifest of `chunk_id -> content_hash`; writes only new
  or changed chunks (`added`/`updated`/`skipped`).
- **`LazyChunker`** — streams a strategy's chunks document by document.

Embedding requests now carry an explicit timeout (`EMBED_TIMEOUT`, default 120 s)
instead of relying on the HTTP client default; the chat client has a 180 s timeout
plus bounded backoff.

## Benchmark checkpoints

`chunking-benchmark --checkpoint <file>` records each finished strategy; a restarted
run with the same file skips them (resumed from the stored metrics/operational record).
Measured: a second run over a checkpointed benchmark took ~1 s instead of ~31 s.

## Human labels and judge validation

The dataset grades are seeded and the LLM judge is unvalidated until a human fills
`datasets/demo/annotations/human_labels.json`:

```bash
make validate
# == uv run chunking-validate --rag-report runs/rag-llm.json \
#        --labels datasets/demo/annotations/human_labels.json
uv run chunking-validate --apply-grades --labels datasets/demo/annotations/human_labels.json \
    --out /tmp/annotated.json
```

`AnnotationStore` holds grades (0–3 per passage) and verdicts (0–5 per dimension);
`RelevanceApplier` writes human grades into a copy of the dataset (and updates the
provenance note to say how many passages were human-graded); `JudgeAgreement`
reports n, MAE, exact-match rate and Pearson r between the LLM and human scores.
The labels file ships empty — the mechanism exists, the labels are still owed.

`chunking-validate --write-draft <path>` can produce a **model-drafted** starting
point (grades copied from the seeded dataset, verdicts from the LLM judge) at any
path; none is shipped in the repo. It is marked `"source": "model-drafted"`, and
`chunking-validate` prints a warning and calls agreement against it circular —
comparing the judge with its own verdicts gives 1.000 and proves nothing. A human
reviews a draft, corrects it, and copies confirmed rows into `human_labels.json`.

## Unit tests

The whole core library, all eight strategy classes, the benchmark configuration and the
evaluation dataset are covered by offline unit tests — no Ollama, Qdrant or network needed
(fakes stand in for the services):

```bash
uv run pytest            # unit tests only (offline)
make test-unit
make test-integration    # live Qdrant/Ollama tests, marked integration
```

Integration tests (`tests/integration/`) hit the running Qdrant and Ollama services, are
marked `integration`, and are excluded from the default run by `addopts = -m 'not
integration'` in `pyproject.toml`. Each test skips when its service is unreachable and
uses a throwaway collection that is dropped afterwards.

Coverage: `config` (parser → Settings), `corpus` (loading, kind filtering, JSON),
`tokenize` (fallback path), `report` (stats, printing), `pipeline` (index and score
wiring), `strategy` (defaults, CLI, run flow, benchmark retriever), `sweep`, `embeddings`,
`vectorstore` naming, `evaluate` (metric math), `bootstrap` (intervals and paired
comparisons), `metadata` (chunk IDs, offsets, hashes), `operational` (timing, latency,
percentiles, storage estimate), `provenance` (run records, compatibility guard),
`rag_eval` (answer metrics, extractive generator, chat-generator citation parsing,
LLM-judge prompt/parse, verdict aggregation), `chat` (OllamaChat request shape, retries,
failures), `providers` (registry resolution, OpenAI-compatible chat and embeddings,
Anthropic chat, env/flag precedence, error paths), `context_quality`, `rerank`, `checkpoint`,
`logging`, `retrieval` metrics
validation, and `benchmark.compare` / `benchmark.rag` / `benchmark.report` /
`benchmark.ablation` CLI surfaces, plus the eight strategies' contracts and dataset
integrity checks (every evidence passage must exist in a corpus document), `dataset` (directory layout, manifest, relevance overrides, validation, profiles, scope lines, CLI wiring). 396 offline tests,
~2.7s, **85% line coverage** (`make coverage`, fails under 80%), plus 7 live
integration tests (`make test-integration`).

## Measured on this corpus

The comparable numbers are the common benchmark — all eight strategies on identical
`markdown`+`html` questions, held-out `test` split, `k=5`, `n=11`, Ollama
`nomic-embed-text`, Qdrant cosine. Point estimates only; the live output adds 95%
bootstrap intervals.

| Strategy | Hit | MRR | NDCG | Tokens |
|---|---:|---:|---:|---:|
| 01 Fixed character | 100.0% | 0.894 | 0.943 | 807 |
| 02 Recursive (default) | 100.0% | 0.932 | 1.028 | 842 |
| 03 Structured | 100.0% | 0.894 | 0.886 | 590 |
| 04 Token-based | 100.0% | 0.955 | 0.931 | 815 |
| 05 Structure-aware | 100.0% | 0.894 | 0.943 | 346 |
| 06 Semantic | 100.0% | 1.000 | 1.000 | 785 |
| 07 Parent document | 100.0% | 0.955 | 0.931 | 608 |
| 08 Late chunking | 100.0% | 0.909 | 0.911 | 428 |

Every strategy hits 100% evidence hit rate on this easy single-hop set, so hit rate and
MRR carry no information here. The column that differs is **retrieved tokens** — the
context budget handed to the LLM. Structure-aware (346), late chunking (428) and
structured (590) answer the same questions while spending far less than the recursive
default (842). On a harder corpus the hit-rate column would start to separate too, which
is exactly what the multi-hop, negation and pronoun questions in the prose/longform kinds
exercise via `make test`. The point estimates are within noise on an `n=11` sample; the
confidence intervals in the live `chunking-benchmark` output are the numbers to quote.

## Tuning by measuring

`chunking-sweep` runs the guide's loop: vary chunk size and overlap, score each
configuration on the **dev** split, keep the simplest setup that wins. The final numbers
are then reported once on the held-out **test** split, so tuning does not inflate the
result.

```bash
uv run chunking-sweep
uv run chunking-sweep --sizes 300 500 --overlaps 0 0.2
```

It indexes into a throwaway collection per configuration and deletes it afterwards. The
full default sweep takes about a minute. On this corpus smaller chunks won:

| size | overlap | chunks | hit rate | MRR |
|---:|---:|---:|---:|---:|
| 300 | 0% | 40 | 97.6% | 0.873 |
| 300 | 20% | 40 | 97.6% | 0.873 |
| 300 | 10% | 40 | 97.6% | 0.861 |
| 500 | 0% | 23 | 95.2% | 0.738 |
| 800 | 0% | 15 | 92.9% | 0.700 |

## Notes and constraints

- **Chunks carry integrity metadata.** After splitting, every chunk is stamped with
  `doc_id`, a deterministic `chunk_id` (`<doc>:<index>:<hash12>`), `chunk_index`,
  `parent_id` (`null` for single-level chunking; the parent-document strategy
  links every child to its parent's `chunk_id`), `created_at` (UTC),
  `strategy`, `config`, `content_hash`
  (SHA-256), `token_count`, best-effort `start_char`/`end_char` (‑1 when a splitter
  rewrites text, e.g. JSON or header-stripping), and `section_hierarchy`. This survives
  indexing — verified as a full round-trip through Qdrant.
- **`qdrant-client` is capped below 1.16** by `langchain-qdrant` 1.2.0, so the compose
  file pins the Qdrant *server* to `v1.15.5` to match. Do not bump the server image
  without checking the client constraint.
- **Semantic chunking lives in `langchain-experimental`**, whose repository is archived.
  The version is pinned; the package still installs and runs alongside
  `langchain-core` 1.9.8.
- **Late chunking has no LangChain splitter**, because it happens inside the embedding
  step. It needs a model that exposes *token* embeddings, and Ollama's embed endpoint
  returns only pooled vectors — so example 08 runs a small local transformer
  (`all-MiniLM-L6-v2`) directly. Its standalone mode compares, per chunk, the vector
  pooled out of the whole-document embedding against the vector from embedding the chunk
  alone. Its benchmark mode pools those late vectors into an in-memory cosine index and
  retrieves against it, since the precomputed vectors cannot go through Qdrant's
  embedding interface.
- **`HTMLHeaderTextSplitter` needs `beautifulsoup4`**, which `langchain-text-splitters`
  does not declare. Example 05 adds it.
- The header splitters build fresh documents and drop the original metadata, so example
  05 copies `source` and `kind` back onto each section to keep chunks citable.