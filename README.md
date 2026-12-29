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
  the evaluation queries and report six retrieval metrics. Needs the compose services.

## Layout

```
pyproject.toml            uv workspace root (not a package)
docker-compose.yml        Qdrant + Ollama for the end-to-end modes
data/corpus/              the demo corpus, one file per format
data/eval/queries.json    73 question/evidence pairs used for scoring

packages/
  chunking-core/          the shared library every strategy depends on
    src/chunking_core/
      config.py               Settings, SettingsParser
      corpus.py               Corpus
      embeddings.py           EmbeddingProvider, OllamaEmbeddingProvider
      vectorstore.py          VectorStore, QdrantStore
      evaluate.py             Evaluator, EvaluationCase, RetrievalMetrics
      bootstrap.py            Bootstrap, Interval — confidence intervals
      tokenize.py             TokenCounter — embedding-model tokenizer
      report.py               ChunkReporter, ChunkStats
      pipeline.py             RetrievalPipeline
      strategy.py             ChunkingStrategy — the base every strategy subclasses
      sweep.py                TuningSweep, SweepResult, SweepCli
  benchmark/              the common benchmark across all eight strategies
    src/benchmark/main.py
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
| `Corpus` | resolves `data/corpus` and loads documents, filtered by kind |
| `EmbeddingProvider` / `OllamaEmbeddingProvider` | the embedding seam |
| `VectorStore` / `QdrantStore` | the storage seam: `add`, `retriever`, `drop` |
| `RetrievalPipeline` | wires a store to the evaluator |
| `Evaluator` | loads cases and returns `RetrievalMetrics` (six metrics) |
| `Bootstrap` / `Interval` | confidence intervals and paired comparisons |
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
| `make benchmark` | run **all eight** strategies on identical questions (held-out test split) |
| `make chunk` | run all strategies in chunk-only mode. **No Docker needed.** |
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
prose longform`), `--corpus` to point elsewhere, `--collection` to choose a Qdrant
collection, `--k` for how many chunks to retrieve, `--split dev|test` to score one
evaluation split, and `--no-reset` to reuse an existing collection.

## Scoring

`data/eval/queries.json` holds 73 question/evidence pairs tagged by document kind,
question type and an evaluation split (`dev`/`test`). A retrieved chunk counts as
relevant when it contains one of the question's evidence passages verbatim
(whitespace-normalised). Each example reports six numbers:

- **Evidence hit rate** — share of questions where an evidence passage appeared in the
  top `k`. Answers "did we find it". It is *not* retrieval accuracy: a chunk that
  contains the passage plus irrelevant text still counts, and a correct answer in
  different words does not.
- **MRR** — mean of `1/rank` for the first relevant chunk. "How high did we rank it."
- **NDCG@k** — discounted cumulative gain, rewarding relevant chunks ranked early and
  multiple relevant chunks found.
- **Context precision** — share of the `k` retrieved chunks that are relevant. "How much
  of the context is relevant."
- **Passage recall** — share of the question's evidence passages that were found. "Did we
  get all the evidence."
- **Retrieved tokens** — average tokens returned per query, a proxy for the context
  budget spent.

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
uv run chunking-benchmark --split test --k 5
```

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

The honest headline on this corpus: **all eight tie at 100% evidence hit rate.** On
easy single-hop factual questions every strategy finds the answer; the real discriminator
is the **retrieved-token budget** — structure-aware spends ~346 tokens per query against
~842 for the recursive default, late chunking ~428, parent-document ~608. That is the
number to optimise, not hit rate.

Parent-document, structure-aware, structured and late chunking are no longer excluded;
their caveats are stated above instead of hidden.

## Unit tests

The whole core library, all eight strategy classes, the benchmark configuration and the
evaluation dataset are covered by offline unit tests — no Ollama, Qdrant or network needed
(fakes stand in for the services):

```bash
uv run pytest
# or
make test-unit
```

Coverage: `config` (parser → Settings), `corpus` (loading, kind filtering, JSON),
`tokenize` (fallback path), `report` (stats, printing), `pipeline` (index and score
wiring), `strategy` (defaults, CLI, run flow, benchmark retriever), `sweep`, `embeddings`,
`vectorstore` naming, `evaluate` (metric math), `bootstrap` (intervals and paired
comparisons), plus the eight strategies' contracts and dataset integrity checks (every
evidence passage must exist in its corpus document). 124 tests, ~1.7s.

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