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
  the evaluation queries and report hit rate and MRR. Needs the compose services.

## Layout

```
pyproject.toml            uv workspace root (not a package)
docker-compose.yml        Qdrant + Ollama for the end-to-end modes
data/corpus/              the demo corpus, one file per format
data/eval/queries.json    42 question/answer pairs used for scoring

packages/
  chunking-core/          the shared library every strategy depends on
    src/chunking_core/
      config.py               Settings, SettingsParser
      corpus.py               Corpus
      embeddings.py           EmbeddingProvider, OllamaEmbeddingProvider
      vectorstore.py          VectorStore, QdrantStore
      evaluate.py             Evaluator, EvaluationCase, RetrievalMetrics
      report.py               ChunkReporter, ChunkStats
      pipeline.py             RetrievalPipeline
      strategy.py             ChunkingStrategy — the base every strategy subclasses
      sweep.py                TuningSweep, SweepResult, SweepCli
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
| `Evaluator` | loads cases and returns `RetrievalMetrics` (hit rate, MRR) |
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
| `make chunk` | run all strategies in chunk-only mode. **No Docker needed.** |
| `make sweep` | the chunk-size / overlap tuning sweep |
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
collection, `--k` for how many chunks to retrieve, and `--no-reset` to reuse an existing
collection.

## Scoring

`data/eval/queries.json` pairs each question with a passage that answers it. A query
counts as a hit when the passage appears in one of the top `k` retrieved chunks.

- **Hit rate** — the share of questions where a correct chunk appears in the top `k`.
  Tells you whether you found it.
- **MRR** — the average of 1/rank for the first correct chunk. Tells you how high you
  ranked it.

Matching collapses whitespace first, so a passage still matches when the splitter broke
it across lines.

Each example only scores the queries whose `kind` matches the documents it loaded, so
the query count differs between examples. That is deliberate: a Markdown-only example
should not be penalised for questions about JSON.

## Measured on this corpus

Run with `--mode index`, `k=5`, Ollama `nomic-embed-text`, Qdrant cosine:

| Strategy | Queries | Hit rate | MRR |
|---|---:|---:|---:|
| 01 Fixed character | 42 | 92.9% | 0.763 |
| 02 Recursive (default) | 42 | 92.9% | 0.750 |
| 03 Structured | 28 | 96.4% | 0.750 |
| 04 Token-based | 42 | 97.6% | 0.775 |
| 05 Structure-aware | 17 | 100.0% | 0.902 |
| 06 Semantic | 26 | 96.2% | 0.814 |
| 07 Parent document | 42 | 95.2% | 0.897 |

These come from a six-file synthetic corpus and are not a benchmark. They reproduce the
*shape* of the guide's findings — structure-aware wins on well-structured documents,
parent-document retrieval ranks best among the whole-corpus strategies — which is the
point: the numbers move when you change the corpus, so measure on your own.

## Tuning by measuring

`chunking-sweep` runs the guide's loop: vary chunk size and overlap, score each
configuration, keep the simplest setup that wins.

```bash
uv run chunking-sweep
uv run chunking-sweep --sizes 300 500 --overlaps 0 0.2
```

It indexes into a throwaway collection per configuration and deletes it afterwards. The
full default sweep takes about a minute. On this corpus smaller chunks won:

| size | overlap | chunks | hit rate | MRR |
|---:|---:|---:|---:|---:|
| 300 | 20% | 40 | 100.0% | 0.913 |
| 300 | 0% | 40 | 100.0% | 0.901 |
| 500 | 0% | 23 | 97.6% | 0.782 |
| 800 | 0% | 15 | 95.2% | 0.700 |
| 1000 | 0% | 13 | 92.9% | 0.712 |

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
  (`all-MiniLM-L6-v2`) directly and compares, per chunk, the vector pooled out of the
  whole-document embedding against the vector from embedding the chunk alone. A low
  cosine between the two marks a chunk whose meaning depends on surrounding text.
- **`HTMLHeaderTextSplitter` needs `beautifulsoup4`**, which `langchain-text-splitters`
  does not declare. Example 05 adds it.
- The header splitters build fresh documents and drop the original metadata, so example
  05 copies `source` and `kind` back onto each section to keep chunks citable.