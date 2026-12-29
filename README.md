# LangChain chunking strategies — Benchmark

## Contents

- [Guide](#guide)
- [Dataset Results](docs/RESULTS.md)
- [Documentation](#documentation)
- [Quick start](#quick-start)
- [Running an example](#running-an-example)
- [Datasets](#datasets)
- [Benchmark](#benchmark)
- [RAG evaluation](#rag-evaluation)
- [Other commands](#other-commands)
- [Tests](#tests)

## Guide

[![LangChain Chunking Strategies — A Practical Guide (PDF, 18 pages)](docs/assets/guide-cover.png)](LangChain-Chunking-Strategies-A-Practical-Guide.pdf)

📄 **[LangChain Chunking Strategies — A Practical Guide (PDF, 18 pages)](LangChain-Chunking-Strategies-A-Practical-Guide.pdf)** —
the source guide this repository implements.

Every chunking strategy from *LangChain Chunking Strategies: A Practical Guide*, as a
separate package in a [uv](https://docs.astral.sh/uv/) workspace, plus an end-to-end
retrieval pipeline backed by **Qdrant** and **Ollama** so the strategies can be compared
on real numbers instead of opinions.

You can use this repository to **benchmark your own chunking strategy**: plug your
splitter into the same pipeline, dataset config and metrics, and compare it against the
eight built-in strategies and your own saved runs.

Two modes per example:

- **`--mode chunk`** (default) — split the dataset and report chunk statistics. Needs
  nothing running.
- **`--mode index` / `retrieve` / `all`** — embed, index into Qdrant, run the evaluation
  queries and report retrieval and context-quality metrics. Needs the compose services.

## Documentation

- [`docs/RESULTS.md`](docs/RESULTS.md) — measured benchmark, operational, sweep, ablation and RAG results
- [`datasets/README.md`](datasets/README.md) — dataset layout, `manifest.yaml` / `queries.yaml` / `relevance.yaml` / annotations API, document types, validation
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — repository layout, classes, seams, data model
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — datasets, metrics, statistics, comparability, reproducibility
- [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — provenance, operational metrics, reports, ablations, checkpoints, human labels, tuning sweep
- [`docs/RAG_EVAL.md`](docs/RAG_EVAL.md) — end-to-end RAG evaluation, providers, LLM-as-judge
- [`docs/TESTING.md`](docs/TESTING.md) — test strategy and coverage
- [`docs/CONSTRAINTS.md`](docs/CONSTRAINTS.md) — known limitations and constraints
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — configuration, reliability, scaling
- [`docs/FINDINGS.md`](docs/FINDINGS.md) — audit findings with evidence and status

Every class and method carries a pydoc docstring (`uv run python -m pydoc chunking_core.strategy`).

## Quick start

Requires `uv`, Docker and `make`.

The fastest path is one command:

```bash
make test
```

That installs dependencies, starts Qdrant and Ollama, waits for both to answer, fetches
`nomic-embed-text` if it is missing, runs all eight strategies end to end, and prints a
summary table. Per-strategy output is kept in `.test-output/` so a failure can be
inspected; the command exits non-zero if any strategy failed.

Targets:

| Target | What it does |
|---|---|
| `make setup` | install deps, start services, fetch the model — without running anything |
| `make test` | everything above, then run all strategies and summarise |
| `make benchmark` | run **all eight** strategies on identical questions (held-out test split), saving a versioned run record |
| `make compare` | diff the two most recent saved runs (refuses incompatible ones) |
| `make rag-eval` | end-to-end RAG evaluation: extractive answers, lexical answer metrics |
| `make rag-eval-llm` | end-to-end RAG evaluation with `qwen2.5:3b` as generator and LLM-as-judge |
| `make report` | Reports D and E (robustness breakdown, overall comparison, Pareto) for the latest run |
| `make ablation` | controlled ablations: chunk size, overlap, rerank, parent, late vs standard, … |
| `make sweep` | the chunk-size / overlap tuning sweep (dev split) |
| `make datasets` | list and validate the datasets |
| `make coverage` | unit tests with a coverage report (fails under 80%) |
| `make chunk` | run all strategies in chunk-only mode. **No Docker needed.** |
| `make late` | the late-chunking example only |
| `make validate` | LLM judge vs human labels |
| `make throughput` | measure embedding throughput at several worker counts |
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

The eight examples are `strategy-01-fixed` … `strategy-08-late-chunking`; what each does
is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Datasets

The dataset is switchable: `datasets/<name>/` with `manifest.yaml`, `documents/`,
`queries.yaml` and an optional `relevance.yaml`. The built-in `datasets/demo/` is the
default; `datasets/mini/` and `datasets/formats/` are small examples. Documents can be
markdown, rst, text, python, other code, html, xml, json, yaml, toml, ini, tex, org, pdf,
docx or csv/tsv.

```bash
uv run chunking-datasets --validate                 # demo + every datasets/<name>/
uv run chunking-benchmark --dataset mini --profile demo
CHUNKING_DATASET=mini uv run strategy-02-recursive --mode index
```

Dataset layout, document types, validation and profiles are documented in
[`datasets/README.md`](datasets/README.md); methodology in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Benchmark

```bash
make benchmark
# or
uv run chunking-benchmark --dataset demo --profile demo --split test --ks 1 3 5 10 20
```

- `--ks` scores several retrieval depths in one pass; the detailed table and pairwise
  comparisons use the first `k`.
- `--repeats N` runs the benchmark N times and prints a run-to-run variance table.
- `--profile demo|development|research` states what the result may claim; every run
  prints and records a scope line naming dataset, version, query count and profile.
- Runs are saved under `runs/<run_id>.json` + `.csv` with full provenance; diff two
  runs with `uv run chunking-compare` or `make compare`.

Metrics, statistics, provenance, reports, ablations and measured results are in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/OPERATIONS.md`](docs/OPERATIONS.md)
and [`docs/RESULTS.md`](docs/RESULTS.md).

## RAG evaluation

```bash
make rag-eval        # extractive answers, lexical answer metrics
make rag-eval-llm    # qwen2.5:3b as generator and LLM-as-judge (needs the chat model)
# or
uv run chunking-rag-eval --split test --k 5 --json runs/rag.json
uv run chunking-rag-eval --generator model --judge llm --provider openai --chat-model gpt-4o-mini
```

Providers (`--provider` / `CHAT_PROVIDER`, `EMBED_PROVIDER`): `ollama`, `openai`,
`openai-compatible`, `vllm`, `lmstudio`, `gemini`, `qwen`, `deepseek`, `anthropic`.
OpenAI-compatible providers share one client; keys and endpoints come from environment
variables (`.env.example`).

Answer metrics, the LLM-as-judge caveats and the provider table are in
[`docs/RAG_EVAL.md`](docs/RAG_EVAL.md).

## Other commands

| Command | What it does |
|---|---|
| `chunking-sweep` (`make sweep`) | chunk size × overlap sweep on the dev split |
| `chunking-report` (`make report`) | Reports D and E for the latest run: robustness breakdowns, overall comparison, Pareto, cost estimate |
| `chunking-ablation` (`make ablation`) | controlled ablations (`--which chunk-size|overlap|rerank|parent|late|embedding|semantic-threshold|separators|parent-size|semantic-vs-recursive|hybrid`) |
| `chunking-compare` (`make compare`) | diff two saved runs; refuses incompatible ones |
| `chunking-validate` (`make validate`) | compare LLM judge verdicts with human labels; apply human grades |
| `chunking-throughput` (`make throughput`) | embedding throughput at several worker counts |
| `chunking-datasets` (`make datasets`) | list and validate datasets |

Each has `--help`. Details and examples: [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

## Tests

```bash
uv run pytest            # unit tests only (offline)
make test-unit
make test-integration    # live Qdrant/Ollama tests, marked integration
make coverage            # unit tests + coverage report, fails under 80%
```

Offline tests need no services (fakes stand in); integration tests skip when Qdrant or
Ollama is unreachable. See [`docs/TESTING.md`](docs/TESTING.md).

MIT licensed. See [LICENSE](LICENSE).
