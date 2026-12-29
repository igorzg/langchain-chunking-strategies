# Testing

The whole core library, all eight strategy classes, the benchmark configuration and the
evaluation dataset are covered by offline unit tests — no Ollama, Qdrant or network needed
(fakes stand in for the services):

```bash
uv run pytest            # unit tests only (offline)
make test-unit
make test-integration    # live Qdrant/Ollama tests, marked integration
make coverage            # unit tests + coverage report, fails under 80%
```

Integration tests (`tests/integration/`) hit the running Qdrant and Ollama services, are
marked `integration`, and are excluded from the default run by
`addopts = -m 'not integration'` in `pyproject.toml`. Each test skips when its service is
unreachable and uses a throwaway collection that is dropped afterwards.

## Coverage

439 offline tests, **~85% line coverage** (84.78%, `make coverage`, fails under 80%),
plus 7 live integration tests (`make test-integration`). `make docs-check` runs
`scripts/check_docs.py` plus `tests/test_docs.py` (links, Makefile targets, env-var
documentation, console scripts, generated dataset statistics) and is wired into CI
(`.github/workflows/docs.yml`).

Covered areas:

- `config` — parser → Settings, pydantic validation
- `corpus` — dataset-backed document loading, kind filtering, JSON read
- `dataset` — directory layout, manifest, relevance overrides, validation, profiles,
  scope lines, CLI wiring
- `configfile` — YAML read/write, JSON fallback, `.yaml` > `.yml` > `.json` resolution
- `parsers` — text, PDF, DOCX, CSV/TSV, registry
- `tokenize` — fallback path
- `report` — stats, printing
- `pipeline` — index and score wiring
- `strategy` — defaults, CLI, run flow, benchmark retriever
- `sweep`, `embeddings`, `vectorstore` naming
- `evaluate` — metric math, hand-computed NDCG/MAP reference cases and bounds
- `test_docs` — internal links, Makefile targets, env-var sync, generated dataset stats
- `bootstrap` — intervals and paired comparisons
- `context_quality` — lexical context measures
- `metadata` — chunk IDs, offsets, hashes
- `operational` — timing, latency, percentiles, storage estimate
- `provenance` — run records, compatibility guard
- `rag_eval` — answer metrics, extractive generator, chat-generator citation parsing,
  LLM-judge prompt/parse, verdict aggregation
- `chat` — OllamaChat request shape, retries, failures
- `providers` — registry resolution, OpenAI-compatible chat and embeddings, Anthropic
  chat, env/flag precedence, error paths
- `rerank`, `hybrid` (BM25 + RRF), `performance`, `annotation`, `checkpoint`, `logging`
- `benchmark.compare` / `benchmark.rag` / `benchmark.report` / `benchmark.ablation` /
  `benchmark.throughput` CLI surfaces
- the eight strategies' contracts
- dataset integrity checks (every evidence passage must exist in a corpus document)
