# Production deployment guidance

This repository is a benchmark and experimentation harness; "deployment" here
means running it reliably for your own data, not serving a RAG product.

## Prerequisites

- Python 3.11–3.12 (uv manages it), Docker with compose, `make`.
- Services from `docker-compose.yml`: `qdrant/qdrant:v1.15.5` (port 6333) and
  `ollama/ollama:0.40.26` (port 11434). Pin the Qdrant server to the 1.15 line:
  `langchain-qdrant` 1.2.0 caps `qdrant-client` below 1.16.
- Embedding model `nomic-embed-text`; chat model `qwen2.5:3b` only for the
  LLM-judge evaluation (`make rag-eval-llm`).

## Configuration

Environment variables (all optional):

| Variable | Purpose | Default |
|---|---|---|
| `QDRANT_URL` | vector store endpoint | `http://localhost:6333` |
| `QDRANT_COLLECTION_PREFIX` | collection name prefix | `chunking` |
| `OLLAMA_BASE_URL` | Ollama endpoint | `http://localhost:11434` |
| `CHAT_PROVIDER` | chat provider: ollama, openai, openai-compatible, vllm, lmstudio, gemini, qwen, deepseek, anthropic | `ollama` |
| `EMBED_PROVIDER` | embeddings provider (same names; anthropic/deepseek have no embeddings API) | `ollama` |
| `EMBED_MODEL` | embedding model | `nomic-embed-text` |
| `CHAT_MODEL` | chat model override | provider default |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` / `DASHSCOPE_API_KEY` / `DEEPSEEK_API_KEY` | provider API keys | – |
| `OPENAI_COMPATIBLE_BASE_URL` / `VLLM_BASE_URL` / `LMSTUDIO_BASE_URL` plus `<PROVIDER>_MODEL` | endpoint and model for OpenAI-compatible servers | provider defaults |
| `CHUNKING_DATASET` | benchmark dataset name or path | `demo` |
| `BENCHMARK_PROFILE` | benchmark profile: demo, development, research | `demo` |
| `CHUNKING_ALLOW_TOKENIZER_DOWNLOAD` | set `0` to forbid the HF tokenizer fetch | `1` |
| `EMBED_TIMEOUT` | embedding request timeout, seconds | `120` |
| `CHUNKING_LOG_LEVEL` | structured log level | `INFO` |

`Settings.validate()` rejects invalid combinations (k < 1, overlap >= chunk
size, unknown split/mode) before any work starts.

## Reliability in long runs

- Use `--checkpoint <file>` on `chunking-rag-eval` or `chunking-benchmark`;
  finished strategies are written to the checkpoint and skipped on restart.
- `RunRecorder` writes the run JSON/CSV only after all strategies finish;
  a crash leaves no partial run file.
- `Cleanup` drops the Qdrant collection after each strategy
  (`cleanup_benchmark`), so cached collections are not left behind.
- Ollama chat calls retry transient errors (`retries=2`) and time out after
  180 s; failure raises `RuntimeError` rather than returning partial data.
- Structured log lines (`event key=value …`) go to stderr; set
  `CHUNKING_LOG_LEVEL=DEBUG` for more.

## Safety notes

- Collections are recreated (`reset=True`) by the benchmark; do not point
  `QDRANT_COLLECTION_PREFIX` at production collections.
- The LLM judge is a secondary signal: prompt-sensitive, not validated against
  human labels. Do not treat its numbers as ground truth.
- Generation timings are wall-clock; compare runs on the same host.
- `peak_rss_mb` is a process high-water mark, not per strategy.
- Storage bytes are estimates (points × dimension × 4).

## Scaling beyond the sample corpus

- Add documents to a dataset's `documents/` directory (md, rst, txt, py, other code, html, xml, json, yaml, toml, ini, tex, org, pdf, docx, csv/tsv) and matching queries to its `queries.yaml` — `datasets/demo/` is only the built-in example; copy it to `datasets/<name>/` and write a `manifest.yaml`
  (every passage must appear in its corpus document — `tests/test_data.py`
  enforces it).
- Replace the span-relevance labels with human judgements for a real benchmark.
- Run ablations (`make ablation`) on your own corpus before trusting the
  defaults: chunk size 800/overlap 120 was not optimal on the sample corpus.
