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
- `make setup` installs workspace dependencies, starts both compose services,
  waits for `/healthz` and `/api/tags`, and pulls `nomic-embed-text` when missing.

## Configuration

`uv` does not auto-load `.env`; export variables in the shell or pass
`UV_ENV_FILE=.env uv run <command>`. Every variable is optional unless marked
required for its selected provider. `.env.example` at the repository root is
the copyable template.

### Core settings

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant HTTP endpoint used by stores, benchmark and reports |
| `QDRANT_COLLECTION_PREFIX` | `chunking` | Prefix for derived collection names; never point this at production collections because indexing resets collections |
| `CHUNKING_DATASET` | `demo` | Dataset name under `datasets/<name>` or a path, used when `--dataset` is omitted |
| `BENCHMARK_PROFILE` | `demo` | Benchmark profile: `demo`, `development`, `research`; affects scope claims and default repeats |
| `EMBED_TIMEOUT` | `120` | Embedding HTTP request timeout in seconds |
| `CHUNKING_ALLOW_TOKENIZER_DOWNLOAD` | `1` | Set `0` to forbid the Hugging Face tokenizer download; falls back to `cl100k_base` |
| `CHUNKING_LOG_LEVEL` | `INFO` | Structured log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

### Provider selection and model resolution

| Variable | Default | Description |
|---|---|---|
| `CHAT_PROVIDER` | `ollama` | Chat provider: `ollama`, `openai`, `openai-compatible`, `vllm`, `lmstudio`, `gemini`, `qwen`, `deepseek`, `anthropic` |
| `EMBED_PROVIDER` | `ollama` | Embeddings provider: same names except `anthropic` and `deepseek`, which have no embeddings API |
| `CHAT_MODEL` | provider default | Generic chat model override; `--chat-model` and `<PROVIDER>_MODEL` take precedence |
| `EMBED_MODEL` | `nomic-embed-text` for Ollama | Generic embedding model override; explicit model argument and `<PROVIDER>_EMBED_MODEL` take precedence |

Resolution order — chat: `--chat-model` → `<PROVIDER>_MODEL` → `CHAT_MODEL` →
provider default. Embeddings: explicit model argument → `<PROVIDER>_EMBED_MODEL` →
`EMBED_MODEL` → provider default. Base URLs use `--base-url` → provider URL env →
provider default; API keys come from the provider key env and are rejected when
required and missing.

### Provider endpoints, models and keys

| Provider | Base URL env (default) | Chat model env (default) | Embedding model env (default) | API key env (requirement) |
|---|---|---|---|---|
| `ollama` | `OLLAMA_BASE_URL` (`http://localhost:11434`) | `OLLAMA_CHAT_MODEL` (`qwen2.5:3b`) | `EMBED_MODEL` (`nomic-embed-text`) | none |
| `openai` | `OPENAI_BASE_URL` (`https://api.openai.com/v1`) | `OPENAI_MODEL` (`gpt-4o-mini`) | `OPENAI_EMBED_MODEL` (`text-embedding-3-small`) | `OPENAI_API_KEY` (required) |
| `openai-compatible` | `OPENAI_COMPATIBLE_BASE_URL` (none; required) | `OPENAI_COMPATIBLE_MODEL` (none; required) | `OPENAI_COMPATIBLE_EMBED_MODEL` (none; required) | `OPENAI_COMPATIBLE_API_KEY` (optional; placeholder `not-needed`) |
| `vllm` | `VLLM_BASE_URL` (`http://localhost:8000/v1`) | `VLLM_MODEL` (none; required) | `VLLM_EMBED_MODEL` (none; required) | `VLLM_API_KEY` (optional; placeholder `EMPTY`) |
| `lmstudio` | `LMSTUDIO_BASE_URL` (`http://localhost:1234/v1`) | `LMSTUDIO_MODEL` (none; required) | `LMSTUDIO_EMBED_MODEL` (none; required) | `LMSTUDIO_API_KEY` (optional; placeholder `lm-studio`) |
| `gemini` | `GEMINI_BASE_URL` (`https://generativelanguage.googleapis.com/v1beta/openai`) | `GEMINI_MODEL` (`gemini-2.5-flash`) | `GEMINI_EMBED_MODEL` (`text-embedding-004`) | `GEMINI_API_KEY` or `GOOGLE_API_KEY` (required) |
| `qwen` | `QWEN_BASE_URL` or `DASHSCOPE_BASE_URL` (`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`) | `QWEN_MODEL` (`qwen-plus`) | `QWEN_EMBED_MODEL` (`text-embedding-v3`) | `DASHSCOPE_API_KEY` or `QWEN_API_KEY` (required) |
| `deepseek` | `DEEPSEEK_BASE_URL` (`https://api.deepseek.com/v1`) | `DEEPSEEK_MODEL` (`deepseek-chat`) | none (no embeddings API) | `DEEPSEEK_API_KEY` (required) |
| `anthropic` | `ANTHROPIC_BASE_URL` (`https://api.anthropic.com`) | `ANTHROPIC_MODEL` (`claude-sonnet-4-5`) | none (no embeddings API) | `ANTHROPIC_API_KEY` (required) |

Examples:

```bash
CHAT_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-rag-eval --generator model --judge llm
EMBED_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-benchmark --kinds markdown --ks 5
OPENAI_COMPATIBLE_BASE_URL=http://localhost:11434/v1 OPENAI_COMPATIBLE_MODEL=qwen2.5:3b \
  EMBED_PROVIDER=openai-compatible OPENAI_COMPATIBLE_EMBED_MODEL=nomic-embed-text \
  uv run chunking-benchmark --ks 5
CHAT_PROVIDER=anthropic ANTHROPIC_API_KEY=... EMBED_PROVIDER=ollama \
  uv run chunking-rag-eval --generator model --judge llm
```

`Settings.validate()` rejects invalid combinations (k < 1, overlap >= chunk
size, unknown split/mode) before any work starts. Unknown provider names and
missing required keys/models raise an actionable error naming the variable or
flag to set.

## Collection management and storage

- Each strategy derives a collection name from `QDRANT_COLLECTION_PREFIX` and its
  strategy name; `--collection` overrides it.
- Index modes reset (`reset=True`) their collection before adding chunks; use
  `--no-reset` to reuse an existing collection.
- The benchmark drops its collection after each strategy (`cleanup_benchmark`);
  the tuning sweep and ablations use throwaway collections and drop them too.
- Qdrant data persists in the compose volume; `make down` keeps it, `make clean`
  removes volumes and `.test-output/`.
- Back up or export Qdrant if a collection must survive `make clean`.

## Resource requirements and failure recovery

- Docker memory: allow at least 4 GB for Qdrant plus Ollama and the embedding model;
  LLM judge runs load `qwen2.5:3b` (~2.4 GB quantized) into Ollama.
- Disk: Qdrant volume plus model weights (nomic-embed-text ~274 MB; qwen2.5:3b ~1.9 GB).
- Qdrant down: stop after the readiness wait in `make up`; start it with
  `docker compose up -d qdrant` and check `curl http://localhost:6333/healthz`.
- Ollama down or model absent: `make up` pulls `nomic-embed-text`; pull the chat
  model with `docker exec chunking-ollama ollama pull qwen2.5:3b`.
- Provider failure: chat and embedding clients retry transport/HTTP errors with
  bounded backoff and raise `RuntimeError` naming the endpoint; check endpoint,
  key env and model name before rerunning.
- Interrupted long runs: pass `--checkpoint <file>` to `chunking-benchmark` or
  `chunking-rag-eval`; completed strategies are skipped on restart. `RunRecorder`
  writes run JSON/CSV only after all strategies finish.

## Reliability in long runs

- Use `--checkpoint <file>` on `chunking-rag-eval` or `chunking-benchmark`;
  finished strategies are written to the checkpoint and skipped on restart.
- `RunRecorder` writes the run JSON/CSV only after all strategies finish;
  a crash leaves no partial run file.
- `Cleanup` drops the Qdrant collection after each strategy
  (`cleanup_benchmark`), so cached collections are not left behind.
- Ollama chat calls retry transient errors and time out after 180 s; failure
  raises `RuntimeError` rather than returning partial data.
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
