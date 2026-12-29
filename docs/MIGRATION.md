# Migration guide

## From the original educational layout

This repository started as a flat collection of scripts. The changes below are
what an existing checkout (or a copy of the guide's snippets) needs.

### 1. Workspace layout

All packages now live under `packages/` (single workspace member glob):

```toml
[tool.uv.workspace]
members = ["packages/*"]
```

If you move a package directory, delete `uv.lock` first and re-run `uv lock`.
A stale lock pins the old editable paths and `uv lock` will not re-derive them.

### 2. Install

```bash
uv sync --all-packages        # a plain `uv sync` installs only the root project
docker compose up -d
docker compose --profile setup run --rm ollama-pull     # nomic-embed-text
docker exec chunking-ollama ollama pull qwen2.5:3b      # only for the LLM judge
```

### 3. Running strategies

| Before | Now |
|---|---|
| `python examples/02_recursive.py` | `uv run strategy-02-recursive --mode all` |
| manually call `split_text` | `ChunkingStrategy.chunk()` (splits + enriches metadata) |
| print chunk counts | `chunking-benchmark` / `chunking-report` |
| no evaluation | 42→84 query dataset with graded relevance, nine retrieval + five context-quality metrics + CIs |

### 4. Strategy interface

Subclass `ChunkingStrategy`; declare class attributes and implement `split()`:

```python
from chunking_core import ChunkingStrategy
from langchain_core.documents import Document

class MyStrategy(ChunkingStrategy):
    name = "strategy-09-mine"
    title = "09 Mine"
    description = "What this strategy does."
    default_chunk_size = 800
    default_overlap = 120

    def split(self, documents: list[Document]) -> list[Document]:
        ...
```

Console scripts point at `StrategyClass.main` (a classmethod on the base).

### 5. Dataset migration (v1 flat list → v2.2.0)

- `passage` / `passages` (strings) → `relevant_passages` objects with
  `text`, `grade`, `id`.
- Added `query_id`, `difficulty`, `category`, `expected_answer`,
  `answer_sources`, `source_document_ids`, `relevant_passage_ids`, and a
  `train` split.
- The loader still accepts the legacy singular/plural `passage(s)` fields
  (graded 2), so old datasets load.

### 6. API changes

- `Evaluator.score(retriever, cases, k)` → `score_at(retriever, cases, ks=[...])`
  for several depths in one retrieval pass.
- `RetrievalMetrics` gained context-quality fields (defaults 0/1) and `to_dict`.
- `StrategyResult` gained `operational`; `ExperimentRun` gained
  `finished_at`, `duration_seconds`, `warnings` (from_dict tolerates missing).
- `RunStore.list_ids()` only returns run records (files matching the run-id
  pattern), so a RAG report JSON in the same folder is ignored.

### 7. Removed / renamed

- No strategy module named `main.py`; each example is `strategy.py` with a
  class and a `main` classmethod.
- Token counting moved from `cl100k_base` to the embedding model's tokenizer
  (`TokenCounter`); set `CHUNKING_ALLOW_TOKENIZER_DOWNLOAD=0` to forbid the
  Hugging Face fetch.
