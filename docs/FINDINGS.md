# Findings — repository audit

Phase-1 audit of the repository as it stood before the improvements, with the
issue, the evidence (file and method), severity and what was done about it.

| # | Finding | Evidence | Severity | Status |
|---|---|---|---|---|
| 1 | Relevance was binary substring containment; no grades, no "relevance at passage level" distinction | `evaluate.py::_score` | High | Fixed — graded `RelevantPassage(grade, id)`; graded NDCG/IDCG |
| 2 | Metric set was non-standard: no Recall/Precision@K, MAP, Mean Rank; "evidence hit rate" naming | `evaluate.py::RetrievalMetrics` | High | Fixed — full IR metric set in `evaluate.py` |
| 3 | Single fixed `k=5`; no multi-depth sweep | `evaluate.py::score` | Medium | Fixed — `score_at(ks=[...])`, one retrieval pass |
| 4 | Chunks carried only `source`/`kind`; no ids, offsets, hash, hierarchy, provenance | `strategy.py::split`, all eight strategies | High | Fixed — `metadata.py::MetadataEnricher` |
| 5 | Dataset was a bare list; no version, query id, difficulty, category, answer, sources | `data/eval/queries.json` | Medium | Fixed — versioned schema (now v2.2.0) |
| 6 | No experiment provenance: config and results not persisted/versioned | `benchmark/main.py` | Medium | Fixed — `provenance.py` (ExperimentRun, RunStore, CompatibilityGuard, `chunking-compare`) |
| 7 | No operational metrics (index time, latency, memory, storage) | (absent) | Medium | Fixed — `operational.py` |
| 8 | No end-to-end RAG evaluation | (absent) | High | Fixed — `rag_eval.py`, `chunking-rag-eval`, LLM-as-judge |
| 9 | `TokenCounter` fetched the tokenizer from HF at runtime; only fallback tested | `tokenize.py` | Low | Fixed — `CHUNKING_ALLOW_TOKENIZER_DOWNLOAD=0` toggle + fallback tests |
| 10 | Held-out `test` split small (n=11 on common corpus) | `data/eval/queries.json` | Low | Partly — dataset expanded (84 queries, categories added); a larger human-labelled set is data work |
| 11 | `parent_id` never populated | `metadata.py` | Medium | Fixed — parent-document strategy links children via `id_key="parent_id"` |
| 12 | No creation timestamp on chunks | `metadata.py` | Low | Fixed — `created_at` (UTC ISO-8601) |
| 13 | Chat retries without backoff | `chat.py::OllamaChat.complete` | Medium | Fixed — bounded exponential backoff (capped at 8 s) |
| 14 | Run record lacked per-strategy params, document count, model digest, embedding time split | `provenance.py`, `benchmark/main.py` | Medium | Fixed |
| 15 | No robustness breakdown or overall comparison report | (absent) | Medium | Fixed — `benchmark/report.py` (Reports D/E, Pareto, composite, cost, document-length + depth breakdown) |
| 16 | No ablation studies | (absent) | Medium | Fixed — `benchmark/ablation.py` (chunk size, overlap, rerank, parent, late, embedding model, semantic threshold, separators, parent size) |
| 17 | No context-quality metrics | (absent) | Medium | Fixed — `context_quality.py` (relevance, redundancy, diversity, token efficiency, duplicates) |
| 18 | No checkpointing for long runs, no structured logging | (absent) | Medium | Fixed — `checkpoint.py`, `logging.py`, `--checkpoint` |
| 19 | Settings were not validated | `config.py` | Low | Fixed — `Settings.validate()` |
| 20 | `RunStore.list_ids()` treated any JSON in `data/runs/` as a run | `provenance.py::RunStore` | Low | Fixed — only run-id filenames are listed |

## Open items (deliberately not done)

- Human-validated relevance grades (dataset grades are seeded) and human
  validation of the LLM judge.
- PDF document type / document-parser interface — the corpus has md, py, html,
  json, txt; no PDF loader.
- Hybrid retrieval (dense + sparse) — no hybrid retriever exists yet.
- Parallel/batch ingestion, incremental indexing, caching, concurrent retrieval.
- Repeated runs for run-to-run variance (bootstrap approximates it).
- Integration tests against live providers inside pytest (live runs are via
  `make test` / `make benchmark`).
