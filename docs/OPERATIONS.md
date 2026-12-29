# Operations: provenance, metrics, reports, ablations

## Run provenance and comparing runs

Every benchmark run is persisted with full provenance under `runs/`:

```
runs/<run_id>.json   full record: dataset fingerprint, env, config, raw per-query results
runs/<run_id>.csv    one row per strategy and depth, for spreadsheets
```

A run record (`ExperimentRun`) contains:

- **dataset** — version, SHA-256, query count, name and purpose, so an edited dataset is detected
- **environment** — Python, platform and tracked package versions
- **config** — kinds, split, `ks`, seed, resamples, embedding model, provider and endpoints
- **profile** — the benchmark profile the run used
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
CSV as extra columns. Measured numbers are in [`RESULTS.md`](RESULTS.md).

Caveats: timings are wall-clock, so compare runs on the same machine rather than across
hardware; `peak_rss_mb` is a process high-water mark that never falls within a process;
`storage_vector_bytes` is an estimate from point count and vector dimension, not a disk
measurement; the in-memory late-chunking strategy reports 0 storage points.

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
- **Scope line**: dataset, version, query count and profile, so each report states what
  its numbers may claim.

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

Measured ablation results are in [`RESULTS.md`](RESULTS.md).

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

Embedding requests carry an explicit timeout (`EMBED_TIMEOUT`, default 120 s)
instead of relying on the HTTP client default; the chat client has a 180 s timeout
plus bounded backoff.

## Benchmark checkpoints

`chunking-benchmark --checkpoint <file>` records each finished strategy; a restarted
run with the same file skips them (resumed from the stored metrics/operational record).
Measured: a second run over a checkpointed benchmark took ~1 s instead of ~31 s.
`chunking-rag-eval --checkpoint <file>` does the same.

## Human labels and judge validation

The dataset grades are seeded and the LLM judge is unvalidated until a human fills
`datasets/demo/annotations/human_labels.yaml`:

```bash
make validate
# == uv run chunking-validate --rag-report runs/rag-llm.json \
#        --labels datasets/demo/annotations/human_labels.yaml
uv run chunking-validate --apply-grades --labels datasets/demo/annotations/human_labels.yaml \
    --out /tmp/annotated.yaml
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
reviews a draft, corrects it, and copies confirmed rows into `human_labels.yaml`.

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
full default sweep takes about a minute. Measured sweep results are in
[`RESULTS.md`](RESULTS.md).
