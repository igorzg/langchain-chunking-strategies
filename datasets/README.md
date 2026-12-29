# Benchmark datasets

The benchmark engine reads its input through `BenchmarkDataset`. Every dataset —
including the built-in `demo` — is a directory here with the same layout:

```
datasets/<name>/
  manifest.json      name, version, schema, license, purpose, provenance, kinds
  documents/         the corpus (md, py, html, json, pdf, txt)
  queries.json       queries with graded relevant passages
  relevance.json     optional — overrides the grades embedded in queries.json
```

## Using one

```bash
uv run chunking-datasets --validate                # list + validate all datasets
uv run chunking-benchmark --dataset mini --profile demo
uv run chunking-rag-eval --dataset mini --profile demo --generator extractive
uv run strategy-02-recursive --dataset mini --mode index
CHUNKING_DATASET=mini uv run chunking-benchmark --kinds markdown
```

The same engine, metrics, ablations and reports run on any dataset — no code
changes. `--profile` picks what the run may claim:

| Profile | Default split | Purpose | Claim |
|---|---|---|---|
| `demo` | `test` | functional validation and demonstration | illustrative; generalization not established |
| `development` | `dev` | tuning and comparing strategies | for tuning only |
| `research` | `test` (repeats default 3) | comparative evaluation on a validated dataset | statistical comparison; generalization depends on dataset coverage |

## Adding your own

1. Create `datasets/<name>/documents/` and put your files there.
2. Write `queries.json`: each query has `query_id`, `question`, `kind`, `split`,
   `relevant_passages` (text, grade 0–3, id), `expected_answer`, optional
   `answer_sources` and `source_document_ids`.
3. Add `manifest.json` with name, version, license, provenance and `kinds`
   (filename → kind); without a `kinds` map the kind is inferred from the suffix
   (`.md` → markdown, `.py` → python, `.html` → html, `.json` → json, `.pdf` → pdf,
   everything else → text).
4. `uv run chunking-datasets --validate` — errors block (missing files, duplicate
   ids, a passage found in no document), warnings do not (no expected answer,
   unknown kind, missing manifest).

## The built-in datasets

- **demo** — 8 synthetic documents, 134 queries, MIT. Demo purpose: illustrative.
- **mini** — 1 document, 3 queries. Minimal example of the directory layout; also
  shows an external `relevance.json`.
