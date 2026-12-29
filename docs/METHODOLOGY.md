# Benchmark methodology

## Datasets

The dataset is a first-class object (`chunking_core.dataset.BenchmarkDataset`) with one
layout for everything: `datasets/<name>/` with `manifest.yaml`, `documents/`,
`queries.yaml` and an optional `relevance.yaml`. Configuration is YAML (JSON is
still read as a fallback); documents keep their own format. `datasets/demo/` is the
built-in default; `datasets/formats/` shows the supported document types (csv, yaml,
xml, docx, rst, toml). There is no separate corpus or eval path. The engine is dataset-agnostic: `Corpus.from_dataset` and
`Evaluator(dataset=...)` take any `BenchmarkDataset`, and `chunking-benchmark` /
`chunking-rag-eval` / `chunking-ablation` / `chunking-sweep` accept `--dataset`.

Profiles state what a result may claim: `demo` (illustrative, generalization not
established), `development` (tuning on `dev`), `research` (comparative, repeats default 3).
Every run prints and records a scope line: dataset name, version, query count, profile.

`BenchmarkDataset.validate()` checks file presence, unique ids, splits, and that every
relevant passage occurs in its query's source documents; it returns errors (blocking)
and warnings (non-blocking).

## Dataset

`datasets/demo/queries.yaml` (schema `chunking-eval`, version `2.5.0`) holds 134
queries over the six-file corpus. Each query carries:

- `query_id`, `question`, `kind` (corpus document type), `document_type`
- `difficulty` (easy/medium/hard), `category` (factual, multi-hop, tabular,
  negation, coreference, distributed, ambiguous, code, long-document,
  hierarchical, across-documents)
- `split` — `train` (14), `dev` (45), `test` (75)
- `relevant_passages` — each with `id`, `text`, `grade`; a query has one or
  more passages (multi-passage questions describe answers spread over chunks).
  A grade of `0` marks a non-relevant passage: it is ignored by the evaluator
  (no evidence target, excluded from the recall denominator). External
  ``relevance.yaml`` grades override these by passage id when the dataset is
  loaded (`BenchmarkDataset.load_queries`).
- `relevant_passage_ids`, `source_document_ids`, `expected_answer`,
  `answer_sources`

Splits: tune on `dev`, report on `test` (never use `test` to choose
parameters). `train` is reserved for few-shot exemplars. The sweep only reads
`dev` by default; the benchmark reads `test` by default.

**Relevance is span-based**: a retrieved chunk is relevant to a passage when it
contains the passage text verbatim (whitespace-normalised). Grades are seeded
(primary 3, supporting 2), not human annotations — graded NDCG is therefore
indicative.

## Metrics

Retrieval (per query, at `k`):

| Metric | Definition |
|---|---|
| hit_rate | 1 when any relevant chunk is in the top k |
| recall | share of the query's passages found in the top k |
| precision | share of the k chunks that are relevant (chunk-level) |
| mrr | 1 / rank of the first relevant chunk |
| ndcg | graded, passages in sequential discovery order, idealised by grade |
| map | binary chunk-level average precision |
| mean_rank | average first relevant rank (miss = k+1) |
| retrieved_tokens | tokens returned for the query |

Context quality (lexical, deterministic): `context_relevance`,
`context_redundancy` (mean pairwise Jaccard), `context_diversity`,
`token_efficiency`, `duplicate_context_ratio`, `context_completeness`
(share of expected-answer tokens present in the context, reported as context coverage).

End-to-end answer metrics (lexical judge): `answer_correctness` (token F1),
`answer_completeness`, `answer_relevance`, `faithfulness`, `groundedness`,
`hallucination_rate` (1 − faithfulness), `citation_accuracy`,
`retrieval_to_answer_consistency`.

Metric definitions in prose:

- **Hit@K** — share of queries with any relevant chunk in the top `k`.
- **Recall@K** — share of a query's graded passages found (passage-level).
- **Precision@K** — share of the `k` chunks that are relevant (chunk-level).
- **MRR@K** — mean reciprocal rank of the first relevant chunk.
- **NDCG@K** — graded, discounting passages by discovery position against the ideal ranking.
- **MAP@K** — binary chunk-level mean average precision.
- **Mean Rank** — average first-relevant rank (miss = `k+1`).
- **Retrieved tokens** — average token budget returned per query.
- **context relevance** — share of the question's content tokens found in the context.
- **context redundancy** — mean pairwise Jaccard between retrieved chunk token sets.
- **context diversity** — `1 - context_redundancy`.
- **token efficiency** — share of retrieved tokens in chunks containing gold evidence.
- **duplicate context ratio** — share of chunks that near-duplicate an earlier chunk.
- **context completeness (coverage)** — share of the expected answer's content tokens
  present in the retrieved context (falls back to gold-evidence tokens when no expected
  answer); reported as "context coverage".

Token counts use the embedding model's own tokenizer (`nomic-embed-text` via
`tokenizers`), not `cl100k_base`, which undercounts a BERT model.

Each example only scores the queries whose `kind` matches the documents it loaded, so
the query count differs between examples. That is deliberate for the format-specific
examples, but it makes the headline table incomparable — which is why
`chunking-benchmark` exists.

LLM-as-judge: 0–5 faithfulness / completeness / relevance (prompt-sensitive,
self-reported, not ground truth; validated only against lexical metrics,
Pearson 0.56 on the reported run).

## Statistics

Bootstrap 95% confidence intervals over the per-query values (default 2000
resamples, seed 42). Pairwise comparisons are paired by question and reported
with a CI of the mean difference; a difference is marked when the CI excludes
zero. With 11–20 questions the intervals are wide by design: treat a
non-significant difference as "cannot tell", not "equal".

## Human labels

`chunking_core/annotation.py` holds the mechanism for human annotation: an
`AnnotationStore` (grades 0–3, verdicts 0–5), a `RelevanceApplier` that writes
human grades into the dataset, and `JudgeAgreement` (n, MAE, exact-match rate,
Pearson r) comparing LLM verdicts with human ones. The labels file
`datasets/demo/annotations/human_labels.yaml` ships empty; `chunking-validate --write-draft
<path>` can produce a `model-drafted` starting point for a reviewer (not shipped),
but it is never accepted as human labels (the validator warns and calls it circular).

## Repeated runs

`chunking-benchmark --repeats N` repeats the whole benchmark N times with a fresh
index per pass and reports mean ± std of the deterministic metrics at the primary `k`.
Those metrics repeat exactly (std 0); run-to-run variance appears in timings and in
stochastic LLM components. Each repeat is saved as its own run record (`-r0`, `-r1`, …).

## Integration tests

`make test-integration` runs the live-provider tests in `tests/integration/`
(marker `integration`, excluded from the default offline run). They skip when Qdrant or
Ollama is unreachable.

## Comparability

- `chunking-benchmark` runs all eight strategies on identical documents,
  questions, depth and embedding model — the apples-to-apples comparison.
- Format-specific strategies are comparable only on the common corpus
  (markdown+html).
- Parent-document returns parent chunks (matched children deduplicate) and
  late chunking uses an in-memory index with a different embedding model; both
  are noted next to their rows and in the operational table.
- `chunking-compare` refuses to diff runs with a different dataset checksum,
  kinds or split.

## Reproducibility

Every run records dataset version+sha256, environment (Python, platform,
package versions), config (kinds, split, ks, seed, resamples, embedding model,
endpoints) and raw per-query details. `run_id` = UTC timestamp + hash of
dataset sha and config. Timing-based metrics are wall-clock and vary; LLM
generation at temperature 0 is not bit-reproducible on long prompts.
