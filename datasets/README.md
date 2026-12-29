# Benchmark datasets

The benchmark engine reads its input through `BenchmarkDataset`. Every dataset —
including the built-in `demo` — is a directory here with the same layout:

```
datasets/<name>/
  manifest.yaml        what the dataset is: name, version, license, purpose, kinds
  documents/           the corpus — any supported document type (see below)
  queries.yaml         queries with graded relevant passages
  relevance.yaml       optional — overrides the grades embedded in queries.yaml
  annotations/         optional human labels (human_labels.yaml)
```

Configuration is **YAML**; JSON files are still read as a fallback (resolution order
`.yaml` → `.yml` → `.json`), and the config format is handled by
`chunking_core.configfile.ConfigFile`. Files under `documents/` are content, not
configuration — a JSON document such as `documents/records.json` stays JSON and is
parsed by its own parser.

All four files are loaded by `chunking_core.dataset.BenchmarkDataset`:

| File | Loader | Returns |
|---|---|---|
| `manifest.yaml` | `dataset.metadata()` | `DatasetMetadata` |
| `queries.yaml` | `dataset.load_queries(split, kinds)` | `list[EvaluationCase]` |
| `relevance.yaml` | `dataset.load_relevance()`; grades applied in `load_queries()` | `dict[query_id, dict[passage_id, grade]]` |
| `annotations/human_labels.yaml` | `annotation.AnnotationStore(path)` | grades + verdicts |

---

## `manifest.yaml` — dataset metadata

Every field is optional; missing ones fall back to the header of `queries.yaml`, then to
a default. A dataset with no manifest still loads (validation emits a warning).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | `queries.yaml` `name`, else the directory name | dataset name shown in scope lines and reports |
| `version` | string | `queries.yaml` `version`, else `unknown` | dataset version; part of the run fingerprint |
| `schema` | string | `chunking-eval` | schema tag |
| `license` | string | `unspecified` | licence for the dataset content |
| `purpose` | `demo` \| `development` \| `research` | `demo` | what the data is for; recorded on runs and shown in reports |
| `description` | string | `""` | one-line summary |
| `provenance` | string | `queries.yaml` `provenance` | how documents and relevance labels were produced |
| `kinds` | map `filename → kind` | `{}` | overrides the suffix-based kind for those documents |

```yaml
name: demo
version: 2.5.0
schema: chunking-eval
license: MIT
purpose: demo
description: 'Built-in synthetic demo corpus: 8 documents, 134 queries, 8 corpus kinds.'
provenance: Synthetic documents written for this repository. Relevance labels are deterministic span matches with seeded grades (primary=3, supporting=2), not human judgments.
kinds:
  handbook.md: markdown
  support_notes.txt: prose      # .txt would otherwise be "text"
  retrieval_guide.pdf: guide    # .pdf would otherwise be "pdf"
```

`kinds` is how a dataset keeps meaningful kind names when the suffix would be generic
(the demo uses it for `prose`, `longform`, `guide`). Without it the kind comes from the
suffix table below.

---

## `queries.yaml` — queries and graded relevant passages

Top-level wrapper, then one entry per query:

| Top-level field | Default | Meaning |
|---|---|---|
| `schema` | `chunking-eval` | schema tag |
| `version` | `unknown` | dataset version (also read by `manifest.yaml` fallback) |
| `name` | `""` | dataset name (fallback for the manifest) |
| `provenance` | `""` | fallback for the manifest provenance |
| `queries` | — | list of query entries |

### Query entry

| Field | Required | Default | Meaning |
|---|---|---|---|
| `query_id` | no | `q-<n>` (1-based) | stable unique id; must be unique across the file |
| `question` | **yes** | — | the query sent to the retriever; must be unique |
| `kind` | no | `""` | corpus kind the query targets (filters which documents it applies to) |
| `document_type` | no | `kind` | document type label (same as kind in the demo) |
| `difficulty` | no | `""` | `easy` \| `medium` \| `hard` — used by Report D breakdowns |
| `category` | no | `type`, else `factual` | query category — used by Report D (`factual`, `multi-hop`, `tabular`, `negation`, `coreference`, `distributed`, `ambiguous`, `code`, `long-document`, `hierarchical`, `across-documents`, …) |
| `split` | no | `dev` | `train` \| `dev` \| `test`; tuning reads `dev`, reporting reads `test` |
| `relevant_passages` | **yes** | — | non-empty list of evidence passages (see below) |
| `expected_answer` | no | `""` | answer used by `answer_correctness` / `answer_completeness`; missing → validation warning |
| `answer_sources` | no | `[]` | source document names the answer draws on |
| `relevant_passage_ids` | no | `[]` | convenience copy of the passage ids (validation checks nothing here) |
| `source_document_ids` | no | `answer_sources` fallback in validation | documents whose text must contain the passages |

### Passage entry (`relevant_passages` list)

| Field | Required | Default | Meaning |
|---|---|---|---|
| `text` | **yes** | — | the evidence passage; a retrieved chunk is relevant when it contains this verbatim, whitespace-normalised |
| `grade` | no | `2` | relevance grade `0–3` (0 non-relevant … 3 highly relevant); feeds graded NDCG and its ideal ranking. Grade `0` is ignored by the evaluator: the passage cannot make a chunk relevant and is excluded from the recall denominator |
| `id` | recommended | `""` | stable passage id (`<query_id>-p<n>`); used by `relevance.yaml` and annotations |

```yaml
schema: chunking-eval
version: 2.5.0
name: chunking-strategies-eval
provenance: Deterministic span-relevance dataset...
queries:
- query_id: markdown-dev-001
  question: When are invoices due?
  kind: markdown
  document_type: markdown
  difficulty: easy
  category: factual
  split: dev
  relevant_passages:
  - text: due fourteen days after issuance
    grade: 3
    id: markdown-dev-001-p1
  expected_answer: due fourteen days after issuance
  answer_sources: [handbook.md]
  relevant_passage_ids: [markdown-dev-001-p1]
  source_document_ids: [handbook.md]
```

A query may have several passages (answers spread over chunks); grades may differ
within one query (graded NDCG). Legacy forms are still accepted: `passages: [text, …]`
(strings, graded 2) or a single `passage: text` (graded 2).

---

## `relevance.yaml` — external relevance grades

A flat `query_id → passage_id → grade` map that **overrides** the grades embedded in
`queries.yaml` for the same passage ids, and can add grades for query ids not in the
file. This is how a dataset carries human labels separately from the query file.

```yaml
mini-001:
  mini-001-p1: 3
mini-002:
  mini-002-p1: 3
mini-003:
  mini-003-p1: 3
```

API: `BenchmarkDataset.load_relevance()` returns `dict[query_id, dict[passage_id, grade]]`
— the embedded grades first, then the `relevance.yaml` overlay merged on top per passage.

**Wired into scoring:** `load_queries()` applies the external grades to each case's
`relevant_passages[].grade` (matched by passage `id`) before returning cases, so
`Evaluator.score` — graded NDCG in particular — uses the external labels. A passage
without a matching id keeps its embedded grade. `relevance.yaml` entries naming an
unknown query id or passage id are reported as validation warnings.

---

## `annotations/human_labels.yaml` — human grades and judge verdicts

The store for **human** relevance grades and human judge scores, read/written by
`chunking_core.annotation.AnnotationStore`. It ships empty.

```yaml
source: human          # "human" (default) or "model-drafted"
grades:                # query_id -> passage_id -> 0..3
  markdown-dev-001:
    markdown-dev-001-p1: 3
verdicts:              # query_id -> dimension -> 0..5
  markdown-dev-001:
    faithfulness: 5
    completeness: 4
    relevance: 5
```

| Field | Values | Meaning |
|---|---|---|
| `source` | `human` (default) \| `model-drafted` | who produced the labels; `model-drafted` triggers a circularity warning |
| `grades` | query → passage → `0–3` | human relevance grades; out-of-range raises `ValueError` |
| `verdicts` | query → `faithfulness` \| `completeness` \| `relevance` → `0–5` | human judge scores for the query ids of a `chunking-rag-eval --judge llm` report; unknown dimension or out-of-range raises `ValueError` |

API: `AnnotationStore(path)` reads the file, `set_grade(query_id, passage_id, grade)`,
`set_verdict(query_id, dimension, score)`, `save()` writes it back (YAML by suffix).

Used by `chunking-validate`:

```bash
# judge vs human agreement (n, MAE, exact-match rate, Pearson r per dimension)
uv run chunking-validate --rag-report runs/rag-llm.json --labels datasets/demo/annotations/human_labels.yaml

# write a copy of queries.yaml with human grades applied (provenance note updated)
uv run chunking-validate --apply-grades --labels datasets/demo/annotations/human_labels.yaml --out /tmp/annotated.yaml

# build a model-drafted starting point for a reviewer (NOT human labels)
uv run chunking-validate --write-draft /tmp/draft.yaml
```

`RelevanceApplier.apply(dataset_path, store)` is the piece `--apply-grades` calls: it
replaces `grade` only where the store has a human label, leaves other passages untouched,
and rewrites `provenance` to say how many passages are human-graded.

`LabelDrafts.build(dataset_path, report_path)` produces a draft with `source:
model-drafted`, a `note`, `created_at`, `grades` copied from the seeded dataset and
`verdicts` copied from the LLM report. Agreement against a draft is circular (the judge
compared with itself); `chunking-validate` warns when `source != human`.

---

## Supported document types

The file suffix chooses the kind and the parser. Text formats are read as UTF-8;
three formats get a dedicated parser:

| Format | Suffix | Kind | Parser |
|---|---|---|---|
| Markdown | `.md`, `.markdown` | `markdown` | text |
| reStructuredText | `.rst` | `rst` | text |
| Plain text / log | `.txt`, `.log` | `text` | text |
| Python | `.py` | `python` | text |
| Other code (js, ts, java, go, rs, c, cpp, h, rb, sh, sql) | `.js` … `.sql` | `code` | text |
| HTML | `.html`, `.htm` | `html` | text |
| XML | `.xml` | `xml` | text |
| JSON / JSON lines | `.json`, `.jsonl` | `json` | text |
| YAML | `.yaml`, `.yml` | `yaml` | text |
| TOML / INI | `.toml`, `.ini`, `.cfg` | `toml`, `ini` | text |
| LaTeX / Org | `.tex`, `.org` | `tex`, `org` | text |
| PDF | `.pdf` | `pdf` | `PdfFileParser` (pypdf) |
| Word | `.docx` | `docx` | `DocxFileParser` (stdlib zipfile + XML) |
| CSV / TSV | `.csv`, `.tsv` | `csv` | `CsvFileParser` — rows become `column: value; …` records |

A manifest `kinds` map overrides the suffix mapping. An unknown suffix falls back to
kind `text`. The only directory scanned is `documents/` — the dataset's own config files
are never loaded as documents.

## Validation

`uv run chunking-datasets --validate` (or `BenchmarkDataset.validate()`) returns errors
(blocking) and warnings (non-blocking):

- **Errors** — missing queries or documents directory, duplicate `query_id`, duplicate
  `question`, a query with no `relevant_passages`, duplicate passage `id`, an unknown
  `split`, a passage that does not occur in the query's source documents (its
  `source_document_ids`/`answer_sources`, else its `kind`).
- **Warnings** — no `expected_answer`, a query `kind` with no documents, no
  `manifest.yaml`.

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

1. Create `datasets/<name>/documents/` and put your files there (any format in the
   table above).
2. Write `queries.yaml` — the query and passage fields from the reference above.
3. Add `manifest.yaml` with name, version, license, provenance and `kinds`
   (filename → kind); without a `kinds` map the kind is inferred from the suffix.
4. Optionally add `relevance.yaml` (external grades) and
   `annotations/human_labels.yaml` (human labels).
5. `uv run chunking-datasets --validate` — errors block, warnings do not.

## The built-in datasets

- **demo** — 8 synthetic documents, 134 queries, MIT. Demo purpose: illustrative.
- **mini** — 1 document, 3 queries. Minimal example of the directory layout; also
  shows an external `relevance.yaml`.
- **formats** — one document per format (csv, yaml, xml, docx, rst, toml), 12
  queries. Shows the supported document types parsed end to end.
