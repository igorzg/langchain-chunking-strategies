# Findings — repository audit

Audit date for the current remediation: **2026-12-29**. Historical phases identify the
original audit entries; those remain recorded as history and are not erased.

## Historical findings

Recorded before the 2026-12-29 documentation audit (original phase date not recorded;
severity and evidence retained). Status as of 2026-12-29.

| ID | Finding | Evidence (file/method) | Severity | Status |
|---|---|---|---|---|
| H-01 | Relevance was binary substring containment; no grades, no passage-level distinction | `evaluate.py::_score` | High | Resolved — graded `RelevantPassage(grade, id)`; graded NDCG/IDCG |
| H-02 | Metric set non-standard: no Recall/Precision@K, MAP, Mean Rank; "evidence hit rate" naming | `evaluate.py::RetrievalMetrics` | High | Resolved — full IR metric set in `evaluate.py` |
| H-03 | Single fixed `k=5`; no multi-depth sweep | `evaluate.py::score` | Medium | Resolved — `score_at(ks=[...])`, one retrieval pass |
| H-04 | Chunks carried only `source`/`kind`; no ids, offsets, hash, hierarchy, provenance | `strategy.py::split` | High | Resolved — `metadata.py::MetadataEnricher` |
| H-05 | Dataset was a bare list; no version, query id, difficulty, category, answer, sources | `datasets/demo/queries.yaml` | Medium | Resolved — versioned schema (now v2.5.0) |
| H-06 | No experiment provenance persisted/versioned | `benchmark/main.py` | Medium | Resolved — `provenance.py` + `chunking-compare`; git commit/dirty added 2026-12-29 |
| H-07 | No operational metrics | absent | Medium | Resolved — `operational.py` |
| H-08 | No end-to-end RAG evaluation | absent | High | Resolved — `rag_eval.py`, `chunking-rag-eval`, LLM judge |
| H-09 | Tokenizer fetched from HF at runtime; only fallback tested | `tokenize.py` | Low | Resolved — `CHUNKING_ALLOW_TOKENIZER_DOWNLOAD=0` toggle + fallback tests |
| H-10 | Held-out common `test` split small (n=11) | `datasets/demo/queries.yaml` | Low | In progress — dataset expanded (134 queries; common split n=21); human-labelled set still owed |
| H-11 | `parent_id` never populated | `metadata.py` | Medium | Resolved — parent-document strategy links children via `id_key="parent_id"` |
| H-12 | No creation timestamp on chunks | `metadata.py` | Low | Resolved — `created_at` UTC ISO-8601 |
| H-13 | Chat retries without backoff | `chat.py::OllamaChat.complete` | Medium | Resolved — bounded exponential backoff |
| H-14 | Run record lacked per-strategy params, document count, model digest, embedding time split | `provenance.py`, `benchmark/main.py` | Medium | Resolved |
| H-15 | No robustness breakdown or overall comparison report | absent | Medium | Resolved — `benchmark/report.py` Reports D/E |
| H-16 | No ablation studies | absent | Medium | Resolved — `benchmark/ablation.py` |
| H-17 | No context-quality metrics | absent | Medium | Resolved — `context_quality.py` |
| H-18 | No checkpointing/structured logging | absent | Medium | Resolved — `checkpoint.py`, `logging.py` |
| H-19 | Settings were not validated | `config.py` | Low | Resolved — `Settings.validate()` |
| H-20 | `RunStore.list_ids()` treated any JSON in `runs/` as a run | `provenance.py::RunStore` | Low | Resolved — run-id pattern filter |

## 2026-12-29 documentation audit findings

These were identified in the complete documentation audit and remediated in the working
tree (uncommitted at audit time; commit SHA unavailable until committed).

| ID | Date identified | Severity | Description | Affected file(s) | Root cause | Remediation | Test / verification evidence | Status |
|---|---|---|---|---|---|---|---|---|
| D-01 | 2026-12-29 | High | NDCG could exceed 1.0 because multiple passages in one chunk were assigned sequential ranks and separately discounted, while IDCG ideal put grades in separate slots; mixed units. | `packages/chunking-core/src/chunking_core/evaluate.py` | Passage discovery order used as chunk rank without bounding by k; IDCG with one passage per rank not aligned with DCG multiplicity. | Chunk-level graded NDCG: each chunk contributes max newly discovered grade / log2(chunk rank + 1); ideal ranks each passage in its own chunk, truncated at k. Definitions updated in module docstring and `docs/METHODOLOGY.md`. | `tests/test_evaluate.py` (perfect, reversed, one relevant, duplicate evidence, random permutations bounded, fewer than k, no results); all 439 offline tests pass; reports regenerated. | Resolved (working tree; commit unavailable) |
| D-02 | 2026-12-29 | High | MAP divided by number of retrieved relevant chunks, so retrieving only one of several relevant passages could score 1.0. | `evaluate.py::_score`, `docs/METHODOLOGY.md` | AP denominator was `relevant_chunks` rather than ground-truth relevant-item count. | MAP now `sum(precision at credited chunk rank) / min(R, k)` where R = number of gold passages (grade > 0); duplicate overlapping chunks credited once; standard AP@K convention documented. | Hand-computed tests in `test_evaluate.py`: incomplete retrieval MAP 0.5, duplicate evidence, one relevant at rank 2, perfect/reversed; tests pass. | Resolved (working tree; commit unavailable) |
| D-03 | 2026-12-29 | High | Makefile had no `setup` target despite README documenting it; recipes used `/bin/bash` without pipefail so pipeline failures were hidden; `.PHONY` omitted many targets. | `Makefile` | Targets evolved without sync; shell flags lacked `-o pipefail`; help listed targets not implemented. | Added `SHELL := /bin/bash`, `.SHELLFLAGS := -o pipefail -c`, `setup: up`, complete `.PHONY`, `dataset-stats`, `docs-check`. | `tests/test_docs.py::test_makefile_declares_documented_targets_and_pipefail`; `make -n setup`, `make -n docs-check` inspected; `make docs-check` passes. | Resolved (working tree; commit unavailable) |
| D-04 | 2026-12-29 | High | Docs disagreed on dataset version/counts (v2.2.0 vs v2.5.0, n=11 vs n=21, 84/134 queries); FINDINGS still cited v2.2.0 and n=11 outcome as current. | `README.md`, `docs/FINDINGS.md`, `docs/METHODOLOGY.md`, `docs/RESULTS.md`, `docs/DATASET_STATS.md` | Counts were hand-duplicated in multiple files. | Generated `docs/DATASET_STATS.md` from dataset files via `scripts/dataset_stats.py`; all docs now point at it and state actual demo v2.5.0 134 queries (14/45/75), common n=21; historical H-10 marked in progress. | `scripts/check_docs.py` checks generated stats match; `tests/test_docs.py::test_dataset_stats_generated_file_is_current`; `make docs-check` passes. | Resolved (working tree; commit unavailable) |
| D-05 | 2026-12-29 | Medium | Metric inventory/counts inconsistent (`nine retrieval + five context` in architecture vs implementation eight + six); answer metric `hallucination_rate` presented as semantic hallucination. | `docs/ARCHITECTURE.md`, `docs/METHODOLOGY.md`, `packages/chunking-core/src/chunking_core/rag_eval.py`, `docs/RAG_EVAL.md` | Documentation predated context-quality expansion and metric renames. | Canonical metric inventory table added in METHODOLOGY (name, definition, input, range, aggregation, edge cases, implementation, tests, limitations); architecture counts corrected; `unsupported_token_ratio` property alias added while keeping JSON key `hallucination_rate`; docs explicitly label lexical diagnostics. | `tests/test_rag_eval.py`, `tests/test_evaluate.py`, `tests/test_context_quality.py`; docs check. | Resolved (working tree; commit unavailable) |
| D-06 | 2026-12-29 | Medium | Benchmark results lacked traceable provenance (run IDs, commit SHA, dataset fingerprint, timestamp); `EnvironmentInfo` did not capture git commit/dirty state. | `packages/chunking-core/src/chunking_core/provenance.py`, `packages/benchmark/src/benchmark/rag.py`, `docs/RESULTS.md`, `docs/RAG_EVAL.md` | Provenance model focused on dataset/config, not source revision. | Added `git_commit`/`git_dirty` capture and serialization; reran demo/mini/formats/common/sweep/ablation/lexical RAG; RESULTS tables cite run IDs, commit `97a2d260` (dirty), dataset sha256, split, n, embedding; sweep/ablation and historical LLM table explicitly state unavailable provenance. | New run JSONs carry `environment.git_commit`/`git_dirty`; `tests/test_provenance.py` roundtrip passes; report files inspected. | Resolved (working tree; commit unavailable) |
| D-07 | 2026-12-29 | Medium | DEPLOYMENT.md omitted most provider environment variables and `.env.example` lacked aliases (`GOOGLE_API_KEY`, `QWEN_API_KEY`, `DASHSCOPE_BASE_URL`); no env-var documentation test. | `docs/DEPLOYMENT.md`, `.env.example`, `scripts/check_docs.py`, `tests/test_docs.py` | Provider table added after env template; no validation. | Rewrote DEPLOYMENT with every variable (defaults, provider dependencies, resolution order, collection/storage, resources, failure recovery); added aliases to `.env.example`; docs check validates all env vars documented and no unknown env vars in Markdown. | `tests/test_docs.py::test_env_example_variables_are_documented`; `make docs-check` passes. | Resolved (working tree; commit unavailable) |
| D-08 | 2026-12-29 | Medium | No automated documentation validation or CI; broken links, commands, env vars, generated stats and metric reference tests could regress. | `.github/workflows/docs.yml`, `scripts/check_docs.py`, `scripts/dataset_stats.py`, `tests/test_docs.py` | Documentation maintained manually. | Added docs-check script (links/images, make targets, env vars, console scripts, generated dataset stats), dataset stats generator, tests and GitHub Actions workflow running `make docs-check` and full pytest. | `make docs-check` passes locally; workflow file added. | Resolved (working tree; commit unavailable) |
| D-09 | 2026-12-29 | Medium | METHODOLOGY lacked explicit profile purposes/scope, evaluation limitations, provenance requirements and strategy applicability distinctions (unsupported format vs retrieval failure). | `docs/METHODOLOGY.md`, `docs/RESULTS.md` | Earlier docs focused on mechanics, not reporting caveats. | Added profile table (demo/development/research), limitations section, applicability section, provenance explanation, per-dataset tables separating formats; README gained purpose/features/architecture/limitations/contributing. | `make docs-check`; documentation inspected; benchmark reruns on all datasets. | Resolved (working tree; commit unavailable) |
| D-10 | 2026-12-29 | Low | PDF practical guide is a companion artifact with stale examples/results (e.g., n=11 numbers) and no visible edition label. | `LangChain-Chunking-Strategies-A-Practical-Guide.pdf`, `docs/PDF_GUIDE.md`, `README.md` | PDF generated externally from Gamma; Markdown docs evolved independently. | Could not regenerate PDF in this environment (no reportlab/weasyprint, external Gamma source absent); labelled edition/date 2026-12-29 in README and `docs/PDF_GUIDE.md`, declared Markdown canonical, and updated `GAMMA-PROMPT.md` with replacement card spec. | `docs/PDF_GUIDE.md` exists and linked; README labels PDF edition; PDF not modified. | Accepted limitation — requires external Gamma regeneration |
| D-11 | 2026-12-29 | Medium | LLM-as-judge evaluation not rerun on current 21-question split; prior table is historical (dataset v2.0.0, 11 queries) and lacked provenance. | `docs/RESULTS.md`, `docs/RAG_EVAL.md` | Local `qwen2.5:3b` judge takes several minutes per strategy; run was cancelled. | Labelled LLM table explicitly historical with commit SHA unavailable and warned against comparison with current lexical table. | Run artifact `runs/rag-llm.json` inspected (dataset v2.0.0, 11 queries); docs updated. | Requires verification — rerun when time permits |
| D-12 | 2026-12-29 | Low | `chunking-sweep` and `chunking-ablation` CLIs do not persist run artifacts, so their tables lack dataset fingerprint and run ID provenance. | `packages/chunking-core/src/chunking_core/sweep.py`, `packages/benchmark/src/benchmark/ablation.py`, `docs/RESULTS.md` | Designed as console-only tools. | Documentation now states unavailable fields explicitly and records command/date/commit; persistence not implemented in this pass. | `docs/RESULTS.md` provenance notes. | Accepted limitation |

## Current implementation status

- **Implemented and tested:** strategy packages 01–08, dataset abstraction/parsers,
  evaluator (corrected NDCG/MAP), context-quality metrics, RAG lexical evaluation,
  providers, provenance (with git commit), sweep, ablation, reports, validation,
  checkpointing, docs validation.
- **Implemented, offline tests only:** provider clients (no live API keys); integration
  tests exist behind the `integration` marker and skip without services.
- **Experimentally validated:** demo/mini/formats benchmarks, sweep, ablations and
  lexical RAG evaluation on this machine (`docs/RESULTS.md`).
- **Planned / owed:** human-labelled relevance and judge verification
  (`datasets/demo/annotations/human_labels.yaml` is empty); rerun LLM-judge on current
  split; regenerate PDF externally.

## Outstanding findings

- D-10 PDF regeneration requires external Gamma (labelled edition 2026-12-29).
- D-11 rerun LLM-as-judge on 21-question split.
- H-10 human annotation of demo dataset remains data work.
- D-12 sweep/ablation provenance persistence is not implemented.

## Known limitations

See [`CONSTRAINTS.md`](CONSTRAINTS.md) and [`METHODOLOGY.md`](METHODOLOGY.md#evaluation-limitations):
synthetic seeded grades, literal passage matching, small sample sizes, unsupported
document types scored as zero, model/provider/version comparability constraints, lexical
metrics not semantic, LLM judge biases unmeasured.

## Verification evidence

| Evidence | Result |
|---|---|
| `uv run pytest -q` | 439 passed, 7 deselected (integration) |
| `make docs-check` | passes (links, make targets, env vars, console scripts, dataset stats, docs tests) |
| `uv run python scripts/dataset_stats.py --check docs/DATASET_STATS.md` | OK |
| New benchmark runs `20261229T214602Z-5fd9ded5` (demo), `20261229T214613Z-2c340bbd` (mini), `20261229T214624Z-2ee87790` (formats), `20261229T214646Z-bb06a024` (common) | saved with git_commit `97a2d260`, dirty=true |
| `runs/rag.json` | lexical RAG, commit `97a2d260` dirty=true, dataset demo v2.5.0 |
