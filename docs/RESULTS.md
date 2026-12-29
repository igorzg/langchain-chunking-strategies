# Measured results

Numbers were measured on this machine with Ollama `nomic-embed-text` and Qdrant cosine
against the built-in datasets (`datasets/demo`, `datasets/mini`, `datasets/formats`).
They are illustrative — small samples, one run each — not benchmark claims. Re-run them
with `chunking-benchmark`, `chunking-ablation`, `chunking-rag-eval`, `chunking-sweep`.

## Benchmark per dataset

Each dataset in `datasets/` run through `chunking-benchmark` over **all** of its queries
(`--split all`) and **all** of its document kinds, `k=5`, one run each. Re-run with:

```bash
uv run chunking-benchmark --dataset demo    --kinds markdown python html json prose longform pdf guide --split all --ks 5
uv run chunking-benchmark --dataset mini    --kinds markdown --split all --ks 5
uv run chunking-benchmark --dataset formats --kinds csv yaml xml docx rst toml --split all --ks 5
```

### demo — 134 queries, 8 documents, 8 kinds

| Strategy | Hit | MRR | NDCG | Tokens | Coverage |
|---|---:|---:|---:|---:|---:|
| 01 Fixed character | 91.8% | 0.765 | 0.917 | 980 | 95.4% |
| 02 Recursive (default) | 93.3% | 0.743 | 0.932 | 744 | 96.8% |
| 03 Structured | 53.0% | 0.459 | 0.526 | 633 | 62.6% |
| 04 Token-based | 92.5% | 0.768 | 0.924 | 974 | 97.1% |
| 05 Structure-aware | 29.9% | 0.248 | 0.295 | 311 | 46.8% |
| 06 Semantic | 96.3% | 0.788 | 0.963 | 1172 | 97.9% |
| 07 Parent document | 97.0% | 0.899 | 0.970 | 1098 | 98.4% |
| 08 Late chunking | 87.3% | 0.640 | 0.873 | 372 | 92.9% |

Over the full mixed-format dataset the format-specific strategies score low by
construction: `03 Structured` only splits markdown/python/html/json and
`05 Structure-aware` only markdown/html, so the prose/longform/pdf/guide kinds produce
no chunks for them (those queries count as misses). The general strategies hold 87–97%
hit rate; parent document has the best MRR (0.899) and semantic the best hit rate
(96.3%). Late chunking is last on MRR (0.640) — its vectors come from
all-MiniLM-L6-v2 rather than nomic-embed-text.

### mini — 3 queries, 1 document, 1 kind (markdown)

| Strategy | Hit | MRR | NDCG | Tokens | Coverage |
|---|---:|---:|---:|---:|---:|
| 01 Fixed character | 100.0% | 0.833 | 1.000 | 489 | 100.0% |
| 02 Recursive (default) | 100.0% | 0.833 | 1.000 | 495 | 100.0% |
| 03 Structured | 100.0% | 0.833 | 1.000 | 469 | 100.0% |
| 04 Token-based | 100.0% | 1.000 | 1.000 | 469 | 100.0% |
| 05 Structure-aware | 100.0% | 1.000 | 1.000 | 492 | 100.0% |
| 06 Semantic | 100.0% | 0.833 | 1.000 | 465 | 100.0% |
| 07 Parent document | 100.0% | 1.000 | 1.000 | 463 | 100.0% |
| 08 Late chunking | 100.0% | 1.000 | 1.000 | 403 | 100.0% |

Every strategy hits 100% on this single-document dataset; the MRR difference (0.833 vs
1.000) is one query out of three and carries no signal.

### formats — 12 queries, 6 documents, 6 kinds (csv, yaml, xml, docx, rst, toml)

| Strategy | Hit | MRR | NDCG | Tokens | Coverage |
|---|---:|---:|---:|---:|---:|
| 01 Fixed character | 100.0% | 1.000 | 1.000 | 365 | 97.9% |
| 02 Recursive (default) | 100.0% | 1.000 | 1.000 | 365 | 97.9% |
| 03 Structured | 0.0% | 0.000 | 0.000 | 0 | 0.0% |
| 04 Token-based | 100.0% | 1.000 | 1.000 | 365 | 97.9% |
| 05 Structure-aware | 0.0% | 0.000 | 0.000 | 0 | 0.0% |
| 06 Semantic | 100.0% | 1.000 | 1.000 | 267 | 97.9% |
| 07 Parent document | 100.0% | 1.000 | 1.000 | 271 | 97.9% |
| 08 Late chunking | 100.0% | 1.000 | 1.000 | 284 | 97.9% |

`03 Structured` and `05 Structure-aware` score 0 because the formats dataset has no
markdown, HTML, Python or JSON documents — those splitters only handle those kinds.
All other strategies handle every format through the parser registry (text formats as
UTF-8, CSV rows as records, DOCX through its XML) and score 100%.

## Common benchmark

All eight strategies on identical `markdown`+`html` questions, held-out `test` split,
`k=5`, `n=21`. Point estimates only; the live output adds 95% bootstrap intervals.

| Strategy | Hit | MRR | NDCG | Tokens |
|---|---:|---:|---:|---:|
| 01 Fixed character | 100.0% | 0.865 | 1.000 | 807 |
| 02 Recursive (default) | 100.0% | 0.873 | 1.000 | 842 |
| 03 Structured | 100.0% | 0.897 | 1.000 | 578 |
| 04 Token-based | 100.0% | 0.917 | 1.000 | 815 |
| 05 Structure-aware | 90.5% | 0.770 | 0.905 | 293 |
| 06 Semantic | 100.0% | 0.921 | 1.000 | 785 |
| 07 Parent document | 100.0% | 0.952 | 1.000 | 645 |
| 08 Late chunking | 95.2% | 0.833 | 0.952 | 431 |

Six of the eight strategies hit 100% evidence hit rate on this set; structure-aware
(90.5%) and late chunking (95.2%) miss two and one questions respectively. The
**retrieved-token** column separates the rest: structure-aware (293), late chunking (431)
and structured (578) spend far less than the recursive default (842). Parent document
has the best MRR (0.952) and token efficiency (71.4%), while semantic is close at 0.921;
the recursive default is near the bottom at 0.873. The point estimates are within noise
on an `n=21` sample; the confidence intervals in the live `chunking-benchmark` output are
the numbers to quote.

## Operational profile

One run — timings are wall-clock and load-dependent.

| Strategy | Chunks | tok_avg | index_s | chunks/s | q_mean_ms | q_p95_ms | rss_mb | points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 4 | 201.8 | 1.41 | 2.8 | 46.2 | 72.0 | 156 | 4 |
| 02 Recursive (default) | 5 | 168.4 | 1.65 | 3.0 | 99.8 | 411.3 | 167 | 5 |
| 03 Structured | 7 | 113.0 | 1.62 | 4.3 | 56.9 | 101.0 | 174 | 7 |
| 04 Token-based | 4 | 203.8 | 1.25 | 3.2 | 34.1 | 82.7 | 211 | 4 |
| 05 Structure-aware | 13 | 47.3 | 1.01 | 12.8 | 44.8 | 79.4 | 214 | 13 |
| 06 Semantic | 4 | 196.2 | 3.25 | 1.2 | 28.8 | 40.1 | 220 | 4 |
| 07 Parent document | 2 | 390.5 | 1.22 | 1.6 | 32.8 | 59.3 | 226 | 9 |
| 08 Late chunking | 10 | 87.1 | 1.49 | 6.7 | 3.3 | 4.0 | 563 | 0 |

## Tuning sweep

`chunking-sweep` on the `dev` split (45 queries); smaller chunks won on this corpus:

| size | overlap | chunks | hit rate | MRR |
|---:|---:|---:|---:|---:|
| 300 | 10% | 116 | 97.8% | 0.834 |
| 300 | 20% | 123 | 97.8% | 0.816 |
| 300 | 0% | 116 | 93.3% | 0.824 |
| 1000 | 10% | 40 | 93.3% | 0.800 |
| 1000 | 0% | 39 | 93.3% | 0.778 |
| 1000 | 20% | 40 | 93.3% | 0.771 |
| 800 | 0% | 49 | 93.3% | 0.763 |
| 800 | 10% | 50 | 93.3% | 0.759 |
| 500 | 0% | 73 | 93.3% | 0.756 |
| 800 | 20% | 51 | 93.3% | 0.754 |
| 500 | 20% | 76 | 93.3% | 0.743 |
| 500 | 10% | 73 | 93.3% | 0.737 |

All `300/10%` and `300/20%` runs beat the rest on hit rate (97.8% vs 93.3%); `300/10%`
also has the best MRR (0.834). The 800-character default lands mid-table (0.763 without
overlap).

## Ablations

`test` split, `k=5`, `markdown+html`, `n=21`; one run — read as direction, not proof.

| Ablation | Variant | hit | MRR | tokens | redundancy |
|---|---|---:|---:|---:|---:|
| chunk size | 300 | 1.000 | 0.962 | 240 | 0.070 |
| | 500 | 1.000 | 0.867 | 505 | 0.066 |
| | 800 | 1.000 | 0.841 | 787 | 0.070 |
| | 1000 | 1.000 | 0.865 | 787 | 0.048 |
| overlap (size 800) | 0% | 1.000 | 0.841 | 787 | 0.070 |
| | 10% | 1.000 | 0.841 | 787 | 0.070 |
| | 20% | 1.000 | 0.901 | 862 | 0.113 |
| rerank | no rerank | 1.000 | 0.873 | 842 | 0.105 |
| | lexical rerank | 1.000 | 1.000 | 842 | 0.105 |
| parent vs recursive | recursive chunks | 1.000 | 0.873 | 842 | 0.105 |
| | parent document | 1.000 | 0.952 | 645 | 0.055 |
| late vs standard | standard vectors | 1.000 | 0.952 | 425 | 0.079 |
| | late vectors | 0.952 | 0.833 | 431 | 0.089 |
| embedding model | nomic-embed-text | 1.000 | 0.873 | 842 | 0.105 |
| | all-minilm | 1.000 | 0.944 | 842 | 0.105 |
| | mxbai-embed-large | 1.000 | 0.944 | 842 | 0.105 |
| semantic threshold | 70 | 1.000 | 0.893 | 467 | 0.065 |
| | 80 | 1.000 | 0.917 | 557 | 0.074 |
| | 90 | 1.000 | 0.921 | 787 | 0.079 |
| | 95 | 1.000 | 0.921 | 785 | 0.088 |
| separators | default (para,line,sent,word,char) | 1.000 | 0.873 | 842 | 0.105 |
| | paragraph,line only | 1.000 | 0.873 | 842 | 0.105 |
| | no character fallback | 1.000 | 0.873 | 842 | 0.105 |
| | line first | 1.000 | 0.873 | 859 | 0.115 |
| parent size | 1000 | 1.000 | 0.944 | 494 | 0.095 |
| | 2000 | 1.000 | 0.952 | 645 | 0.055 |
| | 3000 | 1.000 | 0.952 | 645 | 0.055 |
| | 4000 | 1.000 | 0.952 | 645 | 0.055 |
| semantic vs recursive | recursive 800/120 | 1.000 | 0.873 | 842 | 0.105 |
| | semantic p95 | 1.000 | 0.921 | 785 | 0.088 |
| dense vs hybrid | dense only | 1.000 | 0.873 | 842 | 0.105 |
| | dense + bm25 (rrf) | 1.000 | 0.929 | 842 | 0.105 |

Reading: smaller chunks (300) and reranking both improved MRR on this sample
(0.962 and 1.000 against 0.841 for 800); 20% overlap **raised** context redundancy
(0.070 → 0.113) while also lifting MRR (0.841 → 0.901); parent retrieval answered as
well as standard retrieval with fewer tokens (645 vs 842) and higher MRR (0.952 vs
0.873); and late chunking did **not** beat standard vectors on this easy single-hop set
(0.833 vs 0.952, and it missed one question: hit 0.952) — the "3% relative gain" from
the literature did not reproduce at `n=21`. On identical chunks, all-minilm and
mxbai-embed-large scored MRR 0.944 against nomic-embed-text 0.873 — a few-question
difference at this sample size, not a model ranking.

## End-to-end RAG: lexical judge

`test` split, `k=5`, `n=21`, extractive generator, lexical judge:

| Strategy | correct | complete | relevant | faithful | grounded | halluc | citation | consist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 36.8% | 86.2% | 69.7% | 100.0% | 100.0% | 0.0% | 95.2% | 30.2% |
| 02 Recursive (default) | 37.4% | 86.2% | 69.7% | 100.0% | 100.0% | 0.0% | 95.2% | 30.6% |
| 03 Structured | 40.4% | 86.7% | 68.1% | 100.0% | 100.0% | 0.0% | 90.5% | 32.4% |
| 04 Token-based | 40.2% | 86.2% | 69.7% | 100.0% | 100.0% | 0.0% | 95.2% | 32.7% |
| 05 Structure-aware | 54.4% | 76.7% | 62.8% | 100.0% | 100.0% | 0.0% | 85.7% | 52.4% |
| 06 Semantic | 36.8% | 86.2% | 69.7% | 100.0% | 100.0% | 0.0% | 95.2% | 30.2% |
| 07 Parent document | 36.8% | 86.2% | 69.7% | 100.0% | 100.0% | 0.0% | 95.2% | 30.2% |
| 08 Late chunking | 40.5% | 82.1% | 66.9% | 100.0% | 100.0% | 0.0% | 85.7% | 33.8% |

**faithfulness, groundedness and hallucination are 100% / 0% by construction** — the
extractive generator can only copy a sentence from the retrieved context, so it cannot
hallucinate. Those metrics only become informative with a generative model. The
discriminating columns are `answer_correctness` (structure-aware leads at 54.4%) and
`retrieval_to_answer_consistency` (52.4%).

## End-to-end RAG: LLM-as-judge (qwen2.5:3b)

Measured on the earlier 11-question `markdown+html` test split (dataset v2.0.0) — it has
not been repeated on the current 21-question split because the local 3B judge takes
several minutes per strategy.
`--generator model --judge llm --provider ollama --chat-model qwen2.5:3b`, `test` split,
`k=5`, `n=11` per strategy, 88/88 verdicts parsed. 0–5 scale.

| Strategy | faithfulness | completeness | relevance | mean |
|---|---:|---:|---:|---:|
| 01 Fixed character | 3.45 | 3.18 | 4.36 | 3.67 |
| 02 Recursive (default) | 4.18 | 3.82 | 4.36 | 4.12 |
| 03 Structured | 2.27 | 2.27 | 5.00 | 3.18 |
| 04 Token-based | 3.27 | 3.09 | 4.27 | 3.55 |
| 05 Structure-aware | 4.18 | 3.91 | 4.82 | 4.30 |
| 06 Semantic | 4.64 | 4.45 | 4.82 | 4.64 |
| 07 Parent document | 3.91 | 3.82 | 4.91 | 4.21 |
| 08 Late chunking | 3.73 | 3.36 | 4.36 | 3.82 |

The lexical metrics on the *same* answers gave `answer_correctness` from 25.8%
(Structured) to 45.3% (Parent document), and `faithfulness` from 62.2% to 85.9%. The
caveats on trusting these scores are in [`RAG_EVAL.md`](RAG_EVAL.md).
