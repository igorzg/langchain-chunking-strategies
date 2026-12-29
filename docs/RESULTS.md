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
`k=5`, `n=11`. Point estimates only; the live output adds 95% bootstrap intervals.

| Strategy | Hit | MRR | NDCG | Tokens |
|---|---:|---:|---:|---:|
| 01 Fixed character | 100.0% | 0.894 | 0.943 | 807 |
| 02 Recursive (default) | 100.0% | 0.932 | 1.028 | 842 |
| 03 Structured | 100.0% | 0.894 | 0.886 | 590 |
| 04 Token-based | 100.0% | 0.955 | 0.931 | 815 |
| 05 Structure-aware | 100.0% | 0.894 | 0.943 | 346 |
| 06 Semantic | 100.0% | 1.000 | 1.000 | 785 |
| 07 Parent document | 100.0% | 0.955 | 0.931 | 608 |
| 08 Late chunking | 100.0% | 0.909 | 0.911 | 428 |

Every strategy hits 100% evidence hit rate on this easy single-hop set, so hit rate and
MRR carry no information here. The column that differs is **retrieved tokens** — the
context budget handed to the LLM. Structure-aware (346), late chunking (428) and
structured (590) answer the same questions while spending far less than the recursive
default (842). On a harder corpus the hit-rate column would start to separate too — the
multi-hop, negation and pronoun questions in the prose/longform kinds exercise that via
`make test`. The point estimates are within noise on an `n=11` sample; the confidence
intervals in the live `chunking-benchmark` output are the numbers to quote.

## Operational profile

One run — timings are wall-clock and load-dependent.

| Strategy | Chunks | tok_avg | index_s | chunks/s | q_mean_ms | q_p95_ms | rss_mb | points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 4 | 201.8 | 1.60 | 2.5 | 91.3 | 146.3 | 155 | 4 |
| 02 Recursive (default) | 5 | 168.4 | 1.33 | 3.8 | 87.8 | 121.0 | 162 | 5 |
| 03 Structured | 7 | 113.0 | 1.92 | 3.6 | 58.6 | 122.7 | 171 | 7 |
| 04 Token-based | 4 | 203.8 | 1.39 | 2.9 | 60.1 | 88.8 | 211 | 4 |
| 05 Structure-aware | 13 | 47.3 | 2.25 | 5.8 | 31.7 | 53.0 | 212 | 13 |
| 06 Semantic | 4 | 196.2 | 3.22 | 1.2 | 25.6 | 42.7 | 215 | 4 |
| 07 Parent document | 2 | 390.5 | 0.99 | 2.0 | 28.0 | 58.2 | 220 | 9 |
| 08 Late chunking | 10 | 87.1 | 1.32 | 7.6 | 3.5 | 4.2 | 558 | 0 |

## Tuning sweep

`chunking-sweep` on the `dev` split; smaller chunks won on this corpus:

| size | overlap | chunks | hit rate | MRR |
|---:|---:|---:|---:|---:|
| 300 | 0% | 40 | 97.6% | 0.873 |
| 300 | 20% | 40 | 97.6% | 0.873 |
| 300 | 10% | 40 | 97.6% | 0.861 |
| 500 | 0% | 23 | 95.2% | 0.738 |
| 800 | 0% | 15 | 92.9% | 0.700 |

## Ablations

`test` split, `k=5`, `markdown+html`, `n=11`; one run — read as direction, not proof.

| Ablation | Variant | hit | MRR | tokens | redundancy |
|---|---|---:|---:|---:|---:|
| chunk size | 300 | 1.000 | 1.000 | 225 | 0.072 |
| | 500 | 1.000 | 0.909 | 496 | 0.068 |
| | 800 | 1.000 | 0.909 | 787 | 0.070 |
| | 1000 | 1.000 | 0.909 | 787 | 0.048 |
| overlap (size 800) | 0% | 1.000 | 0.909 | 787 | 0.070 |
| | 10% | 1.000 | 0.909 | 787 | 0.070 |
| | 20% | 1.000 | 0.932 | 862 | 0.113 |
| rerank | no rerank | 1.000 | 0.932 | 842 | 0.105 |
| | lexical rerank | 1.000 | 1.000 | 842 | 0.105 |
| parent vs recursive | recursive chunks | 1.000 | 0.932 | 842 | 0.105 |
| | parent document | 1.000 | 0.955 | 608 | 0.044 |
| late vs standard | standard vectors | 1.000 | 0.955 | 424 | 0.076 |
| | late vectors | 1.000 | 0.909 | 428 | 0.087 |
| embedding model | nomic-embed-text | 1.000 | 0.938 | 842 | 0.105 |
| | all-minilm | 1.000 | 1.000 | 842 | 0.105 |
| | mxbai-embed-large | 1.000 | 1.000 | 842 | 0.105 |
| semantic threshold | 70 | 1.000 | 1.000 | 448 | 0.066 |
| | 80 | 1.000 | 1.000 | 542 | 0.075 |
| | 90 | 1.000 | 1.000 | 787 | 0.079 |
| | 95 | 1.000 | 1.000 | 785 | 0.088 |
| separators | default (para,line,sent,word,char) | 1.000 | 0.938 | 842 | 0.105 |
| | paragraph,line only | 1.000 | 0.938 | 842 | 0.105 |
| | no character fallback | 1.000 | 0.938 | 842 | 0.105 |
| | line first | 1.000 | 0.938 | 859 | 0.115 |
| parent size | 1000 | 1.000 | 0.944 | 505 | 0.100 |
| | 2000 | 1.000 | 0.958 | 622 | 0.048 |
| | 3000 | 1.000 | 0.958 | 622 | 0.048 |
| | 4000 | 1.000 | 0.958 | 622 | 0.048 |
| semantic vs recursive | recursive 800/120 | 1.000 | 0.938 | 842 | 0.105 |
| | semantic p95 | 1.000 | 1.000 | 785 | 0.088 |
| dense vs hybrid | dense only | 1.000 | 0.938 | 842 | 0.105 |
| | dense + bm25 (rrf) | 1.000 | 1.000 | 842 | 0.105 |

Reading: smaller chunks (300) and reranking both improved MRR on this sample;
20% overlap **raised** context redundancy (0.070 → 0.113) for a marginal MRR
change; parent retrieval answered as well with fewer tokens; and late chunking
did **not** beat standard vectors on this easy single-hop set (0.909 vs 0.955)
— the "3% relative gain" from the literature did not reproduce at `n=11`. On
identical chunks, all-minilm and mxbai-embed-large scored MRR 1.000 against
nomic-embed-text 0.938 — at this sample size that is a 1-question difference,
not a model ranking.

## End-to-end RAG: lexical judge

`test` split, `k=5`, `n=11`, extractive generator, lexical judge:

| Strategy | correct | complete | relevant | faithful | grounded | halluc | citation | consist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 Fixed character | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 02 Recursive (default) | 37.0% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.7% |
| 03 Structured | 39.7% | 84.5% | 60.3% | 100.0% | 100.0% | 0.0% | 90.9% | 31.1% |
| 04 Token-based | 40.0% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 31.9% |
| 05 Structure-aware | 53.7% | 74.5% | 58.5% | 100.0% | 100.0% | 0.0% | 90.9% | 51.9% |
| 06 Semantic | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 07 Parent document | 36.4% | 83.6% | 60.3% | 100.0% | 100.0% | 0.0% | 100.0% | 29.3% |
| 08 Late chunking | 43.3% | 82.7% | 60.3% | 100.0% | 100.0% | 0.0% | 90.9% | 35.4% |

**faithfulness, groundedness and hallucination are 100% / 0% by construction** — the
extractive generator can only copy a sentence from the retrieved context, so it cannot
hallucinate. Those metrics only become informative with a generative model. The
discriminating columns are `answer_correctness` (structure-aware leads at 53.7%) and
`retrieval_to_answer_consistency` (51.9%).

## End-to-end RAG: LLM-as-judge (qwen2.5:3b)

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
