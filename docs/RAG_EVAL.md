# End-to-end RAG evaluation

Retrieval metrics ask "was the right evidence found". `chunking-rag-eval` asks "did the
system produce a good answer from what it found": for each question it retrieves the
top-`k` chunks, generates an answer, and scores it against the expected answer and the
gold evidence.

**Two separate evaluation regimes:**

- **Deterministic lexical diagnostics** (default `--judge lexical`): token-overlap
  measures computed without a model. Reproducible, deterministic, and explicitly not a
  semantic evaluation. An answer that is semantically correct but worded differently can
  score low; an incorrect answer reusing context words can score high.
- **LLM-as-a-judge** (`--judge llm`): a chat model rates faithfulness, completeness and
  relevance on a 0–5 scale. It is a secondary, model-dependent signal, not ground truth;
  it is not validated against human annotations in this repository.

Do not present lexical overlap as semantic correctness, and do not merge 0–1 lexical
scores with 0–5 LLM scores.

```bash
make rag-eval
# or
uv run chunking-rag-eval --split test --k 5 --json runs/rag.json
```

**By default, generation is a deterministic extractive baseline and the judge is lexical.**
`DeterministicAnswerGenerator` picks the retrieved sentence that best matches the question
and cites its chunk; `DeterministicAnswerJudge` measures token overlap, not meaning. That
makes these numbers a reproducible lower bound, not a claim about a production LLM. The
JSON report carries the dataset fingerprint and environment provenance alongside the
per-query details; a CSV with one row per strategy is written next to it. Run
warnings (e.g. unparseable LLM verdicts, comparability caveats) and the model digest
are recorded there too.

A real generative model can take either role:

```bash
docker exec chunking-ollama ollama pull qwen2.5:3b          # once, ~1.9 GB
make rag-eval-llm
# == uv run chunking-rag-eval --generator model --judge llm --provider ollama \
#      --chat-model qwen2.5:3b --json runs/rag-llm.json
```

`ChatAnswerGenerator` answers grounded on the numbered evidence and cites the numbers it
used (`[1]`); `LLMJudgeEvaluator` scores each answer 0-5 on faithfulness, completeness and
relevance; the lexical metrics are computed on the same answers in the same pass, without
generating twice. `--generator model` alone runs lexical metrics on generated answers;
`--judge llm` alone judges the extractive answers (`--generator ollama` is a legacy alias
for `model`).

## Chat and embedding providers

`--provider` (or `CHAT_PROVIDER`) picks the chat model, and `EMBED_PROVIDER` picks the
embeddings model. Every provider that offers an OpenAI-compatible API shares one client
(`OpenAICompatibleChat` / `OpenAICompatibleEmbeddings`); Anthropic has its own
`/v1/messages` client and no embeddings API; Ollama keeps its native client.

| Provider | Kind | Default base URL | Key env | Default chat model | Embeddings |
|---|---|---|---|---|---|
| `ollama` | native | `http://localhost:11434` | – | `qwen2.5:3b` | yes (`nomic-embed-text`) |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` | `gpt-4o-mini` | yes (`text-embedding-3-small`) |
| `openai-compatible` | OpenAI-compatible | `OPENAI_COMPATIBLE_BASE_URL` | `OPENAI_COMPATIBLE_API_KEY` (optional) | `OPENAI_COMPATIBLE_MODEL` | yes |
| `vllm` | OpenAI-compatible | `http://localhost:8000/v1` | `VLLM_API_KEY` (optional, `EMPTY`) | `VLLM_MODEL` | yes |
| `lmstudio` | OpenAI-compatible | `http://localhost:1234/v1` | `LMSTUDIO_API_KEY` (optional, `lm-studio`) | `LMSTUDIO_MODEL` | yes |
| `gemini` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-2.5-flash` | yes (`text-embedding-004`) |
| `qwen` | OpenAI-compatible | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` (or `QWEN_API_KEY`) | `qwen-plus` | yes (`text-embedding-v3`) |
| `deepseek` | OpenAI-compatible | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` | **no** |
| `anthropic` | Anthropic | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` | **no** |

Model resolution: `--chat-model`, then `<PROVIDER>_MODEL`, then `CHAT_MODEL`, then the
default; embeddings use `EMBED_MODEL`. Base URLs and keys resolve from env the same way
(`--base-url` overrides). Example: `--provider openai --chat-model gpt-4o-mini` with
`OPENAI_API_KEY` exported; vLLM: `--provider vllm --chat-model my-model` (or `VLLM_MODEL`).

```bash
# Chat via OpenAI, embeddings via the local Ollama
CHAT_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-rag-eval --generator model --judge llm
# Retrieval through any OpenAI-compatible embeddings endpoint
EMBED_PROVIDER=openai OPENAI_API_KEY=sk-... uv run chunking-benchmark --kinds markdown --ks 5
```

`.env.example` at the repository root lists every provider variable.

## Answer metrics

`RagEvaluator` computes eight metrics (all `[0,1]`):

| Metric | Definition |
|---|---|
| `answer_correctness` | token F1 between answer and `expected_answer` |
| `answer_completeness` | recall of `expected_answer` tokens in the answer |
| `answer_relevance` | share of question content tokens present in the answer |
| `faithfulness` | share of answer tokens found in the retrieved context |
| `groundedness` | share of answer sentences fully supported by the context |
| `hallucination_rate` (`unsupported_token_ratio`) | `1 - faithfulness`; share of answer tokens absent from retrieved context. A lexical diagnostic, not semantic hallucination detection; the JSON key remains `hallucination_rate` for compatibility, and `AnswerMetrics.unsupported_token_ratio` / `RagReport.unsupported_token_ratio` expose the clearer name |
| `citation_accuracy` | share of cited chunks that contain a gold evidence passage |
| `retrieval_to_answer_consistency` | share of answer tokens drawn from gold evidence |

Implementation: `packages/chunking-core/src/chunking_core/rag_eval.py`; tests:
`tests/test_rag_eval.py`.

Measured results are in [`RESULTS.md`](RESULTS.md).

## LLM-as-judge

`LLMAnswerJudge` and `LLMJudgePrompt` are the seam; the chat client comes from
`ProviderRegistry.create_chat` (`--provider`, default `CHAT_PROVIDER` or ollama).

Run with `--generator model --judge llm --provider ollama --chat-model qwen2.5:3b` (`test`
split, `k=5`, `n=11` per strategy, 88/88 verdicts parsed on the earlier 11-question
`markdown+html` split — dataset v2.0.0; not yet repeated on the current 21-question
split). The scores are in [`RESULTS.md`](RESULTS.md); **how far to trust them**:

- **Not validated against human judgments** — no human-labelled answers exist in this
  repository. As a consistency check, the LLM mean correlates with the lexical
  `answer_correctness` at Pearson **0.56** across the 88 answers; the two rankings agree
  only partly (LLM top-3: Semantic, Structure-aware, Parent document; lexical top-3:
  Parent document, Structure-aware, Late chunking).
- **Prompt-sensitive.** The first instruction-first prompt scored a correct answer
  1/1/1 with this model; the current wording (question, reference answer, model answer
  and evidence first, rubric last, 0–5 scale) scores it 5/5/5, a missing answer 0/0/5
  and a wrong answer 0/2/3.
- **Not bit-reproducible.** At temperature 0 generation was repeatable on short prompts
  but not on full 5-context prompts; two runs of the same configuration gave different
  lexical numbers (e.g. Fixed character `answer_correctness` 41.2% then 28.3%). Treat
  LLM-generated evaluation as stochastic and compare within a run.
- **Different scale from the lexical metrics** — 0–5 ordinal scores, not `[0,1]` token
  overlap; do not average the two together.
- **Known judge biases not measured here:** position bias (favour earlier numbered
  evidence), verbosity bias (favour longer answers), self-preference/model bias
  (a model rating its own outputs), and prompt sensitivity. The repository does not
  randomise evidence order or run bias probes. Judge calibration, inter-annotator
  agreement and human validation require multiple human annotators; none are present —
  `datasets/demo/annotations/human_labels.yaml` ships empty and seeded dataset grades
  are synthetic, not annotations.
- **Unanswerable questions:** the dataset has no dedicated unanswerable split. The chat
  prompt instructs the model to answer `"Not in the provided context."` when evidence is
  missing; there is no abstention metric, so such replies are scored by the same lexical
  overlap rules (usually low correctness unless the reference matches) and against the
  gold passages as any other question. Truly missing `expected_answer` yields zero
  correctness/completeness in the lexical judge.

Full per-query details (answer text, citations, verdict) are written to
`runs/rag-llm.json` when you run `make rag-eval-llm` — `runs/` is gitignored (generated,
machine-specific), so it is not shipped in the repository.
